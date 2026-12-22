
import streamlit as st
import re
import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import OllamaLLM
from rank_bm25 import BM25Okapi


class HarrierFinanceEmbeddings(Embeddings):
    """Use Harrier's retrieval instruction for queries, not document chunks."""

    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts):
        return self.model.embed_documents(texts)

    def embed_query(self, text):
        instruction = (
            "Given a financial question, retrieve document passages that contain "
            "the information needed to answer it."
        )
        return self.model.embed_query(f"Instruct: {instruction}\nQuery: {text}")


# ============================================
# Page Configuration
# ============================================

st.set_page_config(
    page_title="Financial Document Analyst",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Financial Document Analyst")
st.caption("Upload a financial document and ask about revenue, profit, cash flow, debt or risks.")


# ============================================
# Custom CSS
# ============================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #f7f9fa;
    }

    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp label,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMarkdownContainer"] strong,
    .stApp [data-testid="stWidgetLabel"] p {
        color: #1c2b33;
    }

    [data-testid="stSidebar"] {
        background-color: #102a38;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #ffffff !important;
        font-weight: 700;
    }

    .stButton button {
        width: 100%;
        border-radius: 8px;
        background-color: #0f6e56;
        border: none;
    }

    .stButton button p {
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================
# Load Models
# ============================================

@st.cache_resource
def load_models():

    base_embeddings = HuggingFaceEmbeddings(
        model_name="microsoft/harrier-oss-v1-270m",
        model_kwargs={"trust_remote_code": True},
        encode_kwargs={"batch_size": 16, "normalize_embeddings": True}
    )
    embeddings = HarrierFinanceEmbeddings(base_embeddings)

    llm = OllamaLLM(
        model="phi3:mini",
        temperature=0
    )

    return embeddings, llm


embeddings, llm = load_models()


# ============================================
# Session State
# ============================================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "bm25" not in st.session_state:
    st.session_state.bm25 = None

if "chunks" not in st.session_state:
    st.session_state.chunks = None


# ============================================
# Hybrid Search - RRF
# ============================================

def hybrid_search(question, vectorstore, bm25, chunks, k=8):

    #  FAISS Semantic Search
    semantic_results = vectorstore.similarity_search(
        question,
        k=k
    )

    #  BM25 Keyword Search
    tokenized_question = re.findall(
        r"\b\w+\b",
        question.lower()
    )

    bm25_scores = bm25.get_scores(tokenized_question)

    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:k]

    bm25_results = [
        chunks[i] for i in bm25_indices
    ]

    #  Reciprocal Rank Fusion
    rrf_scores = {}
    documents = {}

    def get_doc_key(doc):
        return (
            doc.metadata.get("source"),
            doc.metadata.get("page"),
            doc.page_content
        )

    # Add FAISS rankings
    for rank, doc in enumerate(semantic_results, start=1):

        key = get_doc_key(doc)

        documents[key] = doc

        rrf_scores[key] = (
            rrf_scores.get(key, 0) + 1 / (60 + rank)
        )

    # Add BM25 rankings
    for rank, doc in enumerate(bm25_results, start=1):

        key = get_doc_key(doc)

        documents[key] = doc

        rrf_scores[key] = (
            rrf_scores.get(key, 0) + 1 / (60 + rank)
        )

    # Sort by Combined RRF Scores
    ranked_keys = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    # Return Top K Documents
    return [
        documents[key]
        for key in ranked_keys[:k]
    ]


# ============================================
# Setup Page - Upload and Process PDF
# ============================================

st.sidebar.header("📤 Upload PDF")

uploaded_file = st.sidebar.file_uploader(
    "Upload your PDF file",
    type=["pdf"]
)

if uploaded_file and st.sidebar.button("Process PDF"):

    temp_file_path = None

    try:
        with st.spinner("Processing PDF..."):

            # Save uploaded PDF temporarily
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_file_path = temp_file.name

            # Load PDF
            loader = PyPDFLoader(temp_file_path)
            documents = loader.load()

            # Split PDF into chunks
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=150
            )

            chunks = splitter.split_documents(documents)

            # Build the index in batches so memory use stays bounded for
            # longer PDFs and larger embedding models.
            if not chunks:
                raise ValueError("No readable text was found in this PDF.")

            batch_size = 16
            vectorstore = FAISS.from_documents(chunks[:batch_size], embeddings)
            progress = st.progress(min(batch_size, len(chunks)) / len(chunks), text="Embedding PDF chunks...")

            for start in range(batch_size, len(chunks), batch_size):
                batch = chunks[start:start + batch_size]
                vectorstore.add_documents(batch)
                progress.progress(
                    min(start + len(batch), len(chunks)) / len(chunks),
                    text=f"Embedding PDF chunks... {min(start + len(batch), len(chunks))}/{len(chunks)}"
                )

            progress.empty()

            st.session_state.vectorstore = vectorstore

            # Create BM25 Index
            tokenized_chunks = [
                re.findall(
                    r"\b\w+\b",
                    chunk.page_content.lower()
                )
                for chunk in chunks
            ]

            bm25 = BM25Okapi(tokenized_chunks)

            st.session_state.bm25 = bm25
            st.session_state.chunks = chunks

        st.success("PDF processed successfully!")

        st.write(f"Total pages: {len(documents)}")
        st.write(f"Total chunks: {len(chunks)}")

    except Exception as e:

        st.error(f"Error processing PDF: {e}")

    finally:

        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)


# ============================================
# Ask Questions
# ============================================

st.header("💬 Ask Questions")

if st.session_state.vectorstore is not None:

    question = st.text_input(
        "💬 Ask your question:"
    )

    if st.button("Get Answer"):

        if question.strip():

            try:
                with st.spinner("Searching and generating answer..."):

                    #  Hybrid Search (FAISS + BM25 + RRF)
                    source_documents = hybrid_search(
                        question=question,
                        vectorstore=st.session_state.vectorstore,
                        bm25=st.session_state.bm25,
                        chunks=st.session_state.chunks,
                        k=8
                    )

                    # Prepare Context
                    context = "\n\n".join(
                        doc.page_content
                        for doc in source_documents
                    )

                    #  Custom Prompt
                    custom_prompt = PromptTemplate(
                        input_variables=["context", "question"],
                        template="""
                        You are a Financial Document Analyst. Answer user questions using only the information available in the retrieved context.

                        Instructions:
                        Identify and explain relevant financial information, including revenue, expenses, profit, losses, assets, liabilities, and cash flow.
                        Report financial figures, dates, percentages, and currencies accurately, preserving their original units.
                        When comparing financial data, clearly identify the reporting periods.
                        Do not invent figures, make assumptions, or use external knowledge.
                        If the retrieved context does not contain sufficient information, clearly state that the answer is unavailable in the extracted text.
                        Keep answers clear, concise, and professionally structured.

                
                        Context:
                        {context}

                        Question:
                        {question}

                        Answer:
                        """
                    )

                    # Create LLM Chain
                    qa = (
                        custom_prompt
                        | llm
                        | StrOutputParser()
                    )

                    #  Generate Answer
                    result = qa.invoke({
                        "context": context,
                        "question": question
                    })

                # Display Answer
                st.subheader("Answer")
                st.write(result)

                # Display Sources
                with st.expander("Sources"):

                    for i, doc in enumerate(source_documents):

                        st.markdown(f"**Source {i + 1}**")

                        st.write(
                            "Page:",
                            doc.metadata.get("page", "Unknown") + 1
                            if isinstance(doc.metadata.get("page"), int)
                            else "Unknown"
                        )

                        st.write(
                            "Content:",
                            doc.page_content
                        )

                        st.divider()

            except Exception as e:

                st.error(f"Error generating answer: {e}")

        else:

            st.warning("Please enter a question.")

else:

    st.info("Please upload and process a PDF first.")
