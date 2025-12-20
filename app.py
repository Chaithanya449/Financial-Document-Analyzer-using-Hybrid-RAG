import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
import tempfile
import os

# ============================================
# Setup Page
# ============================================
st.set_page_config(page_title="PDF Q&A", page_icon="📚")
st.markdown("""
<style>

/* ===== App Background ===== */
.stApp {
    background: linear-gradient(135deg, #f8fafc, #eef2ff);
    color: #0f172a;
}

/* ===== Sidebar ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #e0e7ff, #f8fafc);
}

/* ===== Titles & Headers ===== */
h1, h2, h3 {
    color: #1e40af;
}

/* ===== Normal Text ===== */
p, span, label, div {
    color: #0f172a !important;
}

/* ===== Text Input ===== */
input {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border: 1px solid #c7d2fe;
    border-radius: 8px;
}

/* ===== Buttons ===== */
button {
    background: linear-gradient(90deg, #4f46e5, #6366f1) !important;
    color: white !important;
    border-radius: 10px;
    font-weight: 600;
    border: none;
}

/* ===== Success Box ===== */
.stAlert.success {
    background-color: #ecfdf5;
    color: #065f46;
}

/* ===== Info Box ===== */
.stAlert.info {
    background-color: #eff6ff;
    color: #1e40af;
}

/* ===== Warning Box ===== */
.stAlert.warning {
    background-color: #fffbeb;
    color: #92400e;
}

/* ===== Expander ===== */
details {
    background-color: #ffffff;
    border: 1px solid #c7d2fe;
    border-radius: 10px;
    padding: 10px;
}

</style>
""", unsafe_allow_html=True)

st.title("📚 Simple PDF Q&A App (Ollama + phi3:mini )")

# ============================================
# Load Models and Cache 
# ============================================
@st.cache_resource
def load_models():
    """Load Embedding model and Ollama LLM once"""
    
    # Embedding model (text → vectors)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Ollama LLM
    llm = Ollama(
    model="phi3:mini",
    temperature=0.2
)

    
    return embeddings, llm

# Load models
with st.spinner("Loading AI models..."):
    embeddings, llm = load_models()

# ============================================
# Session State
# ============================================
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# ============================================
# Upload PDF
# ============================================
st.sidebar.header("📤 Upload PDF")
uploaded_file = st.sidebar.file_uploader("Choose PDF", type="pdf")

if uploaded_file and st.sidebar.button("Process PDF"):
    with st.spinner("Reading PDF..."):
        
        # Save PDF temporarily (PyPDFLoader needs file path)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        
        # Load PDF
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        
        # Split text into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=350,
            chunk_overlap=100
        )
        chunks = splitter.split_documents(documents)
        
        # Create vector database
        vectorstore = FAISS.from_documents(chunks, embeddings)
        st.session_state.vectorstore = vectorstore
        
        # Cleanup temp file
        os.unlink(tmp_path)
        
        st.sidebar.success(f"✅ PDF processed! ({len(chunks)} chunks)")

# ============================================
# Ask Questions
# ============================================
if st.session_state.vectorstore:
    
    question = st.text_input("💬 Ask your question:")
    
    if st.button("Get Answer") and question:
        with st.spinner("Finding answer..."):
            try:
                # Strict prompt to prevent hallucination
                custom_prompt = PromptTemplate(
                    input_variables=["context", "question"],
                    template="""
You MUST answer ONLY using the context below.

<context>
{context}
</context>

Rules:
- If the answer is not explicitly stated in the context, say:
  "I don't know based on the document."
- Do NOT add external knowledge.
- Be concise and factual.

Question:
{question}

Final Answer:
"""
                )

                qa = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=st.session_state.vectorstore.as_retriever(
                        search_kwargs={"k": 2}
                    ),
                    chain_type_kwargs={"prompt": custom_prompt},
                    return_source_documents=True
                )

                result = qa.invoke({"query": question})

                # Safe answer cleanup
                raw_answer = result["result"].strip()
                if "Final Answer:" in raw_answer:
                    final_answer = raw_answer.split("Final Answer:")[-1].strip()
                else:
                    final_answer = raw_answer

                if final_answer:
                    st.success("Answer:")
                    st.write(final_answer)
                else:
                    st.warning("⚠️ No clear answer found. Try rephrasing the question.")

                with st.expander("Sources"):
                    for i, doc in enumerate(result["source_documents"]):
                        st.text(
                            f"Source {i+1}:\n{doc.page_content[:200]}..."
                        )

            except Exception as e:
                st.error(f"Error: {e}")

else:
    st.info("👈 Please upload a PDF to begin.")

st.sidebar.markdown("---")
st.sidebar.caption("Built with Ollama + phi3:mini + FAISS")
