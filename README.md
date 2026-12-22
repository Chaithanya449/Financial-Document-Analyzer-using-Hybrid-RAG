# 📊 Local Financial Document Analyzer (Hybrid RAG)

> Ask questions about financial PDFs using models that run entirely on your machine.

## Project Summary
A privacy-focused, local-first RAG app that combines semantic and keyword search to answer questions from financial documents, built and tuned on an 8 GB RAM system.

## Problem
Financial documents can be sensitive, so cloud LLM APIs aren't always suitable. The challenge is getting accurate retrieval and answers from local models on limited hardware.

## Dataset
User-uploaded, text-based financial PDFs. A labelled evaluation dataset (questions, expected answers, source passages) is planned but not yet created.

## Approach / Methodology

```mermaid
flowchart LR
    A[PDF] --> B[PyPDFLoader] --> C[Chunking]
    C --> D[Harrier + FAISS]
    C --> E[BM25]
    D --> F[RRF, k=60, top 8]
    E --> F
    F --> G[Phi-3 Mini via Ollama]
    G --> H[Answer + source pages]
```

Chunking uses `RecursiveCharacterTextSplitter`. Hybrid search pairs meaning-based matching (FAISS) with exact terms and figures (BM25).

## Model / Algorithm

| Role | Choice |
|---|---|
| Embeddings | `microsoft/harrier-oss-v1-270m` (268M params, 640-dim, 32,768 tokens, MIT) |
| Previous embeddings | `all-MiniLM-L6-v2` (23M params, 384-dim, 256 tokens, Apache 2.0) |
| Ranking | Reciprocal Rank Fusion |
| LLM | Phi-3 Mini (Ollama) |

MiniLM gave unsatisfactory retrieval on financial questions, so I moved to Harrier.

## Results

### Embedding benchmarks (published scores, higher is better)

| Benchmark | MiniLM | Harrier | Gain |
|:---|:---:|:---:|:---|
| FinanceBench | 54.96 | **76.14** | `███████████` +21.18 |
| EnglishFinance2 | 36.26 | **56.52** | `██████████` +20.26 |
| FinQA | 36.05 | **54.35** | `█████████` +18.30 |
| EnglishFinance1 | 60.02 | **69.47** | `█████` +9.45 |
| HC3Finance | 40.42 | **48.96** | `████` +8.54 |
| EnglishFinance4 | 40.97 | **44.52** | `██` +3.55 |
| EnglishFinance3 | 60.47 | **62.15** | `█` +1.68 |
| **Average** | **47.02** | **58.87** | **+11.85** |

All scores and averages above are from published benchmarks, not this application's results. An application-level benchmark has not been completed yet.

### Hardware finding
- Total system RAM usage reached ~7.7 of 8 GB. This covers all running processes (main consumers: VS Code, Chrome, Ollama), not Harrier alone.
- Embedding was slow even with batch size 16.
- Closing Ollama during embedding, then restarting it for generation, significantly improved speed.
- **Lesson:** listed model size is not total inference memory.

### Current status
I chose to experiment with `microsoft/harrier-oss-v1-270m` because it scores higher than `all-MiniLM-L6-v2` on finance retrieval benchmarks.

However, answers are still inconsistent. Sometimes retrieval fails, sometimes generation fails, and sometimes both do. Changing the embedding model alone has not solved the problem.

Instead of adding more technologies such as a reranker or multimodal RAG right away, I want to run a proper evaluation to find the root cause. Based on the results, I will decide what to improve.

## Limitation
The current implementation extracts text from PDFs. Scanned pages, charts and complex tables aren't reliably handled.

## Key Visualizations
See the pipeline diagram and benchmark table above. App screenshots and evaluation charts are to be added.

## How to Run
```bash
git clone https://github.com/Chaithanya449/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
ollama pull phi3:mini
streamlit run app.py
```

## Tech Stack
Python · Streamlit · LangChain · Hugging Face · FAISS · BM25 · Ollama

## Project Structure
```text
├── app.py
├── requirements.txt
└── README.md
```

## Author
**Chaitanya Krishna**
[GitHub](https://github.com/Chaithanya449) · [LinkedIn](https://linkedin.com/in/chaitanyakrishna-profile)
