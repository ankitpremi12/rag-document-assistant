# AI Document Assistant

A complete Retrieval-Augmented Generation (RAG) system built to parse, index, and query custom documents (like legal contracts or policies) using an open-source LLM, FAISS vector search, and a Streamlit frontend.

---

## System Design

```text
User Input
    │
    ▼
SentenceTransformer (all-MiniLM-L6-v2)
    │
    ▼
FAISS Database ──► Extracts Top-K Segments
    │
    ▼
Prompt Construction (segments + query)
    │
    ▼
TinyLlama-1.1B (real-time generation)
    │
    ▼
Streamlit Frontend (streaming output)
```

The application operates in two distinct stages:

**1. Data Ingestion (`setup.py`):** 
The system reads the raw documents, sanitizes the text, and splits it into logical segments (80–300 words) using NLTK. These segments are converted into embeddings via `all-MiniLM-L6-v2` and saved into a local FAISS index.

**2. Query Handling (`app.py`):** 
When a user asks a question, the system converts the query into an embedding, searches the FAISS index for the most semantically similar text segments, and provides those segments to the LLM (TinyLlama) as context. The LLM then synthesizes an answer that is streamed back to the user interface.

---

## Directory Overview

```text
rag_chatbot_project/
├── data/                  # Drop your source PDF/TXT files here
├── chunks/                # Generated text segments and metadata
├── vectordb/              # Compiled FAISS index and configuration
├── notebooks/             # Scratchpads for testing and evaluation
├── src/
│   ├── preprocess.py      # Document parsing and segmentation logic
│   ├── embedder.py        # Vector embedding and FAISS index creation
│   ├── retriever.py       # Semantic search implementation
│   └── generator.py       # LLM streaming and prompt formatting
├── app.py                 # Streamlit web interface
├── setup.py               # Initialization script for building the DB
├── requirements.txt
└── README.md
```

---

## Installation & Usage

### 1. Environment Setup

Create and activate a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Requirements

```bash
pip install -r requirements.txt
```

### 3. Prepare Data

Place the document you want to query inside the `data/` directory (a sample document is already provided).

### 4. Build the Knowledge Base

Run the initialization script to process the text and generate the vector index:
```bash
python setup.py
```

### 5. Start the Chatbot

Launch the interactive web UI:
```bash
OMP_NUM_THREADS=1 streamlit run app.py
```
*(Note: OMP_NUM_THREADS=1 is recommended on macOS to prevent OpenMP conflicts between PyTorch and FAISS).*

Open your browser and navigate to `http://localhost:8501`.

---

## Technical Choices

**Embeddings: `all-MiniLM-L6-v2`**  
A fast and highly efficient sentence transformer that maps text to a 384-dimensional vector space. It runs very quickly on standard CPUs.

**Language Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`**  
A highly optimized 1.1 billion parameter model. It provides excellent speed for CPU-only environments while still maintaining good comprehension and instruction-following capabilities.

**Vector Store: FAISS**  
Using `IndexFlatIP` for exact inner-product search (equivalent to cosine similarity on normalized vectors), providing instantaneous retrieval for small to medium document sets.

---

## Demo

*(Add screenshots or a GIF of the working application here)*
