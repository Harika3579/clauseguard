# ClauseGuard

[![ClauseGuard CI](https://github.com/Harika3579/clauseguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Harika3579/clauseguard/actions/workflows/ci.yml)

Citation-verified regulatory compliance RAG system for RBI circulars with out-of-scope refusal, inline `[source_file, p. X]` citation verification, FastAPI endpoints, and a Streamlit UI supporting both the RBI corpus and custom PDF uploads with exact page evidence.

**Live Demo:** https://clauseguard-r9gfcpdrefvnfrtgkt8stq.streamlit.app/

> **Hosting Note:** Hosted on Streamlit Community Cloud's free tier, so the app may take a moment to wake up from idle sleep or respond more slowly during temporary CPU throttling windows. Full benchmark numbers, test suites, and architecture details are documented below.

### Retrieval Ablation (22 Answerable RBI Benchmark Cases, `top_k = 5`)

| Retriever | Document Hit@k | Page Hit@k | MRR | p50 Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BM25 only (`Qdrant/bm25`)** | 100.0% | 100.0% | **0.9318** | 48.83 ms | 162.84 ms |
| **Dense only (`BAAI/bge-small-en-v1.5`)** | 100.0% | 100.0% | 0.8598 | **46.18 ms** | **70.67 ms** |
| **Hybrid RRF (`BM25 + Dense`)** | 100.0% | 100.0% | 0.8977 | 120.24 ms | 161.21 ms |

ClauseGuard is a Retrieval-Augmented Generation (RAG) system and FastAPI service built for Indian financial and Reserve Bank of India (RBI) regulatory circulars. It combines **dense + sparse hybrid search (RRF)**, **dual retrieval backends (with Qdrant and without Qdrant via FAISS)**, **strict inline citation verification**, and **out-of-scope trap refusal** to prevent hallucinations on compliance queries.

---

## Architecture Pipeline

```text
RBI PDFs (Master Directions, Circulars, Press Releases)
        │
        ▼
[Ingestion & Chunking] ──► 1,453 indexed chunks (app/ingestion.py)
        │
        ▼
[Hybrid Retrieval (RRF, top_k=8)]
   ├── Dense Search: BAAI/bge-small-en-v1.5
   ├── Sparse Search: BM25
   └── Backends: Qdrant (default, local persistent) OR FAISS (in-memory, no Qdrant)
        │
        ▼
[Agent Router & Refusal Guard] (app/agent_router.py)
   ├── Out-of-scope / weak evidence ──► route: "insufficient_evidence"
   └── Supported query ──► Gemini REST API (httpx, temp=0.0, backoff retries)
                                │
                                ▼
                  [Inline Citation Verifier] (app/citation_utils.py)
                  Verifies [source_file.pdf, p. X] against retrieved chunks
                  and strips any ungrounded/hallucinated citations
                                │
                                ▼
                  FastAPI JSON Response (answer, route, confidence, citations)
```

---

## Key Features

- **Dense + Sparse Hybrid Search (RRF):** Combines dense semantic search (`BAAI/bge-small-en-v1.5` embeddings) with sparse lexical search (BM25) using Reciprocal Rank Fusion (RRF, `top_k=8`) across **1,453 chunks** indexed from RBI Master Directions, Master Circulars, and Press Releases.
- **Dual Retrieval Backends (With & Without Qdrant):**
  - **With Qdrant (`QdrantHybridRetriever` in `app/qdrant_retriever.py`):** Default persistent local Qdrant vector database (`qdrant_db/`) for hybrid dense + sparse retrieval.
  - **Without Qdrant (`HybridRetriever` in `app/retrieval.py`):** Lightweight in-memory **FAISS + BM25** hybrid retriever that runs without a vector database (swappable in `app/agent_router.py`).
- **Hallucination & Trap Refusal:** Routes out-of-scope or unsupported queries (e.g., GST, Section 80C, SEBI rules, or missing circulars) to `insufficient_evidence` instead of guessing.
- **Inline Citation Verification:** Enforces exact `[source_file.pdf, p. X]` inline citations and strips any ungrounded citations that do not match retrieved chunks (`app/citation_utils.py`).
- **FastAPI Backend:** Exposes `GET /`, `POST /ingest`, and `POST /query` endpoints with interactive Swagger UI at `/docs` and safe local Qdrant client lock handling on re-ingestion.
- **Resilient LLM Client:** Calls `gemini-3.5-flash-lite` via `httpx` with `x-goog-api-key` header auth, deterministic generation (`temperature=0.0`), and exponential backoff retries for transient `429`/`5xx` errors.
- **Automated Evaluation & Testing:** Includes a 30-case regulatory benchmark (`data/eval_set.json`) and a `pytest` suite (`tests/test_pipeline.py`) covering ingestion, retrieval, trap refusal, and citation verification (including hallucinated citation stripping).

---

## Evaluation Results (30-Case Benchmark)

Evaluated using `python -m app.evaluator` on 22 answerable RBI compliance queries and 8 out-of-scope trap queries:

| Metric | Score | Details |
| :--- | :---: | :--- |
| **Document Hit Rate @ k** | **100.0%** (`1.0000`) | 22 / 22 answerable queries retrieved the exact source PDF |
| **Page Hit Rate @ k** | **100.0%** (`1.0000`) | 22 / 22 answerable queries retrieved the exact target page |
| **Trap Refusal Accuracy** | **100.0%** (`1.0000`) | 8 / 8 out-of-scope traps safely refused with zero hallucinations |
| **Overall Routing Accuracy** | **86.7%** (`0.8667`) | 26 / 30 cases routed accurately (`grounded_rag` vs `insufficient_evidence`) |
| **Inline Citation Rate** | **81.8%** (`0.8182`) | 18 / 22 answerable cases (100% of answered responses passed citation verification) |

---

## Project Structure

```text
clauseguard/
├── app/
│   ├── __init__.py
│   ├── agent_router.py     # Routing, retriever selection, Gemini client with retries, and citation guard
│   ├── citation_utils.py   # Inline citation extraction and verification helpers
│   ├── config.py           # Model, retrieval (top_k), and threshold settings
│   ├── evaluator.py        # 30-case benchmark runner and metric aggregator
│   ├── ingestion.py        # PDF parsing and chunking pipeline
│   ├── main.py             # FastAPI server (/, /ingest, /query)
│   ├── qdrant_retriever.py # Dense + Sparse (BM25) Hybrid Retriever with Qdrant
│   ├── retrieval.py        # Dense + Sparse (BM25) Hybrid Retriever with FAISS (no Qdrant required)
│   └── schemas.py          # Pydantic/dataclass models for chunks and responses
├── data/
│   ├── raw_pdfs/           # RBI circulars, Master Directions, and Press Releases
│   ├── eval_set.json       # 30-case evaluation dataset (answerable + traps)
│   └── eval_results.json   # Detailed per-case evaluation output
├── tests/
│   └── test_pipeline.py    # Pytest suite for ingestion, retrieval, refusal, and citations
├── .env.example            # Template for required environment variables
└── requirements.txt
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service health check and link to `/docs` |
| `POST` | `/ingest` | Parses `data/raw_pdfs/`, safely closes any active local Qdrant client, and rebuilds the index |
| `POST` | `/query` | Runs hybrid retrieval, routing, Gemini generation, and inline citation verification |

---

## Setup & Usage

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/Harika3579/clauseguard.git](https://github.com/Harika3579/clauseguard.git)
cd clauseguard
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file (or export in your shell):
```bash
export GEMINI_API_KEY="your_api_key_here"
export GEMINI_MODEL="gemini-3.5-flash-lite"
```

### 3. Run the FastAPI Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
*(Run without `--reload` when using local Qdrant storage to avoid file-lock conflicts. To run without Qdrant, swap `QdrantHybridRetriever` for `HybridRetriever` in `app/agent_router.py`.)*

Open **`http://localhost:8000/docs`** to test `POST /ingest` and `POST /query` interactively.

### 4. Run the 30-Case Evaluation Benchmark
```bash
python -m app.evaluator
```

### 5. Run the Test Suite
```bash
python -m pytest -v tests/test_pipeline.py
```

---

## Example API Responses (`POST /query`)

### 1. Grounded Regulatory Query
**Request:**
```json
{
  "question": "What is the Minimum Holding Period under Transfer of Loan Exposures?"
}
```

**Response:**
```json
{
  "question": "What is the Minimum Holding Period under Transfer of Loan Exposures?",
  "answer": "The \"minimum holding period (MHP)\" means the minimum period for which a transferor must hold the loan exposures before the same is transferred to transferee(s) [86MDLOANEXPOSURESC6B1DFB428C349D885619396317F04DE.pdf, p. 6]. The transferor can transfer loans only after this minimum holding period, which is counted from the date of registration of the underlying security interest with the Central Registry of Securitisation Asset Reconstruction and Security Interest of India (CERSAI) [86MDLOANEXPOSURESC6B1DFB428C349D885619396317F04DE.pdf, p. 14].",
  "route": "grounded_rag",
  "confidence": 1.0,
  "citations": [
    {
      "chunk_id": "86MDLOANEXPOSURESC6B1DFB428C349D885619396317F04DE::p6::c2",
      "source_file": "86MDLOANEXPOSURESC6B1DFB428C349D885619396317F04DE.pdf",
      "page_number": 6,
      "score": 1.0
    }
  ]
}
```

### 2. Out-of-Scope / Insufficient Evidence Query
**Response:**
```json
{
  "question": "What is the GST rate on gold jewellery?",
  "answer": "Insufficient evidence in the provided RBI circulars to answer this question reliably.",
  "route": "insufficient_evidence",
  "confidence": 0.5,
  "citations": []
}
```

---

## Tech Stack

- **API Framework:** FastAPI, Uvicorn, Pydantic
- **LLM:** Google Gemini (`gemini-3.5-flash-lite`) via REST API (`httpx`)
- **Vector Stores:** Qdrant (local persistent storage) & FAISS (in-memory fallback without Qdrant)
- **Hybrid Search:** Dense (`BAAI/bge-small-en-v1.5`) + Sparse (BM25) with Reciprocal Rank Fusion (RRF)
- **Testing:** `pytest`
