# ClauseGuard — Citation-Verified RBI Regulatory RAG System

ClauseGuard is a Retrieval-Augmented Generation (RAG) system and FastAPI service built for Indian financial and Reserve Bank of India (RBI) regulatory circulars. It combines **hybrid retrieval (dense + sparse BM25 with RRF)**, **strict inline citation verification**, and **out-of-scope trap refusal** to prevent hallucinations on compliance queries.

---

## Key Features

- **Hybrid Retrieval (Qdrant):** Combines `BAAI/bge-small-en-v1.5` dense embeddings with BM25 sparse search using Reciprocal Rank Fusion (RRF, `top_k=8`) across **1,453 chunks** indexed from RBI Master Directions, Master Circulars, and Press Releases.
- **Hallucination & Trap Refusal:** Routes out-of-scope or unsupported queries (e.g., GST, Section 80C, SEBI rules, or missing circulars) to `insufficient_evidence` instead of guessing.
- **Inline Citation Verification:** Enforces exact `[source_file.pdf, p. X]` inline citations and strips any ungrounded citations that do not match retrieved chunks (`app/citation_utils.py`).
- **FastAPI Backend:** Exposes `GET /`, `POST /ingest`, and `POST /query` endpoints with interactive Swagger UI documentation at `/docs`.
- **Resilient LLM Client:** Calls `gemini-3.5-flash-lite` via `httpx` with `x-goog-api-key` header auth, deterministic generation (`temperature=0.0`), and exponential backoff retries for transient `429`/`5xx` errors.
- **Automated Evaluation & Testing:** Includes a 30-case regulatory benchmark (`data/eval_set.json`) and a `pytest` suite (`tests/test_pipeline.py`) covering ingestion, retrieval, trap refusal, and citation verification.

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
│   ├── agent_router.py     # Routing, Gemini client with retries, and citation guard
│   ├── citation_utils.py   # Inline citation extraction and verification helpers
│   ├── config.py           # Model, retrieval (top_k), and threshold settings
│   ├── evaluator.py        # 30-case benchmark runner and metric aggregator
│   ├── ingestion.py        # PDF parsing and chunking pipeline
│   ├── main.py             # FastAPI server (/, /ingest, /query)
│   ├── qdrant_retriever.py # Qdrant hybrid (dense + BM25 RRF) retriever
│   ├── retrieval.py        # Retrieval interface and scoring logic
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
*(Run without `--reload` when using local Qdrant storage to avoid file-lock conflicts.)*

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

## Example API Response (`POST /query`)

**Request:**
```json
{
  "question": "What is the Minimum Holding Period under Transfer of Loan Exposures?",
  "top_k": 5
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

---

## Tech Stack

- **API Framework:** FastAPI, Uvicorn, Pydantic
- **LLM:** Google Gemini (`gemini-3.5-flash-lite`) via REST API (`httpx`)
- **Vector Store:** Qdrant (local storage)
- **Embeddings & Search:** `BAAI/bge-small-en-v1.5` + BM25 Hybrid RRF
- **Testing:** `pytest`
