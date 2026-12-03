# ClauseGuard — Citation-Verified RBI Regulatory RAG System

ClauseGuard is a Retrieval-Augmented Generation (RAG) system built for Indian financial and Reserve Bank of India (RBI) regulatory circulars. It combines **hybrid retrieval (dense + sparse BM25 with RRF)**, **strict inline citation verification**, and **out-of-scope trap refusal** to prevent hallucinations on compliance queries.

---

## Key Features

- **Hybrid Retrieval (Qdrant):** Combines `BAAI/bge-small-en-v1.5` dense embeddings with BM25 sparse search using Reciprocal Rank Fusion (RRF) across **1,453 chunks** indexed from RBI Master Directions, Master Circulars, and Press Releases.
- **Hallucination & Trap Refusal:** Routes out-of-scope or unsupported queries (e.g., GST, Section 80C, SEBI rules, or missing circulars) to `insufficient_evidence` instead of guessing.
- **Inline Citation Enforcement:** Requires grounded responses to cite exact source PDFs and page numbers (`[source_file.pdf, p. X]`) with verification checks.
- **Resilient LLM Client:** Calls `gemini-3.5-flash-lite` via `httpx` with `x-goog-api-key` header auth, deterministic generation (`temperature=0.0`), and exponential backoff retries for transient `429`/`5xx` errors.
- **Automated Evaluation & Testing:** Includes a 30-case regulatory benchmark (`data/eval_set.json`) and a zero-LLM-cost `pytest` suite (`tests/test_pipeline.py`).

---

## Evaluation Results (30-Case Benchmark)

Evaluated using `python -m app.evaluator` on 22 answerable RBI compliance queries and 8 out-of-scope trap queries:

| Metric | Score | Details |
| :--- | :---: | :--- |
| **Document Hit Rate @ k** | **100.0%** (`1.0000`) | 22 / 22 answerable queries retrieved the exact source PDF |
| **Page Hit Rate @ k** | **100.0%** (`1.0000`) | 22 / 22 answerable queries retrieved the exact target page |
| **Trap Refusal Accuracy** | **100.0%** (`1.0000`) | 8 / 8 out-of-scope traps safely refused with zero hallucinations |
| **Overall Routing Accuracy** | **86.7%** (`0.8667`) | 26 / 30 cases routed accurately (`grounded_rag` vs `insufficient_evidence`) |
| **Inline Citation Rate** | **81.8%** (`0.8182`) | 18 / 22 answerable cases (100% of answered responses passed citation checks) |

---

## Project Structure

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
│   ├── main.py             # Application entry point / CLI or API server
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

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file (or export in your shell):
```bash
export GEMINI_API_KEY="your_api_key_here"
export GEMINI_MODEL="gemini-3.5-flash-lite"
```

### 3. Run the 30-Case Evaluation
```bash
python -m app.evaluator
```

### 4. Run Unit & Pipeline Tests
```bash
python -m pytest -v tests/test_pipeline.py
```

---

## Tech Stack

- **LLM:** Google Gemini (`gemini-3.5-flash-lite`) via REST API (`httpx`)
- **Vector Store:** Qdrant (local storage)
- **Embeddings & Search:** `BAAI/bge-small-en-v1.5` + BM25 Hybrid RRF
- **Testing:** `pytest`
