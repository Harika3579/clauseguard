from fastapi import FastAPI, HTTPException

from app.agent_router import AgentRouter
from app.config import settings
from app.ingestion import ingest_directory
from app.schemas import DocumentChunk, IngestResponse, QueryRequest, QueryResponse

app = FastAPI(
    title="ClauseGuard",
    description="Grounded RAG API for querying RBI regulatory circulars with citations and refusal guards.",
    version="0.1.0",
)

chunks: list[DocumentChunk] = []
router: AgentRouter | None = None
@app.get("/")
def root():
    return {"status": "ok", "service": "ClauseGuard API", "docs": "/docs"}

@app.on_event("startup")
def startup_event() -> None:
    global chunks, router
    if settings.raw_pdfs_dir.exists():
        chunks = ingest_directory(settings.raw_pdfs_dir)
        router = AgentRouter(chunks)


@app.get("/health")
def health() -> dict[str, str | int]:
    return {
        "status": "ok",
        "loaded_chunks": len(chunks),
        "model": settings.gemini_model,
    }


@app.post("/ingest", response_model=IngestResponse)
def ingest_pdfs() -> IngestResponse:
    global chunks, router
    if not settings.raw_pdfs_dir.exists():
        raise HTTPException(status_code=404, detail="raw_pdfs directory not found")

    pdf_files = sorted(settings.raw_pdfs_dir.glob("*.pdf"))
    chunks = ingest_directory(settings.raw_pdfs_dir)
    global router
    if router is not None and hasattr(router.retriever, "client"):
        router.retriever.client.close()
        router = None

    router = AgentRouter(chunks)

    return IngestResponse(
        files_processed=len(pdf_files),
        total_chunks=len(chunks),
        sample_chunk=chunks[0] if chunks else None,
    )


@app.post("/query", response_model=QueryResponse)
def query_circulars(payload: QueryRequest) -> QueryResponse:
    if router is None:
        raise HTTPException(status_code=503, detail="Index not initialized. Call /ingest first.")
    return router.answer(question=payload.question, top_k=payload.top_k)