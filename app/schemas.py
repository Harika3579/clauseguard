from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    source_file: str
    page_number: int
    text: str


class IngestResponse(BaseModel):
    files_processed: int
    total_chunks: int
    sample_chunk: DocumentChunk | None = None


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User question about RBI circulars")
    top_k: int = Field(default=5, ge=1, le=20)


class Citation(BaseModel):
    chunk_id: str
    source_file: str
    page_number: int
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    route: str  # "grounded_rag" | "web_fallback" | "insufficient_evidence"
    confidence: float
    citations: list[Citation] = []