import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from app.config import settings
from app.schemas import Citation, DocumentChunk

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"


class QdrantHybridRetriever:
    """Persistent local Qdrant hybrid retriever combining dense BGE embeddings and sparse BM25 via RRF."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        path: Path = settings.qdrant_path,
        collection_name: str = settings.qdrant_collection,
    ):
        self.path = Path(path)
        self.collection_name = collection_name
        self.client = QdrantClient(path=str(self.path))
        self._index_chunks(chunks)
    def close(self) -> None:
        if getattr(self, "client", None) is not None:
            try:
                self.client.close()
            except Exception:
                pass

    def __enter__(self) -> "QdrantHybridRetriever":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=384,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

    def _index_chunks(self, chunks: list[DocumentChunk]) -> None:
        self._ensure_collection()
        if not chunks:
            return

        points: list[models.PointStruct] = []
        for chunk in chunks:
            # Deterministic UUID derived from chunk_id so re-ingestion stays idempotent
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": models.Document(text=chunk.text, model=DENSE_MODEL),
                        "sparse": models.Document(text=chunk.text, model=SPARSE_MODEL),
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "source_file": chunk.source_file,
                        "page_number": chunk.page_number,
                        "text": chunk.text,
                    },
                )
            )

        batch_size = 64
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
            )

    def retrieve(self, query: str, top_k: int = 5) -> list[Citation]:
        prefetch_limit = max(top_k * 3, 12)
        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=models.Document(text=query, model=DENSE_MODEL),
                    using="dense",
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=models.Document(text=query, model=SPARSE_MODEL),
                    using="sparse",
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        citations: list[Citation] = []
        for point in results.points:
            payload = point.payload or {}
            full_text = payload.get("text", "")
            excerpt = " ".join(full_text.split())[:260]
            citations.append(
                Citation(
                    chunk_id=payload.get("chunk_id", str(point.id)),
                    source_file=payload.get("source_file", "unknown.pdf"),
                    page_number=int(payload.get("page_number", 1)),
                    score=round(float(point.score or 0.0), 4),
                    excerpt=excerpt,
                )
            )
        return citations