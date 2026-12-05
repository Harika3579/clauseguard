import json
import re
import time
from pathlib import Path
from app.citation_utils import has_valid_citation_syntax
from app.agent_router import AgentRouter
from app.config import settings
from app.ingestion import ingest_directory


def run_evaluation(
    eval_path: Path = settings.eval_set_path,
    output_path: Path = Path("data/eval_results.json"),
    delay_seconds: float = 13.0,
) -> dict:
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {eval_path}")

    with eval_path.open("r", encoding="utf-8") as f:
        eval_cases: list[dict] = json.load(f)

    chunks = ingest_directory(settings.raw_pdfs_dir)
    router = AgentRouter(chunks)

    total = len(eval_cases)
    answerable_total = 0
    trap_total = 0

    doc_hits = 0
    page_hits = 0
    route_correct = 0
    refusal_correct = 0
    citation_present = 0

    detailed_results: list[dict] = []

    for idx, case in enumerate(eval_cases, start=1):
        question = case["question"]
        expected_route = case["expected_route"]
        expected_source = case.get("expected_source")
        expected_page = case.get("expected_page")

        response = router.answer(question, top_k=settings.top_k)

        is_route_match = response.route == expected_route
        if is_route_match:
            route_correct += 1

        doc_hit = False
        page_hit = False
        normalized_answer = (response.answer.replace("\u3010", "[").replace("\u3011", "]").replace("\u202f", " ").replace("\xa0", " "))
        has_inline_citation = has_valid_citation_syntax(response.answer)

        if expected_route == "grounded_rag":
            answerable_total += 1
            retrieved_sources = [c.source_file for c in response.citations]
            retrieved_pairs = [(c.source_file, c.page_number) for c in response.citations]

            doc_hit = expected_source in retrieved_sources
            page_hit = (expected_source, expected_page) in retrieved_pairs

            if doc_hit:
                doc_hits += 1
            if page_hit:
                page_hits += 1
            if response.route == "grounded_rag" and has_inline_citation:
                citation_present += 1
        else:
            trap_total += 1
            if response.route == "insufficient_evidence":
                refusal_correct += 1

        detailed_results.append(
            {
                "id": case["id"],
                "question": question,
                "expected_route": expected_route,
                "actual_route": response.route,
                "route_match": is_route_match,
                "doc_hit": doc_hit if expected_route == "grounded_rag" else None,
                "page_hit": page_hit if expected_route == "grounded_rag" else None,
                "has_inline_citation": has_inline_citation if expected_route == "grounded_rag" else None,
                "answer_preview": response.answer[:220],
            }
        )
        print(f"[{idx}/{total}] {case['id']} -> expected={expected_route}, actual={response.route}")

        if idx < total:
            time.sleep(delay_seconds)

    summary = {
        "total_cases": total,
        "answerable_cases": answerable_total,
        "trap_cases": trap_total,
        "overall_routing_accuracy": round(route_correct / total, 4) if total else 0.0,
        "document_hit_rate_at_k": round(doc_hits / answerable_total, 4) if answerable_total else 0.0,
        "page_hit_rate_at_k": round(page_hits / answerable_total, 4) if answerable_total else 0.0,
        "inline_citation_rate": round(citation_present / answerable_total, 4) if answerable_total else 0.0,
        "trap_refusal_accuracy": round(refusal_correct / trap_total, 4) if trap_total else 0.0,
    }

    report = {"summary": summary, "results": detailed_results}
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report

def _reciprocal_rank(retrieved_pairs: list[tuple[str, int]], target: tuple[str, int]) -> float:
    for rank, pair in enumerate(retrieved_pairs, start=1):
        if pair == target:
            return 1.0 / rank
    return 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def run_retrieval_ablation(
    eval_path: Path = settings.eval_set_path,
    output_path: Path = Path("data/ablation_results.json"),
    top_k: int = settings.top_k,
) -> dict:
    """Compare BM25-only, Dense-only (BGE), and Hybrid RRF on retrieval metrics + latency."""
    from qdrant_client import QdrantClient, models
    from app.qdrant_retriever import DENSE_MODEL, SPARSE_MODEL

    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {eval_path}")

    with eval_path.open("r", encoding="utf-8") as f:
        eval_cases = [c for c in json.load(f) if c.get("expected_route") == "grounded_rag"]

    chunks = ingest_directory(settings.raw_pdfs_dir)
    ablation_collection = f"{settings.qdrant_collection}_ablation"

    client = QdrantClient(path=str(settings.qdrant_path))
    try:
        if client.collection_exists(ablation_collection):
            client.delete_collection(ablation_collection)

        client.create_collection(
            collection_name=ablation_collection,
            vectors_config={
                "dense": models.VectorParams(size=384, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

        import uuid
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id)),
                vector={
                    "dense": models.Document(text=chunk.text, model=DENSE_MODEL),
                    "sparse": models.Document(text=chunk.text, model=SPARSE_MODEL),
                },
                payload={
                    "chunk_id": chunk.chunk_id,
                    "source_file": chunk.source_file,
                    "page_number": chunk.page_number,
                },
            )
            for chunk in chunks
        ]
        for i in range(0, len(points), 64):
            client.upsert(collection_name=ablation_collection, points=points[i : i + 64])

        modes = ("bm25_only", "dense_only", "hybrid_rrf")
        summary: dict[str, dict] = {}
        prefetch_limit = max(top_k * 3, 12)

        for mode in modes:
            doc_hits = 0
            page_hits = 0
            mrr_sum = 0.0
            latencies_ms: list[float] = []

            for case in eval_cases:
                query = case["question"]
                target_doc = case["expected_source"]
                target_page = (case["expected_source"], case["expected_page"])

                t0 = time.perf_counter()
                if mode == "bm25_only":
                    res = client.query_points(
                        collection_name=ablation_collection,
                        query=models.Document(text=query, model=SPARSE_MODEL),
                        using="sparse",
                        limit=top_k,
                        with_payload=True,
                    )
                elif mode == "dense_only":
                    res = client.query_points(
                        collection_name=ablation_collection,
                        query=models.Document(text=query, model=DENSE_MODEL),
                        using="dense",
                        limit=top_k,
                        with_payload=True,
                    )
                else:
                    res = client.query_points(
                        collection_name=ablation_collection,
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
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                pairs = [
                    (p.payload.get("source_file"), int(p.payload.get("page_number", 1)))
                    for p in res.points
                    if p.payload
                ]
                docs = [src for src, _ in pairs]

                if target_doc in docs:
                    doc_hits += 1
                if target_page in pairs:
                    page_hits += 1
                mrr_sum += _reciprocal_rank(pairs, target_page)

            n = len(eval_cases) or 1
            summary[mode] = {
                "doc_hit_rate": round(doc_hits / n, 4),
                "page_hit_rate": round(page_hits / n, 4),
                "mrr": round(mrr_sum / n, 4),
                "p50_latency_ms": _percentile(latencies_ms, 50),
                "p95_latency_ms": _percentile(latencies_ms, 95),
            }

        client.delete_collection(ablation_collection)
    finally:
        client.close()

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    ablation = run_retrieval_ablation()
    print("\n" + "=" * 60)
    print("3-WAY RETRIEVAL ABLATION (BM25 vs DENSE vs HYBRID RRF)")
    print("=" * 60)
    for mode, metrics in ablation.items():
        print(f"{mode:12s} -> {metrics}")
    