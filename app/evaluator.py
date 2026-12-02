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


if __name__ == "__main__":
    report = run_evaluation()
    print("\n" + "=" * 60)
    print("CLAUSEGUARD EVALUATION SUMMARY")
    print("=" * 60)
    for k, v in report["summary"].items():
        print(f"{k}: {v}")
    