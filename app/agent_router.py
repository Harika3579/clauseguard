import httpx
import time

from app.config import settings
from app.ingestion import ingest_directory
from app.retrieval import HybridRetriever
from app.schemas import Citation, DocumentChunk, QueryResponse


class AgentRouter:
    """Routes queries into grounded cited answers or explicit refusals."""

    def __init__(self, chunks: list[DocumentChunk], retriever: HybridRetriever | None = None):
        self.chunks_by_id: dict[str, DocumentChunk] = {c.chunk_id: c for c in chunks}
        self.retriever = retriever or HybridRetriever(chunks)

    def _build_context(self, citations: list[Citation]) -> str:
        blocks: list[str] = []
        for idx, cite in enumerate(citations, start=1):
            full_chunk = self.chunks_by_id.get(cite.chunk_id)
            body = full_chunk.text if full_chunk else cite.excerpt
            blocks.append(
                f"[{idx}] Source: {cite.source_file} | Page: {cite.page_number} | Chunk: {cite.chunk_id}\n{body}"
            )
        return "\n\n".join(blocks)
    def _call_groq(self, question: str, context: str) -> str:
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")

        url = "https://api.groq.com/openai/v1/chat/completions"
        prompt = (
            "You are ClauseGuard, a strict regulatory compliance assistant for RBI circulars.\n"
            "Rules:\n"
            "1. Answer ONLY using facts explicitly present in the CONTEXT blocks below.\n"
            "2. Immediately after EVERY factual claim or sentence, add an inline citation using the exact format [source_file, p. X]—for example: [digital_lending.pdf, p. 10].\n"
            "3. Do NOT use bare numbers like [1] or 【1】 and do NOT use 【】 brackets.\n"
            "4. If the CONTEXT does not clearly contain the answer to the question, reply ONLY with: INSUFFICIENT_EVIDENCE\n\n"
            f"QUESTION:\n{question}\n\n"
            f"CONTEXT:\n{context}"
        )
        headers = {
            "Authorization": f"Bearer {settings.groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": settings.groq_model,
            "temperature": 0.1,
            "messages": [{"role": "user", "content": prompt}],
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                print(f"Groq error {resp.status_code}: {resp.text}")
                resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices", [])
        if not choices:
            return "INSUFFICIENT_EVIDENCE"
        content = choices[0].get("message", {}).get("content", "").strip()
        return content or "INSUFFICIENT_EVIDENCE"


    def _call_gemini(self, question: str, context: str) -> str:
        if not settings.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Add it to your .env file before running queries."
            )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{settings.gemini_model}:generateContent"
        )
        prompt = (
            "You are ClauseGuard, a strict regulatory compliance assistant for RBI circulars.\n"
            "Rules:\n"
            "1. Answer ONLY using facts explicitly present in the CONTEXT blocks below.\n"
            "2. Immediately after EVERY factual claim or sentence, add an inline citation using the exact format [source_file, p. X]—for example: [digital_lending.pdf, p. 10].\n"
            "3. Do NOT use bare numbers like [1] or 【1】 and do NOT use 【】 brackets.\n"
            "4. If the CONTEXT does not clearly contain the answer to the question, reply ONLY with: INSUFFICIENT_EVIDENCE\n"
            f"QUESTION:\n{question}\n\n"
            f"CONTEXT:\n{context}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        max_retries = 3
        for attempt in range(max_retries):
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    url,
                    params={"key": settings.gemini_api_key},
                    json=payload,
                )
            if resp.status_code == 429 and attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            break
            
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                url,
                params={"key": settings.gemini_api_key},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        candidates = data.get("candidates", [])
        if not candidates:
            return "INSUFFICIENT_EVIDENCE"
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
        return text or "INSUFFICIENT_EVIDENCE"

    def answer(self, question: str, top_k: int | None = None) -> QueryResponse:
        k = top_k or settings.top_k
        citations = self.retriever.retrieve(question, top_k=k)
        top_score = citations[0].score if citations else 0.0

        if not citations or top_score < settings.confidence_threshold:
            return QueryResponse(
                question=question,
                answer=(
                    "Insufficient evidence in the provided RBI circulars to answer this question reliably."
                ),
                route="insufficient_evidence",
                confidence=top_score,
                citations=citations,
            )

        context = self._build_context(citations)
        llm_output = self._call_groq(question, context)

        if "INSUFFICIENT_EVIDENCE" in llm_output:
            return QueryResponse(
                question=question,
                answer=(
                    "Insufficient evidence in the provided RBI circulars to answer this question reliably."
                ),
                route="insufficient_evidence",
                confidence=top_score,
                citations=citations,
            )

        return QueryResponse(
            question=question,
            answer=llm_output,
            route="grounded_rag",
            confidence=top_score,
            citations=citations,
        )


if __name__ == "__main__":
    loaded_chunks = ingest_directory()
    router = AgentRouter(loaded_chunks)

    sample_queries = [
        "What is the cooling-off period for a digital loan and what must the borrower pay to exit?",
        "What is the timeline for submitting an Export Declaration Form (EDF) for software service exports?",
        "What is the RBI repo rate decision from last week's MPC meeting?",
    ]

    for q in sample_queries:
        print("=" * 75)
        print("Q:", q)
        res = router.answer(q, top_k=4)
        print(f"Route: {res.route} | Top Score: {res.confidence}")
        print("Answer:\n", res.answer)