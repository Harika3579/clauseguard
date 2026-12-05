import httpx
import time
import re
import random
from app.config import settings
from app.ingestion import ingest_directory
from app.retrieval import HybridRetriever
from app.citation_utils import normalize_text, verify_citations
from app.qdrant_retriever import QdrantHybridRetriever
from app.schemas import Citation, DocumentChunk, QueryResponse
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

CITATION_PATTERN = re.compile(r"[\[\u3010]\s*([^\[\]\u3010\u3011]+?)\s*,\s*(?:p\.?|page)\s*(\d+)\s*[\]\u3011]",flags=re.IGNORECASE)

class AgentRouter:
    """Routes queries into grounded cited answers or explicit refusals."""

    def __init__(self, chunks: list[DocumentChunk], retriever: QdrantHybridRetriever | None = None):
        self.chunks_by_id: dict[str, DocumentChunk] = {c.chunk_id: c for c in chunks}
        self.retriever = retriever or QdrantHybridRetriever(chunks) #can use HybridRetriever(chunks) if you want to use the FAISS retriever instead of Qdrant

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
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": settings.gemini_api_key,
        }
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
            "generationConfig": {"temperature": 0.0},
        }
        timeout = httpx.Timeout(connect=15.0, read=90.0, write=30.0, pool=15.0)
        max_attempts = 5
        data: dict | None = None

        for attempt in range(max_attempts):
            try:
                resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
                if resp.status_code not in RETRYABLE_STATUS_CODES:
                    resp.raise_for_status()
                    data = resp.json()
                    break

                if attempt == max_attempts - 1:
                    resp.raise_for_status()

            except (httpx.TimeoutException, httpx.TransportError):
                if attempt == max_attempts - 1:
                    raise

            delay = (2 ** attempt) + random.uniform(0.2, 0.8)
            time.sleep(delay)

        if data is None:
            with httpx.Client(timeout=httpx.Timeout(connect=15.0, read=90.0, write=30.0, pool=15.0)) as client:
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
        def _format_allowed_citations(self, citations: list) -> list[str]:
            seen: list[str] = []
            for c in citations:
                tag = f"[{normalize_text(c.source_file)}, p. {int(c.page_number)}]"
                if tag not in seen:
                    seen.append(tag)
            return seen
        if not settings.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Add it to your .env file before running queries."
            )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{settings.gemini_model}:generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": settings.gemini_api_key,
        }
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
            "generationConfig": {"temperature": 0.0},
        }
        max_attempts = 5
        for attempt in range(max_attempts):
            resp = httpx.post(url, headers=headers, json=payload, timeout=60.0)
            if resp.status_code not in RETRYABLE_STATUS_CODES:
                resp.raise_for_status()
                data = resp.json()
                return data["candidates"][0]["content"]["parts"][0]["text"]

            if attempt == max_attempts - 1:
                resp.raise_for_status()

            delay = (2 ** attempt) + random.uniform(0.2, 0.8)
            time.sleep(delay)
            
        with httpx.Client(timeout=60.0) as client:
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
        def _format_allowed_citations(self, citations: list) -> list[str]:
            seen: list[str] = []
            for c in citations:
                tag = f"[{normalize_text(c.source_file)}, p. {int(c.page_number)}]"
                if tag not in seen:
                    seen.append(tag)
            return seen
        def answer(self, question: str, top_k: int | None = None) -> QueryResponse:
            k = top_k or settings.top_k
            citations = self.retriever.retrieve(question, top_k=k)
            allowed_tags = self._format_allowed_citations(citations)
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
            llm_output = self._call_gemini(question, context)
            llm_output = normalize_text(llm_output)
            llm_output, verified_pairs, ungrounded_pairs = verify_citations(llm_output, citations)

            if (not verified_pairs or ungrounded_pairs) and citations:
                allowed_tags = ", ".join(self._format_allowed_citations(citations))
                retry_prompt = (
                    f"{question}\n\n"
                    f"Rewrite the answer using ONLY the provided context and attach inline citations "
                    f"from this exact list on every factual sentence: {allowed_tags}."
                )
                retry_raw = self._call_gemini(retry_prompt, context)
                retry_clean = normalize_text(retry_raw)
                retry_verified_answer, retry_verified, retry_ungrounded = verify_citations(
                    retry_clean, citations
                )
                # Keep the retry if it actually produces verified citations with fewer/no ungrounded tags
                if retry_verified and len(retry_ungrounded) <= len(ungrounded_pairs):
                    llm_output = retry_verified_answer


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
    try:
        for q in sample_queries:
            print("=" * 75)
            print("Q:", q)
            res = router.answer(q, top_k=4)
            print(f"Route: {res.route} | Top Score: {res.confidence}")
            print("Answer:\n", res.answer)
    finally:
        router.retriever.close()