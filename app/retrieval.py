import math
import re
from collections import Counter
from rank_bm25 import BM25Okapi

from app.config import settings
from app.schemas import Citation, DocumentChunk


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 and lexical scoring."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _tfidf_cosine_scores(query_tokens: list[str], corpus_tokens: list[list[str]]) -> list[float]:
    """Lightweight NumPy/math TF-IDF cosine similarity without heavy model downloads."""
    num_docs = len(corpus_tokens)
    if num_docs == 0 or not query_tokens:
        return [0.0] * num_docs

    doc_freqs: Counter[str] = Counter()
    doc_term_counts: list[Counter[str]] = []
    for tokens in corpus_tokens:
        counts = Counter(tokens)
        doc_term_counts.append(counts)
        for term in counts:
            doc_freqs[term] += 1

    idf = {
        term: math.log((1 + num_docs) / (1 + df)) + 1.0
        for term, df in doc_freqs.items()
    }

    q_counts = Counter(query_tokens)
    q_weights = {term: cnt * idf.get(term, 1.0) for term, cnt in q_counts.items()}
    q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
    if q_norm == 0.0:
        return [0.0] * num_docs

    scores: list[float] = []
    for counts in doc_term_counts:
        d_weights = {term: cnt * idf.get(term, 1.0) for term, cnt in counts.items()}
        d_norm = math.sqrt(sum(w * w for w in d_weights.values()))
        if d_norm == 0.0:
            scores.append(0.0)
            continue

        dot = sum(q_weights[t] * d_weights.get(t, 0.0) for t in q_weights)
        scores.append(dot / (q_norm * d_norm))

    return scores


class HybridRetriever:
    """Combines BM25 lexical search and TF-IDF similarity via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, chunks: list[DocumentChunk], rrf_k: int = 60):
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.tokenized_corpus = [_tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None

    def retrieve(self, query: str, top_k: int | None = None) -> list[Citation]:
        k = top_k or settings.top_k
        if not self.chunks or self.bm25 is None:
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        bm25_scores = self.bm25.get_scores(q_tokens)
        tfidf_scores = _tfidf_cosine_scores(q_tokens, self.tokenized_corpus)

        bm25_ranks = sorted(range(len(self.chunks)), key=lambda i: bm25_scores[i], reverse=True)
        tfidf_ranks = sorted(range(len(self.chunks)), key=lambda i: tfidf_scores[i], reverse=True)

        rrf_scores = [0.0] * len(self.chunks)
        for rank_idx, doc_idx in enumerate(bm25_ranks):
            if bm25_scores[doc_idx] > 0:
                rrf_scores[doc_idx] += 1.0 / (self.rrf_k + rank_idx + 1)

        for rank_idx, doc_idx in enumerate(tfidf_ranks):
            if tfidf_scores[doc_idx] > 0:
                rrf_scores[doc_idx] += 1.0 / (self.rrf_k + rank_idx + 1)

        # Max theoretical RRF sum from two lists at rank 1 is 2 / (rrf_k + 1)
        max_possible = 2.0 / (self.rrf_k + 1)
        ranked_indices = sorted(range(len(self.chunks)), key=lambda i: rrf_scores[i], reverse=True)

        results: list[Citation] = []
        for idx in ranked_indices[:k]:
            if rrf_scores[idx] <= 0.0:
                continue
            chunk = self.chunks[idx]
            norm_score = round(min(rrf_scores[idx] / max_possible, 1.0), 4)
            excerpt = chunk.text[:240] + ("..." if len(chunk.text) > 240 else "")
            results.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    source_file=chunk.source_file,
                    page_number=chunk.page_number,
                    score=norm_score,
                    excerpt=excerpt,
                )
            )

        return results


if __name__ == "__main__":
    from app.ingestion import ingest_directory

    loaded_chunks = ingest_directory()
    retriever = HybridRetriever(loaded_chunks)

    test_questions = [
        "Export Declaration Form EDF export of services timeline",
        "Key Facts Statement cooling off period digital lending",
    ]
    for question in test_questions:
        print("=" * 70)
        print(f"Query: {question}")
        for hit in retriever.retrieve(question, top_k=3):
            print(f"  [{hit.score}] {hit.chunk_id} (p.{hit.page_number}): {hit.excerpt}")