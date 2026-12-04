import pytest
from app.ingestion import ingest_directory
from app.agent_router import AgentRouter
from app.citation_utils import verify_citations
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="module")
def chunks():
    return ingest_directory()


@pytest.fixture(scope="module")
def router(chunks):
    return AgentRouter(chunks)


def test_ingestion_produces_valid_chunks(chunks):
    assert len(chunks) > 0
    sample = chunks[0]
    assert sample.source_file.endswith(".pdf")
    assert sample.page_number >= 1
    assert len(sample.text.strip()) > 20


def test_retriever_hits_expected_document(router):
    hits = router.retriever.retrieve(
        "What is the Minimum Holding Period under Transfer of Loan Exposures?",
        top_k=5,
    )
    assert len(hits) > 0
    sources = [h.source_file for h in hits]
    assert any("86MDLOANEXPOSURES" in s for s in sources)
def test_trap_query_refuses_without_hallucinating(router, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-ci-key")
    monkeypatch.setattr("app.config.settings.gemini_api_key", "dummy-ci-key", raising=False)
    monkeypatch.setattr("app.agent_router.settings.gemini_api_key", "dummy-ci-key", raising=False)

    # Prevent any real network call if the query reaches the LLM step
    for method_name in ("_call_gemini", "call_gemini", "_generate", "generate"):
        if hasattr(router, method_name):
            monkeypatch.setattr(
                router,
                method_name,
                lambda *args, **kwargs: "Insufficient evidence in the provided RBI circulars.",
            )

    response = router.answer(
        "What are the penalties for delayed filing of GST GSTR-3B returns?",
        top_k=5,
    )
    route = response.get("route") if isinstance(response, dict) else response.route
    assert route == "insufficient_evidence"

from types import SimpleNamespace
from app.citation_utils import verify_citations


def test_citation_verification_logic():
    retrieved = [
        SimpleNamespace(
            source_file="MD18KYCF6E92C82E1E1419D87323E3869BC9F13.pdf",
            page_number=16,
        )
    ]

    valid = "The KYC policy has four elements [MD18KYCF6E92C82E1E1419D87323E3869BC9F13.pdf, p. 16]."
    cleaned, verified, ungrounded = verify_citations(valid, retrieved)
    assert len(verified) == 1
    assert len(ungrounded) == 0
    assert "[MD18KYCF6E92C82E1E1419D87323E3869BC9F13.pdf, p. 16]" in cleaned

    hallucinated = "The KYC policy has four elements [MD18KYCF6E92C82E1E1419D87323E3869BC9F13.pdf, p. 99]."
    cleaned_bad, verified_bad, ungrounded_bad = verify_citations(hallucinated, retrieved)
    assert len(verified_bad) == 0
    assert len(ungrounded_bad) == 1
    assert "p. 99" not in cleaned_bad

def test_api_health_endpoint():
    client = TestClient(app)
    resp = client.get("/health")  # update to "/" if your health route is root
    assert resp.status_code == 200