import os
import tempfile
from pathlib import Path

import streamlit as st

from app.agent_router import AgentRouter
from app.config import settings
from app.ingestion import ingest_directory
from app.retrieval import HybridRetriever
from app.schemas import DocumentChunk

st.set_page_config(
    page_title="ClauseGuard — Citation-Verified RAG",
    page_icon="🛡️",
    layout="wide",
)


def _extract_pdf_chunks(uploaded_files: list) -> list[DocumentChunk]:
    """Extract page-level chunks from uploaded PDFs using pypdf or PyMuPDF if available."""
    chunks: list[DocumentChunk] = []

    pypdf_reader = None
    fitz_mod = None
    try:
        from pypdf import PdfReader as pypdf_reader  # type: ignore
    except ImportError:
        pass

    if pypdf_reader is None:
        try:
            import fitz as fitz_mod  # type: ignore
        except ImportError:
            pass

    if pypdf_reader is None and fitz_mod is None:
        st.error("Install `pypdf` or `pymupdf` in `requirements.txt` to parse uploaded PDFs.")
        return chunks

    for uploaded in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = Path(tmp.name)

        try:
            page_texts: list[tuple[int, str]] = []
            if pypdf_reader is not None:
                reader = pypdf_reader(str(tmp_path))
                for idx, page in enumerate(reader.pages, start=1):
                    txt = (page.extract_text() or "").strip()
                    if txt:
                        page_texts.append((idx, txt))
            else:
                doc = fitz_mod.open(str(tmp_path))
                for idx, page in enumerate(doc, start=1):
                    txt = (page.get_text("text") or "").strip()
                    if txt:
                        page_texts.append((idx, txt))
                doc.close()

            chunk_size = 900
            overlap = 150
            for page_num, text in page_texts:
                start = 0
                c_idx = 0
                while start < len(text):
                    piece = text[start : start + chunk_size].strip()
                    if piece:
                        chunks.append(
                            DocumentChunk(
                                chunk_id=f"{uploaded.name}::p{page_num}::c{c_idx}",
                                source_file=uploaded.name,
                                page_number=page_num,
                                text=piece,
                            )
                        )
                        c_idx += 1
                    if start + chunk_size >= len(text):
                        break
                    start += max(1, chunk_size - overlap)
        finally:
            tmp_path.unlink(missing_ok=True)

    return chunks


@st.cache_resource(show_spinner="Indexing RBI regulatory documents...")
def load_rbi_router() -> AgentRouter:
    chunks = ingest_directory(settings.raw_pdfs_dir)
    router = AgentRouter(chunks)
    router.retriever = HybridRetriever(chunks)
    return router


def build_custom_router(chunks: list[DocumentChunk]) -> AgentRouter:
    router = AgentRouter(chunks)
    router.retriever = HybridRetriever(chunks)
    return router


def render_evidence(citations: list) -> None:
    if not citations:
        st.info("No supporting evidence chunks returned.")
        return

    st.subheader("Exact Evidence & Page References")
    for idx, cite in enumerate(citations, start=1):
        source_file = getattr(cite, "source_file", "unknown.pdf")
        page_number = getattr(cite, "page_number", "?")
        chunk_id = getattr(cite, "chunk_id", f"chunk-{idx}")
        score = getattr(cite, "score", None)
        excerpt = getattr(cite, "excerpt", "")

        header = f"{idx}. `{source_file}` — **Page {page_number}** (`{chunk_id}`)"
        if score is not None:
            header += f" · score: `{score}`"

        with st.expander(header, expanded=(idx == 1)):
            st.write(excerpt)


def main() -> None:
    # Ensure Streamlit secrets populate os.environ if present
    if "GEMINI_API_KEY" in st.secrets and not os.environ.get("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

    st.title("🛡️ ClauseGuard")
    st.caption("Citation-verified regulatory & document Q&A with BM25 + TF-IDF RRF retrieval and out-of-scope refusal.")

    with st.sidebar:
        st.header("Mode & Sources")
        mode = st.radio(
            "Select corpus",
            ["RBI Circulars (Benchmark Corpus)", "Upload Custom PDFs"],
        )
        top_k = st.slider("Retrieved evidence chunks (top_k)", min_value=3, max_value=10, value=5)

        uploaded_pdfs = None
        if mode == "Upload Custom PDFs":
            uploaded_pdfs = st.file_uploader(
                "Upload one or more PDF files",
                type=["pdf"],
                accept_multiple_files=True,
            )

    active_router: AgentRouter | None = None

    if mode == "RBI Circulars (Benchmark Corpus)":
        active_router = load_rbi_router()
        st.markdown("**Try a sample query:**")
        c1, c2, c3 = st.columns(3)
        sample_query = ""
        if c1.button("Minimum Holding Period (TLE)"):
            sample_query = "What is the Minimum Holding Period requirement under Transfer of Loan Exposures?"
        if c2.button("Digital Lending Cooling-Off"):
            sample_query = "What does RBI specify regarding the cooling-off period in digital lending?"
        if c3.button("Out-of-Scope Trap (GST)"):
            sample_query = "What are the penalties for delayed filing of GST GSTR-3B returns?"
    else:
        if uploaded_pdfs:
            file_sig = tuple((f.name, f.size) for f in uploaded_pdfs)
            if st.session_state.get("uploaded_sig") != file_sig:
                with st.spinner("Chunking and indexing uploaded PDFs..."):
                    custom_chunks = _extract_pdf_chunks(uploaded_pdfs)
                    if custom_chunks:
                        st.session_state["custom_router"] = build_custom_router(custom_chunks)
                        st.session_state["uploaded_sig"] = file_sig
                        st.session_state["chunk_count"] = len(custom_chunks)
            active_router = st.session_state.get("custom_router")
            if active_router is not None:
                st.success(f"Indexed {st.session_state.get('chunk_count', 0)} chunks across {len(uploaded_pdfs)} PDF(s).")
        else:
            st.info("Upload at least one PDF from the sidebar to query your document with page-level evidence.")

    query = st.text_input(
        "Ask a question",
        value=sample_query if mode == "RBI Circulars (Benchmark Corpus)" and "sample_query" in locals() else "",
        placeholder="Ask a specific question about the indexed documents...",
    )

    if st.button("Run Query", type="primary") or (
        mode == "RBI Circulars (Benchmark Corpus)" and "sample_query" in locals() and sample_query
    ):
        if not active_router:
            st.warning("Please upload a PDF first.")
            return
        if not query.strip():
            st.warning("Enter a question before running.")
            return

        with st.spinner("Retrieving evidence and generating verified response..."):
            result = active_router.answer(query.strip(), top_k=top_k)

        route = result.get("route") if isinstance(result, dict) else getattr(result, "route", "unknown")
        answer = result.get("answer") if isinstance(result, dict) else getattr(result, "answer", "")
        citations = result.get("citations") if isinstance(result, dict) else getattr(result, "citations", [])

        st.markdown(f"**Route:** `{route}`")
        st.markdown("### Answer")
        st.write(answer)

        render_evidence(citations)


if __name__ == "__main__":
    main()