import re
from pathlib import Path
from pypdf import PdfReader

from app.config import settings
from app.schemas import DocumentChunk


def clean_page_text(raw_text: str) -> str:
    """Collapse broken line-wraps and redundant spaces while keeping text readable."""
    if not raw_text:
        return ""
    text = raw_text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    return text.strip()


def split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping chunks without cutting words in half."""
    if not text:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Try not to cut mid-word or mid-sentence if we aren't at the end
        if end < text_len:
            sentence_break = text.rfind(". ", start + chunk_size // 2, end)
            space_break = text.rfind(" ", start + chunk_size // 2, end)
            if sentence_break != -1:
                end = sentence_break + 1
            elif space_break != -1:
                end = space_break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def ingest_pdf_file(
    pdf_path: Path,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[DocumentChunk]:
    """Extract text page-by-page from a single PDF and return tagged DocumentChunks."""
    reader = PdfReader(str(pdf_path))
    chunks: list[DocumentChunk] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        cleaned = clean_page_text(page.extract_text() or "")
        if not cleaned:
            continue

        page_chunks = split_text_with_overlap(cleaned, chunk_size, chunk_overlap)
        for chunk_idx, chunk_text in enumerate(page_chunks, start=1):
            chunk_id = f"{pdf_path.stem}::p{page_idx}::c{chunk_idx}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    source_file=pdf_path.name,
                    page_number=page_idx,
                    text=chunk_text,
                )
            )

    return chunks


def ingest_directory(pdf_dir: Path = settings.raw_pdfs_dir) -> list[DocumentChunk]:
    """Ingest all PDFs in a folder in deterministic filename order."""
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    all_chunks: list[DocumentChunk] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        all_chunks.extend(ingest_pdf_file(pdf_path))
    return all_chunks


if __name__ == "__main__":
    chunks = ingest_directory()
    print(f"Total chunks extracted: {len(chunks)}")
    for sample in chunks[:3]:
        print("-" * 60)
        print(f"ID: {sample.chunk_id} | File: {sample.source_file} | Page: {sample.page_number}")
        print(sample.text[:300] + ("..." if len(sample.text) > 300 else ""))