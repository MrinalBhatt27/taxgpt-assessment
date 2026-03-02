"""Load and chunk PDF documents for vector indexing."""

import fitz  # PyMuPDF
from pathlib import Path
from typing import Iterator

from .models import Chunk, DocumentMetadata


CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def load_pdf(path: str | Path) -> Iterator[Chunk]:
    """
    Load PDF and yield text chunks with overlap for semantic search.
    Preserves page numbers for citation.
    """
    path = Path(path)
    source = path.name
    doc = fitz.open(path)

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()

        if not text.strip():
            continue

        # Split by paragraphs/sentences for cleaner chunks
        segments = _split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

        for i, seg in enumerate(segments):
            if not seg.strip():
                continue
            yield Chunk(
                content=seg.strip(),
                metadata=DocumentMetadata(
                    source=source,
                    source_type="pdf",
                    page=page_num + 1,
                    doc_id=f"pdf_{source}_{page_num + 1}_{i}",
                ),
            )
    doc.close()


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap if end < len(words) else len(words)

    return chunks
