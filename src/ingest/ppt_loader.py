"""Load and chunk PowerPoint presentations for vector indexing."""

from pathlib import Path
from typing import Iterator
import logging

from .models import Chunk, DocumentMetadata

logger = logging.getLogger(__name__)


def load_ppt(path: str | Path) -> Iterator[Chunk]:
    """
    Load .pptx file and yield text chunks per slide.
    For .ppt (legacy), attempts LibreOffice conversion to PDF, then falls back to PyMuPDF.
    """
    path = Path(path)
    source = path.name
    suffix = path.suffix.lower()

    if suffix == ".pptx":
        yield from _load_pptx(path, source)
    elif suffix == ".ppt":
        yield from _load_legacy_ppt(path, source)
    else:
        raise ValueError(f"Unsupported PPT format: {suffix}")


def _load_pptx(path: Path, source: str) -> Iterator[Chunk]:
    """Load .pptx using python-pptx."""
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
    except ImportError:
        logger.warning("python-pptx not installed. Skipping PPT file.")
        return

    prs = Presentation(path)

    for slide_num, slide in enumerate(prs.slides, 1):
        parts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                parts.append(shape.text.strip())

        if not parts:
            continue

        text = "\n".join(parts)
        if len(text) > 2000:
            # Split long slides
            for i in range(0, len(text), 1500):
                chunk_text = text[i : i + 1500]
                if chunk_text.strip():
                    yield Chunk(
                        content=chunk_text,
                        metadata=DocumentMetadata(
                            source=source,
                            source_type="ppt",
                            page=slide_num,
                            doc_id=f"ppt_{source}_{slide_num}_{i // 1500}",
                        ),
                    )
        else:
            yield Chunk(
                content=text,
                metadata=DocumentMetadata(
                    source=source,
                    source_type="ppt",
                    page=slide_num,
                    doc_id=f"ppt_{source}_{slide_num}",
                ),
            )


def _load_legacy_ppt(path: Path, source: str) -> Iterator[Chunk]:
    """
    Load .ppt (legacy format) by converting to PDF via LibreOffice, then extracting.
    Falls back to skipping with a warning if LibreOffice is not available.
    """
    import subprocess
    import tempfile

    try:
        import fitz
    except ImportError:
        logger.warning("PyMuPDF not installed. Cannot process legacy .ppt")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        pdf_path = tmpdir / "converted.pdf"

        try:
            result = subprocess.run(
                [
                    "soffice",
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    str(tmpdir),
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
        except FileNotFoundError:
            logger.warning(
                "LibreOffice not found. Install LibreOffice to process .ppt files. Skipping %s",
                source,
            )
            return

        if result.returncode != 0 or not pdf_path.exists():
            logger.warning("LibreOffice conversion failed for %s. Skipping.", source)
            return

        for chunk in _pdf_to_chunks(pdf_path, source):
            yield chunk


def _pdf_to_chunks(pdf_path: Path, source: str) -> Iterator[Chunk]:
    """Extract chunks from a PDF (used for converted .ppt)."""
    import fitz

    doc = fitz.open(pdf_path)
    for page_num in range(len(doc)):
        text = doc[page_num].get_text()
        if text.strip():
            yield Chunk(
                content=text.strip(),
                metadata=DocumentMetadata(
                    source=source,
                    source_type="ppt",
                    page=page_num + 1,
                    doc_id=f"ppt_{source}_{page_num + 1}",
                ),
            )
    doc.close()
