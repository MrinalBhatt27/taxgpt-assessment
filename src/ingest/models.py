"""Shared models for ingested documents."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class DocumentMetadata:
    """Metadata for a document chunk."""

    source: str
    source_type: str  # csv, pdf, ppt
    page: Optional[int] = None
    doc_id: Optional[str] = None


@dataclass
class Chunk:
    """A text chunk ready for embedding and storage."""

    content: str
    metadata: DocumentMetadata

    def to_dict(self) -> dict:
        return {
            "content": self.content,
            "source": self.metadata.source,
            "source_type": self.metadata.source_type,
            "page": self.metadata.page,
            "doc_id": self.metadata.doc_id,
        }
