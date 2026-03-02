"""Embedding model wrapper for semantic search."""

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_embedding_model() -> SentenceTransformer:
    """Load and return the sentence transformer model."""
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    """Embed a list of texts. Returns list of vectors."""
    return model.encode(texts, convert_to_numpy=True).tolist()


def embed_single(model: SentenceTransformer, text: str) -> list[float]:
    """Embed a single query text."""
    return model.encode([text], convert_to_numpy=True)[0].tolist()
