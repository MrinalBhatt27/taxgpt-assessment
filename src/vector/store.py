"""ChromaDB vector store for semantic search."""

import chromadb
from chromadb.config import Settings
from pathlib import Path
from typing import Optional

from src.ingest.models import Chunk


COLLECTION_NAME = "taxgpt_docs"
PERSIST_DIR = Path(__file__).resolve().parents[2] / "chroma_db"


class VectorStore:
    """ChromaDB-backed vector store for document chunks."""

    def __init__(self, persist_dir: Optional[Path] = None, collection: str = COLLECTION_NAME):
        self.persist_dir = persist_dir or PERSIST_DIR
        self.collection_name = collection
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )
        self._model = None

    def _get_model(self):
        if self._model is None:
            from .embeddings import get_embedding_model
            self._model = get_embedding_model()
        return self._model

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 100) -> None:
        """Index chunks into the vector store."""
        if not chunks:
            return

        model = self._get_model()
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.content for c in batch]
            ids = [c.metadata.doc_id or f"doc_{i + j}" for j, c in enumerate(batch)]
            embeddings = model.encode(texts, convert_to_numpy=True).tolist()
            metadatas = []
            for c in batch:
                m = {"source": str(c.metadata.source), "source_type": str(c.metadata.source_type)}
                if c.metadata.page is not None:
                    m["page"] = c.metadata.page
                metadatas.append(m)
            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Semantic search. Returns list of {content, metadata, score}."""
        model = self._get_model()
        query_embedding = model.encode([query], convert_to_numpy=True).tolist()

        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        out = []
        for i in range(len(results["ids"][0])):
            dist = results["distances"][0][i] if results["distances"] else 0
            score = 1 - (dist / 2)
            out.append({
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] or {},
                "score": score,
            })
        return out

    def clear(self) -> None:
        """Clear the collection."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
