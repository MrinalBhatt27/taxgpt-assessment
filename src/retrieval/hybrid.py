"""Hybrid retrieval: vector + graph fusion."""

from typing import Optional

from src.vector.store import VectorStore
from src.graph.builder import TaxGraph


class HybridRetriever:
    """Combines vector-based semantic search with graph-based relationship retrieval."""

    def __init__(self, vector_store: VectorStore, graph: TaxGraph):
        self.vector_store = vector_store
        self.graph = graph

    def retrieve(self, query: str, top_k: int = 5, use_graph: bool = True) -> dict:
        """
        Retrieve relevant context from both vector store and graph.
        Returns fused context for RAG.
        """
        # Vector search
        vector_results = self.vector_store.search(query, top_k=top_k)

        # Graph query
        graph_summary = None
        if use_graph and self.graph.g.number_of_nodes() > 0:
            graph_summary = self.graph.query(query)

        # Fusion: combine vector chunks + graph summary
        context_parts = []

        for r in vector_results:
            content = r.get("content", "")
            meta = r.get("metadata", {})
            source = meta.get("source", "unknown")
            page = meta.get("page", "")
            cite = f"[Source: {source}"
            if page:
                cite += f", page {page}"
            cite += "]"
            context_parts.append(f"{content}\n{cite}")

        if graph_summary:
            context_parts.append(f"[From tax data graph] {graph_summary}")

        combined_context = "\n\n---\n\n".join(context_parts) if context_parts else ""

        return {
            "context": combined_context,
            "vector_results": vector_results,
            "graph_summary": graph_summary,
        }
