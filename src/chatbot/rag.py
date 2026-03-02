"""RAG-based chatbot for financial/tax questions."""

import os
import json
import requests
from typing import Optional

from src.retrieval.hybrid import HybridRetriever


SYSTEM_PROMPT = """You are a helpful tax and financial assistant. Answer questions based ONLY on the provided context.
If the context does not contain relevant information, say so clearly. Do not make up facts.
Cite sources when possible (e.g., "According to the Form 1040 instructions..." or "From the tax data...").
Be concise and accurate."""


class RAGChatbot:
    """Chatbot that uses hybrid retrieval + LLM to answer financial questions."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_provider: str = "ollama",
        model: str = "llama3.2",
    ):
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.model = model

    def _call_ollama(self, prompt: str) -> str:
        """Call Ollama API (local)."""
        try:
            r = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=60,
            )
            r.raise_for_status()
            return r.json().get("response", "").strip()
        except Exception as e:
            return f"[Ollama error: {e}. Ensure Ollama is running: ollama run {self.model}]"

    def _call_openai(self, prompt: str) -> str:
        """Call OpenAI API."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return "[OPENAI_API_KEY not set. Set it in .env or use Ollama.]"

        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            r = client.chat.completions.create(
                model=self.model or "gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            return f"[OpenAI error: {e}]"

    def ask(self, question: str, top_k: int = 5) -> dict:
        """Answer a question using RAG."""
        retrieved = self.retriever.retrieve(question, top_k=top_k)

        context = retrieved.get("context", "")
        if not context.strip():
            context = "No relevant context found in the knowledge base."

        user_content = f"""Context from our knowledge base:

{context}

---

Question: {question}

Answer based on the context above:"""

        if self.llm_provider == "openai":
            answer = self._call_openai(user_content)
        else:
            full_prompt = f"{SYSTEM_PROMPT}\n\n{user_content}"
            answer = self._call_ollama(full_prompt)

        return {
            "answer": answer,
            "sources": [
                {
                    "content": r.get("content", "")[:200] + "...",
                    "source": r.get("metadata", {}).get("source"),
                }
                for r in retrieved.get("vector_results", [])[:3]
            ],
            "graph_used": retrieved.get("graph_summary") is not None,
        }
