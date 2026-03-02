"""Run evaluation against the chatbot."""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingest.pipeline import run_ingestion
from src.vector.store import VectorStore
from src.graph.builder import TaxGraph
from src.retrieval.hybrid import HybridRetriever
from src.chatbot.rag import RAGChatbot


def load_questions(path: str = None) -> list[dict]:
    path = path or os.path.join(os.path.dirname(__file__), "questions.json")
    with open(path) as f:
        return json.load(f)


def run_eval(data_dir: str = "data", questions_path: str = None, verbose: bool = True):
    """Build index, run all questions, report results."""
    questions = load_questions(questions_path)
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), data_dir)

    chunks_iter, csv_df = run_ingestion(data_dir)
    chunks = list(chunks_iter)
    vs = VectorStore()
    vs.add_chunks(chunks)
    tg = TaxGraph()
    tg.build(csv_df)
    retriever = HybridRetriever(vs, tg)
    chatbot = RAGChatbot(retriever)

    results = []
    for i, q in enumerate(questions):
        question = q["question"]
        expected_source = q.get("expected_source", "")
        expected_type = q.get("expected_type", "")

        out = chatbot.ask(question)
        answer = out["answer"]
        sources = out.get("sources", [])
        graph_used = out.get("graph_used", False)

        source_names = [s.get("source", "") for s in sources if s.get("source")]

        results.append({
            "question": question,
            "answer": answer[:500],
            "expected_source": expected_source,
            "expected_type": expected_type,
            "sources_used": source_names,
            "graph_used": graph_used,
        })

        if verbose:
            print(f"\n--- Q{i+1}: {question} ---")
            print(f"Expected: {expected_source} ({expected_type})")
            print(f"Sources: {source_names}, Graph: {graph_used}")
            print(f"Answer: {answer[:300]}...")

    return results


if __name__ == "__main__":
    run_eval()
