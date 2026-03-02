"""Entry point: build index and run chatbot (CLI or API)."""

import argparse
import os
import sys

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def build_index(data_dir: str = "data"):
    """Build vector index and graph from data."""
    from src.ingest.pipeline import run_ingestion
    from src.vector.store import VectorStore
    from src.graph.builder import TaxGraph

    chunks_iter, csv_df = run_ingestion(data_dir)
    chunks = list(chunks_iter)

    print(f"Loaded {len(chunks)} chunks, {len(csv_df)} CSV rows.")

    vs = VectorStore()
    vs.add_chunks(chunks)
    print("Vector index built.")

    tg = TaxGraph()
    tg.build(csv_df)
    print(f"Graph built: {tg.g.number_of_nodes()} nodes, {tg.g.number_of_edges()} edges.")

    return vs, tg


def cli_chat(vs, tg):
    """Interactive CLI chat."""
    from src.retrieval.hybrid import HybridRetriever
    from src.chatbot.rag import RAGChatbot

    retriever = HybridRetriever(vs, tg)
    chatbot = RAGChatbot(retriever)
    print("Chatbot ready. Type 'quit' to exit.\n")

    while True:
        try:
            q = input("You: ").strip()
            if not q or q.lower() == "quit":
                break
            result = chatbot.ask(q)
            print(f"\nBot: {result['answer']}\n")
        except KeyboardInterrupt:
            break


def run_api(data_dir: str = "data"):
    """Start FastAPI server."""
    import uvicorn
    os.environ["DATA_DIR"] = data_dir
    uvicorn.run("src.chatbot.api:app", host="0.0.0.0", port=8000, reload=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cli", "api", "build"], default="api")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    if args.mode == "api":
        run_api(args.data_dir)
        return

    vs, tg = build_index(args.data_dir)

    if args.mode == "build":
        print("Build complete. Run with --mode cli or --mode api.")
        return

    if args.mode == "cli":
        cli_chat(vs, tg)


if __name__ == "__main__":
    main()
