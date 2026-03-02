"""FastAPI backend for the financial chatbot."""

import os
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.ingest.pipeline import run_ingestion
from src.vector.store import VectorStore
from src.graph.builder import TaxGraph
from src.retrieval.hybrid import HybridRetriever
from src.chatbot.rag import RAGChatbot


# Global app state
_vector_store: VectorStore | None = None
_graph: TaxGraph | None = None
_chatbot: RAGChatbot | None = None
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = Path(os.getenv("DATA_DIR", _PROJECT_ROOT / "data"))


def _build_index():
    """Build vector index and graph from data directory."""
    global _vector_store, _graph, _chatbot

    data_path = str(_DATA_DIR) if isinstance(_DATA_DIR, Path) else _DATA_DIR
    chunks_iter, csv_df = run_ingestion(data_path)
    chunks = list(chunks_iter)

    vs = VectorStore()
    vs.add_chunks(chunks)

    tg = TaxGraph()
    tg.build(csv_df)

    retriever = HybridRetriever(vs, tg)
    cb = RAGChatbot(
        retriever,
        llm_provider=os.getenv("LLM_PROVIDER", "ollama"),
        model=os.getenv("LLM_MODEL", "llama3.2"),
    )

    _vector_store = vs
    _graph = tg
    _chatbot = cb
    return len(chunks), len(csv_df)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: build index. Shutdown: cleanup."""
    try:
        n_chunks, n_rows = _build_index()
        print(f"Indexed {n_chunks} chunks and {n_rows} CSV rows.")
    except Exception as e:
        print(f"Index build warning: {e}. API may run with empty index.")
    yield
    # Cleanup if needed
    pass


app = FastAPI(
    title="TaxGPT Financial Chatbot API",
    description="Hybrid retrieval chatbot for tax and financial questions.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    graph_used: bool


STATIC_DIR = Path(__file__).resolve().parents[2] / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def root():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "TaxGPT Chatbot API. Use POST /query with {\"question\": \"...\"}"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """Answer a financial question using hybrid retrieval + RAG."""
    if _chatbot is None:
        return QueryResponse(
            answer="Index not ready. Check server logs.",
            sources=[],
            graph_used=False,
        )
    result = _chatbot.ask(req.question, top_k=req.top_k)
    return QueryResponse(
        answer=result["answer"],
        sources=result.get("sources", []),
        graph_used=result.get("graph_used", False),
    )
