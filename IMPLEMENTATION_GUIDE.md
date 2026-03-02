# TaxGPT Financial Chatbot — Implementation Guide

## Overview

You need to build a chatbot that answers financial questions using **three dataset types**: CSV, PDF, and PPT. The key differentiator is combining **vector-based** and **graph-based** approaches for retrieval.

---

## Your Datasets (Summary)

| Dataset | Type | Content |
|---------|------|---------|
| `tax_data.csv` | Structured | ~5,000 rows: Taxpayer Type, Tax Year, Income Source, Deduction Type, State, Income, Deductions, Taxable Income, Tax Rate, Tax Owed |
| `i1040gi.pdf` | Unstructured | IRS Form 1040 Instructions (114 pages) — filing requirements, line instructions, schedules, standard deduction amounts |
| `usc26@118-78.pdf` | Unstructured | US Code Title 26 (Internal Revenue Code) — tax law sections, legislative references |
| `MIC_3e_Ch11.ppt` | Unstructured | Financial presentation (likely Microeconomics Ch11) — requires PPT extraction |

---

## Architecture: Hybrid Retrieval Approach

The assignment explicitly requires **both**:
1. **Vector-based** — semantic search (embeddings, similarity)
2. **Graph-based** — relationship understanding (entities, connections)

### Suggested Hybrid Design

```
User Query → Query Router/Classifier
                    ↓
    ┌───────────────┼───────────────┐
    ↓               ↓               ↓
 Vector Search   Graph Traversal   Hybrid Fusion
 (semantic)      (relationships)   (combine results)
    ↓               ↓               ↓
    └───────────────┼───────────────┘
                    ↓
            RAG / LLM Answer Generation
```

---

## Implementation Clues by Component

### 1. Data Ingestion & Processing

**CSV (`tax_data.csv`)**
- Columns: `Taxpayer Type`, `Tax Year`, `Transaction Date`, `Income Source`, `Deduction Type`, `State`, `Income`, `Deductions`, `Taxable Income`, `Tax Rate`, `Tax Owed`
- Use **pandas** to load and clean
- For graph: Each row = relationship between entities (e.g., `Taxpayer Type → Income Source`, `State → Deduction Type`)
- For vector: Create textual descriptions per row, e.g., *"Individual in CA with Salary income and Charitable Contributions deduction owed $X in 2022"*

**PDF (i1040gi.pdf, usc26.pdf)**
- Use **PyMuPDF** (fitz) or **pdfplumber** — both free
- Chunk by section/page (e.g., 500–1000 tokens per chunk) with overlap
- Preserve metadata: source file, page number, section title
- Consider **RecursiveCharacterTextSplitter** (LangChain) for smarter chunking

**PPT (MIC_3e_Ch11.ppt)**
- Use **python-pptx** to extract text from slides
- Or **unoconv** / **LibreOffice** headless to convert PPT → PDF → text
- Chunk by slide or by logical section

### 2. Vector-Based Retrieval

**Embeddings**
- **sentence-transformers** (e.g., `all-MiniLM-L6-v2`) — free, local
- Or **OpenAI Embeddings** (requires API key) — better quality but not fully "free"

**Vector Store**
- **ChromaDB** — simple, in-memory/persistent, free
- **FAISS** — fast similarity search
- **Qdrant** — if you want a server-based option

**Indexing**
- Embed all chunks (CSV-derived text + PDF text + PPT text)
- Store with metadata for source attribution

### 3. Graph-Based Retrieval

**Why a graph?**
- CSV has relationships: `Taxpayer Type ↔ Income Source`, `State ↔ Deduction Type`, `Income Source ↔ Deduction Type`
- PDF/IRC has hierarchical structure: Code Section → Subsection → Definition
- Enables queries like: *"Which deduction types are most common for Corporations in CA?"*

**Graph DB / Framework**
- **Neo4j** (free community edition) — full graph DB
- **NetworkX** — lightweight, in-memory, no setup
- **LangChain Graph** abstractions — if using LangChain

**Graph Schema (CSV)**
```
(Node) Taxpayer_Type ←→ (Node) Income_Source  [from rows]
(Node) State ←→ (Node) Deduction_Type
(Node) Tax_Year ←→ (Node) Taxpayer_Type
... + aggregate stats (avg tax rate, total income by type)
```

**Graph Schema (PDF/IRC)**
- Sections as nodes, "references" / "related to" as edges
- Or: Topic → Definition → Example

### 4. Hybrid Retrieval Logic

1. **Query classification**: Is the query about structured data (CSV) or unstructured (forms, law)?
2. **Dual retrieval**:
   - Vector: Top-K similar chunks from all sources
   - Graph: Traverse from detected entities (e.g., "Individual", "CA", "charitable") to related nodes
3. **Fusion**: Combine and re-rank results (e.g., reciprocal rank fusion, or weighted scoring)
4. **Context assembly**: Pass top chunks + graph subgraph to LLM

### 5. LLM / Answer Generation

- **Ollama** with `llama3` or `mistral` — free, local
- **LangChain** or **LlamaIndex** — orchestration, RAG pipelines
- **Structured output**: Consider asking for citations (which source, which chunk)

---

## Tech Stack Recommendation

| Component | Tool |
|-----------|------|
| PDF parsing | PyMuPDF / pdfplumber |
| PPT parsing | python-pptx |
| Embeddings | sentence-transformers |
| Vector DB | ChromaDB |
| Graph | NetworkX (simplest) or Neo4j |
| LLM | Ollama (local) or OpenAI API |
| Framework | LangChain or LlamaIndex |
| Backend | FastAPI (simple REST API for chatbot) |
| Tests | pytest + evaluation dataset (see below) |

---

## Evaluation Dataset (Required)

Create `evaluation_questions.json` with questions and expected answers/types:

```json
[
  {"question": "What is the standard deduction for single filers in 2023?", "expected_source": "i1040gi.pdf", "expected_type": "definition"},
  {"question": "What was the average tax rate for Corporations in CA in 2022?", "expected_source": "tax_data.csv", "expected_type": "aggregation"},
  {"question": "Which deduction types can Individuals claim?", "expected_source": "hybrid", "expected_type": "relationship"}
]
```

Include at least 10–15 questions covering:
- Unstructured (PDF/IRC)
- Structured (CSV aggregation)
- Hybrid (graph + vector)

---

## Project Structure Suggestion

```
taxgpt-chatbot/
├── README.md                 # Setup, usage, design rationale
├── requirements.txt
├── .env.example              # API keys if used
├── data/
│   ├── tax_data.csv
│   ├── i1040gi.pdf
│   ├── usc26@118-78.pdf
│   └── MIC_3e_Ch11.ppt
├── src/
│   ├── ingest/
│   │   ├── csv_loader.py
│   │   ├── pdf_loader.py
│   │   └── ppt_loader.py
│   ├── vector/
│   │   ├── embeddings.py
│   │   └── store.py
│   ├── graph/
│   │   ├── schema.py
│   │   └── builder.py
│   ├── retrieval/
│   │   ├── hybrid.py
│   │   └── fusion.py
│   └── chatbot/
│       ├── rag.py
│       └── api.py
├── evaluation/
│   ├── questions.json
│   └── run_eval.py
├── tests/
└── demo.py                   # CLI or simple UI
```

---

## README Design Rationale Template

Document in your README:

1. **Why hybrid?** — Vector captures semantic similarity; graph captures entity relationships and aggregations.
2. **Chunking strategy** — Size, overlap, metadata preserved.
3. **Graph schema** — What nodes/edges, what queries they support.
4. **Fusion approach** — How you combine vector + graph results.
5. **Limitations** — e.g., PPT extraction quality, scale of PDFs.

---

## Quick Start Checklist

- [ ] Copy datasets into `data/` folder
- [ ] Install: `sentence-transformers`, `chromadb`, `networkx`, `pypdf`/`pymupdf`, `python-pptx`, `langchain`, `fastapi`, `ollama` or `openai`
- [ ] Build ingestion pipeline for all 3 formats
- [ ] Build vector index + graph from ingested data
- [ ] Implement hybrid retrieval
- [ ] Add RAG with LLM
- [ ] Create evaluation dataset + run tests
- [ ] Record 3–5 min demo
- [ ] Invite `BE.assignment@taxgpt.com` to private repo

---

## Sample Queries to Support

| Query | Primary Source | Retrieval Type |
|-------|----------------|----------------|
| "What is the 2023 standard deduction for married filing jointly?" | i1040gi.pdf | Vector |
| "How much did Individuals in California pay in taxes in 2022?" | tax_data.csv | Graph + aggregation |
| "What deductions are related to education?" | All | Graph (Income Source ↔ Deduction) + Vector |
| "Explain Section 22 of the Internal Revenue Code" | usc26.pdf | Vector |
| "Compare tax rates between Partnerships and Corporations" | tax_data.csv | Graph |

---

Good luck with the implementation. Focus on clean code, clear design rationale in the README, and a solid evaluation to demonstrate accuracy.
