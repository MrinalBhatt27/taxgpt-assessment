# TaxGPT Financial Chatbot Assessment

**Candidate:** Mrinal Bhatt  
**Position:** Sr Back-End Engineer (US/Canada)  
**LinkedIn:** [Mrinal Bhatt](https://www.linkedin.com/in/mrinalbhatt27/)  
**Repository:** [https://github.com/MrinalBhatt27/taxgpt-assessment](https://github.com/MrinalBhatt27/taxgpt-assessment)

---

## Overview

A chatbot that answers financial and tax questions using **hybrid retrieval**: vector-based semantic search + graph-based relationship understanding across CSV, PDF, and PPT datasets.

---

## Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place datasets in data/ folder
#    - tax_data.csv
#    - i1040gi.pdf
#    - usc26@118-78.pdf
#    - MIC_3e_Ch11.ppt (or .pptx)

# 4. Install and run Ollama (for local LLM)
#    Download from https://ollama.ai
#    ollama run llama3.2

# 5. Start the API
python main.py --mode api

# 6. Open http://localhost:8000 in browser
```

---

## Usage

### API Mode (Recommended)
```bash
python main.py --mode api
```
- Web UI at `http://localhost:8000`
- API: `POST /query` with `{"question": "...", "top_k": 5}`

### CLI Mode
```bash
python main.py --mode cli
```
- Interactive chat in terminal

### Build Index Only
```bash
python main.py --mode build
```

### Run Evaluation
```bash
python evaluation/run_eval.py
```

### Run Tests
```bash
pytest tests/ -v
```

---

## Design Rationale

### Why Hybrid Retrieval?

- **Vector-based search** captures semantic similarity. Questions like *"What is the standard deduction?"* match Form 1040 instruction chunks even when phrasing differs.
- **Graph-based retrieval** captures entity relationships in structured data. Queries like *"Compare tax rates for Corporations vs Partnerships in CA"* benefit from traversing `TaxpayerType ↔ DeductionType ↔ State` edges and aggregate stats.

### Chunking Strategy

- **CSV**: Rows grouped into batches of 10, converted to natural language descriptions (e.g., *"Individual in CA with Salary income and Charitable Contributions deduction..."*).
- **PDF**: 800-token chunks with 100-token overlap. Page numbers preserved for citations.
- **PPT**: One chunk per slide; long slides split at 1500 characters.

### Graph Schema

Nodes: `TaxpayerType`, `IncomeSource`, `DeductionType`, `State`, `TaxYear`  
Edges: Co-occurrence in records, with attributes `count`, `total_income`, `total_tax`, `tax_rates`.

Enables queries: *"Which deductions do Corporations claim?"*, *"Average tax rate for Individuals in Texas?"*.

### Fusion Approach

1. Run vector search (top-K similar chunks).
2. Extract entities from query; query graph for relevant aggregations.
3. Concatenate vector context + graph summary as RAG context.
4. Pass to LLM with system prompt to answer only from context and cite sources.

### Limitations

- **PPT**: Legacy `.ppt` requires LibreOffice for conversion. `.pptx` works with `python-pptx`.
- **LLM**: Default is Ollama (local). Set `OPENAI_API_KEY` for OpenAI.
- **Scale**: Large PDFs increase index build time; ChromaDB handles ~10K chunks efficiently.

---

## Project Structure

```
taxgpt-assessment/
├── README.md
├── requirements.txt
├── main.py                 # Entry point
├── data/                   # Datasets (tax_data.csv, PDFs, PPT)
├── src/
│   ├── ingest/             # CSV, PDF, PPT loaders
│   ├── vector/             # ChromaDB + sentence-transformers
│   ├── graph/              # NetworkX knowledge graph
│   ├── retrieval/          # Hybrid retriever
│   └── chatbot/            # RAG + FastAPI
├── evaluation/             # Questions + run_eval.py
├── tests/
└── static/                 # Web UI
```

---

## Tech Stack

| Component    | Tool                    |
|-------------|-------------------------|
| PDF parsing | PyMuPDF                 |
| PPT parsing | python-pptx             |
| Embeddings  | sentence-transformers   |
| Vector DB   | ChromaDB                |
| Graph       | NetworkX                |
| LLM         | Ollama (default) / OpenAI |
| API         | FastAPI                 |

---

## Datasets

| Dataset       | Type        | Description                                  |
|---------------|-------------|----------------------------------------------|
| tax_data.csv  | Structured  | ~5,000 tax records (type, income, deductions)|
| i1040gi.pdf   | Unstructured| IRS Form 1040 Instructions                   |
| usc26@118-78.pdf | Unstructured | US Code Title 26                          |
| MIC_3e_Ch11.ppt | Unstructured | Financial presentation                   |

---

## Evaluation

`evaluation/questions.json` contains 11 test questions across:
- PDF/definition (e.g., standard deduction)
- CSV/aggregation (e.g., average tax rate by type)
- Hybrid/relationship (e.g., deduction types for entities)

Run `python evaluation/run_eval.py` to execute and review answers.

---

## Submission

- Private GitHub repository
- Invite `BE.assignment@taxgpt.com` as collaborator
