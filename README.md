# NidusLab PDF Chatbot — *Machine Learning Essentials*

A grounded question-answering API built with **Python, FastAPI, LangChain, ChromaDB, BM25, and OpenAI**, answering strictly from `Book_pdf/Machine_Learning_Essentials.pdf` (48 pages) with exact section, page, table, and figure citations.

---

## 1. How to Run

### Prerequisites
- Python 3.11+ (tested on Python 3.14.6)
- An OpenAI API key (set in `.env`)

### Setup & Start Server
```bash
# 1. Create & activate virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
copy .env.example .env
# Edit .env and add your real OPENAI_API_KEY

# 4. Run the FastAPI server
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

> **Note:** Pre-extracted tables (`artifacts/tables.json`), figure descriptions (`artifacts/figures.json`), and unified chunks (`artifacts/all_chunks.json`) are committed in `artifacts/`, so the app runs **without requiring a Vision model at runtime**. Only `OPENAI_API_KEY` (for embeddings + chat completions) is needed.

### Call the API
```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"Which algorithms are slow to scale to big data?\"}"
```

Response format:
```json
{
  "answer": "The algorithms that are slow to scale to big data are k-nearest neighbours and Kernel SVM.",
  "sources": [
    {
      "section": "A.1 Algorithm Selection Guide",
      "page": 47,
      "type": "table",
      "label": "Table A.1.1"
    }
  ]
}
```

### Run the 20-Question Evaluation Suite
```bash
python scripts/evaluate.py
```

---

## 2. Main Design Choices

### Models & Vector Store Used
- **Embeddings:** OpenAI `text-embedding-3-small`
- **Vector Store:** `ChromaDB` (`langchain-chroma`, persisted in `artifacts/chroma_db/`)
- **Keyword Search:** `BM25Okapi` (`rank-bm25`), combined with ChromaDB via **Reciprocal Rank Fusion (RRF)** (`k=6`)
- **Chat & Tool Calling LLM:** OpenAI `gpt-4o-mini` (`temperature=0`, JSON output)
- **Offline Vision Extraction:** `gpt-4o-mini` (tables) and `gpt-4o` with `detail="high"` (figures)

### Handling Tables (15 Tables)
- The textbook uses LaTeX `booktabs` tables (horizontal top/mid/bottom rules, no vertical borders). Default `pdfplumber` table extraction missed 6 tables (including `Table A.1.1` on p. 47) and shifted columns on `Table 3.5.1` (p. 18).
- **Solution:** We locate each table using its caption (`Table X.Y.Z`) and horizontal rules (`app/extractors.py`), render a full-width `200 DPI` PNG crop with PyMuPDF alongside the clipped raw text, and convert each table into clean GitHub-flavored Markdown cached in `artifacts/tables.json`. Every table stays unsplit as a single chunk (`type="table"`).

### Making Figures Searchable (18 Figures)
- All 18 figures are vector drawings rendered directly into PDF pages (not embedded image files).
- **Solution:** We locate all 18 `Figure X.Y.Z` captions, render each unique figure page at `180 DPI` with PyMuPDF, extract the full multi-line caption from text blocks, and generate structured textual descriptions using `gpt-4o` (`detail="high"`) focusing strictly on the target figure (nodes, split thresholds, leaf outcomes, axis labels, and curve trends). Descriptions are saved with their captions in `artifacts/figures.json` so they are searchable via both semantic and keyword retrieval (`type="figure"`).

### Chunking Strategy (`chunk_size=800`, `chunk_overlap=120`)
- Cover (`p. 1`) and Table of Contents (`p. 3–4`) are excluded to prevent TOC dot-leader noise.
- Prose text is split using LangChain's `RecursiveCharacterTextSplitter` with **`chunk_size=800` characters** (~130–160 words) and **`chunk_overlap=120` characters**:
  - Definitions and explanations in this textbook average 300–700 characters, so 800 characters captures a complete concept without diluting the embedding across unrelated subtopics.
  - 120 characters of overlap preserves sentence continuity across splits.
- **Tables (15), Figures (18), Numbered Formulas (4), and Worked Examples (10) are never split in half**—each is stored intact as its own dedicated chunk (`190` chunks total).

### Handling Maths & Calculations
- Split-fraction equations (`Bayes' theorem` on p. 11 and `Sigmoid` on p. 20) are normalized into explicit single-line division notation (`app/pdf_parser.py`).
- Arithmetic is **not** performed by the LLM: `app/math_engine.py` provides a safe Python `ast` + `math` evaluator (`safe_calculate()`), exposed to the LLM via OpenAI function calling (`python_calculate` in `app/rag_chain.py`) so calculations run deterministically in Python.

### Grounding & "I Don't Know" Guard
- The prompt restricts answers strictly to retrieved chunks. Instead of letting the LLM write page numbers or section names freely, it outputs `used_chunk_indices` and Python maps those indices directly to verified chunk metadata (`section`, `page`, `type`, `label`). When no chunk answers the question, `used_chunk_indices` is `[]` and `sources` is `[]`.

---

## 3. What Does Not Work Well Yet (Honest Limitations)
1. **Inline text from vector plots still appears in prose chunks:** Axis tick labels (e.g., `0.0 0.2 ... 1.4`) inside vector figures are extracted as plain characters on prose pages, adding slight text noise.
2. **Unnumbered inline equations:** Only the 4 numbered equations (`(2.2.1)`, `(2.3.1)`, `(3.1.1)`, `(4.1.1)`) are tagged as `type="formula"`; inline formulas without equation numbers remain inside `type="text"` chunks.
3. **Top-k retrieval cap (`k=6`):** A broad question spanning more than 6 distinct chunks across different chapters could miss peripheral details outside the top 6 RRF hits.
4. **Windows Application Control DLL restriction in `.venv`:** Native `.pyd` modules like `jiter` (used by `openai` SDK streaming) and PyMuPDF's `_features` were blocked by Windows Application Control on the development machine, so OpenAI Chat/Vision calls use direct HTTPS requests via `requests` rather than `ChatOpenAI` (while `OpenAIEmbeddings`, `Chroma`, `FastAPI`, and `rank-bm25` run natively).
