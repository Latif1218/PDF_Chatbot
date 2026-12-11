# System Architecture

This project has two pipelines: **(1) Offline Ingestion** (turning `Machine_Learning_Essentials.pdf` into 190 metadata-tagged chunks) and **(2) Online Query Answering** (turning a `POST /ask` question into a grounded answer with exact citations).

---

## 1. How the PDF Becomes Chunks (Ingestion Pipeline)

```mermaid
flowchart TD
    PDF["Machine_Learning_Essentials.pdf (48 pages)"] --> TOC["app/pdf_parser.py: Read TOC & map numbered sections"]
    PDF --> TXT["app/pdf_parser.py: Clean page text & fix split-fraction equations"]
    PDF --> TBL["app/extractors.py: Locate 15 tables -> PNG crops -> Markdown (tables.json)"]
    PDF --> FIG["app/extractors.py: Locate 18 figures -> 180 DPI PNGs -> gpt-4o descriptions (figures.json)"]

    TXT --> FRM["4 numbered formulas (type: formula)"]
    TXT --> WEX["10 Worked Examples (unsplit text)"]
    TXT --> SPL["app/chunker.py: RecursiveCharacterTextSplitter (800 chars, 120 overlap) -> 143 prose chunks"]

    TOC --> CHK["app/chunker.py: Assemble 190 unified LangChain Documents (all_chunks.json)"]
    TBL --> CHK
    FIG --> CHK
    FRM --> CHK
    WEX --> CHK
    SPL --> CHK

    CHK --> VEC["app/retriever.py: OpenAI text-embedding-3-small -> ChromaDB (artifacts/chroma_db)"]
    CHK --> BM["app/retriever.py: Tokenize -> BM25Okapi keyword index"]
```

### Chunk Breakdown (`190` total)
| Content Type | Count | Splitting Rule | Metadata `type` |
| :--- | :---: | :--- | :--- |
| Prose text (`p. 2`, `p. 5–48`) | 143 | `chunk_size=800`, `chunk_overlap=120` (skips cover `p. 1` & TOC `p. 3–4`) | `text` |
| Worked Examples | 10 | Never split (kept intact per example block) | `text` |
| Tables (`Table 1.2.1` – `Table A.1.1`) | 15 | Never split (full Markdown table + caption) | `table` |
| Figures (`Figure 1.5.1` – `Figure 9.3.1`) | 18 | Never split (full Vision description + caption) | `figure` |
| Numbered Formulas (`(2.2.1)` – `(4.1.1)`) | 4 | Never split (equation + surrounding context) | `formula` |

---

## 2. How a Question Becomes an Answer (Query Pipeline)

```mermaid
flowchart LR
    Q["POST /ask {question}"] --> VAL{"app/main.py: Non-empty?"}
    VAL -- No --> ERR["HTTP 400 Bad Request"]
    VAL -- Yes --> RET["app/retriever.py: Hybrid Search (ChromaDB top-10 + BM25 top-10 -> RRF top-6)"]
    RET --> LLM["app/rag_chain.py: gpt-4o-mini with numbered chunks [0..5]"]
    LLM -- "Needs arithmetic" --> CALC["app/math_engine.py: safe_calculate() via Python AST"]
    CALC --> LLM
    LLM --> OUT{"Found in chunks?"}
    OUT -- No --> IDK["Return 'I don't know...' with sources: []"]
    OUT -- Yes --> SRC["Map used_chunk_indices -> verified metadata (section, page, type, label)"]
    SRC --> RES["HTTP 200 {answer, sources}"]
```

---

## 3. Module Map

| Module | Responsibility |
| :--- | :--- |
| [app/config.py](app/config.py) | Paths, `.env` loading, chunk/model constants, config validation |
| [app/pdf_parser.py](app/pdf_parser.py) | Safe PDF loading, `SectionMapper`, header/formula cleaning, formula & worked-example extraction |
| [app/extractors.py](app/extractors.py) | Table bbox detection, Vision Markdown conversion, figure rendering & descriptions with JSON cache |
| [app/chunker.py](app/chunker.py) | Prose splitting and unified 190-chunk `Document` assembly |
| [app/retriever.py](app/retriever.py) | Persistent ChromaDB store + BM25 keyword search fused with Reciprocal Rank Fusion |
| [app/math_engine.py](app/math_engine.py) | Whitelisted Python `ast` + `math` expression evaluator |
| [app/rag_chain.py](app/rag_chain.py) | Grounded prompt, OpenAI tool-calling loop, deterministic source attribution |
| [app/main.py](app/main.py) | FastAPI app (`GET /health`, `POST /ask`), input validation, and error handling |
