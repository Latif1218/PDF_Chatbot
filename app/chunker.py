"""
Smart chunking and unified LangChain Document assembly.

Notebook Mapping:
- From Cell 22 & Cell 26: Split prose text (p.2, p.5-48) with chunk_size=800, chunk_overlap=120 and accurate section tagging
- From Cell 23: Keep tables, figures, formulas, and worked examples unsplit as dedicated Documents and save artifacts/all_chunks.json
"""

import json
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKS_JSON_PATH
from app.extractors import extract_figures, extract_tables
from app.pdf_parser import (
    SectionMapper,
    build_section_catalog,
    extract_clean_pages,
    extract_formulas,
    extract_worked_examples,
    open_pdf,
)



def split_prose_pages(pages_clean: list[dict], mapper: SectionMapper) -> list[Document]:
    """Split clean textbook prose pages into overlapping LangChain Documents."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    text_docs: list[Document] = []
    for p in pages_clean:
        pg = p["page"]
        if pg in (1, 3, 4):  # Skip Cover and Table of Contents pages
            continue
        for chunk in splitter.split_text(p["text"]):
            sec = mapper.get_section_before_text(pg, p["text"], chunk[:40]) if pg >= 5 else "Preface"
            text_docs.append(
                Document(
                    page_content=f"[{sec} | PDF p.{pg}]\n{chunk}",
                    metadata={"page": pg, "section": sec, "type": "text", "label": ""},
                )
            )
    return text_docs



def build_all_documents(save_cache: bool = True) -> list[Document]:
    """Run full PDF extraction and assemble all unified LangChain Documents."""
    doc = open_pdf()
    try:
        section_entries = build_section_catalog(doc)
        mapper = SectionMapper(section_entries)
        pages_clean = extract_clean_pages(doc, mapper, save_cache=save_cache)
        tables_data = extract_tables(doc, pages_clean, mapper)
        figures_data = extract_figures(doc, pages_clean, mapper)
        formula_items = extract_formulas(pages_clean, mapper)
        worked_examples = extract_worked_examples(doc, pages_clean, mapper)
    finally:
        doc.close()

    text_docs = split_prose_pages(pages_clean, mapper)
    table_docs = [
        Document(
            page_content=f"[{t['section']} | PDF p.{t['page']} | {t['label']}]\nCaption: {t['caption']}\n\n{t['markdown']}",
            metadata={"page": t["page"], "section": t["section"], "type": "table", "label": t["label"]},
        )
        for t in tables_data
    ]
    figure_docs = [
        Document(
            page_content=f"[{f['section']} | PDF p.{f['page']} | {f['label']}]\nCaption: {f['caption']}\n\n{f['description']}",
            metadata={"page": f["page"], "section": f["section"], "type": "figure", "label": f["label"]},
        )
        for f in figures_data
    ]
    formula_docs = [
        Document(
            page_content=f"[{eq['section']} | PDF p.{eq['page']} | Formula {eq['equation_id']}]\n{eq['text']}",
            metadata={"page": eq["page"], "section": eq["section"], "type": "formula", "label": ""},
        )
        for eq in formula_items
    ]
    example_docs = [
        Document(
            page_content=f"[{w['section']} | PDF p.{w['page']}]\n{w['text']}",
            metadata={"page": w["page"], "section": w["section"], "type": "text", "label": ""},
        )
        for w in worked_examples
    ]

    all_docs = text_docs + table_docs + figure_docs + formula_docs + example_docs
    for i, d in enumerate(all_docs):
        d.metadata["chunk_id"] = f"chunk_{i:03d}"

    if save_cache:
        CHUNKS_JSON_PATH.write_text(
            json.dumps(
                [{"content": d.page_content, "metadata": d.metadata} for d in all_docs],
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return all_docs


def load_or_build_documents() -> list[Document]:
    """Load cached all_chunks.json for fast startup, or build from PDF if missing."""
    if CHUNKS_JSON_PATH.exists():
        raw = json.loads(CHUNKS_JSON_PATH.read_text(encoding="utf-8"))
        if raw:
            return [Document(page_content=item["content"], metadata=item["metadata"]) for item in raw]
    return build_all_documents(save_cache=True)
