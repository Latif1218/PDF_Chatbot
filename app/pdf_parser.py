"""
PDF loading, section mapping, text cleaning, formula extraction, and worked-example extraction.

Notebook Mapping:
- From Cell 4 & Cell 6: Open PDF safely with PyMuPDF and extract per-page raw text
- From Cell 7 & Cell 8: Build numbered section catalog from TOC and page-level section mapping
- From Cell 13, Cell 21 & Cell 26: Exact label-based and position-based section resolution
- From Cell 19: Clean running headers/book page numbers and normalize split-fraction formulas
- From Cell 20: Extract numbered equations (type="formula")
- From Cell 21: Extract intact Worked Example blocks
"""

import json
import re
from pathlib import Path
import pymupdf

from app.config import PAGES_CLEAN_PATH, PDF_PATH



def open_pdf(pdf_path: Path = PDF_PATH) -> pymupdf.Document:
    """Open the textbook PDF and raise a clear error if it is missing or unreadable."""
    if not pdf_path.exists() or not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        raise RuntimeError(f"Cannot read PDF file {pdf_path}: {exc}") from exc
    if len(doc) == 0:
        raise RuntimeError(f"PDF file {pdf_path} has 0 pages.")
    return doc



def build_section_catalog(doc: pymupdf.Document) -> list[dict]:
    """Convert PDF TOC entries into numbered sections (e.g., '7.1 Decision Trees', 'A.1 ...')."""
    section_entries = []
    chapter_idx = 0
    sec_idx = 0
    chap_label = ""

    for level, title, page in doc.get_toc():
        if level == 1:
            chapter_idx += 1
            sec_idx = 0
            chap_label = "A" if chapter_idx == 10 else str(chapter_idx)
            section_entries.append({"page": page, "level": 1, "section": f"{chap_label}. {title}"})
        elif level == 2:
            if title.strip().lower() == "exercises":
                sec_name = f"{chap_label}. Exercises"
            else:
                sec_idx += 1
                sec_name = f"{chap_label}.{sec_idx} {title}"
            section_entries.append({"page": page, "level": 2, "section": sec_name})

    return section_entries



class SectionMapper:
    """Maps pages, Table/Figure/Equation labels, and text positions to exact section names."""

    def __init__(self, section_entries: list[dict]):
        self.section_entries = section_entries
        self.l1_chapters = [e for e in section_entries if e["level"] == 1]
        self.l2_sections = [e for e in section_entries if e["level"] == 2]
        self.chapter_pages = {e["page"] for e in self.l1_chapters}

    def get_section_for_page(self, page_num: int) -> str:
        """From Cell 8: Fallback page-level section lookup."""
        if page_num == 1:
            return "Cover"
        if page_num == 2:
            return "Preface"
        if page_num in (3, 4):
            return "Contents"
        on_page = [e["section"] for e in self.l2_sections if e["page"] == page_num]
        if on_page:
            return on_page[0]
        before = [e["section"] for e in self.l2_sections if e["page"] < page_num]
        return before[-1] if before else "Unknown"

    def get_section_from_label(self, label: str, fallback_page: int) -> str:
        """From Cell 13: Map 'Table 3.5.1' / 'Figure 7.1.1' / 'Equation 4.1.1' via number prefix."""
        m = re.search(r"((?:A|\d+)\.\d+)\.\d+", label)
        if m:
            prefix = m.group(1) + " "
            for e in self.l2_sections:
                if e["section"].startswith(prefix):
                    return e["section"]
        return self.get_section_for_page(fallback_page)

    def _get_active_chapter_prefix(self, page_num: int) -> str:
        """From Cell 26: Return the active chapter prefix ('1'..'9' or 'A') for a given page."""
        active = [e["section"].split(".")[0] for e in self.l1_chapters if e["page"] <= page_num]
        return active[-1] if active else ""

    def get_section_before_text(self, page_num: int, page_text: str, marker: str) -> str:
        """From Cell 21 & Cell 26: Resolve the active section immediately preceding `marker`."""
        if page_num <= 4:
            return self.get_section_for_page(page_num)
        before = page_text[: page_text.find(marker)] if marker and marker in page_text else page_text
        chap = self._get_active_chapter_prefix(page_num)
        # Use [ \t]+ (not \s+) so plot axis ticks like '1.4\nError' are never mistaken for headings.
        headings = re.findall(r"^((?:A|\d+)\.\d+)[ \t]+[A-Za-z][^\n]+", before, re.M)
        for num in reversed(headings):
            if num.split(".")[0] == chap:
                for e in self.l2_sections:
                    if e["section"].startswith(num + " "):
                        return e["section"]
        if page_num in self.chapter_pages:
            return self.get_section_for_page(page_num)
        prev = [e["section"] for e in self.l2_sections if e["page"] < page_num]
        return prev[-1] if prev else self.get_section_for_page(page_num)



def clean_page_text(pg: int, text: str, chapter_pages: set[int]) -> str:
    """Strip running headers/book page numbers and normalize split-fraction formulas."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    if lines and re.match(r"^\d{1,2}$", lines[-1].strip()):
        lines.pop()
    if pg not in chapter_pages:
        while lines and (
            re.match(r"^\d{1,2}$", lines[0].strip())
            or re.match(r"^(?:CHAPTER|APPENDIX|\d+\.\d+|A\.\d+)\s+[A-Z0-9\s–\-]+$", lines[0].strip())
        ):
            if lines[0].strip().isupper() or re.match(r"^\d{1,2}$", lines[0].strip()):
                lines.pop(0)
            else:
                break
    cleaned = "\n".join(lines).strip()
    cleaned = re.sub(
        r"P\(hypothesis \| evidence\) = P\(evidence \| hypothesis\) × P\(hypothesis\)\s+P\(evidence\)\s*\.",
        "P(hypothesis | evidence) = [P(evidence | hypothesis) × P(hypothesis)] / P(evidence).",
        cleaned,
    )
    cleaned = re.sub(
        r"sigmoid\(z\) =\s+1\s+1 \+ e−z\s*\.",
        "sigmoid(z) = 1 / (1 + e^(-z)).",
        cleaned,
    )
    return cleaned


def extract_clean_pages(
    doc: pymupdf.Document, mapper: SectionMapper, save_cache: bool = True
) -> list[dict]:
    """Extract and clean text for all 48 PDF pages."""
    pages_clean = [
        {"page": i, "text": clean_page_text(i, page.get_text("text"), mapper.chapter_pages)}
        for i, page in enumerate(doc, start=1)
    ]
    if save_cache:
        PAGES_CLEAN_PATH.write_text(
            json.dumps(pages_clean, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return pages_clean



def extract_formulas(pages_clean: list[dict], mapper: SectionMapper) -> list[dict]:
    """Extract all numbered equations (e.g., (2.2.1), (4.1.1)) with surrounding context."""
    formula_items = []
    for p in pages_clean:
        lines = p["text"].splitlines()
        for i, ln in enumerate(lines):
            m = re.match(r"^\((\d+\.\d+\.\d+)\)$", ln.strip())
            if m:
                eq_num = m.group(1)
                sec = mapper.get_section_from_label(f"Equation {eq_num}", p["page"])
                context = "\n".join(lines[max(0, i - 4) : min(len(lines), i + 2)]).strip()
                formula_items.append(
                    {
                        "page": p["page"],
                        "section": sec,
                        "type": "formula",
                        "label": "",
                        "equation_id": f"({eq_num})",
                        "text": context,
                    }
                )
    return formula_items



def extract_worked_examples(
    doc: pymupdf.Document, pages_clean: list[dict], mapper: SectionMapper
) -> list[dict]:
    """Extract every 'Worked Example:' block intact so it is never split across chunks."""
    worked_examples = []
    for p in pages_clean:
        pg = p["page"]
        blocks = doc[pg - 1].get_text("blocks")
        for idx, b in enumerate(blocks):
            title = b[4].strip()
            if title.startswith("Worked Example:") and idx + 1 < len(blocks):
                body = blocks[idx + 1][4].strip().replace("\n", " ")
                worked_examples.append(
                    {
                        "page": pg,
                        "section": mapper.get_section_before_text(pg, p["text"], title),
                        "type": "text",
                        "label": "",
                        "title": title,
                        "text": f"{title}\n{body}",
                    }
                )
    return worked_examples
