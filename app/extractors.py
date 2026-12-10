"""
Table and Figure extractors with JSON caching so runtime queries need no Vision API calls.

Notebook Mapping:
- From Cell 9, 11, 12, 13 & 14: Detect 15 LaTeX tables, render full-width PNG crops, convert to Markdown via Vision, and cache in artifacts/tables.json
- From Cell 15, 16, 17 & 18: Detect 18 drawn figures, render 180 DPI pages, generate detailed searchable descriptions via Vision, and cache in artifacts/figures.json
"""

import base64
import json
import re
from pathlib import Path
import pdfplumber
import pymupdf
import requests

from app.config import (
    FIGURES_IMG_DIR,
    FIGURES_JSON_PATH,
    OPENAI_API_KEY,
    OPENAI_CHAT_MODEL,
    OPENAI_VISION_MODEL,
    PDF_PATH,
    TABLES_IMG_DIR,
    TABLES_JSON_PATH,
)
from app.pdf_parser import SectionMapper



def _call_openai_vision(img_path: Path, prompt: str, model: str, detail: str = "auto") -> str:
    """Send a base64 PNG image + prompt to OpenAI Chat Completions Vision API."""
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is required when cached tables/figures are absent.")
    b64 = base64.b64encode(img_path.read_bytes()).decode("utf-8")
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": model,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}", "detail": detail},
                        },
                    ],
                }
            ],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _clean_md_fence(text: str) -> str:
    """From Cell 14: Strip surrounding ```markdown ... ``` code fences if present."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:-1] if lines and lines[-1].strip() == "```" else lines[1:]
        text = "\n".join(lines).strip()
    return text



def extract_tables(
    doc: pymupdf.Document,
    pages_clean: list[dict],
    mapper: SectionMapper,
    pdf_path: Path = PDF_PATH,
) -> list[dict]:
    """Load cached tables.json or extract all 15 tables with full rows/columns preserved."""
    if TABLES_JSON_PATH.exists():
        return json.loads(TABLES_JSON_PATH.read_text(encoding="utf-8"))

  
    table_captions = []
    for p in pages_clean:
        for match in re.finditer(r"Table\s+(?:A|\d+)\.\d+\.\d+[:.].*", p["text"]):
            table_captions.append((p["page"], match.group(0).strip()))

  
    table_bboxes = []
    with pdfplumber.open(pdf_path) as pdf:
        for pg, cap in table_captions:
            page = pdf.pages[pg - 1]
            cap_words = [w for w in page.extract_words(x_tolerance=2) if w["text"].startswith("Table")]
            cap_top = cap_words[0]["top"] if cap_words else 0
            h_rules = sorted(
                [
                    l
                    for l in page.lines
                    if l["top"] > cap_top
                    and abs(l["top"] - l["bottom"]) < 2
                    and (l["x1"] - l["x0"]) > 150
                ],
                key=lambda l: l["top"],
            )
            if len(h_rules) >= 3:
                bbox = (
                    h_rules[0]["x0"] - 2,
                    h_rules[0]["top"] - 2,
                    h_rules[0]["x1"] + 2,
                    h_rules[2]["top"] + 2,
                )
            else:
                t_lines = [l for l in page.lines if l["top"] > cap_top]
                bbox = (
                    min(l["x0"] for l in t_lines) - 60,
                    min(l["top"] for l in t_lines) - 18,
                    max(l["x1"] for l in t_lines) + 20,
                    max(l["bottom"] for l in t_lines) + 15,
                )
            table_bboxes.append({"page": pg, "caption": cap, "bbox": bbox})

    
    tables_data = []
    for idx, tb in enumerate(table_bboxes, start=1):
        pg = tb["page"]
        page = doc[pg - 1]
        _, top, _, bottom = tb["bbox"]
        clip_rect = pymupdf.Rect(
            25, max(0, top - 30), page.rect.width - 25, min(page.rect.height, bottom + 10)
        )
        img_path = TABLES_IMG_DIR / f"table_{idx:02d}_p{pg}.png"
        page.get_pixmap(clip=clip_rect, dpi=200).save(img_path)
        raw_text = page.get_text("text", clip=clip_rect).strip()
        label = re.match(r"Table\s+(?:A|\d+)\.\d+\.\d+", tb["caption"]).group(0)
        section = mapper.get_section_from_label(label, pg)

        prompt = (
            "Convert the table in this image into a clean, exact GitHub-flavored Markdown table. "
            "Preserve every row, column header, and cell value accurately. "
            "Use the raw extracted text below only to verify spelling/symbols. Output ONLY the Markdown table.\n\n"
            f"Raw text:\n{raw_text}"
        )
        md = _clean_md_fence(_call_openai_vision(img_path, prompt, model=OPENAI_CHAT_MODEL))
        tables_data.append(
            {
                "id": idx,
                "page": pg,
                "section": section,
                "label": label,
                "caption": tb["caption"],
                "markdown": md,
            }
        )

    TABLES_JSON_PATH.write_text(
        json.dumps(tables_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return tables_data



def extract_figures(
    doc: pymupdf.Document, pages_clean: list[dict], mapper: SectionMapper
) -> list[dict]:
    """Load cached figures.json or render and describe all 18 figures with Vision."""
    if FIGURES_JSON_PATH.exists():
        return json.loads(FIGURES_JSON_PATH.read_text(encoding="utf-8"))

  
    figure_items = []
    for p in pages_clean:
        pg = p["page"]
        page = doc[pg - 1]
        for match in re.finditer(r"^Figure\s+((?:A|\d+)\.\d+\.\d+)\..*", p["text"], re.M):
            label = f"Figure {match.group(1)}"
            caption_line = match.group(0).strip()
            img_path = FIGURES_IMG_DIR / f"fig_p{pg:02d}.png"
            if not img_path.exists():
                page.get_pixmap(dpi=180).save(img_path)
            full_cap = caption_line
            for b in page.get_text("blocks"):
                txt = b[4].strip().replace("\n", " ")
                if txt.startswith(label + "."):
                    full_cap = txt
                    break
            figure_items.append(
                {
                    "id": len(figure_items) + 1,
                    "page": pg,
                    "section": mapper.get_section_from_label(label, pg),
                    "label": label,
                    "caption": full_cap,
                    "img_path": img_path,
                }
            )

    
    figures_data = []
    for fig in figure_items:
        prompt = (
            f"You are inspecting a textbook page containing {fig['label']}.\n"
            f"Caption: {fig['caption']}\n\n"
            f"Focus ONLY on {fig['label']} (ignore surrounding body text or other figures on the page). "
            "Provide a thorough, precise textual description of everything shown inside this figure:\n"
            "- All labels, axes, legends, annotations, and numerical values.\n"
            "- For decision trees/diagrams: list EVERY node, exact split condition/threshold, branch (yes/no or true/false), and leaf outcome.\n"
            "- For plots: describe curves, intersections, dashed lines, and key facts visible only in the figure."
        )
        desc = _call_openai_vision(
            fig["img_path"], prompt, model=OPENAI_VISION_MODEL, detail="high"
        )
        figures_data.append(
            {
                "id": fig["id"],
                "page": fig["page"],
                "section": fig["section"],
                "label": fig["label"],
                "caption": fig["caption"],
                "description": desc,
            }
        )

    FIGURES_JSON_PATH.write_text(
        json.dumps(figures_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return figures_data
