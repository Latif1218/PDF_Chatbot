"""
Configuration and environment setup for the NidusLab PDF Chatbot.

Notebook Mapping:
- From Cell 2: Project directory paths (BASE_DIR, PDF_PATH, ARTIFACTS_DIR)
- From Cell 3: Secure environment & OpenAI API key loading (.env)
- From Cell 22 & Cell 24: Chunking and model configuration constants
"""

import os
from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / "Book_pdf" / "Machine_Learning_Essentials.pdf"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
TABLES_IMG_DIR = ARTIFACTS_DIR / "tables_img"
FIGURES_IMG_DIR = ARTIFACTS_DIR / "figures_img"
CHROMA_DIR = ARTIFACTS_DIR / "chroma_db"

TABLES_JSON_PATH = ARTIFACTS_DIR / "tables.json"
FIGURES_JSON_PATH = ARTIFACTS_DIR / "figures.json"
PAGES_CLEAN_PATH = ARTIFACTS_DIR / "pages_clean.json"
CHUNKS_JSON_PATH = ARTIFACTS_DIR / "all_chunks.json"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_IMG_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_IMG_DIR.mkdir(parents=True, exist_ok=True)


ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip()
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", "gpt-4o").strip()
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
CHROMA_COLLECTION_NAME = "ml_essentials"


def validate_config(require_pdf: bool = False) -> None:
    """Validate required runtime credentials and optional PDF readability."""
    if not OPENAI_API_KEY:
        raise RuntimeError(
            f"OPENAI_API_KEY is missing. Please set it in environment variables or {ENV_PATH}."
        )
    if require_pdf and (not PDF_PATH.exists() or not PDF_PATH.is_file()):
        raise FileNotFoundError(f"PDF file not found or unreadable at: {PDF_PATH}")
