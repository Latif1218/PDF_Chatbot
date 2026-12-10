"""
FastAPI application exposing the POST /ask endpoint for the NidusLab PDF Chatbot.

Notebook Mapping:
- From Cell 31: AskRequest/SourceItem/AskResponse Pydantic models, POST /ask route,
  empty-question validation, and error handling for LLM or unreadable-file failures
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import requests

from app.config import CHUNKS_JSON_PATH, validate_config
from app.rag_chain import TextbookQAChain

_qa_chain: TextbookQAChain | None = None
_startup_error: str | None = None


def get_qa_chain() -> TextbookQAChain:
    """Return the initialized QA chain or raise a clear HTTP error if unavailable."""
    global _qa_chain, _startup_error
    if _qa_chain is not None:
        return _qa_chain
    try:
        
        validate_config(require_pdf=not CHUNKS_JSON_PATH.exists())
        _qa_chain = TextbookQAChain()
        _startup_error = None
        return _qa_chain
    except FileNotFoundError as exc:
        _startup_error = str(exc)
        raise HTTPException(status_code=500, detail=f"PDF file error: {exc}") from exc
    except Exception as exc:
        _startup_error = str(exc)
        raise HTTPException(status_code=503, detail=f"Service initialization error: {exc}") from exc


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Pre-load the RAG pipeline on server startup without crashing on missing config."""
    try:
        get_qa_chain()
    except HTTPException:
        pass
    yield



class AskRequest(BaseModel):
    question: str = Field(..., description="User question about Machine_Learning_Essentials.pdf")


class SourceItem(BaseModel):
    section: str
    page: int
    type: str
    label: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


app = FastAPI(
    title="NidusLab PDF Chatbot",
    description="Grounded RAG + Python math chatbot for Machine_Learning_Essentials.pdf",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    """Verify server readiness and indexed chunk count."""
    if _qa_chain is None:
        return {"status": "degraded", "detail": _startup_error or "Not initialized yet"}
    return {"status": "ok", "indexed_chunks": len(_qa_chain.retriever.all_docs)}



@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest):
    """Answer a question strictly from the textbook and return exact sources."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    chain = get_qa_chain()
    try:
        return chain.ask(question)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"LLM API request failed: {exc}") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=f"Unreadable or missing file: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to process question: {exc}") from exc
