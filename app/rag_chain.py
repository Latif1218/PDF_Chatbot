"""
Grounded RAG + Python-calculator QA pipeline returning exact answers and verified sources.

Notebook Mapping:
- From Cell 28: CALC_TOOL schema, grounded SYSTEM_PROMPT (polished using Cell 29/30 findings),
  and the OpenAI tool-calling loop in TextbookQAChain.ask()
"""

import json
import requests

from app.config import OPENAI_API_KEY, OPENAI_CHAT_MODEL
from app.math_engine import safe_calculate
from app.retriever import HybridRetriever


CALC_TOOL = {
    "type": "function",
    "function": {
        "name": "python_calculate",
        "description": (
            "Evaluate a mathematical expression accurately in Python using the book's formula or numbers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Valid Python math expression, e.g. '40 + 2.1 * 70 - 1.5 * 5'",
                }
            },
            "required": ["expression"],
        },
    },
}


SYSTEM_PROMPT = (
    "You are a strict textbook assistant for 'Machine Learning Essentials'. "
    "Answer ONLY using the numbered context chunks provided.\n"
    "Rules:\n"
    "1. If the answer is NOT in the context, say clearly that you don't know because it is not in the book, "
    "and set used_chunk_indices to [].\n"
    "2. If the question is based on a false premise or misconception, correct it clearly and also state what "
    "the book actually says does have that property (e.g., if ridge does not set weights to zero, add that lasso does).\n"
    "3. For any numerical calculation, ALWAYS call the python_calculate tool first—never do arithmetic in your head—"
    "and include the explicit step-by-step working (e.g., '40 + 2.1 * 70 - 1.5 * 5 = 179.5') in your answer.\n"
    "4. Reply strictly in JSON with keys: 'answer' (string) and 'used_chunk_indices' (list of integer chunk indices used)."
)


class TextbookQAChain:
    """End-to-end grounded RAG chain combining HybridRetriever, OpenAI tool-calling, and safe_calculate."""

    def __init__(self, retriever: HybridRetriever | None = None, model: str = OPENAI_CHAT_MODEL):
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is required to run TextbookQAChain.")
        self.retriever = retriever or HybridRetriever()
        self.model = model

    def ask(self, question: str) -> dict:
        """Answer a question strictly from the textbook and return {'answer': str, 'sources': list}."""
        docs = self.retriever.retrieve(question, k=6)
        context = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs))
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]

        for _ in range(3):
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "temperature": 0,
                    "messages": messages,
                    "tools": [CALC_TOOL],
                    "response_format": {"type": "json_object"},
                },
                timeout=60,
            )
            resp.raise_for_status()
            msg = resp.json()["choices"][0]["message"]

            if not msg.get("tool_calls"):
                data = json.loads(msg["content"])
                seen, sources = set(), []
                for idx in data.get("used_chunk_indices", []):
                    if isinstance(idx, int) and 0 <= idx < len(docs):
                        m = docs[idx].metadata
                        key = (m["section"], m["page"], m["type"], m["label"])
                        if key not in seen:
                            seen.add(key)
                            sources.append(
                                {
                                    "section": m["section"],
                                    "page": m["page"],
                                    "type": m["type"],
                                    "label": m["label"],
                                }
                            )
                return {"answer": data.get("answer", ""), "sources": sources}

            messages.append(msg)
            for tc in msg["tool_calls"]:
                expr = json.loads(tc["function"]["arguments"])["expression"]
                try:
                    result = safe_calculate(expr)
                except Exception as exc:
                    result = f"Error: {exc}"
                messages.append(
                    {"role": "tool", "tool_call_id": tc["id"], "content": str(result)}
                )

        raise RuntimeError("Exceeded maximum tool-calling iterations without a final answer.")
