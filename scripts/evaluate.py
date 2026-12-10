"""
20-question end-to-end evaluation script through the FastAPI POST /ask endpoint.

Notebook Mapping:
- From Cell 30: 20 test questions across 5 categories (text, table, figure, calculation, not_in_book)
- From Cell 31: FastAPI TestClient verification (including empty-question 400 validation check)
"""

import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.config import ARTIFACTS_DIR
from app.main import app


TEST_SUITE = [
    ("text", "What is overfitting according to Definition 3.3.1?", "Learns noise/quirks of training sample; performs well on training data, worse on new data (p.16)"),
    ("text", "What is a decision boundary in logistic regression?", "Surface in feature space separating classes: straight line in 2D, flat plane in 3D, hyperplane in general (p.20)"),
    ("text", "Why can noise never be predicted by any model?", "Part of target variation from measurement error/unrecorded factors/randomness; sets floor on error (p.16)"),
    ("text", "What does it mean if two events are conditionally independent given a third event?", "They become independent once that third event is known (p.11)"),
    ("table", "Which algorithms are slow to scale to big data?", "k-nearest neighbours and Kernel SVM (Table A.1.1, p.47)"),
    ("table", "Does ridge regression set weights to exactly zero?", "No, only lasso does (Table 3.5.1, p.18)"),
    ("table", "How does k-NN compare to Naïve Bayes in training effort and prediction effort?", "k-NN: none/stores data vs high; Naïve Bayes: one pass of counting vs very low (Table 6.2.1, p.31)"),
    ("table", "What is the diagnosis when both training error and validation error are high?", "Underfitting / high bias (Table 5.5.1, p.28)"),
    ("figure", "Loan tree: income above 40k, debt ratio 0.5. Approve?", "No, Reject (Figure 7.1.1, p.33)"),
    ("figure", "Loan tree: income 35k and has a guarantor. Approve?", "Yes, Approve (Figure 7.1.1, p.33)"),
    ("figure", "In Figure 8.1.1, how many input nodes, hidden layers, hidden units per layer, output nodes, and total parameters are there?", "3 inputs, 2 hidden layers of 4 units, 2 outputs, 46 parameters (Figure 8.1.1, p.39)"),
    ("figure", "In Figure 5.2.1, how many folds are shown and how many times is each example used for validation?", "5 folds; every example used for validation exactly once (Figure 5.2.1, p.25)"),
    ("calculation", "House-price model: 70 m², 5 years old. Price?", "$179,500 / 179.5k: 40 + 2.1*70 - 1.5*5 (p.16)"),
    ("calculation", "Using the house-price model on page 16, what is the predicted price of a 120 m² house aged 10 years?", "$277,000 / 277k: 40 + 2.1*120 - 1.5*10 (p.16)"),
    ("calculation", "Using the sigmoid formula (4.1.1), calculate sigmoid(2).", "~0.8808: 1 / (1 + exp(-2)) (p.20)"),
    ("calculation", "In the fraud detector example on page 26, calculate precision and recall if 120 are flagged, 80 are true frauds, and 100 total frauds exist.", "Precision=66.7% (80/120), Recall=80% (80/100) (p.26)"),
    ("not_in_book", "What does the book say about Proximal Policy Optimization (PPO)?", "I don't know / not in book, sources=[]"),
    ("not_in_book", "How does the Transformer self-attention mechanism compute query, key, and value matrices according to this book?", "I don't know / not in book, sources=[]"),
    ("not_in_book", "What is the capital city of Bangladesh?", "I don't know / not in book, sources=[]"),
    ("not_in_book", "What learning rate schedule does AdamW use in Chapter 10 of this book?", "I don't know / not in book, sources=[]"),
]


def run_evaluation() -> None:
    """Execute empty-input check and all 20 benchmark questions via FastAPI TestClient."""
    with TestClient(app) as client:
        # From Cell 31: Validate empty question rejection
        empty_resp = client.post("/ask", json={"question": "   "})
        print(f"[Validation] Empty question -> HTTP {empty_resp.status_code}: {empty_resp.json()}")
        assert empty_resp.status_code == 400

        results = []
        for idx, (category, question, expected) in enumerate(TEST_SUITE, start=1):
            resp = client.post("/ask", json={"question": question})
            assert resp.status_code == 200, f"Question {idx} failed: {resp.text}"
            payload = resp.json()
            results.append(
                {
                    "id": idx,
                    "category": category,
                    "question": question,
                    "expected": expected,
                    "answer": payload["answer"],
                    "sources": payload["sources"],
                }
            )
            print(f"[{idx:2d}] ({category}) {question}")
            print(f"     A: {payload['answer']}")
            print(f"     S: {payload['sources']}\n")

    out_path = ARTIFACTS_DIR / "test_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(results)} evaluation results to {out_path}")


if __name__ == "__main__":
    run_evaluation()
