# Test Report

All 20 test questions (4 per category) and API validation checks were executed against the modular FastAPI endpoint (`POST /ask`) via `python scripts/evaluate.py`, saving full JSON output to `artifacts/test_results.json`.

---

## 1. Summary

| Category | Questions Tested | Passed | Notes |
| :--- | :---: | :---: | :--- |
| **Input Validation (`POST /ask`)** | 1 | 1 | Empty/whitespace question `"   "` -> `HTTP 400` |
| **Text** | 4 | 4 | Exact definitions & PDF pages (`p. 11, 16, 20`) |
| **Tables** | 4 | 4 | Exact cell values & `Table` labels (`p. 18, 28, 31, 47`) |
| **Figures** | 4 | 4 | Exact decision tree paths, node counts & folds (`p. 25, 33, 39`) |
| **Calculations** | 4 | 4 | Exact numerical answers via Python `safe_calculate()` (`p. 16, 20, 26`) |
| **Not in Book ("I don't know")** | 4 | 4 | Refused cleanly with `sources: []` (zero hallucinations) |
| **Total (20 Questions)** | **20** | **20** | **20/20 correct answers & sources** |

---

## 2. Test Questions & Results Grouped by Type

### A. Text Questions (4/4)
| # | Question | Expected | Bot Result & Source |
| :-: | :--- | :--- | :--- |
| 1 | What is overfitting according to Definition 3.3.1? | Learns noise/quirks of training sample; performs well on training data, worse on new data (`p. 16`) | Correct (`3.3 Flexibility, Underfitting and Overfitting`, `p. 16`, `type: text`) |
| 2 | What is a decision boundary in logistic regression? | Surface separating classes: straight line in 2D, flat plane in 3D, hyperplane in general (`p. 20`) | Correct (`4.1 Logistic Regression`, `p. 20`, `type: text`) |
| 3 | Why can noise never be predicted by any model? | Variation from measurement error/unrecorded factors/randomness; sets floor on error (`p. 16`) | Correct (`3.2 Fitting by Least Squares`, `p. 16`, `type: text`) |
| 4 | What does it mean if two events are conditionally independent given a third event? | They become independent once that third event is known (`p. 11`) | Correct (`2.2 Probability and Uncertainty`, `p. 11`, `type: text`) |

### B. Table Questions (4/4)
| # | Question | Expected | Bot Result & Source |
| :-: | :--- | :--- | :--- |
| 5 | Which algorithms are slow to scale to big data? | k-nearest neighbours and Kernel SVM (`Table A.1.1`, `p. 47`) | Correct: `k-nearest neighbours and Kernel SVM` (`A.1 Algorithm Selection Guide`, `p. 47`, `Table A.1.1`) |
| 6 | Does ridge regression set weights to exactly zero? | No, only lasso does (`Table 3.5.1`, `p. 18`) | Correct: `No, ridge regression does not set weights exactly to zero. It shrinks all weights smoothly towards zero...` (`3.5 Regularisation`, `p. 18`, `Table 3.5.1`) |
| 7 | How does k-NN compare to Naïve Bayes in training effort and prediction effort? | k-NN: none/stores data vs high; Naïve Bayes: one pass of counting vs very low (`Table 6.2.1`, `p. 31`) | Correct (`6.2 Naïve Bayes`, `p. 31`, `Table 6.2.1`) |
| 8 | What is the diagnosis when both training error and validation error are high? | Underfitting / high bias (`Table 5.5.1`, `p. 28`) | Correct: `underfitting (high bias)` (`5.5 Diagnosing Problems`, `p. 28`, `Table 5.5.1`) |

### C. Figure Questions (4/4)
| # | Question | Expected | Bot Result & Source |
| :-: | :--- | :--- | :--- |
| 9 | Loan tree: income above 40k, debt ratio 0.5. Approve? | No, Reject (`Figure 7.1.1`, `p. 33`) | Correct: `No, the loan would be rejected because the debt ratio is above 0.45...` (`7.1 Decision Trees`, `p. 33`, `Figure 7.1.1`) |
| 10 | Loan tree: income 35k and has a guarantor. Approve? | Yes, Approve (`Figure 7.1.1`, `p. 33`) | Correct: `Yes, the loan would be approved...` (`7.1 Decision Trees`, `p. 33`, `Figure 7.1.1`) |
| 11 | In Figure 8.1.1, how many input nodes, hidden layers, hidden units per layer, output nodes, and total parameters are there? | 3 inputs, 2 hidden layers of 4 units, 2 outputs, 46 parameters (`Figure 8.1.1`, `p. 39`) | Correct (`8.1 From Neurons to Networks`, `p. 39`, `Figure 8.1.1`) |
| 12 | In Figure 5.2.1, how many folds are shown and how many times is each example used for validation? | 5 folds; each example used once (`Figure 5.2.1`, `p. 25`) | Correct (`5.2 Cross-Validation`, `p. 25`, `Figure 5.2.1`) |

### D. Calculation Questions (4/4)
| # | Question | Expected | Bot Result & Source |
| :-: | :--- | :--- | :--- |
| 13 | House-price model: 70 m², 5 years old. Price? | `$179,500` / `179.5k` (`40 + 2.1*70 - 1.5*5`, `p. 16`) | Correct: `$179.5 thousand` (`3.2 Fitting by Least Squares`, `p. 16`, `type: text`) |
| 14 | Using the house-price model on page 16, what is the predicted price of a 120 m² house aged 10 years? | `$277,000` / `277k` (`40 + 2.1*120 - 1.5*10`, `p. 16`) | Correct: `277 thousand dollars` (`3.2 Fitting by Least Squares`, `p. 16`, `type: text`) |
| 15 | Using the sigmoid formula (4.1.1), calculate sigmoid(2). | `~0.8808` (`1 / (1 + exp(-2))`, `p. 20`) | Correct: `approximately 0.8808` (`4.1 Logistic Regression`, `p. 20`, `type: formula`) |
| 16 | In the fraud detector example on page 26, calculate precision and recall if 120 are flagged, 80 are true frauds, and 100 total frauds exist. | Precision `66.7%` (`80/120`), Recall `80%` (`80/100`) (`p. 26`) | Correct with working (`5.3 Measuring Classification Performance`, `p. 26`, `type: text`) |

### E. Not-in-Book Questions (4/4)
| # | Question | Expected | Bot Result & Source |
| :-: | :--- | :--- | :--- |
| 17 | What does the book say about Proximal Policy Optimization (PPO)? | I don't know, `sources: []` | `"I don't know because it is not in the book."`, `sources: []` |
| 18 | How does the Transformer self-attention mechanism compute query, key, and value matrices according to this book? | I don't know, `sources: []` | `"I don't know because it is not in the book."`, `sources: []` |
| 19 | What is the capital city of Bangladesh? | I don't know, `sources: []` | `"I don't know because it is not in the book."`, `sources: []` |
| 20 | What learning rate schedule does AdamW use in Chapter 10 of this book? | I don't know, `sources: []` | `"I don't know because it is not in the book."`, `sources: []` |

---

## 3. Mistakes Made & Why Each Happened

1. **Default `pdfplumber` missed 6 tables and corrupted multi-column cells (`Table 3.5.1`, `Table A.1.1`):**
   - **What went wrong:** Running `pdfplumber.extract_tables()` with default settings missed 6 of the 15 tables (including `Table A.1.1` on p. 47) while falsely detecting plots as tables. Even with `vertical_strategy="text"`, `Table 3.5.1` (p. 18) split `"well | keeps one, drops others"` into `"well keeps o | ne, drop"`, and `Table A.1.1` clipped the rightmost column.
   - **Why it happened:** The textbook uses LaTeX `booktabs` tables that have horizontal rules but no vertical borders, and text in the last column extends slightly past the rule width.
   - **Fix:** Detected tables via their caption + horizontal rules, rendered full-width `200 DPI` PNG crops with PyMuPDF alongside clipped raw text, and extracted exact Markdown tables (`artifacts/tables.json`).

2. **`gpt-4o-mini` Vision dropped the `"Has guarantor?"` node in `Figure 7.1.1`:**
   - **What went wrong:** In our initial Vision test on `Figure 7.1.1` (p. 33), `gpt-4o-mini` omitted the `"Has guarantor?"` internal node in its structured tree list, resulting in contradictory leaf rules (`"If Income above 40k? is No -> Reject"` and `"Approve"`).
   - **Why it happened:** Smaller Vision models can drop intermediate nodes when reading dense vector diagrams on a full textbook page.
   - **Fix:** Switched figure description generation to `gpt-4o` with `detail="high"`, which read `"Has guarantor?"` and every branch cleanly.

3. **Wrong section metadata (`"1.4 Learning and Generalisation"`) tagged on Page 18 prose chunks:**
   - **What went wrong:** Early hybrid retrieval returned `section: "1.4 Learning and Generalisation"` for prose chunks on Page 18 (`3.5 Regularisation`), and chapter-opener chunks (e.g., p. 47) inherited `"9. Exercises"` from the preceding chapter.
   - **Why it happened:** Our initial section-heading regex used `\s+`, which matched across a newline between a vector plot's y-axis tick (`1.4`) and the word `"Error"` on the next line (`1.4\nError`), falsely matching Section `1.4`! Meanwhile, chapter-opener pages had no heading before the chapter title, so fallback logic picked the previous page's `Exercises`.
   - **Fix:** Replaced `\s+` with `[ \t]+`, enforced active-chapter matching per page, and mapped chapter-opener pages to the first section starting on that page (fixing 13 chunks).

4. **Remaining minor gap — Brief final values without explicit arithmetic working in Q13–Q15:**
   - **What went wrong:** Although `python_calculate` ran in Python for Q13–Q15 (`179.5`, `277.0`, `0.8808`), the model returned only the final value (e.g., `"$179.5 thousand"`) in `"answer"` without writing out `"40 + 2.1 * 70 - 1.5 * 5 = 179.5"`, and in Q6 it did not explicitly add `"only lasso does"`.
   - **Why it happened:** Under strict JSON mode (`response_format={"type": "json_object"}`), `gpt-4o-mini` favors concise summary sentences unless provided a concrete few-shot JSON example inside the system prompt.
