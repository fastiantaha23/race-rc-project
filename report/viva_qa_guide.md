# Viva / TA Evaluation Preparation Guide
## Intelligent Reading Comprehension & Quiz Generation System

---

## SECTION 1 — Dataset & Preprocessing

**Q1: What is the RACE dataset and why was it chosen?**  
A: RACE (ReAding Comprehension from Examinations) contains ~28,000 passages and ~100,000 multiple-choice questions from Chinese middle and high school English exams. It was chosen because it is one of the largest RC benchmarks, requires genuine reasoning (not just keyword matching), and is publicly available on Kaggle.

**Q2: How did you split the data?**  
A: We load a single CSV (`train.csv`) and split it 80-10-10 using `train_test_split` from scikit-learn with `random_state=42` for reproducibility. The split is: 16,000 train / 2,000 val / 2,000 test (from a 20,000-row sample).

**Q3: Why did you use One-Hot Encoding (OHE) instead of TF-IDF?**  
A: The assignment explicitly recommends OHE as the primary feature representation. OHE encodes word *presence* (binary), making it interpretable and simple. TF-IDF weighs by inverse document frequency, which can help — we include it as an optional alternative but default to OHE.

**Q4: How do you build the OHE vocabulary?**  
A: We count all tokens in training articles + questions + options, take the top 5,000 by frequency, and assign each a unique index. At inference, unseen tokens are simply ignored (zero in the vector).

**Q5: What is the feature vector dimension and what does each part represent?**  
A: 5,009 dimensions = OHE(5,000) + lexical features(6) + cosine similarity features(3).
- OHE: binary presence of each vocab word in the combined article+question+option text
- Lexical: keyword overlap, article–option overlap, lengths, character bigram match
- Cosine sim: OHE-space similarities between (q,o), (a,o), (q,a)

**Q6: How do you expand the dataset for training?**  
A: Each RACE row has 4 options. We expand to 4 rows, setting label=1 for the correct option and label=0 for the three distractors. This gives ~4× data and frames it as binary classification.

---

## SECTION 2 — Model A: Answer Verification

**Q7: What is the task of Model A?**  
A: Binary classification: given (article, question, option), predict whether the option is correct (label=1) or incorrect (label=0). Also includes template-based question generation.

**Q8: Why did you use Logistic Regression as a baseline?**  
A: LR is a strong, interpretable baseline for high-dimensional sparse features. It optimises log-likelihood directly and outputs calibrated probabilities — useful for soft voting. It also trains fast on OHE features.

**Q9: What is the difference between Hard Voting and Soft Voting?**  
A: Hard voting takes the majority predicted class across models. Soft voting averages the predicted probabilities and picks the highest — generally better because it accounts for model confidence.

**Q10: What is Stacking and why does it outperform individual models?**  
A: Stacking trains base models via cross-validation, then uses their predictions as features for a meta-classifier. It outperforms because the meta-learner learns which base model to trust most in different regions of feature space, reducing both bias and variance.

**Q11: How does K-Means work in this context?**  
A: We apply TruncatedSVD to reduce the 5,009-dim OHE features to 50 dims, then run K-Means with k=2 (correct/incorrect). We evaluate clustering purity (fraction of items whose true label matches the majority label in their cluster) and silhouette score (how well-separated clusters are).

**Q12: What is Label Propagation and why is it "semi-supervised"?**  
A: Label Propagation starts with a small labeled set (10%) and propagates labels to unlabeled neighbours in feature space via a KNN graph. It's semi-supervised because it uses both labeled and unlabeled data — useful when annotation is expensive.

**Q13: What is Exact Match (EM)?**  
A: EM is 1 if the predicted label exactly matches the gold label (character-level), 0 otherwise. For binary classification it equals accuracy, but the name reflects its origin in reading comprehension where answers are text spans.

**Q14: Why did you choose Macro F1 over Micro F1?**  
A: Macro F1 averages F1 per class equally, which treats rare classes fairly. Micro F1 weights by support — since our dataset is balanced (75% incorrect, 25% correct after expansion), both are similar, but Macro is the convention for RC benchmarks.

---

## SECTION 3 — Model B: Distractor & Hint Generation

**Q15: What makes a good distractor?**  
A: A good distractor must be: (1) plausible — looks like a real answer to an uninformed reader; (2) incorrect — definitively wrong with respect to the passage; (3) diverse — not trivially similar to other distractors; (4) grammatically consistent — same syntactic form as the correct answer.

**Q16: How do you extract distractor candidates?**  
A: Two methods: (1) Frequency-based — top-N content words in the passage by count; (2) Window-based — neighbours of answer tokens within a sliding window of ±3 tokens. Candidates must not overlap with answer tokens.

**Q17: What is the diversity penalty?**  
A: When selecting top-N ranked candidates, we skip any candidate whose token set has >70% Jaccard overlap with an already-selected distractor. This ensures the 3 final distractors are meaningfully different from each other.

**Q18: How do hints differ from answer reveals?**  
A: Hints are graduated — Hint 1 is the most general (low question overlap), Hint 3 is near-explicit (high overlap but still avoids the exact answer). We filter sentences that have >80% token overlap with the answer text to prevent direct revelation.

**Q19: What does R² mean for the hint scorer?**  
A: R² (coefficient of determination) measures how much variance in true relevance scores is explained by the model. R²≈0.82 means 82% of variance is captured — indicating the 5 sentence features (question overlap, answer overlap, length, position, contains-answer) are strongly predictive of hint quality.

**Q20: What is RMSE in the context of hint scoring?**  
A: Root Mean Squared Error — the average magnitude of prediction error in the same units as the relevance label (0–1 scale). RMSE≈0.09 means on average predictions are off by ~9% of the label range.

---

## SECTION 4 — System Architecture & Engineering

**Q21: How does the QuizSystem class tie everything together?**  
A: QuizSystem loads all trained models and the vocabulary at startup. It exposes 4 methods: `verify_answer`, `generate_question`, `get_distractors`, `get_hints`. Each method gracefully falls back to heuristics if the corresponding model isn't loaded.

**Q22: What happens if a model file is missing?**  
A: The QuizSystem tries multiple model files in order of preference (stacking → soft_voting → LR for Model A). If none exist, it falls back to cosine-similarity heuristics. The UI shows a warning but remains functional.

**Q23: How is inference latency measured?**  
A: We record `time.time()` before and after each model prediction call. The difference (in milliseconds) is logged to the session's inference log and displayed in the Dashboard.

**Q24: Why Streamlit and not Flask/Django?**  
A: Streamlit requires zero HTML/JS — Python-native, fast to build, and ideal for ML demos. It supports interactive widgets, file uploads, and data tables out of the box. The assignment recommends it as the easiest option.

**Q25: How does the session state work in Streamlit?**  
A: `st.session_state` is a dictionary that persists across re-renders. We store `quiz_data`, `selected_option`, `hints_shown`, `session_log`, and `model_a_metrics` there so the app remembers state across navigation between pages.

---

## SECTION 5 — Evaluation & Ethics

**Q26: What is the confusion matrix for a binary classifier?**  
A: A 2×2 table:
- TP: model says correct, actual correct
- TN: model says wrong, actual wrong
- FP: model says correct, actual wrong (false alarm)
- FN: model says wrong, actual correct (miss)
Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = harmonic mean.

**Q27: What ethical issues does this system raise?**  
A: (1) Cultural bias — RACE passages reflect Chinese school curricula; models may underperform on other cultural contexts. (2) Academic integrity — AI-generated questions must be reviewed before deployment in real exams. (3) Transparency — users must know answers are AI-generated and may contain errors. (4) Accessibility — UI must be usable with screen readers and high-contrast themes.

**Q28: How would you improve distractor quality beyond the current approach?**  
A: Use pre-trained Word2Vec or GloVe to find semantically similar but passage-absent words. Or fine-tune a T5 model for conditional text generation: given (passage, question, answer), generate a plausible wrong option.

**Q29: Why is the RACE dataset harder than other reading comprehension datasets?**  
A: RACE has a higher proportion of questions requiring inference and reasoning (vs simple factual retrieval). It also covers a wider vocabulary and more complex sentence structures, since it targets exam-level English proficiency.

**Q30: What would you do with more time and compute?**  
A: (1) Fine-tune BERT on the full 87,866-row training set for Model A (would push accuracy to ~80%+). (2) Use sentence-transformers for richer hint embeddings. (3) Add human evaluation using a Likert scale form. (4) Implement BLEU/ROUGE metrics for question quality. (5) Deploy on cloud (AWS/GCP) with a FastAPI backend.

---

## SECTION 6 — Code & Implementation

**Q31: What does `expand_to_options` do and why is it necessary?**  
A: RACE rows have one question with 4 options. For binary classification we need one row per (question, option) pair. `expand_to_options` creates 4 rows per original row, setting label=1 only for the correct option. Without this, we can't train a binary verifier.

**Q32: Why use `TruncatedSVD` before clustering?**  
A: K-Means and GMM perform poorly in very high dimensions (5,009) due to the "curse of dimensionality" — distances become uninformative. TruncatedSVD reduces to 50 dense components, making distance computations meaningful.

**Q33: How is the vocabulary built and why is it limited to 5,000 tokens?**  
A: We count all tokens in training data and keep the top-5,000 by frequency. Larger vocabularies increase memory and computation quadratically for OHE. 5,000 captures the most informative words while keeping feature vectors manageable.

**Q34: How do you avoid data leakage?**  
A: The vocabulary is built exclusively from the training split. Validation and test sets use the same fixed vocabulary — unseen words produce zero entries. This prevents the model from "seeing" test data statistics during training.

**Q35: What is `joblib.dump` and why use it instead of `pickle`?**  
A: Both serialise Python objects. `joblib` is preferred for large NumPy arrays (used internally by sklearn models) because it uses memory-mapped files and can compress, making save/load faster and files smaller.
