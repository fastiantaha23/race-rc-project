# 🧠 Intelligent Reading Comprehension & Quiz Generation System

**National University of Computer and Emerging Sciences (NUCES / FAST)**  
**BS(CS) Spring 2026 – Artificial Intelligence Lab Project**

---

## 📋 Project Overview

An AI-powered system that:
- Automatically **generates comprehension questions** from any reading passage (Model A)
- **Predicts correct answers** using Logistic Regression, SVM, NB, RF, XGBoost + Ensembles
- **Creates plausible distractor options** via ML ranking (Model B)
- **Provides graduated hints** scored by a Random Forest regressor
- Exposes everything through a polished **Streamlit UI** with 4 screens

**Dataset:** RACE – ReAding Comprehension from Examinations (Lai et al., 2017)  
**Kaggle:** https://www.kaggle.com/datasets/ankitdhiman7/race-dataset

---

## 🗂️ Project Structure

```
race_rc_project/
├── data/
│   ├── raw/                    # Put train.csv here (from Kaggle)
│   └── processed/              # Auto-generated feature matrices
├── models/
│   ├── model_a/traditional/    # Trained sklearn / xgboost models (.pkl)
│   └── model_b/traditional/    # Distractor ranker + hint scorer (.pkl)
├── src/
│   ├── preprocessing.py        # Data loading, OHE, feature engineering
│   ├── model_a_train.py        # Model A: supervised + unsupervised + ensemble
│   ├── model_b_train.py        # Model B: distractor & hint generation
│   ├── inference.py            # Unified QuizSystem inference API
│   └── evaluate.py             # Metric computation utilities
├── ui/
│   └── app.py                  # Streamlit 4-screen UI
├── notebooks/
│   ├── EDA.ipynb               # Exploratory Data Analysis
│   └── RACE_RC_Project_Colab.ipynb  # Full end-to-end Colab notebook
├── tests/
│   └── test_inference.py       # Unit tests (pytest)
├── report/
│   └── final_report.md         # Final project report
├── requirements.txt
└── README.md
```

---

## ⚙️ Option A — Google Colab (Recommended, FASTEST)

### Step-by-Step Instructions

**Step 1:** Upload `RACE_RC_Project_Colab.ipynb` to Google Colab  
Go to: https://colab.research.google.com → File → Upload notebook

**Step 2:** Enable GPU  
Runtime → Change runtime type → T4 GPU → Save

**Step 3:** Run Cell 1 — installs all packages (~1 min)

**Step 4:** Run Cell 2 — upload your project ZIP file

**Step 5:** Run Cell 3 — download RACE dataset
- Upload `kaggle.json` when prompted (get from kaggle.com → Account → API)
- OR manually upload `train.csv` to `data/raw/`

**Step 6:** Run Cells 4–9 in order (total ~8–12 min on T4)
- Cell 4: Preprocessing
- Cell 5: EDA charts
- Cell 6: Train Model A
- Cell 7: Train Model B
- Cell 8: Inference demo
- Cell 9: Evaluation charts

**Step 7:** Run Cell 10 — launch Streamlit UI
- Get free ngrok token at: https://dashboard.ngrok.com/get-started/your-authtoken
- Paste token in the cell, run it
- Click the URL that appears → your app is live!

---

## ⚙️ Option B — Local Machine

### Prerequisites
- Python 3.9+

### Install dependencies
```bash
pip install -r requirements.txt
```

### Download dataset
Download `train.csv` from https://www.kaggle.com/datasets/ankitdhiman7/race-dataset  
Place it at `data/raw/train.csv`

### Run full pipeline
```bash
cd race_rc_project
python src/preprocessing.py data/raw/train.csv
python src/model_a_train.py
python src/model_b_train.py
streamlit run ui/app.py
```

### Run tests
```bash
python -m pytest tests/ -v
```

---

## 🎯 Models Implemented

### Model A — Question & Answer Verifier
| Model | Task | Library |
|-------|------|---------|
| Logistic Regression | Answer verification | scikit-learn |
| Linear SVM | Answer verification | scikit-learn |
| Naive Bayes | Question type classification | scikit-learn |
| Random Forest | Difficulty estimation | scikit-learn |
| XGBoost | Answer verification | xgboost |
| K-Means Clustering | Unsupervised clustering | scikit-learn |
| Gaussian Mixture Model | Soft clustering | scikit-learn |
| Label Propagation | Semi-supervised | scikit-learn |
| Soft Voting Ensemble | Ensemble | scikit-learn |
| Stacking Ensemble | Ensemble | scikit-learn |

### Model B — Distractor & Hint Generator
| Component | Method |
|-----------|--------|
| Distractor Ranker LR | Logistic Regression on OHE features |
| Distractor Ranker RF | Random Forest on OHE features |
| Hint Scorer | Random Forest Regressor |
| Rule-Based Hints | Bag-of-words overlap heuristic |
| Frequency Distractors | High-frequency passage word substitution |

---

## 📊 Evaluation Metrics

**Model A:** Accuracy, Macro F1, Precision, Recall, Exact Match, Confusion Matrix  
**Model B:** Precision, Recall, F1, Accuracy, R², RMSE, MAE (hint scorer)  
**Unsupervised:** Clustering Purity, Silhouette Score

---

## 🖥️ UI Screens

1. **Article Input** — paste text or load random RACE sample
2. **Quiz View** — answer MCQ, get colour-coded feedback
3. **Hint Panel** — graduated hints with progressive reveal
4. **Analytics Dashboard** — live model metrics, inference log, CSV export

---

## 📚 References

1. Lai et al. (2017). RACE: Large-scale ReAding Comprehension Dataset. EMNLP.
2. Du et al. (2017). Learning to Ask. ACL.
3. Guo et al. (2016). Generating Distractors. AAAI.
4. Devlin et al. (2019). BERT. NAACL.
5. Papineni et al. (2002). BLEU. ACL.
