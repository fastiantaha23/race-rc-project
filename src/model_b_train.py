"""
model_b_train.py
================
Train Model B: Distractor & Hint Generator

Implements:
  1. Candidate extraction from passage (string matching + frequency)
  2. One-Hot Encoding + cosine similarity for distractor ranking
  3. Logistic Regression / Random Forest distractor ranker
  4. Extractive hint generation with ML-scored sentence ranking
  5. Frequency-Based Substitution distractors
  6. Rule-Based Hint Extraction (bag-of-words overlap)
  7. Evaluation: Precision, Recall, F1, Accuracy, R²

All models saved to models/model_b/traditional/
"""

import os
import re
import string
import pickle
import time
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter
from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble      import RandomForestClassifier
from sklearn.metrics       import (accuracy_score, f1_score, precision_score,
                                   recall_score, confusion_matrix, r2_score,
                                   mean_squared_error, mean_absolute_error)
from sklearn.model_selection import train_test_split


# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR  = os.path.join("models", "model_b", "traditional")
PROC_DIR   = "data/processed"
REPORT_DIR = "report"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# TEXT UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text: str) -> list:
    return clean_text(text).split()

def text_to_bow(text: str, vocab: dict) -> np.ndarray:
    vec = np.zeros(len(vocab), dtype=np.float32)
    for tok in tokenize(text):
        if tok in vocab:
            vec[vocab[tok]] = 1.0
    return vec

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def split_sentences(text: str) -> list:
    """Naive sentence splitter on period / exclamation / question mark."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 10]


# ─────────────────────────────────────────────────────────────────────────────
# 1.  CANDIDATE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

STOPWORDS = set([
    "the","a","an","is","are","was","were","be","been","being","have","has",
    "had","do","does","did","will","would","shall","should","may","might",
    "must","can","could","of","in","on","at","to","for","with","by","from",
    "up","out","as","into","through","during","before","after","above",
    "below","it","its","this","that","these","those","and","or","but","not",
    "so","yet","i","you","he","she","we","they","me","him","her","us","them",
    "my","your","his","our","their","what","which","who","how","when","where",
    "why","all","each","more","most","other","some","such","no","nor","only",
    "own","same","than","too","very","just","about","there","then","if",
])

def extract_candidate_phrases(passage: str, max_candidates: int = 30) -> list:
    """
    Extract content words from passage by frequency.
    Returns list of candidate words (potential distractors).
    """
    tokens = tokenize(passage)
    content_words = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    freq  = Counter(content_words)
    # Return unique candidates sorted by frequency
    candidates = [w for w, _ in freq.most_common(max_candidates)]
    return candidates


def extract_candidate_phrases_from_window(passage: str,
                                           answer: str,
                                           window: int = 3) -> list:
    """
    Sliding window around answer mentions in passage.
    Grabs neighbouring words as distractor candidates.
    """
    tokens    = tokenize(passage)
    ans_toks  = set(tokenize(answer))
    candidates = []
    for i, tok in enumerate(tokens):
        if tok in ans_toks:
            start = max(0, i - window)
            end   = min(len(tokens), i + window + 1)
            for t in tokens[start:end]:
                if t not in ans_toks and t not in STOPWORDS and len(t) > 2:
                    candidates.append(t)
    return list(set(candidates))


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DISTRACTOR FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def distractor_features(passage: str, answer: str,
                          candidate: str, vocab: dict) -> np.ndarray:
    """
    Feature vector for (passage, answer, candidate) triple:
      [0]  OHE cosine similarity between answer and candidate
      [1]  OHE cosine similarity between passage and candidate
      [2]  character-level match score (bigrams answer vs candidate)
      [3]  passage frequency (normalised)
      [4]  answer vs candidate length ratio
      [5]  candidate–answer token overlap
    """
    ans_vec  = text_to_bow(answer,    vocab)
    cand_vec = text_to_bow(candidate, vocab)
    pas_vec  = text_to_bow(passage,   vocab)

    sim_ac  = cosine_sim(ans_vec,  cand_vec)
    sim_pc  = cosine_sim(pas_vec,  cand_vec)

    # character bigram overlap
    def bigrams(s):
        s = clean_text(s)
        return set(s[i:i+2] for i in range(len(s)-1))
    a_bg = bigrams(answer)
    c_bg = bigrams(candidate)
    char_match = len(a_bg & c_bg) / max(len(a_bg | c_bg), 1)

    # frequency in passage
    tokens = tokenize(passage)
    freq = tokens.count(candidate) / max(len(tokens), 1)

    # length ratio
    len_ratio = len(candidate) / max(len(answer), 1)
    len_ratio = min(len_ratio, 5.0) / 5.0

    # token overlap
    ans_t  = set(tokenize(answer))
    cand_t = set(tokenize(candidate))
    tok_overlap = len(ans_t & cand_t) / max(len(ans_t), 1)

    return np.array([sim_ac, sim_pc, char_match, freq, len_ratio, tok_overlap],
                    dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  BUILD DISTRACTOR TRAINING DATA
# ─────────────────────────────────────────────────────────────────────────────

def build_distractor_dataset(df: pd.DataFrame,
                              vocab: dict,
                              max_rows: int = 5000) -> tuple:
    """
    For each row, the incorrect options are positive distractor examples (label=1)
    and random words from passage (not in any option) are negatives (label=0).
    Returns X, y.
    """
    option_cols = ["A", "B", "C", "D"]
    X_list, y_list = [], []

    for _, row in df.head(max_rows).iterrows():
        answer   = row["answer"].strip().upper()
        correct  = row[answer]
        passage  = row["article"]

        # Positives: incorrect options (good distractors)
        for col in option_cols:
            if col != answer:
                feat = distractor_features(passage, correct, row[col], vocab)
                X_list.append(feat)
                y_list.append(1)

        # Negatives: random passage words that are not options
        option_words = set()
        for col in option_cols:
            option_words.update(tokenize(row[col]))

        cands = extract_candidate_phrases(passage, max_candidates=20)
        neg_cands = [c for c in cands if c not in option_words][:3]
        for cand in neg_cands:
            feat = distractor_features(passage, correct, cand, vocab)
            X_list.append(feat)
            y_list.append(0)

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int32)
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# 4.  DISTRACTOR RANKER TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_distractor_lr(X_train, y_train):
    print("\n[Model B] Training Distractor Logistic Regression Ranker …")
    model = LogisticRegression(max_iter=300, C=1.0, solver="saga",
                                random_state=42)
    model.fit(X_train, y_train)
    path = os.path.join(MODEL_DIR, "distractor_lr.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")
    return model


def train_distractor_rf(X_train, y_train):
    print("\n[Model B] Training Distractor Random Forest Ranker …")
    model = RandomForestClassifier(n_estimators=100, max_depth=8,
                                    random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    path = os.path.join(MODEL_DIR, "distractor_rf.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 5.  DISTRACTOR GENERATION (INFERENCE)
# ─────────────────────────────────────────────────────────────────────────────

def generate_distractors_ml(passage: str, question: str,
                              answer: str, vocab: dict,
                              ranker, n: int = 3) -> list:
    """
    ML-ranked distractor generation:
      1. Extract candidates from passage
      2. Compute features for each candidate
      3. Rank by ranker probability
      4. Apply diversity penalty
      5. Return top-N
    """
    # Combine frequency candidates + window candidates
    freq_cands   = extract_candidate_phrases(passage, max_candidates=50)
    window_cands = extract_candidate_phrases_from_window(passage, answer)
    all_cands    = list(set(freq_cands + window_cands))

    if not all_cands:
        return ["[no distractor]"] * n

    ans_tokens = set(tokenize(answer))
    all_cands  = [c for c in all_cands if c not in ans_tokens]

    if not all_cands:
        return ["[no distractor]"] * n

    # Feature matrix
    feats = np.vstack([
        distractor_features(passage, answer, c, vocab) for c in all_cands
    ]).astype(np.float32)

    # Score each candidate
    if hasattr(ranker, "predict_proba"):
        scores = ranker.predict_proba(feats)[:, 1]
    else:
        scores = ranker.predict(feats).astype(float)

    # Diversity penalty: suppress near-duplicates
    ranked_idx = np.argsort(scores)[::-1]
    selected   = []
    selected_tokens = []
    for idx in ranked_idx:
        cand = all_cands[idx]
        cand_toks = set(tokenize(cand))
        # If too similar to already selected, skip
        overlap = any(len(cand_toks & prev) / max(len(cand_toks | prev), 1) > 0.7
                      for prev in selected_tokens)
        if not overlap:
            selected.append(cand)
            selected_tokens.append(cand_toks)
        if len(selected) >= n:
            break

    # Pad if needed
    while len(selected) < n:
        selected.append("[no distractor]")
    return selected


def generate_distractors_frequency(passage: str, answer: str,
                                    n: int = 3) -> list:
    """
    Frequency-Based Substitution:
    Use high-frequency passage words that are semantically distinct from answer.
    """
    tokens    = tokenize(passage)
    ans_toks  = set(tokenize(answer))
    freq      = Counter(t for t in tokens if t not in STOPWORDS and t not in ans_toks and len(t) > 2)
    cands     = [w for w, _ in freq.most_common(n * 3)]
    # Filter: candidate must NOT share tokens with answer
    distractors = [c for c in cands if not (set(tokenize(c)) & ans_toks)][:n]
    while len(distractors) < n:
        distractors.append("[no distractor]")
    return distractors


# ─────────────────────────────────────────────────────────────────────────────
# 6.  HINT GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def hint_features(sentence: str, question: str, answer: str) -> np.ndarray:
    """
    Feature vector for a candidate hint sentence:
      [0]  keyword overlap with question (fraction)
      [1]  keyword overlap with answer   (fraction)
      [2]  sentence length (normalised)
      [3]  position in passage (normalised, 0 = start)
      [4]  contains answer token (binary)
    """
    s_toks = set(tokenize(sentence))
    q_toks = set(tokenize(question))
    a_toks = set(tokenize(answer))

    q_overlap = len(s_toks & q_toks) / max(len(q_toks), 1)
    a_overlap = len(s_toks & a_toks) / max(len(a_toks), 1)
    s_len     = min(len(s_toks) / 40.0, 1.0)
    contains  = float(bool(s_toks & a_toks))

    return np.array([q_overlap, a_overlap, s_len, 0.0, contains],
                    dtype=np.float32)


def build_hint_dataset(df: pd.DataFrame,
                        max_rows: int = 3000) -> tuple:
    """
    Build regression dataset for hint scoring.
    Label = keyword overlap score (higher = better hint).
    """
    X_list, y_list = [], []

    for _, row in df.head(max_rows).iterrows():
        answer  = row[row["answer"].strip().upper()]
        passage = row["article"]
        question = row["question"]
        sentences = split_sentences(passage)
        if not sentences:
            continue

        for pos, sent in enumerate(sentences):
            feat = hint_features(sent, question, answer)
            # Position feature (normalised)
            feat[3] = pos / max(len(sentences) - 1, 1)

            # Regression label: weighted sum of overlaps
            s_toks = set(tokenize(sent))
            q_toks = set(tokenize(question))
            a_toks = set(tokenize(answer))
            score = (0.6 * len(s_toks & q_toks) / max(len(q_toks), 1) +
                     0.4 * len(s_toks & a_toks) / max(len(a_toks), 1))

            X_list.append(feat)
            y_list.append(score)

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.float32)
    return X, y


def train_hint_scorer(X_train, y_train):
    print("\n[Model B] Training Hint Scorer (Random Forest Regressor) …")
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=100, max_depth=6,
                                   random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    path = os.path.join(MODEL_DIR, "hint_scorer.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")
    return model


def generate_hints(passage: str, question: str, answer: str,
                    hint_scorer, n_hints: int = 3) -> list:
    """
    Produce graduated hints (most general → most specific).
    Uses ML scorer to rank candidate sentences, then returns top-N.
    """
    sentences = split_sentences(passage)
    if not sentences:
        return ["Read the passage carefully.", "Look for clues in the text.", answer]

    feats = []
    for pos, sent in enumerate(sentences):
        f = hint_features(sent, question, answer)
        f[3] = pos / max(len(sentences) - 1, 1)
        feats.append(f)

    X = np.vstack(feats).astype(np.float32)
    scores = hint_scorer.predict(X)

    ranked = sorted(zip(scores, sentences), reverse=True)

    # Remove sentences that directly give away the answer
    a_toks = set(tokenize(answer))
    filtered = [(s, sent) for s, sent in ranked
                if len(set(tokenize(sent)) & a_toks) / max(len(a_toks), 1) < 0.8]

    # Return top-N (graduated: less → more informative)
    hints = [sent for _, sent in filtered[:n_hints]]
    while len(hints) < n_hints:
        hints.append("Think about the main idea of the passage.")

    # Hint 1: most general (lowest scoring of top-3), Hint 3: most specific
    hints = hints[::-1]
    return hints


# ─────────────────────────────────────────────────────────────────────────────
# 7.  RULE-BASED HINT EXTRACTION (fallback)
# ─────────────────────────────────────────────────────────────────────────────

def rule_based_hints(passage: str, question: str, n: int = 3) -> list:
    """
    Bag-of-words overlap heuristic.
    Rank passage sentences by content word overlap with question.
    """
    q_toks = set(tokenize(question)) - STOPWORDS
    sentences = split_sentences(passage)
    scored = []
    for sent in sentences:
        s_toks = set(tokenize(sent)) - STOPWORDS
        overlap = len(q_toks & s_toks) / max(len(q_toks), 1)
        scored.append((overlap, sent))
    scored.sort(reverse=True)
    hints = [s for _, s in scored[:n]]
    while len(hints) < n:
        hints.append("Read the passage carefully.")
    return hints


# ─────────────────────────────────────────────────────────────────────────────
# 8.  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_distractor_ranker(model, X_test, y_test, name: str) -> dict:
    """Evaluate the distractor ranker on test data."""
    t0     = time.time()
    y_pred = model.predict(X_test)
    elapsed = time.time() - t0

    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="macro", zero_division=0)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="macro", zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    print(f"\n[{name}] Distractor Ranker Evaluation:")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  Macro F1  : {f1:.4f}")
    print(f"  Time(s)   : {elapsed:.3f}")
    print(f"  Confusion Matrix:\n{cm}")

    return {"name": name, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "confusion_matrix": cm}


def evaluate_hint_scorer(model, X_test, y_test) -> dict:
    """Evaluate the hint scorer (regression)."""
    y_pred = model.predict(X_test)
    r2   = r2_score(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    print(f"\n[Hint Scorer] Regression Evaluation:")
    print(f"  R²   : {r2:.4f}")
    print(f"  MSE  : {mse:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")

    return {"r2": r2, "mse": mse, "rmse": rmse, "mae": mae}


def save_confusion_matrix(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved CM → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # Load splits
    train_df = pd.read_csv(os.path.join(PROC_DIR, "train_raw.csv"))
    val_df   = pd.read_csv(os.path.join(PROC_DIR, "val_raw.csv"))
    test_df  = pd.read_csv(os.path.join(PROC_DIR, "test_raw.csv"))

    # Load vocabulary
    with open(os.path.join(PROC_DIR, "vocab.pkl"), "rb") as f:
        vocab = pickle.load(f)

    print(f"[Model B] Vocab size: {len(vocab)}")

    # ── Distractor dataset ────────────────────────────────────────────────────
    print("\n[Model B] Building distractor training data …")
    X_dist_tr, y_dist_tr = build_distractor_dataset(train_df, vocab, max_rows=5000)
    X_dist_val, y_dist_val = build_distractor_dataset(val_df, vocab, max_rows=1000)
    X_dist_te, y_dist_te  = build_distractor_dataset(test_df, vocab, max_rows=1000)

    print(f"  Train dist shape: {X_dist_tr.shape}, pos={y_dist_tr.sum()}, neg={(1-y_dist_tr).sum()}")

    # ── Train distractor rankers ───────────────────────────────────────────────
    dist_lr = train_distractor_lr(X_dist_tr, y_dist_tr)
    dist_rf = train_distractor_rf(X_dist_tr, y_dist_tr)

    # ── Evaluate distractor rankers ───────────────────────────────────────────
    results_dist = []
    results_dist.append(evaluate_distractor_ranker(dist_lr, X_dist_te, y_dist_te, "Distractor LR"))
    results_dist.append(evaluate_distractor_ranker(dist_rf, X_dist_te, y_dist_te, "Distractor RF"))

    for r in results_dist:
        save_confusion_matrix(
            r["confusion_matrix"],
            labels=["Not Distractor (0)", "Distractor (1)"],
            title=f"{r['name']} Confusion Matrix",
            path=os.path.join(REPORT_DIR, f"model_b_{r['name'].replace(' ','_').lower()}_cm.png")
        )

    # ── Hint dataset ──────────────────────────────────────────────────────────
    print("\n[Model B] Building hint scoring data …")
    X_hint_tr, y_hint_tr = build_hint_dataset(train_df, max_rows=3000)
    X_hint_te, y_hint_te = build_hint_dataset(test_df,  max_rows=500)
    print(f"  Hint train shape: {X_hint_tr.shape}")

    hint_scorer = train_hint_scorer(X_hint_tr, y_hint_tr)
    hint_metrics = evaluate_hint_scorer(hint_scorer, X_hint_te, y_hint_te)

    # ── Demo: sample distractor & hint generation ─────────────────────────────
    sample = test_df.iloc[0]
    answer_col = sample["answer"].strip().upper()
    answer_text = sample[answer_col]
    passage     = sample["article"]
    question    = sample["question"]

    print("\n" + "=" * 60)
    print("DEMO: Distractor & Hint Generation")
    print("=" * 60)
    print(f"Question : {question[:120]}")
    print(f"Correct  : {answer_text[:80]}")

    ml_distractors   = generate_distractors_ml(passage, question, answer_text, vocab, dist_rf)
    freq_distractors = generate_distractors_frequency(passage, answer_text)
    hints            = generate_hints(passage, question, answer_text, hint_scorer)
    rule_hints       = rule_based_hints(passage, question)

    print("\n[ML Distractors]")
    for i, d in enumerate(ml_distractors, 1):
        print(f"  Option {i}: {d}")

    print("\n[Freq Distractors]")
    for i, d in enumerate(freq_distractors, 1):
        print(f"  Option {i}: {d}")

    print("\n[ML-Scored Hints]")
    for i, h in enumerate(hints, 1):
        print(f"  Hint {i}: {h[:120]}")

    print("\n[Rule-Based Hints]")
    for i, h in enumerate(rule_hints, 1):
        print(f"  Hint {i}: {h[:120]}")

    # ── Save results ──────────────────────────────────────────────────────────
    dist_summary = pd.DataFrame([
        {"Model": r["name"], "Accuracy": r["accuracy"],
         "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"]}
        for r in results_dist
    ])
    dist_summary.to_csv(os.path.join(REPORT_DIR, "model_b_distractor_results.csv"), index=False)
    pd.DataFrame([hint_metrics]).to_csv(
        os.path.join(REPORT_DIR, "model_b_hint_results.csv"), index=False)

    print("\n[Model B] Training complete. All models saved.")


if __name__ == "__main__":
    main()
