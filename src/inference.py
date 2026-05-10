"""
inference.py
============
Unified inference API for both Model A and Model B.

Provides:
  - QuizSystem: high-level interface for the UI layer
  - answer_verification(article, question, option) → bool, confidence
  - generate_question(article)                     → question, answer
  - generate_distractors(article, question, answer) → [distractor1, d2, d3]
  - generate_hints(article, question, answer)       → [hint1, hint2, hint3]
"""

import os
import re
import time
import pickle
import string
import numpy as np
import pandas as pd
import joblib

from collections import Counter


# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
MODEL_A_DIR = os.path.join("models", "model_a", "traditional")
MODEL_B_DIR = os.path.join("models", "model_b", "traditional")
PROC_DIR    = "data/processed"


# ─────────────────────────────────────────────────────────────────────────────
# TEXT UTILITIES  (duplicated here so inference.py is self-contained)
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


def _clean(text: str) -> str:
    if not isinstance(text, str): return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()

def _tokenize(text: str) -> list:
    return _clean(text).split()

def _bow(text: str, vocab: dict) -> np.ndarray:
    vec = np.zeros(len(vocab), dtype=np.float32)
    for tok in _tokenize(text):
        if tok in vocab:
            vec[vocab[tok]] = 1.0
    return vec

def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0

def _sentences(text: str) -> list:
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip())
            if len(p.strip()) > 10]


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE BUILDERS  (mirrors src/preprocessing.py)
# ─────────────────────────────────────────────────────────────────────────────

def _lexical_features(article, question, option) -> np.ndarray:
    art_t = set(_tokenize(article))
    q_t   = set(_tokenize(question))
    o_t   = set(_tokenize(option))
    kw    = len(q_t & o_t) / max(len(q_t), 1)
    ao    = len(art_t & o_t) / max(len(o_t), 1)
    ol    = min(len(o_t) / 20.0, 1.0)
    ql    = min(len(q_t) / 30.0, 1.0)
    al    = min(np.log1p(len(art_t)) / 10.0, 1.0)
    def bg(s):
        s = _clean(s)
        return set(s[i:i+2] for i in range(len(s)-1))
    cm = len(bg(question) & bg(option)) / max(len(bg(question) | bg(option)), 1)
    return np.array([kw, ao, ol, ql, al, cm], dtype=np.float32)

def _sim_features(article, question, option, vocab) -> np.ndarray:
    qv = _bow(question, vocab)
    ov = _bow(option,   vocab)
    av = _bow(article,  vocab)
    return np.array([_cosine(qv, ov), _cosine(av, ov), _cosine(qv, av)],
                    dtype=np.float32)

def _build_features(article, question, option, vocab) -> np.ndarray:
    ohe = _bow(f"{article} {question} {option}", vocab)
    lex = _lexical_features(article, question, option)
    sim = _sim_features(article, question, option, vocab)
    return np.concatenate([ohe, lex, sim])


def _distractor_features(passage, answer, candidate, vocab) -> np.ndarray:
    av = _bow(answer,    vocab)
    cv = _bow(candidate, vocab)
    pv = _bow(passage,   vocab)
    def bg(s):
        s = _clean(s)
        return set(s[i:i+2] for i in range(len(s)-1))
    cm  = len(bg(answer) & bg(candidate)) / max(len(bg(answer) | bg(candidate)), 1)
    freq = _tokenize(passage).count(candidate) / max(len(_tokenize(passage)), 1)
    lr   = min(len(candidate)/max(len(answer),1), 5.0)/5.0
    tok  = len(set(_tokenize(answer)) & set(_tokenize(candidate))) / max(len(set(_tokenize(answer))),1)
    return np.array([_cosine(av,cv), _cosine(pv,cv), cm, freq, lr, tok],
                    dtype=np.float32)


def _hint_features(sentence, question, answer, pos_norm=0.0) -> np.ndarray:
    s = set(_tokenize(sentence))
    q = set(_tokenize(question))
    a = set(_tokenize(answer))
    qo = len(s&q)/max(len(q),1)
    ao = len(s&a)/max(len(a),1)
    sl = min(len(s)/40.0, 1.0)
    c  = float(bool(s&a))
    return np.array([qo, ao, sl, pos_norm, c], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# CANDIDATE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def _extract_candidates(passage: str, max_n: int = 50) -> list:
    tokens = _tokenize(passage)
    freq   = Counter(t for t in tokens if t not in STOPWORDS and len(t) > 2)
    return [w for w, _ in freq.most_common(max_n)]


def _window_candidates(passage: str, answer: str, w: int = 3) -> list:
    tokens  = _tokenize(passage)
    a_toks  = set(_tokenize(answer))
    cands   = []
    for i, tok in enumerate(tokens):
        if tok in a_toks:
            for t in tokens[max(0,i-w):i+w+1]:
                if t not in a_toks and t not in STOPWORDS and len(t)>2:
                    cands.append(t)
    return list(set(cands))


# ─────────────────────────────────────────────────────────────────────────────
# QUESTION TEMPLATE GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

WH_TEMPLATES = {
    "who":    "Who {rest}?",
    "what":   "What {rest}?",
    "where":  "Where {rest}?",
    "when":   "When {rest}?",
    "why":    "Why {rest}?",
    "how":    "How {rest}?",
}

def _generate_question_from_sentence(sentence: str, answer: str) -> str:
    """
    Apply Wh-word template: mask the answer in the sentence,
    prepend the most appropriate Wh-word.
    """
    sent_clean = sentence.strip()
    # Mask answer tokens
    masked = sent_clean
    for tok in _tokenize(answer):
        masked = re.sub(r"\b" + re.escape(tok) + r"\b", "______", masked,
                        flags=re.IGNORECASE)

    # Heuristic Wh-word selection
    lower = sent_clean.lower()
    if any(w in lower for w in ["who", "person", "people", "man", "woman", "boy", "girl"]):
        wh = "Who"
    elif any(w in lower for w in ["where", "place", "city", "country", "location"]):
        wh = "Where"
    elif any(w in lower for w in ["when", "year", "month", "time", "date", "day"]):
        wh = "When"
    elif any(w in lower for w in ["why", "because", "reason", "cause"]):
        wh = "Why"
    elif any(w in lower for w in ["how", "method", "way", "manner"]):
        wh = "How"
    else:
        wh = "What"

    return f"{wh} {masked}".strip()


def generate_question_and_answer(article: str,
                                  vocab: dict,
                                  answer_verifier=None) -> tuple:
    """
    Template-based question generation:
      1. Score each sentence by cosine similarity to article (as answer proxy)
      2. Pick the best sentence as the answer source
      3. Extract most informative phrase as "answer"
      4. Generate a Wh-question template
    Returns (question_text, answer_text)
    """
    sentences = _sentences(article)
    if not sentences:
        return "What is the main idea of the passage?", "[see passage]"

    art_vec = _bow(article, vocab)

    # Score sentences
    scored = []
    for sent in sentences:
        sv = _bow(sent, vocab)
        sim = _cosine(art_vec, sv)
        # Prefer sentences with content words
        content = len(set(_tokenize(sent)) - STOPWORDS)
        score   = 0.6 * sim + 0.4 * min(content / 15.0, 1.0)
        scored.append((score, sent))

    scored.sort(reverse=True)
    best_sentence = scored[0][1]

    # Extract answer: pick the longest non-stopword sequence ≤ 5 words
    tokens  = [t for t in best_sentence.split() if _clean(t) not in STOPWORDS]
    answer  = " ".join(tokens[:min(5, len(tokens))]) if tokens else best_sentence[:30]

    question = _generate_question_from_sentence(best_sentence, answer)
    return question, answer


# ─────────────────────────────────────────────────────────────────────────────
# MAIN QUIZ SYSTEM CLASS
# ─────────────────────────────────────────────────────────────────────────────

class QuizSystem:
    """
    High-level interface wiring Model A and Model B.
    All methods are safe to call even if some models are not yet trained
    (falls back to heuristic methods).
    """

    def __init__(self):
        self.vocab         = None
        self.verifier      = None   # Model A – answer verifier
        self.dist_ranker   = None   # Model B – distractor ranker
        self.hint_scorer   = None   # Model B – hint scorer
        self.race_df       = None   # RACE samples for quick-load
        self._load_all()

    # ── Loading ────────────────────────────────────────────────────────────

    def _try_load(self, path, label):
        if os.path.exists(path):
            try:
                obj = joblib.load(path)
                print(f"[Inference] Loaded {label}")
                return obj
            except Exception as e:
                print(f"[Inference] WARNING: could not load {label}: {e}")
        return None

    def _load_all(self):
        # Vocabulary
        vp = os.path.join(PROC_DIR, "vocab.pkl")
        if os.path.exists(vp):
            with open(vp, "rb") as f:
                self.vocab = pickle.load(f)
            print(f"[Inference] Vocab loaded ({len(self.vocab)} tokens)")

        # Model A: try stacking → soft_voting → LR
        for name in ["stacking.pkl", "soft_voting.pkl", "logistic_regression.pkl"]:
            m = self._try_load(os.path.join(MODEL_A_DIR, name), f"Model A ({name})")
            if m is not None:
                self.verifier = m
                break

        # Model B: distractor ranker
        for name in ["distractor_rf.pkl", "distractor_lr.pkl"]:
            m = self._try_load(os.path.join(MODEL_B_DIR, name), f"Model B distractor ({name})")
            if m is not None:
                self.dist_ranker = m
                break

        # Model B: hint scorer
        self.hint_scorer = self._try_load(
            os.path.join(MODEL_B_DIR, "hint_scorer.pkl"), "Model B hint scorer")

        # RACE samples
        raw_path = os.path.join(PROC_DIR, "test_raw.csv")
        if os.path.exists(raw_path):
            self.race_df = pd.read_csv(raw_path)
            print(f"[Inference] RACE test set loaded ({len(self.race_df)} rows)")

    @property
    def is_ready(self) -> bool:
        return self.vocab is not None

    # ── Model A: Answer Verification ────────────────────────────────────────

    def verify_answer(self, article: str, question: str, option: str) -> tuple:
        """
        Returns (is_correct: bool, confidence: float, latency_ms: float).
        Falls back to cosine-similarity heuristic if verifier not loaded.
        """
        t0 = time.time()

        if self.verifier is not None and self.vocab is not None:
            feat = _build_features(article, question, option, self.vocab)
            feat = feat.reshape(1, -1)

            # Handle BernoulliNB which needs binarised input
            if "BernoulliNB" in type(self.verifier).__name__:
                feat = (feat > 0).astype(np.float32)

            if hasattr(self.verifier, "predict_proba"):
                proba = self.verifier.predict_proba(feat)[0]
                pred  = int(np.argmax(proba))
                conf  = float(proba[pred])
            else:
                pred = int(self.verifier.predict(feat)[0])
                conf = 1.0 if pred == 1 else 0.0
        else:
            # Heuristic fallback
            q_toks  = set(_tokenize(question))
            o_toks  = set(_tokenize(option))
            art_toks = set(_tokenize(article))
            conf    = len(o_toks & art_toks) / max(len(o_toks), 1)
            pred    = 1 if conf > 0.3 else 0

        latency = (time.time() - t0) * 1000
        return bool(pred), conf, latency

    # ── Model A: Question Generation ────────────────────────────────────────

    def generate_question(self, article: str) -> tuple:
        """Returns (question: str, answer: str)."""
        vocab = self.vocab or {}
        return generate_question_and_answer(article, vocab)

    # ── Model B: Distractor Generation ─────────────────────────────────────

    def get_distractors(self, article: str, question: str,
                         answer: str) -> list:
        """Returns list of 3 distractor strings."""
        if self.dist_ranker is not None and self.vocab is not None:
            return _generate_distractors_ml(
                article, question, answer, self.vocab, self.dist_ranker)
        else:
            return _generate_distractors_freq(article, answer)

    # ── Model B: Hint Generation ────────────────────────────────────────────

    def get_hints(self, article: str, question: str, answer: str) -> list:
        """Returns 3 graduated hints."""
        if self.hint_scorer is not None:
            return _generate_hints_ml(article, question, answer, self.hint_scorer)
        else:
            return _rule_hints(article, question)

    # ── RACE Sample Loader ─────────────────────────────────────────────────

    def random_race_sample(self) -> dict:
        """Return a random sample from the RACE test set."""
        if self.race_df is None or len(self.race_df) == 0:
            return {}
        row = self.race_df.sample(1).iloc[0]
        answer_col  = row["answer"].strip().upper()
        options     = {col: row[col] for col in ["A","B","C","D"]}
        return {
            "article":       row["article"],
            "question":      row["question"],
            "options":       options,
            "correct_label": answer_col,
            "correct_text":  row[answer_col],
        }

    # ── Full Quiz Generation ────────────────────────────────────────────────

    def generate_full_quiz(self, article: str) -> dict:
        """
        Given a raw article, produce a complete MCQ:
          question, correct answer, 3 distractors, 3 hints.
        """
        question, answer = self.generate_question(article)
        distractors      = self.get_distractors(article, question, answer)
        hints            = self.get_hints(article, question, answer)

        # Build 4 options (A=correct, B/C/D=distractors) — shuffled
        import random
        options_list = [answer] + distractors[:3]
        random.shuffle(options_list)
        correct_idx  = options_list.index(answer)
        labels       = ["A","B","C","D"]
        options      = {labels[i]: options_list[i] for i in range(4)}
        correct_label = labels[correct_idx]

        return {
            "article":       article,
            "question":      question,
            "options":       options,
            "correct_label": correct_label,
            "correct_text":  answer,
            "hints":         hints,
        }


# ─────────────────────────────────────────────────────────────────────────────
# PRIVATE INFERENCE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _generate_distractors_ml(passage, question, answer, vocab, ranker, n=3):
    freq_c   = _extract_candidates(passage, 50)
    win_c    = _window_candidates(passage, answer)
    all_c    = list(set(freq_c + win_c))
    ans_toks = set(_tokenize(answer))
    all_c    = [c for c in all_c if c not in ans_toks]
    if not all_c:
        return [f"[distractor {i+1}]" for i in range(n)]

    feats  = np.vstack([_distractor_features(passage, answer, c, vocab) for c in all_c])
    scores = ranker.predict_proba(feats)[:,1] if hasattr(ranker,"predict_proba") else ranker.predict(feats).astype(float)

    ranked = np.argsort(scores)[::-1]
    selected, sel_toks = [], []
    for idx in ranked:
        c = all_c[idx]
        ct = set(_tokenize(c))
        dup = any(len(ct & pt)/max(len(ct|pt),1)>0.7 for pt in sel_toks)
        if not dup:
            selected.append(c)
            sel_toks.append(ct)
        if len(selected) >= n:
            break

    while len(selected) < n:
        selected.append("[no distractor]")
    return selected


def _generate_distractors_freq(passage, answer, n=3):
    toks = _tokenize(passage)
    ans  = set(_tokenize(answer))
    freq = Counter(t for t in toks if t not in STOPWORDS and t not in ans and len(t)>2)
    cands = [w for w, _ in freq.most_common(n*3)]
    d = [c for c in cands if not (set(_tokenize(c)) & ans)][:n]
    while len(d)<n: d.append("[no distractor]")
    return d


def _generate_hints_ml(passage, question, answer, hint_scorer, n=3):
    sents = _sentences(passage)
    if not sents:
        return ["Read the passage carefully.","Think about the context.","Focus on key words."]
    feats = np.vstack([_hint_features(s, question, answer, i/max(len(sents)-1,1))
                        for i, s in enumerate(sents)])
    scores = hint_scorer.predict(feats)
    a_toks = set(_tokenize(answer))
    ranked = sorted(zip(scores, sents), reverse=True)
    filtered = [(s, sent) for s, sent in ranked
                if len(set(_tokenize(sent)) & a_toks)/max(len(a_toks),1) < 0.8]
    hints = [sent for _, sent in filtered[:n]]
    while len(hints) < n: hints.append("Think about the main idea.")
    return hints[::-1]   # least → most specific


def _rule_hints(passage, question, n=3):
    q_toks = set(_tokenize(question)) - STOPWORDS
    sents  = _sentences(passage)
    scored = []
    for s in sents:
        st = set(_tokenize(s)) - STOPWORDS
        scored.append((len(q_toks & st)/max(len(q_toks),1), s))
    scored.sort(reverse=True)
    h = [s for _, s in scored[:n]]
    while len(h)<n: h.append("Read the passage carefully.")
    return h


# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE TEST
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    qs = QuizSystem()
    if not qs.is_ready:
        print("WARNING: models not loaded. Run preprocessing + training first.")
    else:
        sample = qs.random_race_sample()
        if sample:
            print("\n=== RACE Sample ===")
            print("Article:", sample["article"][:200], "…")
            print("Question:", sample["question"])
            for k, v in sample["options"].items():
                print(f"  {k}: {v}")
            print("Correct:", sample["correct_label"])

            # Verify correct answer
            ok, conf, lat = qs.verify_answer(
                sample["article"], sample["question"],
                sample["correct_text"])
            print(f"\nVerification → correct={ok}, confidence={conf:.3f}, latency={lat:.1f}ms")

            hints = qs.get_hints(sample["article"], sample["question"],
                                  sample["correct_text"])
            print("\nHints:")
            for i, h in enumerate(hints, 1):
                print(f"  {i}: {h[:100]}")
