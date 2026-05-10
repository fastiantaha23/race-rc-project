"""
preprocessing.py
================
Dataset loading, cleaning, feature engineering, and train/val/test splitting
for the RACE Reading Comprehension dataset.

Uses ONE CSV file from Kaggle, splits 80-10-10 internally.
Primary feature representation: One-Hot Encoding (OHE).
TF-IDF is included as an optional alternative.
"""

import os
import re
import string
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, save_npz, load_npz


# ---------------------------------------------------------------------------
# 1.  TEXT CLEANING
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Lowercase, remove punctuation, and collapse whitespace.
    Returns a cleaned string.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list:
    """Simple whitespace tokenizer after cleaning."""
    return clean_text(text).split()


# ---------------------------------------------------------------------------
# 2.  VOCABULARY & ONE-HOT ENCODING
# ---------------------------------------------------------------------------

def build_vocabulary(texts: list, max_vocab: int = 5000) -> dict:
    """
    Build a vocabulary of the top-`max_vocab` tokens from a list of strings.
    Returns {token: index} mapping.
    """
    from collections import Counter
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    most_common = [word for word, _ in counter.most_common(max_vocab)]
    vocab = {word: idx for idx, word in enumerate(most_common)}
    return vocab


def text_to_bow(text: str, vocab: dict) -> np.ndarray:
    """
    Convert text to a bag-of-words (binary presence) vector
    using the supplied vocabulary (One-Hot Encoding style).
    """
    vec = np.zeros(len(vocab), dtype=np.float32)
    for token in tokenize(text):
        if token in vocab:
            vec[vocab[token]] = 1.0
    return vec


def encode_combined(article: str, question: str, option: str,
                    vocab: dict) -> np.ndarray:
    """
    Concatenate article + question + option tokens and produce a single
    One-Hot Encoded feature vector.
    """
    combined = f"{article} {question} {option}"
    return text_to_bow(combined, vocab)


# ---------------------------------------------------------------------------
# 3.  HANDCRAFTED LEXICAL FEATURES
# ---------------------------------------------------------------------------

def lexical_features(article: str, question: str, option: str) -> np.ndarray:
    """
    Return a small vector of hand-crafted lexical features:
      [0] keyword_overlap  – fraction of question tokens found in option
      [1] article_overlap  – fraction of option tokens found in article
      [2] option_len       – normalised option length
      [3] question_len     – normalised question length
      [4] article_len      – normalised article length (log-scaled)
      [5] char_match       – character bi-gram overlap between question & option
    """
    art_tokens  = set(tokenize(article))
    q_tokens    = set(tokenize(question))
    opt_tokens  = set(tokenize(option))

    # keyword overlap: how many question words appear in option
    kw_overlap = (len(q_tokens & opt_tokens) / max(len(q_tokens), 1))

    # article–option overlap
    art_overlap = (len(art_tokens & opt_tokens) / max(len(opt_tokens), 1))

    # lengths
    opt_len  = min(len(opt_tokens)  / 20.0, 1.0)
    q_len    = min(len(q_tokens)    / 30.0, 1.0)
    art_len  = min(np.log1p(len(art_tokens)) / 10.0, 1.0)

    # character bigram overlap between question and option
    def char_bigrams(s):
        s = clean_text(s)
        return set(s[i:i+2] for i in range(len(s)-1))

    q_bg  = char_bigrams(question)
    o_bg  = char_bigrams(option)
    char_match = len(q_bg & o_bg) / max(len(q_bg | o_bg), 1)

    return np.array([kw_overlap, art_overlap, opt_len, q_len, art_len,
                     char_match], dtype=np.float32)


# ---------------------------------------------------------------------------
# 4.  COSINE SIMILARITY (without sklearn)
# ---------------------------------------------------------------------------

def cosine_similarity_vectors(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Cosine similarity between two 1-D numpy arrays."""
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def similarity_features(article: str, question: str, option: str,
                         vocab: dict) -> np.ndarray:
    """
    Cosine-similarity between (question vs option) and (article vs option)
    in OHE space.
    """
    q_vec   = text_to_bow(question, vocab)
    o_vec   = text_to_bow(option,   vocab)
    art_vec = text_to_bow(article,  vocab)

    sim_qo  = cosine_similarity_vectors(q_vec,   o_vec)
    sim_ao  = cosine_similarity_vectors(art_vec, o_vec)
    sim_qa  = cosine_similarity_vectors(q_vec,   art_vec)

    return np.array([sim_qo, sim_ao, sim_qa], dtype=np.float32)


# ---------------------------------------------------------------------------
# 5.  FULL FEATURE BUILDER
# ---------------------------------------------------------------------------

def build_features(article: str, question: str, option: str,
                   vocab: dict) -> np.ndarray:
    """
    Combine OHE bag-of-words + handcrafted lexical + cosine-similarity
    features into one flat vector.
    """
    ohe  = encode_combined(article, question, option, vocab)
    lex  = lexical_features(article, question, option)
    sim  = similarity_features(article, question, option, vocab)
    return np.concatenate([ohe, lex, sim])


# ---------------------------------------------------------------------------
# 6.  DATASET LOADING & SPLITTING
# ---------------------------------------------------------------------------

def load_and_split(csv_path: str,
                   train_ratio: float = 0.80,
                   val_ratio:   float = 0.10,
                   test_ratio:  float = 0.10,
                   random_state: int  = 42,
                   max_rows: int      = 20000) -> tuple:
    """
    Load the RACE CSV (one file), clean it, and split 80-10-10.

    Parameters
    ----------
    csv_path    : path to the single RACE CSV (train.csv from Kaggle)
    max_rows    : use a subset for faster iteration on limited hardware
    
    Returns (train_df, val_df, test_df)
    """
    print(f"[Preprocessing] Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    # ── keep only necessary columns ─────────────────────────────────────────
    required = ["article", "question", "A", "B", "C", "D", "answer"]
    df = df[required].dropna().reset_index(drop=True)

    # ── subsample for manageability ─────────────────────────────────────────
    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=random_state).reset_index(drop=True)

    print(f"[Preprocessing] Total rows after cleaning: {len(df)}")

    # ── 80 / 10 / 10 split ──────────────────────────────────────────────────
    train_df, temp_df = train_test_split(df, test_size=(1 - train_ratio),
                                          random_state=random_state)
    relative_val = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(temp_df, test_size=(1 - relative_val),
                                        random_state=random_state)

    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    print(f"[Preprocessing] Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# 7.  EXPAND TO (article, question, option, label) ROWS
# ---------------------------------------------------------------------------

def expand_to_options(df: pd.DataFrame) -> pd.DataFrame:
    """
    Each RACE row has 4 options (A-D) and one correct answer.
    Expand to 4 rows per sample, where label=1 means the option is correct.

    Returns a DataFrame with columns:
        article | question | option | label | answer_letter
    """
    rows = []
    option_cols = ["A", "B", "C", "D"]
    for _, row in df.iterrows():
        correct = row["answer"].strip().upper()
        for col in option_cols:
            label = 1 if col == correct else 0
            rows.append({
                "article":        row["article"],
                "question":       row["question"],
                "option":         row[col],
                "label":          label,
                "answer_letter":  correct,
            })
    return pd.DataFrame(rows).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 8.  FEATURE MATRIX BUILDER
# ---------------------------------------------------------------------------

def build_feature_matrix(expanded_df: pd.DataFrame,
                          vocab: dict,
                          save_path: str = None) -> np.ndarray:
    """
    Build feature matrix X and label vector y from an expanded DataFrame.
    Optionally saves to disk.
    """
    X_list = []
    for _, row in expanded_df.iterrows():
        feat = build_features(row["article"], row["question"],
                              row["option"],  vocab)
        X_list.append(feat)

    X = np.vstack(X_list).astype(np.float32)
    y = expanded_df["label"].values.astype(np.int32)

    if save_path:
        np.save(save_path + "_X.npy", X)
        np.save(save_path + "_y.npy", y)
        print(f"[Preprocessing] Saved features to {save_path}_X/y.npy")

    return X, y


# ---------------------------------------------------------------------------
# 9.  MAIN PIPELINE (called directly or from notebooks)
# ---------------------------------------------------------------------------

def run_preprocessing_pipeline(csv_path: str,
                                processed_dir: str = "data/processed",
                                max_rows: int = 20000,
                                vocab_size: int = 5000) -> dict:
    """
    Full pipeline:
      1. Load & split
      2. Expand to option rows
      3. Build vocabulary from training set
      4. Build feature matrices (X, y) for train/val/test
      5. Save everything to processed_dir

    Returns a dict with all artifacts.
    """
    os.makedirs(processed_dir, exist_ok=True)

    # Step 1 – load & split
    train_df, val_df, test_df = load_and_split(csv_path, max_rows=max_rows)

    # Save raw splits
    train_df.to_csv(os.path.join(processed_dir, "train_raw.csv"), index=False)
    val_df.to_csv(  os.path.join(processed_dir, "val_raw.csv"),   index=False)
    test_df.to_csv( os.path.join(processed_dir, "test_raw.csv"),  index=False)

    # Step 2 – expand to option-level
    train_exp = expand_to_options(train_df)
    val_exp   = expand_to_options(val_df)
    test_exp  = expand_to_options(test_df)

    # Step 3 – vocabulary (from training articles + questions + options only)
    all_train_text = (train_exp["article"].tolist() +
                      train_exp["question"].tolist() +
                      train_exp["option"].tolist())
    vocab = build_vocabulary(all_train_text, max_vocab=vocab_size)
    print(f"[Preprocessing] Vocabulary size: {len(vocab)}")

    vocab_path = os.path.join(processed_dir, "vocab.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)

    # Step 4 – feature matrices
    print("[Preprocessing] Building training features …")
    X_train, y_train = build_feature_matrix(
        train_exp, vocab,
        save_path=os.path.join(processed_dir, "train"))

    print("[Preprocessing] Building validation features …")
    X_val, y_val = build_feature_matrix(
        val_exp, vocab,
        save_path=os.path.join(processed_dir, "val"))

    print("[Preprocessing] Building test features …")
    X_test, y_test = build_feature_matrix(
        test_exp, vocab,
        save_path=os.path.join(processed_dir, "test"))

    # Save expanded DataFrames (needed by inference)
    train_exp.to_csv(os.path.join(processed_dir, "train_expanded.csv"), index=False)
    val_exp.to_csv(  os.path.join(processed_dir, "val_expanded.csv"),   index=False)
    test_exp.to_csv( os.path.join(processed_dir, "test_expanded.csv"),  index=False)

    print("[Preprocessing] Pipeline complete.")
    return {
        "train_df": train_df, "val_df": val_df, "test_df": test_df,
        "train_exp": train_exp, "val_exp": val_exp, "test_exp": test_exp,
        "vocab": vocab,
        "X_train": X_train, "y_train": y_train,
        "X_val":   X_val,   "y_val":   y_val,
        "X_test":  X_test,  "y_test":  y_test,
    }


if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/train.csv"
    run_preprocessing_pipeline(csv_path)
