"""
test_inference.py
=================
Unit tests for the inference module.
Run with: python -m pytest tests/ -v
"""

import sys, os
import numpy as np
import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


# ─────────────────────────────────────────────────────────────────────────────
# Tests for preprocessing utilities
# ─────────────────────────────────────────────────────────────────────────────

def test_clean_text():
    from preprocessing import clean_text
    assert clean_text("Hello, World!") == "hello world"
    assert clean_text("  spaces  ") == "spaces"
    assert clean_text("") == ""
    assert clean_text(None) == ""
    assert clean_text("It's a test.") == "its a test"

def test_tokenize():
    from preprocessing import tokenize
    tokens = tokenize("Hello World 123")
    assert isinstance(tokens, list)
    assert "hello" in tokens
    assert "world" in tokens

def test_build_vocabulary():
    from preprocessing import build_vocabulary
    texts = ["the cat sat on the mat", "the dog ran fast"]
    vocab = build_vocabulary(texts, max_vocab=10)
    assert isinstance(vocab, dict)
    assert len(vocab) <= 10
    # Most common words should be in vocab
    assert "cat" in vocab or "the" in vocab

def test_text_to_bow():
    from preprocessing import build_vocabulary, text_to_bow
    texts = ["apple banana cherry"]
    vocab = build_vocabulary(texts, max_vocab=10)
    vec = text_to_bow("apple banana", vocab)
    assert isinstance(vec, np.ndarray)
    assert len(vec) == len(vocab)
    assert vec.sum() > 0

def test_cosine_similarity_vectors():
    from preprocessing import cosine_similarity_vectors
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    assert abs(cosine_similarity_vectors(a, b) - 1.0) < 1e-6
    assert abs(cosine_similarity_vectors(a, c) - 0.0) < 1e-6
    # Zero vectors
    z = np.array([0.0, 0.0, 0.0])
    assert cosine_similarity_vectors(a, z) == 0.0

def test_lexical_features():
    from preprocessing import lexical_features
    feat = lexical_features(
        article="the quick brown fox jumps over the lazy dog",
        question="what does the fox do",
        option="jumps over the dog"
    )
    assert isinstance(feat, np.ndarray)
    assert len(feat) == 6
    assert all(0.0 <= v <= 1.0 for v in feat), f"Out of range: {feat}"

def test_build_features_shape():
    from preprocessing import build_vocabulary, build_features
    texts = ["the quick brown fox jumps over the lazy dog is a sample"]
    vocab = build_vocabulary(texts, max_vocab=20)
    feat = build_features(
        article=texts[0],
        question="what does the fox do",
        option="jump over",
        vocab=vocab
    )
    assert isinstance(feat, np.ndarray)
    # OHE(20) + lexical(6) + sim(3) = 29
    assert len(feat) == len(vocab) + 6 + 3

def test_expand_to_options():
    from preprocessing import expand_to_options
    import pandas as pd
    df = pd.DataFrame([{
        "article":  "some text",
        "question": "what?",
        "A": "option a", "B": "option b",
        "C": "option c", "D": "option d",
        "answer": "B"
    }])
    expanded = expand_to_options(df)
    assert len(expanded) == 4
    correct_rows = expanded[expanded["label"] == 1]
    assert len(correct_rows) == 1
    assert correct_rows.iloc[0]["option"] == "option b"


# ─────────────────────────────────────────────────────────────────────────────
# Tests for Model B utilities
# ─────────────────────────────────────────────────────────────────────────────

def test_extract_candidates():
    from model_b_train import extract_candidate_phrases
    passage = "the quick brown fox jumps over the lazy dog near the river bank"
    cands = extract_candidate_phrases(passage, max_candidates=10)
    assert isinstance(cands, list)
    assert len(cands) <= 10
    # stopwords should be filtered
    assert "the" not in cands

def test_distractor_features_shape():
    from preprocessing import build_vocabulary
    from model_b_train import distractor_features
    texts = ["the quick brown fox jumps over the lazy dog"]
    vocab = build_vocabulary(texts, max_vocab=20)
    feat = distractor_features(
        passage=texts[0],
        answer="fox",
        candidate="dog",
        vocab=vocab
    )
    assert isinstance(feat, np.ndarray)
    assert len(feat) == 6

def test_hint_features_shape():
    from model_b_train import hint_features
    feat = hint_features(
        sentence="The fox jumped over the fence in the morning.",
        question="What did the fox do?",
        answer="jumped"
    )
    assert isinstance(feat, np.ndarray)
    assert len(feat) == 5

def test_generate_distractors_frequency():
    from model_b_train import generate_distractors_frequency
    passage = ("The Amazon rainforest produces oxygen and is home to millions "
               "of species including jaguars toucans and anacondas near rivers")
    distractors = generate_distractors_frequency(passage, "oxygen", n=3)
    assert isinstance(distractors, list)
    assert len(distractors) == 3

def test_rule_based_hints():
    from model_b_train import rule_based_hints
    passage = ("Climate change is caused by greenhouse gases. "
               "Carbon dioxide is the main contributor. "
               "Burning fossil fuels releases large amounts of carbon dioxide. "
               "Renewable energy can help reduce emissions.")
    hints = rule_based_hints(passage, "What causes climate change?", n=3)
    assert isinstance(hints, list)
    assert len(hints) == 3

def test_split_sentences():
    from inference import _sentences
    text = "Hello world. This is a test. How are you doing today?"
    sents = _sentences(text)
    assert isinstance(sents, list)
    assert len(sents) >= 2

def test_question_generation():
    from inference import generate_question_and_answer
    article = ("The Amazon rainforest produces about 20 percent of the world's oxygen. "
               "It spans across nine countries in South America. "
               "Brazil contains the largest portion of the forest.")
    vocab = {}
    q, a = generate_question_and_answer(article, vocab)
    assert isinstance(q, str)
    assert isinstance(a, str)
    assert len(q) > 5
    assert len(a) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Tests for evaluate utilities
# ─────────────────────────────────────────────────────────────────────────────

def test_classification_metrics():
    from evaluate import classification_metrics
    y_true = [1, 0, 1, 0, 1]
    y_pred = [1, 0, 0, 0, 1]
    result = classification_metrics(y_true, y_pred, name="Test")
    assert "accuracy" in result
    assert "f1" in result
    assert 0.0 <= result["accuracy"] <= 1.0
    assert 0.0 <= result["f1"] <= 1.0

def test_regression_metrics():
    from evaluate import regression_metrics
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8])
    result = regression_metrics(y_true, y_pred, name="Test")
    assert "r2" in result
    assert "mse" in result
    assert "rmse" in result
    assert "mae" in result
    assert result["r2"] > 0.9   # near-perfect predictions


# ─────────────────────────────────────────────────────────────────────────────
# Integration test (no models needed)
# ─────────────────────────────────────────────────────────────────────────────

def test_quiz_system_init():
    """QuizSystem should initialise without crashing even with no models."""
    from inference import QuizSystem
    qs = QuizSystem()
    # is_ready may be False if models not trained – that's OK
    assert hasattr(qs, "is_ready")
    assert hasattr(qs, "verify_answer")
    assert hasattr(qs, "get_distractors")
    assert hasattr(qs, "get_hints")

def test_verify_answer_fallback():
    """verify_answer should return a valid tuple even with no models."""
    from inference import QuizSystem
    qs = QuizSystem()
    result = qs.verify_answer(
        article="The sky is blue and the grass is green.",
        question="What color is the sky?",
        option="blue"
    )
    assert isinstance(result, tuple)
    assert len(result) == 3
    ok, conf, lat = result
    assert isinstance(ok, bool)
    assert 0.0 <= conf <= 1.0
    assert lat >= 0.0

def test_get_distractors_fallback():
    """get_distractors should always return a list of 3."""
    from inference import QuizSystem
    qs = QuizSystem()
    d = qs.get_distractors(
        article="The sun rises in the east and sets in the west every single day.",
        question="Where does the sun rise?",
        answer="east"
    )
    assert isinstance(d, list)
    assert len(d) == 3

def test_full_quiz_generation_fallback():
    """generate_full_quiz should work even without trained models."""
    from inference import QuizSystem
    qs = QuizSystem()
    article = ("Photosynthesis is the process by which plants convert sunlight "
               "into food. Chlorophyll in the leaves absorbs sunlight. "
               "Water and carbon dioxide are used in this process.")
    quiz = qs.generate_full_quiz(article)
    assert "question" in quiz
    assert "options" in quiz
    assert len(quiz["options"]) == 4
    assert "correct_label" in quiz
    assert quiz["correct_label"] in ["A","B","C","D"]
    assert "hints" in quiz
    assert len(quiz["hints"]) == 3


if __name__ == "__main__":
    import subprocess
    subprocess.run(["python", "-m", "pytest", __file__, "-v"])
