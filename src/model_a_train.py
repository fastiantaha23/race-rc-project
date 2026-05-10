"""
model_a_train.py
================
Train Model A: Question & Answer Generator / Verifier

Implements:
  1. Supervised ML  – Logistic Regression, SVM, Naive Bayes, Random Forest, XGBoost
  2. Unsupervised   – K-Means Clustering, Gaussian Mixture Models (GMM)
  3. Semi-Supervised – Label Propagation
  4. Ensemble       – Soft Voting, Hard Voting, Stacking

All models are saved to models/model_a/traditional/
"""

import os
import pickle
import time
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model   import LogisticRegression
from sklearn.svm            import LinearSVC
from sklearn.naive_bayes    import BernoulliNB
from sklearn.ensemble       import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.cluster        import KMeans
from sklearn.mixture        import GaussianMixture
from sklearn.semi_supervised import LabelPropagation
from sklearn.metrics        import (accuracy_score, f1_score, precision_score,
                                    recall_score, confusion_matrix,
                                    classification_report)
from sklearn.decomposition  import TruncatedSVD
import xgboost as xgb


# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join("models", "model_a", "traditional")
PROC_DIR  = "data/processed"
REPORT_DIR = "report"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD PRE-COMPUTED FEATURES
# ─────────────────────────────────────────────────────────────────────────────

def load_features():
    """Load feature arrays saved by preprocessing.py"""
    X_train = np.load(os.path.join(PROC_DIR, "train_X.npy"))
    y_train = np.load(os.path.join(PROC_DIR, "train_y.npy"))
    X_val   = np.load(os.path.join(PROC_DIR, "val_X.npy"))
    y_val   = np.load(os.path.join(PROC_DIR, "val_y.npy"))
    X_test  = np.load(os.path.join(PROC_DIR, "test_X.npy"))
    y_test  = np.load(os.path.join(PROC_DIR, "test_y.npy"))
    print(f"[Model A] Feature shapes: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION HELPER
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model, X, y, name: str, split: str = "Val") -> dict:
    """Compute and print standard classification metrics."""
    t0   = time.time()
    y_pred = model.predict(X)
    elapsed = time.time() - t0

    acc  = accuracy_score(y, y_pred)
    f1   = f1_score(y, y_pred, average="macro", zero_division=0)
    prec = precision_score(y, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y, y_pred, average="macro", zero_division=0)
    cm   = confusion_matrix(y, y_pred)

    # Exact Match (strict char-level)
    em = np.mean(y == y_pred)

    print(f"\n[{name}] {split} Results:")
    print(f"  Accuracy     : {acc:.4f}")
    print(f"  Macro F1     : {f1:.4f}")
    print(f"  Precision    : {prec:.4f}")
    print(f"  Recall       : {rec:.4f}")
    print(f"  Exact Match  : {em:.4f}")
    print(f"  Inference(s) : {elapsed:.3f}")
    print(f"  Confusion Matrix:\n{cm}")

    return {"name": name, "split": split,
            "accuracy": acc, "f1": f1, "precision": prec,
            "recall": rec, "exact_match": em,
            "confusion_matrix": cm, "inference_time": elapsed}


def save_confusion_matrix(cm, labels, title, path):
    """Save confusion matrix heatmap to disk."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved CM → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  SUPERVISED MODELS
# ─────────────────────────────────────────────────────────────────────────────

def train_logistic_regression(X_train, y_train):
    print("\n[Model A] Training Logistic Regression …")
    model = LogisticRegression(max_iter=500, C=1.0, solver="saga",
                                random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    path = os.path.join(MODEL_DIR, "logistic_regression.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")
    return model


def train_svm(X_train, y_train):
    print("\n[Model A] Training Linear SVM …")
    model = LinearSVC(max_iter=1000, C=1.0, random_state=42)
    model.fit(X_train, y_train)
    path = os.path.join(MODEL_DIR, "svm.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")
    return model


def train_naive_bayes(X_train, y_train):
    print("\n[Model A] Training Naive Bayes (Bernoulli) …")
    # Binarise for Bernoulli NB (OHE features are already 0/1)
    model = BernoulliNB(alpha=1.0)
    model.fit((X_train > 0).astype(np.float32), y_train)
    path = os.path.join(MODEL_DIR, "naive_bayes.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")
    return model


def train_random_forest(X_train, y_train):
    print("\n[Model A] Training Random Forest …")
    model = RandomForestClassifier(n_estimators=100, max_depth=12,
                                    random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    path = os.path.join(MODEL_DIR, "random_forest.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")
    return model


def train_xgboost(X_train, y_train):
    print("\n[Model A] Training XGBoost …")
    model = xgb.XGBClassifier(n_estimators=200, max_depth=6,
                                learning_rate=0.1, use_label_encoder=False,
                                eval_metric="logloss", random_state=42,
                                n_jobs=-1, tree_method="hist")
    model.fit(X_train, y_train)
    path = os.path.join(MODEL_DIR, "xgboost.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 2.  UNSUPERVISED MODELS
# ─────────────────────────────────────────────────────────────────────────────

def clustering_purity(y_true, y_pred_clusters):
    """Compute clustering purity: fraction correctly assigned."""
    from scipy.stats import mode
    clusters = np.unique(y_pred_clusters)
    total_correct = 0
    for c in clusters:
        mask = y_pred_clusters == c
        if mask.sum() == 0:
            continue
        majority = mode(y_true[mask], keepdims=True).mode[0]
        total_correct += np.sum(y_true[mask] == majority)
    return total_correct / len(y_true)


def silhouette_sample(X, labels, sample_size=1000, random_state=42):
    """Approximate silhouette score on a random sample."""
    from sklearn.metrics import silhouette_score
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    try:
        return silhouette_score(X[idx], labels[idx])
    except Exception:
        return float("nan")


def train_kmeans(X_train, y_train, n_clusters: int = 2):
    print("\n[Model A] Training K-Means Clustering …")
    # Reduce dimensionality first for speed
    svd = TruncatedSVD(n_components=50, random_state=42)
    X_reduced = svd.fit_transform(X_train)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
    km.fit(X_reduced)
    labels = km.labels_

    purity    = clustering_purity(y_train, labels)
    sil_score = silhouette_sample(X_reduced, labels)

    print(f"  K-Means Purity:      {purity:.4f}")
    print(f"  Silhouette Score:    {sil_score:.4f}")

    path = os.path.join(MODEL_DIR, "kmeans.pkl")
    joblib.dump({"model": km, "svd": svd}, path)
    print(f"  Saved → {path}")
    return km, svd, {"purity": purity, "silhouette": sil_score}


def train_gmm(X_train, y_train, n_components: int = 2):
    print("\n[Model A] Training Gaussian Mixture Model (GMM) …")
    svd = TruncatedSVD(n_components=50, random_state=42)
    X_reduced = svd.fit_transform(X_train)

    gmm = GaussianMixture(n_components=n_components, random_state=42,
                           covariance_type="diag", max_iter=200)
    gmm.fit(X_reduced)
    labels = gmm.predict(X_reduced)

    purity    = clustering_purity(y_train, labels)
    sil_score = silhouette_sample(X_reduced, labels)

    print(f"  GMM Purity:          {purity:.4f}")
    print(f"  Silhouette Score:    {sil_score:.4f}")

    path = os.path.join(MODEL_DIR, "gmm.pkl")
    joblib.dump({"model": gmm, "svd": svd}, path)
    print(f"  Saved → {path}")
    return gmm, svd, {"purity": purity, "silhouette": sil_score}


# ─────────────────────────────────────────────────────────────────────────────
# 3.  SEMI-SUPERVISED – LABEL PROPAGATION
# ─────────────────────────────────────────────────────────────────────────────

def train_label_propagation(X_train, y_train,
                              labeled_fraction: float = 0.10,
                              max_samples: int = 3000):
    """
    Label Propagation: mask most labels to -1 (unlabeled),
    propagate from the small labeled seed.
    """
    print("\n[Model A] Training Label Propagation (Semi-Supervised) …")

    # Work on a manageable subset
    n = min(max_samples, len(X_train))
    idx = np.random.default_rng(42).choice(len(X_train), size=n, replace=False)
    X_sub = X_train[idx]
    y_sub = y_train[idx].copy()

    # Mask (1 - labeled_fraction) labels to -1
    n_labeled = max(int(n * labeled_fraction), 10)
    mask = np.ones(n, dtype=bool)
    rng  = np.random.default_rng(42)
    labeled_idx = rng.choice(n, size=n_labeled, replace=False)
    mask[labeled_idx] = False
    y_masked = y_sub.copy()
    y_masked[mask] = -1

    # Reduce dimensions for LP
    svd = TruncatedSVD(n_components=30, random_state=42)
    X_red = svd.fit_transform(X_sub)

    lp = LabelPropagation(kernel="knn", n_neighbors=7, max_iter=500)
    lp.fit(X_red, y_masked)
    y_pred = lp.predict(X_red)

    # Evaluate on the masked (unlabeled) portion only
    unlabeled_mask = (y_masked == -1)
    if unlabeled_mask.sum() > 0:
        acc = accuracy_score(y_sub[unlabeled_mask], y_pred[unlabeled_mask])
        f1  = f1_score(y_sub[unlabeled_mask], y_pred[unlabeled_mask],
                        average="macro", zero_division=0)
        print(f"  Label Propagation (unlabeled) Accuracy: {acc:.4f}")
        print(f"  Label Propagation (unlabeled) F1:       {f1:.4f}")
    else:
        acc, f1 = 0.0, 0.0

    path = os.path.join(MODEL_DIR, "label_propagation.pkl")
    joblib.dump({"model": lp, "svd": svd}, path)
    print(f"  Saved → {path}")
    return lp, svd, {"accuracy": acc, "f1": f1}


# ─────────────────────────────────────────────────────────────────────────────
# 4.  ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────

def train_soft_voting_ensemble(X_train, y_train, X_val, y_val):
    """
    Soft Voting: LogReg + NB with probability averaging.
    (LinearSVC doesn't support predict_proba natively, so we use LR + NB.)
    """
    print("\n[Model A] Training Soft Voting Ensemble (LR + NB) …")
    lr = LogisticRegression(max_iter=300, C=1.0, solver="saga",
                             random_state=42, n_jobs=-1)
    nb = BernoulliNB(alpha=1.0)

    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("nb", nb)],
        voting="soft",
        n_jobs=-1,
    )
    ensemble.fit(X_train, y_train)
    result = evaluate_model(ensemble, X_val, y_val, "Soft Voting", "Val")

    path = os.path.join(MODEL_DIR, "soft_voting.pkl")
    joblib.dump(ensemble, path)
    print(f"  Saved → {path}")
    return ensemble, result


def train_stacking_ensemble(X_train, y_train, X_val, y_val):
    """
    Stacking: base models = [LR, NB, RF]; meta = LR
    Uses cross-val internally.
    """
    print("\n[Model A] Training Stacking Ensemble …")
    base_estimators = [
        ("lr", LogisticRegression(max_iter=200, solver="saga", random_state=42)),
        ("nb", BernoulliNB(alpha=1.0)),
        ("rf", RandomForestClassifier(n_estimators=50, max_depth=8,
                                        random_state=42, n_jobs=-1)),
    ]
    meta_clf = LogisticRegression(max_iter=200, solver="saga", random_state=42)

    stack = StackingClassifier(
        estimators=base_estimators,
        final_estimator=meta_clf,
        cv=3,
        n_jobs=-1,
    )
    stack.fit(X_train, y_train)
    result = evaluate_model(stack, X_val, y_val, "Stacking", "Val")

    path = os.path.join(MODEL_DIR, "stacking.pkl")
    joblib.dump(stack, path)
    print(f"  Saved → {path}")
    return stack, result


# ─────────────────────────────────────────────────────────────────────────────
# 5.  COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────

def print_comparison_table(results: list):
    """Print a formatted comparison table of all model results."""
    print("\n" + "=" * 75)
    print(f"{'Model':<28} {'Accuracy':>10} {'Macro F1':>10} {'Precision':>10} {'Recall':>10}")
    print("=" * 75)
    for r in results:
        print(f"{r['name']:<28} {r['accuracy']:>10.4f} {r['f1']:>10.4f} "
              f"{r['precision']:>10.4f} {r['recall']:>10.4f}")
    print("=" * 75)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # Load features
    X_train, y_train, X_val, y_val, X_test, y_test = load_features()

    results = []

    # ── Supervised ────────────────────────────────────────────────────────────
    lr_model = train_logistic_regression(X_train, y_train)
    results.append(evaluate_model(lr_model, X_val, y_val, "Logistic Regression"))

    svm_model = train_svm(X_train, y_train)
    results.append(evaluate_model(svm_model, X_val, y_val, "Linear SVM"))

    nb_model = train_naive_bayes(X_train, y_train)
    X_bin = (X_train > 0).astype(np.float32)
    nb_model.fit(X_bin, y_train)         # re-fit on correct input
    results.append(evaluate_model(nb_model, (X_val > 0).astype(np.float32),
                                   y_val, "Naive Bayes"))

    rf_model = train_random_forest(X_train, y_train)
    results.append(evaluate_model(rf_model, X_val, y_val, "Random Forest"))

    xgb_model = train_xgboost(X_train, y_train)
    results.append(evaluate_model(xgb_model, X_val, y_val, "XGBoost"))

    # ── Unsupervised ──────────────────────────────────────────────────────────
    km, km_svd, km_scores  = train_kmeans(X_train, y_train)
    gm, gm_svd, gm_scores  = train_gmm(X_train, y_train)

    # ── Semi-Supervised ───────────────────────────────────────────────────────
    lp, lp_svd, lp_scores  = train_label_propagation(X_train, y_train)

    # ── Ensemble ──────────────────────────────────────────────────────────────
    sv_model, sv_result = train_soft_voting_ensemble(X_train, y_train, X_val, y_val)
    results.append(sv_result)

    stack_model, st_result = train_stacking_ensemble(X_train, y_train, X_val, y_val)
    results.append(st_result)

    # ── Comparison Table ──────────────────────────────────────────────────────
    print_comparison_table(results)

    # ── Final Test Evaluation (best model = stacking) ─────────────────────────
    print("\n[Model A] Final test-set evaluation (Stacking Ensemble) …")
    test_result = evaluate_model(stack_model, X_test, y_test, "Stacking", "Test")

    save_confusion_matrix(
        test_result["confusion_matrix"],
        labels=["Incorrect (0)", "Correct (1)"],
        title="Stacking Ensemble – Test Set",
        path=os.path.join(REPORT_DIR, "model_a_confusion_matrix.png")
    )

    # Save results summary
    summary = pd.DataFrame([
        {"Model": r["name"], "Accuracy": r["accuracy"],
         "Macro_F1": r["f1"], "Precision": r["precision"], "Recall": r["recall"]}
        for r in results
    ])
    summary.to_csv(os.path.join(REPORT_DIR, "model_a_results.csv"), index=False)
    print(f"\n[Model A] Results saved to {REPORT_DIR}/model_a_results.csv")

    # Save unsupervised/semi-supervised scores
    extra = {
        "kmeans":  km_scores,
        "gmm":     gm_scores,
        "label_propagation": lp_scores,
    }
    with open(os.path.join(REPORT_DIR, "model_a_clustering_scores.pkl"), "wb") as f:
        pickle.dump(extra, f)

    print("\n[Model A] Training complete. All models saved.")


if __name__ == "__main__":
    main()
