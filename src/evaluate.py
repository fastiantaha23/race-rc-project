"""
evaluate.py  —  Evaluation Metrics for Model A & Model B
=========================================================
Classification: Accuracy, Macro F1, Precision, Recall, Exact Match, Confusion Matrix
Regression:     R2, RMSE, MAE, MSE  (for hint scorer)
NLG:            BLEU-4, ROUGE-1/2/L (optional, for report)
"""

import sys, subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
    r2_score, mean_squared_error, mean_absolute_error
)


def classification_metrics(y_true, y_pred, name: str = "Model") -> dict:
    """Compute standard classification metrics."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)
    em   = float(np.mean(y_true == y_pred))
    report = classification_report(y_true, y_pred, zero_division=0)
    print(f"\n{'─'*52}\n  {name}\n{'─'*52}")
    print(f"  Accuracy: {acc:.4f}  F1: {f1:.4f}  Precision: {prec:.4f}  Recall: {rec:.4f}")
    print(f"  Exact Match: {em:.4f}\n{report}")
    return dict(name=name, accuracy=acc, f1=f1, precision=prec, recall=rec,
                exact_match=em, confusion_matrix=cm, classification_report=report)


def regression_metrics(y_true, y_pred, name: str = "Hint Scorer") -> dict:
    """Compute R2, MSE, RMSE, MAE."""
    y_true, y_pred = np.array(y_true, dtype=float), np.array(y_pred, dtype=float)
    r2   = r2_score(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae  = mean_absolute_error(y_true, y_pred)
    print(f"\n  {name}: R2={r2:.4f}  MSE={mse:.4f}  RMSE={rmse:.4f}  MAE={mae:.4f}")
    return dict(label=name, r2=r2, mse=mse, rmse=rmse, mae=mae)


def plot_confusion_matrix(cm, labels, title, save_path=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title); ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
        print(f"  CM saved -> {save_path}")
    plt.close(fig)


def plot_model_comparison(results_list, save_path=None):
    metrics = ["accuracy", "f1", "precision", "recall"]
    labels  = [r.get("name", f"M{i}") for i, r in enumerate(results_list)]
    x, width = np.arange(len(metrics)), 0.8/max(len(labels),1)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, res in enumerate(results_list):
        ax.bar(x+i*width, [res.get(m,0) for m in metrics], width, label=labels[i], alpha=0.85)
    ax.set_xticks(x + width*(len(labels)-1)/2)
    ax.set_xticklabels(["Accuracy","Macro F1","Precision","Recall"], fontsize=11)
    ax.set_ylim(0,1.1); ax.set_ylabel("Score"); ax.set_title("Model Comparison")
    ax.legend(); plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120); print(f"  Chart -> {save_path}")
    plt.close(fig)


def _install(pkg):
    subprocess.run([sys.executable,"-m","pip","install","-q",pkg], capture_output=True)

def bleu4(reference, hypothesis):
    try: from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    except ImportError: _install("nltk"); from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    ref, hyp = reference.lower().split(), hypothesis.lower().split()
    if not hyp or not ref: return 0.0
    return float(sentence_bleu([ref], hyp, weights=(0.25,0.25,0.25,0.25),
                                smoothing_function=SmoothingFunction().method1))

def rouge(reference, hypothesis):
    try: from rouge_score import rouge_scorer as _rs
    except ImportError: _install("rouge-score"); from rouge_score import rouge_scorer as _rs
    scorer = _rs.RougeScorer(['rouge1','rouge2','rougeL'], use_stemmer=True)
    s = scorer.score(reference, hypothesis)
    return {"ROUGE-1":round(s['rouge1'].fmeasure,4),"ROUGE-2":round(s['rouge2'].fmeasure,4),"ROUGE-L":round(s['rougeL'].fmeasure,4)}

def nlg_metrics(references, hypotheses, label="Model"):
    b,r1,r2,rl = [],[],[],[]
    for ref,hyp in zip(references,hypotheses):
        b.append(bleu4(str(ref),str(hyp))); rv=rouge(str(ref),str(hyp))
        r1.append(rv["ROUGE-1"]); r2.append(rv["ROUGE-2"]); rl.append(rv["ROUGE-L"])
    results = dict(label=label, BLEU4=round(float(np.mean(b)),4),
                   ROUGE1=round(float(np.mean(r1)),4), ROUGE2=round(float(np.mean(r2)),4),
                   ROUGEL=round(float(np.mean(rl)),4), n=len(references))
    print(f"\n  {label}: BLEU-4={results['BLEU4']}  ROUGE-1={results['ROUGE1']}  ROUGE-L={results['ROUGEL']}")
    return results

def results_to_dataframe(results_list):
    return pd.DataFrame(results_list)
