#!/usr/bin/env python3
"""
Unified five-fold evaluation protocol for ColdSL and baseline comparisons.

Matches src/executor.py and jmpax.py (mean ± population SD, ddof=0):
  - AUROC:  roc_auc_score(y_true, y_score)
  - AUPR:   average_precision_score(y_true, y_score)
  - Max-F1: maximum F1 over precision_recall_curve(y_true, y_score) thresholds
  - F1@0.5: diagnostic F1 at fixed cutoff 0.5
"""
import argparse
import glob
import json
import os

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


def evaluate_performance(label, pred):
    """Compute AUROC, AUPR (average precision), PR-curve Max-F1, and diagnostic F1@0.5."""
    y_true = np.asarray(label).astype(int).ravel()
    y_score = np.asarray(pred).astype(float).ravel()

    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError(f"Length mismatch: label={y_true.shape[0]} vs pred={y_score.shape[0]}")
    if np.isnan(y_score).any() or np.isinf(y_score).any():
        raise ValueError("Predicted scores contain NaN or Inf values.")

    auc = float(roc_auc_score(y_true, y_score))
    aupr = float(average_precision_score(y_true, y_score))

    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    denom = precision + recall
    f1_scores = np.zeros_like(denom, dtype=float)
    valid = denom > 0
    f1_scores[valid] = 2.0 * (precision[valid] * recall[valid]) / denom[valid]
    best_idx = int(np.argmax(f1_scores))
    max_f1 = float(f1_scores[best_idx])
    best_thresh = float(thresholds[best_idx]) if best_idx < len(thresholds) else float(np.max(y_score))

    f1_at_05 = float(f1_score(y_true, (y_score >= 0.5).astype(int), zero_division=0))

    return {
        "AUC": auc,
        "AUPR": aupr,
        "F1": max_f1,
        "F1_at_0.5": f1_at_05,
        "best_F1_threshold": best_thresh,
        "n_samples": int(y_true.shape[0]),
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
    }


def save_fold_predictions(save_dir, fold, y_true, y_score, extra=None):
    """Save per-fold raw test predictions (.npz) and unified metrics (.json)."""
    os.makedirs(save_dir, exist_ok=True)
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score).astype(float).ravel()
    metrics = evaluate_performance(y_true, y_score)
    metrics["fold"] = int(fold)
    if extra:
        metrics.update(extra)

    np.savez_compressed(
        os.path.join(save_dir, f"fold_{fold}_preds.npz"),
        y_true=y_true,
        y_score=y_score,
    )
    with open(os.path.join(save_dir, f"fold_{fold}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def aggregate_five_folds(metrics_list, method_name="Method"):
    """Aggregate five-fold metrics using mean ± population SD (ddof=0)."""
    keys = ["AUC", "AUPR", "F1", "F1_at_0.5"]
    summary = {
        "method": method_name,
        "n_folds": len(metrics_list),
        "per_fold": metrics_list,
    }
    for k in keys:
        vals = np.array([m[k] for m in metrics_list], dtype=float)
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=0))
        summary[f"{k}_mean"] = mean_v
        summary[f"{k}_std"] = std_v
        summary[f"{k}_fmt"] = f"{mean_v:.4f} ± {std_v:.4f}"
    return summary


def main():
    parser = argparse.ArgumentParser(description="Recompute unified 5-fold metrics from fold_*_preds.npz files.")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory containing fold_1_preds.npz .. fold_5_preds.npz")
    parser.add_argument("--method", type=str, default="Method")
    parser.add_argument("--out_json", type=str, default="")
    args = parser.parse_args()

    npz_files = sorted(glob.glob(os.path.join(args.pred_dir, "fold_*_preds.npz")))
    if not npz_files:
        raise FileNotFoundError(f"No fold_*_preds.npz files found in {args.pred_dir}")

    metrics_list = []
    for fpath in npz_files:
        data = np.load(fpath)
        m = evaluate_performance(data["y_true"], data["y_score"])
        m["file"] = os.path.basename(fpath)
        metrics_list.append(m)

    summary = aggregate_five_folds(metrics_list, method_name=args.method)
    print(f"[{summary['method']}] ({summary['n_folds']} folds)")
    print(f"  AUROC  : {summary['AUC_fmt']}")
    print(f"  AUPR   : {summary['AUPR_fmt']}")
    print(f"  Max-F1 : {summary['F1_fmt']}")
    print(f"  F1@0.5 : {summary['F1_at_0.5_fmt']}")

    out_path = args.out_json or os.path.join(args.pred_dir, "summary_5fold.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
