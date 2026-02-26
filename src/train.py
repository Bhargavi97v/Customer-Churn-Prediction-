# src/train.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from src.features import (
    split_features_target,
    build_preprocessor,
    make_train_val_test_split,
)


@dataclass(frozen=True)
class TrainConfig:
    processed_path: Path = Path("data/processed/telco_churn_cleaned.csv")
    model_path: Path = Path("models/churn_pipeline.joblib")
    metrics_path: Path = Path("reports/metrics.json")
    threshold_path: Path = Path("reports/threshold.json")
    random_state: int = 42
    # default threshold; we'll tune on val later
    default_threshold: float = 0.5

# Select threshold that maximizes F1 on validation set
def pick_threshold_max_f1(y_true, y_prob) -> Dict[str, Any]:
    """
    Simple threshold selection: pick threshold that maximizes F1 on validation set.
    """
    best = {"threshold": 0.5, "f1": -1.0, "precision": None, "recall": None}
    # coarse grid is enough for MVP
    for t in [i / 100 for i in range(10, 91)]:  # 0.10 to 0.90
        y_pred = (y_prob >= t).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        if f1 > best["f1"]:
            best = {"threshold": float(t), "f1": float(f1), "precision": float(p), "recall": float(r)}
    return best

# Evaluate metrics at a given threshold
def eval_metrics(y_true, y_prob, threshold: float) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)

    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "confusion_matrix": cm,  # [[tn, fp],[fn, tp]]
        "threshold": float(threshold),
    }

# Main training function
def main(cfg: TrainConfig = TrainConfig()) -> None:
    if not cfg.processed_path.exists():
        raise FileNotFoundError(
            f"Processed file not found: {cfg.processed_path}\n"
            f"Run: python src/ingest.py"
        )

    df = pd.read_csv(cfg.processed_path)

    X, y = split_features_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = make_train_val_test_split(
        X, y, random_state=cfg.random_state
    )

    preprocessor = build_preprocessor(X_train)

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=cfg.random_state,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)

    # Probabilities for threshold tuning + evaluation
    val_prob = pipeline.predict_proba(X_val)[:, 1]
    test_prob = pipeline.predict_proba(X_test)[:, 1]

    best_thresh = pick_threshold_max_f1(y_val, val_prob)
    threshold = best_thresh["threshold"]

    metrics = {
        "model": "LogisticRegression",
        "random_state": cfg.random_state,
        "val": eval_metrics(y_val, val_prob, threshold),
        "test": eval_metrics(y_test, test_prob, threshold),
    }

    # Ensure dirs exist
    cfg.model_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, cfg.model_path)

    with open(cfg.metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(cfg.threshold_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "selection_method": "max_f1_on_validation",
                "threshold": threshold,
                "val_best": best_thresh,
            },
            f,
            indent=2,
        )

    print("✅ Training complete.")
    print(f"Saved model: {cfg.model_path}")
    print(f"Saved metrics: {cfg.metrics_path}")
    print(f"Saved threshold: {cfg.threshold_path}")
    print(f"Chosen threshold (val max F1): {threshold:.2f}")
    print(f"Test ROC-AUC: {metrics['test']['roc_auc']:.3f} | Test PR-AUC: {metrics['test']['pr_auc']:.3f}")


if __name__ == "__main__":
    main()
