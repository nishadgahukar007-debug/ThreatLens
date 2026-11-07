"""Train, tune on validation data, and evaluate once on a held-out test set."""
import argparse
import json
import time
from datetime import datetime, timezone
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             precision_recall_curve, balanced_accuracy_score)
from sklearn.model_selection import train_test_split

import config
import data_prep
import models_list
import database


def choose_threshold(y_true, probabilities, target_recall=config.TARGET_RECALL):
    """Choose the highest-precision threshold that reaches target recall, if possible."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return config.DEFAULT_THRESHOLD
    candidates = np.where(recall[:-1] >= target_recall)[0]
    if len(candidates):
        best = candidates[np.argmax(precision[candidates])]
    else:
        # If target recall is unattainable, maximize F1 on validation only.
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        best = int(np.argmax(f1))
    return float(thresholds[best])


def metric_row(name, y_true, probabilities, threshold, seconds):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {"model_name": name, "threshold": threshold,
            "accuracy": accuracy_score(y_true, predictions),
            "precision": precision_score(y_true, predictions, zero_division=0),
            "recall": recall_score(y_true, predictions, zero_division=0),
            "f1": f1_score(y_true, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_true, probabilities),
            "pr_auc": average_precision_score(y_true, probabilities),
            "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
            "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
            "false_negative_rate": fn / (fn + tp) if (fn + tp) else 0.0,
            "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "train_seconds": round(seconds, 2)}


def main():
    parser = argparse.ArgumentParser(description="Train ThreatLens intrusion detection models")
    parser.add_argument("--data", default=None, help="Path to cleaned CICIDS2017 CSV")
    args = parser.parse_args()
    print("===== ThreatLens training =====")
    df = data_prep.clean_data(data_prep.load_data(args.data))
    print("Dataset shape:", df.shape)
    print(df[config.LABEL_COL].value_counts().to_string())

    X, y = data_prep.split_x_y(df)
    # Split off the final test set first; model/threshold selection never sees it.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    relative_val = config.VALIDATION_SIZE / (1 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=relative_val, stratify=y_dev, random_state=config.RANDOM_STATE)
    print(f"Train={len(X_train):,} | Validation={len(X_val):,} | Test={len(X_test):,}")

    X_train_p, tools = data_prep.fit_preprocessing(X_train)
    X_val_p = data_prep.apply_preprocessing(X_val, tools)
    X_test_p = data_prep.apply_preprocessing(X_test, tools)

    validation_results, candidates = [], {}
    for name, model in models_list.get_models(y_train).items():
        print(f"Training {name} ...", flush=True)
        started = time.perf_counter()
        model.fit(X_train_p, y_train)
        elapsed = time.perf_counter() - started
        val_probs = model.predict_proba(X_val_p)[:, 1]
        threshold = choose_threshold(y_val, val_probs)
        row = metric_row(name, y_val, val_probs, threshold, elapsed)
        validation_results.append(row)
        candidates[name] = (model, threshold)
        print(f"  validation F1={row['f1']:.4f}, recall={row['recall']:.4f}, threshold={threshold:.3f}")

    validation = pd.DataFrame(validation_results).sort_values(
        ["f1", "recall", "pr_auc"], ascending=False).reset_index(drop=True)
    validation.to_csv(config.REPORTS_DIR / "validation_leaderboard.csv", index=False)
    best_name = validation.iloc[0]["model_name"]
    best_model, threshold = candidates[best_name]

    # Final test metrics are calculated only after model and threshold are fixed.
    test_probs = best_model.predict_proba(X_test_p)[:, 1]
    final = metric_row(best_name, y_test, test_probs, threshold, 0)
    pd.DataFrame([final]).to_csv(config.REPORTS_DIR / "final_test_metrics.csv", index=False)
    print("\nSelected model:", best_name)
    print("Final untouched test metrics:")
    print(pd.Series(final).to_string())

    # Save full validation leaderboard plus a separate final-test report.
    plt.figure(figsize=(10, 5))
    x = np.arange(len(validation))
    plt.bar(x - 0.18, validation["f1"], width=0.36, label="Validation F1")
    plt.bar(x + 0.18, validation["recall"], width=0.36, label="Validation recall")
    plt.xticks(x, validation["model_name"], rotation=20, ha="right")
    plt.ylim(0, 1.05); plt.ylabel("Score"); plt.title("Validation model comparison")
    plt.legend(); plt.tight_layout()
    plt.savefig(config.REPORTS_DIR / "model_comparison.png", dpi=160); plt.close()

    cm = confusion_matrix(y_test, (test_probs >= threshold).astype(int), labels=[0, 1])
    plt.figure(figsize=(5, 4)); plt.imshow(cm)
    plt.xticks([0, 1], ["Normal", "Malicious"]); plt.yticks([0, 1], ["Normal", "Malicious"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Final test confusion matrix")
    for i in range(2):
        for j in range(2): plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout(); plt.savefig(config.REPORTS_DIR / "confusion_matrix_test.png", dpi=160); plt.close()

    bundle = {"model": best_model, "model_name": best_name, "tools": tools,
              "threshold": threshold, "trained_at": datetime.now(timezone.utc).isoformat(),
              "feature_columns": tools["columns"], "target": config.LABEL_COL,
              "normal_label": config.NORMAL_LABEL}
    joblib.dump(bundle, config.MODEL_FILE)
    with open(config.REPORTS_DIR / "training_metadata.json", "w", encoding="utf-8") as handle:
        json.dump({"model_name": best_name, "threshold": threshold,
                   "validation_rows": len(X_val), "test_rows": len(X_test),
                   "trained_at": bundle["trained_at"]}, handle, indent=2)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    database.save_model_results(pd.DataFrame([final]), run_tag)
    print(f"\nModel saved to: {config.MODEL_FILE}")
    print(f"Reports saved to: {config.REPORTS_DIR}")
    print("Note: this is a random stratified split. Use unseen_test.py for held-out attack-category evaluation.")

if __name__ == "__main__":
    main()
