"""Run batch inference using a previously trained ThreatLens model."""
import argparse
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

import config
import data_prep
import database


def main():
    parser = argparse.ArgumentParser(description="Classify network-flow records with ThreatLens")
    parser.add_argument("csv_file", help="CSV file containing the trained feature columns")
    parser.add_argument("--batch-size", type=int, default=50_000,
                        help="Rows processed per inference batch (default: 50000)")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not config.MODEL_FILE.is_file():
        raise FileNotFoundError("Trained model not found. Run `python train.py` first.")
    source = Path(args.csv_file)
    if not source.is_file():
        raise FileNotFoundError(f"Input CSV not found: {source}")

    bundle = joblib.load(config.MODEL_FILE)
    model, tools, threshold = bundle["model"], bundle["tools"], float(bundle["threshold"])
    print(f"Using model: {bundle['model_name']} | threshold: {threshold:.3f}", flush=True)

    reports, offset = [], 0
    for chunk in pd.read_csv(source, chunksize=args.batch_size, low_memory=False):
        chunk.columns = chunk.columns.astype(str).str.strip()
        actual = None
        if config.LABEL_COL in chunk.columns:
            actual = chunk[config.LABEL_COL].astype(str).str.strip().reset_index(drop=True)
            chunk = chunk.drop(columns=[config.LABEL_COL])
        X = data_prep.apply_preprocessing(chunk, tools, strict=True)
        probabilities = model.predict_proba(X)[:, 1]
        report = pd.DataFrame({
            "row_number": np.arange(offset + 1, offset + len(chunk) + 1),
            "predicted_label": np.where(probabilities >= threshold, "Malicious", "Normal"),
            "attack_probability": np.round(probabilities, 6),
        })
        if actual is not None:
            report["actual_label"] = actual.to_numpy()
        reports.append(report)
        offset += len(chunk)
        malicious = int((probabilities >= threshold).sum())
        print(f"Processed {offset:,} flows | malicious in latest batch: {malicious:,}", flush=True)

    if not reports:
        raise ValueError("Input CSV contains no records.")
    result = pd.concat(reports, ignore_index=True)
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = config.REPORTS_DIR / f"predictions_{batch_id}.csv"
    result.to_csv(output, index=False)
    malicious_total = int((result["predicted_label"] == "Malicious").sum())
    print(f"Checked {len(result):,} flows")
    print(f"Malicious: {malicious_total:,} ({malicious_total / len(result) * 100:.1f}%)")
    print(f"Report saved to: {output}")
    database.save_predictions(result, batch_id, source.name)

if __name__ == "__main__":
    main()
