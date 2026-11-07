"""Generate a SHAP explanation summary for a sample of input network flows."""
import argparse
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
import data_prep


def main():
    parser = argparse.ArgumentParser(description="Explain ThreatLens predictions with SHAP")
    parser.add_argument("csv_file", help="CSV with the trained feature columns")
    parser.add_argument("--rows", type=int, default=500, help="Maximum rows to explain")
    args = parser.parse_args()
    try:
        import shap
    except ImportError as exc:
        raise SystemExit("SHAP is optional. Install it with `pip install -r requirements-explainability.txt`.") from exc
    if args.rows < 1:
        parser.error("--rows must be positive")
    bundle = joblib.load(config.MODEL_FILE)
    model = bundle["model"]
    if bundle["model_name"] not in {"Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM"}:
        raise SystemExit("This explanation script currently supports tree-based models only.")
    df = pd.read_csv(args.csv_file, nrows=args.rows, low_memory=False)
    df.columns = df.columns.astype(str).str.strip()
    if config.LABEL_COL in df:
        df = df.drop(columns=[config.LABEL_COL])
    transformed = data_prep.apply_preprocessing(df, bundle["tools"], strict=True)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[-1]
    if getattr(values, "ndim", 0) == 3:
        values = values[:, :, -1]
    shap.summary_plot(values, transformed,
                      feature_names=bundle["tools"]["feature_names"], show=False,
                      max_display=20)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    output = config.REPORTS_DIR / "shap_summary.png"
    plt.tight_layout(); plt.savefig(output, dpi=180, bbox_inches="tight"); plt.close()
    print(f"SHAP summary saved to {output}")
    print("SHAP values describe model attribution, not causal explanations.")

if __name__ == "__main__":
    main()
