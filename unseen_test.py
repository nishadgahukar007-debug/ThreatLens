"""Held-out attack-category evaluation (not proof of real-world zero-day detection)."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

import config
import data_prep
import models_list


def main():
    if not config.MODEL_FILE.is_file():
        raise FileNotFoundError("Train a model first with `python train.py`.")
    bundle = joblib.load(config.MODEL_FILE)
    model_name = bundle["model_name"]
    threshold = config.DEFAULT_THRESHOLD  # Pre-specified to avoid using a threshold tuned on held-out attack labels.
    print(f"Held-out attack-category evaluation | model={model_name} | threshold={threshold:.3f}")

    df = data_prep.clean_data(data_prep.load_data())
    normal = df[df[config.LABEL_COL] == config.NORMAL_LABEL]
    attacks = df[df[config.LABEL_COL] != config.NORMAL_LABEL]
    if normal.empty or attacks.empty:
        raise ValueError("Both normal and attack records are required.")
    normal_train, normal_test = train_test_split(normal, test_size=config.TEST_SIZE,
                                                 random_state=config.RANDOM_STATE)
    results = []
    for attack_name, count in attacks[config.LABEL_COL].value_counts().items():
        if count < config.MIN_ATTACK_ROWS:
            print(f"Skipping {attack_name}: only {count} rows")
            continue
        print(f"Holding out attack category: {attack_name}")
        hidden = attacks[attacks[config.LABEL_COL] == attack_name]
        other_attacks = attacks[attacks[config.LABEL_COL] != attack_name]
        training = pd.concat([normal_train, other_attacks], ignore_index=True)
        X_train, y_train = data_prep.split_x_y(training)
        X_train_p, tools = data_prep.fit_preprocessing(X_train)
        model = models_list.get_models(y_train)[model_name]
        model.fit(X_train_p, y_train)

        X_hidden, _ = data_prep.split_x_y(hidden)
        X_normal, _ = data_prep.split_x_y(normal_test)
        hidden_probs = model.predict_proba(data_prep.apply_preprocessing(X_hidden, tools))[:, 1]
        normal_probs = model.predict_proba(data_prep.apply_preprocessing(X_normal, tools))[:, 1]
        detected = hidden_probs >= threshold
        false_alarms = normal_probs >= threshold
        results.append({"held_out_attack": attack_name, "rows_tested": len(hidden),
                        "detected": int(detected.sum()),
                        "detection_rate": float(detected.mean()),
                        "normal_rows_tested": len(normal_test),
                        "false_positive_rate": float(false_alarms.mean()),
                        "threshold": threshold})
        print(f"  detection={detected.mean():.2%}; normal false-positive rate={false_alarms.mean():.2%}")

    if not results:
        raise ValueError("No attack categories met MIN_ATTACK_ROWS.")
    result_df = pd.DataFrame(results).sort_values("detection_rate")
    result_df.to_csv(config.REPORTS_DIR / "held_out_attack_results.csv", index=False)
    plt.figure(figsize=(10, 5))
    plt.barh(result_df["held_out_attack"], result_df["detection_rate"])
    plt.xlim(0, 1); plt.xlabel("Detection rate"); plt.title("Held-out attack-category detection")
    plt.tight_layout(); plt.savefig(config.REPORTS_DIR / "held_out_attack_detection.png", dpi=160); plt.close()
    print("Average held-out category detection rate:", f"{result_df['detection_rate'].mean():.2%}")
    print("This is a dataset-specific stress test, not a validated zero-day detection claim.")

if __name__ == "__main__":
    main()
