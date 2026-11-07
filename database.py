"""Optional MySQL persistence for training runs and prediction batches."""
import os
import re
from datetime import datetime
import pandas as pd
from dotenv import load_dotenv

import config

load_dotenv(config.ROOT_DIR / ".env")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "threatlens")


def _validate_database_name(name):
    # Database identifiers cannot be parameterized; allow only safe SQL identifier characters.
    if not re.fullmatch(r"[A-Za-z0-9_]{1,64}", name or ""):
        raise ValueError("DB_NAME must contain only letters, numbers, and underscores (max 64 chars).")
    return f"`{name}`"


def get_connection():
    """Return a ready connection, or None when MySQL is unavailable."""
    connection = None
    try:
        import mysql.connector
        database_identifier = _validate_database_name(DB_NAME)
        connection = mysql.connector.connect(host=DB_HOST, user=DB_USER,
                                             password=DB_PASSWORD or None,
                                             connection_timeout=10)
        cursor = connection.cursor()
        try:
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {database_identifier}")
            cursor.execute(f"USE {database_identifier}")
            cursor.execute("""CREATE TABLE IF NOT EXISTS model_runs (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                run_tag VARCHAR(30) NOT NULL,
                model_name VARCHAR(60) NOT NULL,
                accuracy DOUBLE, precision_score DOUBLE, recall_score DOUBLE,
                f1_score DOUBLE, roc_auc DOUBLE, pr_auc DOUBLE,
                tn BIGINT, fp BIGINT, fn BIGINT, tp BIGINT,
                train_seconds DOUBLE, is_best TINYINT(1) DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_model_runs_tag (run_tag), INDEX idx_model_runs_best (is_best)
            ) ENGINE=InnoDB""")
            cursor.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                batch_id VARCHAR(30) NOT NULL,
                source_file VARCHAR(255), row_number_in_file BIGINT,
                predicted_label VARCHAR(10) NOT NULL,
                attack_probability DOUBLE NOT NULL,
                actual_label VARCHAR(60), predicted_at DATETIME NOT NULL,
                INDEX idx_predictions_batch (batch_id),
                INDEX idx_predictions_time (predicted_at),
                INDEX idx_predictions_label (predicted_label)
            ) ENGINE=InnoDB""")
            connection.commit()
        finally:
            cursor.close()
        return connection
    except Exception as exc:
        if connection is not None and connection.is_connected():
            connection.close()
        print(f"MySQL unavailable; continuing without database persistence ({type(exc).__name__}: {exc})")
        return None


def save_model_results(leaderboard, run_tag):
    if leaderboard is None or leaderboard.empty:
        return
    connection = get_connection()
    if connection is None:
        return
    cursor = connection.cursor()
    query = """INSERT INTO model_runs
        (run_tag, model_name, accuracy, precision_score, recall_score, f1_score,
         roc_auc, pr_auc, tn, fp, fn, tp, train_seconds, is_best)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"""
    records = []
    for index, row in leaderboard.reset_index(drop=True).iterrows():
        records.append((run_tag, str(row["model_name"]), float(row["accuracy"]),
                        float(row["precision"]), float(row["recall"]), float(row["f1"]),
                        float(row["roc_auc"]), float(row["pr_auc"]), int(row["tn"]),
                        int(row["fp"]), int(row["fn"]), int(row["tp"]),
                        float(row.get("train_seconds", 0.0)), int(index == 0)))
    try:
        cursor.executemany(query, records)
        connection.commit()
        print("Saved model results to MySQL")
    except Exception as exc:
        connection.rollback()
        print(f"Could not save model results: {exc}")
    finally:
        cursor.close()
        connection.close()


def save_predictions(report, batch_id, source_file, chunk_size=5000):
    if report is None or report.empty:
        return
    connection = get_connection()
    if connection is None:
        print("MySQL unavailable. CSV report is still saved.", flush=True)
        return
    cursor = connection.cursor()
    query = """INSERT INTO predictions
        (batch_id, source_file, row_number_in_file, predicted_label,
         attack_probability, actual_label, predicted_at)
        VALUES (%s,%s,%s,%s,%s,%s,%s)"""
    now = datetime.now()
    has_actual = "actual_label" in report.columns
    columns = ["row_number", "predicted_label", "attack_probability"]
    if has_actual:
        columns.append("actual_label")
    try:
        total = len(report)
        for start in range(0, total, chunk_size):
            chunk = report.iloc[start:start + chunk_size]
            records = []
            for values in chunk[columns].itertuples(index=False, name=None):
                row_number, label, probability, *actual = values
                records.append((batch_id, source_file, int(row_number), str(label),
                                float(probability),
                                None if not actual or pd.isna(actual[0]) else str(actual[0]), now))
            cursor.executemany(query, records)
            connection.commit()
            print(f"MySQL progress: {min(start + len(records), total):,}/{total:,}", flush=True)
    except Exception as exc:
        connection.rollback()
        print(f"MySQL prediction insertion failed: {exc}", flush=True)
    finally:
        cursor.close()
        connection.close()
