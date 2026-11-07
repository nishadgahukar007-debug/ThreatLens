CREATE DATABASE IF NOT EXISTS threatlens;
USE threatlens;

CREATE TABLE IF NOT EXISTS model_runs (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    run_tag VARCHAR(30) NOT NULL,
    model_name VARCHAR(60) NOT NULL,
    accuracy DOUBLE, precision_score DOUBLE, recall_score DOUBLE,
    f1_score DOUBLE, roc_auc DOUBLE, pr_auc DOUBLE,
    tn BIGINT, fp BIGINT, fn BIGINT, tp BIGINT,
    train_seconds DOUBLE, is_best TINYINT(1) DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_model_runs_tag (run_tag), INDEX idx_model_runs_best (is_best)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS predictions (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    batch_id VARCHAR(30) NOT NULL,
    source_file VARCHAR(255), row_number_in_file BIGINT,
    predicted_label VARCHAR(10) NOT NULL,
    attack_probability DOUBLE NOT NULL,
    actual_label VARCHAR(60), predicted_at DATETIME NOT NULL,
    INDEX idx_predictions_batch (batch_id),
    INDEX idx_predictions_time (predicted_at),
    INDEX idx_predictions_label (predicted_label)
) ENGINE=InnoDB;
