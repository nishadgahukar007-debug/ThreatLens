"""Dataset loading, validation, cleaning, and reusable preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


def load_data(data_path=None):
    """Load a CSV in chunks and take a reproducible approximate random sample."""
    path = Path(data_path) if data_path else config.DATA_FOLDER / "cicids2017_cleaned.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download CICIDS2017 and place the cleaned CSV in data/."
        )
    if config.MAX_ROWS is None:
        return pd.read_csv(path, low_memory=False)

    # Count rows once so chunk sampling is approximately uniform over the full file.
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        total_rows = max(0, sum(1 for _ in handle) - 1)
    if total_rows == 0:
        raise ValueError(f"Dataset is empty: {path}")
    fraction = min(1.0, (config.MAX_ROWS / total_rows) * 1.15)
    rng = np.random.default_rng(config.RANDOM_STATE)
    samples = []
    for chunk in pd.read_csv(path, chunksize=config.CHUNK_SIZE, low_memory=False):
        chunk.columns = chunk.columns.astype(str).str.strip()
        keep = rng.random(len(chunk)) < fraction
        if keep.any():
            samples.append(chunk.loc[keep])
    if not samples:
        raise ValueError(f"Dataset is empty or could not be sampled: {path}")
    sampled = pd.concat(samples, ignore_index=True)
    if len(sampled) > config.MAX_ROWS:
        sampled = sampled.sample(n=config.MAX_ROWS, random_state=config.RANDOM_STATE)
    return sampled.sample(frac=1, random_state=config.RANDOM_STATE).reset_index(drop=True)


def validate_training_frame(df):
    if df.empty:
        raise ValueError("Dataset contains no rows.")
    if config.LABEL_COL not in df.columns:
        raise ValueError(f"Required target column '{config.LABEL_COL}' is missing.")
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names found: {duplicates}")
    labels = df[config.LABEL_COL].dropna().astype(str).str.strip()
    if labels.empty:
        raise ValueError("Target column contains no usable labels.")
    if labels.nunique() < 2:
        raise ValueError("At least two target classes are required.")


def clean_features(df):
    """Normalize headers and convert infinite numeric values to missing values."""
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        df.loc[:, numeric_cols] = df.loc[:, numeric_cols].replace([np.inf, -np.inf], np.nan)
    return df


def clean_data(df):
    df = clean_features(df)
    validate_training_frame(df)
    df[config.LABEL_COL] = df[config.LABEL_COL].astype(str).str.strip()
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df):,} duplicate rows")
    if df.empty:
        raise ValueError("No rows remain after duplicate removal.")
    return df


def split_x_y(df):
    y = (df[config.LABEL_COL].astype(str).str.strip() != config.NORMAL_LABEL).astype("int8")
    X = df.drop(columns=[config.LABEL_COL]).copy()
    return X, y


def fit_preprocessing(X_train):
    """Fit a train-only transformer; nominal categories are one-hot encoded."""
    if X_train.empty or X_train.shape[1] == 0:
        raise ValueError("Training features are empty.")
    X_train = X_train.copy()
    numeric_cols = X_train.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipe, numeric_cols))
    if categorical_cols:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("categorical", categorical_pipe, categorical_cols))

    transformer = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    transformed = transformer.fit_transform(X_train)
    tools = {"columns": list(X_train.columns), "transformer": transformer,
             "feature_names": transformer.get_feature_names_out().tolist()}
    return np.asarray(transformed, dtype=np.float32), tools


def apply_preprocessing(X, tools, strict=True):
    """Apply fitted preprocessing and reject missing required columns by default."""
    X = clean_features(X)
    expected = list(tools["columns"])
    missing = [c for c in expected if c not in X.columns]
    if missing and strict:
        preview = ", ".join(missing[:10])
        suffix = "..." if len(missing) > 10 else ""
        raise ValueError(f"Input is missing {len(missing)} required feature(s): {preview}{suffix}")
    extra = [c for c in X.columns if c not in expected]
    if extra:
        print(f"Ignoring {len(extra)} unexpected input column(s): {extra[:5]}")
    X = X.reindex(columns=expected)
    return np.asarray(tools["transformer"].transform(X), dtype=np.float32)
