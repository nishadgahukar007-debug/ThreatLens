"""Candidate binary classifiers used by ThreatLens."""
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import config


def get_models(y_train):
    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("Training data must contain both normal and malicious flows.")
    scale_weight = negatives / positives
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=15, class_weight="balanced", random_state=config.RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=150, class_weight="balanced_subsample", n_jobs=-1, random_state=config.RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=config.RANDOM_STATE),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                 scale_pos_weight=scale_weight, eval_metric="logloss",
                                 n_jobs=-1, random_state=config.RANDOM_STATE),
        "LightGBM": LGBMClassifier(n_estimators=200, learning_rate=0.1,
                                   scale_pos_weight=scale_weight, n_jobs=-1,
                                   random_state=config.RANDOM_STATE, verbosity=-1),
    }
