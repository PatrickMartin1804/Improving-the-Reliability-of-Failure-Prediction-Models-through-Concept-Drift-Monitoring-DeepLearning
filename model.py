"""2. Classification model: Random Forest training and ROC-AUC evaluation."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from stream import FEATURES


def train_on_batch(batch: pd.DataFrame, random_state: int = 0):
    """Split a batch 70/30, fit a Random Forest, and return (model, train, test).

    `test` is the held-out split used for in-batch ROC-AUC in the performance matrix.
    KS drift checks use the full batch as reference (see `evaluation.py`).
    """
    train, test = train_test_split(
        batch,
        test_size=0.3,
        stratify=batch["fraud"],
        random_state=random_state,
    )
    model = RandomForestClassifier(
        n_estimators=150,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    model.fit(train[FEATURES], train["fraud"])
    return model, train, test


def roc_auc(model: RandomForestClassifier, batch: pd.DataFrame) -> float:
    """Compute ROC-AUC from predicted fraud probabilities."""
    probabilities = model.predict_proba(batch[FEATURES])[:, 1]
    return float(roc_auc_score(batch["fraud"], probabilities))
