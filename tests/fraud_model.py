"""Trainiert einen Random Forest auf einem Batch und bewertet ihn."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from fraud_stream import FEATURES


def train_on_batch(batch: pd.DataFrame, random_state: int = 0):
    """70 % zum Lernen, 30 % bleiben zum Testen desselben Batches.

    Der Betrugsanteil bleibt in beiden Teilen gleich.
    """
    train, held_out = train_test_split(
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
        n_jobs=-1,
    )
    model.fit(train[FEATURES], train["fraud"])
    return model, held_out


def roc_auc(model, batch: pd.DataFrame) -> float:
    """ROC-AUC der Betrugswahrscheinlichkeit auf diesem Batch."""
    probabilities = model.predict_proba(batch[FEATURES])[:, 1]
    return float(roc_auc_score(batch["fraud"], probabilities))
