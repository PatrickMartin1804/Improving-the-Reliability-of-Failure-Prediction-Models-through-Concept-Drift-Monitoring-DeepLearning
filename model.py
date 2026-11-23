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
        batch, #batch used for the training
        test_size=0.3, #testing size for later eval
        stratify=batch["fraud"], #So test and and train have roughly the same amount of froud cases
        random_state=random_state,
    )
    model = RandomForestClassifier(
        n_estimators=150, #Number of trees, more trees stabler prediciton but more compute 70% is standard
        min_samples_leaf=3, #Each leave atleast three samples to overfit too fast
        class_weight="balanced", #Weights the classes so not just legitimate is learned
        random_state=random_state, #Randomstate so runs are predictible
        n_jobs=8, #For parralezation
    )
    model.fit(train[FEATURES], train["fraud"])
    return model, train, test


def train_fi_model(batch: pd.DataFrame, random_state: int = 0) -> RandomForestClassifier:
    """Random Forest on the full reference batch — used only for KS FI feature importances."""
    model = RandomForestClassifier(
        n_estimators=150,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=8,
    )
    model.fit(batch[FEATURES], batch["fraud"])
    return model


def roc_auc(model: RandomForestClassifier, batch: pd.DataFrame) -> float:
    #Roc is used for Classifkation problems with binary labels, looks at TP and TN
    """Compute ROC-AUC from predicted fraud probabilities."""
    probabilities = model.predict_proba(batch[FEATURES])[:, 1]
    return float(roc_auc_score(batch["fraud"], probabilities))
