"""4. Evaluation logic: model decay, alarm timing, and retraining comparison (Table II)."""

import numpy as np
import pandas as pd

from alarms import alarm_ks_all, alarm_ks_fi, alarm_ks_pca
from model import roc_auc, train_fi_model, train_on_batch

ALARMS = ["KS All", "KS PCA", "KS FI"]
STRATEGIES = ["Static", "Periodic", "KS All", "KS PCA", "KS FI"]


def batch_labels(n_batches: int) -> list[str]:
    """Axis tick labels per batch including drift strength, e.g. '0\\n(0.00)'."""
    return [f"{i}\n({i / (n_batches - 1):.2f})" for i in range(n_batches)]


def performance_matrix(batches: list[pd.DataFrame]) -> pd.DataFrame:
    """ROC-AUC of each batch's model (row) evaluated on the same and all future batches (column)."""
    n = len(batches)
    scores = np.full((n, n), np.nan)

    for i, batch in enumerate(batches):
        model, _, held_out = train_on_batch(batch)
        for j in range(i, n):
            target = held_out if j == i else batches[j]
            scores[i, j] = roc_auc(model, target)

    labels = batch_labels(n)
    return pd.DataFrame(scores, index=labels, columns=labels)


def alarm_matrices(batches: list[pd.DataFrame], alpha: float = 0.05) -> dict[str, np.ndarray]:
    """For reference batch i and tested batch j >= i, compare full batch i to full batch j."""
    n = len(batches)
    grids = {name: np.full((n, n), np.nan) for name in ALARMS}

    for i, batch in enumerate(batches):
        reference = batches[i]
        fi_model = train_fi_model(reference)
        for j in range(i, n):
            target = batches[j]
            grids["KS All"][i, j] = alarm_ks_all(reference, target, alpha)
            grids["KS PCA"][i, j] = alarm_ks_pca(reference, target, alpha)
            grids["KS FI"][i, j] = alarm_ks_fi(reference, target, fi_model, alpha)

    return grids


def _should_retrain(strategy: str, reference: pd.DataFrame, batch: pd.DataFrame, model, alpha: float) -> bool:
    if strategy == "Static":
        return False
    if strategy == "Periodic":
        return True
    if strategy == "KS All":
        return alarm_ks_all(reference, batch, alpha)
    if strategy == "KS PCA":
        return alarm_ks_pca(reference, batch, alpha)
    if strategy == "KS FI":
        return alarm_ks_fi(reference, batch, train_fi_model(reference), alpha)
    raise ValueError(f"Unknown strategy: {strategy}")


def evaluate_retraining(batches: list[pd.DataFrame], alpha: float = 0.05):
    """Simulate production operation starting at Batch 1 (initial model trained on Batch 0).

    For each incoming batch t = 1..N-1:
      1. Score Batch t with the current model -> record ROC-AUC.
      2. If t < N-1: decide (without true labels!) whether to retrain.
         Only upon an alarm are true labels requested to update model and reference.
    """
    cache = {0: train_on_batch(batches[0])}
    max_retrainings = len(batches) - 2
    max_labels = sum(len(b) for b in batches[1:-1])

    curves: dict[str, list[float]] = {}
    retrain_at: dict[str, list[int]] = {}

    for strategy in STRATEGIES:
        model, _, _ = cache[0]
        reference = batches[0]
        aucs, retrains = [], []

        for t in range(1, len(batches)):
            batch_t = batches[t]
            aucs.append(roc_auc(model, batch_t))

            if t < len(batches) - 1 and _should_retrain(strategy, reference, batch_t, model, alpha):
                retrains.append(t)
                if t not in cache:
                    cache[t] = train_on_batch(batch_t)
                model, _, _ = cache[t]
                reference = batches[t]

        curves[strategy] = aucs
        retrain_at[strategy] = retrains

    curves_df = pd.DataFrame(curves, index=range(1, len(batches)))
    curves_df.index.name = "Batch"
    static_auc = float(curves_df["Static"].mean())

    summary_rows = []
    for strategy in STRATEGIES:
        mean_auc = float(curves_df[strategy].mean())
        retrains = retrain_at[strategy]
        retr_portion = len(retrains) / max_retrainings
        label_portion = sum(len(batches[t]) for t in retrains) / max_labels
        improvement = mean_auc - static_auc

        summary_rows.append({
            "Strategy": strategy,
            "ROC-AUC": round(mean_auc, 3),
            "Retrainings": f"{len(retrains)}/{max_retrainings}",
            "Retr. (%)": round(retr_portion * 100, 1),
            "Labels (%)": round(label_portion * 100, 1),
            "ERC": round(improvement / retr_portion, 3) if retr_portion > 0 else np.nan,
            "ELC": round(improvement / label_portion, 3) if label_portion > 0 else np.nan,
            "Retrained after Batch": str(retrains),
        })

    return pd.DataFrame(summary_rows), curves_df, retrain_at
