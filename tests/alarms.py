"""Die drei Alarme aus dem Paper. Jede Funktion gibt True zurück, wenn sie anschlägt."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from fraud_stream import FEATURES

IGNORE = {"fraud", "pattern", "batch_id", "drift_strength", "split"}


def _feature_columns(reference: pd.DataFrame, batch: pd.DataFrame) -> list[str]:
    columns = [column for column in reference.columns if column not in IGNORE]
    missing = [column for column in columns if column not in batch.columns]
    if missing:
        raise ValueError(f"Batch fehlt Spalten: {missing}")
    return columns


def _distribution_changed(
    reference: pd.DataFrame,
    batch: pd.DataFrame,
    scale: bool = True,
    alpha: float = 0.05,
) -> bool:
    """True, wenn mindestens eine Spalte im KS-Test (mit Bonferroni-Korrektur) abweicht."""
    reference_values = reference.to_numpy()
    batch_values = batch.to_numpy()
    if scale:
        scaler = StandardScaler()
        reference_values = scaler.fit_transform(reference_values)
        batch_values = scaler.transform(batch_values)

    n_cols = reference_values.shape[1]
    threshold = alpha / n_cols
    for col in range(n_cols):
        _, p_value = ks_2samp(reference_values[:, col], batch_values[:, col])
        if p_value < threshold:
            return True
    return False


def alarm_ks_all(
    reference: pd.DataFrame,
    batch: pd.DataFrame,
    alpha: float = 0.05,
) -> bool:
    """Alarm, wenn sich die Verteilung aller Features gegenüber dem Training ändert."""
    columns = _feature_columns(reference, batch)
    return _distribution_changed(reference[columns], batch[columns], alpha=alpha)


def alarm_ks_pca(
    reference: pd.DataFrame,
    batch: pd.DataFrame,
    alpha: float = 0.05,
) -> bool:
    """Alarm auf den PCA-Komponenten, die 95 % der Varianz des Trainings behalten."""
    columns = _feature_columns(reference, batch)
    scaler = StandardScaler()
    reference_scaled = scaler.fit_transform(reference[columns])
    batch_scaled = scaler.transform(batch[columns])

    pca = PCA(n_components=0.95)
    reference_components = pca.fit_transform(reference_scaled)
    batch_components = pca.transform(batch_scaled)
    return _distribution_changed(
        pd.DataFrame(reference_components),
        pd.DataFrame(batch_components),
        scale=False,
        alpha=alpha,
    )


def alarm_ks_fi(
    reference: pd.DataFrame,
    batch: pd.DataFrame,
    model,
    alpha: float = 0.05,
) -> bool:
    """Alarm nur auf Features, deren Gini-Wichtigkeit mindestens dem Mittel entspricht."""
    importances = np.asarray(model.feature_importances_)
    if len(importances) != len(FEATURES):
        raise ValueError("Das Modell wurde nicht auf den acht Features trainiert.")

    threshold = float(importances.mean())
    important = [name for name, score in zip(FEATURES, importances) if score >= threshold]
    return _distribution_changed(reference[important], batch[important], alpha=alpha)
