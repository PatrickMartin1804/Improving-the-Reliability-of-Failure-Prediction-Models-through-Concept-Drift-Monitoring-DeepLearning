"""3. Unsupervised drift detectors from the paper (two-sample KS test)."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from stream import FEATURES


def _ks_alarm(ref: np.ndarray, cur: np.ndarray, alpha: float = 0.05) -> bool:
    """Return True if any column differs significantly in the KS test (Bonferroni-corrected)."""
    threshold = alpha / ref.shape[1] #Dividing to make boneforri stricter since 
    for col in range(ref.shape[1]):
        _, p_value = ks_2samp(ref[:, col], cur[:, col]) #two-sample Kolmogorov–Smirnov (KS) test, to check if two numbers have the same underlying distrubtion
        if p_value < threshold:
            return True
    return False


def _scale(reference: pd.DataFrame, batch: pd.DataFrame, columns: list[str]):
    """Fit StandardScaler on the reference batch only (no data leakage), as in the paper."""
    scaler = StandardScaler()
    ref_scaled = scaler.fit_transform(reference[columns])
    cur_scaled = scaler.transform(batch[columns])
    return ref_scaled, cur_scaled


def alarm_ks_all(reference: pd.DataFrame, batch: pd.DataFrame, alpha: float = 0.05) -> bool:
    """KS All: Monitor all 8 features."""
    ref_scaled, cur_scaled = _scale(reference, batch, FEATURES)
    return _ks_alarm(ref_scaled, cur_scaled, alpha)


def alarm_ks_pca(reference: pd.DataFrame, batch: pd.DataFrame, alpha: float = 0.05) -> bool:
    """KS PCA: Reduce features via PCA retaining 95% of reference variance first."""
    ref_scaled, cur_scaled = _scale(reference, batch, FEATURES)
    pca = PCA(n_components=0.95) # Takes as many Maincomponents to describe 95% of the drift
    ref_pca = pca.fit_transform(ref_scaled) #Wich direction matter most and how to rotate the features in the Space
    cur_pca = pca.transform(cur_scaled) #Apply to the current batch 
    return _ks_alarm(ref_pca, cur_pca, alpha)


def alarm_ks_fi(reference: pd.DataFrame, batch: pd.DataFrame, model, alpha: float = 0.05) -> bool:
    """KS FI : Monitor only features with Gini importance >= mean importance."""
    importances = model.feature_importances_
    important_cols = [col for col, imp in zip(FEATURES, importances) if imp >= importances.mean()]
    ref_scaled, cur_scaled = _scale(reference, batch, important_cols)
    return _ks_alarm(ref_scaled, cur_scaled, alpha)
