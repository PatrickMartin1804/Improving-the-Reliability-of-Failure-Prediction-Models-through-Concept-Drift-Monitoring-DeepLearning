"""1. Data stream generator: card payments with gradual concept drift."""

from dataclasses import dataclass, replace
import numpy as np
import pandas as pd

FEATURES = [
    # 4 signal features (separate Normal, Fraud A, and Fraud B)
    "log_amount",
    "hour_sin",
    "hour_cos",
    "log_transactions_last_hour",
    # 4 noise features (identical across all groups -> irrelevant columns)
    "log_distance_from_usual",
    "merchant_risk",
    "new_device",
    "log_device_age_days",
]


@dataclass(frozen=True)
class Profile:
    """Distribution parameters for the signal features of one payment group."""

    amount_mean: float
    amount_std: float
    hour_mean: float
    hour_std: float
    tx_per_hour: float


# Legitimate payments at start (at drift = 1.0, inflation pushes amount_mean up to 4.0)
NORMAL = Profile(amount_mean=3.3, amount_std=0.7, hour_mean=14.0, hour_std=4.0, tx_per_hour=1.2)

# Old fraud pattern A: nighttime (2:30 AM) and high amounts (4.5)
FRAUD_A = Profile(amount_mean=4.5, amount_std=0.75, hour_mean=2.5, hour_std=3.2, tx_per_hour=1.6)

# New fraud pattern B: daytime (2:00 PM), smaller amounts (3.5), high hourly frequency (3.5)
FRAUD_B = Profile(amount_mean=3.5, amount_std=0.55, hour_mean=14.0, hour_std=4.0, tx_per_hour=3.5)


def _sample_rows(rng: np.random.Generator, profile: Profile, n: int) -> np.ndarray:
    """Draw n payments from a profile (4 signal features + 4 stationary noise features)."""
    if n == 0:
        return np.zeros((0, len(FEATURES)))

    log_amount = rng.normal(profile.amount_mean, profile.amount_std, n)
    hour = rng.normal(profile.hour_mean, profile.hour_std, n) % 24
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    log_tx = np.log1p(rng.poisson(profile.tx_per_hour, n))

    # Stationary background noise (identical for Normal, Fraud A, and Fraud B)
    log_distance = np.log1p(rng.gamma(1.7, 6.0, n))
    merchant_risk = rng.beta(2.0, 7.0, n)
    new_device = rng.binomial(1, 0.07, n)
    log_device_age = np.log1p(rng.gamma(2.0, 40.0, n))

    return np.column_stack([
        log_amount,
        hour_sin,
        hour_cos,
        log_tx,
        log_distance,
        merchant_risk,
        new_device,
        log_device_age,
    ])


def generate_batch(
    n_samples: int = 1_800,
    drift_strength: float = 0.0,
    seed: int = 0,
    fraud_rate: float = 0.08,
) -> pd.DataFrame:
    """Generate one batch. drift_strength (0 to 1) controls inflation and the A -> B shift."""
    rng = np.random.default_rng(seed)
    n_fraud = int(round(n_samples * fraud_rate))
    is_fraud = np.zeros(n_samples, dtype=bool)
    is_fraud[rng.choice(n_samples, size=n_fraud, replace=False)] = True

    # 1. Legitimate payments: mean log_amount rises linearly from 3.3 to 4.0
    normal_inflated = replace(NORMAL, amount_mean=NORMAL.amount_mean + 0.7 * drift_strength)
    normal_rows = _sample_rows(rng, normal_inflated, int((~is_fraud).sum()))

    # 2. Fraud cases: exactly round(drift_strength * n_fraud) are pattern B (rest A), deterministic per batch
    fraud_indices = np.flatnonzero(is_fraud)
    n_fraud = len(fraud_indices)
    use_b = np.arange(n_fraud) < round(drift_strength * n_fraud)

    pattern = np.full(n_samples, "legitimate", dtype=object)
    pattern[fraud_indices[~use_b]] = "A"
    pattern[fraud_indices[use_b]] = "B"

    rows = np.zeros((n_samples, len(FEATURES)))
    rows[~is_fraud] = normal_rows
    rows[pattern == "A"] = _sample_rows(rng, FRAUD_A, int((~use_b).sum()))
    rows[pattern == "B"] = _sample_rows(rng, FRAUD_B, int(use_b.sum()))

    batch = pd.DataFrame(rows, columns=FEATURES)
    batch["fraud"] = is_fraud.astype(int)
    batch["pattern"] = pattern
    return batch


def generate_stream(
    n_batches: int = 10,
    n_samples: int = 2000,
    fraud_rate: float = 0.08,
) -> list[pd.DataFrame]:
    """Generate n_batches sequential time windows with drift rising from 0.0 to 1.0."""
    return [
        generate_batch(
            n_samples=n_samples,
            drift_strength=i / (n_batches - 1),
            seed=100 + i,
            fraud_rate=fraud_rate,
        )
        for i in range(n_batches)
    ]
