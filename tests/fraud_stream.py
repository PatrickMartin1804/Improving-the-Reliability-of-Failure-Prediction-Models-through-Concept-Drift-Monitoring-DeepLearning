"""Generiert einen kleinen Kartenbetrugs-Strom mit einem Shift.

Am Anfang ist Betrug nachts und hat einen hohen Betrag. Mit der Zeit werden
alle Zahlungen teurer, und Betrüger buchen stattdessen oft kleine Beträge ab.
`drift_strength` steuert beides: den Anteil von Muster B und die Inflation.
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


FEATURES = [
    "log_amount",
    "hour_sin",
    "hour_cos",
    "log_transactions_last_hour",
    "log_distance_from_usual",
    "merchant_risk",
    "new_device",
    "log_device_age_days",
]


@dataclass(frozen=True)
class Profile:
    """Parameter einer Gruppe: legitim, Betrug A oder Betrug B."""

    amount_mean: float
    amount_std: float
    hour_mean: float
    hour_std: float
    transactions_per_hour: float
    distance_shape: float
    distance_scale: float
    merchant_a: float
    merchant_b: float
    new_device_probability: float
    device_age_shape: float
    device_age_scale: float


LEGITIMATE = Profile(
    amount_mean=3.3,
    amount_std=0.7,
    hour_mean=14.0,
    hour_std=4.0,
    transactions_per_hour=1.2,
    distance_shape=1.7,
    distance_scale=6.0,
    merchant_a=2.0,
    merchant_b=7.0,
    new_device_probability=0.07,
    device_age_shape=2.0,
    device_age_scale=40.0,
)

# Dieselben Zahlungen, nur der Betrag ist durch Inflation höher.
# Der Anstieg ist klein genug, dass ein einzelner Batch-Schritt den KS-Test
# meist noch nicht auslöst. Nach zwei bis drei Schritten reicht er.
LEGITIMATE_INFLATED = replace(LEGITIMATE, amount_mean=4.0, amount_std=0.7)

# Auffälliger Betrug: Nacht und hoher Betrag. Die übrigen Spalten wie legitim,
# damit Uhrzeit und Betrag die beiden starken Kriterien sind.
FRAUD_A = replace(
    LEGITIMATE,
    amount_mean=4.5,
    amount_std=0.75,
    hour_mean=2.5,
    hour_std=3.2,
    transactions_per_hour=1.6,
)

# Neue Masche: kleine Beträge, sehr oft, zu normalen Uhrzeiten.
FRAUD_B = replace(
    LEGITIMATE,
    amount_mean=3.5,
    amount_std=0.55,
    hour_mean=14.0,
    hour_std=4.0,
    transactions_per_hour=3.5,
)


def _sample_profile(rng: np.random.Generator, profile: Profile, n: int) -> np.ndarray:
    """Zieht n Zeilen. Jede Spalte kommt aus ihrer eigenen Verteilung."""
    rows = np.zeros((n, len(FEATURES)), dtype=float)
    if n == 0:
        return rows

    rows[:, 0] = rng.normal(profile.amount_mean, profile.amount_std, n)

    hour = rng.normal(profile.hour_mean, profile.hour_std, n) % 24
    rows[:, 1] = np.sin(2 * np.pi * hour / 24)
    rows[:, 2] = np.cos(2 * np.pi * hour / 24)

    rows[:, 3] = np.log1p(rng.poisson(profile.transactions_per_hour, n))
    rows[:, 4] = np.log1p(rng.gamma(profile.distance_shape, profile.distance_scale, n))
    rows[:, 5] = rng.beta(profile.merchant_a, profile.merchant_b, n)
    rows[:, 6] = rng.binomial(1, profile.new_device_probability, n)
    rows[:, 7] = np.log1p(rng.gamma(profile.device_age_shape, profile.device_age_scale, n))
    return rows


def _inflate(early: Profile, late: Profile, strength: float) -> Profile:
    """Schiebt nur den Betrag von frühen zu inflationsbedingt höheren Preisen."""
    return replace(
        early,
        amount_mean=(1.0 - strength) * early.amount_mean + strength * late.amount_mean,
        amount_std=(1.0 - strength) * early.amount_std + strength * late.amount_std,
    )


def generate_batch(
    n_samples: int,
    drift_strength: float,
    seed: int,
    fraud_rate: float = 0.08,
    legitimate: Profile = LEGITIMATE,
    legitimate_inflated: Profile = LEGITIMATE_INFLATED,
    fraud_a: Profile = FRAUD_A,
    fraud_b: Profile = FRAUD_B,
) -> pd.DataFrame:
    """Eine Batch.

    `drift_strength` 0: normale Preise, jeder Betrug ist Muster A.
    `drift_strength` 1: inflationshohe Preise, jeder Betrug ist Muster B.
    Dazwischen mischen sich Preise und Betrugsmuster.
    """
    if not 0.0 <= drift_strength <= 1.0:
        raise ValueError("drift_strength must be between 0 and 1.")
    if not 0.0 < fraud_rate < 1.0:
        raise ValueError("fraud_rate must be between 0 and 1.")
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")

    rng = np.random.default_rng(seed)
    fraud = rng.binomial(1, fraud_rate, size=n_samples).astype(int)

    prices = _inflate(legitimate, legitimate_inflated, drift_strength)
    legitimate_rows = _sample_profile(rng, prices, int((fraud == 0).sum()))
    fraud_index = np.flatnonzero(fraud == 1)
    use_b = rng.random(len(fraud_index)) < drift_strength
    pattern = np.full(n_samples, "legitimate", dtype=object)
    pattern[fraud_index[~use_b]] = "A"
    pattern[fraud_index[use_b]] = "B"

    rows = np.zeros((n_samples, len(FEATURES)), dtype=float)
    rows[fraud == 0] = legitimate_rows
    rows[pattern == "A"] = _sample_profile(rng, fraud_a, int((~use_b).sum()))
    rows[pattern == "B"] = _sample_profile(rng, fraud_b, int(use_b.sum()))

    batch = pd.DataFrame(rows, columns=FEATURES)
    batch["fraud"] = fraud
    batch["pattern"] = pattern
    return batch
