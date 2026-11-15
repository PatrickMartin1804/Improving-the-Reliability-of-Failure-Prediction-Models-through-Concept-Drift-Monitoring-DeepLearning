"""Zehn Batches, pro Batch ein Modell, AUC auf diesem und allen späteren Batches."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud_model import roc_auc, train_on_batch
from fraud_stream import generate_batch

N_BATCHES = 10
N_SAMPLES = 1_800
OUTPUT = Path(__file__).resolve().parent / "batch_performance.png"


def performance_matrix() -> pd.DataFrame:
    """Zeile = Modell aus diesem Batch, Spalte = Batch, auf dem es getestet wird."""
    batches = [
        generate_batch(
            n_samples=N_SAMPLES,
            drift_strength=i / (N_BATCHES - 1),
            seed=100 + i,
        )
        for i in range(N_BATCHES)
    ]

    scores = np.full((N_BATCHES, N_BATCHES), np.nan)
    for i, batch in enumerate(batches):
        model, current = train_on_batch(batch)

        for j in range(i, N_BATCHES):
            evaluation = current if j == i else batches[j]
            scores[i, j] = roc_auc(model, evaluation)

    labels = [f"{i}\n({i / (N_BATCHES - 1):.2f})" for i in range(N_BATCHES)]
    return pd.DataFrame(scores, index=labels, columns=labels)


def plot_performance(scores: pd.DataFrame) -> plt.Figure:
    values = scores.to_numpy()
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(values, vmin=0.4, vmax=1.0, cmap="RdYlGn")
    fig.colorbar(image, ax=ax, label="ROC-AUC")

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isnan(values[i, j]):
                continue
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8)

    ax.set_xticks(range(N_BATCHES), scores.columns)
    ax.set_yticks(range(N_BATCHES), scores.index)
    ax.set_xlabel("Getestet auf Batch (Drift)")
    ax.set_ylabel("Modell trainiert auf Batch (Drift)")
    ax.set_title("Aktuelles und späteres Batch, ohne Neutrainieren auf die Zukunft")
    fig.tight_layout()
    return fig


def main() -> pd.DataFrame:
    scores = performance_matrix()
    fig = plot_performance(scores)
    fig.savefig(OUTPUT, dpi=160)
    print(scores.round(3).to_string())
    print(f"\nGrafik: {OUTPUT}")
    return scores


if __name__ == "__main__":
    main()
