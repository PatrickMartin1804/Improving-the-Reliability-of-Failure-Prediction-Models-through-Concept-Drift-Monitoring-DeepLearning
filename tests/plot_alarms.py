"""Wann die drei Alarme anschlagen: jedes Batch gegen sich und alle späteren."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from alarms import alarm_ks_all, alarm_ks_fi, alarm_ks_pca
from fraud_model import train_on_batch
from fraud_stream import generate_batch

N_BATCHES = 10
N_SAMPLES = 6_000
OUTPUT = Path(__file__).resolve().parent / "alarm_timing.png"
ALARMS = ["KS All", "KS PCA", "KS FI"]


def _batches() -> list[pd.DataFrame]:
    return [
        generate_batch(
            n_samples=N_SAMPLES,
            drift_strength=i / (N_BATCHES - 1),
            seed=100 + i,
        )
        for i in range(N_BATCHES)
    ]


def _reference_split(batch: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    reference, held_out = train_test_split(
        batch,
        test_size=0.3,
        stratify=batch["fraud"],
        random_state=0,
    )
    return reference, held_out


def alarm_timing() -> pd.DataFrame:
    """Eine Zeile pro Paar. Die Diagonale ist der zurückgehaltene Teil desselben Batches."""
    batches = _batches()
    rows = []
    for i, batch in enumerate(batches):
        model, _ = train_on_batch(batch)
        reference, held_out = _reference_split(batch)
        for j in range(i, N_BATCHES):
            current = held_out if j == i else batches[j]
            rows.append({
                "trainiert": i,
                "getestet": j,
                "drift_train": round(i / (N_BATCHES - 1), 2),
                "drift_test": round(j / (N_BATCHES - 1), 2),
                "KS All": alarm_ks_all(reference, current),
                "KS PCA": alarm_ks_pca(reference, current),
                "KS FI": alarm_ks_fi(reference, current, model),
            })
    return pd.DataFrame(rows)


def plot_alarm_timing(timing: pd.DataFrame) -> plt.Figure:
    labels = [f"{i}\n({i / (N_BATCHES - 1):.2f})" for i in range(N_BATCHES)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, name in zip(axes, ALARMS):
        grid = np.full((N_BATCHES, N_BATCHES), np.nan)
        for _, row in timing.iterrows():
            grid[int(row["trainiert"]), int(row["getestet"])] = float(row[name])
        ax.imshow(grid, vmin=0, vmax=1, cmap="RdYlGn_r")
        for i in range(N_BATCHES):
            for j in range(N_BATCHES):
                if np.isnan(grid[i, j]):
                    continue
                ax.text(j, i, "1" if grid[i, j] == 1 else "0", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(N_BATCHES), labels, fontsize=7)
        ax.set_yticks(range(N_BATCHES), labels, fontsize=7)
        ax.set_xlabel("Getestet auf Batch")
        ax.set_ylabel("Referenz-Batch")
        ax.set_title(name)
    fig.suptitle("1 = Alarm, 0 = ruhig", y=1.02)
    fig.tight_layout()
    return fig


def main() -> pd.DataFrame:
    timing = alarm_timing()
    fig = plot_alarm_timing(timing)
    fig.savefig(OUTPUT, dpi=160, bbox_inches="tight")
    print(timing.to_string(index=False))
    print(f"\nGrafik: {OUTPUT}")
    return timing


if __name__ == "__main__":
    main()
