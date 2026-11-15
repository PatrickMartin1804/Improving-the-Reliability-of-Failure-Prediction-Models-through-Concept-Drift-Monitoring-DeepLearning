"""Vergleicht die fünf Retraining-Strategien aus Tabelle II des Papers:
Static, Periodic und Retraining nur bei Alarm (KS All, KS PCA, KS FI).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from alarms import alarm_ks_all, alarm_ks_fi, alarm_ks_pca
from fraud_model import roc_auc, train_on_batch
from fraud_stream import generate_batch

N_BATCHES = 10
N_SAMPLES = 1_800
OUTPUT = Path(__file__).resolve().parent / "retraining_comparison.png"
STRATEGIES = ["Static", "Periodic", "KS All", "KS PCA", "KS FI"]


def _batches(n_samples: int = N_SAMPLES, n_batches: int = N_BATCHES) -> list[pd.DataFrame]:
    return [
        generate_batch(
            n_samples=n_samples,
            drift_strength=i / (n_batches - 1),
            seed=100 + i,
        )
        for i in range(n_batches)
    ]


def _reference_split(batch: pd.DataFrame) -> pd.DataFrame:
    reference, _ = train_test_split(
        batch,
        test_size=0.3,
        stratify=batch["fraud"],
        random_state=0,
    )
    return reference


def _should_retrain(
    strategy: str,
    reference: pd.DataFrame,
    batch: pd.DataFrame,
    model,
    alpha: float,
) -> bool:
    if strategy == "Static":
        return False
    if strategy == "Periodic":
        return True
    if strategy == "KS All":
        return alarm_ks_all(reference, batch, alpha=alpha)
    if strategy == "KS PCA":
        return alarm_ks_pca(reference, batch, alpha=alpha)
    if strategy == "KS FI":
        return alarm_ks_fi(reference, batch, model, alpha=alpha)
    raise ValueError(f"Unbekannte Strategie: {strategy}")


def evaluate_retraining(
    alpha: float = 0.05,
    n_samples: int = N_SAMPLES,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[int]]]:
    """Simuliert den Produktionsbetrieb ab Batch 1 (Startmodell aus Batch 0).

    Für jedes neue Batch t = 1..9:
      1. Aktuelles Modell bewertet Batch t (ROC-AUC).
      2. Falls t < 9: Strategie prüft, ob auf Batch t neu trainiert werden muss.
         Nur dann werden Labels für Batch t benötigt und Modell + Referenz aktualisiert.
    """
    batches = _batches(n_samples=n_samples)
    initial_model, _ = train_on_batch(batches[0])
    initial_reference = _reference_split(batches[0])

    max_retrainings = len(batches) - 2  # Entscheidungen nach Batch 1..8 für die Folge-Batches
    max_labels = sum(len(batches[t]) for t in range(1, len(batches) - 1))

    curves: dict[str, list[float]] = {}
    retrain_at: dict[str, list[int]] = {}
    labels_used: dict[str, int] = {}

    for strategy in STRATEGIES:
        model = initial_model
        reference = initial_reference
        aucs: list[float] = []
        retrains: list[int] = []
        n_labels = 0

        for t in range(1, len(batches)):
            batch_t = batches[t]
            aucs.append(roc_auc(model, batch_t))

            if t < len(batches) - 1 and _should_retrain(strategy, reference, batch_t, model, alpha):
                retrains.append(t)
                n_labels += len(batch_t)
                model, _ = train_on_batch(batch_t)
                reference = _reference_split(batch_t)

        curves[strategy] = aucs
        retrain_at[strategy] = retrains
        labels_used[strategy] = n_labels

    batch_indices = list(range(1, len(batches)))
    curves_df = pd.DataFrame(curves, index=batch_indices)
    curves_df.index.name = "Batch"

    static_auc = float(np.mean(curves["Static"]))
    summary_rows = []
    for strategy in STRATEGIES:
        mean_auc = float(np.mean(curves[strategy]))
        n_retr = len(retrain_at[strategy])
        retr_portion = n_retr / max_retrainings
        label_portion = labels_used[strategy] / max_labels
        improvement = mean_auc - static_auc

        erc = improvement / retr_portion if retr_portion > 0 else np.nan
        elc = improvement / label_portion if label_portion > 0 else np.nan

        summary_rows.append({
            "Strategie": strategy,
            "ROC-AUC": round(mean_auc, 3),
            "Retrainings": f"{n_retr}/{max_retrainings}",
            "Retr. (%)": round(retr_portion * 100, 1),
            "Labels (%)": round(label_portion * 100, 1),
            "ERC": round(erc, 3) if not np.isnan(erc) else np.nan,
            "ELC": round(elc, 3) if not np.isnan(elc) else np.nan,
            "Trainiert nach Batch": str(retrain_at[strategy]),
        })

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, curves_df, retrain_at


def plot_retraining(
    summary: pd.DataFrame,
    curves: pd.DataFrame,
    retrain_at: dict[str, list[int]],
) -> plt.Figure:
    styles = {
        "Static": {"color": "#c0392b", "linestyle": "--", "linewidth": 2.0},
        "Periodic": {"color": "#2c3e50", "linestyle": ":", "linewidth": 2.2},
        "KS All": {"color": "#2980b9", "linestyle": "-", "linewidth": 1.9},
        "KS PCA": {"color": "#8e44ad", "linestyle": "-", "linewidth": 1.9},
        "KS FI": {"color": "#27ae60", "linestyle": "-", "linewidth": 2.2},
    }
    markers = {
        "KS All": ("o", 85),
        "KS PCA": ("s", 52),
        "KS FI": ("^", 65),
    }

    fig, (ax_curve, ax_cost) = plt.subplots(
        1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    x = curves.index.to_numpy()
    x_labels = [f"{b}\n({b / (N_BATCHES - 1):.2f})" for b in x]

    for strategy in STRATEGIES:
        y = curves[strategy].to_numpy()
        ax_curve.plot(x, y, label=strategy, **styles[strategy])

        if strategy in markers and retrain_at[strategy]:
            marker, size = markers[strategy]
            rx = retrain_at[strategy]
            ry = [curves.loc[b, strategy] for b in rx]
            ax_curve.scatter(
                rx,
                ry,
                marker=marker,
                color=styles[strategy]["color"],
                s=size,
                zorder=5,
                edgecolors="white",
                linewidths=0.8,
            )

    ax_curve.set_xticks(x, x_labels, fontsize=8)
    ax_curve.set_ylim(0.42, 1.0)
    ax_curve.set_xlabel("Getestet auf Batch (Drift)")
    ax_curve.set_ylabel("ROC-AUC")
    ax_curve.set_title("ROC-AUC über die Zeit (Punkte = Alarm & Retraining)")
    ax_curve.grid(True, alpha=0.25)
    ax_curve.legend(loc="lower left", fontsize=8.5)

    y_pos = np.arange(len(STRATEGIES))
    bar_height = 0.36
    auc_vals = summary["ROC-AUC"].to_numpy()
    retr_vals = summary["Retr. (%)"].to_numpy() / 100.0

    bars_auc = ax_cost.barh(
        y_pos - bar_height / 2,
        auc_vals,
        height=bar_height,
        color="#27ae60",
        alpha=0.85,
        label="Mittlere ROC-AUC",
    )
    bars_cost = ax_cost.barh(
        y_pos + bar_height / 2,
        retr_vals,
        height=bar_height,
        color="#e67e22",
        alpha=0.85,
        label="Anteil Retrainings / Labels",
    )

    for bar, val in zip(bars_auc, auc_vals):
        ax_cost.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)
    for bar, val, erc in zip(bars_cost, retr_vals, summary["ERC"]):
        erc_txt = f" (ERC {erc:.2f})" if pd.notna(erc) else ""
        ax_cost.text(
            val + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val * 100:.0f} %{erc_txt}",
            va="center",
            fontsize=8,
        )

    ax_cost.set_yticks(y_pos, STRATEGIES)
    ax_cost.invert_yaxis()
    ax_cost.set_xlim(0.0, 1.32)
    ax_cost.set_xlabel("Wert (0 bis 1)")
    ax_cost.set_title("Genauigkeit vs. Retraining-/Label-Aufwand")
    ax_cost.grid(True, axis="x", alpha=0.25)
    ax_cost.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    return fig


def main() -> pd.DataFrame:
    summary, curves, retrain_at = evaluate_retraining()
    fig = plot_retraining(summary, curves, retrain_at)
    fig.savefig(OUTPUT, dpi=160, bbox_inches="tight")
    print(summary.to_string(index=False))
    print("\nROC-AUC pro Batch:")
    print(curves.round(3).to_string())
    print(f"\nGrafik: {OUTPUT}")
    return summary


if __name__ == "__main__":
    main()
