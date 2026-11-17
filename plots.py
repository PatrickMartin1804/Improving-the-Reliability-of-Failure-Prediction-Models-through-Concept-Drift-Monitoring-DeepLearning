"""5. Visualizations: generates all three figures for the mini experiment."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation import STRATEGIES, alarm_matrices, batch_labels, evaluate_retraining, performance_matrix
from stream import generate_stream

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
ALARM_COLORS = {"KS All": "#2980b9", "KS PCA": "#8e44ad", "KS FI": "#27ae60"}


def plot_performance(scores: pd.DataFrame) -> plt.Figure:
    """Heatmap of model performance degradation without retraining."""
    values = scores.to_numpy()
    n = len(scores)

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    img = ax.imshow(values, vmin=0.4, vmax=1.0, cmap="RdYlGn")
    fig.colorbar(img, ax=ax, label="ROC-AUC")

    for i in range(n):
        for j in range(i, n):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8)

    ax.set_xticks(range(n), scores.columns)
    ax.set_yticks(range(n), scores.index)
    ax.set_xlabel("Tested on Batch (Drift)")
    ax.set_ylabel("Model Trained on Batch (Drift)")
    ax.set_title("Model Performance Without Retraining")
    fig.tight_layout()
    return fig


def plot_alarms(grids: dict[str, np.ndarray]) -> plt.Figure:
    """Three upper-triangular heatmaps showing when KS All, KS PCA, and KS FI trigger."""
    first_grid = next(iter(grids.values()))
    n = first_grid.shape[0]
    labels = batch_labels(n)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), sharey=True)
    for ax, (name, grid) in zip(axes, grids.items()):
        ax.imshow(grid, vmin=0, vmax=1, cmap="RdYlGn_r")
        for i in range(n):
            for j in range(i, n):
                ax.text(j, i, str(int(grid[i, j])), ha="center", va="center", fontsize=7.5)
        ax.set_xticks(range(n), labels, fontsize=7)
        ax.set_yticks(range(n), labels, fontsize=7)
        ax.set_xlabel("Tested on Batch")
        ax.set_title(name)

    axes[0].set_ylabel("Reference Batch")
    fig.suptitle("Drift Alarm Timing (1 = Alarm, 0 = Quiet)", y=1.02)
    fig.tight_layout()
    return fig


def plot_retraining(
    summary: pd.DataFrame,
    curves: pd.DataFrame,
    retrain_at: dict[str, list[int]],
) -> plt.Figure:
    """Left: ROC-AUC curves for the three detectors. Right: accuracy vs. cost (ERC)."""
    fig = plt.figure(figsize=(14, 6.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.4, 1.0], hspace=0.38, wspace=0.25)

    x = curves.index.to_numpy()
    n_batches = len(x) + 1
    x_labels = [f"{b}\n({b / (n_batches - 1):.2f})" for b in x]
    max_retr = len(x) - 1

    # Left column: ROC-AUC over batches for KS All, KS PCA, KS FI
    for idx, (strategy, color) in enumerate(ALARM_COLORS.items()):
        ax = fig.add_subplot(gs[idx, 0])
        retrains = retrain_at[strategy]
        avg_auc = float(summary.loc[summary["Strategy"] == strategy, "ROC-AUC"].iloc[0])

        ax.fill_between(x, curves["Static"], curves["Periodic"], color="#dfe6e9", alpha=0.55)
        ax.plot(x, curves["Periodic"], "k:", lw=1.8, label=f"Periodic ({max_retr}/{max_retr})")
        ax.plot(x, curves["Static"], "r--", lw=1.7, label=f"Static (0/{max_retr})")
        ax.plot(x, curves[strategy], color=color, lw=2.3, label="Detector Strategy")

        if retrains:
            ax.scatter(retrains, curves.loc[retrains, strategy], color=color, s=65, zorder=5, label="Alarm -> Retrain")
            for b in retrains:
                ax.axvline(b, color=color, alpha=0.14, lw=6)

        ax.set_title(f"{strategy}: Average ROC-AUC {avg_auc:.3f} | {len(retrains)}/{max_retr} Retrainings", fontsize=9.5, color=color, loc="left")
        ax.set_ylim(0.42, 0.97)
        ax.set_ylabel("ROC-AUC", fontsize=8.5)
        ax.grid(True, alpha=0.25)

        if idx == 0:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.42), ncol=4, fontsize=8)
        if idx < 2:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xticks(x, x_labels, fontsize=8)
            ax.set_xlabel("Tested on Batch (Drift)")

    # Right column: horizontal bar chart comparing accuracy vs. retraining/labeling cost
    ax_bar = fig.add_subplot(gs[:, 1])
    y = np.arange(len(STRATEGIES))
    h = 0.36
    auc_vals = summary["ROC-AUC"].to_numpy()
    cost_vals = summary["Retr. (%)"].to_numpy() / 100.0

    bars_auc = ax_bar.barh(y - h / 2, auc_vals, height=h, color="#27ae60", alpha=0.85, label="Average ROC-AUC")
    bars_cost = ax_bar.barh(y + h / 2, cost_vals, height=h, color="#e67e22", alpha=0.85, label="Retraining / Label Share")

    ax_bar.bar_label(bars_auc, labels=[f"{v:.3f}" for v in auc_vals], padding=4, fontsize=8.5)
    cost_labels = [
        f"{c * 100:.0f}% (ERC {erc:.2f})" if pd.notna(erc) else f"{c * 100:.0f}%"
        for c, erc in zip(cost_vals, summary["ERC"])
    ]
    ax_bar.bar_label(bars_cost, labels=cost_labels, padding=4, fontsize=8.5)

    ax_bar.set_yticks(y, STRATEGIES)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0.0, 1.35)
    ax_bar.set_xlabel("Score / Share (0 to 1)")
    ax_bar.set_title("Accuracy vs. Retraining & Labeling Cost", fontsize=10.5, fontweight="bold")
    ax_bar.grid(True, axis="x", alpha=0.25)
    ax_bar.legend(loc="lower right", fontsize=8.5)
    return fig


def main():
    """Run all three experiments from scratch and save the plots to outputs/."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    batches = generate_stream()

    scores = performance_matrix(batches)
    plot_performance(scores).savefig(OUTPUT_DIR / "batch_performance.png", dpi=160, bbox_inches="tight")

    grids = alarm_matrices(batches)
    plot_alarms(grids).savefig(OUTPUT_DIR / "alarm_timing.png", dpi=160, bbox_inches="tight")

    summary, curves, retrain_at = evaluate_retraining(batches)
    plot_retraining(summary, curves, retrain_at).savefig(OUTPUT_DIR / "retraining_comparison.png", dpi=160, bbox_inches="tight")

    print("=== Retraining Comparison (analogous to Table II in the paper) ===")
    print(summary.to_string(index=False))
    print(f"\nSaved figures to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
