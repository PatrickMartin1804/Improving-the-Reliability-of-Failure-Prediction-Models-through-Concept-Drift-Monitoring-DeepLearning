"""Streamlit front end for the concept-drift mini experiment.

Start with:  streamlit run app.py   (from inside MiniAufgabe_App/)

The app only *imports* the existing modules from the parent folder (MiniAufgabe/), nothing there is changed.
Nothing is trained until the user presses "Run experiment".
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

# Make the original experiment code importable
EXPERIMENT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXPERIMENT_DIR))

from evaluation import alarm_matrices, evaluate_retraining, performance_matrix  # noqa: E402
from plots import plot_alarms, plot_performance, plot_retraining  # noqa: E402
from stream import FEATURES, generate_batch, generate_stream  # noqa: E402

st.set_page_config(page_title="Concept Drift Mini Experiment", layout="wide")
st.title("Concept Drift in Fraud Detection")

# results_cache: params -> results (so identical settings are never computed twice)
st.session_state.setdefault("results_cache", {})
st.session_state.setdefault("active_params", None)


# ---------------------------------------------------------------- computation
def run_experiment(params: tuple) -> dict:
    """Runs the whole pipeline with visible progress and timings."""
    n_batches, n_samples, fraud_rate, alpha = params
    started = time.time()
    progress = st.progress(0.0, text="Starting ...")

    with st.status("Running experiment ...", expanded=True) as status:
        steps = [
            ("1/4  Generating data stream", 0.05),
            ("2/4  Training one model per batch (model decay matrix)", 0.40),
            ("3/4  Running KS drift tests (alarm matrices)", 0.70),
            ("4/4  Simulating retraining strategies", 0.95),
        ]

        def begin(i: int):
            label, frac = steps[i]
            progress.progress(frac, text=label)
            st.write(f"{label} ...")

        begin(0)
        t = time.time()
        batches = generate_stream(n_batches=n_batches, n_samples=n_samples, fraud_rate=fraud_rate)
        st.write(f"done in {time.time() - t:.1f}s")

        begin(1)
        t = time.time()
        scores = performance_matrix(batches)
        st.write(f"done in {time.time() - t:.1f}s")

        begin(2)
        t = time.time()
        grids = alarm_matrices(batches, alpha=alpha)
        st.write(f"done in {time.time() - t:.1f}s")

        begin(3)
        t = time.time()
        summary, curves, retrain_at = evaluate_retraining(batches, alpha=alpha)
        st.write(f"done in {time.time() - t:.1f}s")

        total = time.time() - started
        progress.progress(1.0, text=f"Finished in {total:.1f}s")
        status.update(label=f"Experiment finished in {total:.1f}s", state="complete", expanded=False)

    return {"scores": scores, "grids": grids, "summary": summary, "curves": curves, "retrain_at": retrain_at}


# -------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Simulation parameters")
    st.caption("Changing these needs a new run (press the button).")
    n_batches = st.slider("Number of batches", 4, 12, 10)
    n_samples = st.slider("Payments per batch", 500, 4000, 2000, step=250)
    fraud_rate = st.slider("Fraud rate", 0.02, 0.20, 0.08, step=0.01)
    alpha = st.select_slider("KS significance level (alpha)", options=[0.001, 0.01, 0.05, 0.10], value=0.05)
    run_clicked = st.button("Run experiment", type="primary", width="stretch")

    st.header("Display options")
    st.caption("These only change the visualization, no recomputation.")
    show_table = st.checkbox("Show results table", value=True)
    dpi = st.select_slider("Figure sharpness (dpi)", options=[60, 80, 100, 130], value=80)

current_params = (n_batches, n_samples, fraud_rate, alpha)
cache = st.session_state["results_cache"]

# Placeholder shown while computing; cleared afterwards
if run_clicked:
    if current_params not in cache:
        cache[current_params] = run_experiment(current_params)
    st.session_state["active_params"] = current_params

active = st.session_state["active_params"]
results = cache.get(active) if active is not None else None


def show(fig: plt.Figure):
    fig.set_dpi(dpi)
    st.pyplot(fig, clear_figure=True)


def results_banner():
    """Tell the user whether the visible results match the current slider values."""
    if results is None:
        st.info("No results yet. Set the parameters in the sidebar and press **Run experiment**.")
        return False
    if active != current_params:
        st.warning(
            "Sliders changed since the last run, so these results are outdated. "
            "Press **Run experiment** to update."
        )
    else:
        st.success(
            f"Results for: {active[0]} batches, {active[1]} payments each, "
            f"fraud rate {active[2]:.0%}, alpha {active[3]}"
        )
    return True


# ----------------------------------------------------------------------- tabs
tab_drift, tab_perf, tab_alarm, tab_retrain = st.tabs(
    ["Drift explorer (instant)", "Model decay", "Alarm timing", "Retraining comparison"]
)

with tab_drift:
    st.subheader("What does the drift look like?")
    st.write("Slide the drift strength and watch how legitimate payments and the two fraud patterns shift. "
             "This tab is cheap and needs no training.")
    drift = st.slider("Drift strength", 0.0, 1.0, 0.0, step=0.05)
    batch = generate_batch(n_samples=3000, drift_strength=drift, seed=1, fraud_rate=0.08)

    colors = {"legitimate": "#7f8c8d", "A": "#c0392b", "B": "#e67e22"}
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, feature in zip(axes, FEATURES[:4]):
        for pattern, color in colors.items():
            values = batch.loc[batch["pattern"] == pattern, feature]
            if len(values):
                ax.hist(values, bins=30, density=True, alpha=0.55, color=color, label=pattern)
        ax.set_title(feature, fontsize=10)
    axes[0].legend(title="Pattern", fontsize=8)
    fig.tight_layout()
    show(fig)

with tab_perf:
    st.subheader("Model performance without retraining")
    if results_banner():
        show(plot_performance(results["scores"]))

with tab_alarm:
    st.subheader("When do the drift detectors trigger?")
    if results_banner():
        show(plot_alarms(results["grids"]))

with tab_retrain:
    st.subheader("Retraining strategies: accuracy vs. cost")
    if results_banner():
        show(plot_retraining(results["summary"], results["curves"], results["retrain_at"]))
        if show_table:
            st.dataframe(results["summary"], width="stretch", hide_index=True)
