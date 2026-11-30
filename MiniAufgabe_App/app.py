"""Streamlit front end for the concept-drift mini experiment.

Start with:  streamlit run app.py   (from inside MiniAufgabe_App/)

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

# Two caches, so identical settings are never computed twice
#   data_cache:  (n_batches, n_samples, fraud_rate)        -> batches, decay matrix
#   alpha_cache: ((n_batches, n_samples, fraud_rate), alpha) -> alarms, retraining results
st.session_state.setdefault("data_cache", {})
st.session_state.setdefault("alpha_cache", {})
st.session_state.setdefault("active", None)  # (data_params, alpha) of the results on screen

# alpha values are spread on a log scale. With 2000 payments per batch the KS test is very
# sensitive: everything below 1e-6 behaves the same, and above 0.2 nearly every batch alarms.
ALPHA_OPTIONS = [1e-6, 1e-5, 1e-4, 1e-3, 0.005, 0.01, 0.05, 0.1, 0.2]


def fmt_alpha(a: float) -> str:
    return f"{a:.6f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------- computation
def run_experiment(data_params: tuple, alpha: float):
    """Computes only what is missing, with visible progress and timings."""
    data_cache, alpha_cache = st.session_state["data_cache"], st.session_state["alpha_cache"]
    need_data = data_params not in data_cache
    need_alpha = (data_params, alpha) not in alpha_cache
    if not need_data and not need_alpha:
        st.toast("Same settings as before, showing stored results.")
        return

    n_batches, n_samples, fraud_rate = data_params
    started = time.time()
    progress = st.progress(0.0, text="Starting ...")

    with st.status("Running experiment ...", expanded=True) as status:

        def step(label: str, frac: float, fn):
            progress.progress(frac, text=label)
            st.write(f"{label} ...")
            t = time.time()
            out = fn()
            st.write(f"done in {time.time() - t:.1f}s")
            return out

        if need_data:
            batches = step("1/4  Generating data stream", 0.05,
                           lambda: generate_stream(n_batches=n_batches, n_samples=n_samples, fraud_rate=fraud_rate))
            scores = step("2/4  Training one model per batch (model decay matrix)", 0.40,
                          lambda: performance_matrix(batches))
            data_cache[data_params] = {"batches": batches, "scores": scores}
        else:
            st.write("1/4 and 2/4  Data stream and model decay matrix: reused (only alpha changed)")
            progress.progress(0.6, text="Reusing data and decay matrix")
            batches = data_cache[data_params]["batches"]

        grids = step("3/4  Running KS drift tests (alarm matrices)", 0.70,
                     lambda: alarm_matrices(batches, alpha=alpha))
        summary, curves, retrain_at = step("4/4  Simulating retraining strategies", 0.95,
                                           lambda: evaluate_retraining(batches, alpha=alpha))
        alpha_cache[(data_params, alpha)] = {
            "grids": grids, "summary": summary, "curves": curves, "retrain_at": retrain_at,
        }

        total = time.time() - started
        progress.progress(1.0, text=f"Finished in {total:.1f}s")
        status.update(label=f"Experiment finished in {total:.1f}s", state="complete", expanded=False)


# -------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Data settings")
    st.caption("Changing these recomputes everything.")
    n_batches = st.slider("Number of batches", 4, 12, 10, help="More batches means a longer stream and more models to train.")
    n_samples = st.slider("Payments per batch", 500, 4000, 2000, step=250,
                          help="More payments make the KS test more sensitive and the AUC less noisy, but slower.")
    fraud_rate = st.slider("Fraud rate", 0.02, 0.20, 0.08, step=0.01,
                           help="Share of fraudulent payments in each batch.")

    st.header("Detector setting")
    st.caption("Changing this only recomputes alarms and retraining. The model decay stays as it is.")
    alpha = st.select_slider(
        "KS significance level (alpha)", options=ALPHA_OPTIONS, value=0.05, format_func=fmt_alpha,
        help="Smaller alpha means fewer alarms and fewer retrainings. The threshold per feature is "
             "alpha divided by the number of tested features (Bonferroni).",
    )

    data_params = (n_batches, n_samples, fraud_rate)
    sidebar_status = st.empty()  # filled below, and again after a run
    run_clicked = st.button("Run experiment", type="primary", width="stretch")

    st.header("Display options")
    st.caption("These only change the visualization, nothing is recomputed.")
    show_table = st.checkbox("Show results table", value=True)
    dpi = st.select_slider("Figure sharpness (dpi)", options=[60, 80, 100, 130], value=80)


def update_sidebar_status():
    active_now = st.session_state["active"]
    if active_now is None:
        sidebar_status.info("No results yet. Press the button to run.")
    elif active_now == (data_params, alpha):
        sidebar_status.success("Results match the current settings.")
    elif active_now[0] == data_params:
        sidebar_status.warning("Only alpha changed. Run recomputes alarms and retraining only.")
    else:
        sidebar_status.warning("Settings changed. Run recomputes everything.")


update_sidebar_status()
if run_clicked:
    run_experiment(data_params, alpha)
    st.session_state["active"] = (data_params, alpha)
    update_sidebar_status()

active = st.session_state["active"]
data_results = st.session_state["data_cache"].get(active[0]) if active else None
alpha_results = st.session_state["alpha_cache"].get(active) if active else None


def show(fig: plt.Figure):
    fig.set_dpi(dpi)
    st.pyplot(fig, clear_figure=True)


def results_banner(uses_alpha: bool) -> bool:
    """Tell the user whether the view on screen matches the current slider values.

    The model decay view does not depend on alpha, so it stays valid when only alpha changed.
    """
    if active is None:
        st.info("No results yet. Set the parameters in the sidebar and press **Run experiment**.")
        return False
    used_data, used_alpha = active
    data_changed = used_data != data_params
    alpha_changed = used_alpha != alpha
    stale = data_changed or (uses_alpha and alpha_changed)
    desc = f"{used_data[0]} batches, {used_data[1]} payments each, fraud rate {used_data[2]:.0%}"
    if uses_alpha:
        desc += f", alpha {fmt_alpha(used_alpha)}"
    if stale:
        st.warning(f"Settings changed since the last run, this view is outdated (shown: {desc}). "
                   "Press **Update results**.")
    else:
        st.success(f"Results for: {desc}")
    return True


# ----------------------------------------------------------------------- tabs
tab_drift, tab_perf, tab_alarm, tab_retrain = st.tabs(
    ["Drift explorer (instant)", "Model decay", "Alarm timing", "Retraining comparison"]
)

with tab_drift:
    st.subheader("What does the drift look like?")
    st.write("Slide the drift strength and watch how legitimate payments and the two fraud patterns shift. "
             "This tab is independent of the other settings and needs no training.")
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
    if results_banner(uses_alpha=False):
        show(plot_performance(data_results["scores"]))

with tab_alarm:
    st.subheader("When do the drift detectors trigger?")
    if results_banner(uses_alpha=True):
        show(plot_alarms(alpha_results["grids"]))

with tab_retrain:
    st.subheader("Retraining strategies: accuracy vs. cost")
    if results_banner(uses_alpha=True):
        show(plot_retraining(alpha_results["summary"], alpha_results["curves"], alpha_results["retrain_at"]))
        st.caption("A dot marks a batch where the detector raised an alarm. The retrained model is used from the next batch on.")
        if show_table:
            st.dataframe(alpha_results["summary"], width="stretch", hide_index=True)
        with st.expander("Why is the accuracy sometimes higher on the batch after a retrain?"):
            st.markdown(
                "- **Order of events.** Each batch is scored first with the current model. Only then "
                "the detector decides about retraining. So the value at a dot is the score of the *old* model. "
                "The model trained on that batch is first used on the next batch, and the step up there is the "
                "effect of the retraining.\n"
                "- **Distance to the data.** The new model is only one drift step behind the next batch. "
                "The old model was several steps behind.\n"
                "- **Noise.** A batch has only about 160 fraud cases, so the ROC-AUC of the same model "
                "moves by roughly 0.02 from sample to sample. The mix of fraud pattern A and B also changes "
                "how easy fraud is to separate, so small ups and downs also appear without any retraining "
                "(see the Static curve)."
            )
