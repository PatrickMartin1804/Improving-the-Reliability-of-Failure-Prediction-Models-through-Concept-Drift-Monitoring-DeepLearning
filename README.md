# Mini experiment: concept drift monitoring

Small experiment for the seminar presentation on Poenaru-Olaru et al. (2025), "Improving the Reliability of Failure Prediction Models through Concept Drift Monitoring" (DeepTest 2025).
[IEEE Xplore](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=11026890) | [Conference page](https://conf.researchr.org/details/icse-2025/deeptest-2025-papers/1/Improving-the-Reliability-of-Failure-Prediction-Models-through-Concept-Drift-Monitori)

## What it does

A synthetic stream of card payments (10 batches) with gradual drift. Legitimate amounts slowly rise, and fraud changes from pattern A (night, high amounts) to pattern B (daytime, many small payments). Four of the eight features are pure noise.

We compare five retraining strategies, as in Table II of the paper:

- `Static`: never retrain
- `Periodic`: retrain after every batch
- `KS All`: KS test on all features
- `KS PCA`: KS test on the principal components (95% variance)
- `KS FI`: KS test only on features with above-average Random Forest importance (the paper's method)

## Files

| File | Content |
|---|---|
| `stream.py` | data generation with drift |
| `model.py` | Random Forest and ROC-AUC |
| `alarms.py` | the three KS drift detectors |
| `evaluation.py` | decay matrix, alarm matrix, retraining comparison |
| `plots.py` | the three figures, saved to `outputs/` |
| `MiniAufgabe_App/app.py` | Streamlit app with sliders |

## Run

```bash
pip install -r requirements.txt

# figures and summary table (about 20 s)
python plots.py

# web app with sliders
cd MiniAufgabe_App
streamlit run app.py
```

In the app, set the sliders in the sidebar and press "Run experiment". A run with the defaults takes about 40 s

Nothing is precomputed. The images in `outputs/` come from `python plots.py`.
