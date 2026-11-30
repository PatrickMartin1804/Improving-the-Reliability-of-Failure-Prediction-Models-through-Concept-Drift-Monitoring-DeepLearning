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

## Screenshots of the app

Default settings (10 batches, 2000 payments, 8% fraud, alpha 0.05).

The drift explorer shows how the feature distributions change at drift strength 1.0. No training needed.

![Drift explorer](screenshots/1_drift_explorer.png)

Progress while an experiment is running:

![Running](screenshots/0_running.png)

A model trained on an early batch gets worse on later batches (ROC-AUC of the batch 0 model drops from 0.99 to 0.41):

![Model decay](screenshots/2_model_decay.png)

When each detector raises an alarm:

![Alarm timing](screenshots/3_alarm_timing.png)

Retraining strategies compared. `KS FI` reaches an average ROC-AUC of 0.853 with 4 of 8 retrainings. `Periodic` reaches 0.862 with 8 of 8 and `Static` 0.680 with none.

![Retraining comparison](screenshots/4_retraining.png)
