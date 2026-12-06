# CausalTwin AI — Causal Digital Twin for Root-Cause Discovery & Minimal Intervention

> **Most ML predicts WHAT will fail. CausalTwin discovers WHY a system fails, separates correlation from true intervention-based causality, simulates what-if `do()` interventions, and recommends the SMALLEST intervention that prevents failure.**

---

## Problem

In industrial predictive maintenance, standard supervised ML models (Random Forest, XGBoost) routinely achieve high ROC-AUC by latching onto **spurious correlates**—such as a vibration sensor driven by ambient temperature, or downstream collider sensors like power draw and acoustic emission. When operators act on naive feature importances (e.g., trying to dampen vibration), failure risk barely moves (`<1%`), while true upstream causal levers remain untouched.

## Approach

CausalTwin builds a full **Time-Lagged Structural Causal Digital Twin** locally without external APIs:

1. **Ground-Truth Manufacturing SCM (`data/simulator.py`)**: Generates a 14-variable, 1-minute resolution time series (22,000+ rows) with 1–4 minute lags, merged discrete operational events (`maintenance_event`, `alarm_event`, `batch_change`), an environmental confounder (`ambient_temp`), a multi-hop mediator chain (`coolant_flow → bearing_temp → motor_load_stress → failure`), collider sensors (`power_draw_sensor`, `acoustic_emission_sensor`), a spurious correlate (`vibration_sensor`), and a regime drift at 60% of the timeline.
2. **Ensemble Time-Lagged Causal Discovery (`core/discovery.py`)**: Combines PCMCI-style Momentary Conditional Independence (partial-correlation pruning conditioning on parent sets and autoregressive lags) with multivariate VAR/Granger lagged regression and domain constraints (no future→past edges, no sensor parents for controls, `failure` is a sink).
3. **Dynamic Causal Graph (`core/graph.py`)**: Sliding-window graph re-estimation tracking edge stability, structural drift timestamps, and streaming batch ingestion (`ingest_batch`).
4. **Structural Causal Model & `do()` Engine (`core/scm.py`, `core/simulator.py`)**: Fits structural equations and empirical residual distributions per node. Executes true Pearlian `do(X = x)` interventions by cutting incoming edges to intervened variables and propagating lagged effects in topological order across 1,000 Common-Random-Numbers Monte Carlo rollouts.
5. **Minimal Intervention Recommender (`core/recommender.py`)**: Searches single-variable, pairwise, and greedy multi-variable interventions over actionable controls within safe physical bounds to minimize cost-weighted % change while reaching target failure probability, and explicitly flags spurious sensors as **"NOT worth changing"**.
6. **Confidence & Refutation Layer (`core/explain.py`)**: Checks sample size, edge stability, positivity overlap, drift alerts, placebo interventions, and split-half subset consistency, generating plain-English explanations.
7. **Naive ML Baseline (`core/baseline.py`)**: Trains a Random Forest failure classifier to contrast *"What correlation says"* vs *"What causality says"*.

## Architecture

```text
+------------------------+     +---------------------------+     +-------------------------+
| Manufacturing SCM      | --> | Ensemble Causal Discovery | --> | Dynamic Causal Graph    |
| & CSV Ingestion        |     | (PCMCI + VAR/Granger)     |     | (Stability + Drift)     |
+------------------------+     +---------------------------+     +-------------------------+
            |                                |
            v                                v
+------------------------+     +---------------------------+     +-------------------------+
| Naive ML Baseline      |     | Fitted Lagged SCM         | --> | do() What-If Simulator  |
| (RandomForest + Corr)  |     | (Equations + Residuals)   |     | (1,000 MC Rollouts)     |
+------------------------+     +---------------------------+     +-------------------------+
            |                                                               |
            +------------------------------+--------------------------------+
                                           v
                        +-------------------------------------+
                        | Minimal Intervention Recommender    |
                        | + Confidence, Refutation & Explain  |
                        +-------------------------------------+
                                           |
                                           v
                        +-------------------------------------+
                        | Streamlit 6-Tab Dark Dashboard      |
                        | (app.py) + Live Stream Demo         |
                        +-------------------------------------+
```

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the headless end-to-end demo and test suite:

```bash
python run_demo.py
pytest -v
```

## Verified Results (22,000-Row Manufacturing Digital Twin)

| Metric | Observed Result |
| --- | --- |
| Discovery Precision / Recall / F1 | **1.000 / 1.000 / 1.000** (SHD = 0) |
| Spurious Edges Rejected | `vibration_sensor`, `power_draw_sensor`, `acoustic_emission_sensor` (**100% rejected**) |
| Naive Baseline ROC-AUC | **0.942** (ranks `power_draw_sensor` #3 & `vibration_sensor` #5 above `coolant_flow` #7) |
| `do()` Simulator vs Ground Truth | **MAE = 0.0207**, **RMSE = 0.0364**, **Correlation = 0.9951** |
| Minimal Intervention Example | Increasing `coolant_flow` cuts risk from **~71% → ~12%**; changing `vibration_sensor` has **0.0% effect** |

## Design Decisions

- Implemented custom PCMCI partial-correlation + multivariate Granger ensemble directly on `numpy`/`scipy`/`scikit-learn` for Python 3.14 compatibility and sub-second window updates without fragile external C++ build dependencies.
- Used `Ridge` structural equations for continuous nodes and `LogisticRegression` for binary `failure` by default (`HistGradientBoosting` also supported via `model_type="gbm"`) so `do()` interventions extrapolate smoothly beyond historical quantiles.
- Used per-node Common Random Numbers (CRN) in Monte Carlo rollouts so intervening on non-causal sensors yields exact zero noise leakage.

## Limitations & Future Work

- **Causal Sufficiency**: Assumes no unmeasured confounders beyond those captured in observed time-series variables.
- **Identifiability & Positivity**: Large interventions pushing variables far outside historical operating support rely on linear structural extrapolation.
- **Future Work**: Add instrumental-variable / front-door estimators for partially observed confounders, non-parametric kernel conditional independence tests for strongly nonlinear regimes, and online Bayesian updating of edge weights.
