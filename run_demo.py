"""Headless end-to-end CausalTwin demonstration script.

Runs the complete pipeline:
1. Generate 22,000-row 1-minute manufacturing time series + ground-truth SCM.
2. Run domain-constrained causal discovery & evaluate against ground truth.
3. Run sliding-window DynamicCausalGraph & detect regime drift.
4. Fit Structural Causal Model (SCM) & validate do() simulator against truth.
5. Train naive RandomForest baseline & compare Correlation vs Causation.
6. Search for minimal intervention on a high-risk state & generate explanations.
"""

from __future__ import annotations

import time

from core.baseline import compare_correlation_vs_causation, train_naive_baseline
from core.discovery import discover_causal_graph, evaluate_discovery
from core.explain import generate_explanation_and_confidence
from core.graph import DynamicCausalGraph
from core.recommender import recommend_minimal_intervention
from core.scm import fit_scm
from core.simulator import CausalSimulator
from data.simulator import ManufacturingSimulator, build_high_risk_state, generate


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print("  CAUSALTWIN — Causal Digital Twin AI (Headless Pipeline Demo)")
    print("=" * 72)

    # 1. Data Generation
    df, gt = generate(
        seed=42,
        n=22000,
        drift=True,
        save_graph_path="data/ground_truth_graph.json",
    )
    gt_sim = ManufacturingSimulator(seed=42, drift=True)
    print(f"[1/6] Generated {len(df):,} rows x {df.shape[1]} columns | Failure rate: {df['failure'].mean()*100:.2f}%")
    print(f"      Regime drift injected at row {gt['drift_index']} ({gt['drift_timestamp']})")

    # 2. Causal Discovery
    disc = discover_causal_graph(df, max_lag=4)
    eval_metrics = evaluate_discovery(disc, gt, include_post_drift=True)
    print(
        f"[2/6] Causal Discovery: Precision={eval_metrics['precision']:.3f}, "
        f"Recall={eval_metrics['recall']:.3f}, F1={eval_metrics['f1']:.3f}, "
        f"SHD={eval_metrics['shd']}, LagAcc={eval_metrics['lag_accuracy']:.3f}"
    )
    print(f"      Spurious edges rejected: {eval_metrics['spurious_rejected']}")

    # 3. Dynamic Causal Graph & Drift Detection
    dyn = DynamicCausalGraph(window_size=2500, step_size=1500, max_lag=4).fit(df)
    drifts = dyn.drift_events()
    print(f"[3/6] Dynamic Graph: {len(dyn.snapshots)} sliding windows | Drift alerts: {len(drifts)}")
    for d in drifts:
        print(f"      DRIFT @ W{d['window_idx']} ({d['timestamp']}): {d['reason']}")

    # 4. Fit SCM & Validate do() Engine against Ground Truth
    scm = fit_scm(df, disc, model_type="linear")
    causal_sim = CausalSimulator(scm)
    high_risk = build_high_risk_state(df, gt_sim)
    val = causal_sim.validate_against_ground_truth(high_risk, gt_sim, in_drift=True)
    print(
        f"[4/6] SCM do() Validation vs Ground Truth: "
        f"MAE={val['mae']:.4f}, RMSE={val['rmse']:.4f}, Corr={val['correlation']:.4f}"
    )

    # 5. Naive Baseline vs Causal ATE
    baseline = train_naive_baseline(df)
    ate_df = causal_sim.compute_all_variable_ate(high_risk)
    comp = compare_correlation_vs_causation(baseline, ate_df)
    print(f"[5/6] Naive ML Baseline AUC={baseline.roc_auc:.3f} | Top predictor: {baseline.top_predictor}")
    print(f"      HEADLINE INSIGHT: {comp['headline']}")

    # 6. Minimal Intervention Recommendation + Explanation
    rec = recommend_minimal_intervention(causal_sim, high_risk, target_prob=0.20)
    conf = generate_explanation_and_confidence(
        df=df,
        scm=scm,
        simulator=causal_sim,
        recommendation=rec,
        history_df=high_risk,
        dynamic_graph=dyn,
    )
    print(f"[6/6] Recommendation Status: {rec.status_message}")
    print("\n--- RECOMMENDED INTERVENTION ---")
    print(f"  {conf.headline_explanation}")
    print("\n--- WHY NOT SPURIOUS SENSORS ---")
    print(f"  {conf.spurious_explanation}")
    print(f"\n--- CONFIDENCE & REFUTATION ({conf.level}, score={conf.score:.2f}) ---")
    print(f"  {conf.refutation.summary}")
    print(f"  Caveats: {conf.caveats}")
    print(f"\nCompleted full end-to-end run in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
