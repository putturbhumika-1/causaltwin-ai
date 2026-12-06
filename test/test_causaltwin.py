"""Pytest suite for CausalTwin AI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.baseline import compare_correlation_vs_causation, train_naive_baseline
from core.discovery import discover_causal_graph, evaluate_discovery
from core.explain import generate_explanation_and_confidence
from core.graph import DynamicCausalGraph
from core.recommender import recommend_minimal_intervention
from core.scm import fit_scm
from core.simulator import CausalSimulator
from data.simulator import (
    ACTIONABLE_VARIABLES,
    ManufacturingSimulator,
    build_high_risk_state,
    generate,
    load_csv_dataset,
)


@pytest.fixture(scope="module")
def sim_bundle():
    df, gt = generate(seed=42, n=12000, drift=True)
    gt_sim = ManufacturingSimulator(seed=42, drift=True)
    disc = discover_causal_graph(df, max_lag=4)
    scm = fit_scm(df.tail(5000), disc, model_type="linear")
    causal_sim = CausalSimulator(scm)
    high_risk = build_high_risk_state(df, gt_sim, max_lag=4)
    return {
        "df": df,
        "gt": gt,
        "gt_sim": gt_sim,
        "disc": disc,
        "scm": scm,
        "sim": causal_sim,
        "high_risk": high_risk,
    }


def test_simulator_ground_truth_and_no_nans(tmp_path: Path):
    graph_path = tmp_path / "gt.json"
    df, gt = generate(seed=7, n=5000, drift=True, save_graph_path=graph_path)
    assert len(df) == 5000
    assert df.isna().sum().sum() == 0
    assert graph_path.exists()
    loaded_gt = json.loads(graph_path.read_text(encoding="utf-8"))
    assert "edges_lagged" in loaded_gt and len(loaded_gt["edges_lagged"]) >= 15
    assert 0.02 < df["failure"].mean() < 0.60

    # Test CSV loader round-trip
    csv_path = tmp_path / "sample.csv"
    df.head(500).to_csv(csv_path, index=False)
    csv_df, csv_meta = load_csv_dataset(csv_path)
    assert len(csv_df) == 500
    assert csv_df.isna().sum().sum() == 0
    assert csv_meta["target"] == "failure"


def test_discovery_recovers_edges_and_rejects_spurious(sim_bundle):
    ev = evaluate_discovery(sim_bundle["disc"], sim_bundle["gt"], include_post_drift=True)
    assert ev["recall"] >= 0.70, f"Recall too low: {ev}"
    assert ev["precision"] >= 0.70, f"Precision too low: {ev}"
    assert ev["spurious_rejected"]["vibration_sensor"] is True
    assert ev["spurious_rejected"]["power_draw_sensor"] is True
    assert ev["spurious_rejected"]["acoustic_emission_sensor"] is True


def test_do_semantics_cut_incoming_edges(sim_bundle):
    sim: CausalSimulator = sim_bundle["sim"]
    hr = sim_bundle["high_risk"]

    # 1. Intervening on spurious vibration_sensor has <1% effect
    res_vib = sim.simulate_do(hr, {"vibration_sensor": -0.35}, relative=True, n_mc=600, seed=11)
    assert abs(res_vib["delta"]) < 0.01

    # 2. Clamping bearing_temp cuts incoming edge from coolant_flow:
    # do(bearing_temp=72) vs do(bearing_temp=72, coolant_flow=85) must match!
    res_bt_only = sim.simulate_do(hr, {"bearing_temp": 72.0}, relative=False, n_mc=600, seed=11)
    res_bt_and_cf = sim.simulate_do(
        hr, {"bearing_temp": 72.0, "coolant_flow": 85.0}, relative=False, n_mc=600, seed=11
    )
    assert abs(res_bt_only["post_prob"] - res_bt_and_cf["post_prob"]) < 1e-6

    # 3. Intervening on true cause coolant_flow meaningfully cuts failure prob
    res_cf = sim.simulate_do(hr, {"coolant_flow": 0.22}, relative=True, n_mc=600, seed=11)
    assert res_cf["delta"] < -0.25


def test_recommender_returns_feasible_minimal_intervention(sim_bundle):
    rec = recommend_minimal_intervention(
        sim_bundle["sim"],
        sim_bundle["high_risk"],
        target_prob=0.20,
        n_mc_search=150,
        n_mc_final=400,
    )
    assert rec.feasible_found is True
    assert rec.best_intervention is not None
    assert rec.best_intervention.post_prob <= 0.20
    for var in rec.best_intervention.interventions:
        assert var in ACTIONABLE_VARIABLES

    not_worth_vars = {item.variable for item in rec.not_worth_changing}
    assert "vibration_sensor" in not_worth_vars


def test_dynamic_graph_drift_and_streaming(sim_bundle):
    df = sim_bundle["df"]
    dyn = DynamicCausalGraph(window_size=2000, step_size=1500, max_lag=4).fit(df)
    assert len(dyn.snapshots) >= 5
    stab = dyn.edge_stability_table()
    assert not stab.empty
    assert (stab["stability"] >= 0.0).all() and (stab["stability"] <= 1.0).all()

    # Streaming batch ingestion
    batch = df.tail(600).copy()
    snap = dyn.ingest_batch(batch)
    assert snap is not None
    assert snap.window_idx == len(dyn.snapshots) - 1


def test_baseline_and_confidence_report(sim_bundle):
    df = sim_bundle["df"]
    bl = train_naive_baseline(df)
    assert bl.roc_auc > 0.80
    ate_df = sim_bundle["sim"].compute_all_variable_ate(sim_bundle["high_risk"], n_mc=200)
    comp = compare_correlation_vs_causation(bl, ate_df)
    assert "spurious" in comp["headline"].lower()

    rec = recommend_minimal_intervention(
        sim_bundle["sim"], sim_bundle["high_risk"], target_prob=0.20, n_mc_search=120, n_mc_final=300
    )
    conf = generate_explanation_and_confidence(
        df=df,
        scm=sim_bundle["scm"],
        simulator=sim_bundle["sim"],
        recommendation=rec,
        history_df=sim_bundle["high_risk"],
    )
    assert conf.level in {"High", "Medium", "Low"}
    assert conf.refutation.placebo_passed is True
    assert not np.isnan(conf.score)


def test_discovery_shuffled_input_order(sim_bundle):
    """Regression: unsorted input rows must still align target labels after timestamp sort."""
    df_sub = sim_bundle["df"].head(4000).sample(frac=1.0, random_state=7).reset_index(drop=True)
    disc = discover_causal_graph(df_sub, max_lag=4)
    edges = {(e["source"], e["target"]): e for e in disc.summary_edges}
    assert ("motor_load_stress", "failure") in edges
    assert ("bearing_temp", "failure") in edges
    assert edges[("motor_load_stress", "failure")]["weight"] > 0.0
    assert edges[("bearing_temp", "failure")]["weight"] > 0.0
    assert ("vibration_sensor", "failure") not in edges


def test_discovery_with_resample_freq(sim_bundle):
    """Regression: resampling must align both features and target without length mismatch."""
    df_sub = sim_bundle["df"].head(6000).copy()
    disc = discover_causal_graph(df_sub, max_lag=3, resample_freq="2min")
    assert disc.n_samples == 3000
    assert len(disc.summary_edges) >= 8
    assert ("vibration_sensor", "failure") not in {
        (e["source"], e["target"]) for e in disc.summary_edges
    }


def test_recommender_no_intervention_when_below_target(sim_bundle):
    """Regression: when baseline risk is already <= target, return 0% no-op intervention."""
    sim: CausalSimulator = sim_bundle["sim"]
    low_risk_win = sim_bundle["df"].tail(4).copy()
    # Force a healthy low-stress operating state
    low_risk_win["bearing_temp"] = 60.0
    low_risk_win["motor_load_stress"] = 42.0
    rec = recommend_minimal_intervention(
        sim,
        low_risk_win,
        target_prob=0.35,
        n_mc_search=120,
        n_mc_final=300,
    )
    assert rec.baseline_prob <= 0.35
    assert rec.feasible_found is True
    assert rec.best_intervention is not None
    assert rec.best_intervention.interventions == {}
    assert rec.best_intervention.total_pct_change == 0.0
    assert rec.best_intervention.cost_score == 0.0


def test_custom_csv_pipeline_and_placebo_refutation(tmp_path: Path):
    """Verify full pipeline + synthetic placebo refutation on custom CSV without vibration_sensor."""
    rng = np.random.default_rng(101)
    n = 1500
    ts = pd.date_range("2026-02-01", periods=n, freq="1min")
    ctrl_a = np.zeros(n)
    ctrl_b = np.zeros(n)
    state_x = np.zeros(n)
    spurious_z = np.zeros(n)
    breakdown = np.zeros(n, dtype=int)

    for t in range(3, n):
        ctrl_a[t] = 0.7 * ctrl_a[t - 1] + rng.normal(0, 0.6)
        ctrl_b[t] = 0.7 * ctrl_b[t - 1] + rng.normal(0, 0.6)
        state_x[t] = 0.3 * state_x[t - 1] - 0.8 * ctrl_a[t - 1] + 0.5 * ctrl_b[t - 2] + rng.normal(0, 0.3)
        spurious_z[t] = 0.6 * state_x[t - 1] + rng.normal(0, 0.4)
        p = 1.0 / (1.0 + np.exp(-(-1.2 + 1.5 * state_x[t - 1])))
        breakdown[t] = int(rng.random() < p)

    custom_df = pd.DataFrame(
        {
            "ts": ts,
            "ctrl_a": ctrl_a + 50.0,
            "ctrl_b": ctrl_b + 20.0,
            "state_x": state_x + 30.0,
            "spurious_z": spurious_z + 10.0,
            "breakdown": breakdown,
        }
    )
    # Deliberately shuffle CSV rows to test sorting end-to-end
    csv_path = tmp_path / "custom_line.csv"
    custom_df.sample(frac=1.0, random_state=3).to_csv(csv_path, index=False)

    loaded_df, meta = load_csv_dataset(csv_path, timestamp_col="ts", failure_col="breakdown")
    act_vars = ["ctrl_a", "ctrl_b"]
    sen_vars = ["spurious_z"]
    disc = discover_causal_graph(
        loaded_df,
        variables=meta["variables"],
        max_lag=3,
        actionable_vars=act_vars,
        sensor_vars=sen_vars,
        exogenous_vars=[],
    )
    scm = fit_scm(loaded_df, disc)
    csim = CausalSimulator(scm)

    # Stressed custom state
    stressed = loaded_df.tail(3).copy()
    stressed["ctrl_a"] = 48.0
    stressed["state_x"] = 32.5
    rec = recommend_minimal_intervention(
        csim, stressed, target_prob=0.35, actionable_vars=act_vars, n_mc_search=100, n_mc_final=250
    )
    conf = generate_explanation_and_confidence(
        df=loaded_df,
        scm=scm,
        simulator=csim,
        recommendation=rec,
        history_df=stressed,
        actionable_vars=act_vars,
        sensor_vars=sen_vars,
        exogenous_vars=[],
    )
    assert conf.refutation.placebo_variable == "placebo_noise"
    assert conf.refutation.placebo_passed is True
    assert conf.level in {"High", "Medium", "Low"}

