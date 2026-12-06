"""CausalTwin AI — Interactive Causal Digital Twin Streamlit Dashboard.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import io
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.baseline import compare_correlation_vs_causation, train_naive_baseline
from core.discovery import discover_causal_graph, evaluate_discovery
from core.explain import generate_explanation_and_confidence
from core.graph import DynamicCausalGraph, build_plotly_causal_graph
from core.recommender import recommend_minimal_intervention
from core.scm import fit_scm
from core.simulator import CausalSimulator
from data.simulator import (
    ACTIONABLE_VARIABLES,
    SENSOR_VARIABLES,
    TARGET_VARIABLE,
    VARIABLE_BOUNDS,
    VARIABLE_UNITS,
    ManufacturingSimulator,
    build_high_risk_state,
    generate,
    load_csv_dataset,
)

st.set_page_config(
    page_title="CausalTwin AI — Causal Digital Twin",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark, clean operational UI styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }
    .ct-card {
        background: linear-gradient(145deg, #111827, #0f172a);
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .ct-headline {
        background: linear-gradient(90deg, rgba(16,185,129,0.14), rgba(56,189,248,0.10));
        border-left: 4px solid #10b981;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0 16px 0;
        font-size: 1.02rem;
    }
    .ct-warn {
        background: rgba(244,63,94,0.10);
        border-left: 4px solid #f43f5e;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
    }
    .ct-badge-high {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        background: rgba(16,185,129,0.2);
        color: #34d399;
        border: 1px solid #10b981;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .ct-badge-medium {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        background: rgba(245,158,11,0.2);
        color: #fbbf24;
        border: 1px solid #f59e0b;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .ct-badge-low {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        background: rgba(244,63,94,0.2);
        color: #fb7185;
        border: 1px solid #f43f5e;
        font-weight: 600;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _load_simulated_data(seed: int, n: int, drift: bool) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    return generate(seed=seed, n=n, drift=drift)


@st.cache_resource(show_spinner="Running causal discovery, dynamic graph & SCM fitting...")
def _build_pipeline(
    df_hash: str,
    df: pd.DataFrame,
    gt: Dict[str, Any],
    max_lag: int,
    drift: bool,
    is_simulated: bool,
    target_prob: float,
    scenario_mode: str,
) -> Dict[str, Any]:
    """Build and cache the entire causal digital twin pipeline."""
    # Use recent slice if huge, or full df for discovery (22k runs in <1.5s)
    vars_list = gt.get("variables")
    act_vars = gt.get("actionable_variables", ACTIONABLE_VARIABLES)
    sen_vars = gt.get("sensor_variables", SENSOR_VARIABLES if is_simulated else [])
    exo_vars = gt.get("exogenous_variables", [])

    disc = discover_causal_graph(
        df,
        variables=vars_list,
        max_lag=max_lag,
        actionable_vars=act_vars,
        sensor_vars=sen_vars,
        exogenous_vars=exo_vars,
    )

    win_size = min(2500, max(600, len(df) // 6))
    step_size = min(1500, max(300, len(df) // 12))
    dyn = DynamicCausalGraph(
        window_size=win_size,
        step_size=step_size,
        max_lag=max_lag,
        variables=vars_list,
        actionable_vars=act_vars,
        sensor_vars=sen_vars,
        exogenous_vars=exo_vars,
    ).fit(df)

    # Fit SCM on recent stationary window (post-drift tail if drift enabled) for sharpest interventional accuracy
    scm_train_df = df.tail(min(8000, len(df))).copy()
    scm = fit_scm(scm_train_df, disc, model_type="linear")
    causal_sim = CausalSimulator(scm)

    gt_sim = ManufacturingSimulator(seed=42, drift=drift) if is_simulated else None
    if scenario_mode == "High-Risk Stress Episode (~80%)" and is_simulated:
        history_df = build_high_risk_state(df, gt_sim, max_lag=max_lag)
    else:
        history_df = df.tail(max_lag).copy()

    baseline = train_naive_baseline(
        df,
        feature_cols=[v for v in disc.variables if v != TARGET_VARIABLE],
        actionable_vars=act_vars,
    )
    ate_df = causal_sim.compute_all_variable_ate(history_df, n_mc=300)
    comparison = compare_correlation_vs_causation(baseline, ate_df)

    rec = recommend_minimal_intervention(
        causal_sim,
        history_df,
        target_prob=target_prob,
        actionable_vars=act_vars,
        n_mc_search=220,
        n_mc_final=800,
    )
    conf = generate_explanation_and_confidence(
        df=df,
        scm=scm,
        simulator=causal_sim,
        recommendation=rec,
        history_df=history_df,
        dynamic_graph=dyn,
        actionable_vars=act_vars,
        sensor_vars=sen_vars,
        exogenous_vars=exo_vars,
    )

    eval_metrics = evaluate_discovery(disc, gt, include_post_drift=True) if is_simulated else None
    sim_val = (
        causal_sim.validate_against_ground_truth(history_df, gt_sim, in_drift=drift, n_mc=500)
        if is_simulated and gt_sim is not None
        else None
    )

    return {
        "discovery": disc,
        "dynamic_graph": dyn,
        "scm": scm,
        "simulator": causal_sim,
        "gt_sim": gt_sim,
        "history_df": history_df,
        "baseline": baseline,
        "ate_df": ate_df,
        "comparison": comparison,
        "recommendation": rec,
        "confidence": conf,
        "eval_metrics": eval_metrics,
        "sim_validation": sim_val,
    }


def _make_gauge(
    prob: float,
    title: str,
    ref_prob: Optional[float] = None,
    threshold_pct: float = 20.0,
) -> go.Figure:
    amber_hi = max(50.0, min(90.0, threshold_pct + 25.0))
    color = "#ef4444" if prob * 100.0 >= amber_hi else ("#f59e0b" if prob * 100.0 > threshold_pct else "#10b981")
    delta_cfg = (
        {"reference": ref_prob * 100.0, "decreasing": {"color": "#10b981"}, "increasing": {"color": "#ef4444"}}
        if ref_prob is not None
        else None
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number" + ("+delta" if delta_cfg else ""),
            value=prob * 100.0,
            number={"suffix": "%", "font": {"size": 34, "color": "#f8fafc"}},
            delta=delta_cfg,
            title={"text": title, "font": {"size": 14, "color": "#cbd5e1"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                "bar": {"color": color},
                "bgcolor": "#1e293b",
                "steps": [
                    {"range": [0, threshold_pct], "color": "rgba(16,185,129,0.18)"},
                    {"range": [threshold_pct, amber_hi], "color": "rgba(245,158,11,0.18)"},
                    {"range": [amber_hi, 100], "color": "rgba(239,68,68,0.20)"},
                ],
                "threshold": {"line": {"color": "#22d3ee", "width": 3}, "thickness": 0.75, "value": threshold_pct},
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        height=240,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig


def main() -> None:
    st.title("⚡ CausalTwin AI — Causal Digital Twin")
    st.caption(
        "Discovers WHY systems fail, separates correlation from true do()-causality, "
        "and recommends the smallest safe intervention."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("System Configuration")
        dataset_choice = st.radio(
            "Dataset Source",
            ["Simulated Manufacturing Line", "Upload Custom CSV"],
            index=0,
        )
        drift_enabled = st.toggle("Inject Regime Drift (@ 60% timeline)", value=True)
        max_lag = st.slider("Max Causal Lag (minutes)", min_value=1, max_value=5, value=4)
        target_prob_pct = st.slider("Target Failure Probability (%)", min_value=5, max_value=50, value=20, step=5)
        target_prob = target_prob_pct / 100.0
        scenario_mode = st.selectbox(
            "Inspection Operating State",
            ["High-Risk Stress Episode (~80%)", "Latest System Window"],
            index=0,
        )

        uploaded_file = None
        csv_ts_col = "timestamp"
        csv_fail_col = "failure"
        if dataset_choice == "Upload Custom CSV":
            uploaded_file = st.file_uploader("Upload CSV (timestamp + numeric + failure)", type=["csv"])
            csv_ts_col = st.text_input("Timestamp column", value="timestamp")
            csv_fail_col = st.text_input("Failure binary column", value="failure")

        st.divider()
        run_stream_btn = st.button("▶ Run Live Stream Demo", width="stretch", type="primary")

    # Load dataset
    is_simulated = dataset_choice == "Simulated Manufacturing Line" or uploaded_file is None
    if is_simulated:
        if dataset_choice == "Upload Custom CSV" and uploaded_file is None:
            st.info("Upload a CSV in the sidebar or explore the built-in 22,000-row manufacturing digital twin below.")
        df, gt = _load_simulated_data(seed=42, n=22000, drift=drift_enabled)
        df_key = f"sim_42_22000_{drift_enabled}"
    else:
        try:
            raw_bytes = uploaded_file.getvalue()
            file_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
            df, gt = load_csv_dataset(
                io.BytesIO(raw_bytes),
                timestamp_col=csv_ts_col,
                failure_col=csv_fail_col,
            )
            df_key = f"csv_{uploaded_file.name}_{file_hash}_{csv_ts_col}_{csv_fail_col}"
        except Exception as exc:
            st.error(f"Failed to parse uploaded CSV: {exc}")
            return

    pipe = _build_pipeline(
        df_hash=df_key,
        df=df,
        gt=gt,
        max_lag=max_lag,
        drift=drift_enabled,
        is_simulated=is_simulated,
        target_prob=target_prob,
        scenario_mode=scenario_mode,
    )

    disc = pipe["discovery"]
    dyn: DynamicCausalGraph = pipe["dynamic_graph"]
    causal_sim: CausalSimulator = pipe["simulator"]
    history_df: pd.DataFrame = pipe["history_df"]
    comparison = pipe["comparison"]
    rec = pipe["recommendation"]
    conf = pipe["confidence"]

    # Live streaming simulation state
    if run_stream_btn:
        st.session_state["stream_active"] = True

    if st.session_state.get("stream_active", False):
        with st.container():
            st.subheader("📡 Live Streaming Batch Ingestion Demo")
            stream_placeholder = st.empty()
            act_vars_stream = gt.get("actionable_variables", ACTIONABLE_VARIABLES)
            sen_vars_stream = gt.get("sensor_variables", SENSOR_VARIABLES if is_simulated else [])
            exo_vars_stream = gt.get("exogenous_variables", [])

            if is_simulated:
                stream_sim = ManufacturingSimulator(seed=999, drift=True)
                stream_df, _ = stream_sim.generate(n=3600, seed=999, drift=True)
                live_dyn = DynamicCausalGraph(
                    window_size=1800,
                    step_size=450,
                    max_lag=max_lag,
                    variables=gt.get("variables"),
                    actionable_vars=act_vars_stream,
                    sensor_vars=sen_vars_stream,
                    exogenous_vars=exo_vars_stream,
                )
                live_dyn.fit(df.iloc[:3000])
                batches = [
                    stream_df.iloc[idx].copy()
                    for idx in np.array_split(np.arange(len(stream_df)), 4)
                    if len(idx) > 0
                ]
            else:
                split_idx = max(int(0.60 * len(df)), min(len(df), 450))
                prefix_df = df.iloc[:split_idx].copy()
                tail_stream_df = df.iloc[split_idx:].copy()
                win_sz = max(250, min(1800, len(prefix_df)))
                step_sz = max(100, min(450, max(len(tail_stream_df) // 4, 100)))
                live_dyn = DynamicCausalGraph(
                    window_size=win_sz,
                    step_size=step_sz,
                    max_lag=max_lag,
                    variables=gt.get("variables"),
                    actionable_vars=act_vars_stream,
                    sensor_vars=sen_vars_stream,
                    exogenous_vars=exo_vars_stream,
                )
                if len(prefix_df) >= max(100, max_lag + 30):
                    live_dyn.fit(prefix_df)
                if len(tail_stream_df) >= max_lag * 4:
                    batches = [
                        tail_stream_df.iloc[idx].copy()
                        for idx in np.array_split(np.arange(len(tail_stream_df)), 4)
                        if len(idx) > 0
                    ]
                else:
                    batches = [df.tail(max(max_lag + 5, len(df) // 2)).copy()]

            progress = st.progress(0)
            for i, batch in enumerate(batches, start=1):
                if len(batch) < max_lag:
                    continue
                snap = live_dyn.ingest_batch(batch)
                live_train = live_dyn.buffer_df.tail(2500)
                live_disc = snap.discovery if snap else disc
                live_scm = fit_scm(live_train, live_disc)
                live_sim = CausalSimulator(live_scm)
                if is_simulated:
                    live_state = build_high_risk_state(batch, stream_sim, max_lag=max_lag)
                else:
                    live_state = batch.tail(max_lag).copy()
                live_rec = recommend_minimal_intervention(
                    live_sim,
                    live_state,
                    target_prob=target_prob,
                    actionable_vars=act_vars_stream,
                    n_mc_search=150,
                    n_mc_final=400,
                )
                drifts = live_dyn.drift_events()
                with stream_placeholder.container():
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Streamed Rows", f"{len(live_dyn.buffer_df):,}")
                    c2.metric("Batch Failure Risk", f"{live_rec.baseline_prob*100:.1f}%")
                    c3.metric("Drift Alerts", str(len(drifts)))
                    c4.metric(
                        "Live Recommendation",
                        live_rec.best_intervention.description if live_rec.best_intervention else "N/A",
                    )
                    if drifts:
                        st.warning(f"Latest Drift Alert: {drifts[-1]['reason']} @ {drifts[-1]['timestamp']}")
                progress.progress(i / len(batches))
                time.sleep(0.25)
            st.success("Live stream replay complete — graph, drift monitor, and minimal intervention updated.")
            st.session_state["stream_active"] = False

    tabs = st.tabs(
        [
            "1. Overview",
            "2. Causal Graph",
            "3. Correlation vs Causation",
            "4. What-If Simulator",
            "5. Recommendations",
            "6. Validation & Confidence",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: OVERVIEW
    # ------------------------------------------------------------------
    with tabs[0]:
        st.markdown(f'<div class="ct-headline"><b>Headline Causal Insight:</b> {conf.headline_explanation}</div>', unsafe_allow_html=True)

        g1, g2, m1, m2 = st.columns([1.2, 1.2, 1.0, 1.0])
        with g1:
            st.plotly_chart(
                _make_gauge(
                    rec.baseline_prob,
                    "Current Failure Probability",
                    threshold_pct=float(target_prob_pct),
                ),
                width="stretch",
            )
        with g2:
            if rec.best_intervention:
                st.plotly_chart(
                    _make_gauge(
                        rec.best_intervention.post_prob,
                        f"After Minimal Intervention ({rec.best_intervention.description})",
                        ref_prob=rec.baseline_prob,
                        threshold_pct=float(target_prob_pct),
                    ),
                    width="stretch",
                )
        with m1:
            st.metric("Observations", f"{len(df):,}")
            st.metric("Discovered Causal Edges", f"{len(disc.summary_edges)}")
            st.metric("Naive ML Baseline AUC", f"{pipe['baseline'].roc_auc:.3f}")
        with m2:
            badge_cls = f"ct-badge-{conf.level.lower()}"
            st.markdown(f"**Confidence:** <span class='{badge_cls}'>{conf.level} ({conf.score:.2f})</span>", unsafe_allow_html=True)
            st.metric("Detected Regime Drifts", f"{len(dyn.drift_events())}")
            if pipe["eval_metrics"]:
                st.metric("Discovery F1 vs Truth", f"{pipe['eval_metrics']['f1']:.3f}")

        # Slice the actual historical window surrounding the inspected state
        inspected_end_ts = pd.to_datetime(history_df["timestamp"].iloc[-1])
        ts_series = pd.to_datetime(df["timestamp"])
        match_idx = int((ts_series - inspected_end_ts).abs().idxmin())
        win_start_idx = max(0, match_idx - 350)
        win_end_idx = min(len(df), max(win_start_idx + 400, match_idx + 50))
        tail_df = df.iloc[win_start_idx:win_end_idx].copy()

        st.subheader(
            f"Telemetry & Events Window ({str(tail_df['timestamp'].iloc[0])[:16]} → {str(tail_df['timestamp'].iloc[-1])[:16]})"
        )
        preferred_cols = [c for c in ["coolant_flow", "bearing_temp", "motor_load_stress", "vibration_sensor"] if c in tail_df.columns]
        plot_cols = preferred_cols or [c for c in disc.variables if c != TARGET_VARIABLE][:4]
        if plot_cols:
            ref_col = plot_cols[1 if len(plot_cols) > 1 else 0]
            fig_ts = px.line(
                tail_df,
                x="timestamp",
                y=plot_cols,
                template="plotly_dark",
                title="Key Variables & Discrete Events Around Inspected State",
            )
            fail_pts = tail_df[tail_df[TARGET_VARIABLE] == 1]
            if not fail_pts.empty:
                fig_ts.add_trace(
                    go.Scatter(
                        x=fail_pts["timestamp"],
                        y=fail_pts[ref_col],
                        mode="markers",
                        name="Failure Event",
                        marker=dict(color="#ef4444", size=7, symbol="x"),
                    )
                )

            event_styles = [
                ("maintenance_event", "Maintenance Event", "#10b981", "triangle-up", 10),
                ("alarm_event", "Alarm Event", "#f59e0b", "diamond", 7),
                ("batch_change", "Batch Change", "#22d3ee", "square", 9),
            ]
            y_top = float(tail_df[plot_cols].max().max())
            for idx_ev, (ev_col, ev_label, ev_color, ev_sym, ev_size) in enumerate(event_styles):
                if ev_col in tail_df.columns:
                    ev_pts = tail_df[tail_df[ev_col] > 0]
                    if not ev_pts.empty:
                        fig_ts.add_trace(
                            go.Scatter(
                                x=ev_pts["timestamp"],
                                y=np.full(len(ev_pts), y_top * (1.03 + 0.04 * idx_ev)),
                                mode="markers",
                                name=ev_label,
                                marker=dict(color=ev_color, size=ev_size, symbol=ev_sym),
                            )
                        )

            fig_ts.add_vline(
                x=inspected_end_ts,
                line_width=2,
                line_dash="dash",
                line_color="#22d3ee",
            )
            fig_ts.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#0f172a", height=340)
            st.plotly_chart(fig_ts, width="stretch")

    # ------------------------------------------------------------------
    # TAB 2: CAUSAL GRAPH
    # ------------------------------------------------------------------
    with tabs[1]:
        stab_df = dyn.edge_stability_table()
        stab_map = {(r["source"], r["target"]): float(r["stability"]) for _, r in stab_df.iterrows()}

        c_left, c_right = st.columns([2.2, 1.0])
        with c_left:
            if len(dyn.snapshots) > 1:
                win_idx = st.slider(
                    "Inspect Sliding Window Timeline",
                    min_value=0,
                    max_value=len(dyn.snapshots) - 1,
                    value=len(dyn.snapshots) - 1,
                    format="Window %d",
                )
            else:
                win_idx = 0
            snap = dyn.snapshots[win_idx]
            fig_graph = build_plotly_causal_graph(
                snap.discovery,
                stability_map=stab_map,
                highlight_new_edges=set(snap.new_edges),
                title=f"Window W{snap.window_idx} ({snap.start_time[:16]} → {snap.end_time[:16]})",
            )
            st.plotly_chart(fig_graph, width="stretch")

        with c_right:
            st.subheader("Drift & Stability Monitor")
            drifts = dyn.drift_events()
            if drifts:
                for d in drifts:
                    st.warning(
                        f"**Drift @ W{d['window_idx']}** ({d['timestamp'][:16]})\n\n"
                        f"Score: `{d['drift_score']:.2f}` | {d['reason']}"
                    )
            else:
                st.success("No structural regime shifts detected across windows.")

            st.markdown("**Top Stable Causal Edges**")
            if not stab_df.empty:
                st.dataframe(
                    stab_df[["source", "target", "dominant_lag", "mean_weight", "stability"]].head(10),
                    width="stretch",
                    hide_index=True,
                )

    # ------------------------------------------------------------------
    # TAB 3: CORRELATION VS CAUSATION
    # ------------------------------------------------------------------
    with tabs[2]:
        st.markdown(f'<div class="ct-warn"><b>Spurious Correlation Trap:</b> {comparison["headline"]}</div>', unsafe_allow_html=True)

        comp_df: pd.DataFrame = comparison["table"].copy()
        comp_df["naive_norm"] = comp_df["rf_importance"] / max(comp_df["rf_importance"].max(), 1e-9)
        comp_df["causal_norm"] = comp_df["abs_causal_ate"] / max(comp_df["abs_causal_ate"].max(), 1e-9)
        comp_sorted = comp_df.sort_values("naive_norm", ascending=True)

        fig_cmp = go.Figure()
        fig_cmp.add_trace(
            go.Bar(
                y=comp_sorted["variable"],
                x=comp_sorted["naive_norm"],
                name="Naive ML Importance (Correlation)",
                orientation="h",
                marker_color="#f43f5e",
            )
        )
        fig_cmp.add_trace(
            go.Bar(
                y=comp_sorted["variable"],
                x=comp_sorted["causal_norm"],
                name="True Causal do()-Effect (|ATE|)",
                orientation="h",
                marker_color="#10b981",
            )
        )
        fig_cmp.update_layout(
            barmode="group",
            title="What Correlation Says vs What Causality Says (Normalized)",
            template="plotly_dark",
            paper_bgcolor="#0f172a",
            plot_bgcolor="#0f172a",
            height=480,
            xaxis_title="Normalized Score (0–1)",
        )
        st.plotly_chart(fig_cmp, width="stretch")

        st.dataframe(
            comp_df[
                [
                    "variable",
                    "actionable",
                    "naive_rank",
                    "rf_importance",
                    "abs_corr",
                    "causal_rank",
                    "causal_ate",
                    "has_causal_path",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # TAB 4: WHAT-IF SIMULATOR
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Interactive do() Intervention Simulator")
        st.caption("Adjust actionable levers (or test spurious sensors) — incoming edges to intervened nodes are cut.")

        act_list = [v for v in gt.get("actionable_variables", ACTIONABLE_VARIABLES) if v in causal_sim.scm.equations]
        test_spurious = st.checkbox("Also allow intervening on spurious `vibration_sensor` (sanity check)", value=True)
        sim_vars = act_list + (["vibration_sensor"] if test_spurious and "vibration_sensor" in causal_sim.scm.equations else [])

        slider_cols = st.columns(min(len(sim_vars), 5))
        interventions: Dict[str, float] = {}
        for idx, var in enumerate(sim_vars):
            with slider_cols[idx % len(slider_cols)]:
                cur_val = float(history_df[var].iloc[-1])
                unit = VARIABLE_UNITS.get(var, "")
                pct = st.slider(
                    f"{var} ({cur_val:.1f} {unit})",
                    min_value=-35,
                    max_value=45,
                    value=20 if var == "coolant_flow" else 0,
                    step=1,
                    format="%+d%%",
                    key=f"whatif_{var}",
                )
                if pct != 0:
                    interventions[var] = pct / 100.0

        sim_out = causal_sim.simulate_do(history_df, interventions, relative=True, n_mc=1000, seed=42)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Baseline Failure Risk", f"{sim_out['baseline_prob']*100:.1f}%")
        k2.metric(
            "Post-Intervention Risk",
            f"{sim_out['post_prob']*100:.1f}%",
            delta=f"{sim_out['delta']*100:+.1f}%",
            delta_color="inverse",
        )
        k3.metric("90% MC Interval", f"{sim_out['ci_low']*100:.1f}% – {sim_out['ci_high']*100:.1f}%")
        k4.metric("Active Causal Paths", str(len(sim_out["causal_paths"])))

        c_dist, c_path = st.columns([1.2, 1.3])
        with c_dist:
            fig_dist = go.Figure()
            fig_dist.add_trace(
                go.Histogram(
                    x=sim_out["baseline_samples"] * 100.0,
                    name="Baseline (No Intervention)",
                    opacity=0.6,
                    marker_color="#f43f5e",
                    nbinsx=30,
                )
            )
            fig_dist.add_trace(
                go.Histogram(
                    x=sim_out["post_samples"] * 100.0,
                    name="After do()-Intervention",
                    opacity=0.65,
                    marker_color="#10b981",
                    nbinsx=30,
                )
            )
            fig_dist.update_layout(
                barmode="overlay",
                title="Monte Carlo Failure Probability Distribution (1,000 rollouts)",
                xaxis_title="Predicted Failure Probability (%)",
                yaxis_title="Rollout Count",
                template="plotly_dark",
                paper_bgcolor="#0f172a",
                plot_bgcolor="#0f172a",
                height=420,
            )
            st.plotly_chart(fig_dist, width="stretch")

        with c_path:
            hl_path = sim_out["causal_paths"][0] if sim_out["causal_paths"] else None
            fig_hl = build_plotly_causal_graph(
                disc,
                highlight_path=hl_path,
                title=(
                    f"Propagated Path: {' → '.join(hl_path)}"
                    if hl_path
                    else "No Causal Path to Failure (Spurious / No Intervention)"
                ),
            )
            fig_hl.update_layout(height=420)
            st.plotly_chart(fig_hl, width="stretch")

    # ------------------------------------------------------------------
    # TAB 5: RECOMMENDATIONS
    # ------------------------------------------------------------------
    with tabs[4]:
        st.markdown(f'<div class="ct-headline"><b>Smallest Intervention Recommendation:</b> {conf.headline_explanation}</div>', unsafe_allow_html=True)
        st.info(rec.status_message)

        rec_rows = []
        for rank_i, cand in enumerate(rec.ranked_recommendations, start=1):
            rec_rows.append(
                {
                    "Rank": rank_i,
                    "Intervention": cand.description.replace("`", ""),
                    "Baseline Risk": f"{cand.baseline_prob*100:.1f}%",
                    "New Risk": f"{cand.post_prob*100:.1f}%",
                    "90% CI": f"{cand.ci_low*100:.1f}% – {cand.ci_high*100:.1f}%",
                    "Total Change": f"{cand.total_pct_change:.1f}%",
                    "Cost Score": cand.cost_score,
                    "Meets Target": "✅ Yes" if cand.feasible else "⚠️ Best Effort",
                }
            )
        st.subheader("Ranked Minimal Interventions")
        st.dataframe(pd.DataFrame(rec_rows), width="stretch", hide_index=True)

        col_nw, col_exp = st.columns([1.0, 1.0])
        with col_nw:
            st.subheader("🚫 Don't Bother Changing These")
            for nw in rec.not_worth_changing:
                st.markdown(
                    f'<div class="ct-warn"><b>{nw.variable}</b> (max effect {nw.max_effect*100:.2f}%)<br>{nw.reason}</div>',
                    unsafe_allow_html=True,
                )

        with col_exp:
            st.subheader("📝 Causal Explanation Card")
            st.markdown(
                f"""
                <div class="ct-card">
                <p><b>Why this works:</b> {conf.headline_explanation}</p>
                <p><b>Why correlated sensors were rejected:</b> {conf.spurious_explanation}</p>
                <p><b>Assumptions & Caveats:</b> {conf.caveats}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ------------------------------------------------------------------
    # TAB 6: VALIDATION & CONFIDENCE
    # ------------------------------------------------------------------
    with tabs[5]:
        badge_cls = f"ct-badge-{conf.level.lower()}"
        st.markdown(
            f"### Overall Confidence: <span class='{badge_cls}'>{conf.level} ({conf.score:.2f})</span>",
            unsafe_allow_html=True,
        )
        c_reasons, c_ref = st.columns(2)
        with c_reasons:
            st.markdown("**Confidence Diagnostics**")
            for r in conf.reasons:
                st.success(r)
            for w in conf.warnings:
                st.warning(w)
        with c_ref:
            st.markdown("**Refutation & Sanity Checks**")
            st.info(conf.refutation.summary)
            st.metric(
                f"Placebo Effect ({conf.refutation.placebo_variable})",
                f"{conf.refutation.placebo_effect*100:.2f}%",
            )
            st.metric(
                "Split-Half ATE Consistency",
                "PASS" if conf.refutation.subset_direction_consistent else "SHIFTED",
                delta=f"H1: {conf.refutation.subset_first_half_ate*100:+.1f}% | H2: {conf.refutation.subset_second_half_ate*100:+.1f}%",
            )

        if pipe["eval_metrics"] and pipe["sim_validation"]:
            ev = pipe["eval_metrics"]
            sv = pipe["sim_validation"]
            st.divider()
            st.subheader("Ground-Truth Validation (Simulated SCM)")
            v1, v2, v3, v4, v5 = st.columns(5)
            v1.metric("Discovery Precision", f"{ev['precision']:.3f}")
            v2.metric("Discovery Recall", f"{ev['recall']:.3f}")
            v3.metric("Discovery F1", f"{ev['f1']:.3f}")
            v4.metric("Structural Hamming Dist", str(ev["shd"]))
            v5.metric("do() Effect MAE", f"{sv['mae']:.4f}")

            sc_col, hm_col = st.columns(2)
            with sc_col:
                sv_df = sv["table"]
                fig_sc = px.scatter(
                    sv_df,
                    x="true_post_prob",
                    y="predicted_post_prob",
                    hover_name="intervention",
                    title=f"Predicted vs True do() Failure Prob (r={sv['correlation']:.3f})",
                    template="plotly_dark",
                )
                fig_sc.add_shape(
                    type="line",
                    x0=0,
                    y0=0,
                    x1=1,
                    y1=1,
                    line=dict(color="#22d3ee", dash="dash"),
                )
                fig_sc.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#0f172a", height=380)
                st.plotly_chart(fig_sc, width="stretch")

            with hm_col:
                heat_df = dyn.edge_stability_matrix()
                if not heat_df.empty:
                    fig_hm = px.imshow(
                        heat_df,
                        color_continuous_scale="Viridis",
                        title="Edge Strength Stability Across Sliding Windows",
                        template="plotly_dark",
                        aspect="auto",
                    )
                    fig_hm.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#0f172a", height=380)
                    st.plotly_chart(fig_hm, width="stretch")
        else:
            heat_df = dyn.edge_stability_matrix()
            if not heat_df.empty:
                fig_hm = px.imshow(
                    heat_df,
                    color_continuous_scale="Viridis",
                    title="Edge Strength Stability Across Sliding Windows",
                    template="plotly_dark",
                    aspect="auto",
                )
                fig_hm.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#0f172a", height=380)
                st.plotly_chart(fig_hm, width="stretch")


if __name__ == "__main__":
    main()
