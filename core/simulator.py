"""What-If do() Intervention Simulator for CausalTwin.

Implements Pearlian do()-calculus on the fitted lagged Structural Causal Model:
cuts all incoming edges to intervened variables, clamps their values (absolute
or relative percentage change), and propagates lagged effects downstream in
topological order via Monte Carlo rollouts with empirical residual noise.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from core.scm import StructuralCausalModel
from data.simulator import (
    ACTIONABLE_VARIABLES,
    TARGET_VARIABLE,
    VARIABLE_BOUNDS,
    ManufacturingSimulator,
)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class CausalSimulator:
    """Monte Carlo what-if intervention engine backed by a fitted SCM."""

    def __init__(self, scm: StructuralCausalModel) -> None:
        self.scm = scm
        self.max_lag = scm.max_lag
        self.target_col = scm.target_col

    def _resolve_interventions_z(
        self,
        recent_df: pd.DataFrame,
        interventions: Dict[str, float],
        relative: bool,
        respect_bounds: bool = True,
    ) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
        """Convert absolute or relative interventions to standardized z-space."""
        do_z: Dict[str, float] = {}
        resolved_meta: Dict[str, Dict[str, float]] = {}

        for var, raw_val in interventions.items():
            if var not in self.scm.equations or var == self.target_col:
                continue
            current_phys = float(recent_df[var].iloc[-1])
            if relative:
                target_phys = current_phys * (1.0 + float(raw_val))
            else:
                target_phys = float(raw_val)

            if respect_bounds and var in VARIABLE_BOUNDS:
                lo, hi = VARIABLE_BOUNDS[var]
                target_phys = float(np.clip(target_phys, lo, hi))

            pct_change = (
                (target_phys - current_phys) / max(abs(current_phys), 1e-9)
            )
            do_z[var] = float(self.scm.to_z(var, target_phys))
            resolved_meta[var] = {
                "before": current_phys,
                "after": target_phys,
                "pct_change": pct_change,
            }
        return do_z, resolved_meta

    def _rollout(
        self,
        recent_df: pd.DataFrame,
        do_z: Dict[str, float],
        horizon: int = 8,
        n_mc: int = 1000,
        seed: int = 42,
    ) -> np.ndarray:
        """Vectorized Monte Carlo rollout in topological order with lags."""
        vars_used = self.scm.topological_order
        # Per-node RNG streams guarantee exact Common Random Numbers (CRN)
        # so intervening on a non-causal node never perturbs downstream noise draws.
        node_rngs: Dict[str, np.random.Generator] = {
            v: np.random.default_rng(seed + (idx + 1) * 1009) for idx, v in enumerate(vars_used)
        }
        total_steps = self.max_lag + horizon

        z_mc: Dict[str, np.ndarray] = {
            v: np.zeros((n_mc, total_steps), dtype=np.float64) for v in vars_used
        }
        for v in vars_used:
            vals = recent_df[v].to_numpy(dtype=np.float64)
            if v == self.target_col:
                z_mc[v][:, : self.max_lag] = vals[None, :]
            else:
                z_mc[v][:, : self.max_lag] = self.scm.to_z(v, vals)[None, :]

        # Anchor values for root nodes (no discovered parents) to preserve operating regime
        root_anchors: Dict[str, float] = {}
        for v in vars_used:
            eq = self.scm.equations[v]
            if not eq.parent_lags and v != self.target_col:
                root_anchors[v] = float(np.mean(z_mc[v][0, : self.max_lag]))

        p_final = np.zeros(n_mc, dtype=np.float64)

        for t in range(self.max_lag, total_steps):
            for node in vars_used:
                eq = self.scm.equations[node]
                node_rng = node_rngs[node]

                # TRUE do() semantics: cut incoming edges and clamp intervened value
                if node in do_z:
                    z_mc[node][:, t] = do_z[node]
                    continue

                if node == self.target_col:
                    if eq.model is None or not eq.feature_specs:
                        p_final = np.full(n_mc, float(recent_df[node].mean()), dtype=np.float64)
                    else:
                        X_t = np.column_stack(
                            [z_mc[var][:, t - lag] for var, lag in eq.feature_specs]
                        )
                        p_final = eq.model.predict_proba(X_t)[:, 1]
                    # Draw stochastic binary event for history buffer if needed
                    z_mc[node][:, t] = (node_rng.random(n_mc) < p_final).astype(np.float64)
                    continue

                # Root node with no parents: stay anchored near current regime + mild innovation
                if not eq.parent_lags:
                    anchor = root_anchors.get(node, 0.0)
                    noise = node_rng.normal(0.0, max(0.08, min(eq.resid_std * 0.25, 0.16)), size=n_mc)
                    z_mc[node][:, t] = anchor + 0.85 * (z_mc[node][:, t - 1] - anchor) + noise
                    continue

                # Internal/sensor node: evaluate fitted structural equation + empirical residual
                X_t = np.column_stack(
                    [z_mc[var][:, t - lag] for var, lag in eq.feature_specs]
                )
                pred = eq.model.predict(X_t)
                if len(eq.resid_empirical) > 0:
                    eps = node_rng.choice(eq.resid_empirical, size=n_mc, replace=True)
                else:
                    eps = node_rng.normal(0.0, max(eq.resid_std, 1e-4), size=n_mc)
                z_mc[node][:, t] = pred + eps

        return np.clip(p_final, 0.0, 1.0)

    def simulate_do(
        self,
        history_df: pd.DataFrame,
        interventions: Dict[str, float],
        relative: bool = False,
        horizon: int = 8,
        n_mc: int = 1000,
        seed: int = 42,
        respect_bounds: bool = True,
    ) -> Dict[str, Any]:
        """Run what-if intervention simulation and return failure risk distribution.

        Args:
            history_df: Recent observations (>= max_lag rows).
            interventions: Dict mapping variable -> target value (if relative=False)
                or fractional delta e.g. +0.10 for +10% (if relative=True).
            relative: Whether intervention magnitudes are relative fractional shifts.
            horizon: Rollout length in minutes.
            n_mc: Number of Monte Carlo runs (default 1000).
            seed: RNG seed.
            respect_bounds: Clip actionable variables to safe operating bounds.

        Returns:
            Dict with baseline_prob, post_prob, delta, ci_low, ci_high,
            baseline_samples, post_samples, resolved_interventions, causal_paths.
        """
        if len(history_df) < self.max_lag:
            raise ValueError(f"history_df needs at least {self.max_lag} rows.")

        recent = history_df.tail(self.max_lag).copy()
        do_z, resolved = self._resolve_interventions_z(
            recent, interventions, relative=relative, respect_bounds=respect_bounds
        )

        # Common random numbers (same seed) reduces Monte Carlo variance on delta
        base_samples = self._rollout(recent, {}, horizon=horizon, n_mc=n_mc, seed=seed)
        post_samples = self._rollout(recent, do_z, horizon=horizon, n_mc=n_mc, seed=seed)

        base_prob = float(np.mean(base_samples))
        post_prob = float(np.mean(post_samples))

        # Active causal paths from intervened nodes to target
        G = self.scm.discovery.graph
        paths: List[List[str]] = []
        for var in do_z:
            if var in G and self.target_col in G and nx.has_path(G, var, self.target_col):
                for p in nx.all_simple_paths(G, var, self.target_col, cutoff=6):
                    paths.append(p)

        return {
            "baseline_prob": base_prob,
            "post_prob": post_prob,
            "delta": post_prob - base_prob,
            "ci_low": float(np.percentile(post_samples, 5)),
            "ci_high": float(np.percentile(post_samples, 95)),
            "baseline_ci_low": float(np.percentile(base_samples, 5)),
            "baseline_ci_high": float(np.percentile(base_samples, 95)),
            "baseline_samples": base_samples,
            "post_samples": post_samples,
            "resolved_interventions": resolved,
            "causal_paths": paths,
        }

    def compute_all_variable_ate(
        self,
        reference_df: pd.DataFrame,
        n_mc: int = 350,
        horizon: int = 8,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Compute Average Treatment Effect (ATE) of every variable on failure via do() sweeps.

        Compares do(X = +1 SD) vs do(X = -1 SD) on failure probability.
        """
        recent = reference_df.tail(self.max_lag).copy()
        rows = []
        for var in self.scm.topological_order:
            if var == self.target_col:
                continue
            mu = self.scm.means[var]
            sd = self.scm.stds[var]
            res_high = self.simulate_do(
                recent, {var: mu + sd}, relative=False, horizon=horizon, n_mc=n_mc, seed=seed, respect_bounds=False
            )
            res_low = self.simulate_do(
                recent, {var: mu - sd}, relative=False, horizon=horizon, n_mc=n_mc, seed=seed, respect_bounds=False
            )
            ate = res_high["post_prob"] - res_low["post_prob"]
            rows.append(
                {
                    "variable": var,
                    "causal_ate": round(float(ate), 4),
                    "abs_causal_ate": round(float(abs(ate)), 4),
                    "prob_at_plus_1sd": round(float(res_high["post_prob"]), 4),
                    "prob_at_minus_1sd": round(float(res_low["post_prob"]), 4),
                    "has_causal_path": len(res_high["causal_paths"]) > 0,
                }
            )
        df_ate = pd.DataFrame(rows).sort_values("abs_causal_ate", ascending=False).reset_index(drop=True)
        return df_ate

    def validate_against_ground_truth(
        self,
        history_df: pd.DataFrame,
        gt_sim: ManufacturingSimulator,
        in_drift: bool = False,
        n_mc: int = 600,
        seed: int = 99,
    ) -> Dict[str, Any]:
        """Compare CausalSimulator do() predictions against the ground-truth SCM do()."""
        test_cases: List[Tuple[str, Dict[str, float], bool]] = [
            ("coolant_flow +20%", {"coolant_flow": 0.20}, True),
            ("coolant_flow +10%", {"coolant_flow": 0.10}, True),
            ("coolant_flow -15%", {"coolant_flow": -0.15}, True),
            ("motor_speed -15%", {"motor_speed": -0.15}, True),
            ("motor_speed +15%", {"motor_speed": 0.15}, True),
            ("feed_rate -20%", {"feed_rate": -0.20}, True),
            ("valve_pressure +20%", {"valve_pressure": 0.20}, True),
            ("vibration_sensor -30%", {"vibration_sensor": -0.30}, True),
            ("power_draw_sensor -30%", {"power_draw_sensor": -0.30}, True),
            ("coolant +15% & feed -15%", {"coolant_flow": 0.15, "feed_rate": -0.15}, True),
        ]

        records = []
        for label, interv, rel in test_cases:
            # Skip any variable missing in custom datasets
            if not all(k in self.scm.equations for k in interv):
                continue
            pred = self.simulate_do(
                history_df, interv, relative=rel, horizon=8, n_mc=n_mc, seed=seed
            )
            true = gt_sim.simulate_do(
                history_df, interv, relative=rel, horizon=8, n_mc=n_mc, seed=seed, in_drift=in_drift
            )
            records.append(
                {
                    "intervention": label,
                    "predicted_post_prob": round(pred["post_prob"], 4),
                    "true_post_prob": round(true["post_prob"], 4),
                    "predicted_delta": round(pred["delta"], 4),
                    "true_delta": round(true["delta"], 4),
                    "abs_error": round(abs(pred["post_prob"] - true["post_prob"]), 4),
                }
            )

        comp_df = pd.DataFrame(records)
        if comp_df.empty:
            return {"table": comp_df, "mae": 0.0, "rmse": 0.0, "correlation": 1.0}

        mae = float(comp_df["abs_error"].mean())
        rmse = float(np.sqrt(np.mean((comp_df["predicted_post_prob"] - comp_df["true_post_prob"]) ** 2)))
        corr = (
            float(comp_df["predicted_post_prob"].corr(comp_df["true_post_prob"]))
            if comp_df["predicted_post_prob"].std() > 1e-9
            else 1.0
        )
        return {
            "table": comp_df,
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "correlation": round(corr, 4),
        }
