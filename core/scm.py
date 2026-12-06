"""Fitted Structural Causal Model (SCM) for CausalTwin.

Fits a structural equation per node from its discovered time-lagged causal
parents (plus autoregressive self-lag), learns a logistic failure mechanism,
and estimates empirical residual noise distributions for Monte Carlo rollouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from core.discovery import DiscoveryResult
from data.simulator import TARGET_VARIABLE


@dataclass
class NodeEquation:
    """Structural equation and residual distribution for a single node."""

    node: str
    parent_lags: List[Tuple[str, int]]  # Causal parents (parent_name, lag)
    include_self_lag: bool
    feature_specs: List[Tuple[str, int]]  # Exact input columns (var, lag)
    model: Any
    is_binary: bool
    resid_std: float
    resid_empirical: np.ndarray
    r2_or_auc: float


@dataclass
class StructuralCausalModel:
    """Fitted lagged Structural Causal Model ready for do() simulation."""

    discovery: DiscoveryResult
    equations: Dict[str, NodeEquation]
    topological_order: List[str]
    means: Dict[str, float]
    stds: Dict[str, float]
    max_lag: int
    target_col: str = TARGET_VARIABLE
    model_type: str = "linear"
    fit_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_z(self, var: str, val: float | np.ndarray) -> float | np.ndarray:
        return (val - self.means[var]) / max(self.stds[var], 1e-12)

    def from_z(self, var: str, z_val: float | np.ndarray) -> float | np.ndarray:
        return self.means[var] + self.stds[var] * z_val

    def predict_current_failure_prob(self, history_df: pd.DataFrame) -> float:
        """Estimate failure probability at the next step from recent history."""
        if len(history_df) < self.max_lag:
            raise ValueError(f"Need at least {self.max_lag} rows of history.")
        eq = self.equations.get(self.target_col)
        if eq is None or eq.model is None or not eq.feature_specs:
            return float(history_df[self.target_col].mean()) if self.target_col in history_df.columns else 0.1

        recent = history_df.tail(self.max_lag)
        x_row = []
        for var, lag in eq.feature_specs:
            val = float(recent[var].iloc[-lag])
            x_row.append(float(self.to_z(var, val)))
        X = np.array([x_row], dtype=np.float64)
        if hasattr(eq.model, "predict_proba"):
            return float(eq.model.predict_proba(X)[0, 1])
        return float(np.clip(eq.model.predict(X)[0], 0.0, 1.0))


def fit_scm(
    df: pd.DataFrame,
    discovery: DiscoveryResult,
    target_col: str = TARGET_VARIABLE,
    model_type: Literal["linear", "gbm"] = "linear",
    seed: int = 42,
) -> StructuralCausalModel:
    """Fit structural equations for every node in the discovered causal DAG.

    Args:
        df: Historical time-series DataFrame.
        discovery: Discovered lagged causal graph.
        target_col: Binary failure node name.
        model_type: 'linear' (Ridge + LogisticRegression, smooth extrapolation)
            or 'gbm' (HistGradientBoosting).
        seed: RNG seed.

    Returns:
        Fitted StructuralCausalModel instance.
    """
    vars_used = discovery.variables
    max_lag = discovery.max_lag
    work = df[vars_used].ffill().bfill().fillna(0.0).copy()

    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    z_data: Dict[str, np.ndarray] = {}

    for v in vars_used:
        arr = work[v].to_numpy(dtype=np.float64)
        if v == target_col:
            means[v] = 0.0
            stds[v] = 1.0
            z_data[v] = (arr > 0.5).astype(np.float64)
        else:
            m = float(np.mean(arr))
            s = float(np.std(arr))
            s = s if s > 1e-12 else 1.0
            means[v] = m
            stds[v] = s
            z_data[v] = (arr - m) / s

    n = len(work)
    if n <= max_lag + 10:
        raise ValueError(f"Insufficient rows ({n}) to fit SCM with max_lag={max_lag}.")

    # Group discovered parents per target node
    parents_by_node: Dict[str, List[Tuple[str, int]]] = {v: [] for v in vars_used}
    for edge in discovery.summary_edges:
        parents_by_node[edge["target"]].append((edge["source"], int(edge["lag"])))

    topo_order = list(nx.topological_sort(discovery.graph))
    rng = np.random.default_rng(seed)

    equations: Dict[str, NodeEquation] = {}
    for node in topo_order:
        y_full = z_data[node][max_lag:]
        parent_lags = parents_by_node.get(node, [])
        is_binary = node == target_col

        # Include autoregressive self-lag=1 for continuous nodes
        include_self = not is_binary
        feature_specs: List[Tuple[str, int]] = []
        if include_self:
            feature_specs.append((node, 1))
        for p_name, p_lag in parent_lags:
            if (p_name, p_lag) not in feature_specs:
                feature_specs.append((p_name, p_lag))

        if not feature_specs:
            # Pure exogenous fallback
            resid = y_full - np.mean(y_full)
            sample_idx = rng.choice(len(resid), size=min(1500, len(resid)), replace=False)
            equations[node] = NodeEquation(
                node=node,
                parent_lags=[],
                include_self_lag=False,
                feature_specs=[],
                model=None,
                is_binary=is_binary,
                resid_std=float(np.std(resid)),
                resid_empirical=resid[sample_idx],
                r2_or_auc=0.0,
            )
            continue

        cols = [z_data[var][max_lag - lag : n - lag] for var, lag in feature_specs]
        X = np.column_stack(cols)

        if is_binary:
            y_bin = y_full.astype(np.int64)
            if len(np.unique(y_bin)) < 2:
                model = None
                resid = np.zeros_like(y_full)
                score = 0.5
            else:
                if model_type == "gbm":
                    model = HistGradientBoostingClassifier(
                        max_depth=4, max_iter=80, random_state=seed
                    )
                else:
                    model = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
                model.fit(X, y_bin)
                p_hat = model.predict_proba(X)[:, 1]
                resid = y_bin - p_hat
                score = float(np.mean((p_hat > 0.5) == y_bin))
            sample_idx = rng.choice(len(resid), size=min(1500, len(resid)), replace=False)
            equations[node] = NodeEquation(
                node=node,
                parent_lags=parent_lags,
                include_self_lag=False,
                feature_specs=feature_specs,
                model=model,
                is_binary=True,
                resid_std=float(np.std(resid)),
                resid_empirical=resid[sample_idx],
                r2_or_auc=round(score, 4),
            )
        else:
            if model_type == "gbm":
                model = HistGradientBoostingRegressor(
                    max_depth=4, max_iter=80, random_state=seed
                )
            else:
                model = Ridge(alpha=1.0, fit_intercept=True)
            model.fit(X, y_full)
            y_hat = model.predict(X)
            resid = y_full - y_hat
            ss_res = float(np.sum(resid * resid))
            ss_tot = float(np.sum((y_full - np.mean(y_full)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            sample_idx = rng.choice(len(resid), size=min(1500, len(resid)), replace=False)
            equations[node] = NodeEquation(
                node=node,
                parent_lags=parent_lags,
                include_self_lag=include_self,
                feature_specs=feature_specs,
                model=model,
                is_binary=False,
                resid_std=float(np.std(resid)),
                resid_empirical=resid[sample_idx],
                r2_or_auc=round(float(r2), 4),
            )

    return StructuralCausalModel(
        discovery=discovery,
        equations=equations,
        topological_order=topo_order,
        means=means,
        stds=stds,
        max_lag=max_lag,
        target_col=target_col,
        model_type=model_type,
        fit_metadata={"n_train": n, "n_equations": len(equations)},
    )
