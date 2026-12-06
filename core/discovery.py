"""Time-lagged causal discovery engine for CausalTwin.

Implements a fast, domain-constrained ensemble combining:
1. PCMCI-style Momentary Conditional Independence (partial-correlation tests
   conditioning on parent sets and autoregressive history).
2. Multivariate Granger / VAR lagged regression with Wald/t-test significance.

Produces a weighted directed lagged causal graph and evaluates it against
ground truth (Precision, Recall, F1, and Structural Hamming Distance).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from data.simulator import (
    ACTIONABLE_VARIABLES,
    EVENT_VARIABLES,
    EXOGENOUS_VARIABLES,
    SENSOR_VARIABLES,
    TARGET_VARIABLE,
)


@dataclass
class DiscoveredEdge:
    """A discovered time-lagged causal edge."""

    source: str
    target: str
    lag: int
    weight: float  # Signed standardized structural weight
    strength: float  # Absolute normalized strength
    p_value: float
    agreement: float  # 0.5 (1 method) or 1.0 (both methods)
    pcmci_score: float
    granger_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "lag": self.lag,
            "weight": self.weight,
            "strength": self.strength,
            "p_value": self.p_value,
            "agreement": self.agreement,
            "pcmci_score": self.pcmci_score,
            "granger_score": self.granger_score,
        }


@dataclass
class DiscoveryResult:
    """Output of the causal discovery pipeline."""

    edges: List[DiscoveredEdge]
    summary_edges: List[Dict[str, Any]]
    graph: nx.DiGraph
    variables: List[str]
    max_lag: int
    n_samples: int
    preprocessing_info: Dict[str, Any] = field(default_factory=dict)


def preprocess_timeseries(
    df: pd.DataFrame,
    variables: Optional[List[str]] = None,
    max_lag: int = 4,
    resample_freq: Optional[str] = None,
    target_col: str = TARGET_VARIABLE,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], Dict[str, Any]]:
    """Preprocess raw time series + discrete events into standardized & lagged matrices.

    Steps:
    1. Sort by timestamp and optionally resample.
    2. Impute missing values (forward-fill, back-fill, zero fallback).
    3. Standardize continuous variables (preserve binary target in {0, 1} alongside z-scored copy).
    """
    work = df.copy()
    if "timestamp" in work.columns:
        work["timestamp"] = pd.to_datetime(work["timestamp"])
        work = work.sort_values("timestamp").reset_index(drop=True)
        if resample_freq:
            work = (
                work.set_index("timestamp")
                .resample(resample_freq)
                .mean(numeric_only=True)
                .reset_index()
            )

    if variables is None:
        exclude = {"timestamp", *EVENT_VARIABLES}
        variables = [
            c
            for c in work.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(work[c])
        ]

    # Missing value handling
    n_missing = int(work[variables].isna().sum().sum())
    work[variables] = work[variables].ffill().bfill().fillna(0.0)

    # Standardize all variables for correlation/regression tests
    scaler = StandardScaler()
    z_arr = scaler.fit_transform(work[variables].to_numpy(dtype=np.float64))
    z_df = pd.DataFrame(z_arr, columns=variables, index=work.index)

    info = {
        "n_rows": len(work),
        "n_missing_imputed": n_missing,
        "max_lag": max_lag,
        "means": dict(zip(variables, scaler.mean_.tolist())),
        "stds": dict(zip(variables, np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0).tolist())),
        "target_col": target_col,
    }
    return work, z_df, variables, info


def _build_lag_matrix(
    z_df: pd.DataFrame,
    variables: Sequence[str],
    max_lag: int,
) -> Tuple[np.ndarray, List[Tuple[str, int]], int]:
    """Construct lagged design matrix for lags 1..max_lag."""
    n = len(z_df)
    rows = n - max_lag
    if rows <= 20:
        raise ValueError(f"Not enough rows ({n}) for max_lag={max_lag}.")

    data = z_df[list(variables)].to_numpy(dtype=np.float64)
    col_names: List[Tuple[str, int]] = []
    blocks: List[np.ndarray] = []
    for var_idx, var in enumerate(variables):
        for lag in range(1, max_lag + 1):
            col_names.append((var, lag))
            blocks.append(data[max_lag - lag : n - lag, var_idx : var_idx + 1])

    X_lag = np.hstack(blocks)
    return X_lag, col_names, max_lag


def _partial_corr_test(
    x: np.ndarray,
    y: np.ndarray,
    Z: Optional[np.ndarray],
) -> Tuple[float, float]:
    """Compute partial correlation between x and y given Z, with Fisher-z p-value."""
    n = len(x)
    if Z is None or Z.shape[1] == 0:
        rx, ry = x - x.mean(), y - y.mean()
        k = 0
    else:
        # Solve least squares residuals
        Z_aug = np.column_stack([np.ones(n), Z])
        bx, _, _, _ = np.linalg.lstsq(Z_aug, x, rcond=None)
        by, _, _, _ = np.linalg.lstsq(Z_aug, y, rcond=None)
        rx = x - Z_aug @ bx
        ry = y - Z_aug @ by
        k = Z.shape[1]

    denom = np.sqrt(np.sum(rx * rx) * np.sum(ry * ry))
    if denom < 1e-12:
        return 0.0, 1.0
    r = float(np.clip(np.sum(rx * ry) / denom, -0.999999, 0.999999))
    dof = max(n - k - 3, 5)
    z_stat = 0.5 * np.log((1.0 + r) / (1.0 - r)) * np.sqrt(dof)
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
    return r, p_val


def _is_forbidden_edge(
    source: str,
    target: str,
    actionable_vars: Set[str],
    sensor_vars: Set[str],
    exogenous_vars: Set[str],
    target_col: str,
) -> bool:
    """Enforce domain causal constraints."""
    if source == target:
        return True
    # Failure is a pure sink
    if source == target_col:
        return True
    # Controllable variables cannot have parents among sensors (or non-controllable sensors)
    if target in actionable_vars and source in (sensor_vars | {target_col}):
        return True
    # Exogenous environmental/batch variables are not caused by sensors or internal states
    if target in exogenous_vars and source != target:
        return True
    return False


def discover_causal_graph(
    df: pd.DataFrame,
    variables: Optional[List[str]] = None,
    max_lag: int = 4,
    alpha_pcmci: float = 0.01,
    alpha_granger: float = 0.01,
    min_strength: float = 0.12,
    target_col: str = TARGET_VARIABLE,
    actionable_vars: Optional[Sequence[str]] = None,
    sensor_vars: Optional[Sequence[str]] = None,
    exogenous_vars: Optional[Sequence[str]] = None,
    resample_freq: Optional[str] = None,
) -> DiscoveryResult:
    """Run ensemble time-lagged causal discovery on a multivariate time series.

    Combines PCMCI-style conditional independence screening (filtering confounders
    and colliders) with multivariate VAR/Granger lagged regression.
    """
    work_df, z_df, vars_used, pre_info = preprocess_timeseries(
        df,
        variables=variables,
        max_lag=max_lag,
        resample_freq=resample_freq,
        target_col=target_col,
    )
    X_lag, lag_cols, offset = _build_lag_matrix(z_df, vars_used, max_lag)
    n_eff = X_lag.shape[0]
    col_to_idx: Dict[Tuple[str, int], int] = {c: i for i, c in enumerate(lag_cols)}

    act_set = set(actionable_vars if actionable_vars is not None else ACTIONABLE_VARIABLES)
    sen_set = set(sensor_vars if sensor_vars is not None else SENSOR_VARIABLES)
    exo_set = set(exogenous_vars if exogenous_vars is not None else EXOGENOUS_VARIABLES)
    pre_info["actionable_vars"] = sorted(act_set)
    pre_info["sensor_vars"] = sorted(sen_set)
    pre_info["exogenous_vars"] = sorted(exo_set)

    raw_target_bin = (
        (work_df[target_col].iloc[offset:].to_numpy(dtype=np.float64) > 0.5).astype(np.int64)
        if target_col in work_df.columns
        else None
    )

    discovered: List[DiscoveredEdge] = []

    # Pre-compute PC1 parents for each variable (used for PCMCI conditioning)
    pc1_parents: Dict[str, List[Tuple[str, int]]] = {}
    for target in vars_used:
        y = z_df[target].iloc[offset:].to_numpy(dtype=np.float64)
        if np.std(y) < 1e-12:
            pc1_parents[target] = []
            continue

        # Allowed candidate lagged predictors (including self-lags for conditioning!)
        candidates: List[Tuple[str, int]] = []
        for src, lag in lag_cols:
            if src == target or not _is_forbidden_edge(
                src, target, act_set, sen_set, exo_set, target_col
            ):
                candidates.append((src, lag))

        # Order-0 screening
        screened: List[Tuple[Tuple[str, int], float]] = []
        for cand in candidates:
            x = X_lag[:, col_to_idx[cand]]
            r0, p0 = _partial_corr_test(x, y, None)
            if p0 < min(0.05, alpha_pcmci * 5.0) and abs(r0) >= 0.05:
                screened.append((cand, abs(r0)))
        screened.sort(key=lambda item: item[1], reverse=True)
        cand_list = [c for c, _ in screened[:24]]

        # Iterative conditional independence pruning (order 1..3)
        kept = list(cand_list)
        for cond_size in (1, 2, 3):
            next_kept: List[Tuple[str, int]] = []
            for cand in kept:
                others = [o for o in kept if o != cand]
                if len(others) < cond_size:
                    next_kept.append(cand)
                    continue
                # Condition on top `cond_size` strongest other predictors (including self lag-1)
                cond_vars = others[:cond_size]
                Z = X_lag[:, [col_to_idx[c] for c in cond_vars]]
                r_p, p_p = _partial_corr_test(X_lag[:, col_to_idx[cand]], y, Z)
                if p_p < alpha_pcmci and abs(r_p) >= 0.05:
                    next_kept.append(cand)
            kept = next_kept
        pc1_parents[target] = kept

    # Stage 2: Full MCI test + Multivariate VAR/Granger regression per target
    for target in vars_used:
        y = z_df[target].iloc[offset:].to_numpy(dtype=np.float64)
        if np.std(y) < 1e-12:
            continue

        # Build full allowed predictor matrix for multivariate Granger / Ridge-OLS
        allowed_cols = [
            (src, lag)
            for (src, lag) in lag_cols
            if src == target
            or not _is_forbidden_edge(src, target, act_set, sen_set, exo_set, target_col)
        ]
        if not allowed_cols:
            continue

        idx_list = [col_to_idx[c] for c in allowed_cols]
        X_target = X_lag[:, idx_list]

        # Multivariate Ridge-regularized OLS for Granger t-stats & standardized weights
        reg = Ridge(alpha=5.0, fit_intercept=True)
        reg.fit(X_target, y)
        coefs = reg.coef_
        resid = y - reg.predict(X_target)
        dof = max(n_eff - X_target.shape[1] - 1, 10)
        sigma2 = float(np.sum(resid * resid) / dof)

        # Compute standard errors cleanly
        XtX = X_target.T @ X_target + 5.0 * np.eye(X_target.shape[1])
        cov_beta = sigma2 * np.linalg.pinv(XtX)
        se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-12))
        t_stats = coefs / se
        p_granger_arr = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=dof))

        # For binary failure target, also check logistic regression log-odds magnitude
        logit_weights: Optional[np.ndarray] = None
        if target == target_col and raw_target_bin is not None and len(np.unique(raw_target_bin)) == 2:
            lr = LogisticRegression(C=0.5, max_iter=500, random_state=42)
            lr.fit(X_target, raw_target_bin)
            logit_weights = lr.coef_[0]

        for j, (src, lag) in enumerate(allowed_cols):
            if src == target:
                continue  # Don't emit self-loops in causal graph

            beta_g = float(coefs[j])
            p_g = float(p_granger_arr[j])
            if logit_weights is not None:
                # Use logistic magnitude scaled softly into comparable standardized units
                eff_weight = float(logit_weights[j])
            else:
                eff_weight = beta_g

            # MCI partial correlation: condition on target's PC1 parents (excluding candidate) + source's lag-1 self/parents
            cond_set = [c for c in pc1_parents.get(target, []) if c != (src, lag)]
            for s_par in pc1_parents.get(src, [])[:3]:
                shifted = (s_par[0], s_par[1] + lag)
                if shifted in col_to_idx and shifted != (src, lag) and shifted not in cond_set:
                    cond_set.append(shifted)
            # Also ensure source's own autoregressive lag (src, lag+1) is conditioned on if present
            if (src, lag + 1) in col_to_idx and (src, lag + 1) not in cond_set:
                cond_set.append((src, lag + 1))

            # Keep conditioning set bounded for numerical stability
            cond_set = cond_set[:14]
            Z_mci = X_lag[:, [col_to_idx[c] for c in cond_set]] if cond_set else None
            r_mci, p_mci = _partial_corr_test(X_lag[:, col_to_idx[(src, lag)]], y, Z_mci)

            sig_pcmci = (p_mci < alpha_pcmci) and (abs(r_mci) >= 0.08)
            sig_granger = (p_g < alpha_granger) and (abs(beta_g) >= min_strength)

            if not (sig_pcmci and sig_granger):
                # Allow strong single-method signal only if very decisive
                if not (sig_granger and abs(beta_g) >= max(0.24, min_strength * 1.8) and p_g < 1e-6):
                    continue

            # Extra collider/confounder guard: if Granger beta is tiny despite MCI or vice versa
            if abs(beta_g) < min_strength or abs(r_mci) < 0.06:
                continue

            agreement = 1.0 if (sig_pcmci and sig_granger) else 0.5
            p_combined = float(max(min(p_mci, p_g), 1e-300))
            discovered.append(
                DiscoveredEdge(
                    source=src,
                    target=target,
                    lag=lag,
                    weight=round(eff_weight, 4),
                    strength=round(abs(beta_g), 4),
                    p_value=p_combined,
                    agreement=agreement,
                    pcmci_score=round(abs(r_mci), 4),
                    granger_score=round(abs(beta_g), 4),
                )
            )

    # Deduplicate same (source, target) across adjacent autocorrelation lags:
    # Keep strongest lag per (source, target), plus secondary lags only if strongly distinct
    best_by_pair: Dict[Tuple[str, str], DiscoveredEdge] = {}
    for edge in discovered:
        pair = (edge.source, edge.target)
        if pair not in best_by_pair or edge.strength > best_by_pair[pair].strength:
            best_by_pair[pair] = edge

    # Enforce DAG acyclicity on summary graph (break any rare cycle by removing weakest edge)
    G = nx.DiGraph()
    for v in vars_used:
        G.add_node(v)

    sorted_pairs = sorted(best_by_pair.values(), key=lambda e: e.strength, reverse=True)
    kept_summary_edges: List[DiscoveredEdge] = []
    for edge in sorted_pairs:
        G.add_edge(
            edge.source,
            edge.target,
            lag=edge.lag,
            weight=edge.weight,
            strength=edge.strength,
            agreement=edge.agreement,
            p_value=edge.p_value,
        )
        if not nx.is_directed_acyclic_graph(G):
            G.remove_edge(edge.source, edge.target)
        else:
            kept_summary_edges.append(edge)

    kept_pairs = {(e.source, e.target) for e in kept_summary_edges}
    filtered_lagged = [e for e in discovered if (e.source, e.target) in kept_pairs]

    summary_dicts = [e.to_dict() for e in kept_summary_edges]
    return DiscoveryResult(
        edges=filtered_lagged,
        summary_edges=summary_dicts,
        graph=G,
        variables=vars_used,
        max_lag=max_lag,
        n_samples=len(work_df),
        preprocessing_info=pre_info,
    )


def evaluate_discovery(
    result: DiscoveryResult,
    ground_truth: Dict[str, Any],
    include_post_drift: bool = True,
) -> Dict[str, Any]:
    """Evaluate discovered directed summary graph against ground truth.

    Computes Precision, Recall, F1, Structural Hamming Distance (SHD), and checks
    whether spurious sensor edges (e.g. vibration_sensor -> failure) were rejected.
    """
    gt_edges_raw = ground_truth.get("edges_summary", [])
    true_pairs: Set[Tuple[str, str]] = set()
    for e in gt_edges_raw:
        if not include_post_drift and e.get("regime") == "post_drift":
            continue
        true_pairs.add((e["source"], e["target"]))

    pred_pairs: Set[Tuple[str, str]] = {(e["source"], e["target"]) for e in result.summary_edges}

    tp = len(true_pairs & pred_pairs)
    fp = len(pred_pairs - true_pairs)
    fn = len(true_pairs - pred_pairs)

    # Structural Hamming Distance: additions + deletions (reversals count as 1 instead of 2)
    reversed_pairs = {(t, s) for (s, t) in (pred_pairs - true_pairs) if (t, s) in (true_pairs - pred_pairs)}
    shd = fp + fn - len(reversed_pairs)

    precision = tp / len(pred_pairs) if pred_pairs else 0.0
    recall = tp / len(true_pairs) if true_pairs else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Lag accuracy on recovered pairs
    gt_lags = {
        (e["source"], e["target"]): set(e.get("lags", []))
        for e in gt_edges_raw
        if include_post_drift or e.get("regime") != "post_drift"
    }
    lag_hits = 0
    for e in result.summary_edges:
        pair = (e["source"], e["target"])
        if pair in gt_lags and e["lag"] in gt_lags[pair]:
            lag_hits += 1
    lag_accuracy = lag_hits / tp if tp > 0 else 0.0

    spurious_rejected = {
        s: (s, "failure") not in pred_pairs
        for s in ground_truth.get("spurious_variables", ["vibration_sensor"])
    }

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "shd": int(shd),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "total_true_edges": len(true_pairs),
        "total_discovered_edges": len(pred_pairs),
        "lag_accuracy": round(lag_accuracy, 4),
        "spurious_rejected": spurious_rejected,
        "missed_edges": sorted(list(true_pairs - pred_pairs)),
        "extra_edges": sorted(list(pred_pairs - true_pairs)),
    }
