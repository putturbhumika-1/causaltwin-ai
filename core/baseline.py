"""Naive correlation / ML baseline for CausalTwin.

Trains a standard predictive-maintenance classifier (RandomForest) on
observational features to predict failure, surfacing feature importances and
correlations for side-by-side comparison against true causal do()-effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from data.simulator import ACTIONABLE_VARIABLES, EVENT_VARIABLES


@dataclass
class BaselineResult:
    """Container for naive ML baseline metrics and rankings."""

    rankings: pd.DataFrame
    roc_auc: float
    top_predictor: str
    feature_columns: List[str]
    model: RandomForestClassifier


def train_naive_baseline(
    df: pd.DataFrame,
    target_col: str = "failure",
    feature_cols: Optional[List[str]] = None,
    seed: int = 42,
    lag_predict: int = 1,
    actionable_vars: Optional[Sequence[str]] = None,
) -> BaselineResult:
    """Train a RandomForest failure predictor on 1-step lagged features.

    Args:
        df: Time-series DataFrame sorted chronologically.
        target_col: Binary failure column name.
        feature_cols: Optional list of predictor columns.
        seed: Random seed for reproducibility.
        lag_predict: Predict failure(t) from features at t - lag_predict.

    Returns:
        BaselineResult with ranked feature importances, correlations, and AUC.
    """
    exclude = {"timestamp", target_col, *EVENT_VARIABLES}
    if feature_cols is None:
        cols = [
            c
            for c in df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
        ]
    else:
        cols = [c for c in feature_cols if c in df.columns and c != target_col]

    if lag_predict > 0:
        X = df[cols].iloc[:-lag_predict].reset_index(drop=True)
        y = df[target_col].iloc[lag_predict:].astype(int).reset_index(drop=True)
    else:
        X = df[cols].reset_index(drop=True)
        y = df[target_col].astype(int).reset_index(drop=True)

    # Chronological 80/20 split
    split = int(0.8 * len(X))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_leaf=15,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(X_train, y_train)

    if y_test.nunique() > 1:
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = float(roc_auc_score(y_test, y_prob))
    else:
        auc = 0.5

    importances = model.feature_importances_
    corrs = X.apply(lambda col: float(col.corr(y)) if col.std() > 1e-12 else 0.0)

    act_set = set(actionable_vars if actionable_vars is not None else ACTIONABLE_VARIABLES)
    rankings = pd.DataFrame(
        {
            "variable": cols,
            "rf_importance": importances,
            "pearson_corr": [float(corrs[c]) for c in cols],
            "abs_corr": [abs(float(corrs[c])) for c in cols],
            "actionable": [c in act_set for c in cols],
        }
    )
    # Combined naive observational score (normalized 0..1)
    imp_norm = rankings["rf_importance"] / max(rankings["rf_importance"].max(), 1e-9)
    corr_norm = rankings["abs_corr"] / max(rankings["abs_corr"].max(), 1e-9)
    rankings["naive_score"] = 0.65 * imp_norm + 0.35 * corr_norm
    rankings = rankings.sort_values("naive_score", ascending=False).reset_index(drop=True)
    rankings["naive_rank"] = np.arange(1, len(rankings) + 1)

    top_pred = str(rankings.iloc[0]["variable"]) if not rankings.empty else ""
    return BaselineResult(
        rankings=rankings,
        roc_auc=auc,
        top_predictor=top_pred,
        feature_columns=cols,
        model=model,
    )


def compare_correlation_vs_causation(
    baseline: BaselineResult,
    causal_ate_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Compare naive ML ranking ("what correlation says") with do()-ATE ("what causality says").

    Args:
        baseline: BaselineResult from `train_naive_baseline`.
        causal_ate_df: DataFrame with columns ['variable', 'causal_ate', 'abs_causal_ate'].

    Returns:
        Dictionary with merged comparison DataFrame and headline insight text.
    """
    merged = pd.merge(
        baseline.rankings,
        causal_ate_df,
        on="variable",
        how="outer",
    ).fillna(0.0)

    merged = merged.sort_values("abs_causal_ate", ascending=False).reset_index(drop=True)
    merged["causal_rank"] = np.arange(1, len(merged) + 1)
    merged["naive_vs_causal_gap"] = merged["naive_rank"] - merged["causal_rank"]

    # Identify top spurious sensor (high naive score, negligible causal effect)
    spurious_candidates = merged[
        (merged["abs_causal_ate"] < 0.015) & (~merged["actionable"].astype(bool))
    ].sort_values("naive_score", ascending=False)

    top_spurious = (
        str(spurious_candidates.iloc[0]["variable"])
        if not spurious_candidates.empty
        else "vibration_sensor"
    )
    top_actionable = merged[merged["actionable"].astype(bool)].sort_values(
        "abs_causal_ate", ascending=False
    )
    best_control = (
        str(top_actionable.iloc[0]["variable"])
        if not top_actionable.empty
        else "coolant_flow"
    )

    spurious_row = merged[merged["variable"] == top_spurious].iloc[0]
    control_row = merged[merged["variable"] == best_control].iloc[0]
    effect_label = (
        "<1% — spurious correlate"
        if float(spurious_row["abs_causal_ate"]) < 0.01
        else "negligible causal effect"
    )

    headline = (
        f"Naive ML ranks `{top_spurious}` #{int(spurious_row['naive_rank'])} "
        f"(importance={spurious_row['rf_importance']:.3f}, |r|={spurious_row['abs_corr']:.2f}), "
        f"but its causal do()-effect is {spurious_row['abs_causal_ate']*100:.2f}% ({effect_label}). "
        f"Meanwhile, actionable `{best_control}` ranks #{int(control_row['naive_rank'])} in naive ML "
        f"yet drives a {control_row['abs_causal_ate']*100:.1f}% causal reduction in failure risk."
    )

    return {
        "table": merged,
        "top_spurious": top_spurious,
        "best_actionable": best_control,
        "headline": headline,
        "baseline_auc": baseline.roc_auc,
    }
