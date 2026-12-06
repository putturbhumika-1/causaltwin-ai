"""Minimal-cost causal intervention recommender for CausalTwin.

Searches over actionable/controllable variables (respecting safe physical bounds)
to find the smallest cost-weighted intervention that reduces failure probability
below a target threshold, while explicitly flagging spurious/negligible variables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from core.simulator import CausalSimulator
from data.simulator import (
    ACTIONABLE_VARIABLES,
    SENSOR_VARIABLES,
    VARIABLE_BOUNDS,
    VARIABLE_COSTS,
)


@dataclass
class InterventionCandidate:
    """A single or multi-variable recommended intervention."""

    interventions: Dict[str, float]  # var -> fractional relative change (e.g., +0.15 = +15%)
    description: str
    baseline_prob: float
    post_prob: float
    ci_low: float
    ci_high: float
    delta: float
    total_pct_change: float
    cost_score: float
    feasible: bool
    n_variables: int
    causal_paths: List[List[str]] = field(default_factory=list)
    resolved_values: Dict[str, Dict[str, float]] = field(default_factory=dict)


@dataclass
class NegligibleVariable:
    """Variable explicitly flagged as NOT worth changing."""

    variable: str
    max_effect: float
    reason: str
    category: str  # 'spurious_sensor', 'non_actionable', 'negligible_actionable'


@dataclass
class RecommendationResult:
    """Complete recommender output."""

    feasible_found: bool
    target_prob: float
    baseline_prob: float
    best_intervention: Optional[InterventionCandidate]
    ranked_recommendations: List[InterventionCandidate]
    not_worth_changing: List[NegligibleVariable]
    status_message: str


def _format_intervention_desc(interventions: Dict[str, float]) -> str:
    parts = []
    for var, pct in interventions.items():
        verb = "Increase" if pct >= 0 else "Reduce"
        parts.append(f"{verb} `{var}` by {abs(pct)*100:.1f}%")
    return " + ".join(parts)


def _valid_pct_range(var: str, current_val: float) -> Tuple[float, float]:
    """Return feasible (min_pct, max_pct) respecting VARIABLE_BOUNDS."""
    if var not in VARIABLE_BOUNDS or abs(current_val) < 1e-9:
        return (-0.40, 0.40)
    lo, hi = VARIABLE_BOUNDS[var]
    min_pct = (lo - current_val) / abs(current_val)
    max_pct = (hi - current_val) / abs(current_val)
    return (max(-0.50, min_pct), min(0.60, max_pct))


def _intervention_cost(
    interventions: Dict[str, float],
    costs: Dict[str, float],
) -> float:
    return float(sum(costs.get(v, 1.5) * abs(pct) * 100.0 for v, pct in interventions.items()))


def _identify_not_worth_changing(
    simulator: CausalSimulator,
    recent: pd.DataFrame,
    act_vars: List[str],
    max_reduction_by_var: Dict[str, float],
    seed: int = 42,
) -> List[NegligibleVariable]:
    """Identify spurious sensors and negligible-effect variables not worth altering."""
    G = simulator.scm.discovery.graph
    target_col = simulator.target_col
    not_worth: List[NegligibleVariable] = []

    for var in simulator.scm.topological_order:
        if var == target_col:
            continue
        if var in act_vars:
            if var in max_reduction_by_var and max_reduction_by_var[var] < 0.025:
                not_worth.append(
                    NegligibleVariable(
                        variable=var,
                        max_effect=round(max_reduction_by_var[var], 4),
                        reason="Negligible causal effect (<2.5%) within safe operating bounds.",
                        category="negligible_actionable",
                    )
                )
            continue

        # Evaluate do() test on sensors / non-causal variables
        if var in SENSOR_VARIABLES or (
            var in G and target_col in G and not nx.has_path(G, var, target_col)
        ):
            sim_test = simulator.simulate_do(
                recent, {var: -0.25}, relative=True, n_mc=300, seed=seed, respect_bounds=False
            )
            eff = abs(sim_test["delta"])
            parents = list(G.predecessors(var)) if var in G else []
            if var == "vibration_sensor" or "ambient_temp" in parents:
                parent_txt = ", ".join(parents) if parents else "unobserved/external factors"
                reason = (
                    f"Spurious correlate confounded by {parent_txt}; "
                    f"do()-intervention changes failure risk by only {eff*100:.2f}%."
                )
            elif len(parents) >= 2:
                reason = (
                    f"Downstream collider sensor (driven by {', '.join(parents[:3])}); "
                    f"changing it has {eff*100:.2f}% causal effect on failure."
                )
            else:
                reason = (
                    f"Non-actionable / no causal path to failure; "
                    f"do()-intervention effect is {eff*100:.2f}%."
                )
            not_worth.append(
                NegligibleVariable(
                    variable=var,
                    max_effect=round(eff, 4),
                    reason=reason,
                    category="spurious_sensor",
                )
            )
    return not_worth


def recommend_minimal_intervention(
    simulator: CausalSimulator,
    history_df: pd.DataFrame,
    target_prob: float = 0.20,
    actionable_vars: Optional[Sequence[str]] = None,
    costs: Optional[Dict[str, float]] = None,
    n_mc_search: int = 250,
    n_mc_final: int = 1000,
    seed: int = 42,
) -> RecommendationResult:
    """Find the smallest-cost intervention bringing failure probability <= target_prob.

    Search strategy:
    1. Early return with zero-change if baseline probability already <= target_prob.
    2. Single-variable fine line search per actionable variable.
    3. Pairwise grid search across actionable variable pairs.
    4. Greedy multi-variable fallback if neither single nor pair reaches target.
    5. Explicitly classify non-causal / negligible variables as NOT worth changing.
    """
    cost_map = costs or VARIABLE_COSTS
    act_vars = [
        v
        for v in (actionable_vars if actionable_vars is not None else ACTIONABLE_VARIABLES)
        if v in simulator.scm.equations
    ]

    recent = history_df.tail(simulator.max_lag).copy()
    base_res = simulator.simulate_do(recent, {}, relative=True, n_mc=n_mc_final, seed=seed)
    baseline_prob = float(base_res["baseline_prob"])

    if baseline_prob <= target_prob:
        no_op = InterventionCandidate(
            interventions={},
            description="No intervention needed (keep current setpoints)",
            baseline_prob=baseline_prob,
            post_prob=baseline_prob,
            ci_low=base_res["ci_low"],
            ci_high=base_res["ci_high"],
            delta=0.0,
            total_pct_change=0.0,
            cost_score=0.0,
            feasible=True,
            n_variables=0,
            causal_paths=[],
            resolved_values={},
        )
        not_worth_early = _identify_not_worth_changing(
            simulator=simulator,
            recent=recent,
            act_vars=act_vars,
            max_reduction_by_var={},
            seed=seed,
        )
        return RecommendationResult(
            feasible_found=True,
            target_prob=target_prob,
            baseline_prob=baseline_prob,
            best_intervention=no_op,
            ranked_recommendations=[no_op],
            not_worth_changing=not_worth_early,
            status_message=(
                f"System already meets target failure probability "
                f"({baseline_prob*100:.1f}% <= {target_prob*100:.0f}%). No intervention required."
            ),
        )

    if not act_vars:
        return RecommendationResult(
            feasible_found=False,
            target_prob=target_prob,
            baseline_prob=baseline_prob,
            best_intervention=None,
            ranked_recommendations=[],
            not_worth_changing=[],
            status_message="No actionable variables found in the causal graph.",
        )

    # Determine effective direction and max feasible reduction per actionable variable
    single_candidates: List[InterventionCandidate] = []
    best_direction_by_var: Dict[str, float] = {}
    max_reduction_by_var: Dict[str, float] = {}

    for var in act_vars:
        cur_val = float(recent[var].iloc[-1])
        min_pct, max_pct = _valid_pct_range(var, cur_val)
        grid = np.unique(
            np.concatenate(
                [
                    np.linspace(min_pct, -0.02, 10) if min_pct < -0.02 else np.array([]),
                    np.linspace(0.02, max_pct, 12) if max_pct > 0.02 else np.array([]),
                ]
            )
        )
        best_var_cand: Optional[InterventionCandidate] = None
        best_feasible_var: Optional[InterventionCandidate] = None
        best_reduction = 0.0
        best_dir = 0.0

        for pct in grid:
            pct_f = round(float(pct), 4)
            if abs(pct_f) < 0.015:
                continue
            sim_res = simulator.simulate_do(
                recent, {var: pct_f}, relative=True, n_mc=n_mc_search, seed=seed
            )
            red = baseline_prob - sim_res["post_prob"]
            if red > best_reduction:
                best_reduction = red
                best_dir = pct_f

            cost = _intervention_cost({var: pct_f}, cost_map)
            cand = InterventionCandidate(
                interventions={var: pct_f},
                description=_format_intervention_desc({var: pct_f}),
                baseline_prob=baseline_prob,
                post_prob=sim_res["post_prob"],
                ci_low=sim_res["ci_low"],
                ci_high=sim_res["ci_high"],
                delta=sim_res["delta"],
                total_pct_change=abs(pct_f) * 100.0,
                cost_score=cost,
                feasible=sim_res["post_prob"] <= target_prob,
                n_variables=1,
                causal_paths=sim_res["causal_paths"],
                resolved_values=sim_res["resolved_interventions"],
            )
            if sim_res["post_prob"] <= target_prob:
                if best_feasible_var is None or cand.cost_score < best_feasible_var.cost_score:
                    best_feasible_var = cand
            if best_var_cand is None or cand.post_prob < best_var_cand.post_prob:
                best_var_cand = cand

        best_direction_by_var[var] = best_dir
        max_reduction_by_var[var] = best_reduction

        chosen = best_feasible_var if best_feasible_var is not None else best_var_cand
        if chosen is not None:
            single_candidates.append(chosen)

    # Stage 2: Pairwise combinations along beneficial directions
    pair_candidates: List[InterventionCandidate] = []
    beneficial_vars = [v for v in act_vars if max_reduction_by_var.get(v, 0.0) > 0.01]
    for v1, v2 in combinations(beneficial_vars, 2):
        d1 = best_direction_by_var[v1]
        d2 = best_direction_by_var[v2]
        cur1, cur2 = float(recent[v1].iloc[-1]), float(recent[v2].iloc[-1])
        lo1, hi1 = _valid_pct_range(v1, cur1)
        lo2, hi2 = _valid_pct_range(v2, cur2)

        steps1 = np.linspace(0.03 * np.sign(d1), np.clip(d1, lo1, hi1), 5)
        steps2 = np.linspace(0.03 * np.sign(d2), np.clip(d2, lo2, hi2), 5)

        best_pair_feas: Optional[InterventionCandidate] = None
        best_pair_any: Optional[InterventionCandidate] = None

        for p1 in steps1:
            for p2 in steps2:
                interv = {v1: round(float(p1), 4), v2: round(float(p2), 4)}
                sim_res = simulator.simulate_do(
                    recent, interv, relative=True, n_mc=n_mc_search, seed=seed
                )
                cost = _intervention_cost(interv, cost_map)
                cand = InterventionCandidate(
                    interventions=interv,
                    description=_format_intervention_desc(interv),
                    baseline_prob=baseline_prob,
                    post_prob=sim_res["post_prob"],
                    ci_low=sim_res["ci_low"],
                    ci_high=sim_res["ci_high"],
                    delta=sim_res["delta"],
                    total_pct_change=sum(abs(x) for x in interv.values()) * 100.0,
                    cost_score=cost,
                    feasible=sim_res["post_prob"] <= target_prob,
                    n_variables=2,
                    causal_paths=sim_res["causal_paths"],
                    resolved_values=sim_res["resolved_interventions"],
                )
                if cand.feasible:
                    if best_pair_feas is None or cand.cost_score < best_pair_feas.cost_score:
                        best_pair_feas = cand
                if best_pair_any is None or cand.post_prob < best_pair_any.post_prob:
                    best_pair_any = cand

        chosen = best_pair_feas if best_pair_feas is not None else best_pair_any
        if chosen is not None:
            pair_candidates.append(chosen)

    all_candidates = single_candidates + pair_candidates

    # Stage 3: Greedy multi-variable combo if no single or pair is feasible
    feasible_list = [c for c in all_candidates if c.feasible]
    if not feasible_list and len(beneficial_vars) >= 2:
        combo_interv: Dict[str, float] = {}
        for v in sorted(beneficial_vars, key=lambda x: max_reduction_by_var[x], reverse=True):
            combo_interv[v] = round(float(best_direction_by_var[v]), 4)
            sim_res = simulator.simulate_do(
                recent, combo_interv, relative=True, n_mc=n_mc_search, seed=seed
            )
            cand = InterventionCandidate(
                interventions=dict(combo_interv),
                description=_format_intervention_desc(combo_interv),
                baseline_prob=baseline_prob,
                post_prob=sim_res["post_prob"],
                ci_low=sim_res["ci_low"],
                ci_high=sim_res["ci_high"],
                delta=sim_res["delta"],
                total_pct_change=sum(abs(x) for x in combo_interv.values()) * 100.0,
                cost_score=_intervention_cost(combo_interv, cost_map),
                feasible=sim_res["post_prob"] <= target_prob,
                n_variables=len(combo_interv),
                causal_paths=sim_res["causal_paths"],
                resolved_values=sim_res["resolved_interventions"],
            )
            all_candidates.append(cand)
            if cand.feasible:
                break

    # Re-evaluate all shortlisted candidates with high-precision n_mc_final
    refined: List[InterventionCandidate] = []
    for cand in all_candidates:
        sim_res = simulator.simulate_do(
            recent, cand.interventions, relative=True, n_mc=n_mc_final, seed=seed
        )
        refined.append(
            InterventionCandidate(
                interventions=cand.interventions,
                description=cand.description,
                baseline_prob=sim_res["baseline_prob"],
                post_prob=sim_res["post_prob"],
                ci_low=sim_res["ci_low"],
                ci_high=sim_res["ci_high"],
                delta=sim_res["delta"],
                total_pct_change=round(cand.total_pct_change, 2),
                cost_score=round(cand.cost_score, 2),
                feasible=sim_res["post_prob"] <= target_prob,
                n_variables=cand.n_variables,
                causal_paths=sim_res["causal_paths"],
                resolved_values=sim_res["resolved_interventions"],
            )
        )

    feasible_final = [c for c in refined if c.feasible]
    if feasible_final:
        feasible_final.sort(key=lambda c: (c.cost_score, c.n_variables, c.post_prob))
        non_feasible = sorted(
            [c for c in refined if not c.feasible],
            key=lambda c: c.post_prob,
        )
        ranked = feasible_final + non_feasible
        best = feasible_final[0]
        feasible_found = True
        status_msg = (
            f"Found {len(feasible_final)} feasible intervention(s) achieving failure probability <= {target_prob*100:.0f}%. "
            f"Smallest intervention: {best.description} (cost={best.cost_score:.1f})."
        )
    else:
        ranked = sorted(refined, key=lambda c: c.post_prob)
        best = ranked[0] if ranked else None
        feasible_found = False
        best_p = best.post_prob * 100.0 if best else baseline_prob * 100.0
        status_msg = (
            f"No feasible intervention within safe physical bounds reaches <= {target_prob*100:.0f}% failure probability. "
            f"Best achievable mitigation lowers risk from {baseline_prob*100:.1f}% to {best_p:.1f}%."
        )

    # Explicitly list spurious / negligible variables as NOT worth changing
    not_worth = _identify_not_worth_changing(
        simulator=simulator,
        recent=recent,
        act_vars=act_vars,
        max_reduction_by_var=max_reduction_by_var,
        seed=seed,
    )

    return RecommendationResult(
        feasible_found=feasible_found,
        target_prob=target_prob,
        baseline_prob=baseline_prob,
        best_intervention=best,
        ranked_recommendations=ranked[:8],
        not_worth_changing=not_worth,
        status_message=status_msg,
    )
