"""Ground-truth Structural Causal Model (SCM) data simulator for CausalTwin.

Simulates a 14-variable manufacturing production line at 1-minute resolution
with lagged causal relationships (1-4 minute lags), discrete operational events,
a hidden-ish thermal confounder (ambient_temp), a mediator chain, colliders,
a spurious sensor correlate (vibration_sensor), and a mid-timeline regime drift.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Variable taxonomy
EXOGENOUS_VARIABLES: List[str] = [
    "ambient_temp",
    "humidity",
    "material_batch_quality",
]

ACTIONABLE_VARIABLES: List[str] = [
    "coolant_flow",
    "motor_speed",
    "feed_rate",
    "valve_pressure",
]

STATE_VARIABLES: List[str] = [
    "lubrication_pressure",
    "bearing_temp",
    "motor_load_stress",
]

SENSOR_VARIABLES: List[str] = [
    "vibration_sensor",
    "power_draw_sensor",
    "acoustic_emission_sensor",
]

TARGET_VARIABLE: str = "failure"

EVENT_VARIABLES: List[str] = [
    "maintenance_event",
    "alarm_event",
    "batch_change",
]

CAUSAL_GRAPH_VARIABLES: List[str] = (
    EXOGENOUS_VARIABLES
    + ACTIONABLE_VARIABLES
    + STATE_VARIABLES
    + SENSOR_VARIABLES
    + [TARGET_VARIABLE]
)

# Physical parameterizations (mean, std) used to map standardized latent states to realistic units
VARIABLE_STATS: Dict[str, Tuple[float, float]] = {
    "ambient_temp": (28.0, 4.0),
    "humidity": (52.0, 9.0),
    "material_batch_quality": (82.0, 7.0),
    "coolant_flow": (55.0, 7.5),
    "motor_speed": (1450.0, 160.0),
    "feed_rate": (32.0, 5.0),
    "valve_pressure": (4.8, 0.75),
    "lubrication_pressure": (3.6, 0.55),
    "bearing_temp": (68.0, 8.0),
    "motor_load_stress": (55.0, 11.0),
    "vibration_sensor": (4.2, 1.1),
    "power_draw_sensor": (42.0, 6.5),
    "acoustic_emission_sensor": (61.0, 9.0),
    "failure": (0.0, 1.0),
}

# Safe operating bounds for actionable variables
VARIABLE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "coolant_flow": (25.0, 92.0),
    "motor_speed": (950.0, 2100.0),
    "feed_rate": (14.0, 52.0),
    "valve_pressure": (2.2, 8.0),
}

VARIABLE_UNITS: Dict[str, str] = {
    "ambient_temp": "°C",
    "humidity": "%",
    "material_batch_quality": "idx",
    "coolant_flow": "L/min",
    "motor_speed": "RPM",
    "feed_rate": "mm/s",
    "valve_pressure": "bar",
    "lubrication_pressure": "bar",
    "bearing_temp": "°C",
    "motor_load_stress": "%",
    "vibration_sensor": "mm/s",
    "power_draw_sensor": "kW",
    "acoustic_emission_sensor": "dB",
    "failure": "prob",
}

# Relative operational cost per 1% adjustment on actionable variables
VARIABLE_COSTS: Dict[str, float] = {
    "coolant_flow": 1.0,
    "valve_pressure": 1.25,
    "feed_rate": 1.8,
    "motor_speed": 2.1,
}


@dataclass(frozen=True)
class GroundTruthEdge:
    """Represents a ground-truth lagged causal edge in the manufacturing SCM."""

    source: str
    target: str
    lag: int
    weight: float
    regime: str = "all"  # 'all', 'pre_drift', 'post_drift'
    role: str = "causal"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "lag": self.lag,
            "weight": self.weight,
            "regime": self.regime,
            "role": self.role,
        }


def get_ground_truth_edges(drift: bool = True) -> List[GroundTruthEdge]:
    """Return the canonical ground-truth causal edges for the simulator."""
    edges = [
        # Confounder paths: ambient_temp drives both vibration_sensor and bearing_temp
        GroundTruthEdge("ambient_temp", "vibration_sensor", lag=1, weight=0.92, role="confounder_spurious"),
        GroundTruthEdge("ambient_temp", "bearing_temp", lag=2, weight=0.68, role="confounder_true"),
        GroundTruthEdge("ambient_temp", "power_draw_sensor", lag=1, weight=0.45, role="collider_input"),
        GroundTruthEdge("humidity", "vibration_sensor", lag=2, weight=0.35, role="spurious_sensor"),
        # Actionable -> Mediator chain: coolant_flow -> bearing_temp -> motor_load_stress -> failure
        GroundTruthEdge("coolant_flow", "bearing_temp", lag=2, weight=-0.85, role="mediator_chain"),
        GroundTruthEdge("valve_pressure", "lubrication_pressure", lag=1, weight=0.72, role="mediator_chain"),
        GroundTruthEdge("lubrication_pressure", "bearing_temp", lag=2, weight=-0.42, role="mediator_chain"),
        GroundTruthEdge("motor_speed", "bearing_temp", lag=1, weight=0.32, role="causal"),
        GroundTruthEdge("bearing_temp", "motor_load_stress", lag=1, weight=0.68, role="mediator_chain"),
        GroundTruthEdge("motor_speed", "motor_load_stress", lag=1, weight=0.38, role="causal"),
        GroundTruthEdge("feed_rate", "motor_load_stress", lag=3, weight=0.45, role="causal"),
        GroundTruthEdge("material_batch_quality", "motor_load_stress", lag=4, weight=-0.38, role="causal"),
        # Collider sensors (sinks; must NOT be conditioned on as causes)
        GroundTruthEdge("motor_load_stress", "power_draw_sensor", lag=1, weight=0.78, role="collider_input"),
        GroundTruthEdge("bearing_temp", "acoustic_emission_sensor", lag=1, weight=0.62, role="collider_input"),
        GroundTruthEdge("material_batch_quality", "acoustic_emission_sensor", lag=2, weight=-0.35, role="collider_input"),
        GroundTruthEdge("lubrication_pressure", "acoustic_emission_sensor", lag=1, weight=-0.32, role="collider_input"),
        # True parents of failure (logistic mechanism)
        GroundTruthEdge("motor_load_stress", "failure", lag=1, weight=1.45, role="direct_failure_cause"),
        GroundTruthEdge("bearing_temp", "failure", lag=1, weight=1.05, role="direct_failure_cause"),
    ]
    if drift:
        edges.append(
            GroundTruthEdge(
                "humidity",
                "motor_load_stress",
                lag=2,
                weight=0.58,
                regime="post_drift",
                role="drift_emergent_edge",
            )
        )
    return edges


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


class ManufacturingSimulator:
    """Ground-truth Structural Causal Model simulator for the manufacturing line.

    Supports full time-series + discrete event generation as well as true
    do()-calculus interventional rollouts from any observed system state.
    """

    def __init__(self, seed: int = 42, drift: bool = True) -> None:
        self.seed = seed
        self.drift = drift
        self.max_lag = 4

    @staticmethod
    def to_z(var: str, value: float | np.ndarray) -> float | np.ndarray:
        mu, sigma = VARIABLE_STATS[var]
        return (value - mu) / sigma

    @staticmethod
    def from_z(var: str, z: float | np.ndarray) -> float | np.ndarray:
        mu, sigma = VARIABLE_STATS[var]
        val = mu + sigma * z
        if var in VARIABLE_BOUNDS:
            lo, hi = VARIABLE_BOUNDS[var]
            return np.clip(val, lo, hi)
        if var in ("humidity", "motor_load_stress"):
            return np.clip(val, 2.0, 99.0)
        if var in ("lubrication_pressure", "vibration_sensor", "power_draw_sensor", "acoustic_emission_sensor"):
            return np.maximum(val, 0.2)
        return val

    def generate(
        self,
        n: int = 22000,
        seed: Optional[int] = None,
        drift: Optional[bool] = None,
        save_graph_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Generate 1-minute resolution multivariate time series + discrete events.

        Args:
            n: Number of 1-minute steps (default 22,000).
            seed: Optional RNG seed override.
            drift: Whether to inject a regime shift at 60% of the timeline.
            save_graph_path: Optional file path to save the ground-truth adjacency JSON.

        Returns:
            Tuple of (merged DataFrame, ground_truth metadata dictionary).
        """
        use_seed = self.seed if seed is None else seed
        use_drift = self.drift if drift is None else drift
        rng = np.random.default_rng(use_seed)

        warmup = 50
        total = n + warmup
        drift_idx = int(0.60 * n) + warmup if use_drift else total + 1

        # Pre-allocate latent z arrays
        z: Dict[str, np.ndarray] = {
            v: np.zeros(total, dtype=np.float64) for v in CAUSAL_GRAPH_VARIABLES
        }
        failure_prob = np.zeros(total, dtype=np.float64)

        # Generate discrete events: batch_change and maintenance_event
        batch_change = np.zeros(total, dtype=np.int64)
        maintenance_event = np.zeros(total, dtype=np.int64)
        alarm_event = np.zeros(total, dtype=np.int64)

        t_b = 120
        while t_b < total:
            batch_change[t_b] = 1
            t_b += int(rng.integers(240, 380))

        t_m = 450
        while t_m < total:
            maintenance_event[t_m] = 1
            t_m += int(rng.integers(720, 1200))

        # Exogenous drivers
        batch_level = 0.0
        for t in range(4, total):
            in_drift = t >= drift_idx

            if batch_change[t] == 1:
                batch_level = float(rng.normal(0.0, 0.95))

            # Confounder: ambient_temp has large diurnal + slow drift variance
            diurnal_temp = 1.25 * np.sin(2.0 * np.pi * t / 1440.0)
            z["ambient_temp"][t] = (
                0.88 * z["ambient_temp"][t - 1]
                + 0.12 * diurnal_temp
                + rng.normal(0.0, 0.42)
            )
            diurnal_hum = -0.75 * np.sin(2.0 * np.pi * t / 1440.0 + 0.4)
            z["humidity"][t] = (
                0.86 * z["humidity"][t - 1]
                + 0.14 * diurnal_hum
                + rng.normal(0.0, 0.40)
            )
            z["material_batch_quality"][t] = (
                0.70 * z["material_batch_quality"][t - 1]
                + 0.30 * batch_level
                + rng.normal(0.0, 0.25)
            )

            # Actionable controls: moderate historical variance (AR(1) + occasional setpoint shifts)
            z["coolant_flow"][t] = 0.85 * z["coolant_flow"][t - 1] + rng.normal(0.0, 0.38)
            z["motor_speed"][t] = 0.85 * z["motor_speed"][t - 1] + rng.normal(0.0, 0.38)
            z["feed_rate"][t] = 0.85 * z["feed_rate"][t - 1] + rng.normal(0.0, 0.38)
            z["valve_pressure"][t] = 0.85 * z["valve_pressure"][t - 1] + rng.normal(0.0, 0.38)

            # Physical mediators
            maint_boost = 0.90 if maintenance_event[t] == 1 else (
                0.45 if maintenance_event[t - 1] == 1 else 0.0
            )
            w_vp_lp = 0.48 if in_drift else 0.72
            z["lubrication_pressure"][t] = (
                0.32 * z["lubrication_pressure"][t - 1]
                + w_vp_lp * z["valve_pressure"][t - 1]
                + maint_boost
                + rng.normal(0.0, 0.28)
            )

            z["bearing_temp"][t] = (
                0.30 * z["bearing_temp"][t - 1]
                - 0.85 * z["coolant_flow"][t - 2]
                + 0.68 * z["ambient_temp"][t - 2]
                - 0.42 * z["lubrication_pressure"][t - 2]
                + 0.32 * z["motor_speed"][t - 1]
                - 0.30 * maint_boost
                + rng.normal(0.0, 0.26)
            )

            w_fr_mls = 0.74 if in_drift else 0.45
            w_hum_mls = 0.58 if in_drift else 0.0
            z["motor_load_stress"][t] = (
                0.28 * z["motor_load_stress"][t - 1]
                + 0.68 * z["bearing_temp"][t - 1]
                + 0.38 * z["motor_speed"][t - 1]
                + w_fr_mls * z["feed_rate"][t - 3]
                - 0.38 * z["material_batch_quality"][t - 4]
                + w_hum_mls * z["humidity"][t - 2]
                + rng.normal(0.0, 0.26)
            )

            # Spurious correlate (driven by confounder ambient_temp + humidity, NOT causal for failure)
            z["vibration_sensor"][t] = (
                0.22 * z["vibration_sensor"][t - 1]
                + 0.92 * z["ambient_temp"][t - 1]
                + 0.35 * z["humidity"][t - 2]
                + rng.normal(0.0, 0.16)
            )

            # Collider sensors
            z["power_draw_sensor"][t] = (
                0.22 * z["power_draw_sensor"][t - 1]
                + 0.78 * z["motor_load_stress"][t - 1]
                + 0.45 * z["ambient_temp"][t - 1]
                + rng.normal(0.0, 0.22)
            )
            z["acoustic_emission_sensor"][t] = (
                0.22 * z["acoustic_emission_sensor"][t - 1]
                + 0.62 * z["bearing_temp"][t - 1]
                - 0.35 * z["material_batch_quality"][t - 2]
                - 0.32 * z["lubrication_pressure"][t - 1]
                + rng.normal(0.0, 0.22)
            )

            # Failure label: logistic function of true causal parents + noise
            logit_p = (
                -2.65
                + 1.30 * z["motor_load_stress"][t - 1]
                + 0.95 * z["bearing_temp"][t - 1]
                + rng.normal(0.0, 0.16)
            )
            p_fail = float(_sigmoid(logit_p))
            failure_prob[t] = p_fail
            z["failure"][t] = float(rng.random() < p_fail)

            if z["bearing_temp"][t] > 1.5 or z["vibration_sensor"][t] > 1.7:
                alarm_event[t] = 1

        # Trim warmup and convert to physical units
        timestamps = pd.date_range("2026-01-01 00:00:00", periods=n, freq="1min")
        ts_data: Dict[str, Any] = {"timestamp": timestamps}
        for v in CAUSAL_GRAPH_VARIABLES:
            arr = z[v][warmup:]
            if v == TARGET_VARIABLE:
                ts_data[v] = arr.astype(np.int64)
            else:
                ts_data[v] = np.round(self.from_z(v, arr), 4)

        ts_df = pd.DataFrame(ts_data)

        # Build heterogeneous discrete event table and merge by timestamp
        events_df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "maintenance_event": maintenance_event[warmup:],
                "alarm_event": alarm_event[warmup:],
                "batch_change": batch_change[warmup:],
            }
        )
        # Keep sparse event log semantics and merge onto time series by timestamp
        sparse_events = events_df[
            (events_df["maintenance_event"] == 1)
            | (events_df["alarm_event"] == 1)
            | (events_df["batch_change"] == 1)
        ].copy()
        merged_df = merge_events_with_timeseries(ts_df, sparse_events)

        edges = get_ground_truth_edges(drift=use_drift)
        adj_summary: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for e in edges:
            key = (e.source, e.target)
            if key not in adj_summary:
                adj_summary[key] = {
                    "source": e.source,
                    "target": e.target,
                    "lags": [e.lag],
                    "weight": e.weight,
                    "regime": e.regime,
                    "role": e.role,
                }
            else:
                adj_summary[key]["lags"].append(e.lag)

        ground_truth: Dict[str, Any] = {
            "variables": CAUSAL_GRAPH_VARIABLES,
            "actionable_variables": ACTIONABLE_VARIABLES,
            "exogenous_variables": EXOGENOUS_VARIABLES,
            "state_variables": STATE_VARIABLES,
            "sensor_variables": SENSOR_VARIABLES,
            "event_variables": EVENT_VARIABLES,
            "target": TARGET_VARIABLE,
            "max_lag": self.max_lag,
            "drift_enabled": use_drift,
            "drift_index": int(0.60 * n) if use_drift else None,
            "drift_timestamp": str(timestamps[int(0.60 * n)]) if use_drift else None,
            "edges_lagged": [e.to_dict() for e in edges],
            "edges_summary": list(adj_summary.values()),
            "spurious_variables": ["vibration_sensor", "power_draw_sensor", "acoustic_emission_sensor"],
            "confounders": ["ambient_temp", "humidity"],
            "mediator_chain": ["coolant_flow", "bearing_temp", "motor_load_stress", "failure"],
            "true_failure_rate": float(merged_df[TARGET_VARIABLE].mean()),
        }

        if save_graph_path is not None:
            path = Path(save_graph_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

        return merged_df, ground_truth

    def simulate_do(
        self,
        history_df: pd.DataFrame,
        interventions: Dict[str, float],
        horizon: int = 8,
        n_mc: int = 500,
        seed: int = 123,
        in_drift: bool = False,
        relative: bool = False,
    ) -> Dict[str, Any]:
        """Execute a true do() intervention on the ground-truth SCM.

        Cuts all incoming causal edges to every intervened variable, clamps it
        to its intervened value, and propagates lagged effects downstream via
        Monte Carlo simulation over `horizon` 1-minute steps.

        Args:
            history_df: Recent observations (>= max_lag rows) in physical units.
            interventions: Mapping {var_name: value_or_pct}. If `relative=True`,
                values are fractional changes (e.g. +0.10 means +10%).
            horizon: Forward simulation horizon in minutes (must exceed max lag).
            n_mc: Number of Monte Carlo rollouts.
            seed: RNG seed.
            in_drift: Whether to simulate under post-drift structural weights.
            relative: Whether `interventions` specifies relative fractional shifts.

        Returns:
            Dictionary with baseline_prob, post_prob, delta, ci_low, ci_high,
            and rollout distribution.
        """
        if len(history_df) < self.max_lag:
            raise ValueError(f"history_df must contain at least {self.max_lag} rows.")

        recent = history_df.tail(self.max_lag).copy()
        rng = np.random.default_rng(seed)

        def _run_rollouts(do_map: Dict[str, float]) -> np.ndarray:
            total_steps = self.max_lag + horizon
            z_mc: Dict[str, np.ndarray] = {
                v: np.zeros((n_mc, total_steps), dtype=np.float64)
                for v in CAUSAL_GRAPH_VARIABLES
            }
            for v in CAUSAL_GRAPH_VARIABLES:
                vals = recent[v].to_numpy(dtype=np.float64)
                if v == TARGET_VARIABLE:
                    z_mc[v][:, : self.max_lag] = vals[None, :]
                else:
                    z_mc[v][:, : self.max_lag] = self.to_z(v, vals)[None, :]

            # Resolve intervention targets in z-space
            do_z: Dict[str, float] = {}
            for var, val in do_map.items():
                if var not in CAUSAL_GRAPH_VARIABLES or var == TARGET_VARIABLE:
                    continue
                if relative:
                    base_phys = float(recent[var].iloc[-1])
                    target_phys = base_phys * (1.0 + val)
                else:
                    target_phys = float(val)
                if var in VARIABLE_BOUNDS:
                    lo, hi = VARIABLE_BOUNDS[var]
                    target_phys = float(np.clip(target_phys, lo, hi))
                do_z[var] = float(self.to_z(var, target_phys))

            w_vp_lp = 0.48 if in_drift else 0.72
            w_fr_mls = 0.74 if in_drift else 0.45
            w_hum_mls = 0.58 if in_drift else 0.0

            # Hold current operating regime for exogenous & non-intervened setpoints
            ex_anchor = {ex: float(np.mean(z_mc[ex][0, : self.max_lag])) for ex in EXOGENOUS_VARIABLES}
            act_anchor = {act: float(np.mean(z_mc[act][0, : self.max_lag])) for act in ACTIONABLE_VARIABLES}

            p_final = np.zeros(n_mc, dtype=np.float64)
            for t in range(self.max_lag, total_steps):
                # Exogenous variables hold near current regime + mild drift noise unless intervened
                for ex in EXOGENOUS_VARIABLES:
                    if ex in do_z:
                        z_mc[ex][:, t] = do_z[ex]
                    else:
                        z_mc[ex][:, t] = (
                            ex_anchor[ex]
                            + 0.85 * (z_mc[ex][:, t - 1] - ex_anchor[ex])
                            + rng.normal(0.0, 0.12, size=n_mc)
                        )

                # Actionable variables hold at current setpoint unless intervened (cut incoming edges)
                for act in ACTIONABLE_VARIABLES:
                    if act in do_z:
                        z_mc[act][:, t] = do_z[act]
                    else:
                        z_mc[act][:, t] = (
                            act_anchor[act]
                            + 0.85 * (z_mc[act][:, t - 1] - act_anchor[act])
                            + rng.normal(0.0, 0.08, size=n_mc)
                        )

                # Mediators (cut incoming if intervened directly)
                if "lubrication_pressure" in do_z:
                    z_mc["lubrication_pressure"][:, t] = do_z["lubrication_pressure"]
                else:
                    z_mc["lubrication_pressure"][:, t] = (
                        0.32 * z_mc["lubrication_pressure"][:, t - 1]
                        + w_vp_lp * z_mc["valve_pressure"][:, t - 1]
                        + rng.normal(0.0, 0.28, size=n_mc)
                    )

                if "bearing_temp" in do_z:
                    z_mc["bearing_temp"][:, t] = do_z["bearing_temp"]
                else:
                    z_mc["bearing_temp"][:, t] = (
                        0.30 * z_mc["bearing_temp"][:, t - 1]
                        - 0.85 * z_mc["coolant_flow"][:, t - 2]
                        + 0.68 * z_mc["ambient_temp"][:, t - 2]
                        - 0.42 * z_mc["lubrication_pressure"][:, t - 2]
                        + 0.32 * z_mc["motor_speed"][:, t - 1]
                        + rng.normal(0.0, 0.26, size=n_mc)
                    )

                if "motor_load_stress" in do_z:
                    z_mc["motor_load_stress"][:, t] = do_z["motor_load_stress"]
                else:
                    z_mc["motor_load_stress"][:, t] = (
                        0.28 * z_mc["motor_load_stress"][:, t - 1]
                        + 0.68 * z_mc["bearing_temp"][:, t - 1]
                        + 0.38 * z_mc["motor_speed"][:, t - 1]
                        + w_fr_mls * z_mc["feed_rate"][:, t - 3]
                        - 0.38 * z_mc["material_batch_quality"][:, t - 4]
                        + w_hum_mls * z_mc["humidity"][:, t - 2]
                        + rng.normal(0.0, 0.26, size=n_mc)
                    )

                # Sensors
                if "vibration_sensor" in do_z:
                    z_mc["vibration_sensor"][:, t] = do_z["vibration_sensor"]
                else:
                    z_mc["vibration_sensor"][:, t] = (
                        0.22 * z_mc["vibration_sensor"][:, t - 1]
                        + 0.92 * z_mc["ambient_temp"][:, t - 1]
                        + 0.35 * z_mc["humidity"][:, t - 2]
                        + rng.normal(0.0, 0.16, size=n_mc)
                    )

                if "power_draw_sensor" in do_z:
                    z_mc["power_draw_sensor"][:, t] = do_z["power_draw_sensor"]
                else:
                    z_mc["power_draw_sensor"][:, t] = (
                        0.22 * z_mc["power_draw_sensor"][:, t - 1]
                        + 0.78 * z_mc["motor_load_stress"][:, t - 1]
                        + 0.45 * z_mc["ambient_temp"][:, t - 1]
                        + rng.normal(0.0, 0.22, size=n_mc)
                    )

                if "acoustic_emission_sensor" in do_z:
                    z_mc["acoustic_emission_sensor"][:, t] = do_z["acoustic_emission_sensor"]
                else:
                    z_mc["acoustic_emission_sensor"][:, t] = (
                        0.22 * z_mc["acoustic_emission_sensor"][:, t - 1]
                        + 0.62 * z_mc["bearing_temp"][:, t - 1]
                        - 0.35 * z_mc["material_batch_quality"][:, t - 2]
                        - 0.32 * z_mc["lubrication_pressure"][:, t - 1]
                        + rng.normal(0.0, 0.22, size=n_mc)
                    )

                logit_p = (
                    -2.65
                    + 1.30 * z_mc["motor_load_stress"][:, t - 1]
                    + 0.95 * z_mc["bearing_temp"][:, t - 1]
                    + rng.normal(0.0, 0.16, size=n_mc)
                )
                p_final = _sigmoid(logit_p)

            return p_final

        base_dist = _run_rollouts({})
        post_dist = _run_rollouts(interventions)
        base_prob = float(np.mean(base_dist))
        post_prob = float(np.mean(post_dist))
        return {
            "baseline_prob": base_prob,
            "post_prob": post_prob,
            "delta": post_prob - base_prob,
            "ci_low": float(np.percentile(post_dist, 5)),
            "ci_high": float(np.percentile(post_dist, 95)),
            "post_samples": post_dist,
        }


def merge_events_with_timeseries(
    ts_df: pd.DataFrame,
    events_df: pd.DataFrame,
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """Merge discrete timestamped operational events onto a 1-minute time series."""
    left = ts_df.copy()
    left[timestamp_col] = pd.to_datetime(left[timestamp_col])
    if events_df is None or events_df.empty:
        for ev in EVENT_VARIABLES:
            if ev not in left.columns:
                left[ev] = 0
        return left

    right = events_df.copy()
    right[timestamp_col] = pd.to_datetime(right[timestamp_col])
    right = right.groupby(timestamp_col, as_index=False).max(numeric_only=True)
    merged = pd.merge(left, right, on=timestamp_col, how="left")
    for ev in EVENT_VARIABLES:
        if ev in merged.columns:
            merged[ev] = merged[ev].fillna(0).astype(np.int64)
        else:
            merged[ev] = 0
    return merged


def generate(
    seed: int = 42,
    n: int = 22000,
    drift: bool = True,
    save_graph_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convenience function to generate the manufacturing dataset and ground truth."""
    sim = ManufacturingSimulator(seed=seed, drift=drift)
    return sim.generate(n=n, seed=seed, drift=drift, save_graph_path=save_graph_path)


def build_high_risk_state(
    df: pd.DataFrame,
    sim: Optional[ManufacturingSimulator] = None,
    min_prob: float = 0.78,
    max_lag: int = 4,
) -> pd.DataFrame:
    """Select or synthesize a realistic high-risk window (failure prob ~80-85%) for demo/testing."""
    simulator = sim or ManufacturingSimulator()
    score = (
        simulator.to_z("motor_load_stress", df["motor_load_stress"]) * 1.30
        + simulator.to_z("bearing_temp", df["bearing_temp"]) * 0.95
        - 2.65
    )
    probs = _sigmoid(score.to_numpy())
    # Prefer rows where recent window is consistently stressed around 80-86%
    candidates = np.where((probs >= min_prob) & (probs <= 0.90))[0]
    candidates = candidates[candidates >= max_lag + 5]
    if len(candidates) > 0:
        best_idx = int(candidates[np.argmin(np.abs(probs[candidates] - 0.83))])
        return df.iloc[best_idx - max_lag + 1 : best_idx + 1].copy()

    # Fallback: construct a stressed window from the tail
    window = df.tail(max_lag).copy()
    window["ambient_temp"] = 35.0
    window["coolant_flow"] = 43.0
    window["bearing_temp"] = 83.0
    window["motor_load_stress"] = 78.0
    window["vibration_sensor"] = 6.4
    return window


def load_csv_dataset(
    source: Union[str, Path, Any],
    timestamp_col: Optional[str] = None,
    failure_col: str = "failure",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load and validate a user-uploaded CSV (timestamp + numeric columns + failure column)."""
    df = pd.read_csv(source)
    if df.empty:
        raise ValueError("Uploaded CSV is empty.")

    # Detect timestamp column
    if timestamp_col is None:
        for cand in ["timestamp", "time", "datetime", "date", "ts"]:
            if cand in df.columns:
                timestamp_col = cand
                break

    if timestamp_col and timestamp_col in df.columns:
        df["timestamp"] = pd.to_datetime(df[timestamp_col], errors="coerce")
        if timestamp_col != "timestamp":
            df = df.drop(columns=[timestamp_col])
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    else:
        df["timestamp"] = pd.date_range("2026-01-01", periods=len(df), freq="1min")

    if failure_col not in df.columns:
        # Fallback to last binary-like column or raise clear error
        raise ValueError(f"Failure column '{failure_col}' not found in CSV columns: {list(df.columns)}")

    if failure_col != "failure":
        df["failure"] = df[failure_col]
        df = df.drop(columns=[failure_col])

    # Coerce numeric columns and impute missing values cleanly
    numeric_cols = [c for c in df.columns if c != "timestamp"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[numeric_cols] = df[numeric_cols].ffill().bfill().fillna(0.0)
    df["failure"] = (df["failure"] > 0.5).astype(np.int64)

    feature_cols = [c for c in numeric_cols if c != "failure" and c not in EVENT_VARIABLES]
    metadata = {
        "variables": feature_cols + ["failure"],
        "actionable_variables": [c for c in ACTIONABLE_VARIABLES if c in feature_cols] or feature_cols[: min(4, len(feature_cols))],
        "target": "failure",
        "true_failure_rate": float(df["failure"].mean()),
        "custom_csv": True,
    }
    return df, metadata
