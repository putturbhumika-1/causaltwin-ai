"""Dynamic Causal Graph tracker, drift detector, and interactive visualizer.

Runs sliding-window causal discovery, tracks edge stability across windows,
flags structural regime shifts with timestamps, supports incremental streaming
batch ingestion, and renders dark-themed interactive directed graphs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.discovery import DiscoveryResult, discover_causal_graph
from data.simulator import (
    ACTIONABLE_VARIABLES,
    EXOGENOUS_VARIABLES,
    SENSOR_VARIABLES,
    STATE_VARIABLES,
    TARGET_VARIABLE,
)


@dataclass
class WindowSnapshot:
    """Causal graph snapshot for a single sliding window."""

    window_idx: int
    start_idx: int
    end_idx: int
    start_time: str
    end_time: str
    discovery: DiscoveryResult
    new_edges: List[Tuple[str, str]] = field(default_factory=list)
    removed_edges: List[Tuple[str, str]] = field(default_factory=list)
    strength_shifts: List[Dict[str, Any]] = field(default_factory=list)
    drift_detected: bool = False
    drift_score: float = 0.0
    drift_reason: str = ""


class DynamicCausalGraph:
    """Maintains sliding-window causal graphs, edge stability, and drift alerts."""

    def __init__(
        self,
        window_size: int = 2500,
        step_size: int = 1000,
        max_lag: int = 4,
        variables: Optional[List[str]] = None,
        actionable_vars: Optional[List[str]] = None,
        sensor_vars: Optional[List[str]] = None,
        exogenous_vars: Optional[List[str]] = None,
        target_col: str = TARGET_VARIABLE,
        drift_threshold: float = 0.22,
    ) -> None:
        self.window_size = window_size
        self.step_size = step_size
        self.max_lag = max_lag
        self.variables = variables
        self.actionable_vars = actionable_vars
        self.sensor_vars = sensor_vars
        self.exogenous_vars = exogenous_vars
        self.target_col = target_col
        self.drift_threshold = drift_threshold

        self.snapshots: List[WindowSnapshot] = []
        self.buffer_df: Optional[pd.DataFrame] = None
        self._last_end_idx: int = 0

    def _discover_window(self, win_df: pd.DataFrame) -> DiscoveryResult:
        return discover_causal_graph(
            win_df,
            variables=self.variables,
            max_lag=self.max_lag,
            alpha_pcmci=0.015,
            alpha_granger=0.015,
            min_strength=0.12,
            target_col=self.target_col,
            actionable_vars=self.actionable_vars,
            sensor_vars=self.sensor_vars,
            exogenous_vars=self.exogenous_vars,
        )

    def _create_snapshot(
        self,
        win_df: pd.DataFrame,
        window_idx: int,
        start_idx: int,
        end_idx: int,
    ) -> WindowSnapshot:
        disc = self._discover_window(win_df)
        start_t = str(win_df["timestamp"].iloc[0]) if "timestamp" in win_df.columns else str(start_idx)
        end_t = str(win_df["timestamp"].iloc[-1]) if "timestamp" in win_df.columns else str(end_idx)

        curr_map = {(e["source"], e["target"]): e for e in disc.summary_edges}
        new_edges: List[Tuple[str, str]] = []
        removed_edges: List[Tuple[str, str]] = []
        strength_shifts: List[Dict[str, Any]] = []
        drift_score = 0.0
        drift_detected = False
        drift_reason = ""

        if self.snapshots:
            prev = self.snapshots[-1]
            prev_map = {(e["source"], e["target"]): e for e in prev.discovery.summary_edges}
            curr_keys = set(curr_map.keys())
            prev_keys = set(prev_map.keys())

            new_edges = sorted(list(curr_keys - prev_keys))
            removed_edges = sorted(list(prev_keys - curr_keys))

            for pair in curr_keys & prev_keys:
                s_curr = float(curr_map[pair]["strength"])
                s_prev = float(prev_map[pair]["strength"])
                diff = abs(s_curr - s_prev)
                if diff >= 0.22:
                    strength_shifts.append(
                        {
                            "source": pair[0],
                            "target": pair[1],
                            "prev_weight": round(s_prev, 3),
                            "curr_weight": round(s_curr, 3),
                            "delta": round(s_curr - s_prev, 3),
                        }
                    )

            union_n = max(len(curr_keys | prev_keys), 1)
            jaccard_dist = len(curr_keys ^ prev_keys) / union_n
            shift_penalty = min(0.5, 0.12 * len(strength_shifts))
            drift_score = round(float(jaccard_dist + shift_penalty), 4)

            if drift_score >= self.drift_threshold or len(new_edges) >= 2 or len(strength_shifts) >= 2:
                drift_detected = True
                reasons = []
                if new_edges:
                    reasons.append(f"+{len(new_edges)} new edge(s): {', '.join(f'{s}→{t}' for s, t in new_edges[:3])}")
                if removed_edges:
                    reasons.append(f"-{len(removed_edges)} removed edge(s)")
                if strength_shifts:
                    top_s = strength_shifts[0]
                    reasons.append(
                        f"weight shift on {top_s['source']}→{top_s['target']} ({top_s['prev_weight']} → {top_s['curr_weight']})"
                    )
                drift_reason = "; ".join(reasons)

        snap = WindowSnapshot(
            window_idx=window_idx,
            start_idx=start_idx,
            end_idx=end_idx,
            start_time=start_t,
            end_time=end_t,
            discovery=disc,
            new_edges=new_edges,
            removed_edges=removed_edges,
            strength_shifts=strength_shifts,
            drift_detected=drift_detected,
            drift_score=drift_score,
            drift_reason=drift_reason,
        )
        return snap

    def fit(self, df: pd.DataFrame) -> "DynamicCausalGraph":
        """Estimate sliding-window graphs across the full historical DataFrame."""
        self.snapshots = []
        self.buffer_df = df.reset_index(drop=True).copy()
        n = len(self.buffer_df)

        if n <= self.window_size:
            snap = self._create_snapshot(self.buffer_df, 0, 0, n)
            self.snapshots.append(snap)
            self._last_end_idx = n
            return self

        w_idx = 0
        start = 0
        while start + self.window_size <= n:
            end = start + self.window_size
            win_df = self.buffer_df.iloc[start:end]
            snap = self._create_snapshot(win_df, w_idx, start, end)
            self.snapshots.append(snap)
            self._last_end_idx = end
            w_idx += 1
            start += self.step_size

        # Ensure the very tail is covered if missed by > 25% of step
        if self._last_end_idx < n and (n - self._last_end_idx) >= max(200, self.step_size // 4):
            start = max(0, n - self.window_size)
            win_df = self.buffer_df.iloc[start:n]
            snap = self._create_snapshot(win_df, w_idx, start, n)
            self.snapshots.append(snap)
            self._last_end_idx = n

        return self

    def ingest_batch(self, batch_df: pd.DataFrame) -> Optional[WindowSnapshot]:
        """Streaming mode: append a new data batch and incrementally update graph if ready."""
        if self.buffer_df is None:
            self.buffer_df = batch_df.reset_index(drop=True).copy()
        else:
            self.buffer_df = pd.concat([self.buffer_df, batch_df], ignore_index=True)

        n = len(self.buffer_df)
        if n < max(400, self.max_lag + 30):
            return None

        if not self.snapshots or (n - self._last_end_idx) >= min(self.step_size, max(250, len(batch_df))):
            start = max(0, n - self.window_size)
            win_df = self.buffer_df.iloc[start:n]
            snap = self._create_snapshot(win_df, len(self.snapshots), start, n)
            self.snapshots.append(snap)
            self._last_end_idx = n
            return snap
        return None

    def edge_stability_table(self) -> pd.DataFrame:
        """Compute stability (presence fraction) and mean strength for every observed edge."""
        if not self.snapshots:
            return pd.DataFrame(
                columns=["source", "target", "stability", "mean_strength", "mean_weight", "appearances", "total_windows"]
            )

        total = len(self.snapshots)
        records: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for snap in self.snapshots:
            for e in snap.discovery.summary_edges:
                pair = (e["source"], e["target"])
                records.setdefault(pair, []).append(e)

        rows = []
        for (src, tgt), entries in records.items():
            rows.append(
                {
                    "source": src,
                    "target": tgt,
                    "stability": round(len(entries) / total, 4),
                    "mean_strength": round(float(np.mean([x["strength"] for x in entries])), 4),
                    "mean_weight": round(float(np.mean([x["weight"] for x in entries])), 4),
                    "dominant_lag": int(pd.Series([x["lag"] for x in entries]).mode().iloc[0]),
                    "appearances": len(entries),
                    "total_windows": total,
                }
            )
        df_stab = pd.DataFrame(rows)
        if not df_stab.empty:
            df_stab = df_stab.sort_values(["stability", "mean_strength"], ascending=False).reset_index(drop=True)
        return df_stab

    def edge_stability_matrix(self) -> pd.DataFrame:
        """Return an edges x windows matrix of edge strengths for heatmap visualization."""
        if not self.snapshots:
            return pd.DataFrame()
        all_pairs: Set[Tuple[str, str]] = set()
        for snap in self.snapshots:
            for e in snap.discovery.summary_edges:
                all_pairs.add((e["source"], e["target"]))
        sorted_pairs = sorted(all_pairs)
        data: Dict[str, List[float]] = {}
        for snap in self.snapshots:
            label = f"W{snap.window_idx}"
            lookup = {(e["source"], e["target"]): e["strength"] for e in snap.discovery.summary_edges}
            data[label] = [float(lookup.get(p, 0.0)) for p in sorted_pairs]
        index = [f"{s} → {t}" for s, t in sorted_pairs]
        return pd.DataFrame(data, index=index)

    def drift_events(self) -> List[Dict[str, Any]]:
        """Return all windows flagged with structural drift."""
        return [
            {
                "window_idx": s.window_idx,
                "timestamp": s.end_time,
                "row_range": f"{s.start_idx}–{s.end_idx}",
                "drift_score": s.drift_score,
                "new_edges": [f"{a}→{b}" for a, b in s.new_edges],
                "removed_edges": [f"{a}→{b}" for a, b in s.removed_edges],
                "strength_shifts": s.strength_shifts,
                "reason": s.drift_reason,
            }
            for s in self.snapshots
            if s.drift_detected
        ]


def _compute_layered_layout(variables: List[str], graph: nx.DiGraph) -> Dict[str, Tuple[float, float]]:
    """Assign clean deterministic left-to-right causal layer coordinates."""
    layer_groups = [
        [v for v in EXOGENOUS_VARIABLES if v in variables],
        [v for v in ACTIONABLE_VARIABLES if v in variables],
        [v for v in STATE_VARIABLES if v in variables],
        [v for v in SENSOR_VARIABLES if v in variables],
        [TARGET_VARIABLE] if TARGET_VARIABLE in variables else [],
    ]
    assigned = {v for grp in layer_groups for v in grp}
    remaining = [v for v in variables if v not in assigned]
    if remaining:
        layer_groups.insert(2, remaining)
    layer_groups = [grp for grp in layer_groups if grp]

    pos: Dict[str, Tuple[float, float]] = {}
    if len(layer_groups) >= 2 and len(variables) > 5:
        x_positions = np.linspace(0.0, 1.0, len(layer_groups))
        for x, grp in zip(x_positions, layer_groups):
            y_positions = np.linspace(0.85, 0.15, len(grp)) if len(grp) > 1 else [0.5]
            for y, node in zip(y_positions, grp):
                pos[node] = (float(x), float(y))
    else:
        spring = nx.spring_layout(graph, seed=42)
        pos = {k: (float(v[0]), float(v[1])) for k, v in spring.items()}
    return pos


def build_plotly_causal_graph(
    discovery: DiscoveryResult,
    stability_map: Optional[Dict[Tuple[str, str], float]] = None,
    highlight_new_edges: Optional[Set[Tuple[str, str]]] = None,
    highlight_path: Optional[List[str]] = None,
    title: str = "Discovered Time-Lagged Causal Graph",
) -> go.Figure:
    """Create a dark-themed interactive Plotly directed causal graph."""
    G = discovery.graph
    pos = _compute_layered_layout(discovery.variables, G)
    stability_map = stability_map or {}
    highlight_new_edges = highlight_new_edges or set()
    path_pairs: Set[Tuple[str, str]] = set()
    if highlight_path and len(highlight_path) >= 2:
        path_pairs = {(highlight_path[i], highlight_path[i + 1]) for i in range(len(highlight_path) - 1)}

    fig = go.Figure()

    # Draw edges with annotations for crisp directional arrowheads
    annotations = []
    for edge in discovery.summary_edges:
        src, tgt = edge["source"], edge["target"]
        if src not in pos or tgt not in pos:
            continue
        x0, y0 = pos[src]
        x1, y1 = pos[tgt]
        stab = stability_map.get((src, tgt), 1.0)
        is_new = (src, tgt) in highlight_new_edges
        is_path = (src, tgt) in path_pairs

        if is_new:
            color = "#f59e0b"  # Amber highlight for newly emerged drift edges
            width = 3.6
        elif is_path:
            color = "#22d3ee"  # Cyan highlight for causal intervention path
            width = 4.0
        elif stab >= 0.75:
            color = "rgba(56, 189, 248, 0.78)"
            width = 1.5 + 3.5 * min(edge["strength"], 1.0)
        elif stab >= 0.4:
            color = "rgba(167, 139, 250, 0.72)"
            width = 1.3 + 2.8 * min(edge["strength"], 1.0)
        else:
            color = "rgba(244, 114, 182, 0.65)"
            width = 1.2 + 2.0 * min(edge["strength"], 1.0)

        # Midpoint label/hover marker
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        sign = "+" if edge["weight"] >= 0 else "−"
        hover = (
            f"<b>{src} → {tgt}</b> (lag {edge['lag']}m)<br>"
            f"Weight: {edge['weight']:+.3f} | Strength: {edge['strength']:.3f}<br>"
            f"Stability: {stab*100:.0f}% | Agreement: {edge['agreement']*100:.0f}%"
            + ("<br><b>⚡ NEW IN THIS WINDOW</b>" if is_new else "")
        )

        fig.add_trace(
            go.Scatter(
                x=[x0, mx, x1],
                y=[y0, my, y1],
                mode="lines+markers",
                line=dict(color=color, width=width),
                marker=dict(size=[0, 9, 0], color=color, opacity=0.85),
                hoverinfo="text",
                hovertext=[hover, hover, hover],
                showlegend=False,
            )
        )

        # Shorten arrow tip slightly so it lands on node border
        dx, dy = x1 - x0, y1 - y0
        dist = max(np.hypot(dx, dy), 1e-6)
        shrink = 0.045 / dist
        ax_x = x0 + dx * 0.25
        ax_y = y0 + dy * 0.25
        tip_x = x1 - dx * shrink
        tip_y = y1 - dy * shrink
        annotations.append(
            dict(
                x=tip_x,
                y=tip_y,
                ax=ax_x,
                ay=ax_y,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.1,
                arrowwidth=max(1.5, width * 0.65),
                arrowcolor=color,
                opacity=0.95,
            )
        )
        # Lag badge near midpoint
        annotations.append(
            dict(
                x=mx,
                y=my + 0.022,
                text=f"{sign}L{edge['lag']}",
                showarrow=False,
                font=dict(size=9, color="#cbd5e1"),
                bgcolor="rgba(15, 23, 42, 0.72)",
            )
        )

    # Role colors & legend groups
    role_groups = [
        ("Actionable Control", ACTIONABLE_VARIABLES, "#10b981"),
        ("Exogenous / Env", EXOGENOUS_VARIABLES, "#64748b"),
        ("Physical Mediator", STATE_VARIABLES, "#3b82f6"),
        ("Sensor (Non-Causal)", SENSOR_VARIABLES, "#f43f5e"),
        ("Failure Target", [TARGET_VARIABLE], "#ef4444"),
    ]
    placed: Set[str] = set()
    for role_name, members, color in role_groups:
        nodes = [v for v in members if v in pos]
        if not nodes:
            continue
        placed.update(nodes)
        fig.add_trace(
            go.Scatter(
                x=[pos[v][0] for v in nodes],
                y=[pos[v][1] for v in nodes],
                mode="markers+text",
                name=role_name,
                text=[v.replace("_", "<br>") for v in nodes],
                textposition="bottom center",
                textfont=dict(size=10, color="#e2e8f0"),
                marker=dict(
                    size=26 if TARGET_VARIABLE in nodes else 20,
                    color=color,
                    line=dict(width=2, color="#0f172a"),
                    symbol="diamond" if TARGET_VARIABLE in nodes else "circle",
                ),
                hovertext=[f"{v} ({role_name})" for v in nodes],
                hoverinfo="text",
            )
        )

    other_nodes = [v for v in discovery.variables if v in pos and v not in placed]
    if other_nodes:
        fig.add_trace(
            go.Scatter(
                x=[pos[v][0] for v in other_nodes],
                y=[pos[v][1] for v in other_nodes],
                mode="markers+text",
                name="Other Variable",
                text=other_nodes,
                textposition="bottom center",
                textfont=dict(size=10, color="#e2e8f0"),
                marker=dict(size=18, color="#94a3b8", line=dict(width=2, color="#0f172a")),
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(color="#f8fafc", size=15)),
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        annotations=annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.12, 1.12]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.02, 1.02]),
        margin=dict(l=20, r=20, t=50, b=30),
        height=520,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color="#cbd5e1"),
        ),
    )
    return fig
