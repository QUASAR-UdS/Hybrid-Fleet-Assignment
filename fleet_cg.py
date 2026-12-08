"""Fleet assignment: instances, QUBO analysis, exact compact ILP (HiGHS) and
hybrid column generation (CG).

Follows Perron, Bérubé-Lauzière & Drouin-Touchette, PRA 113, 022617 (2026),
with the N_v^min / N_v^max availability constraints dropped.

Conventions
-----------
* Tours  k ∈ K = {0, ..., |K|-1}, tour cost  c_k   (C_k^(T) in the paper).
* Classes v ∈ V = {0, ..., |V|-1}, vehicle cost c_v (C_v^(v) in the paper).
* V_k ⊆ V is the set of vehicle classes compatible with tour k.
* Conflict graph G = (K, E), three kinds of instances:
  - "king": every tour sits on a grid cell and two tours conflict when their cells
    touch (incl. diagonally): an induced King's subgraph, hence a unit-disk graph
    that maps 1:1 onto an atom array ("native").
  - "king+long": the same plus a few long-range conflicts (e.g. a shared crew):
    no longer unit-disk ("non-native").
  - "interval": tours are time windows and conflict when they overlap: an interval
    graph; long tours create stars that a unit-disk graph cannot contain ("non-native").
* A column λ = (v, I) is one vehicle of class v serving the independent set I.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import highspy
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

CLASS_COLORS = ["#2a78d6", "#e8a33d", "#3aa676", "#c4467a", "#7d5bc6"]
VEHICLE_CMAP = plt.get_cmap("tab10")


# ---------------------------------------------------------------------------
# 1. Instances
# ---------------------------------------------------------------------------


@dataclass
class FleetInstance:
    """A fleet-assignment instance."""

    name: str
    seed: int
    grid: tuple[int, int]  # plotting frame: (n_cols, n_rows) of the lattice, or (horizon, lanes)
    pos: dict[int, tuple[float, float]]  # tour -> grid cell (x, y) / (mid-time, lane)
    compat: dict[int, frozenset[int]]  # tour -> compatible classes V_k
    tour_cost: dict[int, float]  # c_k
    vehicle_cost: dict[int, float]  # c_v
    G: nx.Graph = field(repr=False)
    kind: str = "king"  # "king" | "king+long" | "interval"
    windows: dict[int, tuple[float, float]] | None = None  # interval instances: (start, end)

    @property
    def native(self) -> bool:
        """True if every G_v maps exactly onto an atom array (unit-disk on the lattice)."""
        return self.kind == "king"

    @property
    def tours(self) -> list[int]:
        return sorted(self.pos)

    @property
    def classes(self) -> list[int]:
        return sorted(self.vehicle_cost)

    def K_v(self, v: int) -> list[int]:
        """Tours compatible with class v (K_v in the paper)."""
        return [k for k in self.tours if v in self.compat[k]]

    def G_v(self, v: int) -> nx.Graph:
        """Conflict subgraph G_v induced by K_v (still a King's subgraph if native)."""
        return self.G.subgraph(self.K_v(v)).copy()

    def summary(self) -> str:
        kv = {v: len(self.K_v(v)) for v in self.classes}
        return (
            f"{self.name}: |K|={len(self.tours)} tours, |E|={self.G.number_of_edges()} conflicts, "
            f"|V|={len(self.classes)} classes, |K_v|={kv}, kind={self.kind}"
        )


def king_graph(cells: dict[int, tuple[int, int]]) -> nx.Graph:
    """Induced King's subgraph: edge iff Chebyshev distance between cells is 1."""
    G = nx.Graph()
    for k, p in cells.items():
        G.add_node(k, pos=p)
    for a, b in itertools.combinations(cells, 2):
        (xa, ya), (xb, yb) = cells[a], cells[b]
        if max(abs(xa - xb), abs(ya - yb)) == 1:
            G.add_edge(a, b)
    return G


def _draw_compat_and_costs(rng, tours, n_classes, classes_per_tour, max_tours_per_class, tour_cost, vehicle_cost):
    """Class compatibilities (re-drawn until 2 ≤ |K_v| ≤ max) and costs."""
    for _ in range(10_000):
        compat = {
            k: frozenset(rng.choice(n_classes, size=int(rng.choice(classes_per_tour)), replace=False).tolist())
            for k in tours
        }
        sizes = [sum(v in c for c in compat.values()) for v in range(n_classes)]
        if min(sizes) >= 2 and max(sizes) <= max_tours_per_class:
            break
    else:  # pragma: no cover
        raise RuntimeError("Could not draw compatibilities with these parameters.")
    ck = {k: float(max(1, round(rng.normal(*tour_cost)))) for k in tours}
    cv = {v: float(max(1, round(rng.normal(*vehicle_cost)))) for v in range(n_classes)}
    return compat, ck, cv


def make_instance(
    name: str,
    grid: tuple[int, int],
    n_tours: int,
    n_classes: int,
    seed: int,
    classes_per_tour: Sequence[int] = (1, 2, 2),
    max_tours_per_class: int = 12,
    long_range_conflicts: int = 0,
    tour_cost: tuple[float, float] = (10.0, 5.0),
    vehicle_cost: tuple[float, float] = (50.0, 10.0),
) -> FleetInstance:
    """Random King's-lattice instance with a fixed seed.

    * ``n_tours`` cells are drawn from a ``grid`` King's lattice (connected subgraph).
    * Each tour gets |V_k| classes, drawn uniformly from ``classes_per_tour``.
    * Costs: c_k ~ N(10, 5) and c_v ~ N(50, 10), rounded and clipped to ≥ 1
      (same distributions as Sec. V A of the paper).
    * Re-draws until every class has between 2 and ``max_tours_per_class`` tours, so
      that each pricing graph G_v fits on ≤ 12 atoms.
    * ``long_range_conflicts`` > 0 adds that many conflicts between tours that are
      ≥ 2 cells apart: the graph is then no longer native ("king+long").
    """
    rng = np.random.default_rng(seed)
    nx_, ny_ = grid
    cells_all = [(x, y) for y in range(ny_) for x in range(nx_)]
    while True:
        idx = rng.choice(len(cells_all), size=n_tours, replace=False)
        cells = {k: cells_all[i] for k, i in enumerate(sorted(idx))}
        G = king_graph(cells)
        if nx.is_connected(G):
            break
    compat, ck, cv = _draw_compat_and_costs(rng, list(cells), n_classes, classes_per_tour, max_tours_per_class, tour_cost, vehicle_cost)
    kind = "king"
    if long_range_conflicts:
        far = [(a, b) for a, b in itertools.combinations(cells, 2)
               if max(abs(cells[a][0] - cells[b][0]), abs(cells[a][1] - cells[b][1])) >= 2 and compat[a] & compat[b]]
        for i in rng.choice(len(far), size=long_range_conflicts, replace=False):
            G.add_edge(*far[i], long_range=True)
        kind = "king+long"
    return FleetInstance(name, seed, grid, cells, compat, ck, cv, G, kind=kind)


def make_interval_instance(
    name: str,
    n_tours: int,
    n_classes: int,
    seed: int,
    horizon: float = 12.0,
    durations: tuple[float, float] = (1.0, 2.5),
    n_long: int = 2,
    long_duration: tuple[float, float] = (5.0, 7.0),
    classes_per_tour: Sequence[int] = (1, 2, 2),
    max_tours_per_class: int = 12,
    tour_cost: tuple[float, float] = (10.0, 5.0),
    vehicle_cost: tuple[float, float] = (50.0, 10.0),
) -> FleetInstance:
    """Tours are time windows on [0, horizon] hours; two tours conflict iff they overlap.

    ``n_long`` tours are long (``long_duration``) and overlap many short tours that do
    not overlap each other. The graph has no natural atom layout: atom positions must
    be found by an embedding algorithm (BLADE), which may only approximate it.
    """
    rng = np.random.default_rng(seed)
    while True:
        dur = np.concatenate([rng.uniform(*durations, n_tours - n_long), rng.uniform(*long_duration, n_long)])
        start = rng.uniform(0, horizon - dur)
        order = np.argsort(start)
        win = {k: (float(start[i]), float(start[i] + dur[i])) for k, i in enumerate(order)}
        G = nx.Graph()
        G.add_nodes_from(win)
        G.add_edges_from((a, b) for a, b in itertools.combinations(win, 2)
                         if win[a][0] < win[b][1] and win[b][0] < win[a][1])
        if nx.is_connected(G):
            break
    lane_end: list[float] = []  # first-fit lane assignment, for drawing only
    pos = {}
    for k in sorted(win, key=lambda k: win[k][0]):
        lane = next((i for i, end in enumerate(lane_end) if end <= win[k][0]), len(lane_end))
        if lane == len(lane_end):
            lane_end.append(win[k][1])
        else:
            lane_end[lane] = win[k][1]
        pos[k] = ((win[k][0] + win[k][1]) / 2, float(lane))
    for k in G:
        G.nodes[k]["pos"] = pos[k]
    compat, ck, cv = _draw_compat_and_costs(rng, list(win), n_classes, classes_per_tour, max_tours_per_class, tour_cost, vehicle_cost)
    return FleetInstance(name, seed, (int(horizon), len(lane_end)), pos, compat, ck, cv, G, kind="interval", windows=win)


def default_instances() -> list[FleetInstance]:
    """The instances used in the tutorial (fixed seeds): four native, two non-native."""
    return [
        make_instance("toy", grid=(3, 3), n_tours=7, n_classes=2, seed=7),
        make_instance("small", grid=(4, 4), n_tours=12, n_classes=2, seed=11, classes_per_tour=(1, 1, 2)),
        make_instance("medium", grid=(5, 4), n_tours=16, n_classes=3, seed=3),
        make_instance("large", grid=(5, 5), n_tours=20, n_classes=3, seed=5, classes_per_tour=(1, 2)),
        make_instance("long-range", grid=(4, 4), n_tours=13, n_classes=2, seed=21, long_range_conflicts=5),
        make_interval_instance("time-windows", n_tours=15, n_classes=2, seed=4),
    ]


# ---------------------------------------------------------------------------
# 2. Visualisation
# ---------------------------------------------------------------------------


def plot_instance(
    inst: FleetInstance,
    ax: plt.Axes | None = None,
    solution: Sequence["Column"] | None = None,
    title: str | None = None,
) -> plt.Axes:
    """Draw an instance.

    Lattice instances: the conflict graph on its King's lattice; long-range conflicts
    are dashed red. Interval instances: a Gantt chart (overlap = conflict).
    Without ``solution``: nodes/bars show the compatible classes and tour costs.
    With ``solution``: colour = vehicle, label = vehicle / class.
    """
    if inst.kind == "interval":
        return _plot_interval_instance(inst, ax, solution, title)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 4.2))
    nx_, ny_ = inst.grid
    for x in range(nx_):
        for y in range(ny_):
            ax.plot(x, y, "o", color="#dddddd", ms=4, zorder=0)
    for a, b, d in inst.G.edges(data=True):
        (xa, ya), (xb, yb) = inst.pos[a], inst.pos[b]
        if d.get("long_range"):
            ax.annotate("", xy=(xb, yb), xytext=(xa, ya), zorder=1,
                        arrowprops=dict(arrowstyle="-", color="#c4467a", lw=1.4, ls="--", connectionstyle="arc3,rad=0.25"))
        else:
            ax.plot([xa, xb], [ya, yb], color="#888888", lw=1.2, zorder=1)

    assignment = _assignment(solution)
    r = 0.28
    for k, (x, y) in inst.pos.items():
        if solution is None:
            cls = sorted(inst.compat[k])
            for j, v in enumerate(cls):
                th1, th2 = 360 * j / len(cls) + 90, 360 * (j + 1) / len(cls) + 90
                ax.add_patch(plt.matplotlib.patches.Wedge((x, y), r, th1, th2, color=CLASS_COLORS[v], zorder=2))
            ax.text(x, y, str(k), ha="center", va="center", fontsize=9, color="white", weight="bold", zorder=3)
            ax.text(x, y - r - 0.08, f"c={inst.tour_cost[k]:.0f}", ha="center", va="top", fontsize=7, zorder=3)
        else:
            i, v = assignment.get(k, (None, None))
            color = VEHICLE_CMAP(i % 10) if i is not None else "white"
            ax.add_patch(plt.Circle((x, y), r, color=color, ec="black", lw=0.8, zorder=2))
            ax.text(x, y, str(k), ha="center", va="center", fontsize=9, zorder=3)
            if v is not None:
                ax.text(x, y - r - 0.08, f"veh {i} / cls {v}", ha="center", va="top", fontsize=6, zorder=3)
    if solution is None:
        _class_legend(inst, ax)
    ax.set_xlim(-0.6, nx_ - 0.4)
    ax.set_ylim(-0.8, ny_ - 0.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or inst.name, fontsize=10)
    return ax


def _assignment(solution):
    out: dict[int, tuple[int, int]] = {}
    for i, col in enumerate(solution or []):
        for k in col.tours:
            out.setdefault(k, (i, col.vclass))
    return out


def _class_legend(inst, ax):
    handles = [plt.matplotlib.patches.Patch(color=CLASS_COLORS[v], label=f"class {v} (c_v={inst.vehicle_cost[v]:.0f})") for v in inst.classes]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=min(3, len(handles)), fontsize=7, frameon=False)


def _plot_interval_instance(inst, ax, solution, title):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    assignment = _assignment(solution)
    h = 0.7
    for k, (s0, s1) in inst.windows.items():
        lane = inst.pos[k][1]
        if solution is None:
            cls = sorted(inst.compat[k])
            for j, v in enumerate(cls):  # horizontal stripes, one per compatible class
                ax.add_patch(plt.Rectangle((s0, lane - h / 2 + j * h / len(cls)), s1 - s0, h / len(cls), color=CLASS_COLORS[v]))
            label = f"{k}  (c={inst.tour_cost[k]:.0f})"
        else:
            i, v = assignment.get(k, (None, None))
            ax.add_patch(plt.Rectangle((s0, lane - h / 2), s1 - s0, h, color=VEHICLE_CMAP(i % 10) if i is not None else "white", ec="black", lw=0.6))
            label = f"{k}:v{i}"
        ax.text((s0 + s1) / 2, lane, label, ha="center", va="center", fontsize=7, color="black" if solution is not None else "white", weight="bold")
    if solution is None:
        handles = [plt.matplotlib.patches.Patch(color=CLASS_COLORS[v], label=f"class {v} (c_v={inst.vehicle_cost[v]:.0f})") for v in inst.classes]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, frameon=False)
    ax.set_xlim(0, inst.grid[0])
    ax.set_ylim(-0.6, inst.grid[1] - 0.4)
    ax.set_yticks([])
    ax.set_xlabel("time [h]")
    ax.set_title(title or f"{inst.name} (overlap = conflict)", fontsize=10)
    return ax


# ---------------------------------------------------------------------------
# 3. Why not one big QUBO?
# ---------------------------------------------------------------------------


def fleet_qubo(inst: FleetInstance, penalty: float | None = None) -> tuple[dict[tuple[int, int], float], list[tuple]]:
    """Penalty QUBO of the compact model (one copy of the variables per potential vehicle).

    Variables (|C| = |K| potential vehicles):
        z[c, v] = 1 if vehicle c has class v,  z[c, ∅] = 1 if vehicle c has no class (unused),
        x[c, k] = 1 if vehicle c serves tour k.
    Objective  Σ c_v z[c,v] + Σ c_k x[c,k]  plus P · (...):
        (a) (1 - Σ_{v ∈ V ∪ {∅}} z[c,v])²            exactly one choice per vehicle
        (b) x[c,k] z[c,∅] + Σ_{v ∉ V_k} x[c,k] z[c,v]  no tour on an unused vehicle or with
                                                       an incompatible class
        (c) x[c,k] x[c,k'] for (k,k') ∈ E            no conflicting tours on a vehicle
        (d) (1 - Σ_c x[c,k])²                        each tour served exactly once
    Every penalty is P × (non-negative integer) and is 0 exactly on feasible assignments.
    As all costs are ≥ 0, any infeasible state has energy ≥ P. With P larger than the cost
    of some feasible plan (default: all-singleton plan + 1), the QUBO minimum is the optimum.

    Returns Q (upper-triangular dict, diagonal = linear terms; the constant
    P·(|C| + |K|) of (a) and (d) is omitted) and the variable labels.
    """
    C = range(len(inst.tours))
    NONE = "∅"
    choices = list(inst.classes) + [NONE]
    labels: list[tuple] = [("z", c, v) for c in C for v in choices] + [("x", c, k) for c in C for k in inst.tours]
    idx = {lab: i for i, lab in enumerate(labels)}
    if penalty is None:
        penalty = 1.0 + sum(inst.tour_cost[k] + min(inst.vehicle_cost[v] for v in inst.compat[k]) for k in inst.tours)
    P = penalty
    Q: dict[tuple[int, int], float] = {}

    def add(a, b, val):
        i, j = sorted((idx[a], idx[b]))
        Q[(i, j)] = Q.get((i, j), 0.0) + val

    for c in C:
        for v in inst.classes:
            add(("z", c, v), ("z", c, v), inst.vehicle_cost[v])  # objective
        for v in choices:  # (a): 1 - Σz + 2 Σ_{pairs} z z'   (z² = z)
            add(("z", c, v), ("z", c, v), -P)
        for v, w in itertools.combinations(choices, 2):
            add(("z", c, v), ("z", c, w), 2 * P)
        for k in inst.tours:
            add(("x", c, k), ("x", c, k), inst.tour_cost[k])  # objective
            add(("x", c, k), ("z", c, NONE), P)  # (b) unused vehicle
            for v in inst.classes:
                if v not in inst.compat[k]:
                    add(("x", c, k), ("z", c, v), P)  # (b) incompatible class
        for k, kk in inst.G.edges:
            add(("x", c, k), ("x", c, kk), P)  # (c)
    for k in inst.tours:  # (d): (1 - Σ x)^2 = 1 - Σ x + 2 Σ_{c<c'} x x'   (x² = x)
        for c in C:
            add(("x", c, k), ("x", c, k), -P)
        for c, cc in itertools.combinations(C, 2):
            add(("x", c, k), ("x", cc, k), 2 * P)
    return Q, labels


def fleet_qubo_naive(inst: FleetInstance, penalty: float | None = None) -> tuple[dict[tuple[int, int], float], list[tuple]]:
    """A tempting but WRONG penalty QUBO, kept only to illustrate the pitfall.

    It encodes "a served tour needs a compatible class" as P·x[c,k]·(1 − Σ_{v∈V_k} z[c,v])
    and "at most one class" as P·Σ_{v<v'} z[c,v] z[c,v']. The first term is only
    non-negative if the second one holds: a vehicle with two classes compatible with its
    n tours earns −n·P from it but pays only +P, so for n ≥ 2 the minimum is infeasible.
    """
    C = range(len(inst.tours))
    labels: list[tuple] = [("z", c, v) for c in C for v in inst.classes] + [("x", c, k) for c in C for k in inst.tours]
    idx = {lab: i for i, lab in enumerate(labels)}
    P = penalty if penalty is not None else 1.0 + sum(
        inst.tour_cost[k] + min(inst.vehicle_cost[v] for v in inst.compat[k]) for k in inst.tours)
    Q: dict[tuple[int, int], float] = {}

    def add(a, b, val):
        i, j = sorted((idx[a], idx[b]))
        Q[(i, j)] = Q.get((i, j), 0.0) + val

    for c in C:
        for v in inst.classes:
            add(("z", c, v), ("z", c, v), inst.vehicle_cost[v])
        for v, w in itertools.combinations(inst.classes, 2):
            add(("z", c, v), ("z", c, w), P)
        for k in inst.tours:
            add(("x", c, k), ("x", c, k), inst.tour_cost[k] + P)
            for v in inst.compat[k]:
                add(("x", c, k), ("z", c, v), -P)
        for k, kk in inst.G.edges:
            add(("x", c, k), ("x", c, kk), P)
    for k in inst.tours:
        for c in C:
            add(("x", c, k), ("x", c, k), -P)
        for c, cc in itertools.combinations(C, 2):
            add(("x", c, k), ("x", cc, k), 2 * P)
    return Q, labels


def qubo_pitfall_instance() -> FleetInstance:
    """3 tours, 2 classes, conflicts 0–2 and 1–2: the naive QUBO fails here."""
    cells = {0: (0, 0), 1: (2, 0), 2: (1, 1)}
    compat = {k: frozenset({0, 1}) for k in cells}
    return FleetInstance("pitfall", 0, (3, 2), cells, compat, {0: 8.0, 1: 12.0, 2: 10.0}, {0: 50.0, 1: 45.0}, king_graph(cells))


def qubo_offset(inst: FleetInstance, Q_penalty: float | None = None) -> float:
    """Constant dropped from ``fleet_qubo``: P·(|C| + |K|) (from penalties (a) and (d))."""
    if Q_penalty is None:
        Q_penalty = 1.0 + sum(inst.tour_cost[k] + min(inst.vehicle_cost[v] for v in inst.compat[k]) for k in inst.tours)
    return Q_penalty * 2 * len(inst.tours)


def qubo_brute_force(Q: dict[tuple[int, int], float], n: int) -> tuple[float, np.ndarray]:
    """Exact QUBO minimum by enumerating all 2^n states (vectorised; n ≲ 22)."""
    states = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.int8)
    energy = np.zeros(2**n)
    for (i, j), q in Q.items():
        energy += q * (states[:, i] if i == j else states[:, i] * states[:, j])
    best = int(np.argmin(energy))
    return float(energy[best]), states[best]


def decode_qubo(inst: FleetInstance, labels: list[tuple], x) -> tuple[bool, list["Column"], float]:
    """(feasible?, columns, cost) of a QUBO bitstring."""
    on = {lab for lab, b in zip(labels, x) if b}
    cols, ok = [], True
    for c in range(len(inst.tours)):
        cls = [v for (t, cc, v) in on if t == "z" and cc == c]
        tours = frozenset(k for (t, cc, k) in on if t == "x" and cc == c)
        if len(cls) != 1:
            ok = False
            continue
        v = cls[0]
        if v == "∅":
            ok &= not tours
            continue
        ok &= all(v in inst.compat[k] for k in tours) and is_independent(inst.G, tours)
        cols.append(Column(v, tours))
    served = [k for c in cols for k in c.tours]
    ok &= sorted(served) == inst.tours
    return ok, cols, sum(col.cost(inst) for col in cols)


def qubo_interaction_graph(Q: dict[tuple[int, int], float]) -> nx.Graph:
    """Graph whose edges are the non-zero off-diagonal QUBO couplings."""
    H = nx.Graph()
    n = 1 + max(max(i, j) for i, j in Q)
    H.add_nodes_from(range(n))
    H.add_edges_from((i, j) for (i, j), q in Q.items() if i != j and abs(q) > 0)
    return H


def qubo_report(inst: FleetInstance) -> dict:
    """Size statistics of the full-problem QUBO, next to the CG pricing problems."""
    Q, labels = fleet_qubo(inst)
    P = 1.0 + sum(inst.tour_cost[k] + min(inst.vehicle_cost[v] for v in inst.compat[k]) for k in inst.tours)
    H = qubo_interaction_graph(Q)
    n = H.number_of_nodes()
    return {
        "instance": inst.name,
        "qubits (QUBO)": n,
        "couplings": H.number_of_edges(),
        "density": round(nx.density(H), 3),
        "max degree": max(dict(H.degree).values()),
        "couplings P": sum(1 for (i, j), q in Q.items() if i != j and abs(q - P) < 1e-9),
        "couplings 2P": sum(1 for (i, j), q in Q.items() if i != j and abs(q - 2 * P) < 1e-9),
        "Hilbert space": f"2^{n}",
        "max atoms per PSP (CG)": max(len(inst.K_v(v)) for v in inst.classes),
    }


# ---------------------------------------------------------------------------
# 4. Exact baseline: compact ILP with HiGHS (Appendix C, without N_v bounds)
# ---------------------------------------------------------------------------


@dataclass
class ExactResult:
    objective: float
    columns: list["Column"]
    status: str
    runtime: float
    mip_gap: float


def solve_compact_ilp(inst: FleetInstance, time_limit: float = 120.0, verbose: bool = False) -> ExactResult:
    """Compact ILP of Appendix C solved by HiGHS (branch-and-cut).

    Same variables as ``fleet_qubo``, with the constraints written as linear rows,
    plus a standard symmetry-breaking rule: vehicle c may only serve tours k ≥ c.
    """
    h = highspy.Highs()
    h.setOptionValue("output_flag", verbose)
    h.setOptionValue("time_limit", float(time_limit))
    K, V = inst.tours, inst.classes
    Cset = range(len(K))
    z = {(c, v): h.addBinary(obj=inst.vehicle_cost[v]) for c in Cset for v in V}
    x = {(c, k): h.addBinary(obj=inst.tour_cost[k]) for c in Cset for k in K if k >= c}
    for c in Cset:
        h.addConstr(sum(z[c, v] for v in V) <= 1)
        for k in K:
            if k >= c:
                h.addConstr(x[c, k] - sum(z[c, v] for v in inst.compat[k]) <= 0)
        for k, kk in inst.G.edges:
            if k >= c and kk >= c:
                h.addConstr(x[c, k] + x[c, kk] <= 1)
    for k in K:
        h.addConstr(sum(x[c, k] for c in Cset if k >= c) >= 1)
    h.run()
    sol = h.getSolution().col_value
    info = h.getInfo()
    columns = []
    for c in Cset:
        v = next((v for v in V if sol[z[c, v].index] > 0.5), None)
        tours = frozenset(k for k in K if k >= c and sol[x[c, k].index] > 0.5)
        if v is not None and tours:
            columns.append(Column(v, tours))
    return ExactResult(info.objective_function_value, columns, str(h.getModelStatus()).split(".")[-1], h.getRunTime(), info.mip_gap)


# ---------------------------------------------------------------------------
# 5. Column generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """λ = (b, a): one vehicle of class ``vclass`` serving independent set ``tours``."""

    vclass: int
    tours: frozenset[int]

    def cost(self, inst: FleetInstance) -> float:
        """C_s = c_v + Σ_{k∈I} c_k   (Eq. 2)."""
        return inst.vehicle_cost[self.vclass] + sum(inst.tour_cost[k] for k in self.tours)


def initial_columns(inst: FleetInstance) -> list[Column]:
    """Singletons: each tour on its own vehicle of the cheapest compatible class."""
    return [Column(min(inst.compat[k], key=inst.vehicle_cost.get), frozenset([k])) for k in inst.tours]


@dataclass
class RMPSolution:
    objective: float
    x: np.ndarray
    duals: dict[int, float]


def solve_rmp(inst: FleetInstance, columns: Sequence[Column], integer: bool = False) -> RMPSolution:
    """Restricted master problem (Eq. 4 without the N_v rows) solved with HiGHS.

        min Σ_s C_s x_s   s.t.  Σ_s a_{k,s} x_s ≥ 1  [μ_k]  ∀k,   x_s ≥ 0  (or binary)

    The upper bound x_s ≤ 1 is redundant for the LP (costs are positive, so no column
    is ever used more than once) and is omitted so that the cover-row duals μ_k
    carry the full pricing information.
    """
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    xs = [h.addBinary(obj=col.cost(inst)) if integer else h.addVariable(lb=0.0, obj=col.cost(inst)) for col in columns]
    for k in inst.tours:
        h.addConstr(sum(xs[s] for s, col in enumerate(columns) if k in col.tours) >= 1)
    h.run()
    sol = h.getSolution()
    duals = {} if integer else {k: float(sol.row_dual[i]) for i, k in enumerate(inst.tours)}
    return RMPSolution(h.getInfo().objective_function_value, np.array(sol.col_value), duals)


def pricing_weights(inst: FleetInstance, v: int, duals: dict[int, float]) -> dict[int, float]:
    """Node weights ω_k = μ_k − c_k of PSP_v (Eq. 8)."""
    return {k: duals[k] - inst.tour_cost[k] for k in inst.K_v(v)}


# A pricer maps (G_v, weights, M, rng) to up to M candidate independent sets.
Pricer = Callable[[nx.Graph, dict, int, np.random.Generator], list[frozenset]]


# ---- Post-processing (Appendix B, Algorithm 2) -----------------------------


def is_independent(G: nx.Graph, S: Iterable) -> bool:
    S = list(S)
    return not any(G.has_edge(a, b) for a, b in itertools.combinations(S, 2))


def maximalize(G: nx.Graph, w: dict, S: Iterable) -> frozenset:
    """Algorithm 2 (MAXIMALIZE).

    (i) Repair: while S has a conflicting pair, drop the lowest-weight vertex involved.
    (ii) Grow: greedily add the highest-weight free vertex with positive weight.
    """
    S = set(s for s in S if s in G)
    while True:
        bad = [u for u in S if any(n in S for n in G[u])]
        if not bad:
            break
        S.remove(min(bad, key=w.get))
    for u in sorted(G.nodes, key=w.get, reverse=True):
        if w[u] > 0 and u not in S and not any(n in S for n in G[u]):
            S.add(u)
    return frozenset(S)


# ---- Classical pricers -----------------------------------------------------


def mwis_weight(w: dict, S: Iterable) -> float:
    return float(sum(w[s] for s in S))


def k_ilp_pricer(G: nx.Graph, w: dict, M: int, rng: np.random.Generator | None = None) -> list[frozenset]:
    """k-ILP (called ILP + DIV in the paper, Appendix A): the M best independent sets,
    by re-solving the MWIS ILP with a no-good cut after each solution. M = 1 is 1-ILP.

    Only positive-weight vertices are kept, so the M sets returned are the exact
    M best (the negative-weight caveat of Appendix A does not arise).
    """
    nodes = [u for u in G if w[u] > 1e-9]
    if not nodes:
        return []
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    n = {u: h.addBinary(obj=-w[u]) for u in nodes}
    for a, b in G.subgraph(nodes).edges:
        h.addConstr(n[a] + n[b] <= 1)
    found: list[frozenset] = []
    for _ in range(M):
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            break
        col = h.getSolution().col_value
        S = frozenset(u for u in nodes if col[n[u].index] > 0.5)
        if not S:
            break
        found.append(S)
        h.addConstr(sum(n[u] for u in S) <= len(S) - 1)  # cut this set
    return found


def brute_force_mwis(G: nx.Graph, w: dict) -> tuple[float, frozenset]:
    """Exact MWIS by enumeration (fine up to ~20 nodes); used for checks."""
    nodes = list(G)
    best = (0.0, frozenset())
    for r in range(1, len(nodes) + 1):
        for S in itertools.combinations(nodes, r):
            if is_independent(G, S):
                val = mwis_weight(w, S)
                if val > best[0]:
                    best = (val, frozenset(S))
    return best


# ---- Main loop -------------------------------------------------------------


@dataclass
class CGResult:
    pricer_name: str
    lp_history: list[float]
    cols_added: list[int]
    columns: list[Column]
    lp_objective: float
    int_objective: float
    solution: list[Column]
    n_pricing_calls: int
    converged: bool  # True if stopped because no improving column was found

    @property
    def iterations(self) -> int:
        return len(self.lp_history)


def column_generation(
    inst: FleetInstance,
    pricer: Pricer,
    pricer_name: str = "pricer",
    M: int = 5,
    postprocess: bool = True,
    max_iter: int = 40,
    patience: int = 5,
    seed: int = 0,
    verbose: bool = True,
) -> CGResult:
    """Hybrid CG loop of Fig. 1.

    Each iteration: solve the LP-RMP → read duals μ → for every class v build PSP_v
    (MWIS on G_v with ω_k = μ_k − c_k) → ask the pricer for M candidates →
    optionally post-process (MAXIMALIZE) → accept columns with
    σ_v = Σ_k ω_k > c_v (negative reduced cost, Eq. 9 with μ^min = μ^max = 0).
    Stops when no column is accepted, or when the LP value has not decreased for
    ``patience`` iterations; then solves the binary RMP on the generated columns.

    ``postprocess=True`` applies MAXIMALIZE to every sample. Duplicates are always
    dropped. Without post-processing, a sample that is not independent in G_v is
    simply rejected.
    """
    rng = np.random.default_rng(seed)
    columns = initial_columns(inst)
    seen = set(columns)
    lp_hist, added_hist = [], []
    calls, stall, converged = 0, 0, False
    for it in range(max_iter):
        rmp = solve_rmp(inst, columns)
        lp_hist.append(rmp.objective)
        new_cols: list[Column] = []
        for v in inst.classes:
            Gv = inst.G_v(v)
            w = pricing_weights(inst, v, rmp.duals)
            if not any(val > 1e-9 for val in w.values()):
                continue
            samples = pricer(Gv, w, M, rng)
            calls += 1
            if postprocess:
                samples = [maximalize(Gv, w, S) for S in samples]
            for S in dict.fromkeys(samples):  # drop duplicates, keep order
                sigma = mwis_weight(w, S)
                col = Column(v, frozenset(S))
                if sigma > inst.vehicle_cost[v] + 1e-6 and is_independent(Gv, S) and col not in seen:
                    new_cols.append(col)
                    seen.add(col)
        added_hist.append(len(new_cols))
        if verbose:
            print(f"  iter {it:2d}  LP = {rmp.objective:8.3f}   columns added = {len(new_cols)}")
        if not new_cols:
            converged = True
            break
        columns.extend(new_cols)
        stall = stall + 1 if len(lp_hist) > 1 and lp_hist[-1] > lp_hist[-2] - 1e-6 else 0
        if stall >= patience:
            break
    final_lp = solve_rmp(inst, columns)
    ip = solve_rmp(inst, columns, integer=True)
    solution = [columns[s] for s, val in enumerate(ip.x) if val > 0.5]
    return CGResult(pricer_name, lp_hist, added_hist, columns, final_lp.objective, ip.objective, solution, calls, converged)


def dual_snapshots(inst: FleetInstance, n_iter: int = 4) -> dict[int, dict[int, float]]:
    """Duals μ_k of the LP-RMP at CG iterations 1..n_iter (columns from the exact k-ILP pricer).

    Used to pick realistic pricing problems for demonstrations: at iteration 0 all PSP
    weights are equal (μ_k = c_k + cheapest c_v), later they differ.
    """
    return {it: solve_rmp(inst, column_generation(inst, k_ilp_pricer, max_iter=it, verbose=False).columns).duals
            for it in range(1, n_iter + 1)}


def positive_part(inst: FleetInstance, v: int, duals: dict[int, float]) -> tuple[dict, nx.Graph]:
    """PSP_v weights ω_k and the subgraph of positive-weight tours (the only ones worth a qubit)."""
    w = pricing_weights(inst, v, duals)
    return w, inst.G_v(v).subgraph([k for k in w if w[k] > 0])


def largest_psp(inst: FleetInstance, n_iter: int = 4) -> tuple[int, int, dict, nx.Graph]:
    """(iteration, class, weights, positive subgraph) of the PSP with the most qubits
    (ties: most distinct weights) over CG iterations 1..n_iter."""
    snaps = dual_snapshots(inst, n_iter)
    best = max(((it, v) + positive_part(inst, v, snaps[it]) for it in snaps for v in inst.classes),
               key=lambda c: (len(c[3]), len(set(c[2][k] for k in c[3]))))
    return best


def check_solution(inst: FleetInstance, solution: Sequence[Column]) -> float:
    """Verify feasibility (cover, independence, compatibility) and return the cost."""
    covered = set().union(*(c.tours for c in solution)) if solution else set()
    assert covered == set(inst.tours), "some tour is not covered"
    for c in solution:
        assert is_independent(inst.G, c.tours), f"conflict inside {c}"
        assert all(c.vclass in inst.compat[k] for k in c.tours), f"incompatible class in {c}"
    return sum(c.cost(inst) for c in solution)


def plot_convergence(results: Sequence[CGResult], exact: float | None = None, ax: plt.Axes | None = None, title: str = "") -> plt.Axes:
    """LP-RMP value per CG iteration for several pricers."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3.2))
    for i, r in enumerate(results):
        ax.plot(range(r.iterations), r.lp_history, "o-", ms=3, label=f"{r.pricer_name} (IP={r.int_objective:.0f})", color=CLASS_COLORS[i % len(CLASS_COLORS)])
    if exact is not None:
        ax.axhline(exact, color="black", ls="--", lw=1, label=f"HiGHS compact ILP = {exact:.0f}")
    ax.set_xlabel("CG iteration")
    ax.set_ylabel("LP-RMP objective")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.3)
    return ax
