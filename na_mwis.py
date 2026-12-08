"""Analog neutral-atom MWIS sampler with QoolQit, emulated with Pulser (QuTiP backend).

Model (QoolQit's adimensional Rydberg model, C6 = 1):

    H(t) = Σ_i Ω(t)/2 σ^x_i  −  Σ_i [δ(t) + ε_i Δ(t)] n_i  +  Σ_{i<j} n_i n_j / r_ij^6

* Ω(t)  global Rabi frequency,  δ(t) global detuning,
* Δ(t) ≤ 0 the Detuning Map Modulator (DMM) waveform with per-atom weights ε_i ∈ [0, 1],
* r_ij  distances in units where the interaction 1/r^6 is the energy unit.

At the end of the sweep the effective detuning of atom i is δ_f + ε_i Δ_f. Choosing
Δ_f = −δ_f and ε_i = 1 − ω_i/ω_max gives δ_i = δ_f · ω_i/ω_max: the classical
energy of a bitstring is then −(δ_f/ω_max) Σ ω_i n_i + (blockaded pairs cost), i.e. the
MWIS objective, provided the blockade window

        U(closest non-edge)  ≪  δ_f, Ω  ≪  U(farthest edge)

holds. On a King's lattice with spacing a the edges are at a and √2·a, the closest
non-edge at 2a. Graphs without a lattice layout are embedded with BLADE.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Literal

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from qoolqit import AnalogDeviceWithDMM, Drive, PiecewiseLinearWaveform, QuantumProgram, Register
from qoolqit.drive import DetuningMapModulator
from qoolqit.embedding import Blade, BladeConfig
from qoolqit.execution import BackendType, BitStrings, EmulationConfig, LocalEmulator

Protocol = Literal["QSOL", "QSAMP"]

DEVICE = AnalogDeviceWithDMM()


@dataclass(frozen=True)
class AnnealParams:
    """Pulse and register parameters, in QoolQit adimensional units.

    With the default unit converter of ``AnalogDeviceWithDMM`` one distance unit is
    5 µm and one time unit is ≈ 18 ns, so ``duration=300`` is ≈ 5.4 µs.
    """

    spacing: float = 1.0  # King's lattice constant a
    omega: float = 0.04  # Ω_max
    delta: float = 0.07  # |δ| at start / δ_f at the end of the sweep
    duration: float = 300.0  # total T
    rise: float = 0.15  # fraction of T for the Ω ramp-up (and the final ramp-down)

    @property
    def blockade_radius(self) -> float:
        """R_b = (C6/Ω)^{1/6} with C6 = 1."""
        return self.omega ** (-1 / 6)


def energy_scales(p: AnnealParams) -> dict[str, float]:
    """Interaction energies on the King's lattice vs. the drive scales."""
    a = p.spacing
    return {
        "U(a)   [edge]": a**-6,
        "U(√2a) [edge]": (np.sqrt(2) * a) ** -6,
        "Ω_max": p.omega,
        "δ_final": p.delta,
        "U(2a)  [non-edge]": (2 * a) ** -6,
        "U(√5a) [non-edge]": (np.sqrt(5) * a) ** -6,
        "R_b / a": p.blockade_radius / a,
    }


def pair_blockade_scan(distances, omega: float = 0.04, n_shots: int = 2000, seed: int = 0) -> dict[str, np.ndarray]:
    """Two atoms, resonant π pulse (Ω·t = π, δ = 0), for each interatomic distance.

    Far apart (r > R_b) both atoms flip: |11⟩. Inside the blockade radius the doubly
    excited state is shifted by U = 1/r^6 ≫ Ω and is never reached: the pair
    oscillates between |00⟩ and (|01⟩+|10⟩)/√2 at the enhanced frequency √2·Ω.
    """
    from qoolqit import ConstantWaveform

    out = {b: [] for b in ["00", "01", "10", "11"]}
    for r in distances:
        reg = Register({0: (-r / 2, 0.0), 1: (r / 2, 0.0)})
        drive = Drive(amplitude=ConstantWaveform(np.pi / omega, omega))
        prog = QuantumProgram(reg, drive)
        prog.compile_to(DEVICE)
        c = run_program(prog, n_shots, seed=seed)
        for b in out:
            out[b].append(c.get(b, 0) / n_shots)
    return {b: np.array(v) for b, v in out.items()}


# ---------------------------------------------------------------------------
# Embeddings: graph nodes -> atom positions (+ the pulse parameters they need)
# ---------------------------------------------------------------------------


@dataclass
class Embedding:
    """Atom positions for the nodes of a graph, with the pulse parameters to use.

    ``coords`` are adimensional and centred. The blockade graph of the embedding is
    the unit-disk graph of radius ``params.blockade_radius``.
    """

    coords: dict  # node -> (x, y)
    params: AnnealParams
    method: str
    info: dict = field(default_factory=dict)

    def register(self, nodes: list) -> Register:
        """QoolQit register on ``nodes`` (qubit i ↔ nodes[i])."""
        return Register({i: tuple(map(float, self.coords[u])) for i, u in enumerate(nodes)})

    def blockade_graph(self, nodes: list | None = None) -> nx.Graph:
        """Unit-disk graph of the atoms, labelled by graph nodes."""
        nodes = list(self.coords) if nodes is None else list(nodes)
        B = nx.Graph()
        B.add_nodes_from(nodes)
        rb = self.params.blockade_radius
        for a, b in itertools.combinations(nodes, 2):
            if np.linalg.norm(np.subtract(self.coords[a], self.coords[b])) < rb:
                B.add_edge(a, b)
        return B

    def mismatch(self, G: nx.Graph) -> tuple[list, list]:
        """(missing, extra): conflict edges not blockaded / blockaded pairs that are not edges."""
        B = self.blockade_graph(list(G))
        missing = [e for e in G.edges if not B.has_edge(*e)]
        extra = [e for e in B.edges if not G.has_edge(*e)]
        return missing, extra


def _centre(coords: dict) -> dict:
    c = np.mean(list(coords.values()), axis=0)
    return {u: (float(x - c[0]), float(y - c[1])) for u, (x, y) in coords.items()}


def grid_embedding(G: nx.Graph, p: AnnealParams = AnnealParams()) -> Embedding:
    """Native case: atom at ``spacing × pos`` (King's lattice). Exact for King's subgraphs."""
    coords = {u: (p.spacing * G.nodes[u]["pos"][0], p.spacing * G.nodes[u]["pos"][1]) for u in G}
    return Embedding(_centre(coords), p, "grid")


def _best_threshold(G: nx.Graph, nodes: list, P: np.ndarray) -> tuple[int, float, float]:
    """Distance threshold r* that best separates edges (< r*) from non-edges (> r*).

    Returns (number of misclassified pairs, r*, smallest pairwise distance).
    """
    pairs = sorted(
        (float(np.linalg.norm(P[i] - P[j])), G.has_edge(nodes[i], nodes[j]))
        for i, j in itertools.combinations(range(len(nodes)), 2)
    )
    n_edges = sum(e for _, e in pairs)
    best = (len(pairs) + 1, 0.0)
    below_edges = below_non = 0
    for c in range(len(pairs) + 1):
        err = (n_edges - below_edges) + below_non
        if err < best[0]:
            lo = pairs[c - 1][0] if c > 0 else 0.0
            hi = pairs[c][0] if c < len(pairs) else 2 * lo
            best = (err, np.sqrt(lo * hi) if lo > 0 else hi / 2)  # geometric mid-point
        if c < len(pairs):
            below_edges += pairs[c][1]
            below_non += not pairs[c][1]
    return best[0], best[1], pairs[0][0]


def blade_embedding(G: nx.Graph, p: AnnealParams = AnnealParams(), restarts: int = 5, seed: int = 0) -> Embedding:
    """Non-native case: positions from QoolQit's BLADE embedder.

    1. Target interaction matrix: A_ij = 1 if (i, j) is a conflict, 0 otherwise.
       BLADE places nodes so that 1/r_ij^6 approaches A_ij (strong for edges,
       weak for non-edges), respecting the device's distance ratio.
    2. Pick the threshold r* that best separates edges from non-edges, and rescale
       the layout so that r* = R_b. Keep the best of ``restarts`` random starts.
    3. If rescaling would put atoms closer than the device minimum distance (1.0),
       scale up instead and lower Ω (and δ, T accordingly) so that R_b = r*.
    """
    nodes = list(G)
    n = len(nodes)
    if n == 1:
        return Embedding({nodes[0]: (0.0, 0.0)}, p, "blade", {"errors": 0})
    A = nx.to_numpy_array(G, nodelist=nodes)
    best = None
    for r in range(restarts):
        np.random.seed(seed + r)  # BLADE draws its starting positions with numpy's global RNG
        graph = Blade(BladeConfig(device=DEVICE)).embed(A)
        P = np.array([graph.coords[i] for i in range(n)])
        err, r_star, d_min = _best_threshold(G, nodes, P)
        if best is None or err < best[0]:
            best = (err, r_star, d_min, P)
    err, r_star, d_min, P = best
    rb = p.blockade_radius
    scale = rb / r_star
    params = p
    if d_min * scale < DEVICE.specs["min_distance"]:
        scale = DEVICE.specs["min_distance"] / d_min
        rb_new = r_star * scale
        omega = rb_new ** -6
        params = replace(p, omega=omega, delta=p.delta * omega / p.omega,
                         duration=min(p.duration * p.omega / omega, 0.95 * DEVICE.specs["max_duration"]))
    coords = _centre({u: tuple(scale * P[i]) for i, u in enumerate(nodes)})
    emb = Embedding(coords, params, "blade", {"errors": err})
    missing, extra = emb.mismatch(G)
    emb.info.update(missing=len(missing), extra=len(extra))
    return emb


# ---------------------------------------------------------------------------
# Drive: QSOL / QSAMP (Sec. IV B)
# ---------------------------------------------------------------------------


def make_drive(weights: list[float], p: AnnealParams, protocol: Protocol = "QSOL") -> Drive:
    """Ramp–sweep–fall annealing schedule with weights encoded by the DMM.

    * 0 → t1:   Ω ramps 0 → Ω_max, detuning held at −δ.
    * t1 → t2:  Ω = Ω_max, global δ swept −δ → +δ while the DMM ramps 0 → −δ,
                so atom i ends at δ·ω_i/ω_max.
    * t2 → T:   QSOL brings Ω back to 0 (QSAMP, not used here, keeps Ω = Ω_max).
    """
    T = p.duration
    t1 = t3 = p.rise * T
    t2 = T - t1 - t3
    om_end = p.omega if protocol == "QSAMP" else 0.0
    amplitude = PiecewiseLinearWaveform([t1, t2, t3], [0.0, p.omega, p.omega, om_end])
    detuning = PiecewiseLinearWaveform([t1, t2, t3], [-p.delta, -p.delta, p.delta, p.delta])
    wmax = max(weights)
    eps = {i: float(np.clip(1.0 - w / wmax, 0.0, 1.0)) for i, w in enumerate(weights)}
    if max(eps.values()) < 1e-9:  # all weights equal: plain MIS, no DMM needed
        return Drive(amplitude=amplitude, detuning=detuning)
    dmm = DetuningMapModulator(
        waveform=PiecewiseLinearWaveform([t1, t2, t3], [0.0, 0.0, -p.delta, -p.delta]),
        weights=eps,
    )
    return Drive(amplitude=amplitude, detuning=detuning, dmm=dmm)


def build_program(G: nx.Graph, weights: dict, emb: Embedding, protocol: Protocol = "QSOL") -> tuple[QuantumProgram, list]:
    """QuantumProgram (register + drive) for the nodes of G, compiled to ``AnalogDeviceWithDMM``."""
    nodes = list(G)
    drive = make_drive([weights[u] for u in nodes], emb.params, protocol)
    program = QuantumProgram(emb.register(nodes), drive)
    program.compile_to(DEVICE)
    return program, nodes


def run_program(program: QuantumProgram, n_shots: int, seed: int | None = None) -> Counter:
    """Emulate a compiled program with Pulser's QuTiP backend and return bitstring counts."""
    if seed is not None:
        np.random.seed(seed)  # Pulser samples bitstrings with numpy's global RNG
    config = EmulationConfig(observables=[BitStrings(num_shots=n_shots)], default_num_shots=n_shots)
    emulator = LocalEmulator(backend_type=BackendType.QutipBackendV2, emulation_config=config, num_shots=n_shots)
    results = emulator.run(program).results()
    return Counter(results.final_bitstrings)


def bitstring_to_set(bits: str, nodes: list) -> frozenset:
    """Pulser bitstrings are ordered like the register: bit i ↔ nodes[i]; '1' = Rydberg."""
    return frozenset(u for u, b in zip(nodes, bits) if b == "1")


def sample_mwis(
    G: nx.Graph,
    weights: dict,
    n_shots: int,
    emb: Embedding,
    protocol: Protocol = "QSOL",
    seed: int | None = None,
) -> tuple[Counter, list]:
    """Run the analog MWIS protocol on the positive-weight part of G.

    Nodes with ω ≤ 0 never belong to an improving column, so they get no atom
    (this also keeps the register small). ``emb`` must contain positions for all
    nodes of G. Returns (bitstring counts, node order).
    """
    keep = [u for u in G if weights[u] > 1e-9]
    program, nodes = build_program(G.subgraph(keep), weights, emb, protocol)
    return run_program(program, n_shots, seed=seed), nodes


class QuantumPricer:
    """Pricing oracle for ``fleet_cg.column_generation``: M shots of the analog protocol.

    Each call is one PSP_v: place the positive-weight tours of G_v on atoms, set the DMM
    weights from the duals, emulate, and return the M measured sets (raw; any
    post-processing is done by the CG loop).

    ``embedding="grid"`` uses the King's-lattice positions (native instances);
    ``embedding="blade"`` embeds each class graph G_v once with BLADE and reuses the
    positions in every iteration (the atoms of a PSP are a subset of G_v).
    """

    def __init__(self, p: AnnealParams = AnnealParams(), protocol: Protocol = "QSOL",
                 embedding: Literal["grid", "blade"] = "grid", max_atoms: int = 12, seed: int = 0):
        self.p, self.protocol, self.embedding, self.max_atoms, self.seed = p, protocol, embedding, max_atoms, seed
        self.n_runs = 0
        self.atom_counts: list[int] = []
        self.embeddings: dict[frozenset, Embedding] = {}

    def embed(self, G: nx.Graph) -> Embedding:
        key = frozenset(G)
        if key not in self.embeddings:
            self.embeddings[key] = grid_embedding(G, self.p) if self.embedding == "grid" else blade_embedding(G, self.p, seed=self.seed)
        return self.embeddings[key]

    def __call__(self, G: nx.Graph, weights: dict, M: int, rng: np.random.Generator) -> list[frozenset]:
        keep = [u for u in G if weights[u] > 1e-9]
        if not keep:
            return []
        if len(keep) > self.max_atoms:
            raise ValueError(f"PSP needs {len(keep)} atoms > {self.max_atoms}")
        counts, nodes = sample_mwis(G, weights, M, self.embed(G), self.protocol, seed=int(rng.integers(2**31)))
        self.n_runs += 1
        self.atom_counts.append(len(nodes))
        return [bitstring_to_set(b, nodes) for b, c in counts.items() for _ in range(c)]


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def draw_register(G: nx.Graph, emb: Embedding, weights: dict | None = None, ax=None, title: str = ""):
    """Atoms with disks of radius R_b/2 (two disks overlap ⇔ the atoms are blockaded).

    Grey lines: blockaded pairs that are conflicts (correct). Red dashed: conflicts that
    are NOT blockaded (missing). Orange: blockaded pairs that are NOT conflicts (extra).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    rb = emb.params.blockade_radius
    xy = emb.coords
    B = emb.blockade_graph(list(G))
    for a, b in B.edges:
        style = dict(color="#888", lw=1) if G.has_edge(a, b) else dict(color="#e8a33d", lw=2)
        ax.plot([xy[a][0], xy[b][0]], [xy[a][1], xy[b][1]], zorder=1, **style)
    for a, b in G.edges:
        if not B.has_edge(a, b):
            ax.plot([xy[a][0], xy[b][0]], [xy[a][1], xy[b][1]], color="#c4467a", lw=1.5, ls="--", zorder=1)
    for u in G:
        ax.add_patch(plt.Circle(xy[u], rb / 2, color="#2a78d6", alpha=0.10, zorder=0))
        ax.add_patch(plt.Circle(xy[u], 0.12 * rb / 1.7, color="#2a78d6", zorder=2))
        lab = f"{u}" if weights is None else f"{u}\nω={weights[u]:.1f}"
        ax.text(xy[u][0], xy[u][1] + 0.1 * rb, lab, ha="center", va="bottom", fontsize=7, zorder=3)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.margins(0.15)
    ax.set_title(title or f"{emb.method}: R_b = {rb:.2f}", fontsize=10)
    ax.axis("off")
    return ax


def plot_bitstring_histogram(counts: Counter, nodes: list, G: nx.Graph, weights: dict, opt_value: float, top: int = 15, ax=None, title=""):
    """Most frequent bitstrings, coloured by: optimal / independent / violates blockade."""
    from fleet_cg import is_independent, mwis_weight

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3))
    items = counts.most_common(top)
    total = sum(counts.values())
    colors, labels = [], []
    for bits, _ in items:
        S = bitstring_to_set(bits, nodes)
        ok = is_independent(G, S)
        val = mwis_weight(weights, S)
        colors.append("#3aa676" if ok and abs(val - opt_value) < 1e-6 else ("#2a78d6" if ok else "#c4467a"))
        labels.append(bits)
    ax.bar(range(len(items)), [c / total for _, c in items], color=colors)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7, family="monospace")
    ax.set_ylabel("frequency")
    handles = [plt.matplotlib.patches.Patch(color=c, label=l) for c, l in [("#3aa676", "MWIS"), ("#2a78d6", "independent"), ("#c4467a", "not independent")]]
    ax.legend(handles=handles, fontsize=7, frameon=False)
    ax.set_title(title, fontsize=10)
    return ax


def sample_quality(counts: Counter, nodes: list, G: nx.Graph, weights: dict, opt_value: float, postprocess: bool = False) -> dict:
    """Fraction independent, mean approximation ratio, P(optimal), number of distinct sets."""
    from fleet_cg import is_independent, maximalize, mwis_weight

    total = sum(counts.values())
    ind = ratio = popt = 0.0
    distinct = set()
    for bits, c in counts.items():
        S = bitstring_to_set(bits, nodes)
        if postprocess:
            S = maximalize(G, weights, S)
        ok = is_independent(G, S)
        val = mwis_weight(weights, S) if ok else 0.0
        ind += c * ok
        ratio += c * val / opt_value
        popt += c * (abs(val - opt_value) < 1e-6)
        distinct.add(S)
    return {
        "independent": round(ind / total, 3),
        "mean ratio": round(ratio / total, 3),
        "P(opt)": round(popt / total, 3),
        "distinct sets": len(distinct),
    }
