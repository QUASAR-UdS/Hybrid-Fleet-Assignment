"""Gate-based MWIS sampler: QAOA with Qiskit (exact statevector primitives).

MWIS as a QUBO (minimise), with weights normalised by ω_max:

    C(x) = − Σ_i ŵ_i x_i  +  P Σ_{(i,j)∈E} x_i x_j ,      ŵ_i = ω_i / ω_max ∈ (0, 1],  P > 1.

Any set violating an edge can be improved by dropping its lighter endpoint (loss ≤ 1 < P),
so the minimum of C is the MWIS. With x_i = (1 − Z_i)/2 this becomes the Ising Hamiltonian

    H = Σ_i h_i Z_i + Σ_{(i,j)∈E} J_ij Z_i Z_j + const,
    h_i = ŵ_i/2 − (P/4)·deg(i),     J_ij = P/4,

which Qiskit's ``qaoa_ansatz`` turns into the alternating circuit
    |ψ(γ, β)⟩ = Π_k e^{−iβ_k Σ X} e^{−iγ_k H} |+⟩^n.
The parameters are optimised classically (COBYLA on ⟨H⟩ from ``StatevectorEstimator``),
then the circuit is sampled with ``StatevectorSampler``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import qaoa_ansatz
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import CouplingMap
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Problem encoding
# ---------------------------------------------------------------------------


def mwis_ising(G: nx.Graph, weights: dict, penalty: float = 1.5) -> tuple[SparsePauliOp, float, list]:
    """Ising Hamiltonian of the penalised MWIS QUBO on the nodes of G (qubit i ↔ nodes[i]).

    Returns (H without constant, constant offset, node order). ``penalty`` is P in units of
    ω_max and must be > 1.
    """
    nodes = list(G)
    idx = {u: i for i, u in enumerate(nodes)}
    wmax = max(weights[u] for u in nodes)
    w = {u: weights[u] / wmax for u in nodes}
    P = penalty
    terms, const = [], 0.0
    for u in nodes:
        terms.append(("Z", [idx[u]], w[u] / 2 - P / 4 * G.degree(u)))
        const += -w[u] / 2
    for a, b in G.edges:
        terms.append(("ZZ", [idx[a], idx[b]], P / 4))
        const += P / 4
    return SparsePauliOp.from_sparse_list(terms, num_qubits=len(nodes)).simplify(), const, nodes


def qubo_value(G: nx.Graph, weights: dict, S, penalty: float = 1.5) -> float:
    """C(x) of a set S (normalised units): −Σ ŵ + P·(#violated edges)."""
    wmax = max(weights[u] for u in G)
    S = set(S)
    return -sum(weights[u] for u in S) / wmax + penalty * sum(1 for a, b in G.edges if a in S and b in S)


# ---------------------------------------------------------------------------
# QAOA: optimise, then sample
# ---------------------------------------------------------------------------


@dataclass
class QAOAResult:
    reps: int
    params: np.ndarray  # [β_1..β_p, γ_1..γ_p] in the order of ansatz.parameters
    energy: float  # optimal ⟨H⟩ (without constant)
    history: list = field(default_factory=list)
    n_evals: int = 0


def build_ansatz(cost_op: SparsePauliOp, reps: int) -> QuantumCircuit:
    """QAOA circuit: |+⟩^n, then p layers of e^{-iγ H} (cost) and e^{-iβ Σ X} (mixer).

    ``qaoa_ansatz`` returns a flat, parametrised ``QuantumCircuit`` (parameters β[k], γ[k]).
    """
    return qaoa_ansatz(cost_op, reps=reps)


def _param_vector(ansatz: QuantumCircuit, betas, gammas) -> np.ndarray:
    """Order (β, γ) values like ``ansatz.parameters`` (sorted by name: β[0..], γ[0..])."""
    vals = {}
    for p in ansatz.parameters:
        k = int(p.name.split("[")[1].rstrip("]"))
        vals[p] = betas[k] if p.name.startswith("β") else gammas[k]
    return np.array([vals[p] for p in ansatz.parameters])


def _split(ansatz: QuantumCircuit, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of ``_param_vector``: (betas, gammas) from a parameter vector."""
    p = ansatz.num_parameters // 2
    betas, gammas = np.zeros(p), np.zeros(p)
    for par, val in zip(ansatz.parameters, x):
        k = int(par.name.split("[")[1].rstrip("]"))
        (betas if par.name.startswith("β") else gammas)[k] = val
    return betas, gammas


def linear_ramp(ansatz: QuantumCircuit, reps: int, dt: float = 0.75) -> np.ndarray:
    """Annealing-inspired start: γ grows and β shrinks linearly over the p layers."""
    f = (np.arange(reps) + 0.5) / reps
    return _param_vector(ansatz, betas=(1 - f) * dt, gammas=f * dt)


def interp(v: np.ndarray) -> np.ndarray:
    """INTERP (Zhou et al., PRX 10, 021067): optimal depth-p angles → start for depth p+1."""
    p = len(v)
    ext = np.concatenate([[0.0], v, [0.0]])
    return np.array([(i - 1) / p * ext[i - 1] + (p - i + 1) / p * ext[i] for i in range(1, p + 2)])


def optimize_qaoa(cost_op: SparsePauliOp, reps: int = 2, restarts: int = 0, maxiter: int = 200,
                  seed: int = 0) -> tuple[QuantumCircuit, QAOAResult]:
    """Minimise ⟨ψ(γ,β)|H|ψ(γ,β)⟩ with COBYLA, growing the depth layer by layer.

    Depth 1 starts from the best point of a coarse (γ, β) grid scan (one batched
    estimator call); depth q+1 starts from INTERP of the optimal depth-q angles, so
    deeper circuits never start worse. ``restarts`` extra random
    starts at the final depth are kept if they do better.
    """
    estimator = StatevectorEstimator()
    rng = np.random.default_rng(seed)

    def run(ansatz, x0):
        history: list[float] = []

        def energy(x):
            e = float(estimator.run([(ansatz, cost_op, x)]).result()[0].data.evs)
            history.append(e)
            return e

        res = minimize(energy, x0, method="COBYLA", options={"maxiter": maxiter})
        return res.x, float(res.fun), history

    history_all: list[float] = []
    ansatz = build_ansatz(cost_op, 1)
    g, b, evs = landscape_p1(cost_op, n_gamma=40, n_beta=12)
    i, j = np.unravel_index(np.argmin(evs), evs.shape)
    x, e, h = run(ansatz, _param_vector(ansatz, [b[i]], [g[j]]))
    history_all += h
    for q in range(2, reps + 1):
        betas, gammas = _split(ansatz, x)
        ansatz = build_ansatz(cost_op, q)
        x, e, h = run(ansatz, _param_vector(ansatz, interp(betas), interp(gammas)))
        history_all += h
    for _ in range(restarts):
        xr, er, h = run(ansatz, rng.uniform(0, np.pi, ansatz.num_parameters))
        history_all += h
        if er < e:
            x, e = xr, er
    return ansatz, QAOAResult(reps, x, e, history_all, len(history_all))


def sample_qaoa(ansatz: QuantumCircuit, params: np.ndarray, shots: int, seed: int | None = None) -> Counter:
    """Measure the optimised circuit. Returns counts keyed by bitstrings in *qubit order*
    (character i ↔ qubit i ↔ nodes[i]); Qiskit's own strings are reversed (little-endian)."""
    qc = ansatz.measure_all(inplace=False)
    sampler = StatevectorSampler(seed=seed)
    counts = sampler.run([(qc, params)], shots=shots).result()[0].data.meas.get_counts()
    return Counter({b[::-1]: c for b, c in counts.items()})


def bitstring_to_set(bits: str, nodes: list) -> frozenset:
    return frozenset(u for u, b in zip(nodes, bits) if b == "1")


def solve_mwis_qaoa(G: nx.Graph, weights: dict, shots: int, reps: int = 2, penalty: float = 1.5,
                    restarts: int = 0, seed: int = 0) -> tuple[Counter, list, QAOAResult]:
    """Full QAOA pipeline on the positive-weight part of G: encode → optimise → sample."""
    keep = [u for u in G if weights[u] > 1e-9]
    H = G.subgraph(keep)
    cost_op, _, nodes = mwis_ising(H, weights, penalty)
    ansatz, res = optimize_qaoa(cost_op, reps, restarts=restarts, seed=seed)
    return sample_qaoa(ansatz, res.params, shots, seed=seed), nodes, res


def landscape_p1(cost_op: SparsePauliOp, n_gamma: int = 80, n_beta: int = 30,
                 gamma_max: float = 4 * np.pi) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """⟨H⟩ on a (γ, β) grid for p = 1 (one batched estimator call).

    β is π/2-periodic for the X mixer. γ is not periodic once the weights are real-valued,
    and with ŵ ∈ (0, 1] the good region typically lies at γ of a few radians, hence the
    wide default range.
    """
    ansatz = build_ansatz(cost_op, 1)
    gammas = np.linspace(0, gamma_max, n_gamma)
    betas = np.linspace(0, np.pi / 2, n_beta)
    grid = np.array([[_param_vector(ansatz, [b], [g]) for g in gammas] for b in betas])
    evs = StatevectorEstimator().run([(ansatz, cost_op, grid)]).result()[0].data.evs
    return gammas, betas, np.asarray(evs)


class QAOAPricer:
    """Pricing oracle for ``fleet_cg.column_generation``: optimise QAOA on PSP_v, take M shots.

    No embedding is needed (any graph is accepted); the price is paid in circuit depth
    on hardware with limited connectivity.
    """

    def __init__(self, reps: int = 2, penalty: float = 1.5, restarts: int = 0, max_qubits: int = 12):
        self.reps, self.penalty, self.restarts, self.max_qubits = reps, penalty, restarts, max_qubits
        self.n_runs = 0
        self.n_energy_evals = 0

    def __call__(self, G: nx.Graph, weights: dict, M: int, rng: np.random.Generator) -> list[frozenset]:
        keep = [u for u in G if weights[u] > 1e-9]
        if not keep:
            return []
        if len(keep) > self.max_qubits:
            raise ValueError(f"PSP needs {len(keep)} qubits > {self.max_qubits}")
        counts, nodes, res = solve_mwis_qaoa(G, weights, M, self.reps, self.penalty, self.restarts,
                                             seed=int(rng.integers(2**31)))
        self.n_runs += 1
        self.n_energy_evals += res.n_evals
        return [bitstring_to_set(b, nodes) for b, c in counts.items() for _ in range(c)]


# ---------------------------------------------------------------------------
# Hardware cost of the circuit
# ---------------------------------------------------------------------------


def transpiled_cost(cost_op: SparsePauliOp, reps: int, coupling: str = "heavy-hex", seed: int = 0) -> dict:
    """Two-qubit gate count and depth after transpiling to a superconducting-style backend.

    ``coupling="heavy-hex"`` uses a 19-qubit heavy-hex lattice (IBM-like connectivity);
    ``"all-to-all"`` gives the lower bound without SWAP routing.
    """
    n = cost_op.num_qubits
    cmap = CouplingMap.from_heavy_hex(3) if coupling == "heavy-hex" else CouplingMap.from_full(n)
    backend = GenericBackendV2(num_qubits=cmap.size(), coupling_map=cmap, basis_gates=["cx", "rz", "sx", "x", "id"], seed=seed)
    ansatz = build_ansatz(cost_op, reps)
    qc = ansatz.assign_parameters(np.full(ansatz.num_parameters, 0.3)).measure_all(inplace=False)
    tqc = transpile(qc, backend, optimization_level=3, seed_transpiler=seed)
    ops = tqc.count_ops()
    return {"coupling": coupling, "p": reps, "qubits": n, "CX": int(ops.get("cx", 0)),
            "depth": tqc.depth(), "SWAP-free CX": 2 * sum(1 for p in cost_op.paulis if str(p).count("Z") == 2) * reps}


def plot_landscape(gammas, betas, evs, ax=None, title=""):
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 3.6))
    im = ax.imshow(evs, origin="lower", aspect="auto", cmap="viridis",
                   extent=[gammas[0], gammas[-1], betas[0], betas[-1]])
    i, j = np.unravel_index(np.argmin(evs), evs.shape)
    ax.plot(gammas[j], betas[i], "r*", ms=12)
    ax.set_xlabel("γ"); ax.set_ylabel("β")
    plt.colorbar(im, ax=ax, label="⟨H⟩")
    ax.set_title(title or "p = 1 energy landscape (★ = minimum)", fontsize=10)
    return ax
