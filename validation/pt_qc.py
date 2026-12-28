"""
pt_qc: second-order perturbation theory corrections on a (simulated) quantum computer.

Shared module for the validation scripts of
"From Perturbation Theory to Quantum Circuits: A Computational Project on Long-Range Interactions in Hydrogenic Systems".

Models (atomic units throughout, R in bohr)
-------------------------------------------
* H+p : hydrogen atom + bare proton,
        dH = -z/R^2 - (2z^2 - x^2 - y^2)/(2R^3)            (5 states, 3 qubits)
* H+H : two hydrogen atoms, dipole-dipole term,
        dH = (x_A x_B + y_A y_B - 2 z_A z_B)/R^3           (25 states, 5 qubits)

Basis and encoding (Handout 4)
------------------------------
Atomic basis, in this order: 1s, 2s, 2px, 2py, 2pz (real orbitals).
H+p: state mu  -> computational basis state |mu>  (3 qubits).
H+H: state (mu, nu) -> |j>, j = 5*mu + nu          (5 qubits).
Unused bit strings (j >= d) are left empty (zero padding).
Qiskit little-endian convention: the rightmost character of a Pauli label
acts on qubit 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.special import factorial, genlaguerre

# ---------------------------------------------------------------------------
# 1. Atomic basis
# ---------------------------------------------------------------------------
#: (label, n, l, angular part) for the five retained hydrogenic states
BASIS = [
    ("1s", 1, 0, "s"),
    ("2s", 2, 0, "s"),
    ("2px", 2, 1, "x"),
    ("2py", 2, 1, "y"),
    ("2pz", 2, 1, "z"),
]
LABELS = [b[0] for b in BASIS]
ENERGIES = np.array([-1.0 / (2 * n**2) for _, n, _, _ in BASIS])  # E_n = -1/(2n^2)

A_DIP = 128 * math.sqrt(2) / 243  # <2pz|z|1s>, exact (Handout 4)


def radial(n: int, l: int, r):
    """Normalized hydrogen radial function R_nl(r)."""
    rho = 2 * r / n
    norm = math.sqrt((2.0 / n) ** 3 * factorial(n - l - 1) / (2 * n * factorial(n + l)))
    return norm * rho**l * np.exp(-rho / 2) * genlaguerre(n - l - 1, 2 * l + 1)(rho)


def _angular(kind: str, ct, st, cp, sp):
    """Real angular functions (normalized on the unit sphere)."""
    c = math.sqrt(3 / (4 * math.pi))
    if kind == "s":
        return np.full_like(ct, 1 / math.sqrt(4 * math.pi))
    if kind == "x":
        return c * st * cp
    if kind == "y":
        return c * st * sp
    if kind == "z":
        return c * ct
    raise ValueError(kind)


# Cartesian operators written as r^p * f(theta, phi)
_OPERATORS = {
    "x": (1, lambda ct, st, cp, sp: st * cp),
    "y": (1, lambda ct, st, cp, sp: st * sp),
    "z": (1, lambda ct, st, cp, sp: ct),
    "x2": (2, lambda ct, st, cp, sp: (st * cp) ** 2),
    "y2": (2, lambda ct, st, cp, sp: (st * sp) ** 2),
    "z2": (2, lambda ct, st, cp, sp: ct**2),
}

# Angular quadrature: Gauss-Legendre in cos(theta) and a uniform grid in phi.
# Both are exact for the low-order polynomials/trigonometric functions used here.
_U, _WU = np.polynomial.legendre.leggauss(16)
_PHI = np.linspace(0, 2 * np.pi, 32, endpoint=False)
_CT, _PH = np.meshgrid(_U, _PHI, indexing="ij")
_ST, _CP, _SP = np.sqrt(1 - _CT**2), np.cos(_PH), np.sin(_PH)
_WANG = np.outer(_WU, np.full(_PHI.size, 2 * np.pi / _PHI.size))


@lru_cache(maxsize=None)
def integral(i: int, j: int, op: str) -> float:
    """<phi_i| op |phi_j> for op in {'x','y','z','x2','y2','z2'} (atomic units).

    Radial part with adaptive quadrature, angular part with an exact product rule.
    """
    _, ni, li, ai = BASIS[i]
    _, nj, lj, aj = BASIS[j]
    p, f = _OPERATORS[op]
    ang = np.sum(_WANG * _angular(ai, _CT, _ST, _CP, _SP) * f(_CT, _ST, _CP, _SP)
                 * _angular(aj, _CT, _ST, _CP, _SP))
    if abs(ang) < 1e-14:
        return 0.0
    rad, _ = quad(lambda r: radial(ni, li, r) * radial(nj, lj, r) * r ** (2 + p),
                  0, np.inf, epsabs=1e-13, epsrel=1e-13, limit=200)
    val = rad * ang
    return 0.0 if abs(val) < 1e-12 else float(val)


def one_electron_matrix(op: str) -> np.ndarray:
    d = len(BASIS)
    return np.array([[integral(i, j, op) for j in range(d)] for i in range(d)])


# ---------------------------------------------------------------------------
# 2. Hamiltonian and perturbation matrices
# ---------------------------------------------------------------------------
def H0_Hp() -> np.ndarray:
    return np.diag(ENERGIES)


def H0_HH() -> np.ndarray:
    return np.diag(np.add.outer(ENERGIES, ENERGIES).ravel())  # E_mu + E_nu, j = 5 mu + nu


def deltaH_Hp(R: float) -> np.ndarray:
    """dH = -z/R^2 - (2z^2 - x^2 - y^2)/(2R^3) in the 5-state basis."""
    z = one_electron_matrix("z")
    Q = 2 * one_electron_matrix("z2") - one_electron_matrix("x2") - one_electron_matrix("y2")
    return -z / R**2 - Q / (2 * R**3)


def deltaH_HH(R: float) -> np.ndarray:
    """dH_dd = (x_A x_B + y_A y_B - 2 z_A z_B)/R^3 in the 25-state product basis."""
    x, y, z = (one_electron_matrix(o) for o in ("x", "y", "z"))
    return (np.kron(x, x) + np.kron(y, y) - 2 * np.kron(z, z)) / R**3


@dataclass
class Model:
    """Everything needed for one system at one distance."""
    name: str
    R: float
    H0: np.ndarray
    dH: np.ndarray
    ground: int = 0
    E0: np.ndarray = field(init=False)
    d: int = field(init=False)
    q: int = field(init=False)

    def __post_init__(self):
        self.E0 = np.diag(self.H0).copy()
        self.d = self.H0.shape[0]
        self.q = math.ceil(math.log2(self.d))

    @property
    def excited(self) -> list[int]:
        return [k for k in range(self.d) if k != self.ground]


def model(name: str, R: float) -> Model:
    if name == "Hp":
        return Model("Hp", R, H0_Hp(), deltaH_Hp(R))
    if name == "HH":
        return Model("HH", R, H0_HH(), deltaH_HH(R))
    raise ValueError("name must be 'Hp' or 'HH'")


def bitstring(j: int, q: int) -> str:
    """Qiskit-ordered bit string of the integer j (qubit 0 is the rightmost)."""
    return format(j, f"0{q}b")


def hh_index(mu: int, nu: int) -> int:
    return 5 * mu + nu


# ---------------------------------------------------------------------------
# 3. Finite-basis second-order energy by matrix algebra
# ---------------------------------------------------------------------------
def E2_matrix(m: Model) -> float:
    n = m.ground
    return float(sum(abs(m.dH[k, n]) ** 2 / (m.E0[n] - m.E0[k]) for k in m.excited))


# ---------------------------------------------------------------------------
# 4. Embedding and Pauli decomposition
# ---------------------------------------------------------------------------
def embed(M: np.ndarray) -> np.ndarray:
    d = M.shape[0]
    q = math.ceil(math.log2(d))
    Mq = np.zeros((2**q, 2**q), dtype=complex)
    Mq[:d, :d] = M
    return Mq


def pauli_decompose(M: np.ndarray, eps: float = 1e-10):
    """Zero padding + Pauli decomposition, keeping |d_a| > eps.

    Returns a qiskit SparsePauliOp with real coefficients (the matrices are real
    symmetric, so only strings with an even number of Y appear).
    """
    from qiskit.quantum_info import SparsePauliOp
    op = SparsePauliOp.from_operator(embed(M), atol=eps).simplify(atol=eps)
    keep = np.abs(op.coeffs) > eps
    return SparsePauliOp(op.paulis[keep], op.coeffs[keep])


def reconstruction_errors(M: np.ndarray, op) -> tuple[float, float]:
    """(relative Frobenius error, max element error) of sum_a d_a P_a vs embedded M."""
    Mq = embed(M)
    rec = op.to_matrix()
    diff = rec - Mq
    return float(np.linalg.norm(diff) / np.linalg.norm(Mq)), float(np.max(np.abs(diff)))


def x_mask(label: str) -> int:
    """Integer whose bits mark the qubits where the Pauli label has X or Y."""
    q = len(label)
    return sum(1 << b for b in range(q) if label[q - 1 - b] in "XY")


# ---------------------------------------------------------------------------
# 5. Hadamard test
# ---------------------------------------------------------------------------
def hadamard_test_circuit(label: str, n: int, k: int, imag: bool = False, measure: bool = True):
    """Hadamard test for eta = <k|P|n> = <0|U_k^dag P U_n|0>.

    System qubits 0..q-1, ancilla = qubit q. U_n and U_k are products of X gates
    (computational basis states), so controlled-W = CX's + controlled Pauli string.
    Real part: <X_anc>; imaginary part: S^dagger before the last H, <Y_anc>.
    """
    from qiskit import QuantumCircuit
    q = len(label)
    anc = q
    qc = QuantumCircuit(q + 1, 1 if measure else 0)
    qc.h(anc)
    for b in range(q):                      # controlled U_n
        if (n >> b) & 1:
            qc.cx(anc, b)
    for b in range(q):                      # controlled P_a
        s = label[q - 1 - b]
        if s == "X":
            qc.cx(anc, b)
        elif s == "Y":
            qc.cy(anc, b)
        elif s == "Z":
            qc.cz(anc, b)
    for b in range(q):                      # controlled U_k^dagger (= U_k)
        if (k >> b) & 1:
            qc.cx(anc, b)
    if imag:
        qc.sdg(anc)
    qc.h(anc)
    if measure:
        qc.measure(anc, 0)
    return qc


def eta_statevector(qc) -> float:
    """P(0) - P(1) of the ancilla (last qubit), computed exactly."""
    from qiskit.quantum_info import Statevector
    qc2 = qc.remove_final_measurements(inplace=False)
    p = Statevector(qc2).probabilities([qc2.num_qubits - 1])
    return float(p[0] - p[1])


@dataclass
class CircuitSet:
    """All Hadamard-test circuits needed for the ground-state correction."""
    labels: list[str]
    coeffs: np.ndarray
    index: list[tuple[int, int]]   # (k, a) for each circuit
    circuits: list


def build_circuits(m: Model, op, prune: bool = False, imag: bool = False) -> CircuitSet:
    labels = [p.to_label() for p in op.paulis]
    coeffs = np.real(op.coeffs)
    n = m.ground
    circs, index = [], []
    for k in m.excited:
        for a, lab in enumerate(labels):
            if prune and x_mask(lab) != (n ^ k):
                continue            # <k|P|n> = 0 exactly, skip (Handout 5)
            circs.append(hadamard_test_circuit(lab, n, k, imag=imag))
            index.append((k, a))
    return CircuitSet(labels, coeffs, index, circs)


def matrix_elements_statevector(m: Model, cs: CircuitSet) -> dict[int, float]:
    M = {k: 0.0 for k in m.excited}
    for qc, (k, a) in zip(cs.circuits, cs.index):
        M[k] += cs.coeffs[a] * eta_statevector(qc)
    return M


def E2_from_M(m: Model, M: dict) -> float:
    n = m.ground
    return float(sum(abs(M[k]) ** 2 / (m.E0[n] - m.E0[k]) for k in M))


def run_shots(m: Model, cs: CircuitSet, shots: int, seeds) -> list[float]:
    """One E2 estimate per seed (energy computed per repetition, as in the main text)."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    sim = AerSimulator()
    tqc = transpile(cs.circuits, sim, optimization_level=0, seed_transpiler=1234)
    out = []
    for seed in seeds:
        res = sim.run(tqc, shots=shots, seed_simulator=int(seed)).result()
        M = {k: 0.0 for k in m.excited}
        for i, (k, a) in enumerate(cs.index):
            c = res.get_counts(i)
            M[k] += cs.coeffs[a] * (c.get("0", 0) - c.get("1", 0)) / shots
        out.append(E2_from_M(m, M))
    return out


# ---------------------------------------------------------------------------
# 6. Analytical and literature references (Handouts 1-2)
# ---------------------------------------------------------------------------
def E2_finite_basis_exact(name: str, R: float) -> float:
    return -8 * A_DIP**2 / (3 * R**4) if name == "Hp" else -8 * A_DIP**4 / R**6


def coulson_Hp(R):
    return -9 / (4 * R**4) - 15 / (2 * R**6)


def bound_Hp(R):          # Handout 2, constant-denominator bound
    return -8 / (3 * R**4) - 12 / R**6


def pauling_beach_HH(R):
    return -6.49903 / R**6 - 124.399 / R**8


def unsold_HH(R):
    return -6 / R**6


def bound_HH(R):
    return -8 / R**6
