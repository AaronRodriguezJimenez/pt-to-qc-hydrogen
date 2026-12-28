"""
Small data containers used in the notebooks.

    BasisFunction(name, n, l, m)                       one hydrogen orbital |n l m>              (Notebook 1, section 1.1)
    Operator(name, radial_power, angular_function)     an operator of the form r^p f(theta, phi) (Notebook 1, section 1.1)
    CircuitSet(n_states, labels, coeffs, index, circuits)
                                                       Hadamard-test circuits and their (k, a)   (Notebook 3, section 3)
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class BasisFunction:
    """One hydrogen orbital |n l m> (real p orbitals: m = -1 -> px, m = 0 -> pz, m = +1 -> py)."""
    name: str
    n: int
    l: int
    m: int

    def get_energy(self):
        """Exact energy -1/(2 n^2), hartree."""
        return -1 / (2 * self.n**2)


@dataclass
class Operator:
    """An operator of the form r^p f(theta, phi)."""
    name: str
    radial_power: int
    angular_function: Callable


@dataclass
class CircuitSet:
    """All Hadamard-test circuits for one operator, with the bookkeeping circuit i <-> (k, a)."""
    n_states: int                    # number of basis states (5 or 25); excited states k = 1..n_states-1
    labels: list[str]                # Pauli labels P_a
    coeffs: np.ndarray               # coefficients d_a
    index: list[tuple[int, int]]     # (k, a) of each circuit
    circuits: list                   # the QuantumCircuits
