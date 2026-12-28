"""
Second-order energy in a truncated basis (Handout 4), shared by the three notebooks:

    E2_B = sum_{k >= 1} |M_k0|^2 / (E_0 - E_k),     M_k0 = <k| dH |0>

Notebooks 1 and 2 use the exact couplings (first column of the dH matrix);
Notebook 3 uses the couplings estimated with Hadamard-test circuits.
"""
import numpy as np


def E2_B(M0, E):
    """Second-order energy from the couplings M0[k] = <k|dH|0> and the energies E[k] (k = 0: ground state)."""
    M0, E = np.asarray(M0), np.asarray(E)
    return float(sum(abs(M0[k])**2 / (E[0] - E[k]) for k in range(1, len(E))))
