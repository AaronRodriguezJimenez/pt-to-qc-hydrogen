"""
Hydrogen orbitals in atomic units (Notebook 1, section 1).

    R_nl(n, l, r)                 normalized radial function
    Y_lm_real(l, m, theta, phi)   angular part: s (l = 0) and the real p orbitals
                                  px (m = -1), pz (m = 0), py (m = +1)

The formulas are written out in Notebook 1. This file only hides how they map onto scipy
(generalized Laguerre polynomials, the argument order of sph_harm_y, phase conventions).
"""
import numpy as np
from scipy.special import factorial, genlaguerre, sph_harm_y


def R_nl(n, l, r):
    """Normalized radial part of the hydrogen wavefunction (atomic units)."""
    rho = 2 * r / n
    norm = np.sqrt((2.0 / n)**3 * factorial(n - l - 1) / (2 * n * factorial(n + l)))
    return norm * rho**l * np.exp(-rho / 2) * genlaguerre(n - l - 1, 2 * l + 1)(rho)


def Y_lm_real(l, m, theta, phi):
    """Angular part: s (l = 0) and the real p orbitals px (m=-1), pz (m=0), py (m=+1)."""
    if l == 1 and m == -1:
        return (sph_harm_y(1, -1, theta, phi) - sph_harm_y(1, 1, theta, phi)) / np.sqrt(2)
    if l == 1 and m == 1:
        return 1j * (sph_harm_y(1, -1, theta, phi) + sph_harm_y(1, 1, theta, phi)) / np.sqrt(2)
    return sph_harm_y(l, m, theta, phi)
