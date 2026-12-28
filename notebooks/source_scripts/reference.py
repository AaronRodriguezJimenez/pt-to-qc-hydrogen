"""
Reference values, used ONLY for checking the results of the notebooks.

1. One-electron integrals over the 5-state basis (1s, 2s, 2px, 2py, 2pz), computed
   independently of the grid integrals of Notebook 1:
     - radial part: adaptive quadrature (scipy.integrate.quad) on [0, infinity);
     - angular part: Gauss-Legendre points in cos(theta) times a uniform grid in phi.
       For s and p orbitals and the operators x, y, z, x^2, y^2, z^2 the integrand is a
       low-degree polynomial in cos(theta) times a trigonometric polynomial in phi, so this
       rule is exact (up to rounding) with a few points.
   The real p orbitals are written directly in Cartesian form, e.g. px = sqrt(3/4pi) sin(theta) cos(phi).

2. Closed forms of E2 in the 5-state basis (Handout 4, derived in Notebook 1, section 5):
     - H + p:   E2_B = -8 a^2 / (3 R^4),   H...H:   E2_B = -8 a^4 / R^6,   a = 128 sqrt(2) / 243

3. Complete-basis E2 curves from the literature (Handout 1), in hartree, R in bohr:
     - H + p, Coulson:          E2 = -9/(4 R^4) - 15/(2 R^6)
     - H...H, Pauling-Beach:    E2 = -6.49903/R^6 - 124.399/R^8
"""
import numpy as np
from scipy.integrate import quad

from source_scripts.orbitals import R_nl

A_EXACT = 128 * np.sqrt(2) / 243     # a = <2pz|z|1s>

# Basis in the order used everywhere: name -> (n, l, real angular function)
_C0 = np.sqrt(1 / (4 * np.pi))
_C1 = np.sqrt(3 / (4 * np.pi))
BASIS = {
    "1s":  (1, 0, lambda t, p: _C0 * np.ones_like(t)),
    "2s":  (2, 0, lambda t, p: _C0 * np.ones_like(t)),
    "2px": (2, 1, lambda t, p: _C1 * np.sin(t) * np.cos(p)),
    "2py": (2, 1, lambda t, p: _C1 * np.sin(t) * np.sin(p)),
    "2pz": (2, 1, lambda t, p: _C1 * np.cos(t)),
}

# Operators: name -> (radial power p, angular function f(theta, phi))
OPERATORS = {
    "x":  (1, lambda t, p: np.sin(t) * np.cos(p)),
    "y":  (1, lambda t, p: np.sin(t) * np.sin(p)),
    "z":  (1, lambda t, p: np.cos(t)),
    "x2": (2, lambda t, p: (np.sin(t) * np.cos(p))**2),
    "y2": (2, lambda t, p: (np.sin(t) * np.sin(p))**2),
    "z2": (2, lambda t, p: np.cos(t)**2),
}


def radial_integral(n1, l1, n2, l2, p):
    """int_0^inf R_n1l1(r) R_n2l2(r) r^(2+p) dr with adaptive quadrature."""
    val, _ = quad(lambda r: R_nl(n1, l1, r) * R_nl(n2, l2, r) * r**(2 + p),
                  0, np.inf, epsabs=1e-14, epsrel=1e-13, limit=200)
    return val


def angular_integral(Y1, Y2, f, num_points=16):
    """int Y1 f Y2 sin(theta) dtheta dphi: Gauss-Legendre in cos(theta), uniform in phi."""
    u, w = np.polynomial.legendre.leggauss(num_points)
    phi = np.linspace(0, 2 * np.pi, 2 * num_points, endpoint=False)
    T, P = np.meshgrid(np.arccos(u), phi, indexing="ij")
    integrand = Y1(T, P) * f(T, P) * Y2(T, P)
    return float(np.sum(w[:, None] * integrand) * (phi[1] - phi[0]))


def integral(name1, name2, op_name):
    """<name1| op |name2>, e.g. integral('2pz', '1s', 'z') = 128 sqrt(2) / 243."""
    n1, l1, Y1 = BASIS[name1]
    n2, l2, Y2 = BASIS[name2]
    p, f = OPERATORS[op_name]
    ang = angular_integral(Y1, Y2, f)
    if abs(ang) < 1e-14:
        return 0.0
    return radial_integral(n1, l1, n2, l2, p) * ang


def one_electron_matrix(op_name):
    """5 x 5 reference matrix <i| op |j> in the basis 1s, 2s, 2px, 2py, 2pz."""
    names = list(BASIS)
    return np.array([[integral(a, b, op_name) for b in names] for a in names])


def E2_closed_Hp(R):
    """E2 of H + p in the 5-state basis, -8 a^2 / (3 R^4), hartree."""
    R = np.asarray(R, dtype=float)
    return -8 * A_EXACT**2 / (3 * R**4)


def E2_closed_HH(R):
    """E2 of H...H in the 5-state basis, -8 a^4 / R^6, hartree."""
    R = np.asarray(R, dtype=float)
    return -8 * A_EXACT**4 / R**6


def coulson_Hp(R):
    """Complete-basis E2 of H + p (Coulson), hartree."""
    R = np.asarray(R, dtype=float)
    return -9 / (4 * R**4) - 15 / (2 * R**6)


def pauling_beach_HH(R):
    """Complete-basis E2 of H...H (Pauling-Beach dispersion series), hartree."""
    R = np.asarray(R, dtype=float)
    return -6.49903 / R**6 - 124.399 / R**8
