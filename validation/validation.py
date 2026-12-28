"""
Computational validation

  1. Operator reconstruction: eps_Pauli, number of retained strings, eps_F, eps_max.
  2. Transition elements: statevector vs matrix (max deviation of nonzero M,
     zero-by-symmetry tolerance, imaginary parts) and statevector energy deviations.
  3. Finite-shot convergence: N_shots, N_rep, mean +- s_E (Eq. shot_statistics),
     Delta E_abs, s_E ~ N^-1/2 check, R dependence of the relative error,
     and Figure fig:shot_convergence.
  4. Long-range comparison: C4^(B), C6^(B), fitted exponents m, and the comparison
     with the analytical estimates and the Coulson / Pauling-Beach values.

Usage (from the repository root):
    python validation/validation.py            # full run (~15 min)
    python validation/validation.py --quick    # fewer shots (~1 min)

Outputs go to validation/results/:
    validation_results.json   all numbers
    placeholders.md           one line per main-text placeholder, ready to paste
    shot_convergence.pdf/png  Figure fig:shot_convergence
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pt_qc as p  # noqa: E402

OUT = HERE / "results"
EPS_PAULI = 1e-10
R_GRID = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]      # bohr, same grid as the SI tables
R_SHOTS = [2.0, 4.0, 6.0, 8.0]
R_FIT = [4.0, 5.0, 6.0, 7.0, 8.0]                  # "long-range interval" for the fit


def sci(x, d=1):
    return f"{x:.{d}e}"


# ---------------------------------------------------------------------------
# 1 + 2. Operator reconstruction and statevector checks
# ---------------------------------------------------------------------------
class EtaCache:
    """eta = <k|P_a|n> from the Hadamard-test circuit (statevector).

    The circuits depend only on (P_a, n, k), not on R, so each one is simulated once.
    """

    def __init__(self):
        self.re, self.im = {}, {}

    def get(self, label, n, k, imag=False):
        store = self.im if imag else self.re
        key = (label, n, k)
        if key not in store:
            store[key] = p.eta_statevector(p.hadamard_test_circuit(label, n, k, imag=imag))
        return store[key]


def exact_checks(name: str, cache: EtaCache) -> dict:
    rows = []
    for R in R_GRID:
        m = p.model(name, R)
        op = p.pauli_decompose(m.dH, EPS_PAULI)
        eF, emax = p.reconstruction_errors(m.dH, op)
        labels = [q.to_label() for q in op.paulis]
        d = np.real(op.coeffs)
        M_sv = {k: sum(d[a] * cache.get(l, m.ground, k) for a, l in enumerate(labels)) for k in m.excited}
        M_im = {k: sum(d[a] * cache.get(l, m.ground, k, imag=True) for a, l in enumerate(labels)) for k in m.excited}
        M_mat = {k: m.dH[k, m.ground] for k in m.excited}
        nz = [k for k in m.excited if abs(M_mat[k]) > 1e-12]
        z = [k for k in m.excited if abs(M_mat[k]) <= 1e-12]
        E_mat, E_sv = p.E2_matrix(m), p.E2_from_M(m, M_sv)
        rows.append(dict(
            R=R, n_pauli=len(op), eps_F=eF, eps_max=emax,
            n_nonzero_M=len(nz), n_zero_M=len(z),
            max_dev_nonzero_M=max(abs(M_sv[k] - M_mat[k]) for k in nz),
            max_abs_zero_M=max(abs(M_sv[k]) for k in z),
            max_abs_imag_M=max(abs(M_im[k]) for k in m.excited),
            E2_mat=E_mat, E2_sv=E_sv, dE_sv=abs(E_sv - E_mat), rel_dE_sv=abs(E_sv - E_mat) / abs(E_mat),
            E2_closed_form=p.E2_finite_basis_exact(name, R),
            n_circuits_full=len(m.excited) * len(op),
            n_circuits_pruned=sum(1 for k in m.excited for l in labels if p.x_mask(l) == (m.ground ^ k)),
        ))
    return dict(rows=rows, n_pauli_H0=len(p.pauli_decompose(p.model(name, 2.0).H0, EPS_PAULI)),
                full_pauli_basis=4 ** p.model(name, 2.0).q)


# ---------------------------------------------------------------------------
# 3. Finite-shot convergence
# ---------------------------------------------------------------------------
def predicted_bias(m, op, N):
    """Expected bias of E2 from Var(M_k) = sum_a d_a^2 (1 - eta_a^2) / N."""
    labels = [q.to_label() for q in op.paulis]
    d = np.real(op.coeffs)
    out = 0.0
    for k in m.excited:
        var = sum(d[a] ** 2 * (1 - (1.0 if p.x_mask(l) == (m.ground ^ k) else 0.0)) for a, l in enumerate(labels)) / N
        out += var / (m.E0[m.ground] - m.E0[k])
    return out


def shot_study(name: str, shots_list, nrep: int, base_seed: int) -> dict:
    rows = []
    for iR, R in enumerate(R_SHOTS):
        m = p.model(name, R)
        op = p.pauli_decompose(m.dH, EPS_PAULI)
        cs = p.build_circuits(m, op)          # full protocol, as described in the main text
        ref = p.E2_matrix(m)
        for iN, N in enumerate(shots_list):
            seeds = [base_seed + 100000 * iR + 1000 * iN + r for r in range(nrep)]
            t = time.time()
            E = np.array(p.run_shots(m, cs, N, seeds))
            mean, sE = float(E.mean()), float(E.std(ddof=1))
            rows.append(dict(R=R, shots=N, nrep=nrep, E2_ref=ref, mean=mean, s_E=sE,
                             sem=sE / np.sqrt(nrep), dE_abs=abs(mean - ref),
                             rel_err=abs(mean - ref) / abs(ref), rel_std=sE / abs(ref),
                             bias_rel=(mean - ref) / abs(ref),
                             predicted_bias_rel=predicted_bias(m, op, N) / abs(ref),
                             frac_reps_within_50pct=float(np.mean(np.abs(E - ref) < 0.5 * abs(ref))),
                             estimates=E.tolist(), seconds=time.time() - t))
            print(f"  {name} R={R:.0f} N={N:>6}: mean={mean:.4e} s_E={sE:.2e} ref={ref:.4e} "
                  f"({time.time() - t:.1f} s)", flush=True)
    # slope of log s_E vs log N, per R
    slopes = {}
    for R in R_SHOTS:
        rr = [r for r in rows if r["R"] == R and r["s_E"] > 0]
        slopes[R] = float(np.polyfit(np.log([r["shots"] for r in rr]), np.log([r["s_E"] for r in rr]), 1)[0])
    return dict(rows=rows, slope_sE_vs_N=slopes, n_circuits=len(cs.circuits))


# ---------------------------------------------------------------------------
# 4. Long-range comparison
# ---------------------------------------------------------------------------
def fit_exponent(R, E, w=None):
    x, y = np.log(R), np.log(np.abs(E))
    A = np.vstack([np.ones_like(x), x]).T
    if w is None:
        w = np.ones_like(x)
    W = np.sqrt(w)
    (lnC, slope), *_ = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)
    return float(-slope), float(np.exp(lnC))


def long_range(exact, shots) -> dict:
    out = {}
    for name, power, refs in [
        ("Hp", 4, dict(coulson_C4=9 / 4, bound_C4=8 / 3)),
        ("HH", 6, dict(pauling_beach_C6=6.49903, unsold_C6=6.0, bound_C6=8.0)),
    ]:
        rows = [r for r in exact[name]["rows"] if r["R"] in R_FIT]
        R = np.array([r["R"] for r in rows])
        E = np.array([r["E2_sv"] for r in rows])
        C = (-R**power * E).tolist()
        m_sv, C_sv = fit_exponent(R, E)
        best = max(r["shots"] for r in shots[name]["rows"])
        sr = [r for r in shots[name]["rows"] if r["shots"] == best and r["R"] >= 4]
        Rs = np.array([r["R"] for r in sr])
        Es = np.array([r["mean"] for r in sr])
        w = 1 / (np.array([r["sem"] for r in sr]) / np.abs(Es)) ** 2
        m_sh, C_sh = fit_exponent(Rs, Es, w)
        CB = float(np.mean(C))
        frac = {k: CB / v for k, v in refs.items()}
        out[name] = dict(power=power, R_fit=R.tolist(), C_B_of_R=C, C_B=CB,
                         C_B_closed_form=(8 * p.A_DIP**2 / 3) if name == "Hp" else 8 * p.A_DIP**4,
                         m_fit_statevector=m_sv, C_fit_statevector=C_sv,
                         m_fit_shots=m_sh, C_fit_shots=C_sh, shots_used_in_fit=best,
                         references=refs, fraction_of_reference=frac)
    # Coulson's H+p expression also has -15/(2R^6); the 5-state basis gives 0 for it
    out["Hp"]["coulson_C6_term"] = 7.5
    out["Hp"]["basis_C6_term"] = 0.0
    return out


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def make_figure(shots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ramp = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]     # one hue, light -> dark = short -> long R
    markers = ["o", "s", "^", "D"]
    titles = {"Hp": r"H + p$^+$", "HH": r"H$\cdots$H"}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex="col")
    for col, name in enumerate(["Hp", "HH"]):
        rows = shots[name]["rows"]
        for i, R in enumerate(R_SHOTS):
            rr = [r for r in rows if r["R"] == R]
            N = np.array([r["shots"] for r in rr])
            kw = dict(color=ramp[i], marker=markers[i], ms=5, lw=1.5, label=f"R = {R:.0f} bohr")
            axes[0, col].errorbar(N, [r["mean"] / r["E2_ref"] for r in rr],
                                  yerr=[r["sem"] / abs(r["E2_ref"]) for r in rr], capsize=2, **kw)
            axes[1, col].plot(N, [r["rel_std"] for r in rr], **kw)
        N_all = np.array(sorted({r["shots"] for r in rows}), dtype=float)
        top = max(r["rel_std"] for r in rows if r["shots"] == N_all[0])
        axes[1, col].plot(N_all, top * np.sqrt(N_all[0] / N_all), color="#6b6b6b", ls="--", lw=1,
                          label=r"$\propto N_{\mathrm{shots}}^{-1/2}$")
        axes[0, col].axhline(1.0, color="#6b6b6b", lw=1, ls=":")
        axes[0, col].set_title(titles[name])
        axes[0, col].set_ylabel(r"$\overline{E}^{(2)} / E^{(2),\mathrm{mat}}_{n,B}$")
        axes[1, col].set_ylabel(r"$s_E / |E^{(2),\mathrm{mat}}_{n,B}|$")
        axes[1, col].set_xlabel(r"$N_{\mathrm{shots}}$")
        for ax in axes[:, col]:
            ax.set_xscale("log")
            ax.grid(True, color="#e6e6e6", lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[1, col].set_yscale("log")
    axes[1, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "shot_convergence.pdf")
    fig.savefig(OUT / "shot_convergence.png", dpi=200)


# ---------------------------------------------------------------------------
# Placeholder summary
# ---------------------------------------------------------------------------
def placeholders(res) -> str:
    ex, sh, lr = res["exact"], res["shots"], res["long_range"]

    def mx(name, key):
        return max(r[key] for r in ex[name]["rows"])

    def rng(name, key):
        v = [r[key] for r in sh[name]["rows"]]
        return min(v), max(v)

    lines = ["# Values Computational Validation in main text:", "",
             f"Generated by validation/validation.py on {res['meta']['date']} "
             f"(Qiskit {res['meta']['qiskit']}, qiskit-aer {res['meta']['qiskit_aer']}). "
             f"R grid: {R_GRID} bohr; shots at R = {R_SHOTS} bohr.", "",
             "## Operator reconstruction", "",
             f"- epsilon_Pauli = {sci(EPS_PAULI, 0)}",
             f"- retained Pauli strings: H+p = {ex['Hp']['rows'][0]['n_pauli']} (of {ex['Hp']['full_pauli_basis']}), "
             f"H...H = {ex['HH']['rows'][0]['n_pauli']} (of {ex['HH']['full_pauli_basis']}); "
             f"same count at every R: {len({r['n_pauli'] for r in ex['Hp']['rows']}) == 1 and len({r['n_pauli'] for r in ex['HH']['rows']}) == 1}",
             f"- eps_F <= {sci(mx('Hp', 'eps_F'))} (H+p) and {sci(mx('HH', 'eps_F'))} (H...H)",
             f"- eps_max <= {sci(mx('Hp', 'eps_max'))} (H+p) and {sci(mx('HH', 'eps_max'))} (H...H)",
             "- statement: the Pauli expansion reproduced the padded matrices to machine precision "
             "(errors at the 1e-16 level, i.e. double-precision round-off).", "",
             "## Transition matrix elements and statevector energies", "",
             f"- max deviation of the nonzero M_kn (statevector vs matrix): "
             f"{sci(mx('Hp', 'max_dev_nonzero_M'))} (H+p), {sci(mx('HH', 'max_dev_nonzero_M'))} (H...H)",
             f"- elements zero by symmetry recovered as zero within "
             f"{sci(max(mx('Hp', 'max_abs_zero_M'), mx('HH', 'max_abs_zero_M')))} "
             f"({ex['Hp']['rows'][0]['n_zero_M']} of 4 for H+p, {ex['HH']['rows'][0]['n_zero_M']} of 24 for H...H)",
             f"- imaginary components: zero within numerical precision (max |Im M| = "
             f"{sci(max(mx('Hp', 'max_abs_imag_M'), mx('HH', 'max_abs_imag_M')))})",
             f"- largest statevector energy deviations: {sci(mx('Hp', 'dE_sv'))} Eh (H+p) and "
             f"{sci(mx('HH', 'dE_sv'))} Eh (H...H); largest relative: {sci(mx('Hp', 'rel_dE_sv'))} and "
             f"{sci(mx('HH', 'rel_dE_sv'))}", "",
             "## Finite-shot convergence", "",
             f"- N_shots = {sorted({r['shots'] for r in sh['Hp']['rows']})} (H+p), "
             f"{sorted({r['shots'] for r in sh['HH']['rows']})} (H...H)",
             f"- N_rep = {sh['Hp']['rows'][0]['nrep']} (H+p), {sh['HH']['rows'][0]['nrep']} (H...H)",
             f"- circuits per energy estimate (full protocol, Re part only): "
             f"{sh['Hp']['n_circuits']} (H+p), {sh['HH']['n_circuits']} (H...H)",
             f"- slope of log s_E vs log N_shots: " + ", ".join(
                 f"{n}: " + "/".join(f"{v:.2f}" for v in sh[n]['slope_sE_vs_N'].values()) for n in ("Hp", "HH"))
             + f" (R = {R_SHOTS}; expected -0.5)", ""]
    lines.append("| system | R | N_shots | mean E2 | s_E | E2_mat | Delta E_abs | s_E/|E2_mat| | bias/|E2_mat| (pred.) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for n in ("Hp", "HH"):
        for r in sh[n]["rows"]:
            lines.append(f"| {n} | {r['R']:.0f} | {r['shots']} | {r['mean']:.4e} | {r['s_E']:.2e} | "
                         f"{r['E2_ref']:.4e} | {r['dE_abs']:.2e} | {r['rel_std']:.3f} | "
                         f"{r['bias_rel']:+.3f} ({r['predicted_bias_rel']:+.3f}) |")
    lines += ["", "## Long-range comparison", "",
              f"- fitted exponent m (R = {R_FIT}): statevector {lr['Hp']['m_fit_statevector']:.4f} (H+p), "
              f"{lr['HH']['m_fit_statevector']:.4f} (H...H); from the {lr['Hp']['shots_used_in_fit']}-shot means "
              f"{lr['Hp']['m_fit_shots']:.2f} (H+p), {lr['HH']['m_fit_shots']:.2f} (H...H, "
              f"{lr['HH']['shots_used_in_fit']} shots)",
              f"- C4^(B) = {lr['Hp']['C_B']:.4f} (closed form 8a^2/3 = {lr['Hp']['C_B_closed_form']:.4f}); "
              f"constant over R to {np.ptp(lr['Hp']['C_B_of_R']):.1e}",
              f"- C6^(B) = {lr['HH']['C_B']:.4f} (closed form 8a^4 = {lr['HH']['C_B_closed_form']:.4f}); "
              f"constant over R to {np.ptp(lr['HH']['C_B_of_R']):.1e}",
              f"- comparison: C4^(B) is {100 * lr['Hp']['fraction_of_reference']['coulson_C4']:.0f}% of Coulson's 9/4 and "
              f"{100 * lr['Hp']['fraction_of_reference']['bound_C4']:.0f}% of the bound 8/3; the basis gives no R^-6 term "
              f"for H+p (Coulson: 15/2). C6^(B) is {100 * lr['HH']['fraction_of_reference']['pauling_beach_C6']:.0f}% of "
              f"Pauling-Beach (6.499), {100 * lr['HH']['fraction_of_reference']['unsold_C6']:.0f}% of Unsold (6) and "
              f"{100 * lr['HH']['fraction_of_reference']['bound_C6']:.0f}% of the bound (8).",
              "- suggested sentence: The finite-basis calculation reproduces the expected R^-4 and R^-6 laws "
              "exactly, but underestimates both coefficients: the five-state basis recovers about two thirds of "
              "Coulson's C4 and less than 40% of the Pauling-Beach C6, because the omitted n >= 3 bound states and "
              "the continuum carry most of the polarizability. Because every term in the second-order sum is "
              "negative, the truncated value is a lower bound in magnitude, |E_B| < |E_exact| < |E_bound|."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer shots and repetitions")
    ap.add_argument("--seed", type=int, default=20261122)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.quick:
        cfg = dict(Hp=dict(shots=[100, 1000, 10000], nrep=5), HH=dict(shots=[100, 1000], nrep=3))
    else:
        cfg = dict(Hp=dict(shots=[100, 1000, 10000, 100000], nrep=10), HH=dict(shots=[100, 1000, 10000], nrep=5))

    import qiskit
    import qiskit_aer
    res = dict(meta=dict(date=time.strftime("%Y-%m-%d"), qiskit=qiskit.__version__,
                         qiskit_aer=qiskit_aer.__version__, eps_pauli=EPS_PAULI, R_grid=R_GRID,
                         R_shots=R_SHOTS, R_fit=R_FIT, config=cfg, seed=args.seed),
               exact={}, shots={})
    for name in ("Hp", "HH"):
        t = time.time()
        res["exact"][name] = exact_checks(name, EtaCache())
        print(f"[{name}] operator + statevector checks done ({time.time() - t:.0f} s)", flush=True)
    for i, name in enumerate(("Hp", "HH")):
        res["shots"][name] = shot_study(name, cfg[name]["shots"], cfg[name]["nrep"], args.seed + 10**7 * i)
    res["long_range"] = long_range(res["exact"], res["shots"])

    (OUT / "validation_results.json").write_text(json.dumps(res, indent=1))
    (OUT / "placeholders.md").write_text(placeholders(res))
    make_figure(res["shots"])
    print((OUT / "placeholders.md").read_text())


if __name__ == "__main__":
    main()
