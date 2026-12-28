"""
Plotting helpers shared by the notebooks. No physics here: only matplotlib.

    set_style()                                  common look of all figures
    plot_matrices(mats, labels, title)           heat maps of small matrices (Notebook 1)
    plot_decomposition(op, title)                bar chart of Pauli coefficients (Notebook 2)
    plot_E2_curves(R, E2_Hp, E2_HH, label)       E2 vs R with closed forms and literature (Notebooks 1, 3)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from source_scripts import reference as ref

BLUE, ORANGE, AQUA, GRAY = '#2a78d6', '#eb6834', '#1baf7a', '#898781'


def set_style():
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': '#e4e3df', 'grid.linewidth': 0.6,
                         'lines.linewidth': 2, 'figure.dpi': 110})


def plot_matrices(mats, labels, title=None):
    """Heat maps side by side; mats = [(name, matrix), ...]. Elements above 1e-3 are printed."""
    fig, axs = plt.subplots(1, len(mats), figsize=(3 * len(mats), 3.3))
    cmap = LinearSegmentedColormap.from_list('div', [BLUE, '#f0efec', ORANGE])
    n = len(labels)
    for ax, (name, M) in zip(np.atleast_1d(axs), mats):
        v = np.abs(M).max()
        ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -v, v))
        ax.set_xticks(range(n), labels, fontsize=8)
        ax.set_yticks(range(n), labels, fontsize=8)
        ax.grid(False)
        ax.set_title(name)
        for i in range(n):
            for j in range(n):
                if abs(M[i, j]) > 1e-3:
                    ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7, color='#0b0b0b')
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_decomposition(op, title):
    """Bar chart of the coefficients d_a of a SparsePauliOp, sorted by |d_a|."""
    labels = np.array(op.paulis.to_labels())
    coeffs = op.coeffs.real
    idx = np.argsort(np.abs(coeffs))[::-1]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(len(coeffs)), coeffs[idx], color=BLUE)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels[idx], rotation=90, fontsize=7 if len(labels) > 50 else 9)
    ax.set_xlabel('Pauli strings')
    ax.set_ylabel('Coefficient')
    ax.set_title(title)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.grid(axis='x', visible=False)
    plt.tight_layout()
    plt.show()


def plot_E2_curves(R_values, E2_Hp, E2_HH, label='5-state basis'):
    """-E2 vs R for both models: given points, closed form in the 5-state basis, literature curve."""
    Rf = np.linspace(min(R_values), max(R_values), 100)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, E, closed, lit, title in [
            (axs[0], E2_Hp, ref.E2_closed_Hp(Rf), ref.coulson_Hp(Rf), 'H + p'),
            (axs[1], E2_HH, ref.E2_closed_HH(Rf), ref.pauling_beach_HH(Rf), r'H$\cdots$H')]:
        ax.semilogy(R_values, -np.asarray(E), 'o', color=BLUE, ms=6, label=label)
        ax.semilogy(Rf, -closed, '-', color=AQUA, label='closed form, 5-state basis')
        ax.semilogy(Rf, -lit, '--', color=GRAY, label='complete basis (literature)')
        ax.set_xlabel('R (bohr)')
        ax.set_ylabel(r'$-E^{(2)}$ (hartree)')
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.show()
