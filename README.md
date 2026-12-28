# From Perturbation Theory to Quantum Circuits: code package
## (Second-order corrections for H+p and H⋯H)

Supporting code for the article *From Perturbation Theory to Quantum Circuits: A Computational Project on Long-Range Interactions in Hydrogenic Systems* (submitted to the *Journal of Chemical Education*).

The code computes the second-order perturbation-theory energy E⁽²⁾ for two model
systems, a hydrogen atom and a bare proton (H+p) and two hydrogen atoms (H⋯H),
first classically and then with Hadamard-test circuits on a simulated quantum computer
(Qiskit Aer). Everything is in atomic units and **R is in bohr**.

## Contents

| Path | What it is |
|---|---|
| `notebooks/01_electron_integrals.ipynb` | Notebook 1: one-electron integrals with `numpy`/`scipy`, selection rules, H⁰ and δH, and the data file read by Notebooks 2 and 3 |
| `notebooks/02_matrices_and_mapping.ipynb` | Notebook 2: matrices, finite-basis E⁽²⁾, zero padding and Pauli strings (14 for H+p, 240 for H⋯H) |
| `notebooks/03_hadamard_test.ipynb` | Notebook 3: Hadamard-test circuits for the transition elements, E⁽²⁾ from statevector and from shots |
| `notebooks/source_scripts/` | Small helper modules used by the notebooks (orbitals, E⁽²⁾ formula, file input/output, plots, reference values) |
| `validation/validation.py` | Computes the numbers in the *Computational Validation* section of the article and the shot-convergence figure |
| `validation/pt_qc.py` | Module used by the validation script: basis, integrals to about 10⁻¹³, H⁰ and δH for both models, Pauli decomposition, Hadamard-test circuits, statevector and shot runs, literature references |
| `validation/results/` | Output of the validation script: `validation_results.json`, `placeholders.md` (the values quoted in the article), figures |

The notebooks are saved with their outputs, so they can be read without installing anything.

## Installation

Tested with Python 3.13 and the versions pinned in `requirements.txt`.

```bash
python -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running

**Notebooks.** Open them with `jupyter lab notebooks/` and run them in order (1, 2, 3):
Notebook 1 writes `operator_matrices.pkl`, which Notebooks 2 and 3 read, and Notebook 2
writes `pauli_operators.pkl`, which Notebook 3 reads. Both files are written in
`notebooks/` and are not part of the repository. Notebook 3 takes a few minutes; the
others take seconds.

**Validation.** From the repository root:

```bash
python validation/validation.py --quick          # fewer shots, about 2 minutes
python validation/validation.py                  # full shot study, about 30 minutes
```

The script writes to `validation/results/`.

## Conventions

- Basis order: 1s, 2s, 2px, 2py, 2pz (real orbitals).
- H+p: state μ → |μ⟩ on 3 qubits. H⋯H: product state (μ, ν) → |5μ+ν⟩ on 5 qubits. Unused bit strings are zero padded.
- Qiskit little-endian order: the rightmost character of a Pauli label acts on qubit 0.
- Pauli threshold ε_Pauli = 10⁻¹⁰.
- Each shot-based energy is computed per repetition and then averaged over repetitions.

## License
 
- Code (Python files and notebook code cells): MIT License, see `LICENSE`.
- Text and figures (README, notebook text and figures): Creative Commons Attribution 4.0
  International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
 
## Authors
 
José Aarón Rodríguez-Jiménez, Nonia Vaquero-Sabater and Abel Carreras
