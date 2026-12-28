"""
Reading and writing the two files that connect the notebooks (plain pickle).

operator_matrices.pkl  written by Notebook 1, read by Notebooks 2 and 3
    data['basis']        ['1s', '2s', '2px', '2py', '2pz']
    data['integrals']    {'x', 'y', 'z', 'x2', 'y2', 'z2'} -> 5x5 arrays
    data['R_values']     distances (bohr)
    data['Hp']           {'H0': 5x5,   'dH': {R: 5x5}}
    data['HH']           {'H0': 25x25, 'dH': {R: 25x25}}    (product state j = 5*mu + nu)
    data['units']        'hartree, bohr'

pauli_operators.pkl    written by Notebook 2, read by Notebook 3
    ops['R_values']      distances (bohr)
    ops['Hp']            {'H0': SparsePauliOp, 'dH': {R: SparsePauliOp}}    3 qubits
    ops['HH']            {'H0': SparsePauliOp, 'dH': {R: SparsePauliOp}}    5 qubits
"""
import os
import pickle

MATRIX_FILE = "operator_matrices.pkl"
PAULI_FILE = "pauli_operators.pkl"


def _write(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"{path} written ({os.path.getsize(path) / 1024:.0f} KB)")


def _read(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def write_matrix_file(data, path=MATRIX_FILE):
    """Save the dictionary of matrices built in Notebook 1."""
    _write(data, path)


def read_matrix_file(path=MATRIX_FILE):
    """Load the dictionary of matrices written by Notebook 1."""
    return _read(path)


def write_pauli_file(ops, path=PAULI_FILE):
    """Save the dictionary of Pauli operators built in Notebook 2."""
    _write(ops, path)


def read_pauli_file(path=PAULI_FILE):
    """Load the dictionary of Pauli operators written by Notebook 2."""
    return _read(path)
