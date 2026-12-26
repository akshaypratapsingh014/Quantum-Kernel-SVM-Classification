"""Phase 3: quantum feature maps.

A feature map is a parameterised circuit U(x) that encodes a classical data
point x into a quantum state |phi(x)> = U(x)|0...0>.  Number of qubits = number
of features.  Written for Qiskit 2.x (function-based feature maps).

Run from the project root:
    python -m quantum.feature_maps
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import pauli_feature_map, z_feature_map, zz_feature_map
from qiskit.quantum_info import Statevector

FIG_DIR = Path("figures/circuits")
RESULTS_DIR = Path("results")

# Basis used only to count gates / depth in a hardware-like way.
BASIS_GATES = ["h", "p", "rx", "ry", "rz", "cx"]


def build_feature_map(kind: str, n_qubits: int, reps: int = 2,
                      entanglement: str = "linear", paulis=None) -> QuantumCircuit:
    """Return a feature-map circuit.

    kind         : 'Z' | 'ZZ' | 'Pauli'
    n_qubits     : number of features in the data
    reps         : how many times the encoding block is repeated
    entanglement : 'linear' (neighbours only) or 'full' (all pairs); ignored for 'Z'
    paulis       : for 'Pauli' only, e.g. ['Z', 'ZZ'] or ['Y', 'ZZ']
    """
    if kind == "Z":
        return z_feature_map(n_qubits, reps=reps)
    if kind == "ZZ":
        return zz_feature_map(n_qubits, reps=reps, entanglement=entanglement)
    if kind == "Pauli":
        return pauli_feature_map(n_qubits, reps=reps, entanglement=entanglement,
                                 paulis=paulis or ["Z", "ZZ"])
    raise ValueError("kind must be 'Z', 'ZZ' or 'Pauli'")


def circuit_stats(fm: QuantumCircuit) -> dict:
    """Depth and gate counts after expanding into basic gates."""
    flat = transpile(fm, basis_gates=BASIS_GATES, optimization_level=0)
    ops = flat.count_ops()
    return {
        "n_qubits": fm.num_qubits,
        "n_parameters": fm.num_parameters,
        "depth": flat.depth(),
        "total_gates": flat.size(),
        "two_qubit_gates": ops.get("cx", 0),
    }


def encode(fm: QuantumCircuit, x) -> Statevector:
    """Bind one data point x to the circuit and return the quantum state |phi(x)>."""
    bound = fm.assign_parameters(dict(zip(fm.parameters, x)))
    return Statevector(bound)


def fidelity(fm: QuantumCircuit, x1, x2) -> float:
    """|<phi(x1)|phi(x2)>|^2 : the kernel value k(x1, x2). Preview of Phase 4."""
    return float(abs(encode(fm, x1).inner(encode(fm, x2))) ** 2)


def draw(fm: QuantumCircuit, path: Path, title: str):
    """Save a diagram of the circuit written in H / P (phase) / CX gates."""
    flat = transpile(fm, basis_gates=["h", "p", "ry", "cx"], optimization_level=0)
    fig = flat.draw("mpl", fold=40)
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=130, bbox_inches="tight")


def main():
    warnings.filterwarnings("ignore")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # ---- 1. table of all configurations ----
    rows = []
    for n_qubits in (2, 4):
        for reps in (1, 2, 3):
            rows.append({"map": "Z", "paulis": "-", "reps": reps, "entanglement": "none",
                         **circuit_stats(build_feature_map("Z", n_qubits, reps))})
            for ent in ("linear", "full"):
                rows.append({"map": "ZZ", "paulis": "ZZ", "reps": reps, "entanglement": ent,
                             **circuit_stats(build_feature_map("ZZ", n_qubits, reps, ent))})
                for pl in (["Z", "ZZ"], ["Y", "ZZ"]):
                    rows.append({"map": "Pauli", "paulis": "+".join(pl), "reps": reps,
                                 "entanglement": ent,
                                 **circuit_stats(build_feature_map("Pauli", n_qubits, reps, ent, pl))})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "feature_map_stats.csv", index=False)
    print("Circuit sizes (4 qubits, reps=2):")
    print(df[(df.n_qubits == 4) & (df.reps == 2)]
          [["map", "paulis", "entanglement", "depth", "total_gates", "two_qubit_gates"]]
          .to_string(index=False))

    # ---- 2. circuit diagrams ----
    to_draw = [
        ("Z_2q_reps2", build_feature_map("Z", 2, 2)),
        ("ZZ_2q_reps2", build_feature_map("ZZ", 2, 2)),
        ("ZZ_4q_reps1_linear", build_feature_map("ZZ", 4, 1, "linear")),
        ("ZZ_4q_reps1_full", build_feature_map("ZZ", 4, 1, "full")),
        ("Pauli_YZZ_2q_reps1", build_feature_map("Pauli", 2, 1, "linear", ["Y", "ZZ"])),
    ]
    for name, fm in to_draw:
        draw(fm, FIG_DIR / f"{name}.png", name)
    print(f"\nsaved {len(to_draw)} circuit diagrams to {FIG_DIR}/")

    # ---- 3. what does encoding do? fidelity of a few points ----
    zz = build_feature_map("ZZ", 2, 2, "linear")
    a, b, c = np.array([0.5, 1.0]), np.array([0.6, 1.1]), np.array([2.8, 0.2])
    print("\nKernel preview with ZZFeatureMap (2 qubits, reps=2):")
    print(f"  k(a, a) = {fidelity(zz, a, a):.4f}   (a point is identical to itself -> 1)")
    print(f"  k(a, b) = {fidelity(zz, a, b):.4f}   (a and b are close in input space)")
    print(f"  k(a, c) = {fidelity(zz, a, c):.4f}   (a and c are far apart)")


if __name__ == "__main__":
    main()