import json
import numpy as np
import pandas as pd

from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    coherent_unitary_error,
    pauli_error
)

from run_ibm_noise import compact_circuit
from run_ibm_pilot import DEST, load_plan, poly

# ==========================================
# Configuration
# ==========================================

ANGLES = [0, -0.08, -0.04, -0.02,
          0.02, 0.04, 0.08]

OUT = DEST / "coherent_noise_study"
OUT.mkdir(exist_ok=True)

with np.load(DEST / "reference.npz") as z:
    ref = {k: z[k] for k in z.files}

with np.load(DEST / "simulation_probabilities.npz") as z:
    baseline = z["probs"]

signs = ref["signs"]
scale = ref["scale"]
factor = ref["factor"]
U = ref["U"]
q0 = float(ref["q0"])

# ==========================================
# Historical IBM noise model
# ==========================================

nd = json.loads(
    (DEST / "noise_execution.json").read_text()
)

for e in nd["errors"]:
    if e["type"] != "qerror":
        continue

    for c in e["instructions"]:
        for i in c:
            if i["name"] in ("kraus", "unitary"):
                d = 2**len(i["qubits"])
                mats = []

                for m in i["params"]:
                    a = np.asarray(m)

                    if a.shape == (d, d, 2):
                        a = a[..., 0] + 1j*a[..., 1]

                    assert a.shape == (d, d)
                    mats.append(a.astype(complex))

                i["params"] = mats

noise = NoiseModel.from_dict(nd)

_, circuits = load_plan()

# ==========================================
# Additional error channels
# ==========================================

ZZ = np.diag([1, -1, -1, 1])

def error_channel(angle, method):

    if method == "Coherent":
        unitary = np.diag(
            np.exp(-0.5j*angle*np.diag(ZZ))
        )

        return coherent_unitary_error(
            unitary
        ).to_instruction()

    if method == "Pauli-twirled":
        p = np.sin(angle/2)**2

        return pauli_error([
            ("II", 1-p),
            ("ZZ", p)
        ]).to_instruction()

    raise ValueError(method)

# ==========================================
# Simulation
# ==========================================

rows = []

for k, folding in [(2, 1), (3, 3), (4, 5)]:

    qc = circuits[k]

    compact, gn, readout, measure, active, physical = (
        compact_circuit(qc, noise)
    )

    native_2q = {
        inst.operation.name
        for inst in qc.data
        if len(inst.qubits) == 2
        and inst.operation.name != "barrier"
    }

    n2q = sum(
        inst.operation.name in native_2q
        and len(inst.qubits) == 2
        for inst in compact.data
    )

    print(
        f"\nFolding {folding}",
        f"| Physical qubits: {active}",
        f"| Native 2Q gates: {native_2q}",
        f"| Number of 2Q gates: {n2q}",
        flush=True
    )

    simulator = AerSimulator(
        method="density_matrix",
        noise_model=gn,
        max_parallel_threads=1
    )

    for angle in ANGLES:

        methods = (
            ["Baseline"] if angle == 0
            else ["Coherent", "Pauli-twirled"]
        )

        for method in methods:

            c = compact.copy_empty_like()

            if angle != 0:
                channel = error_channel(
                    angle, method
                )

            for inst in compact.data:

                qubits = [
                    compact.find_bit(q).index
                    for q in inst.qubits
                ]

                c.append(
                    inst.operation,
                    qubits
                )

                if (
                    angle != 0
                    and len(qubits) == 2
                    and inst.operation.name in native_2q
                ):
                    c.append(channel, qubits)

            c.save_probabilities(
                measure, label="p"
            )

            result = simulator.run(
                c, shots=1
            ).result()

            assert result.success, result.status

            p = np.asarray(
                result.data(0)["p"]
            ) @ readout

            p = np.maximum(p, 0)
            p /= p.sum()

            if angle == 0:
                np.testing.assert_allclose(
                    p, baseline[k],
                    atol=1e-8,
                    rtol=1e-6
                )

            obs = signs @ p
            Q = float(poly(obs, scale))
            pred = factor*Q

            row = {
                "folding": folding,
                "angle": angle,
                "method": method,
                "n2q": n2q,
                "Q": Q,
                "Q_error_pct":
                    100*abs((Q-q0)/q0),
                "L2_pct":
                    100*np.linalg.norm(pred-U)
                    / np.linalg.norm(U)
            }

            for j, value in enumerate(obs):
                row[f"o{j+1}"] = value

            rows.append(row)

            print(row, flush=True)

            pd.DataFrame(rows).to_csv(
                OUT / "results.csv",
                index=False
            )

print("\nPASS: coherent noise study completed")

