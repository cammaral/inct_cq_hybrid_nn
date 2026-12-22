import sys
import json
import pickle
import math
from pathlib import Path

import pandas as pd
from qiskit import transpile

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "hardware_study_v2"))
from inference import connect, logical_circuit

OUT = ROOT / "results/hardware_study_v2/transpiler_search"
OUT.mkdir(parents=True, exist_ok=True)

snapshot = pickle.loads(
    (ROOT / "results/hardware_study_v2/calibration/snapshot.pkl").read_bytes()
)

backend = connect().backend("ibm_kingston")
logical = logical_circuit(8, 6)

def evaluate(qc, name):
    ops = qc.count_ops()
    used = sorted({
        qc.find_bit(q).index
        for inst in qc.data
        for q in inst.qubits
    })

    log_fidelity = 0.0
    missing = 0
    n_gates = 0

    for inst in qc.data:
        op = inst.operation.name
        if op in ("barrier", "delay"):
            continue

        qubits = tuple(qc.find_bit(q).index for q in inst.qubits)

        try:
            props = backend.target[op][qubits]
            error = props.error
        except (KeyError, TypeError, AttributeError):
            error = None

        if error is None:
            missing += 1
        else:
            log_fidelity += math.log(max(1 - float(error), 1e-12))

        n_gates += 1

    return {
        "name": name,
        "depth": qc.depth(),
        "cz": ops.get("cz", 0),
        "two_qubit": sum(
            inst.operation.num_qubits == 2 for inst in qc.data
        ),
        "physical_qubits_used": len(used),
        "physical_qubits": str(used),
        "estimated_fidelity": math.exp(log_fidelity),
        "errors_unavailable": missing,
        "total_gates": n_gates,
    }

records = []
circuits = {}

original = snapshot["circuits"]["q8_l6"]
circuits["original"] = original
records.append(evaluate(original, "original"))

for level in (2, 3):
    for seed in (1924, 1925, 1926, 1958, 2024, 2025):
        name = f"L{level}_seed{seed}"

        qc = transpile(
            logical,
            backend=backend,
            optimization_level=level,
            layout_method="sabre",
            routing_method="sabre",
            seed_transpiler=seed,
        )

        circuits[name] = qc
        result = evaluate(qc, name)
        records.append(result)
        print(name, "depth:", result["depth"],
              "CZ:", result["cz"], flush=True)

df = pd.DataFrame(records)
df = df.sort_values(
    ["errors_unavailable", "estimated_fidelity", "two_qubit", "depth"],
    ascending=[True, False, True, True]
)

df.to_csv(OUT / "comparison.csv", index=False)

with open(OUT / "circuits.pkl", "wb") as f:
    pickle.dump(circuits, f)

metadata = {
    "backend": backend.name,
    "reference_snapshot_date": snapshot["calibration_date"],
    "current_calibration_date": str(
        getattr(backend.properties(), "last_update_date", None)
    ),
    "note": "Estimated fidelity uses current calibration and an independent-error approximation."
}
(OUT / "metadata.json").write_text(json.dumps(metadata, indent=2))

print("\n=== RESULTADOS ORDENADOS ===")
print(df[[
    "name", "depth", "cz", "two_qubit",
    "physical_qubits_used", "estimated_fidelity",
    "errors_unavailable"
]].to_string(index=False))

print("\nArquivos salvos em:", OUT)
