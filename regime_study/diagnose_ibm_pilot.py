import json
import numpy as np
import pandas as pd
from qiskit.quantum_info import Statevector

from run_ibm_pilot import (
    DEST, N, get_job, load_plan, poly
)

np.set_printoptions(precision=6, suppress=True)

with np.load(DEST / "reference.npz") as z:
    ref = {k: z[k] for k in z.files}

with np.load(DEST / "hardware_bitstrings.npz") as z:
    hardware = [z[f"b{k}"] for k in range(5)]

with np.load(DEST / "simulation_probabilities.npz") as z:
    aer = z["probs"]

signs = ref["signs"]
scale = ref["scale"]
q0 = float(ref["q0"])
factor = ref["factor"]
U = ref["U"]

names = ["cal_0", "cal_1", "fold_1", "fold_3", "fold_5"]

def hist(a):
    return np.bincount(a, minlength=256)

def probability(a):
    return hist(a) / len(a)

def polynomial(p):
    return float(poly(signs @ p, scale))

def l2(q):
    return 100 * np.linalg.norm(factor*q-U) / np.linalg.norm(U)

ibm = np.array([probability(a) for a in hardware])

reverse = np.array([
    int(f"{i:08b}"[::-1], 2)
    for i in range(256)
])

# ==========================================
# TEST 1: BITSTRING AND COUNTS CONSISTENCY
# ==========================================

print("\n===== TEST 1: BITSTRING ORDER =====")

job = get_job()
result = job.result()

layout = json.loads(
    (DEST / "pub_layout.json").read_text()
)

groups = layout["groups"]

official = np.zeros((5, 256), dtype=np.int64)

for pub, group in zip(result, groups):
    for key, value in pub.data.c.get_counts().items():
        official[group, int(key, 2)] += value

for k, name in enumerate(names):
    saved = hist(hardware[k])

    same = np.array_equal(saved, official[k])
    reversed_same = np.array_equal(
        saved[reverse], official[k]
    )

    print(
        name,
        "| shots:", saved.sum(),
        "| direct:", same,
        "| reversed:", reversed_same
    )

# ==========================================
# TEST 2: IDEAL CIRCUITS AND CORRELATORS
# ==========================================

print("\n===== TEST 2: CORRELATORS =====")

_, circuits = load_plan()

def ideal_probability(qc):
    active = sorted({
        qc.find_bit(q).index
        for inst in qc.data
        if inst.operation.name != "barrier"
        for q in inst.qubits
    })

    from qiskit import QuantumCircuit

    mapping = {q: i for i, q in enumerate(active)}
    compact = QuantumCircuit(len(active))
    compact.global_phase = qc.global_phase

    measured = {}

    for inst in qc.data:
        op = inst.operation
        old = [
            qc.find_bit(q).index
            for q in inst.qubits
        ]

        if op.name == "measure":
            c = qc.find_bit(inst.clbits[0]).index
            measured[c] = mapping[old[0]]

        elif op.name != "barrier":
            compact.append(
                op, [mapping[q] for q in old]
            )

    measure = [measured[i] for i in range(8)]

    return Statevector.from_instruction(
        compact
    ).probabilities(qargs=measure)

ideal = np.array([
    ideal_probability(qc) for qc in circuits
])

for k in [2, 3, 4]:
    print(
        names[k],
        "| ideal probability difference:",
        np.max(np.abs(ideal[k] - ideal[2]))
    )

np.testing.assert_allclose(
    polynomial(ideal[2]),
    q0,
    rtol=1e-6,
    atol=1e-8
)

print("PASS: ideal polynomial matches checkpoint")

rows = []

for k in [2, 3, 4]:
    for source, p in [
        ("Ideal", ideal[k]),
        ("Aer", aer[k]),
        ("IBM", ibm[k]),
        ("IBM reversed", ibm[k][reverse])
    ]:
        obs = signs @ p
        q = polynomial(p)

        row = {
            "circuit": names[k],
            "source": source,
            "Q": q,
            "L2_pct": l2(q)
        }

        for i, value in enumerate(obs):
            row[f"o{i+1}"] = value

        rows.append(row)

df = pd.DataFrame(rows)

print(df.round(6).to_string(index=False))

# ==========================================
# TEST 3: POLYNOMIAL SENSITIVITY
# ==========================================

print("\n===== TEST 3: SENSITIVITY =====")

o_ideal = signs @ ideal[2]
o_ibm = signs @ ibm[2]
o_aer = signs @ aer[2]

print("Ideal Q:", q0)
print("Aer Q:", float(poly(o_aer, scale)))
print("IBM Q:", float(poly(o_ibm, scale)))

for i in range(3):
    obs = o_ideal.copy()
    obs[i] = o_ibm[i]

    q = float(poly(obs, scale))

    eps = 1e-6
    plus = o_ideal.copy()
    minus = o_ideal.copy()

    plus[i] += eps
    minus[i] -= eps

    derivative = (
        poly(plus, scale) -
        poly(minus, scale)
    ) / (2*eps)

    print(
        f"o{i+1}",
        "| ideal:", o_ideal[i],
        "| IBM:", o_ibm[i],
        "| delta:", o_ibm[i]-o_ideal[i],
        "| dQ/do:", float(derivative),
        "| isolated L2 (%):", l2(q)
    )

# ==========================================
# TEST 4: FOLDING AND READOUT
# ==========================================

print("\n===== TEST 4: FOLDING =====")

for source, probabilities in [
    ("Aer", aer),
    ("IBM", ibm)
]:
    print("\n", source)

    for k in [2, 3, 4]:
        p = probabilities[k]
        obs = signs @ p

        print(
            names[k],
            "| correlators:", obs,
            "| Q:", polynomial(p)
        )

print("\n===== READOUT CALIBRATION =====")

bits = (
    np.arange(256)[:, None] >>
    np.arange(8)
) & 1

for source, probabilities in [
    ("Aer", aer),
    ("IBM", ibm)
]:
    p01 = probabilities[0] @ bits
    p10 = 1 - probabilities[1] @ bits

    print("\n", source)
    print("P(1|0):", p01)
    print("P(0|1):", p10)

    print(
        "Mean assignment error:",
        np.mean((p01+p10)/2)
    )

    print(
        "All-zero probability:",
        probabilities[0, 0]
    )

    print(
        "All-one probability:",
        probabilities[1, 255]
    )

# ==========================================
# TEST 5: BLOCK-LEVEL VARIATION
# ==========================================

print("\n===== TEST 5: BLOCK VARIATION =====")

block_rows = []

for i, (pub, g) in enumerate(zip(result, groups)):
    if g < 2:
        continue

    counts = np.zeros(256)

    for key, value in pub.data.c.get_counts().items():
        counts[int(key, 2)] += value

    p = counts / counts.sum()
    obs = signs @ p

    row = {
        "pub": i,
        "circuit": names[g],
        "Q": polynomial(p)
    }

    for j, value in enumerate(obs):
        row[f"o{j+1}"] = value

    block_rows.append(row)

blocks = pd.DataFrame(block_rows)

for name, group in blocks.groupby("circuit"):
    q = group["Q"]

    print(
        name,
        "| blocks:", len(group),
        "| mean Q:", q.mean(),
        "| std Q:", q.std(),
        "| min Q:", q.min(),
        "| max Q:", q.max(),
        "| first half:", q.iloc[:len(q)//2].mean(),
        "| second half:", q.iloc[len(q)//2:].mean()
    )

df.to_csv(
    DEST / "diagnostic_correlators.csv",
    index=False
)

blocks.to_csv(
    DEST / "diagnostic_blocks.csv",
    index=False
)

print("\nPASS: diagnostics completed")
print("No new QPU execution")

