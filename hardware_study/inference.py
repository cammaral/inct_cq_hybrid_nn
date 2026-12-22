import argparse
import pickle
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from common import (
    OUT, ARCHS, SEEDS, SHOTS,
    load_reference
)

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector

from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, QuantumError

from pathlib import Path
from qiskit_ibm_runtime import QiskitRuntimeService


def connect():
    return QiskitRuntimeService(
        filename=str(Path.home() / ".qiskit" / "inct_open.json"),
        name="inct_open",
        plans_preference=["open"]
    )


CALIBRATION = OUT / "calibration"
BUNDLE = CALIBRATION / "snapshot.pkl"

SCALES = np.array([1., 3., 5.])

ALLOCATIONS = {
    "uniform": np.array([1/3, 1/3, 1/3]),
    "60-20-20": np.array([0.6, 0.2, 0.2])
}

LINEAR = np.linalg.pinv(
    np.column_stack([np.ones(3), SCALES])
)[0]

QUADRATIC = np.linalg.inv(
    np.column_stack([
        np.ones(3), SCALES, SCALES**2
    ])
)[0]


# ============================================================
# CIRCUIT
# ============================================================

def logical_circuit(n, layers):
    theta = ParameterVector("theta", 2*n*layers)

    qc = QuantumCircuit(n, n)

    for layer in range(layers):

        for q in range(n):
            j = 2*(layer*n + q)

            qc.ry(theta[j], q)
            qc.rz(theta[j+1], q)

        for q in range(n):
            qc.cz(q, (q+1) % n)

    qc.h(range(n))
    qc.measure(range(n), range(n))

    return qc


# ============================================================
# CALIBRATION -- READ ONLY, NO QPU EXECUTION
# ============================================================

def prepare(backend_name):

    CALIBRATION.mkdir(parents=True, exist_ok=True)

    if BUNDLE.exists():
        raise FileExistsError(
            f"Calibration already exists: {BUNDLE}"
        )

    service = connect()
    backend = service.backend(backend_name)

    noise = NoiseModel.from_backend(backend)

    assert not noise.is_ideal()

    circuits = {}

    for arch, (n, layers) in ARCHS.items():

        isa = transpile(
            logical_circuit(n, layers),
            backend=backend,
            optimization_level=3,
            seed_transpiler=1924
        )

        circuits[arch] = isa

    props = backend.properties()

    bundle = {
        "backend": backend_name,
        "created": datetime.now(
            timezone.utc
        ).isoformat(),
        "calibration_date": str(
            getattr(props, "last_update_date", None)
        ),
        "noise": noise.to_dict(),
        "circuits": circuits
    }

    payload = pickle.dumps(bundle)

    BUNDLE.write_bytes(payload)

    info = {
        "backend": backend_name,
        "created": bundle["created"],
        "calibration_date": bundle["calibration_date"],
        "sha256": hashlib.sha256(payload).hexdigest()
    }

    (CALIBRATION / "metadata.json").write_text(
        json.dumps(info, indent=2)
    )

    print(json.dumps(info, indent=2))
    print("Calibration saved. No QPU jobs submitted.")


# ============================================================
# COMPACT CIRCUIT AND CALIBRATED NOISE
# ============================================================

def compact_circuit(isa, noise, n):

    active = sorted({
        isa.find_bit(q).index
        for inst in isa.data
        if inst.operation.name != "barrier"
        for q in inst.qubits
    })

    if len(active) > 12:
        raise RuntimeError(
            f"Routing requires {len(active)} active qubits."
        )

    mapping = {
        old: new
        for new, old in enumerate(active)
    }

    qc = QuantumCircuit(len(active))
    qc.global_phase = isa.global_phase

    measured = {}

    for inst in isa.data:

        op = inst.operation

        old = [
            isa.find_bit(q).index
            for q in inst.qubits
        ]

        if op.name == "measure":

            c = isa.find_bit(inst.clbits[0]).index
            measured[c] = old[0]

        elif op.name != "barrier":

            assert not inst.clbits

            assert not set(old).intersection(
                measured.values()
            )

            assert op.name not in ("reset", "delay")

            qc.append(
                op,
                [mapping[q] for q in old]
            )

    assert set(measured) == set(range(n))

    physical = [measured[i] for i in range(n)]

    gate_noise = NoiseModel(
        basis_gates=noise.basis_gates
    )

    readout = {
        q: np.eye(2)
        for q in physical
    }

    measurement_errors = []

    for error in noise.to_dict()["errors"]:

        kind = error["type"]
        groups = error.get("gate_qubits")

        if kind == "qerror":

            qe = QuantumError.from_dict(error)

            operations = [
                op for op in error["operations"]
                if op != "measure"
            ]

            if operations:

                if groups is None:

                    gate_noise.add_all_qubit_quantum_error(
                        qe, operations
                    )

                else:

                    for group in groups:

                        if all(q in mapping for q in group):

                            gate_noise.add_quantum_error(
                                qe,
                                operations,
                                [mapping[q] for q in group]
                            )

            if "measure" in error["operations"]:

                if groups is None:
                    assert qe.num_qubits == 1
                    groups_m = [(q,) for q in physical]
                else:
                    groups_m = groups

                for group in groups_m:

                    if all(q in physical for q in group):

                        measurement_errors.append((
                            qe,
                            [mapping[q] for q in group]
                        ))

        elif kind == "roerror":

            if groups is None:
                raise RuntimeError(
                    "Unsupported global readout error."
                )

            for group in groups:

                if len(group) != 1:
                    raise RuntimeError(
                        "Correlated readout errors require "
                        "explicit treatment."
                    )

                q = group[0]

                if q in readout:

                    readout[q] = np.asarray(
                        error["probabilities"],
                        dtype=float
                    )

        else:

            raise RuntimeError(
                f"Unsupported noise entry: {kind}"
            )

    assert not gate_noise.is_ideal()

    R = np.array([[1.]])

    for q in reversed(physical):
        R = np.kron(R, readout[q])

    np.testing.assert_allclose(
        R.sum(axis=1), 1., atol=1e-10
    )

    measure = [mapping[q] for q in physical]

    simulator = AerSimulator(
        method="density_matrix",
        noise_model=gate_noise,
        max_parallel_threads=2
    )

    return (
        qc, simulator, R, measure,
        measurement_errors, physical
    )


# ============================================================
# TWO-QUBIT GATE FOLDING
# ============================================================

def fold(qc, scale):

    assert scale in (1, 3, 5)

    folded = qc.copy_empty_like()

    for inst in qc.data:

        op = inst.operation

        qubits = [
            qc.find_bit(q).index
            for q in inst.qubits
        ]

        repetitions = 1

        if len(qubits) == 2 and scale > 1:

            U = np.asarray(op.to_matrix())

            UU = U @ U

            phase = np.trace(UU) / len(UU)

            np.testing.assert_allclose(
                UU,
                phase * np.eye(len(UU)),
                atol=1e-9
            )

            assert np.isclose(
                abs(phase), 1., atol=1e-9
            )

            repetitions = scale

        for _ in range(repetitions):
            folded.append(op, qubits)

    return folded


def normalized(p):

    p = np.asarray(p, dtype=float)

    assert np.min(p) > -1e-8

    p = np.maximum(p, 0.)

    return p / p.sum()


def noisy_probabilities(
    qc, simulator, R,
    measure, measurement_errors
):

    circuit = qc.copy()

    for error, qubits in measurement_errors:

        circuit.append(
            error.to_instruction(),
            qubits
        )

    circuit.save_probabilities(
        measure, label="p"
    )

    result = simulator.run(
        circuit, shots=1
    ).result()

    assert result.success

    p = normalized(result.data(0)["p"])

    return normalized(p @ R)


# ============================================================
# EXTRAPOLATION
# ============================================================

def extrapolate(y, fit):

    y = np.asarray(y)

    if fit == "linear":

        return (
            np.tensordot(LINEAR, y, axes=1),
            np.zeros(y.shape[1:], dtype=bool)
        )

    if fit == "quadratic":

        return (
            np.tensordot(QUADRATIC, y, axes=1),
            np.zeros(y.shape[1:], dtype=bool)
        )

    if fit != "exponential":
        raise ValueError(fit)

    y1, y3, y5 = y

    d1 = y3-y1
    d2 = y5-y3

    with np.errstate(
        divide="ignore", invalid="ignore"
    ):

        ratio = d2/d1

        amplitude = d1/(ratio-1)

        value = (
            y1-amplitude
            + amplitude/np.sqrt(ratio)
        )

    valid = (
        np.isfinite(value)
        & (ratio > 0.05)
        & (ratio < 0.98)
        & (np.abs(d1) > 1e-12)
    )

    fallback = np.tensordot(
        LINEAR, y, axes=1
    )

    return np.where(
        valid, value, fallback
    ), ~valid


def allocate(shots, fractions):

    counts = np.floor(
        shots*fractions
    ).astype(int)

    counts[-1] += shots-counts.sum()

    assert counts.sum() == shots

    return counts


def sampling(p, shots, repeats, rng):

    if shots == 0:

        return np.repeat(
            p[None, :], repeats, axis=0
        )

    return rng.multinomial(
        shots, p, size=repeats
    ) / shots


# ============================================================
# INFERENCE
# ============================================================

def evaluate(
    arch, seed, snapshot,
    setup, budgets, repeats
):

    (
        compact, sim, R, measure,
        measurement_errors, physical
    ) = setup

    model, factor, U, Q0 = load_reference(
        arch, seed
    )

    theta = (
        model.theta.detach()
        .cpu().numpy().ravel()
    )

    scale = (
        model.obs_scale.detach()
        .cpu().numpy().ravel()
        [:model.degree]
    )

    n = ARCHS[arch][0]

    words = model.words[:model.degree]

    masks = [
        sum(
            1 << i
            for i, c in enumerate(w)
            if c == "X"
        )
        for w in words
    ]

    assert all(
        set(w) <= {"I", "X"}
        for w in words
    )

    signs = np.asarray([
        [
            (-1.)**((b & mask).bit_count())
            for b in range(2**n)
        ]
        for mask in masks
    ])

    corrected = np.linalg.solve(
        R, signs.T
    ).T

    def polynomial(obs):

        return np.cumprod(
            np.asarray(obs)*scale,
            axis=-1
        ).sum(axis=-1)

    bound = compact.assign_parameters({
        p: float(
            theta[
                int(p.name.split("[")[1].split("]")[0])
            ]
        )
        for p in compact.parameters
    })

    ideal = normalized(
        Statevector.from_instruction(
            bound
        ).probabilities(qargs=measure)
    )

    np.testing.assert_allclose(
        polynomial(signs @ ideal),
        Q0,
        rtol=1e-5,
        atol=5e-7
    )

    noisy = []

    for noise_scale in SCALES:

        folded = fold(bound, int(noise_scale))

        p_check = normalized(
            Statevector.from_instruction(
                folded
            ).probabilities(qargs=measure)
        )

        np.testing.assert_allclose(
            ideal, p_check, atol=1e-8
        )

        noisy.append(
            noisy_probabilities(
                folded,
                sim,
                R,
                measure,
                measurement_errors
            )
        )

    r0 = factor*Q0-U

    A = np.mean(factor**2)
    B = np.mean(factor*r0)
    C = np.mean(r0**2)

    U_rms = np.sqrt(np.mean(U**2))

    rows = []

    def record(
        values, shots, method,
        fit="none", order="none",
        allocation="none", fallback=None
    ):

        values = np.atleast_1d(values)

        if fallback is None:
            fallback = np.zeros(
                len(values), dtype=bool
            )

        dq = values-Q0

        rmse = np.sqrt(
            np.maximum(
                0., C+2*B*dq+A*dq*dq
            )
        )

        for i, value in enumerate(values):

            rows.append({
                "arch": arch,
                "seed": seed,
                "repeat": i,
                "shots": shots,
                "method": method,
                "fit": fit,
                "order": order,
                "allocation": allocation,
                "Q": value,
                "Q_exact": Q0,
                "Q_signed_error_pct":
                    100*dq[i]/abs(Q0),
                "rmse": rmse[i],
                "relative_l2":
                    rmse[i]/U_rms,
                "fallback": bool(fallback[i]),
                "snapshot": snapshot
            })

    record([Q0], 0, "Ideal")

    for shots in [0]+list(budgets):

        rep = 1 if shots == 0 else repeats

        rng = np.random.default_rng(
            np.random.SeedSequence([
                n, seed, shots, 781
            ])
        )

        if shots > 0:

            p_ideal = sampling(
                ideal, shots, rep, rng
            )

            record(
                polynomial(p_ideal @ signs.T),
                shots,
                "Shot noise"
            )

        p_raw = sampling(
            noisy[0], shots, rep, rng
        )

        record(
            polynomial(p_raw @ signs.T),
            shots,
            "IBM noise"
        )

        record(
            polynomial(p_raw @ corrected.T),
            shots,
            "REM"
        )

        allocations = (
            {"exact": np.zeros(3)}
            if shots == 0
            else ALLOCATIONS
        )

        for name, fractions in allocations.items():

            counts = (
                np.zeros(3, dtype=int)
                if shots == 0
                else allocate(shots, fractions)
            )

            probabilities = np.array([
                sampling(p, int(N), rep, rng)
                for p, N in zip(noisy, counts)
            ])

            for method, matrix in [
                ("ZNE", signs),
                ("REM+ZNE", corrected)
            ]:

                obs = probabilities @ matrix.T

                for fit in [
                    "linear",
                    "quadratic",
                    "exponential"
                ]:

                    # Extrapolation of observables

                    value, fb = extrapolate(
                        obs, fit
                    )

                    record(
                        polynomial(value),
                        shots, method, fit,
                        "observables", name,
                        np.any(fb, axis=-1)
                    )

                    # Extrapolation of polynomial

                    value, fb = extrapolate(
                        polynomial(obs), fit
                    )

                    record(
                        value,
                        shots, method, fit,
                        "polynomial", name, fb
                    )

    df = pd.DataFrame(rows)

    assert np.isfinite(df["rmse"]).all()

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["prepare", "smoke", "run"]
    )

    parser.add_argument(
        "--backend",
        default="ibm_kingston"
    )

    parser.add_argument(
        "--arch",
        choices=list(ARCHS)
    )

    args = parser.parse_args()

    if args.mode == "prepare":

        prepare(args.backend)

        return

    assert args.arch is not None

    payload = BUNDLE.read_bytes()

    snapshot = hashlib.sha256(
        payload
    ).hexdigest()

    bundle = pickle.loads(payload)

    noise = NoiseModel.from_dict(
        bundle["noise"]
    )

    n, layers = ARCHS[args.arch]

    setup = compact_circuit(
        bundle["circuits"][args.arch],
        noise,
        n
    )

    print(
        "Physical qubits:",
        setup[-1],
        flush=True
    )

    smoke = args.mode == "smoke"

    folder = OUT / (
        "inference_smoke"
        if smoke else "inference"
    ) / args.arch

    folder.mkdir(
        parents=True, exist_ok=True
    )

    for seed in (
        SEEDS[:1] if smoke else SEEDS
    ):

        file = folder / f"seed_{seed}.csv"

        if file.exists() and not smoke:

            old = pd.read_csv(file)

            if set(old["snapshot"]) != {snapshot}:

                raise RuntimeError(
                    "Calibration mismatch."
                )

            print("SKIP:", file)
            continue

        df = evaluate(
            args.arch,
            seed,
            snapshot,
            setup,
            [1000, 50000] if smoke else SHOTS,
            3 if smoke else 100
        )

        tmp = file.with_suffix(".tmp")

        df.to_csv(tmp, index=False)
        tmp.replace(file)

        print(
            f"PASS: {args.arch} | seed={seed} "
            f"| rows={len(df)}",
            flush=True
        )


if __name__ == "__main__":
    main()
