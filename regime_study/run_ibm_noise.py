"""Noisy inference only. Run alongside regime_study/run_shots.py."""
import argparse
import csv
import json
from datetime import datetime, timezone
from getpass import getpass
from importlib.metadata import version

import numpy as np
import torch
from qiskit import QuantumCircuit, transpile, qpy
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, QuantumError
from qiskit_ibm_runtime import QiskitRuntimeService

from run_shots import BASE, OUT, SEEDS, reference

SHOTS = 50000
REPEATS = 100
TRANSPILE_SEED = 1924


def connect():
    if QiskitRuntimeService.saved_accounts():
        return QiskitRuntimeService()
    token = getpass('IBM Cloud API key (hidden): ')
    instance = input('IBM instance CRN (Enter if automatic): ').strip()
    kwargs = {'instance': instance} if instance else {}
    return QiskitRuntimeService(channel='ibm_quantum_platform', token=token, **kwargs)


def logical_circuit():
    p = ParameterVector('theta', 96)
    qc = QuantumCircuit(8, 8)
    for layer in range(6):
        for i in range(8):
            qc.ry(p[16*layer+2*i], i)
            qc.rz(p[16*layer+2*i+1], i)
        for i in range(8):
            qc.cz(i, (i+1)%8)
    qc.h(range(8))
    qc.measure(range(8), range(8))
    return qc, p


def compact_circuit(isa, full_noise):
    # Preserve physical identities in the noise model, while removing unused wires.
    active = sorted({isa.find_bit(q).index for inst in isa.data
                     if inst.operation.name != 'barrier' for q in inst.qubits})
    if len(active) > 12:
        raise RuntimeError(f'Routing uses {len(active)} active qubits; limit is 12 for density-matrix memory. Choose a different backend/layout.')
    mapping = {q: i for i, q in enumerate(active)}
    compact = QuantumCircuit(len(active))
    compact.global_phase = isa.global_phase
    measured = {}
    for inst in isa.data:
        op = inst.operation
        old = [isa.find_bit(q).index for q in inst.qubits]
        if op.name == 'measure':
            c = isa.find_bit(inst.clbits[0]).index
            assert c not in measured
            measured[c] = old[0]
        elif op.name != 'barrier':
            assert not inst.clbits and not set(old).intersection(measured.values()), 'Unexpected operation after measurement'
            assert op.name not in ('delay', 'reset'), 'Unexpected nonunitary or scheduled instruction'
            compact.append(op, [mapping[q] for q in old])
    assert set(measured) == set(range(8)) and len(set(measured.values())) == 8
    physical = [measured[i] for i in range(8)]
    # IBM's standard model has local quantum errors and independent readout errors.
    gate_noise = NoiseModel(basis_gates=full_noise.basis_gates)
    readout = {q: np.eye(2) for q in physical}
    for error in full_noise.to_dict()['errors']:
        kind = error['type']
        groups = error.get('gate_qubits')
        if kind == 'qerror':
            if 'measure' in error['operations']:
                assert error['operations'] == ['measure']

                channel = QuantumError.from_dict(error)

                if groups is None:
                    targets = [(q,) for q in physical]
                else:
                    targets = [
                        tuple(g) for g in groups
                        if all(q in physical for q in g)
                    ]

                for group in targets:
                    assert len(group) == channel.num_qubits

                    compact.append(
                        channel.to_instruction(),
                        [mapping[q] for q in group]
                    )

                continue
            if groups is None:
                gate_noise.add_all_qubit_quantum_error(QuantumError.from_dict(error), error['operations'])
            else:
                for group in groups:
                    if all(q in mapping for q in group):
                        gate_noise.add_quantum_error(QuantumError.from_dict(error), error['operations'], [mapping[q] for q in group])
        elif kind == 'roerror':
            if groups is None or any(len(g) != 1 for g in groups):
                raise RuntimeError('Unexpected nonlocal/default readout error')
            for (q,) in groups:
                if q in readout:
                    readout[q] = np.asarray(error['probabilities'], dtype=float)
        else:
            raise RuntimeError(f'Unsupported noise entry: {kind}')
    assert not gate_noise.is_ideal(), 'No gate noise found on active qubits'
    # Qiskit bit i is logical classical bit i (little endian).
    matrix = np.array([[1.]])
    for q in reversed(physical):
        matrix = np.kron(matrix, readout[q])
    np.testing.assert_allclose(matrix.sum(axis=1), 1., atol=1e-10)
    return compact, gate_noise, matrix, [mapping[q] for q in physical], active, physical


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', help='IBM backend name; default: least busy accessible QPU')
    parser.add_argument('--test', action='store_true', help='One checkpoint, three repetitions; no files written')
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    service = connect()
    backend = service.backend(args.backend) if args.backend else service.least_busy(operational=True, simulator=False, min_num_qubits=8)
    print('IBM backend:', backend.name, flush=True)
    props = backend.properties()
    assert props is not None, 'No real calibration data returned'
    full_noise = NoiseModel.from_backend(backend)
    assert not full_noise.is_ideal(), 'IBM noise model is empty'
    qc, parameters = logical_circuit()
    isa = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=TRANSPILE_SEED)
    compact, gate_noise, readout, measure, active, physical = compact_circuit(isa, full_noise)
    print('Active physical qubits:', active, '| measurement order:', physical, flush=True)
    simulator = AerSimulator(method='density_matrix', noise_model=gate_noise, max_parallel_threads=1)
    stem = OUT / f'ibm_noise_{backend.name}'
    paths = [stem.with_suffix(s) for s in ('.csv', '.json', '.qpy')]
    if not args.test and any(p.exists() for p in paths):
        raise FileExistsError(f'Results already exist: {stem}.*')
    rows, diagnostics = [], []
    for seed in ([SEEDS[0]] if args.test else SEEDS):
        model, factor, U, Q_exact = reference(BASE/f'seed_{seed}')
        theta = model.theta.detach().numpy().reshape(-1)
        scale = model.obs_scale.detach().numpy()
        masks = [sum(1<<i for i,c in enumerate(w) if c=='X') for w in model.words]
        assert all(set(w) <= {'I','X'} and len(w)==8 for w in model.words)
        signs = np.array([[(-1)**((b & m).bit_count()) for b in range(256)] for m in masks])
        values = dict(zip(parameters, theta))
        bound = compact.assign_parameters({p:v for p,v in values.items() if p in compact.parameters})
        ideal = Statevector.from_instruction(bound).probabilities(qargs=measure)
        with torch.no_grad():
            _, _, original_raw, _ = model.polynomial()
        np.testing.assert_allclose(signs@ideal, original_raw.detach().numpy(), rtol=1e-6, atol=5e-7)
        print(f'PASS: ideal transpiled observables, seed={seed}', flush=True)
        bound.save_probabilities(measure, label='p')
        result = simulator.run(bound, shots=1).result()
        assert result.success, result.status
        p_gate = np.asarray(result.data(0)['p'], dtype=float)
        p = p_gate @ readout
        assert p.shape == (256,) and np.all(p >= -1e-10)
        np.testing.assert_allclose(p.sum(), 1., atol=1e-8)
        p = np.maximum(p, 0); p /= p.sum()
        def polynomial(prob):
            return float(np.cumprod(((signs @ prob)*scale)[:model.degree]).sum())
        Q_noisy = polynomial(p)
        rmse_exact = float(np.sqrt(np.mean((factor*Q_exact-U)**2)))
        norm = np.linalg.norm(U)
        diagnostics.append(dict(seed=seed, Q_exact=Q_exact, Q_noisy_exact=Q_noisy,
            rmse_noisy_exact=float(np.sqrt(np.mean((factor*Q_noisy-U)**2))), probabilities=p.tolist()))
        rng = np.random.default_rng(np.random.SeedSequence([seed, SHOTS, 72819]))
        for rep in range(1, (3 if args.test else REPEATS)+1):
            counts = rng.multinomial(SHOTS, p)
            assert counts.sum() == SHOTS
            Q = polynomial(counts/SHOTS)
            diff = factor*Q-U
            rows.append(dict(seed=seed, train_shots=0, shots=SHOTS, repeat=rep, Q=Q,
                rmse=float(np.sqrt(np.mean(diff**2))), relative_l2=float(np.linalg.norm(diff)/norm),
                rmse_exact=rmse_exact, sampler='ibm_noise_multinomial', backend=backend.name))
        print(f'PASS: seed={seed} | Q ideal={Q_exact:.6e} | Q noisy={Q_noisy:.6e} | median RMSE={np.median([r["rmse"] for r in rows if r["seed"]==seed]):.6e}', flush=True)
    assert len(rows)==(3 if args.test else 1000) and all(np.isfinite(r['rmse']) for r in rows)
    if args.test:
        print('PASS: smoke test; no results written and no QPU job submitted.')
        return
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = dict(backend=backend.name, retrieved_utc=datetime.now(timezone.utc).isoformat(),
        calibration=props.to_dict(), noise_model=full_noise.to_dict(serializable=True),
        physical_qubits=active, measurement_order=physical, transpile_seed=TRANSPILE_SEED,
        optimization_level=3, gates=dict(isa.count_ops()), shots=SHOTS, repeats=REPEATS,
        versions={x:version(x) for x in ['qiskit','qiskit-aer','qiskit-ibm-runtime','ket-lang']}, diagnostics=diagnostics)
    with paths[1].open('x') as f:
        json.dump(metadata, f, indent=2, default=str)
    with paths[2].open('xb') as f:
        qpy.dump(isa, f)
    with paths[0].open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print('Saved:', paths[0], '| median RMSE:', np.median([r['rmse'] for r in rows]), flush=True)

if __name__ == '__main__':
    main()
