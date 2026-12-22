"""Offline REM/ZNE comparison using the existing IBM calibration and ISA circuit.
Place next to run_ibm_noise.py. No IBM connection, no QPU jobs, no training.
"""
import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from qiskit import QuantumCircuit, qpy
from qiskit.quantum_info import Operator, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from run_ibm_noise import compact_circuit
from run_shots import BASE, OUT, SEEDS, reference

SHOTS = 50000
REPEATS = 100
SCALES = np.array([1, 3, 5])
# Intercept of an unweighted linear least-squares fit at scale zero.
ZNE_WEIGHTS = np.linalg.pinv(np.column_stack((np.ones(3), SCALES)))[0]
BUDGETS = {50000: (16667, 16667, 16666), 150000: (50000, 50000, 50000)}


def normalized(p):
    p = np.asarray(p, dtype=float)
    assert p.shape == (256,) and np.all(np.isfinite(p)) and p.min() >= -1e-10
    np.testing.assert_allclose(p.sum(), 1., atol=1e-8)
    p = np.maximum(p, 0.)
    return p / p.sum()


def fold(qc, scale):
    assert scale in SCALES
    out = QuantumCircuit(qc.num_qubits)
    out.global_phase = qc.global_phase
    n2 = 0
    for inst in qc.data:
        op = inst.operation
        qubits = [qc.find_bit(q).index for q in inst.qubits]
        assert not inst.clbits
        if len(qubits) == 2:
            n2 += 1
            # Repeating an odd number of times is equivalent to G(G^-1 G)^k
            # only for self-inverse native gates (up to global phase).
            assert Operator(op).equiv(Operator(op).adjoint()), f'Unsupported gate: {op.name}'
            for _ in range(scale):
                out.append(op, qubits)
        else:
            assert len(qubits) == 1, f'Unexpected instruction: {op.name}'
            out.append(op, qubits)
    assert n2 > 0
    assert sum(len(i.qubits) == 2 for i in out.data) == n2 * scale
    return out


def setup(backend):
    stem = OUT / f'ibm_noise_{backend}'
    jpath = stem.with_suffix('.json')
    qpath = stem.with_suffix('.qpy')
    meta = json.loads(jpath.read_text())
    assert meta['backend'] == backend and meta['shots'] == SHOTS
    for package in ('qiskit', 'qiskit-aer'):
        assert version(package) == meta['versions'][package], f'Use {package}=={meta["versions"][package]}'
    snapshot = hashlib.sha256(jpath.read_bytes() + qpath.read_bytes()).hexdigest()
    with qpath.open('rb') as f:
        isa, = qpy.load(f)
    noise_dict = meta['noise_model']

    converted = 0

    for error in noise_dict['errors']:
        if error['type'] != 'qerror':
            continue

        for circuit in error['instructions']:
            for inst in circuit:

                if inst['name'] not in ('kraus', 'unitary'):
                    continue

                matrices = []
                dim = 2 ** len(inst['qubits'])

                for param in inst['params']:
                    arr = np.asarray(param)

                    if arr.shape == (dim, dim, 2):
                        arr = arr[..., 0] + 1j * arr[..., 1]
                        converted += 1

                    assert arr.shape == (dim, dim), arr.shape

                    matrices.append(arr.astype(np.complex128))

                inst['params'] = matrices

    print(f'Restored complex matrices: {converted}', flush=True)

    full_noise = NoiseModel.from_dict(noise_dict)
    compact, gate_noise, readout, measure, active, physical = compact_circuit(isa, full_noise)
    assert list(active) == meta['physical_qubits']
    assert list(physical) == meta['measurement_order']
    np.testing.assert_allclose(readout.sum(axis=1), 1., atol=1e-10)
    print(f'Backend={backend} | calibration={meta["retrieved_utc"]} | snapshot={snapshot[:16]}', flush=True)
    print(f'Active qubits={active} | readout condition number={np.linalg.cond(readout):.4f}', flush=True)
    sim = AerSimulator(method='density_matrix', noise_model=gate_noise, max_parallel_threads=1)
    diag = {int(d['seed']): d for d in meta['diagnostics']}
    return compact, sim, readout, measure, diag, snapshot


def run_seed(seed, context, repeats):
    compact, sim, readout, measure, diag, snapshot = context
    model, factor, U, Q_exact = reference(BASE / f'seed_{seed}')
    theta = model.theta.detach().numpy().reshape(-1)
    scale = model.obs_scale.detach().numpy().reshape(-1)
    assert len(theta) == 96
    params = {p: theta[int(p.name.split('[')[1].split(']')[0])] for p in compact.parameters}
    bound = compact.assign_parameters(params)
    assert not bound.parameters
    masks = [sum(1 << i for i, c in enumerate(w) if c == 'X') for w in model.words]
    assert all(set(w) <= {'I', 'X'} and len(w) == 8 for w in model.words)
    signs = np.array([[(-1.) ** ((b & m).bit_count()) for b in range(256)] for m in masks])
    # p_recorded = p_true @ R. Correct observables without clipping quasi-probabilities.
    rem = np.linalg.solve(readout, signs.T).T
    np.testing.assert_allclose(readout @ rem.T, signs.T, atol=1e-9)

    def poly(obs):
        return float(np.cumprod((np.asarray(obs) * scale)[:model.degree]).sum())

    ideal_p = normalized(Statevector.from_instruction(bound).probabilities(qargs=measure))
    with torch.no_grad():
        _, _, original_raw, _ = model.polynomial()
    np.testing.assert_allclose(signs @ ideal_p, original_raw.detach().numpy(), rtol=1e-6, atol=5e-7)
    np.testing.assert_allclose(poly(signs @ ideal_p), Q_exact, rtol=1e-5, atol=5e-7)

    probs = []
    gate_only_p = None
    for s in SCALES:
        qc = fold(bound, int(s))
        # Folding must not change the ideal measured distribution.
        np.testing.assert_allclose(Statevector.from_instruction(qc).probabilities(qargs=measure),
                                   ideal_p, rtol=1e-6, atol=1e-9)
        qc.save_probabilities(measure, label='p')
        result = sim.run(qc, shots=1).result()
        assert result.success, result.status
        p_gate = normalized(result.data(0)['p'])
        p = normalized(p_gate @ readout)
        np.testing.assert_allclose(rem @ p, signs @ p_gate, rtol=1e-7, atol=1e-9)
        if s == 1:
            # Regression against previously saved unmitigated IBM simulation.
            stored = normalized(diag[seed]['probabilities'])
            np.testing.assert_allclose(p, stored, rtol=1e-6, atol=1e-9)
            np.testing.assert_allclose(poly(signs @ p), diag[seed]['Q_noisy_exact'], rtol=1e-6, atol=1e-8)
            gate_only_p = p_gate
        probs.append(p)
        print(f'PASS seed={seed} | folding={s} | distribution validated', flush=True)

    # Exact quadratic expression for the RMSE, without evaluating the MLP again.
    f = np.asarray(factor, dtype=float).ravel()
    u = np.asarray(U, dtype=float).ravel()
    r0 = f * Q_exact - u
    A, B, C = np.mean(f*f), np.mean(f*r0), np.mean(r0*r0)
    U_rms = np.sqrt(np.mean(u*u))
    assert abs(Q_exact) > 0 and U_rms > 0
    rows = []

    def add(method, budget, rep, obs=None, q=None):
        if q is None:
            q = poly(obs)
        dq = q - Q_exact
        rmse = float(np.sqrt(max(0., C + 2*B*dq + A*dq*dq)))
        rows.append(dict(seed=seed, method=method, shots=budget, repeat=rep,
                         Q=q, Q_exact=Q_exact, Q_error_pct=100*abs(dq/Q_exact),
                         rmse=rmse, relative_l2=rmse/U_rms, rmse_exact=float(np.sqrt(C)),
                         snapshot=snapshot))

    # Exact (infinite-shot) diagnostics, not included in the finite-shot comparison.
    add('Ideal', 0, 0, q=Q_exact)
    add('Readout only exact', 0, 0, obs=signs @ (ideal_p @ readout))
    add('Gate only exact', 0, 0, obs=signs @ gate_only_p)
    add('IBM noise exact', 0, 0, obs=signs @ probs[0])
    add('REM exact', 0, 0, obs=rem @ probs[0])
    add('ZNE exact', 0, 0, obs=ZNE_WEIGHTS @ np.array([signs @ p for p in probs]))
    add('REM+ZNE exact', 0, 0, obs=ZNE_WEIGHTS @ np.array([rem @ p for p in probs]))

    for rep in range(1, repeats+1):
        rng = np.random.default_rng(np.random.SeedSequence([seed, rep, 81921]))
        counts = rng.multinomial(SHOTS, probs[0]) / SHOTS
        add('Shot noise', SHOTS, rep, obs=signs @ (rng.multinomial(SHOTS, ideal_p)/SHOTS))
        add('IBM noise', SHOTS, rep, obs=signs @ counts)
        add('REM', SHOTS, rep, obs=rem @ counts)
        for budget, allocation in BUDGETS.items():
            assert sum(allocation) == budget
            samples = [rng.multinomial(n, p)/n for n, p in zip(allocation, probs)]
            add('ZNE', budget, rep, obs=ZNE_WEIGHTS @ np.array([signs @ p for p in samples]))
            add('REM+ZNE', budget, rep, obs=ZNE_WEIGHTS @ np.array([rem @ p for p in samples]))
    assert len(rows) == 7 + 7*repeats
    assert all(np.isfinite(r['rmse']) and np.isfinite(r['Q']) for r in rows)
    for method, budget in [('IBM noise', SHOTS), ('REM', SHOTS), ('ZNE', SHOTS),
                           ('REM+ZNE', SHOTS), ('ZNE', 150000), ('REM+ZNE', 150000)]:
        v = [r['relative_l2']*100 for r in rows if r['method']==method and r['shots']==budget]
        print(f'  {method:10s} {budget:6d} shots | median relative L2={np.median(v):.5f}%', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', default='ibm_kingston')
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    assert len(set(args.seeds)) == len(args.seeds) and set(args.seeds) <= set(SEEDS)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    context = setup(args.backend)
    dest = OUT / f'ibm_mitigation_{args.backend}'
    seeds = args.seeds[:1] if args.test else args.seeds
    for seed in seeds:
        path = dest / f'seed_{seed}.csv'
        if not args.test and path.exists():
            print(f'SKIP existing {path}', flush=True)
            continue
        rows = run_seed(seed, context, 3 if args.test else REPEATS)
        if not args.test:
            dest.mkdir(parents=True, exist_ok=True)
            with path.open('x', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f'Saved {path}', flush=True)
    if args.test:
        print('PASS: offline smoke test, no files written, no QPU access.', flush=True)


if __name__ == '__main__':
    main()
