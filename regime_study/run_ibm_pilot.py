"""One-seed hardware pilot. prepare/status/collect/analyze do not submit QPU jobs.
Use --stage submit only once after inspecting prepare output.
"""
import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from qiskit import QuantumCircuit, qpy
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from run_shots import BASE, OUT, reference
from run_ibm_noise import compact_circuit
from run_ibm_mitigation import fold, normalized
from run_ibm_inference_ablation import poly, estimator

SEED = 1924
BACKEND = 'ibm_kingston'
N = [10000, 10000, 1000000, 200000, 200000]
DEST = OUT / 'ibm_hardware_pilot_v2'
LIMIT = 540  # local planning guard, not a guarantee of actual charge


def write(name, data):
    p = DEST / name
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(p)


def service():
    return QiskitRuntimeService(filename=str(Path.home()/'.qiskit/inct_open.json'),
                                name='inct_open', plans_preference=['open'], instance='auto')


def get_backend(s):
    u = s.usage()
    print('Remaining seconds:', u['usage_remaining_seconds'], flush=True)
    # Fail closed if not the expected free allocation.
    assert u['usage_limit_seconds'] == 600, 'Unexpected allocation; stop.'
    b = s.backend(BACKEND)
    assert b.status().operational
    return b, u


def validate_and_estimate(b, circuits):
    assert len(circuits) == len(N)
    for qc in circuits:
        assert qc.num_qubits == b.num_qubits and qc.num_clbits == 8
        for inst in qc.data:
            if inst.operation.name == 'barrier':
                continue
            assert b.target.instruction_supported(operation_name=inst.operation.name,
                qargs=tuple(qc.find_bit(q).index for q in inst.qubits)), (qc.name, inst.operation.name)
    pm = generate_preset_pass_manager(target=b.target, optimization_level=0, scheduling_method='alap')
    scheduled = pm.run(circuits)
    init = b.target['reset'][(0,)].duration
    assert init is not None and b.default_rep_delay is not None
    times = []
    for qc, sched, n in zip(circuits, scheduled, N):
        duration = sched.estimate_duration(b.target, unit='s')
        # 2 seconds per circuit as conservative baseline, actual sub-job count unknown.
        t = 2 + (duration + init + b.default_rep_delay)*n
        times.append(t)
        print(f'{qc.name:20s} {n:9,d} shots | {t:.3f} s', flush=True)
    print(f'Local estimate: {sum(times):.2f} s ({sum(times)/60:.2f} min)', flush=True)
    return sum(times)


def prepare():
    assert not (DEST/'submission_started.json').exists(), 'Pilot already submitted/attempted'
    s = service(); b, u = get_backend(s)
    stem = OUT/f'ibm_noise_{BACKEND}'
    meta = json.loads(stem.with_suffix('.json').read_text())
    with stem.with_suffix('.qpy').open('rb') as f: isa, = qpy.load(f)
    active = meta['physical_qubits']; physical = meta['measurement_order']
    mapping = {q:i for i,q in enumerate(active)}
    compact = QuantumCircuit(len(active)); compact.global_phase = isa.global_phase
    for inst in isa.data:
        if inst.operation.name in ('measure','barrier'): continue
        assert not inst.clbits
        compact.append(inst.operation,[mapping[isa.find_bit(q).index] for q in inst.qubits])
    measure = [mapping[q] for q in physical]
    model, factor, U, q0 = reference(BASE/f'seed_{SEED}')
    theta = model.theta.detach().numpy().ravel()
    bound = compact.assign_parameters({p:float(theta[int(p.name.split('[')[1].split(']')[0])]) for p in compact.parameters})
    scale = model.obs_scale.detach().numpy().ravel()[:model.degree]
    words = model.words[:model.degree]
    assert len(physical)==8 and all(len(w)==8 and set(w)<={'I','X'} for w in words)
    masks = [sum(1<<i for i,c in enumerate(w) if c=='X') for w in words]
    signs = np.array([[(-1.)**((j&m).bit_count()) for j in range(256)] for m in masks])
    ideal = Statevector.from_instruction(bound).probabilities(qargs=measure)
    np.testing.assert_allclose(poly(signs@ideal,scale),q0,rtol=1e-5,atol=5e-7)
    circuits=[]
    for state in [0,1]:
        qc=QuantumCircuit(b.num_qubits,8,name=f'cal_{state}')
        if state: qc.x(physical)
        qc.measure(physical,range(8)); circuits.append(qc)
    for lam in [1,3,5]:
        f=fold(bound,lam)
        np.testing.assert_allclose(Statevector.from_instruction(f).probabilities(qargs=measure),ideal,rtol=1e-6,atol=1e-9)
        qc=QuantumCircuit(b.num_qubits,8,name=f'fold_{lam}'); qc.global_phase=f.global_phase
        for inst in f.data:
            qs=[active[f.find_bit(q).index] for q in inst.qubits]
            qc.append(inst.operation,qs)
            if len(qs)==2: qc.barrier(*qs)
        qc.measure(physical,range(8)); circuits.append(qc)
    t=validate_and_estimate(b,circuits)
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'circuits.qpy').open('wb') as f: qpy.dump(circuits,f)
    np.savez_compressed(DEST/'reference.npz',factor=factor,U=U,q0=q0,signs=signs,scale=scale,ideal=ideal)
    write('plan.json',dict(seed=SEED,backend=BACKEND,instance=s.active_instance(),shots=N,
                           active=active,physical=physical,dt=b.dt,estimate=t,rep_delay=b.default_rep_delay))
    write('properties_prepare.json',b.properties().to_dict())
    print('PASS ideal equivalence and ISA validation. No QPU job submitted.')
    print('Budget guard:', 'PASS' if t<=min(LIMIT,u['usage_remaining_seconds']-60) else 'STOP — insufficient margin')


def load_plan():
    p=json.loads((DEST/'plan.json').read_text())
    with (DEST/'circuits.qpy').open('rb') as f: circuits=qpy.load(f)
    assert p['shots']==N and p['backend']==BACKEND
    return p,circuits


def submit():
    p,circuits=load_plan(); s=service(); b,u=get_backend(s)
    assert s.active_instance()==p['instance']
    assert not (DEST/'submission_started.json').exists(), 'Already attempted: do NOT resubmit'
    t=validate_and_estimate(b,circuits)
    assert t<=min(LIMIT,u['usage_remaining_seconds']-60), 'STOP: budget margin too small'
    sampler=SamplerV2(mode=b)
    sampler.options.dynamical_decoupling.enable=False
    sampler.options.twirling.enable_gates=False
    sampler.options.twirling.enable_measure=False
    sampler.options.execution.init_qubits=True
    sampler.options.execution.rep_delay=b.default_rep_delay
    sampler.options.max_execution_time=LIMIT
    write('properties_presubmit.json',b.properties().to_dict())
    # Exclusive local marker BEFORE calling API, so a network failure cannot silently trigger a duplicate.
    with (DEST/'submission_started.json').open('x') as f:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),estimate=t),f)
    block_shots = 10000

    # Interleave folding levels within the same job.
    groups = [0, 1] + [
        g for _ in range(20)
        for g in [2, 2, 2, 2, 2, 3, 4]
    ]

    assert len(groups) == 142
    assert [groups.count(i)*block_shots for i in range(5)] == N

    write('pub_layout.json', dict(
        groups=groups,
        block_shots=block_shots
    ))

    pubs = [
        (circuits[g], None, block_shots)
        for g in groups
    ]

    print(f'Submitting {len(pubs)} PUBs', flush=True)

    job = sampler.run(pubs)

    write('job.json', dict(
        job_id=job.job_id(),
        rep_delay=b.default_rep_delay,
        dt=b.dt
    ))
    print('SUBMITTED:',job.job_id(),flush=True)


def get_job():
    s=service(); j=json.loads((DEST/'job.json').read_text())
    return s.job(j['job_id'])


def collect():
    job=get_job(); print(job.job_id(),job.status(),flush=True)
    result=job.result()
    layout = json.loads(
        (DEST/'pub_layout.json').read_text()
    )

    groups = layout['groups']
    n = layout['block_shots']

    assert len(result) == len(groups)

    chunks = {i: [] for i in range(5)}

    for pub, g in zip(result, groups):
        bits = pub.data.c

        assert bits.num_bits == 8
        assert bits.num_shots == n

        a = np.asarray(
            bits.array, dtype=np.uint8
        ).reshape(n, -1)

        assert a.shape == (n, 1)

        chunks[g].append(a[:, 0].copy())

    arrays = {
        f'b{k}': np.concatenate(chunks[k])
        for k in range(5)
    }

    for k, expected in enumerate(N):
        assert len(arrays[f'b{k}']) == expected

        print(
            f'PASS: circuit {k}, {expected:,} shots',
            flush=True
        )
    np.savez_compressed(DEST/'hardware_bitstrings.npz',**arrays)
    write('result_metadata.json',dict(job=job.job_id(),metadata=result.metadata,pubs=[r.metadata for r in result]))
    write('job_metrics.json',job.metrics())
    props=job.properties()
    if props is None:
        raise RuntimeError('Raw data saved. Job calibration unavailable: do not substitute silently.')
    write('properties_execution.json',props.to_dict())
    dt=json.loads((DEST/'job.json').read_text())['dt']
    # Zero-temperature approximation.
    from copy import deepcopy

    noise_props = deepcopy(props)

    original_frequency = noise_props.frequency

    def frequency_safe(q):
        try:
            return original_frequency(q)
        except Exception:
            # Auxiliary value only: at T=0 the thermal
            # excited-state population is zero.
            return 5e9

    noise_props.frequency = frequency_safe

    # Verify which physical qubits are actually used.
    _, circuits = load_plan()

    active_qubits = {
        qc.find_bit(q).index
        for qc in circuits
        for inst in qc.data
        for q in inst.qubits
    }

    assert 146 not in active_qubits

    original_t1 = noise_props.t1
    original_t2 = noise_props.t2

    def t1_safe(q):
        if q == 146:
            return float('inf')
        return original_t1(q)

    def t2_safe(q):
        if q == 146:
            return float('inf')
        return original_t2(q)

    noise_props.t1 = t1_safe
    noise_props.t2 = t2_safe

    print("PASS: qubit 146 is not used.")
    print("PASS: active-qubit T1 and T2 preserved.")

    noise = NoiseModel.from_backend_properties(
        noise_props,
        dt=dt,
        temperature=0
    )
    write('noise_execution.json',noise.to_dict(serializable=True))
    print('PASS: all bitstrings, job metrics and execution calibration saved.',flush=True)


def analyze():
    p,circuits=load_plan()
    nd=json.loads((DEST/'noise_execution.json').read_text())
    for e in nd['errors']:
        if e['type']!='qerror': continue
        for c in e['instructions']:
            for i in c:
                if i['name'] in ('kraus','unitary'):
                    d=2**len(i['qubits']); mats=[]
                    for m in i['params']:
                        a=np.asarray(m)
                        if a.shape==(d,d,2): a=a[...,0]+1j*a[...,1]
                        assert a.shape==(d,d)
                        mats.append(a.astype(complex))
                    i['params']=mats
    noise=NoiseModel.from_dict(nd)
    probs=[]
    for qc in circuits:
        c,gn,r,measure,active,physical=compact_circuit(qc,noise)
        c.save_probabilities(measure,label='p')
        result=AerSimulator(method='density_matrix',noise_model=gn,max_parallel_threads=1).run(c,shots=1).result()
        assert result.success,result.status
        probs.append(normalized(normalized(result.data(0)['p'])@r))
        print('PASS noisy simulation:',qc.name,flush=True)
    np.savez_compressed(DEST/'simulation_probabilities.npz',probs=np.array(probs))
    with np.load(DEST/'reference.npz') as z: ref={k:z[k] for k in z.files}
    signs,scale,q0,f,u=[ref[k] for k in ('signs','scale','q0','factor','U')]
    rng=np.random.default_rng(192401)
    def hist(a): return np.bincount(a,minlength=256)
    def rem_matrix(c0,c1):
        b=(np.arange(256)[:,None]>>np.arange(8))&1
        p01=c0@b/c0.sum(); p10=1-c1@b/c1.sum()
        r=np.ones((1,1))
        for a,d in zip(p01[::-1],p10[::-1]): r=np.kron(r,[[1-a,a],[d,1-d]])
        assert np.linalg.cond(r)<100,'Unstable REM calibration'
        return np.linalg.solve(r,signs.T).T
    rows=[]
    def add(source,method,rep,q,fb=False):
        pred=f*q; rmse=np.sqrt(np.mean((pred-u)**2)); l2=100*np.linalg.norm(pred-u)/np.linalg.norm(u)
        rows.append(dict(source=source,method=method,repeat=rep,Q=float(q),RMSE=float(rmse),L2_pct=float(l2),fallback=bool(fb)))
    def evaluate(source,rep,c0,c1,raw,sub,c3,c5):
        r=rem_matrix(c0,c1)
        add(source,'Raw',rep,poly(signs@(raw/raw.sum()),scale))
        add(source,'REM',rep,poly(r@(raw/raw.sum()),scale))
        data=np.array([sub/sub.sum(),c3/c3.sum(),c5/c5.sum()])
        for label,transform in [('ZNE',signs),('REM+ZNE',r)]:
            q,fb=estimator(data@transform.T,scale,'exponential','observables')
            add(source,label,rep,q,fb)
    add('Ideal','Ideal',0,q0)
    with np.load(DEST/'hardware_bitstrings.npz') as z:
        c0,c1,raw,c3,c5=[z[f'b{k}'] for k in range(5)]
        subset=rng.choice(len(raw),600000,replace=False)
        evaluate('IBM',0,hist(c0),hist(c1),hist(raw),hist(raw[subset]),hist(c3),hist(c5))
        np.save(DEST/'mitigation_subset_indices.npy',subset)
    for i in range(100):
        c0=rng.multinomial(N[0],probs[0]); c1=rng.multinomial(N[1],probs[1])
        sub=rng.multinomial(600000,probs[2]); raw=sub+rng.multinomial(400000,probs[2])
        c3=rng.multinomial(N[3],probs[3]); c5=rng.multinomial(N[4],probs[4])
        evaluate('Aer',i+1,c0,c1,raw,sub,c3,c5)
    df=pd.DataFrame(rows); df.to_csv(DEST/'comparison.csv',index=False)
    print(df.groupby(['source','method'])[['RMSE','L2_pct','fallback']].median().to_string())


if __name__=='__main__':
    torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',required=True,choices=['prepare','submit','status','collect','analyze'])
    stage=parser.parse_args().stage
    if stage=='status':
        j=get_job(); print(j.job_id(),j.status())
    else: globals()[stage]()
