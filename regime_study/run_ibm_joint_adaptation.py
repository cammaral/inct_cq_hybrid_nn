"""Joint classical/quantum fine-tuning from ideal checkpoints; offline Aer only.
Native rotation parameter-shift with a chain rule for transpiled expressions.
Training uses raw noisy counts; REM+ZNE is reserved for inference.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from qiskit.quantum_info import Statevector

from run_shots import BASE, OUT, SEEDS, read_config, reference
from run_ibm_mitigation import setup, normalized
from run_ibm_adaptation import loss_terms, verify_loss
from mpc.regimes import sample_domain
from mpc.problems import set_seed
from mpc.train import grad_norm

BUDGETS = (0, 50000, 150000, 200000)


class Reader:
    def __init__(self, ctx, model, seed, shots):
        self.circuit, self.sim, self.readout, self.measure, self.diag, self.snapshot = ctx
        self.shots = shots
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, shots, 79031]))
        self.params = {p: int(p.name.split('[')[1].split(']')[0]) for p in self.circuit.parameters}
        assert set(self.params.values()) <= set(range(model.theta.numel()))
        masks = [sum(1 << i for i, c in enumerate(w) if c == 'X') for w in model.words[:model.degree]]
        assert all(len(w) == 8 and set(w) <= {'I','X'} for w in model.words)
        self.signs = np.array([[(-1.)**((b & m).bit_count()) for b in range(256)] for m in masks])
        # Differentiate native rotations individually, even if transpilation merges
        # or repeats logical parameters. Global phase cannot change probabilities.
        self.rotations = []
        for i, inst in enumerate(self.circuit.data):
            for k, expr in enumerate(inst.operation.params):
                ps = getattr(expr, 'parameters', set())
                if not ps:
                    continue
                assert inst.operation.name in ('rx','ry','rz') and k == 0, (i, inst.operation.name)
                coeff = np.zeros(model.theta.numel())
                for p in ps:
                    derivative = expr.gradient(p)
                    assert not getattr(derivative, 'parameters', set()), 'Non-affine native rotation'
                    coeff[self.params[p]] = float(derivative)
                if np.any(coeff):
                    self.rotations.append((i, coeff))
        assert self.rotations, 'No trainable native rotations'
        self.calls = 0
        self.seconds = 0.
        print(f'Native parameterized rotations={len(self.rotations)} | circuits per noisy epoch={1+2*len(self.rotations)}', flush=True)

    def bind(self, theta):
        flat = np.asarray(theta).reshape(-1)
        return self.circuit.assign_parameters({p: float(flat[i]) for p,i in self.params.items()})

    @staticmethod
    def shifted(qc, i, delta):
        out = qc.copy()
        inst = out.data[i]
        op = inst.operation.to_mutable()
        op.params = [float(op.params[0]) + delta]
        out.data[i] = inst.replace(operation=op)
        return out

    def ideal(self, qc):
        return self.signs @ normalized(Statevector.from_instruction(qc).probabilities(qargs=self.measure))

    def noisy(self, qc, sample=True, track=True):
        start = time.perf_counter()
        qc = qc.copy()
        qc.save_probabilities(self.measure, label='p')
        result = self.sim.run(qc, shots=1).result()
        assert result.success, result.status
        p = normalized(normalized(result.data(0)['p']) @ self.readout)
        if sample:
            counts = self.rng.multinomial(self.shots, p)
            assert counts.sum() == self.shots
            p = counts / self.shots
        if track:
            self.calls += 1
            self.seconds += time.perf_counter()-start
            if self.calls in (1,3) or self.calls % 32 == 0:
                print(f'  noisy circuits={self.calls} | mean seconds/circuit={self.seconds/self.calls:.4f}', flush=True)
        return self.signs @ p

    def vjp(self, qc, upstream, evaluator):
        result = np.zeros(next(iter(self.rotations))[1].size)
        for i, coeff in self.rotations:
            plus = evaluator(self.shifted(qc, i, np.pi/2))
            minus = evaluator(self.shifted(qc, i, -np.pi/2))
            result += coeff * (np.dot(upstream, plus-minus)/2)
        return result

    def verify(self, model, seed):
        theta = model.theta.detach().cpu().numpy()
        qc = self.bind(theta)
        _, _, raw, _ = model.polynomial()
        raw = raw[:model.degree]
        np.testing.assert_allclose(self.ideal(qc), raw.detach().numpy(), rtol=1e-6, atol=5e-7)
        upstream = np.arange(1., model.degree+1)
        target = torch.autograd.grad((raw * torch.as_tensor(upstream)).sum(), model.theta)[0]
        actual = self.vjp(qc, upstream, self.ideal)
        np.testing.assert_allclose(actual, target.detach().numpy().ravel(), rtol=1e-5, atol=5e-7)
        print('PASS: transpiled ideal observables and native parameter-shift gradient', flush=True)
        stored = normalized(self.diag[seed]['probabilities'])
        np.testing.assert_allclose(self.noisy(qc, sample=False, track=False), self.signs @ stored, rtol=1e-6, atol=1e-8)
        print('PASS: saved IBM noise regression', flush=True)


def train(seed, shots, args, ctx):
    cfg = read_config(seed)
    model, _, _, q0 = reference(BASE / f'seed_{seed}')
    model.train()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 3393
    assert model.theta.requires_grad and model.theta.numel() == 96
    theta0 = model.theta.detach().clone()
    c0 = [p.detach().clone() for p in model.classical.parameters()]
    set_seed(seed)
    data = sample_domain(cfg, torch.device('cpu'))
    nu = cfg['problem']['nu']
    verify_loss(model, data, q0, nu)
    reader = Reader(ctx, model, seed, shots) if shots else None
    if reader:
        reader.verify(model, seed)
    dest = OUT / f'ibm_joint_adaptation_{args.backend}' / f'shots_{shots}' / f'seed_{seed}'
    if not args.test and dest.exists():
        raise FileExistsError(dest)
    epochs = 2 if args.test else args.epochs
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    hist = []
    train_start = time.perf_counter()
    for ep in range(1, epochs+1):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        data['x_f'].grad = data['t_f'].grad = None
        if reader:
            bound = reader.bind(model.theta.detach().numpy())
            raw = torch.tensor(reader.noisy(bound), dtype=torch.float64, requires_grad=True)
            q = (raw * model.obs_scale.reshape(-1)[:model.degree]).cumprod(0).sum()
        else:
            q, _, _, _ = model.polynomial()
        pde, ic, bc = loss_terms(model, data, q.reshape(1), nu)
        loss = pde + ic + bc
        assert torch.isfinite(loss)
        loss.backward()
        if reader:
            # Shift observables, not the nonlinear polynomial or physics loss.
            upstream = raw.grad.detach().numpy()
            dq = reader.vjp(bound, upstream, reader.noisy)
            model.theta.grad = model.theta.new_tensor(dq.reshape(model.theta.shape))
        gc = float(grad_norm(model.classical.parameters()))
        gq = float(model.theta.grad.norm())
        assert np.isfinite(gc) and np.isfinite(gq)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        lr = optimizer.param_groups[0]['lr']
        optimizer.step()
        scheduler.step()
        elapsed = time.perf_counter() - started
        hist.append(dict(epoch=ep, loss_tot=loss.item(), loss_pde=pde.item(), loss_ic=ic.item(), loss_bc=bc.item(), g_c=gc, g_q=gq, Q=q.item(), lr=lr, seconds=elapsed))
        print(f'seed={seed} shots={shots} epoch={ep}/{epochs} loss={loss.item():.6e} g_c={gc:.6e} g_q={gq:.6e} seconds={elapsed:.3f}', flush=True)
    seconds = time.perf_counter()-train_start
    assert not torch.equal(model.theta.detach(), theta0), 'Quantum parameters unchanged'
    assert any(not torch.equal(p.detach(), old) for p,old in zip(model.classical.parameters(),c0)), 'Classical parameters unchanged'
    circuits = reader.calls if reader else 0
    assert not reader or circuits == epochs*(1+2*len(reader.rotations))
    print(f'PASS: both components updated | mean seconds/epoch={seconds/epochs:.4f} | circuits={circuits} | equivalent shots={circuits*shots}', flush=True)
    if args.test:
        print('TEST ONLY: no checkpoint written; no QPU access.', flush=True)
        return
    dest.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(hist).to_csv(dest/'history.csv',index=False)
    torch.save(model.state_dict(),dest/'checkpoint.pt')
    (dest/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    (dest/'metrics.json').write_text(json.dumps(dict(complete=True, seed=seed, train_shots=shots, epochs=epochs, lr=args.lr, eta_min=1e-6, snapshot=ctx[-1] if ctx else None, method='IBM noise' if shots else 'Ideal', quantum_frozen=False, train_seconds=seconds, circuits=circuits, equivalent_shots=circuits*shots, final_loss=hist[-1]['loss_tot']),indent=2))
    print(f'Saved: {dest}', flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', default='ibm_kingston')
    p.add_argument('--seed', type=int, default=1924, choices=SEEDS)
    p.add_argument('--shots', type=int, required=True, choices=BUDGETS)
    p.add_argument('--epochs', type=int, default=1000)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--test', action='store_true')
    args=p.parse_args()
    assert args.epochs>0 and args.lr>=1e-6
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    ctx=setup(args.backend) if args.shots else None
    train(args.seed,args.shots,args,ctx)

if __name__=='__main__':
    main()
