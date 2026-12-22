import argparse
import csv
import json
import math
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import ket
import numpy as np
import torch
import yaml

from mpc import train as trainer
from mpc.quantum import QuantumMAPC as IdealMAPC
from run_regimes import completed

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'results/benchmark_qubits_layers/q8_l6/qpinn_mapc/degree_3'
OUT = ROOT / 'results/benchmark_shots'
SEEDS = [1924, 1925, 1926, 1973, 2025, 2024, 2012, 1958, 1962, 1997]
INFER_SHOTS = [100, 500, 1000, 5000, 10000, 50000]
TRAIN_SHOTS = [500, 5000, 50000]
DEVICE = torch.device('cpu')


def read_config(seed):
    cfg = yaml.safe_load((BASE / f'seed_{seed}/config.yaml').read_text())
    p, d, m, tr = (cfg[k] for k in ('problem', 'data', 'model', 'training'))
    assert (p['a'], p['b'], p['nu']) == (0.9, 1.0, 0.05)
    assert p.get('bounds', [[0., 1.], [0., 1.]]) == [[0., 1.], [0., 1.]]
    # Reuse the Cole-Hopf branch of the existing regime trainer.
    p['bounds'] = [[0., 1.], [0., 1.]]
    p['regime'] = 'R1'
    for lower, upper, expected in [('n_f', 'N_f', 1000), ('n_ic', 'N_ic', 100), ('n_bc', 'N_bc', 100)]:
        assert d.get(lower, d.get(upper)) == expected
        d[lower] = expected
    assert d['eval_grid'] == 250
    assert (m['depth'], m['width'], m['n_qubits'], m['n_layers'], m['degree']) == (4, 32, 8, 6, 3)
    assert m['name'] == 'qpinn_mapc' and m['lambda_inf'] == 0 and not m['trainable_obs_scale']
    assert tr['epochs'] == 15000 and tr['lr_init'] == .005 and tr['lr_min'] == 1e-5
    for k in ('lambda_pde', 'lambda_ic', 'lambda_bc'):
        assert tr.get(k, 1.) == 1.
        tr[k] = 1.
    tr['device'] = 'cpu'
    cfg['expected_params'] = 3393
    return cfg


class KetReader:
    def __init__(self, words, shots, seed, sampler='ket'):
        self.words, self.shots, self.sampler = list(words), int(shots), sampler
        self.n = len(self.words[0])
        assert all(len(w) == self.n and set(w) <= {'I', 'X'} for w in self.words)
        self.rng = np.random.default_rng(seed)
        self.x_signs = self.signs(self.words, 'X')
        self.z_signs = self.signs(['I'*i+'Z'+'I'*(self.n-i-1) for i in range(self.n)], 'Z')

    def signs(self, words, letter):
        masks = [sum(1 << (self.n-1-i) for i, c in enumerate(w) if c == letter) for w in words]
        return np.array([[(-1)**((b & mask).bit_count()) for b in range(2**self.n)] for mask in masks], dtype=float)

    def circuit(self, theta, diagnostic=False):
        theta = np.asarray(theta).reshape(-1, self.n, 2)
        process = ket.Process(num_qubits=self.n, simulator='dense', execution='live')
        q = process.alloc(self.n)
        for layer in theta:
            for i, (ry, rz) in enumerate(layer):
                ket.RY(float(ry), q[i])
                ket.RZ(float(rz), q[i])
            for i in range(self.n):
                ket.CZ(q[i], q[(i+1) % self.n])
        z = None
        if diagnostic:
            state_z = ket.dump(q)
            state_z.get()
            z = self.estimate(state_z, self.z_signs)
        ket.H(q)
        state_x = ket.dump(q)
        state_x.get()
        return state_x, z

    def estimate(self, state, signs):
        size = 2**self.n
        if self.shots == 0 or self.sampler == 'multinomial':
            p = np.zeros(size)
            for b, value in state.probability.items():
                p[int(b)] = value
            p /= p.sum()
            if self.shots == 0:
                return signs @ p
            counts = self.rng.multinomial(self.shots, p)
        else:
            seed = int(self.rng.integers(0, 2**32))
            hist = state.sample(shots=self.shots, seed=seed)
            counts = np.zeros(size, dtype=np.int64)
            for b, c in hist.items():
                counts[int(b)] = c
        assert counts.sum() == self.shots
        return signs @ counts / self.shots

    def read(self, theta, diagnostic=False):
        state, z = self.circuit(theta, diagnostic)
        return self.estimate(state, self.x_signs), z


class KetExpectations(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, reader):
        ctx.reader = reader
        ctx.save_for_backward(theta.detach())
        raw, z = reader.read(theta.detach().cpu().numpy(), diagnostic=True)
        raw, z = theta.new_tensor(raw), theta.new_tensor(z)
        ctx.mark_non_differentiable(z)
        return raw, z

    @staticmethod
    def backward(ctx, grad_raw, grad_z):
        theta, = ctx.saved_tensors
        if grad_raw is None:
            return torch.zeros_like(theta), None
        flat = theta.cpu().numpy().copy().reshape(-1)
        grad = np.empty_like(flat)
        upstream = grad_raw.detach().cpu().numpy()
        for j in range(flat.size):
            plus, minus = flat.copy(), flat.copy()
            plus[j] += np.pi/2
            minus[j] -= np.pi/2
            a, _ = ctx.reader.read(plus)
            b, _ = ctx.reader.read(minus)
            grad[j] = np.dot(upstream, (a-b)/2)
        return theta.new_tensor(grad.reshape(theta.shape)), None


class ShotMAPC(IdealMAPC):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.reader = KetReader(self.words, cfg['shots'], cfg['shot_seed'], cfg['shot_sampler'])

    def polynomial(self):
        raw, z = KetExpectations.apply(self.theta, self.reader)
        o = raw * self.obs_scale
        Q = o[:self.degree].cumprod(0).sum()
        return Q, o, raw, z


def load_checkpoint(folder):
    cfg = yaml.safe_load((folder/'config.yaml').read_text())
    model = IdealMAPC(cfg['model']).to(DEVICE)
    model.classical.set_bounds(cfg['problem'].get('bounds', [[0., 1.], [0., 1.]]))
    model.load_state_dict(torch.load(folder/'checkpoint.pt', map_location=DEVICE, weights_only=True), strict=True)
    model.eval()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 3393
    return model


def reference(folder, check_saved=True):
    model = load_checkpoint(folder)
    with np.load(folder/'prediction.npz') as d:
        X, T, U = d['x'], d['t'], d['u_exact'].reshape(-1)
        saved = d['u_pred'].reshape(-1)
    if X.size != U.size or T.size != U.size:
        X, T = np.meshgrid(X.reshape(-1), T.reshape(-1))
    x = torch.as_tensor(X.reshape(-1, 1), dtype=torch.float64)
    t = torch.as_tensor(T.reshape(-1, 1), dtype=torch.float64)
    with torch.no_grad():
        Q, o, raw, z = model.polynomial()
        factor = model(x, t, torch.ones_like(Q)).numpy().reshape(-1)
        pred = model(x, t, Q).numpy().reshape(-1)
    np.testing.assert_allclose(factor*Q.item(), pred, rtol=1e-9, atol=1e-10)
    if check_saved:
        np.testing.assert_allclose(pred, saved, rtol=1e-6, atol=1e-9)
        metrics = json.loads((folder/'metrics.json').read_text())
        np.testing.assert_allclose(np.sqrt(np.mean((pred-U)**2)), metrics['rmse'], rtol=1e-5, atol=1e-10)
    exact = KetReader(model.words, 0, 0)
    raw_ket, z_ket = exact.read(model.theta.detach().numpy(), diagnostic=True)
    np.testing.assert_allclose(raw_ket, raw.detach().numpy(), rtol=1e-6, atol=5e-7)
    np.testing.assert_allclose(z_ket, z.detach().numpy(), rtol=1e-6, atol=5e-7)
    return model, factor, U, Q.item()


def first_epoch(folder):
    with (folder/'history.csv').open() as f:
        return next(csv.DictReader(f))


def verify_initial_epoch(seed, cfg):
    c = deepcopy(cfg)
    c['training'].update(epochs=1, log_every=1)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/'ideal'
        trainer.train_one(c, seed, folder, DEVICE)
        a, b = first_epoch(folder), first_epoch(BASE/f'seed_{seed}')
        for k in ['loss_tot', 'loss_pde', 'loss_ic', 'loss_bc', 'g_c', 'g_q', 'Q']:
            np.testing.assert_allclose(float(a[k]), float(b[k]), rtol=1e-6, atol=1e-9, err_msg=f'Baseline mismatch: {k}')
    print(f'PASS: original first epoch, seed {seed}', flush=True)


def shot_config(cfg, seed, shots, sampler):
    c = deepcopy(cfg)
    c['model'].update(shots=shots, shot_seed=seed+100000, shot_sampler=sampler)
    return c


def train_shots(cfg, seed, folder):
    old = trainer.QuantumMAPC
    trainer.QuantumMAPC = ShotMAPC
    try:
        trainer.train_one(cfg, seed, folder, DEVICE)
    finally:
        trainer.QuantumMAPC = old


def train(seed, shots, sampler):
    cfg = read_config(seed)
    c = shot_config(cfg, seed, shots, sampler)
    folder = OUT/'train'/f'shots_{shots}'/f'seed_{seed}'
    c['output'] = str(folder.parent)
    if completed(folder, c, seed):
        print('SKIP:', folder, flush=True)
        return
    if folder.exists():
        raise RuntimeError(f'Incomplete or incompatible folder; inspect before moving: {folder}')
    reference(BASE/f'seed_{seed}')
    verify_initial_epoch(seed, cfg)
    train_shots(c, seed, folder)
    assert completed(folder, c, seed), f'Incomplete run: {folder}'


def evaluate(folder, seed, trained_shots, shots, repeats, sampler):
    model, factor, U, Q_exact = reference(folder, check_saved=(trained_shots == 0))
    theta = model.theta.detach().numpy()
    scale = model.obs_scale.detach().numpy()
    denom = np.linalg.norm(U)
    rmse_exact = np.sqrt(np.mean((factor*Q_exact-U)**2))
    yield dict(seed=seed, train_shots=trained_shots, shots=0, repeat=0, Q=Q_exact, rmse=rmse_exact, relative_l2=np.linalg.norm(factor*Q_exact-U)/denom, rmse_exact=rmse_exact, sampler='exact')
    for n in shots:
        reader = KetReader(model.words, n, np.random.SeedSequence([seed, trained_shots, n, 12345]), sampler)
        state, _ = reader.circuit(theta)
        for rep in range(repeats):
            o = reader.estimate(state, reader.x_signs)*scale
            Q = np.cumprod(o[:model.degree]).sum()
            diff = factor*Q-U
            yield dict(seed=seed, train_shots=trained_shots, shots=n, repeat=rep+1, Q=Q, rmse=np.sqrt(np.mean(diff**2)), relative_l2=np.linalg.norm(diff)/denom, rmse_exact=rmse_exact, sampler=sampler)


def inference(args):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/('inference_trained.csv' if args.trained else 'inference_ideal.csv')
    if path.exists():
        raise FileExistsError(path)
    rows = []
    for s in (TRAIN_SHOTS if args.trained else [0]):
        for seed in args.seeds:
            folder = BASE/f'seed_{seed}' if s == 0 else OUT/'train'/f'shots_{s}'/f'seed_{seed}'
            if s and not all((folder/f).exists() for f in ['checkpoint.pt', 'metrics.json', 'config.yaml', 'history.csv', 'prediction.npz']):
                raise RuntimeError(f'Missing trained run: {folder}')
            rows.extend(evaluate(folder, seed, s, args.shots or INFER_SHOTS, args.repeats, args.sampler))
            print(f'Inference | train_shots={s} | seed={seed}', flush=True)
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Saved:', path, flush=True)


def tests(sampler):
    seed = SEEDS[0]
    cfg = read_config(seed)
    model, _, _, _ = reference(BASE/f'seed_{seed}')
    theta = model.theta
    reader = KetReader(model.words, 0, 42)
    raw, _ = KetExpectations.apply(theta, reader)
    _, _, original_raw, _ = model.polynomial()
    weights = torch.arange(1, len(model.words)+1, dtype=theta.dtype)
    a = torch.autograd.grad((raw*weights).sum(), theta)[0]
    b = torch.autograd.grad((original_raw*weights).sum(), theta)[0]
    torch.testing.assert_close(a, b, rtol=1e-6, atol=5e-7)
    print('PASS: checkpoint, observables and exact parameter-shift gradient', flush=True)
    r1 = KetReader(model.words, 500, 42, sampler)
    r2 = KetReader(model.words, 500, 42, sampler)
    np.testing.assert_array_equal(r1.read(theta.detach().numpy())[0], r2.read(theta.detach().numpy())[0])
    rows = list(evaluate(BASE/f'seed_{seed}', seed, 0, INFER_SHOTS, 3, sampler))
    assert len(rows) == 19 and all(math.isfinite(r['rmse']) for r in rows)
    print('PASS: reproducible sampling and all six inference shot counts', flush=True)
    verify_initial_epoch(seed, cfg)
    for n in TRAIN_SHOTS:
        c = shot_config(cfg, seed, n, sampler)
        c['training'].update(epochs=2, log_every=1)
        c['data'].update(n_f=64, n_ic=32, n_bc=32, eval_grid=32)
        start = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'smoke'
            train_shots(c, seed, folder)
            assert completed(folder, c, seed)
            with (folder/'history.csv').open() as f:
                history = list(csv.DictReader(f))
            assert all(math.isfinite(float(r[k])) for r in history for k in ['loss_tot', 'loss_pde', 'g_q', 'g_c'])
            assert any(float(r['g_q']) > 0 for r in history)
            assert any(float(r['g_c']) > 0 for r in history)
        print(f'PASS: training {n} shots, 2 epochs, {time.perf_counter()-start:.2f}s', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['test', 'infer', 'train', 'status'])
    parser.add_argument('--shots', nargs='+', type=int)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--trained', action='store_true')
    parser.add_argument('--sampler', choices=['ket', 'multinomial'], default='ket')
    args = parser.parse_args()
    assert args.repeats > 0 and set(args.seeds) <= set(SEEDS)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    if args.mode == 'test':
        tests(args.sampler)
    elif args.mode == 'infer':
        assert all(n > 0 for n in args.shots or INFER_SHOTS)
        inference(args)
    elif args.mode == 'train':
        for n in args.shots or TRAIN_SHOTS:
            assert n in TRAIN_SHOTS
            for seed in args.seeds:
                train(seed, n, args.sampler)
    else:
        for n in TRAIN_SHOTS:
            done = 0
            for seed in SEEDS:
                c = shot_config(read_config(seed), seed, n, args.sampler)
                folder = OUT/'train'/f'shots_{n}'/f'seed_{seed}'
                done += completed(folder, c, seed)
            print(f'{n:6d} shots: {done}/10')


if __name__ == '__main__':
    main()
