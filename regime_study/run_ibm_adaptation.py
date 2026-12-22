"""Offline classical fine-tuning of QPINN-MAPC with fixed noisy quantum circuit.
Uses the existing corrected run_ibm_mitigation.py and its saved IBM calibration.
No IBM connection or QPU jobs. Run in regime_study/.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from qiskit.quantum_info import Statevector

from run_shots import BASE, OUT, SEEDS, read_config, reference
from run_ibm_mitigation import setup, fold, normalized, SCALES, ZNE_WEIGHTS
from mpc.regimes import sample_domain
from mpc.problems import set_seed
from mpc.train import grad, grad_norm

BUDGETS = (50000, 150000, 200000)
DEVICE = torch.device('cpu')


def prepare(seed, ctx):
    compact, sim, readout, measure, diag, snapshot = ctx
    model, factor, U, q0 = reference(BASE / f'seed_{seed}')
    theta = model.theta.detach().numpy().reshape(-1)
    scale = model.obs_scale.detach().numpy().reshape(-1)[:model.degree]
    masks = [sum(1 << i for i, c in enumerate(w) if c == 'X')
             for w in model.words[:model.degree]]
    assert all(set(w) <= {'I', 'X'} for w in model.words)
    signs = np.array([[(-1.) ** ((b & m).bit_count()) for b in range(256)] for m in masks])
    rem = np.linalg.solve(readout, signs.T).T
    bound = compact.assign_parameters({p: theta[int(p.name.split('[')[1].split(']')[0])]
                                       for p in compact.parameters})
    ideal = normalized(Statevector.from_instruction(bound).probabilities(qargs=measure))
    probs = []
    for s in SCALES:
        qc = fold(bound, int(s))
        np.testing.assert_allclose(Statevector.from_instruction(qc).probabilities(qargs=measure),
                                   ideal, rtol=1e-6, atol=1e-9)
        qc.save_probabilities(measure, label='p')
        result = sim.run(qc, shots=1).result()
        assert result.success, result.status
        p = normalized(normalized(result.data(0)['p']) @ readout)
        probs.append(p)
        if s == 1:
            np.testing.assert_allclose(p, diag[seed]['probabilities'], rtol=1e-6, atol=1e-9)
        print(f'PASS seed={seed} | folding={s}', flush=True)
    def poly(obs):
        return np.cumprod(np.asarray(obs) * scale, axis=-1).sum(axis=-1)
    np.testing.assert_allclose(poly(signs @ ideal), q0, rtol=1e-5, atol=5e-7)
    np.testing.assert_allclose(poly(signs @ probs[0]), diag[seed]['Q_noisy_exact'], rtol=1e-6, atol=1e-8)
    q_mitigated = float(poly(ZNE_WEIGHTS @ np.array([rem @ p for p in probs])))
    return dict(model=model, q0=q0, factor=factor, U=U, ideal=ideal, probs=probs,
                signs=signs, rem=rem, poly=poly, snapshot=snapshot, q_mitigated=q_mitigated)


def samples(ctx, budget, n, rng, method):
    if method == 'Ideal':
        return np.full(n, ctx['q0'], dtype=float)
    if method in ('Shot noise', 'IBM noise'):
        p = ctx['ideal'] if method == 'Shot noise' else ctx['probs'][0]
        obs = (rng.multinomial(budget, p, size=n) / budget) @ ctx['signs'].T
    elif method == 'REM+ZNE':
        k, r = divmod(budget, 3)
        allocation = [k + (i < r) for i in range(3)]
        assert sum(allocation) == budget
        obs = sum(w * ((rng.multinomial(s, p, size=n) / s) @ ctx['rem'].T)
                  for w, s, p in zip(ZNE_WEIGHTS, allocation, ctx['probs']))
    else:
        raise ValueError(method)
    q = ctx['poly'](obs)
    assert q.shape == (n,) and np.isfinite(q).all()
    return q


def loss_terms(model, data, q, nu):
    # f(x,t) = 1+C_W(x,t), so u=q*f. One spatial derivative pass.
    one = q.new_ones(())
    f = model(data['x_f'], data['t_f'], one).reshape(-1, 1)
    ft = grad(f, data['t_f']).reshape(-1, 1)
    fx = grad(f, data['x_f']).reshape(-1, 1)
    fxx = grad(fx, data['x_f']).reshape(-1, 1)
    q = q.reshape(1, -1)
    residual = (ft - nu*fxx)*q + f*fx*q.square()
    pde = residual.square().mean()
    fic = model(data['x_ic'], data['t_ic'], one).reshape(-1, 1)
    ic = (fic*q - data['u_ic'].reshape(-1, 1)).square().mean()
    f0 = model(data['x_bc0'], data['t_bc'], one).reshape(-1, 1)
    f1 = model(data['x_bc1'], data['t_bc'], one).reshape(-1, 1)
    bc = .5*((f0*q).square().mean() + (f1*q).square().mean())
    return pde, ic, bc


def verify_loss(model, d, q0, nu):
    q = torch.tensor(q0)
    a = loss_terms(model, d, q.reshape(1), nu)
    u = model(d['x_f'], d['t_f'], q)
    ux = grad(u, d['x_f'])
    pde = (grad(u, d['t_f']) + u*ux - nu*grad(ux, d['x_f'])).square().mean()
    ic = (model(d['x_ic'], d['t_ic'], q)-d['u_ic']).square().mean()
    bc = .5*(model(d['x_bc0'], d['t_bc'], q).square().mean()+model(d['x_bc1'], d['t_bc'], q).square().mean())
    for x,y in zip(a,(pde,ic,bc)):
        torch.testing.assert_close(x,y,rtol=1e-7,atol=1e-12)
    print('PASS: vectorized physics loss equals original loss for a fixed Q', flush=True)


def fine_tune(seed, budget, ctx, args, dest):
    import copy
    started = time.perf_counter()
    cfg = read_config(seed)
    set_seed(seed)
    d = sample_domain(cfg, DEVICE)
    model = copy.deepcopy(ctx['model'])
    model.train()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.classical.parameters():
        p.requires_grad_(True)
    theta0 = model.theta.detach().clone()
    classical0 = [p.detach().clone() for p in model.classical.parameters()]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 3297
    nu = cfg['problem']['nu']
    verify_loss(model, d, ctx['q0'], nu)
    opt = torch.optim.Adam(model.classical.parameters(), lr=args.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    rng = np.random.default_rng(np.random.SeedSequence([seed, budget, 53291]))
    hist = []
    method = 'Ideal' if budget == 0 else 'REM+ZNE'
    train_started = time.perf_counter()
    for ep in range(1, args.epochs+1):
        q_np = samples(ctx, budget, 1 if budget == 0 else args.draws, rng, method)
        opt.zero_grad(set_to_none=True)
        d['x_f'].grad = d['t_f'].grad = None
        pde, ic, bc = loss_terms(model, d, torch.as_tensor(q_np), nu)
        loss = pde + ic + bc
        assert torch.isfinite(loss)
        loss.backward()
        gc = grad_norm(model.classical.parameters())
        assert np.isfinite(gc)
        assert model.theta.grad is None
        hist.append(dict(epoch=ep, loss_tot=loss.item(), loss_pde=pde.item(), loss_ic=ic.item(),
                         loss_bc=bc.item(), g_c=gc, Q_mean=float(q_np.mean()),
                         Q_std=float(q_np.std()), lr=opt.param_groups[0]['lr']))
        opt.step(); sch.step()
        if ep == 1 or ep % 200 == 0 or ep == args.epochs:
            print(f'seed={seed} shots={budget} | {ep}/{args.epochs} | loss={loss.item():.6e}', flush=True)
    train_seconds = time.perf_counter() - train_started
    assert torch.equal(model.theta.detach(), theta0)
    assert any(not torch.equal(p.detach(), p0) for p, p0 in zip(model.classical.parameters(), classical0)), 'Classical weights did not change'
    print(f'PASS: quantum parameters unchanged; classical parameters updated | train_seconds={train_seconds:.3f} | seconds_per_epoch={train_seconds/args.epochs:.4f}', flush=True)
    model.eval()
    # Use the exact stored evaluation grid, not the training-domain sampler.
    with np.load(BASE/f'seed_{seed}'/'prediction.npz') as old:
        X, T, U = old['x'], old['t'], old['u_exact']
    if X.size != U.size or T.size != U.size:
        X,T = np.meshgrid(X.reshape(-1),T.reshape(-1))
    with torch.no_grad():
        f = model(torch.as_tensor(X.reshape(-1,1), dtype=torch.float64),
                  torch.as_tensor(T.reshape(-1,1), dtype=torch.float64),
                  torch.ones(())).numpy().ravel()
    orig = np.asarray(ctx['factor']).ravel()
    u = U.ravel()
    rms = np.sqrt(np.mean(u*u))
    # Same independent evaluation draws for all variants and all training budgets.
    rows = []
    assert abs(ctx['q_mitigated']) > 1e-10
    factors = {'Original': orig, 'Adapted': f,
               'Analytic compensation': orig * ctx['q0']/ctx['q_mitigated']}
    for method_eval, budgets in [('Ideal',(0,)),('Shot noise',BUDGETS),
                                 ('IBM noise',BUDGETS),('REM+ZNE',BUDGETS)]:
        for shots in budgets:
            rng_eval = np.random.default_rng(np.random.SeedSequence([seed,shots,86321]))
            q_eval = samples(ctx, shots, 1 if shots == 0 else args.repeats, rng_eval, method_eval)
            for label, F in factors.items():
                for rep,q in enumerate(q_eval,1):
                    err = float(np.sqrt(np.mean((F*q-u)**2)))
                    rows.append(dict(seed=seed,train_shots=budget,model=label,method=method_eval,
                                     shots=shots,repeat=rep,Q=float(q),rmse=err,relative_l2=err/rms,
                                     snapshot=ctx['snapshot']))
    table = pd.DataFrame(rows)
    assert np.isfinite(table['rmse']).all()
    dest.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(hist).to_csv(dest/'history.csv',index=False)
    table.to_csv(dest/'inference.csv',index=False)
    torch.save(model.state_dict(),dest/'checkpoint.pt')
    np.savez_compressed(dest/'prediction.npz',x=X,t=T,u_exact=U,
                        u_pred_ideal=(f*ctx['q0']).reshape(U.shape),
                        u_pred_mitigated=(f*ctx['q_mitigated']).reshape(U.shape))
    metadata = dict(seed=seed,train_shots=budget,epochs=args.epochs,lr=args.lr,draws=args.draws,
                    repeats=args.repeats,snapshot=ctx['snapshot'],method='Ideal' if budget==0 else 'REM+ZNE',
                    quantum_frozen=True, q_exact=ctx['q0'],q_mitigated_exact=ctx['q_mitigated'],
                    original_config=cfg)
    (dest/'config.yaml').write_text(yaml.safe_dump(metadata,sort_keys=False))
    (dest/'metrics.json').write_text(json.dumps(dict(complete=True,seed=seed,train_shots=budget,
                                                    final_loss=hist[-1]['loss_tot'],train_seconds=train_seconds),indent=2))
    print(table[(table['method']=='REM+ZNE') & (table['shots']==(budget or 150000))]
          .groupby('model')['relative_l2'].median().mul(100).to_string(),flush=True)
    print(f'Saved {dest} | elapsed_seconds={time.perf_counter()-started:.3f}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',default='ibm_kingston')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS[:3])
    p.add_argument('--shots',nargs='+',type=int,default=[0,*BUDGETS])
    p.add_argument('--epochs',type=int,default=2000)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--draws',type=int,default=32)
    p.add_argument('--repeats',type=int,default=100)
    p.add_argument('--test',action='store_true')
    args=p.parse_args()
    assert set(args.seeds)<=set(SEEDS) and set(args.shots)<={0,*BUDGETS}
    assert len(args.seeds)==len(set(args.seeds)) and len(args.shots)==len(set(args.shots))
    assert min(args.epochs,args.draws,args.repeats)>0 and args.lr>=1e-6
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    ctx=setup(args.backend)
    root=OUT/f'ibm_adaptation_{args.backend}'
    for seed in (args.seeds[:1] if args.test else args.seeds):
        cached=prepare(seed,ctx)
        if args.test:
            args.epochs=2; args.repeats=3
            with tempfile.TemporaryDirectory() as tmp:
                for budget in args.shots:
                    fine_tune(seed,budget,cached,args,Path(tmp)/f'shots_{budget}')
            print('PASS: all adaptation tests; no persistent files or QPU access.',flush=True)
        else:
            for budget in args.shots:
                dest=root/f'shots_{budget}'/f'seed_{seed}'
                if dest.exists():
                    raise FileExistsError(f'Existing result: {dest}; inspect before rerunning')
                fine_tune(seed,budget,cached,args,dest)

if __name__=='__main__':
    main()
