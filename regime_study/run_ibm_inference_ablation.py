"""Offline inference ablations. Put beside run_ibm_mitigation.py (cluster-patched setup).
All shot budgets include the allocation pilot, if used; REM calibration cost is not included.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

S = np.array([1., 3., 5.])
BUDGETS = [50000, 150000, 200000, 500000, 1000000, 5000000]
FITS = ('linear', 'quadratic', 'exponential')
ORDERS = ('observables', 'polynomial')
ALLOC = ('uniform', '60-20-20', 'optimized')
PILOT = 1000  # per folding factor, charged to each optimized budget
W = {f: np.linalg.pinv(np.vander(S, N=d+1, increasing=True))[0]
     for f, d in [('linear', 1), ('quadratic', 2)]}


def poly(o, scale):
    return np.cumprod(o * scale, axis=-1).sum(axis=-1)


def extrap(y, fit):
    # y: (..., 3, number_of_observables). Exponential: signed log-linear
    # fit A exp(-b s), 0<=b<=1; mixed signs/near-zero -> linear fallback.
    linear = np.einsum('i,...ij->...j', W['linear'], y)
    if fit != 'exponential':
        return np.einsum('i,...ij->...j', W[fit], y), np.zeros(linear.shape, bool)
    valid = np.all(np.abs(y)>1e-8, axis=-2) & (
        np.all(y>0, axis=-2) | np.all(y<0, axis=-2))
    logy = np.log(np.maximum(np.abs(y), 1e-8))
    slope = np.clip(np.einsum('i,...ij->...j', (S-S.mean())/np.sum((S-S.mean())**2), logy), -1., 0.)
    intercept = logy.mean(axis=-2) - slope*S.mean()
    z = np.sign(y[..., 0, :])*np.exp(intercept)
    return np.where(valid, z, linear), ~valid


def estimator(o, scale, fit, order):
    if order == 'observables':
        z, fallback = extrap(o, fit)
        return poly(z, scale), fallback.any(axis=-1)
    z, fallback = extrap(poly(o, scale)[..., None], fit)
    return z[..., 0], fallback[..., 0]


def split(total, weights, minimum=1):
    w = np.asarray(weights, float)
    if not np.isfinite(w).all() or w.sum() <= 0:
        w = np.ones(3)
    x = (total-3*minimum)*w/w.sum()
    n = np.floor(x).astype(int)+minimum
    n[np.argsort(-(x-n+minimum))[:total-n.sum()]] += 1
    assert n.sum() == total and n.min() >= minimum
    return n


def optimized(total, pilot, rem, scale, fit, order):
    o = pilot @ rem.T
    jac = np.zeros_like(o)
    h = 1e-5
    for k in range(3):
        for j in range(o.shape[1]):
            delta = np.zeros_like(o)
            delta[k,j] = h
            jac[k,j] = (estimator(o+delta, scale, fit, order)[0]
                        -estimator(o-delta, scale, fit, order)[0])/(2*h)
    # Delta method: Var(Q) ~= sum_k Var_p(g_k(bitstring))/n_k.
    g = jac @ rem
    var = np.maximum(0., (pilot*g*g).sum(axis=1)-(pilot*g).sum(axis=1)**2)
    # Keep >=5% per factor to avoid starving a circuit from noisy pilot estimates.
    remaining = total-3*PILOT
    return split(remaining, np.sqrt(var), max(1, int(.05*remaining)))


def evaluate(seed, c, repeats, budgets):
    p = c['probs']; ideal = c['ideal']; signs = c['signs']; rem = c['rem']; scale = c['scale']
    q0, A, B, C, urms = [float(c[k]) for k in ('q0','A','B','C','urms')]
    snapshot = str(c['snapshot']); rows = []
    def add(method, fit, order, alloc, budget, q, n, fallback=False, pilot=0):
        q = np.atleast_1d(q); r = np.arange(1,len(q)+1) if budget else np.zeros(len(q), int)
        dq = q-q0
        rmse = np.sqrt(np.maximum(0,C+2*B*dq+A*dq*dq))
        ns = np.broadcast_to(n, (len(q),3))
        fb = np.broadcast_to(fallback, q.shape)
        assert np.isfinite(q).all() and np.isfinite(rmse).all()
        if budget: assert np.all(ns.sum(axis=1)+pilot==budget)
        rows.append(pd.DataFrame(dict(seed=seed,snapshot=snapshot,method=method,fit=fit,order=order,
            allocation=alloc,shots=budget,repeat=r,Q=q,Q_exact=q0,Q_error_pct=100*np.abs(dq/q0),
            Q_signed_error_pct=100*dq/q0,rmse=rmse,relative_l2=rmse/urms,
            n1=ns[:,0],n3=ns[:,1],n5=ns[:,2],pilot_shots=pilot,fallback=fb)))
    add('Ideal','none','none','none',0,q0,[0,0,0])
    for method, transform in [('IBM noise',signs),('REM',rem)]:
        add(method,'none','none','none',0,poly(p[0]@transform.T,scale),[0,0,0])
    for fit in FITS:
        for order in ORDERS:
            q, fb = estimator(p@rem.T,scale,fit,order)
            add('REM+ZNE',fit,order,'exact',0,q,[0,0,0],fb)
    for budget in budgets:
        rng = np.random.default_rng(np.random.SeedSequence([seed,budget,82911]))
        raw = rng.multinomial(budget,p[0],size=repeats)/budget
        for method, transform in [('IBM noise',signs),('REM',rem)]:
            add(method,'none','none','none',budget,poly(raw@transform.T,scale),[budget,0,0])
        sh = rng.multinomial(budget,ideal,size=repeats)/budget
        add('Shot noise','none','none','none',budget,poly(sh@signs.T,scale),[budget,0,0])
        for alloc, weights in [('uniform',[1,1,1]),('60-20-20',[.6,.2,.2])]:
            n = split(budget,weights)
            sample = np.stack([rng.multinomial(int(k),pr,size=repeats)/k for k,pr in zip(n,p)],axis=1)
            if alloc == 'uniform':
                q,fb = estimator(sample@signs.T,scale,'linear','observables')
                add('ZNE','linear','observables',alloc,budget,q,n,fb)
            for fit in FITS:
                for order in ORDERS:
                    q,fb = estimator(sample@rem.T,scale,fit,order)
                    add('REM+ZNE',fit,order,alloc,budget,q,n,fb)
        # Independent pilot for each replicate; reuse it for allocation decisions,
        # but never use its counts in the final estimator (conservative budget).
        pilots = np.stack([rng.multinomial(PILOT,pr,size=repeats)/PILOT for pr in p],axis=1)
        for fit in FITS:
            for order in ORDERS:
                ns = np.array([optimized(budget,pi,rem,scale,fit,order) for pi in pilots])
                sample = np.array([[rng.multinomial(int(n),pr)/n for n,pr in zip(nn,p)] for nn in ns])
                q,fb = estimator(sample@rem.T,scale,fit,order)
                add('REM+ZNE',fit,order,'optimized',budget,q,ns,fb,3*PILOT)
        print(f'seed={seed} | budget={budget} | all strategies complete',flush=True)
    return pd.concat(rows,ignore_index=True)


def cache_seed(seed, context, path):
    import torch
    from qiskit.quantum_info import Statevector
    from run_shots import BASE, reference
    from run_ibm_mitigation import normalized, fold
    compact, sim, readout, measure, diag, snapshot = context
    if path.exists():
        with np.load(path) as z: c = {k:z[k] for k in z.files}
        assert str(c['snapshot']) == snapshot and int(c['seed']) == seed
        np.testing.assert_allclose(c['probs'][0],diag[seed]['probabilities'],rtol=1e-6,atol=1e-9)
        return c
    model, factor, U, q0 = reference(BASE/f'seed_{seed}')
    theta = model.theta.detach().numpy().ravel()
    scale = model.obs_scale.detach().numpy().ravel()[:model.degree]
    words = model.words[:model.degree]
    assert all(len(w)==8 and set(w)<={'X','I'} for w in words)
    masks = [sum(1<<i for i,ch in enumerate(w) if ch=='X') for w in words]
    signs = np.array([[(-1.)**((b&m).bit_count()) for b in range(256)] for m in masks])
    rem = np.linalg.solve(readout,signs.T).T
    np.testing.assert_allclose(readout@rem.T,signs.T,atol=1e-9)
    bound = compact.assign_parameters({p:theta[int(p.name.split('[')[1].split(']')[0])] for p in compact.parameters})
    ideal = normalized(Statevector.from_instruction(bound).probabilities(qargs=measure))
    np.testing.assert_allclose(poly(ideal@signs.T,scale),q0,rtol=1e-5,atol=5e-7)
    probs = [normalized(diag[seed]['probabilities'])]
    np.testing.assert_allclose(poly(probs[0]@signs.T,scale),diag[seed]['Q_noisy_exact'],rtol=1e-6,atol=1e-8)
    for s in [3,5]:
        qc = fold(bound,s)
        np.testing.assert_allclose(Statevector.from_instruction(qc).probabilities(qargs=measure),ideal,rtol=1e-6,atol=1e-9)
        qc.save_probabilities(measure,label='p')
        result = sim.run(qc,shots=1).result()
        assert result.success, result.status
        probs.append(normalized(normalized(result.data(0)['p'])@readout))
        print(f'PASS seed={seed} folding={s}',flush=True)
    f,u = np.asarray(factor).ravel(),np.asarray(U).ravel()
    r = f*q0-u
    c = dict(seed=seed,snapshot=snapshot,probs=np.array(probs),ideal=ideal,signs=signs,rem=rem,scale=scale,q0=q0,
             A=np.mean(f*f),B=np.mean(f*r),C=np.mean(r*r),urms=np.sqrt(np.mean(u*u)))
    assert q0!=0 and c['urms']>0
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**c); tmp.replace(path)
    return c


def main():
    import torch
    from run_shots import OUT, SEEDS
    from run_ibm_mitigation import setup
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',default='ibm_kingston')
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    parser.add_argument('--repeats',type=int,default=100)
    parser.add_argument('--test',action='store_true')
    args = parser.parse_args()
    assert set(args.seeds)<=set(SEEDS) and len(set(args.seeds))==len(args.seeds)
    assert args.repeats>0
    torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
    ctx = setup(args.backend)
    dest = OUT/f'ibm_inference_ablation_{args.backend}'
    dest.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds[:1] if args.test else args.seeds:
        path = dest/f'seed_{seed}.csv'
        if path.exists() and not args.test:
            print('SKIP',path,flush=True); continue
        c = cache_seed(seed,ctx,dest/f'probabilities_{seed}.npz')
        df = evaluate(seed,c,3 if args.test else args.repeats,[50000] if args.test else BUDGETS)
        if args.test:
            print(df.groupby(['method','fit','order','allocation','shots']).relative_l2.median().to_string())
            print('PASS: test; probability cache saved, no result CSV and no QPU access.')
        else:
            tmp = path.with_suffix('.tmp.csv'); df.to_csv(tmp,index=False); tmp.replace(path)
            print('Saved',path,len(df),'rows',flush=True)

if __name__=='__main__':
    main()
