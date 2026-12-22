import csv
import json
import numpy as np
import torch
import yaml

from .models import MLP, ClassicalMAPC
from .quantum import QuantumMAPC
from .problems import set_seed
from .regimes import sample_domain


def grad(u, x):
    return torch.autograd.grad(
        u, x, torch.ones_like(u),
        create_graph=True
    )[0]


def grad_norm(params):
    return float(np.sqrt(sum(
        p.grad.detach().square().sum().item()
        for p in params if p.grad is not None
    )))


def train_one(cfg, seed, folder, device):

    set_seed(seed)
    d = sample_domain(cfg, device)

    m, tr = cfg['model'], cfg['training']

    # Model
    if m['name'] == 'mlp':

        model = MLP(
            m['depth'],
            m['width']
        ).to(device)

    elif m['name'] == 'mapc_classical':

        model = ClassicalMAPC(
            m['depth'],
            m['width'],
            m['degree'],
            m['init_std'],
            aux_depth=m.get('aux_depth', 1),
            aux_width=m.get('aux_width', 4)
        ).to(device)

    elif m['name'] == 'qpinn_mapc':
        model = QuantumMAPC(m).to(device)
    else:
        raise ValueError(f"Modelo inválido: {m['name']}")

    backbone = (
        model.classical
        if hasattr(model, 'classical')
        else model
    )

    backbone.set_bounds(
        cfg['problem']['bounds']
    )

    is_mapc = isinstance(model, ClassicalMAPC)
    is_quantum = isinstance(model, QuantumMAPC)

    set_seed(seed)

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=tr['lr_init']
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=tr['epochs'],
        eta_min=tr['lr_min']
    )

    n_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    nu = cfg['problem']['nu']
    history = []

    print(
        f"{m['name']} | seed={seed} | "
        f"params={n_params} | {device}",
        flush=True
    )

    # Training
    for ep in range(1, tr['epochs'] + 1):

        optimizer.zero_grad()

        d['x_f'].grad = d['t_f'].grad = None

        # PDE
        predict = model

        if is_quantum:
            Q, o, raw, z = model.polynomial()
            loss_inf = z.square().mean()
            predict = lambda x, t: model(x, t, Q)

        u = predict(d['x_f'], d['t_f'])

        u_t = grad(u, d['t_f'])
        u_x = grad(u, d['x_f'])
        u_xx = grad(u_x, d['x_f'])

        loss_pde = (
            u_t + u * u_x - nu * u_xx
        ).square().mean()

        # Initial condition
        loss_ic = (
            predict(d['x_ic'], d['t_ic']) - d['u_ic']
        ).square().mean()

        # Boundary conditions
        loss_bc = 0.5 * (
            predict(d['x_bc0'], d['t_bc']).square().mean()
            + predict(d['x_bc1'], d['t_bc']).square().mean()
        )

        # Total loss
        loss_phys = (
            tr.get('lambda_pde', 1.0) * loss_pde
            + tr.get('lambda_ic', 5.0) * loss_ic
            + tr.get('lambda_bc', 5.0) * loss_bc
        )

        loss = loss_phys

        if is_quantum:
            loss = loss + m['lambda_inf'] * loss_inf

        loss.backward()

        # Common diagnostics
        row = dict(
            epoch=ep,
            loss_tot=loss.item(),
            loss_pde=loss_pde.item(),
            loss_ic=loss_ic.item(),
            loss_bc=loss_bc.item(),
            g_c=grad_norm(
                model.classical.parameters()
                if (is_mapc or is_quantum) else model.parameters()
            ),
            lr=optimizer.param_groups[0]['lr']
        )

        # MAPC diagnostics
        if is_mapc:

            row['g_aux'] = grad_norm(
                [model.z_latent]
                + list(model.surrogate_net.parameters())
            )

            with torch.no_grad():

                Q, o = model.polynomial()

                row['Q'] = Q.item()

                row.update({
                    f'o{k+1}': v.item()
                    for k, v in enumerate(o)
                })

        if is_quantum:

            row.update(
                loss_phys=loss_phys.item(),
                loss_inf=loss_inf.item(),
                pred=z.abs().mean().item(),
                coherence_proxy=float(np.sqrt(
                    np.clip(1-z.abs().mean().item()**2, 0, 1)
                )),
                g_q=grad_norm([model.theta]),
                g_scale=grad_norm([model.obs_scale]),
                Q=Q.item()
            )

            for k in range(len(o)):
                row[f'o{k+1}'] = o[k].item()
                row[f'exp{k+1}'] = raw[k].item()
                row[f'scale{k+1}'] = model.obs_scale[k].item()

            for k, value in enumerate(z):
                row[f'z{k+1}'] = value.item()

        history.append(row)

        optimizer.step()
        scheduler.step()

        if ep == 1 or ep % tr['log_every'] == 0 or ep == tr['epochs']:

            print(
                f"{ep}/{tr['epochs']} | "
                f"loss={loss.item():.6e} | "
                f"PDE={loss_pde.item():.6e}",
                flush=True
            )

    # Evaluation
    with torch.no_grad():

        pred = model(d['x_test'], d['t_test'])

        diff = pred - d['u_test']

        rmse = diff.square().mean().sqrt().item()

        norm = torch.linalg.vector_norm(d['u_test']).item()

        rel_l2 = (
            torch.linalg.vector_norm(diff).item() / norm
            if norm else None
        )

    metrics = dict(
        seed=seed,
        params=n_params,
        rmse=rmse,
        relative_l2=rel_l2,
        final_loss_tot=history[-1]['loss_tot'],
        final_loss_pde=history[-1]['loss_pde']
    )

    # Save results
    folder.mkdir(parents=True, exist_ok=False)

    with (folder / 'history.csv').open('w', newline='') as f:

        w = csv.DictWriter(
            f,
            fieldnames=history[0].keys()
        )

        w.writeheader()
        w.writerows(history)

    g = cfg['data']['eval_grid']

    np.savez_compressed(
        folder / 'prediction.npz',
        x=d['X'].cpu().numpy(),
        t=d['T'].cpu().numpy(),
        u_exact=d['u_test'].reshape(g, g).cpu().numpy(),
        u_pred=pred.reshape(g, g).cpu().numpy()
    )

    torch.save(
        model.state_dict(),
        folder / 'checkpoint.pt'
    )

    with (folder / 'config.yaml').open('w') as f:

        yaml.safe_dump(
            {**cfg, 'seeds': [seed]},
            f,
            sort_keys=False
        )

    with (folder / 'metrics.json').open('w') as f:

        json.dump(metrics, f, indent=2)

    print(
        f'RMSE={rmse:.6e} | Relative L2={rel_l2}',
        flush=True
    )

    return metrics
