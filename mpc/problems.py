import numpy as np
import torch


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def exact_burgers(x, t, nu, a, b):
    e = torch.exp(-nu * np.pi**2 * t)

    return 2 * nu * a * np.pi * e * torch.sin(np.pi * x) / (
        b + a * e * torch.cos(np.pi * x)
    )


def sample_domain(cfg, device):
    p, d = cfg['problem'], cfg['data']

    if not (p['nu'] > 0 and p['b'] > abs(p['a'])):
        raise ValueError('Use nu > 0 e b > |a|.')

    x_f = torch.rand(d['N_f'], 1, device=device, requires_grad=True)
    t_f = torch.rand(d['N_f'], 1, device=device, requires_grad=True)

    x_ic = torch.rand(d['N_ic'], 1, device=device)
    t_ic = torch.zeros_like(x_ic)
    u_ic = exact_burgers(x_ic, t_ic, **p)

    t_bc = torch.rand(d['N_bc'], 1, device=device)
    x_bc0 = torch.zeros_like(t_bc)
    x_bc1 = torch.ones_like(t_bc)

    grid = torch.linspace(0, 1, d['eval_grid'], device=device)
    X, T = torch.meshgrid(grid, grid, indexing='ij')

    x_test, t_test = X.reshape(-1, 1), T.reshape(-1, 1)
    u_test = exact_burgers(x_test, t_test, **p)

    return dict(
        x_f=x_f, t_f=t_f,
        x_ic=x_ic, t_ic=t_ic, u_ic=u_ic,
        t_bc=t_bc, x_bc0=x_bc0, x_bc1=x_bc1,
        X=X, T=T,
        x_test=x_test, t_test=t_test, u_test=u_test
    )
