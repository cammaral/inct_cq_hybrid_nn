import math

import numpy as np
import torch

from functools import lru_cache


# ============================================================
# Cole-Hopf: single spatial mode
# ============================================================

def exact_cole_hopf_single(x, t, nu, a, b):

    e = torch.exp(-nu * math.pi**2 * t)

    num = (
        2.0 * nu * a * math.pi
        * e * torch.sin(math.pi * x)
    )

    den = (
        b + a * e * torch.cos(math.pi * x)
    )

    return num / den


# ============================================================
# Cole-Hopf: spatial modes 1 and 3
# ============================================================

def exact_cole_hopf_multimode(
    x, t, nu,
    a1=0.6,
    a3=0.35,
    b=1.0
):

    e1 = torch.exp(
        -nu * math.pi**2 * t
    )

    e3 = torch.exp(
        -9.0 * nu * math.pi**2 * t
    )

    num = 2.0 * nu * math.pi * (
        a1 * e1 * torch.sin(math.pi*x)
        + 3.0 * a3 * e3 * torch.sin(3.0*math.pi*x)
    )

    den = (
        b
        + a1 * e1 * torch.cos(math.pi*x)
        + a3 * e3 * torch.cos(3.0*math.pi*x)
    )

    return num / den


# ============================================================
# Raissi shock: Gauss-Hermite quadrature
# ============================================================

@lru_cache(maxsize=None)
def quadrature(order):

    return np.polynomial.hermite.hermgauss(order)


def exact_burgers_raissi(
    x, t,
    nu=0.01/math.pi,
    n_quad=128
):

    eta, weights = quadrature(n_quad)

    shape = x.shape

    xx = x.detach().cpu().numpy().reshape(-1, 1)

    tt = t.detach().cpu().numpy().reshape(-1, 1)

    result = np.empty_like(
        xx,
        dtype=np.float64
    )

    chunk = 2048

    for start in range(0, len(xx), chunk):

        end = min(start+chunk, len(xx))

        xc = xx[start:end]
        tc = tt[start:end]

        t_safe = np.maximum(tc, 1e-12)

        y = (
            xc
            - 2.0 * np.sqrt(nu*t_safe)
            * eta[None, :]
        )

        expo = (
            -np.cos(np.pi*y)
            / (2.0*np.pi*nu)
        )

        expo -= expo.max(
            axis=1,
            keepdims=True
        )

        w = weights[None, :] * np.exp(expo)

        u_quad = (
            np.sum(
                -np.sin(np.pi*y)*w,
                axis=1,
                keepdims=True
            )
            / np.sum(
                w,
                axis=1,
                keepdims=True
            )
        )

        result[start:end] = np.where(
            tc < 1e-12,
            -np.sin(np.pi*xc),
            u_quad
        )

    return torch.as_tensor(
        result.reshape(shape),
        dtype=x.dtype,
        device=x.device
    )


# ============================================================
# Select reference solution
# ============================================================

def exact_solution(x, t, problem):

    regime = problem['regime']

    nu = float(problem['nu'])

    if regime in ('R0', 'R1', 'R4'):

        return exact_cole_hopf_single(
            x,
            t,
            nu,
            problem['a'],
            problem['b']
        )

    elif regime == 'R2':

        return exact_burgers_raissi(
            x,
            t,
            nu=nu,
            n_quad=problem.get('n_quad', 128)
        )

    elif regime == 'R3':

        return exact_cole_hopf_multimode(
            x,
            t,
            nu=nu,
            a1=problem['a1'],
            a3=problem['a3'],
            b=problem['b']
        )

    raise ValueError(f'Unknown regime: {regime}')


# ============================================================
# Sampling: original multiregime notebook
# ============================================================

def sample_domain(cfg, device):

    problem = cfg['problem']
    data = cfg['data']

    (xmin, xmax), (tmin, tmax) = problem['bounds']

    nf = int(data['n_f'])
    nic = int(data['n_ic'])
    nbc = int(data['n_bc'])

    # Interior collocation points

    x_f = (
        xmin
        + (xmax-xmin)
        * torch.rand(nf, 1, device=device)
    ).requires_grad_(True)

    t_f = (
        tmin
        + (tmax-tmin)
        * torch.rand(nf, 1, device=device)
    ).requires_grad_(True)

    # Initial condition

    x_ic = (
        xmin
        + (xmax-xmin)
        * torch.rand(nic, 1, device=device)
    )

    t_ic = torch.full_like(x_ic, tmin)

    u_ic = exact_solution(
        x_ic,
        t_ic,
        problem
    )

    # Boundary conditions

    t_bc = (
        tmin
        + (tmax-tmin)
        * torch.rand(nbc, 1, device=device)
    )

    x_bc0 = torch.full_like(t_bc, xmin)

    x_bc1 = torch.full_like(t_bc, xmax)

    # Evaluation grid

    g = int(data['eval_grid'])

    xs = torch.linspace(
        xmin, xmax, g,
        device=device
    )

    ts = torch.linspace(
        tmin, tmax, g,
        device=device
    )

    X, T = torch.meshgrid(
        xs, ts,
        indexing='ij'
    )

    x_test = X.reshape(-1, 1)
    t_test = T.reshape(-1, 1)

    u_test = exact_solution(
        x_test,
        t_test,
        problem
    )

    return {
        'x_f': x_f,
        't_f': t_f,

        'x_ic': x_ic,
        't_ic': t_ic,
        'u_ic': u_ic,

        'x_bc0': x_bc0,
        'x_bc1': x_bc1,
        't_bc': t_bc,

        'X': X,
        'T': T,

        'x_test': x_test,
        't_test': t_test,
        'u_test': u_test
    }
