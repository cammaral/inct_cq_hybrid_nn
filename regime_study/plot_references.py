from pathlib import Path

import numpy as np
import torch
import yaml

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt

from mpc.regimes import exact_solution


torch.set_default_dtype(torch.float64)

folder = Path(
    'results/benchmark_regimes/references'
)

folder.mkdir(
    parents=True,
    exist_ok=True
)

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11
})

fig, axes = plt.subplots(
    2, 4,
    figsize=(17, 7),
    constrained_layout=True
)

for j, regime in enumerate(
    ['R1', 'R2', 'R3', 'R4']
):

    cfg = yaml.safe_load(
        Path(
            f'configs/regimes/{regime}/mlp.yaml'
        ).read_text()
    )

    p = cfg['problem']

    (xmin, xmax), (tmin, tmax) = p['bounds']

    # Fine reference grid for visualization

    x = torch.linspace(
        xmin, xmax, 400
    )

    t = torch.linspace(
        tmin, tmax, 400
    )

    X, T = torch.meshgrid(
        x, t,
        indexing='ij'
    )

    U = exact_solution(
        X,
        T,
        p
    )

    assert torch.isfinite(U).all()

    # Boundary condition validation

    bc_error = max(
        U[0, :].abs().max().item(),
        U[-1, :].abs().max().item()
    )

    assert bc_error < 1e-10

    print(
        f'{regime}: '
        f'BC error={bc_error:.3e}'
    )

    # Raissi initial condition

    if regime == 'R2':

        ic_error = (
            U[:, 0]
            + torch.sin(torch.pi*x)
        ).abs().max().item()

        assert ic_error < 1e-10

        print(
            f'Raissi IC error={ic_error:.3e}'
        )

    # Full solution

    ax = axes[0, j]

    vmax = U.abs().max().item()

    im = ax.pcolormesh(
        X.numpy(),
        T.numpy(),
        U.numpy(),
        shading='auto',
        cmap='RdBu_r',
        vmin=-vmax,
        vmax=vmax
    )

    fig.colorbar(
        im,
        ax=ax,
        label=r'$u(x,t)$'
    )

    ax.set(
        xlabel=r'$x$',
        ylabel=r'$t$',
        title=f'{regime} — {p["title"]}'
    )

    # Spatial profiles

    ax = axes[1, j]

    times = sorted(set([
        tmin,
        p['slice_t'],
        tmax
    ]))

    for ti in times:

        u = exact_solution(
            x,
            torch.full_like(x, ti),
            p
        )

        ax.plot(
            x.numpy(),
            u.numpy(),
            linewidth=1.8,
            label=f't = {ti:g}'
        )

    ax.set(
        xlabel=r'$x$',
        ylabel=r'$u(x,t)$'
    )

    ax.grid(alpha=0.2)
    ax.legend(frameon=False)

    # Save reference solution

    np.savez_compressed(
        folder / f'{regime}.npz',
        x=X.numpy(),
        t=T.numpy(),
        u_exact=U.numpy()
    )

fig.savefig(
    folder / 'burgers_regimes.png',
    dpi=300,
    bbox_inches='tight'
)

fig.savefig(
    folder / 'burgers_regimes.pdf',
    bbox_inches='tight'
)

plt.close(fig)

print('All reference solutions saved.')
