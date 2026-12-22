import torch
from mpc.models import ClassicalMAPC

torch.set_default_dtype(torch.float64)

for l in (1, 2, 3):

    for w in (2, 4, 8):

        model = ClassicalMAPC(
            depth=4,
            width=32,
            degree=3,
            init_std=0.2,
            aux_depth=l,
            aux_width=w
        )

        total = sum(
            p.numel()
            for p in model.parameters()
        )

        classical = sum(
            p.numel()
            for p in model.classical.parameters()
        )

        aux = total - classical

        expected = (
            19 + 20*w
            + (l-1)*(w*w+w)
        )

        assert aux == expected
        assert classical == 3297

        x = torch.rand(10, 1, requires_grad=True)
        t = torch.rand(10, 1, requires_grad=True)

        u = model(x, t)

        u_x = torch.autograd.grad(
            u, x,
            torch.ones_like(u),
            create_graph=True
        )[0]

        u_xx = torch.autograd.grad(
            u_x, x,
            torch.ones_like(u_x),
            create_graph=True
        )[0]

        loss = (
            u.square().mean()
            + u_xx.square().mean()
        )

        loss.backward()

        assert all(
            p.grad is not None
            for p in model.parameters()
        )

        print(
            f'Layers={l} | Width={w} | '
            f'Aux={aux:3d} | Total={total} | OK'
        )
