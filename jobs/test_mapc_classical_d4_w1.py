import torch
from mpc.models import ClassicalMAPC

torch.set_default_dtype(torch.float64)

for l in (1, 2, 3):

    for w in (2, 4, 8):

        model = ClassicalMAPC(
            depth=4,
            width=32,
            degree=4,
            init_std=0.2,
            aux_depth=l,
            aux_width=w
        )

        total = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        backbone = sum(
            p.numel()
            for p in model.classical.parameters()
            if p.requires_grad
        )

        aux = total - backbone

        expected_aux = (
            20 + 21*w
            + (l-1)*(w*w+w)
        )

        assert backbone == 3297
        assert aux == expected_aux

        Q, o = model.polynomial()

        assert o.numel() == 4

        print(
            f'Layers={l} | Width={w} | '
            f'Aux={aux:3d} | '
            f'Total={total} | OK'
        )
