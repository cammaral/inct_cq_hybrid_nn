import torch
from torch import nn


# ============================================================
# Classical backbone
# ============================================================

class MLP(nn.Module):

    def __init__(self, depth=4, width=32):

        super().__init__()

        layers = []
        in_dim = 2

        for _ in range(depth):

            layers.extend([
                nn.Linear(in_dim, width),
                nn.Tanh()
            ])

            in_dim = width

        layers.append(
            nn.Linear(in_dim, 1)
        )

        self.net = nn.Sequential(*layers)

        for layer in self.net:

            if isinstance(layer, nn.Linear):

                nn.init.xavier_normal_(
                    layer.weight
                )

                nn.init.zeros_(
                    layer.bias
                )

        self.set_bounds([
            [0.0, 1.0],
            [0.0, 1.0]
        ])

    def set_bounds(self, bounds):

        p = next(self.parameters())

        lower = p.new_tensor([
            bounds[0][0],
            bounds[1][0]
        ])

        upper = p.new_tensor([
            bounds[0][1],
            bounds[1][1]
        ])

        self.register_buffer(
            'domain_lower',
            lower,
            persistent=False
        )

        self.register_buffer(
            'domain_upper',
            upper,
            persistent=False
        )

    def forward(self, x, t):

        xt = torch.cat([x, t], dim=1)

        xt = 2.0 * (
            xt - self.domain_lower
        ) / (
            self.domain_upper - self.domain_lower
        ) - 1.0

        return self.net(xt)


# ============================================================
# Classical MAPC
# ============================================================

class ClassicalMAPC(nn.Module):

    def __init__(
        self,
        depth=4,
        width=32,
        degree=3,
        init_std=0.2,
        aux_depth=1,
        aux_width=4
    ):

        super().__init__()

        if degree not in (2, 3, 4):

            raise ValueError(
                'degree must be 2, 3 or 4'
            )

        self.degree = degree

        # Classical backbone

        self.classical = MLP(
            depth,
            width
        )

        # Trainable latent vector

        self.z_latent = nn.Parameter(
            init_std * torch.randn(1, 16)
        )

        # Auxiliary neural network

        layers = []

        in_dim = 16

        for _ in range(aux_depth):

            layers.extend([
                nn.Linear(in_dim, aux_width),
                nn.Tanh()
            ])

            in_dim = aux_width

        layers.append(
            nn.Linear(
                in_dim,
                max(3, degree)
            )
        )

        self.surrogate_net = nn.Sequential(
            *layers
        )

        # Initialization

        for layer in self.surrogate_net:

            if isinstance(layer, nn.Linear):

                nn.init.normal_(
                    layer.weight,
                    mean=0.0,
                    std=init_std
                )

                nn.init.zeros_(
                    layer.bias
                )

    def polynomial(self):

        o = self.surrogate_net(
            self.z_latent
        ).squeeze(0)

        term = Q = o[0]

        for k in range(1, self.degree):

            term = term * o[k]

            Q = Q + term

        return Q, o

    def forward(self, x, t):

        Q, _ = self.polynomial()

        return (
            1.0 + self.classical(x, t)
        ) * Q
