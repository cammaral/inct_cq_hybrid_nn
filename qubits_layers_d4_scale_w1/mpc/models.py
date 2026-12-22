import torch
from torch import nn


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

        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x, t):
        xt = 2.0 * torch.cat([x, t], dim=1) - 1.0
        return self.net(xt)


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
            raise ValueError('degree deve ser 2, 3 ou 4.')

        if aux_depth < 1 or aux_width < 1:
            raise ValueError('Invalid auxiliary architecture.')

        self.degree = degree

        # Classical backbone
        self.classical = MLP(depth, width)

        # Trainable latent vector
        self.z_latent = nn.Parameter(
            init_std * torch.randn(1, 16)
        )

        # Classical surrogate
        layers = []
        in_dim = 16

        for _ in range(aux_depth):

            layers.extend([
                nn.Linear(in_dim, aux_width),
                nn.Tanh()
            ])

            in_dim = aux_width

        layers.append(
            nn.Linear(in_dim, max(3, degree))
        )

        self.surrogate_net = nn.Sequential(*layers)

        for layer in self.surrogate_net:

            if isinstance(layer, nn.Linear):

                nn.init.normal_(
                    layer.weight,
                    mean=0.0,
                    std=init_std
                )

                nn.init.zeros_(layer.bias)

    def polynomial(self):

        o = self.surrogate_net(self.z_latent).squeeze(0)

        term = Q = o[0]

        for k in range(1, self.degree):
            term = term * o[k]
            Q = Q + term

        return Q, o

    def forward(self, x, t):

        Q, _ = self.polynomial()

        return (1.0 + self.classical(x, t)) * Q
