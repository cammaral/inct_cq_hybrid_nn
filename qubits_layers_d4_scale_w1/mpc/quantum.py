import torch
from torch import nn
from .models import MLP


class QuantumMAPC(nn.Module):

    def __init__(self, cfg):
        super().__init__()

        self.degree = cfg['degree']
        self.n = n = cfg['n_qubits']
        self.layers = cfg['n_layers']

        # Classical backbone
        self.classical = MLP(
            cfg['depth'], cfg['width']
        )

        # Variational parameters
        self.theta = nn.Parameter(
            cfg['init_std'] *
            torch.randn(self.layers, n, 2)
        )

        # Coupling observables
        self.words = cfg['observables'][:max(3, self.degree)]

        if len(self.words) < self.degree:
            raise ValueError('Not enough observables.')

        # Optional trainable rescaling
        scale = torch.ones(len(self.words))

        if cfg['trainable_obs_scale']:
            self.obs_scale = nn.Parameter(scale)
        else:
            self.register_buffer('obs_scale', scale)

        # Computational basis
        idx = torch.arange(2**n)

        bits = [
            (idx >> (n-1-q)) & 1
            for q in range(n)
        ]

        # Initial state
        psi0 = torch.zeros(
            2**n, dtype=torch.complex128
        )

        psi0[0] = 1

        self.register_buffer('psi0', psi0)

        # CZ ring
        cz = torch.ones_like(psi0)

        edges = {
            (min(q, (q+1)%n), max(q, (q+1)%n))
            for q in range(n) if n > 1
        }

        for i, j in sorted(edges):
            cz = cz * (1 - 2*bits[i]*bits[j])

        self.register_buffer('cz', cz)

        # Local Z observables for informational loss
        z_words = [
            'I'*q + 'Z' + 'I'*(n-q-1)
            for q in range(n)
        ]

        # Pauli operators as permutations and phases
        flips, phases = [], []

        for word in self.words + z_words:

            if len(word) != n or not set(word) <= set('IXYZ'):
                raise ValueError(f'Invalid Pauli word: {word}')

            mask = 0
            phase = torch.ones_like(psi0)

            for q, p in enumerate(word):

                if p in 'XY':
                    mask ^= 1 << (n-1-q)

                if p == 'Y':
                    phase = phase * (1j*(2*bits[q]-1))

                elif p == 'Z':
                    phase = phase * (1-2*bits[q])

            flips.append(idx ^ mask)
            phases.append(phase)

        self.register_buffer(
            'flips', torch.stack(flips)
        )

        self.register_buffer(
            'phases', torch.stack(phases)
        )

    def statevector(self):

        psi = self.psi0

        for layer in self.theta:

            for q, (ry, rz) in enumerate(layer):

                c = torch.cos(ry/2)
                s = torch.sin(ry/2)

                em = torch.exp(-.5j*rz)
                ep = torch.exp(.5j*rz)

                # Rz @ Ry
                gate = torch.stack([
                    torch.stack([em*c, -em*s]),
                    torch.stack([ep*s, ep*c])
                ])

                v = psi.reshape(
                    [2]*self.n
                ).movedim(q, -1)

                v = v @ gate.T

                psi = v.movedim(
                    -1, q
                ).reshape(-1)

            psi = self.cz * psi

        return psi

    def polynomial(self):

        psi = self.statevector()

        vals = (
            psi.conj() *
            self.phases *
            psi[self.flips]
        ).sum(-1).real

        raw = vals[:len(self.words)]
        z = vals[len(self.words):]

        o = self.obs_scale * raw

        Q = o[:self.degree].cumprod(0).sum()

        return Q, o, raw, z

    def forward(self, x, t, Q=None):

        if Q is None:
            Q = self.polynomial()[0]

        return (1 + self.classical(x, t)) * Q
