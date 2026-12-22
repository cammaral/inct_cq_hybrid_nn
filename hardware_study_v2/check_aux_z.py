import inspect
import tempfile
import re

from pathlib import Path

import numpy as np
import pandas as pd
import torch

import periodic

from common import config, trainer

ARCH = "q8_l6"
SEED = 1924

cfg = config(ARCH, SEED)

assert float(cfg["model"]["lambda_inf"]) == 0.

print("\n===== AUXILIARY OBSERVABLES IN TRAINER =====")

for i, line in enumerate(
    inspect.getsource(trainer.train_one).splitlines(), 1
):
    if re.search(
        r"\b(z|lambda_inf|loss_inf|coherence_proxy)\b",
        line
    ):
        print(i, line)

Base = periodic.PeriodicMAPC

class Probe(Base):

    value = None

    def polynomial(self):

        Q, o, raw, z = super().polynomial()

        if self.value is not None:
            z = torch.full_like(z, self.value)

        return Q, o, raw, z

periodic.PeriodicMAPC = Probe

histories = []
checkpoints = []

with tempfile.TemporaryDirectory() as tmp:

    for i, value in enumerate([None, 0., 0.7]):

        Probe.value = value

        folder = Path(tmp) / f"probe_{i}"

        periodic.execute(
            ARCH, SEED, 2,
            folder, epochs=4
        )

        histories.append(
            pd.read_csv(folder/"history.csv")
        )

        checkpoints.append(
            torch.load(
                folder/"checkpoint.pt",
                map_location="cpu",
                weights_only=True
            )
        )

        print(f"PASS | auxiliary z = {value}")

    cols = [
        "loss_tot", "loss_pde",
        "loss_ic", "loss_bc",
        "g_c", "g_q", "Q"
    ]

    for h in histories[1:]:

        np.testing.assert_allclose(
            h[cols].to_numpy(),
            histories[0][cols].to_numpy(),
            rtol=1e-8,
            atol=1e-10
        )

    for state in checkpoints[1:]:

        assert state.keys() == checkpoints[0].keys()

        for key in state:

            torch.testing.assert_close(
                state[key],
                checkpoints[0][key],
                rtol=1e-8,
                atol=1e-10
            )

print("\nPASS: Auxiliary z does not affect optimization in the test.")
