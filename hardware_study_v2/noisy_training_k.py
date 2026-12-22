import os
import argparse
import inspect
import json
import hashlib
import pickle
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from qiskit.quantum_info import Statevector
from qiskit_aer.noise import NoiseModel

from common import (
    OUT, ARCHS, IdealMAPC
)

from inference import (
    BUNDLE,
    compact_circuit,
    noisy_probabilities
)

import periodic

ARCH = "q8_l6"
PERIOD = int(os.environ["HW_PERIOD"])
SEED = 1924

BASE_CLASS = periodic.PeriodicMAPC

ENGINE = None


# ============================================================
# QUANTUM SIMULATOR WITH IBM CALIBRATION
# ============================================================

class QuantumEngine:

    def __init__(self, shots, mitigation, seed):

        self.shots = shots
        self.mitigation = mitigation

        self.rng = np.random.default_rng(
            np.random.SeedSequence([seed, 87291])
        )

        self.circuits = 0
        self.total_shots = 0

        payload = BUNDLE.read_bytes()
        bundle = pickle.loads(payload)

        self.snapshot = hashlib.sha256(payload).hexdigest()

        noise = NoiseModel.from_dict(bundle["noise"])

        self.n, self.layers = ARCHS[ARCH]

        (
            self.compact,
            self.sim,
            self.R,
            self.measure,
            self.merrors,
            self.physical
        ) = compact_circuit(
            bundle["circuits"][ARCH],
            noise,
            self.n
        )

        self.parameters = list(self.compact.parameters)

        # Validate parameter-shift applicability:
        # each trainable parameter must enter a single
        # rotation gate with coefficient +/- 1.

        for p in self.parameters:

            occurrences = []

            for inst in self.compact.data:

                for value in inst.operation.params:

                    if p in getattr(value, "parameters", set()):

                        coefficient = float(value.gradient(p))

                        occurrences.append((
                            inst.operation.name,
                            coefficient
                        ))

            assert len(occurrences) == 1, (
                p, occurrences
            )

            gate, coefficient = occurrences[0]

            assert gate in ["rx", "ry", "rz"]
            assert np.isclose(abs(coefficient), 1.)

        print(
            "Physical qubits:", self.physical,
            flush=True
        )

        print(
            "Snapshot:", self.snapshot,
            flush=True
        )

    def configure_observables(self, words):

        self.words = list(words)

        assert all(
            len(w) == self.n and set(w) <= {"I", "X"}
            for w in self.words
        )

        masks = [
            sum(
                1 << i
                for i, c in enumerate(w)
                if c == "X"
            )
            for w in self.words
        ]

        self.signs = np.asarray([
            [
                (-1.)**((b & mask).bit_count())
                for b in range(2**self.n)
            ]
            for mask in masks
        ])

        self.corrected = np.linalg.solve(
            self.R, self.signs.T
        ).T

    def bind(self, theta):

        theta = np.asarray(theta).ravel()

        return self.compact.assign_parameters({
            p: float(
                theta[int(p.name.split("[")[1].split("]")[0])]
            )
            for p in self.parameters
        })

    def ideal_prob(self, theta):

        return Statevector.from_instruction(
            self.bind(theta)
        ).probabilities(qargs=self.measure)

    def noisy_prob(self, theta):

        self.circuits += 1

        return noisy_probabilities(
            self.bind(theta),
            self.sim,
            self.R,
            self.measure,
            self.merrors
        )

    def observables(self, theta):

        p = self.noisy_prob(theta)

        if self.shots > 0:

            self.total_shots += self.shots

            p = self.rng.multinomial(
                self.shots, p
            ) / self.shots

        matrix = (
            self.corrected
            if self.mitigation == "rem"
            else self.signs
        )

        return p @ matrix.T


# ============================================================
# DIFFERENTIABLE NOISY QUANTUM EXPECTATIONS
# ============================================================

class NoisyObservables(torch.autograd.Function):

    @staticmethod
    def forward(ctx, theta, engine):

        values = engine.observables(
            theta.detach().cpu().numpy().ravel()
        )

        ctx.engine = engine
        ctx.save_for_backward(theta.detach())

        return theta.new_tensor(values)

    @staticmethod
    def backward(ctx, grad_output):

        theta, = ctx.saved_tensors

        values = theta.cpu().numpy().ravel()

        upstream = (
            grad_output.detach().cpu().numpy().ravel()
        )

        grad = np.zeros_like(values)

        for j in range(len(values)):

            plus = values.copy()
            minus = values.copy()

            plus[j] += np.pi / 2
            minus[j] -= np.pi / 2

            obs_plus = ctx.engine.observables(plus)
            obs_minus = ctx.engine.observables(minus)

            derivative = 0.5 * (
                obs_plus - obs_minus
            )

            grad[j] = upstream @ derivative

        return theta.new_tensor(
            grad.reshape(theta.shape)
        ), None


# ============================================================
# PERIODIC MODEL WITH NOISY QUANTUM UPDATES
# ============================================================

class NoisyPeriodicMAPC(BASE_CLASS):

    def __init__(self, cfg):

        assert float(cfg["lambda_inf"]) == 0.

        super().__init__(cfg)

        self.engine = ENGINE

        words = list(self.words)

        singles = [
            "I"*i + "X" + "I"*(self.engine.n-i-1)
            for i in range(self.engine.n)
        ]

        self.engine.configure_observables(
            words + singles
        )

        self.n_words = len(words)

        self.validate_layout()

        self.start_circuits = self.engine.circuits
        self.start_shots = self.engine.total_shots

        self.training_circuits = None
        self.training_shots = None

    def validate_layout(self):

        # Ideal evaluation is used only to verify
        # compatibility with the original implementation.

        with torch.no_grad():

            Q, o, raw, z = IdealMAPC.polynomial(self)

        theta = self.theta.detach().cpu().numpy().ravel()

        mu = self.engine.signs @ self.engine.ideal_prob(theta)

        d = self.degree

        scale = (
            self.obs_scale.detach().cpu().numpy().ravel()
            [:d]
        )

        self.q_shape = Q.shape
        self.o_shape = o.shape
        self.raw_shape = raw.shape
        self.z_shape = z.shape

        raw_expected = raw.detach().cpu().numpy().ravel()

        np.testing.assert_allclose(
            mu[:d],
            raw_expected,
            rtol=1e-6,
            atol=1e-8,
            err_msg="Raw observable mismatch"
        )

        scaled = mu[:d] * scale
        products = np.cumprod(scaled)

        np.testing.assert_allclose(
            products.sum(),
            Q.item(),
            rtol=1e-6,
            atol=1e-8,
            err_msg="Polynomial mismatch"
        )

        o_expected = o.detach().cpu().numpy().ravel()

        if np.allclose(
            o_expected, scaled,
            rtol=1e-6, atol=1e-8
        ):
            self.o_type = "scaled"

        elif np.allclose(
            o_expected, products,
            rtol=1e-6, atol=1e-8
        ):
            self.o_type = "products"

        elif np.allclose(
            o_expected, mu[:d],
            rtol=1e-6, atol=1e-8
        ):
            self.o_type = "raw"

        else:
            raise RuntimeError("Unknown observable layout")

        self.z_type = "not_measured"

        print(
            "PASS: Original polynomial layout validated",
            flush=True
        )

    def noisy_polynomial(self):

        mu = NoisyObservables.apply(
            self.theta,
            self.engine
        )

        d = self.degree

        raw = mu[:d]

        scale = self.obs_scale.reshape(-1)[:d]

        scaled = raw * scale
        products = torch.cumprod(scaled, dim=0)

        Q = products.sum()

        if self.o_type == "scaled":
            o = scaled
        elif self.o_type == "products":
            o = products
        else:
            o = raw

        # Unused auxiliary diagnostics.
        z = raw.new_zeros(self.z_shape)

        return (
            Q.reshape(self.q_shape),
            o.reshape(self.o_shape),
            raw.reshape(self.raw_shape),
            z.reshape(self.z_shape)
        )

    def polynomial(self):

        if self.evaluating:

            self.evaluation_forward_calls += 1

            return self.noisy_polynomial()

        if self.active:

            self.quantum_forward_calls += 1

            return self.noisy_polynomial()

        if self.cached is None:

            self.quantum_forward_calls += 1

            with torch.no_grad():

                self.cached = tuple(
                    v.detach()
                    for v in self.noisy_polynomial()
                )

        return self.cached

    def finish_training(self):

        self.training_circuits = (
            self.engine.circuits - self.start_circuits
        )

        self.training_shots = (
            self.engine.total_shots - self.start_shots
        )

        super().finish_training()

    def statistics(self):

        stats = super().statistics()

        stats.update({
            "shots_per_circuit": self.engine.shots,
            "mitigation": self.engine.mitigation,
            "snapshot": self.engine.snapshot,
            "training_circuit_evaluations":
                self.training_circuits,
            "total_training_shots":
                self.training_shots,
            "gradient_method": "parameter_shift",
            "auxiliary_z_not_measured": True,
            "lambda_inf": 0.0
        })

        return stats


# ============================================================
# INDEPENDENT POST-TRAINING INFERENCE
# ============================================================

def evaluate_final(model, folder, seed):

    with np.load(folder/"prediction.npz") as data:

        X = data["x"]
        T = data["t"]
        U = data["u_exact"].ravel()

    if X.size != U.size or T.size != U.size:

        X, T = np.meshgrid(X.ravel(), T.ravel())

    x = torch.as_tensor(
        X.reshape(-1, 1), dtype=torch.float64
    )

    t = torch.as_tensor(
        T.reshape(-1, 1), dtype=torch.float64
    )

    model.eval()

    with torch.no_grad():

        one = torch.ones(
            model.q_shape, dtype=torch.float64
        )

        factor = model(x, t, one).numpy().ravel()

    engine = model.engine

    theta = model.theta.detach().cpu().numpy().ravel()

    ideal = engine.ideal_prob(theta)
    noisy = engine.noisy_prob(theta)

    scale = (
        model.obs_scale.detach().cpu().numpy().ravel()
        [:model.degree]
    )

    d = model.degree

    # Independent random generator for evaluation.

    rng = np.random.default_rng(
        np.random.SeedSequence([seed, 69271])
    )

    rows = []

    tests = [("ideal", 0, ideal, engine.signs)]

    for method, matrix in [
        ("raw", engine.signs),
        ("rem", engine.corrected)
    ]:

        for shots in [0, 10000, 100000]:

            tests.append((
                method, shots, noisy, matrix
            ))

    for method, shots, p, matrix in tests:

        repetitions = 1 if shots == 0 else 100

        if shots == 0:

            probs = p[None, :]

        else:

            probs = rng.multinomial(
                shots, p, size=repetitions
            ) / shots

        raw = probs @ matrix[:d].T

        Q = np.cumprod(
            raw * scale, axis=1
        ).sum(axis=1)

        for repeat, q in enumerate(Q):

            pred = factor * q

            rmse = np.sqrt(
                np.mean((pred - U)**2)
            )

            rows.append({
                "method": method,
                "shots": shots,
                "repeat": repeat,
                "Q": q,
                "rmse": rmse,
                "relative_l2":
                    rmse / np.sqrt(np.mean(U**2))
            })

    df = pd.DataFrame(rows)

    df.to_csv(
        folder/"independent_inference.csv",
        index=False
    )

    print(
        df.groupby(["method", "shots"]).agg(
            rmse_median=("rmse", "median"),
            rmse_p90=("rmse", lambda x: x.quantile(.90)),
            relative_l2=("relative_l2", "median")
        ).to_string(),
        flush=True
    )


# ============================================================
# EXECUTION
# ============================================================

def main():

    global ENGINE

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode", choices=["smoke", "run"]
    )

    parser.add_argument(
        "--shots", type=int, required=True
    )

    parser.add_argument(
        "--mitigation",
        choices=["raw", "rem"],
        required=True
    )

    args = parser.parse_args()

    ENGINE = QuantumEngine(
        args.shots,
        args.mitigation,
        SEED
    )

    # Reuse the existing periodic trainer.
    # Original training files remain unchanged.

    periodic.PeriodicMAPC = NoisyPeriodicMAPC

    if args.mode == "smoke":

        with tempfile.TemporaryDirectory() as tmp:

            periodic.execute(
                ARCH,
                SEED,
                2,
                Path(tmp)/"smoke",
                epochs=2
            )

        print(
            "PASS: Noisy training smoke test",
            flush=True
        )

        return

    name = f"{args.mitigation}_{args.shots}"

    folder = (
        OUT/"noisy_training"/ARCH
        /f"K{PERIOD}"/name/f"seed_{SEED}"
    )

    if (folder/"complete.json").exists():

        print("SKIP:", folder)

        return

    if folder.exists():

        raise RuntimeError(
            f"Existing incomplete run: {folder}"
        )

    periodic.execute(
        ARCH,
        SEED,
        PERIOD,
        folder
    )

    model = NoisyPeriodicMAPC.last_instance

    assert model.quantum_updates == 15000 // PERIOD


    history_path = folder / "history.csv"

    history = pd.read_csv(
        history_path, float_precision="round_trip"
    )

    auxiliary_columns = [
        c for c in history.columns
        if (
            (c.startswith("z") and c[1:].isdigit())
            or c in ["coherence_proxy", "loss_inf"]
        )
    ]

    for c in auxiliary_columns:
        history[c] = np.nan

    history.to_csv(history_path, index=False)

    evaluate_final(
        model, folder, SEED
    )


    (folder/"complete.json").write_text(
        json.dumps({
            "status": "complete",
            "arch": ARCH,
            "seed": SEED,
            "K": PERIOD,
            **model.statistics()
        }, indent=2)
    )

    print("PASS: Full noisy training", flush=True)


if __name__ == "__main__":
    main()
