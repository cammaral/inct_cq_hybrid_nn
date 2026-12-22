import numpy as np
import pandas as pd

from qiskit.quantum_info import Statevector

from common import ARCHS, SEEDS, OUT, reference
from inference import logical_circuit

records = []

for arch, (n, layers) in ARCHS.items():

    for seed in SEEDS:

        model, factor, U, Q0 = reference(arch, seed)

        theta = model.theta.detach().cpu().numpy().ravel()

        scales = (
            model.obs_scale.detach().cpu().numpy().ravel()
            [:model.degree]
        )

        words = list(model.words[:model.degree])
        degree = len(words)
        Q0 = float(Q0)

        # Ideal circuit probabilities

        qc = logical_circuit(n, layers)
        qc = qc.remove_final_measurements(inplace=False)

        bound = qc.assign_parameters({
            p: float(
                theta[int(p.name.split("[")[1].split("]")[0])]
            )
            for p in qc.parameters
        })

        p = Statevector.from_instruction(bound).probabilities()

        masks = [
            sum(1 << i for i, c in enumerate(w) if c == "X")
            for w in words
        ]

        signs = np.array([
            [(-1.)**((b & mask).bit_count()) for b in range(2**n)]
            for mask in masks
        ])

        # Observable expectations and covariance

        mu = signs @ p

        covariance = (
            (signs * p[None, :]) @ signs.T
            - np.outer(mu, mu)
        )

        v = scales * mu

        Q = np.cumprod(v).sum()

        np.testing.assert_allclose(
            Q, Q0, rtol=1e-6, atol=1e-8
        )

        # Analytical polynomial gradient

        grad = np.zeros(degree)

        for j in range(degree):
            for k in range(j, degree):

                grad[j] += scales[j] * np.prod([
                    v[i] for i in range(k+1) if i != j
                ])

        variance_coefficient = max(
            float(grad @ covariance @ grad), 0.
        )

        # Exact propagation to solution RMSE

        factor = np.asarray(factor, dtype=float)
        U = np.asarray(U, dtype=float)

        residual = factor * Q0 - U

        A = np.mean(factor**2)
        B = np.mean(factor * residual)
        C = np.mean(residual**2)

        baseline = np.sqrt(C)

        def required_shots(multiplier):

            # Conservative symmetric tolerance around Q0

            b = B/A

            d = (multiplier**2 - 1) * C/A

            tolerance = d / (
                np.sqrt(b*b + d) + abs(b)
            )

            # Approximate 95% probability under
            # the first-order Gaussian approximation

            return np.ceil(
                1.96**2 * variance_coefficient / tolerance**2
            )

        records.append({
            "arch": arch,
            "seed": seed,
            "Q_exact": Q0,
            "baseline_rmse": baseline,
            "gradient_norm": np.linalg.norm(grad),
            "variance_coefficient": variance_coefficient,
            "relative_sensitivity":
                np.sqrt(variance_coefficient)/abs(Q0),
            "shots_2x_rmse_95pct": required_shots(2),
            "shots_10x_rmse_95pct": required_shots(10),
            "predicted_rms_rmse_5M": np.sqrt(
                C + A * variance_coefficient / 5_000_000
            )
        })

        print(f"PASS | {arch} | seed={seed}", flush=True)

df = pd.DataFrame(records)

out = OUT / "analysis"
out.mkdir(parents=True, exist_ok=True)

df.to_csv(out / "sensitivity.csv", index=False)

print("\n===== INDIVIDUAL RESULTS =====")
print(df.to_string(index=False, float_format=lambda x: f"{x:.5e}"))

print("\n===== MEDIAN BY ARCHITECTURE =====")
print(
    df.groupby("arch").median(numeric_only=True).T
    .to_string(float_format=lambda x: f"{x:.5e}")
)

print("\n===== MAXIMUM REQUIRED SHOTS =====")
print(
    df.groupby("arch")[
        ["shots_2x_rmse_95pct", "shots_10x_rmse_95pct"]
    ].max()
)

