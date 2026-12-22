import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"regime_study"))

import numpy as np
import torch
import yaml

from run_shots import IdealMAPC, trainer

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

DEVICE = torch.device("cpu")
OUT = ROOT/"results/hardware_study_v2"
BASE = ROOT/"results/benchmark_qubits_layers"

ARCHS = {
    "q4_l1": (4, 1),
    "q8_l6": (8, 6)
}

SEEDS = [
    1924, 1925, 1926, 1973, 2025,
    2024, 2012, 1958, 1962, 1997
]

SHOTS = [
    100, 500, 1000, 5000, 10000,
    50000, 150000, 200000,
    500000, 1000000, 5000000
]

PERIODS = [0, 10, 50, 100, 250, 500]


def reference_folder(arch, seed):
    return (
        BASE/arch/"qpinn_mapc"/"degree_3"
        /f"seed_{seed}"
    )


def config(arch, seed):

    folder = reference_folder(arch, seed)

    cfg = yaml.safe_load(
        (folder/"config.yaml").read_text()
    )

    p, d, m, tr = (
        cfg[k] for k in
        ("problem", "data", "model", "training")
    )

    q, l = ARCHS[arch]

    assert (p["nu"], p["a"], p["b"]) == (
        0.05, 0.9, 1.0
    )

    assert (
        m["depth"],
        m["width"],
        m["n_qubits"],
        m["n_layers"],
        m["degree"]
    ) == (4, 32, q, l, 3)

    assert m["name"] == "qpinn_mapc"
    assert not m["trainable_obs_scale"]
    assert m["lambda_inf"] == 0

    assert tr["epochs"] == 15000
    assert tr["lr_init"] == .005
    assert tr["lr_min"] == 1e-5

    p["bounds"] = [[0., 1.], [0., 1.]]
    p["regime"] = "R1"

    for lower, upper, expected in [
        ("n_f", "N_f", 1000),
        ("n_ic", "N_ic", 100),
        ("n_bc", "N_bc", 100)
    ]:
        assert d.get(lower, d.get(upper)) == expected
        d[lower] = expected
        d[upper] = expected

    assert d["eval_grid"] == 250

    for k in ["lambda_pde", "lambda_ic", "lambda_bc"]:
        assert tr.get(k, 1.) == 1.
        tr[k] = 1.

    tr["device"] = "cpu"

    cfg["expected_params"] = 3297 + 2*q*l
    cfg["seeds"] = [seed]

    return cfg


def reference(arch, seed):

    folder = reference_folder(arch, seed)
    cfg = config(arch, seed)

    model = IdealMAPC(cfg["model"]).to(DEVICE)

    model.classical.set_bounds(
        cfg["problem"]["bounds"]
    )

    model.load_state_dict(
        torch.load(
            folder/"checkpoint.pt",
            map_location=DEVICE,
            weights_only=True
        ),
        strict=True
    )

    model.eval()

    assert sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    ) == cfg["expected_params"]

    with np.load(folder/"prediction.npz") as data:

        X = data["x"]
        T = data["t"]

        U = data["u_exact"].ravel()
        saved = data["u_pred"].ravel()

    if X.size != U.size or T.size != U.size:
        X, T = np.meshgrid(X.ravel(), T.ravel())

    x = torch.as_tensor(
        X.reshape(-1, 1), dtype=torch.float64
    )

    t = torch.as_tensor(
        T.reshape(-1, 1), dtype=torch.float64
    )

    with torch.no_grad():

        Q, o, raw, z = model.polynomial()

        factor = model(
            x, t, torch.ones_like(Q)
        ).numpy().ravel()

        pred = model(x, t, Q).numpy().ravel()

    np.testing.assert_allclose(
        factor*Q.item(), pred,
        rtol=1e-9, atol=1e-10
    )

    np.testing.assert_allclose(
        pred, saved,
        rtol=1e-6, atol=1e-9
    )

    metrics = json.loads(
        (folder/"metrics.json").read_text()
    )

    np.testing.assert_allclose(
        np.sqrt(np.mean((pred-U)**2)),
        metrics["rmse"],
        rtol=1e-5, atol=1e-10
    )

    assert abs(Q.item()) > 1e-12

    return model, factor, U, Q.item()


if __name__ == "__main__":

    for arch in ARCHS:
        for seed in SEEDS:

            _, _, _, Q = reference(arch, seed)

            print(
                f"PASS | {arch} | seed={seed} | Q={Q:.8f}",
                flush=True
            )

    print("PASS: All 20 checkpoints validated.")
