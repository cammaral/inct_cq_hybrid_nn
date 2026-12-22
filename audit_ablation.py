from pathlib import Path
from collections import defaultdict
import hashlib
import json
import re
import yaml
import numpy as np
import pandas as pd

ROOT = Path.cwd()
RESULTS = ROOT / "results"

SEEDS = {
    1924, 1925, 1926, 1973, 2025,
    2024, 2012, 1958, 1962, 1997
}

FAMILIES = [
    "benchmark",
    "benchmark_mlp_width",
    "benchmark_noinf",
    "benchmark_scale_inf",
    "benchmark_scale_noinf",
    "benchmark_qubits_layers",
    "benchmark_qubits_layers_d4_scale_w1",
    "benchmark_mapc_classical_grid",
    "benchmark_mapc_classical_d4_w1"
]

REFERENCES = {
    "mlp":
        RESULTS / "benchmark/mlp",

    "mapc_classical":
        RESULTS / "benchmark_mapc_classical_grid"
        / "l2_w4/mapc_classical/degree_3",

    "qpinn_mapc":
        RESULTS / "benchmark_qubits_layers"
        / "q8_l6/qpinn_mapc/degree_3"
}

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 300)


def load_config(folder):
    return yaml.safe_load(
        (folder / "config.yaml").read_text()
    )


def load_history(folder):
    return (
        pd.read_csv(folder / "history.csv")
        .sort_values("epoch")
        .reset_index(drop=True)
    )


def compare_dict(a, b):
    return {
        k: [a.get(k), b.get(k)]
        for k in sorted(set(a) | set(b))
        if a.get(k) != b.get(k)
    }


def model_config(cfg):

    m = dict(cfg["model"])

    if m["name"] == "mapc_classical":
        # Defaults to verify in the source code.
        m.setdefault("aux_depth", 1)
        m.setdefault("aux_width", 4)

    if m["name"] == "qpinn_mapc":

        m.setdefault("lambda_inf", 0.0)
        m.setdefault("trainable_obs_scale", False)

        # Remove identity padding only.
        m["observables"] = [
            s.rstrip("I")
            for s in m["observables"]
        ]

    return m


def training_config(cfg):

    t = dict(cfg["training"])

    for key in [
        "lambda_pde",
        "lambda_ic",
        "lambda_bc",
        "log_every"
    ]:
        t.pop(key, None)

    return t


def recover_weights(h, cfg):

    required = [
        "loss_pde", "loss_ic",
        "loss_bc", "loss_tot"
    ]

    if not all(c in h.columns for c in required):
        return "MISSING", np.nan

    X = h[
        ["loss_pde", "loss_ic", "loss_bc"]
    ].to_numpy(dtype=float)

    y = h["loss_tot"].to_numpy(dtype=float)

    lam = cfg["model"].get("lambda_inf", 0.0)

    if lam != 0:

        if "loss_inf" not in h.columns:
            return "REG_NOT_VERIFIED", np.nan

        y = y - lam * h["loss_inf"].to_numpy(
            dtype=float
        )

    if not np.isfinite(X).all():
        return "INVALID", np.nan

    if not np.isfinite(y).all():
        return "INVALID", np.nan

    scale = np.maximum(np.abs(y), 1e-15)

    A = X / scale[:, None]
    b = y / scale

    candidates = {
        "1,1,1": [1, 1, 1],
        "1,5,5": [1, 5, 5],
        "1,10,10": [1, 10, 10],
        "1,0.2,0.2": [1, 0.2, 0.2]
    }

    matches = []

    for label, w in candidates.items():

        error = np.max(
            np.abs(A @ np.asarray(w) - b)
        )

        if error < 1e-5:
            matches.append((label, error))

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        return "AMBIGUOUS", np.nan

    w, _, rank, _ = np.linalg.lstsq(
        A, b, rcond=None
    )

    error = np.max(np.abs(A @ w - b))

    if rank < 3 or error >= 1e-5:
        return "UNRESOLVED", error

    label = ",".join(f"{v:.6g}" for v in w)

    return label, error


def check_prediction(folder, reference, metrics):

    p = folder / "prediction.npz"
    r = reference / "prediction.npz"

    if not p.exists() or not r.exists():
        return False, False

    with np.load(p) as a, np.load(r) as b:

        keys = ["x", "t", "u_exact"]

        if not all(k in a and k in b for k in keys):
            return False, False

        same_grid = all(
            a[k].shape == b[k].shape
            and np.allclose(
                a[k], b[k],
                rtol=1e-7,
                atol=1e-10
            )
            for k in keys
        )

        if "u_pred" not in a:
            return same_grid, False

        exact = a["u_exact"].astype(float)
        pred = a["u_pred"].astype(float)

        if exact.shape != pred.shape:
            return same_grid, False

        rmse = np.sqrt(
            np.mean((exact - pred)**2)
        )

        valid_rmse = np.isclose(
            rmse,
            metrics["rmse"],
            rtol=1e-4,
            atol=1e-10
        )

    return bool(same_grid), bool(valid_rmse)


def check_epochs(h, cfg):

    epochs = cfg["training"]["epochs"]
    ep = h["epoch"].to_numpy()

    return (
        len(ep) == epochs
        and (
            np.array_equal(
                ep, np.arange(1, epochs + 1)
            )
            or np.array_equal(
                ep, np.arange(epochs)
            )
        )
    )


def check_scheduler(h, ref):

    if "lr" not in h or "lr" not in ref:
        return False

    if len(h) != len(ref):
        return False

    return bool(
        np.allclose(
            h["lr"].to_numpy(),
            ref["lr"].to_numpy(),
            rtol=1e-7,
            atol=1e-12
        )
    )


def classify_ablation(model, diff):

    changed = set(diff)

    if not changed:
        return "DEFAULT_OR_EQUIVALENT"

    if model == "mlp":

        if changed <= {"depth", "width"}:
            return "MLP_SIZE"

    if model == "mapc_classical":

        if changed <= {"aux_depth", "aux_width"}:
            return "CLASSICAL_AUX_SIZE"

        if changed == {"degree"}:
            return "POLYNOMIAL_DEGREE"

    if model == "qpinn_mapc":

        if changed <= {"n_qubits", "n_layers"}:
            return "QUANTUM_SIZE"

        if changed == {"degree"}:
            return "POLYNOMIAL_DEGREE"

        if changed == {"lambda_inf"}:
            return "REGULARIZATION"

        if changed == {"trainable_obs_scale"}:
            return "TRAINABLE_SCALE"

    return "MULTIPLE_OR_OTHER_CHANGES"


def get_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


print("\n===== ARTICLE REFERENCES =====")

for name, root in REFERENCES.items():

    cfg = load_config(root / "seed_1924")

    print(f"\n{name}: {root}")

    print(
        yaml.safe_dump(
            cfg, sort_keys=False
        )
    )


reference_cache = {}

for model, root in REFERENCES.items():

    for seed in SEEDS:

        folder = root / f"seed_{seed}"

        reference_cache[(model, seed)] = (
            load_config(folder),
            load_history(folder)
        )


records = []
errors = []
fingerprints = defaultdict(list)

for family in FAMILIES:

    print(f"\nAuditing {family}...", flush=True)

    for p in sorted(
        (RESULTS / family).rglob("metrics.json")
    ):

        folder = p.parent

        if "_incomplete" in p.parts:
            continue

        if not re.fullmatch(
            r"seed_\d+", folder.name
        ):
            continue

        seed = int(folder.name.split("_")[-1])

        if seed not in SEEDS:
            errors.append({
                "folder": str(folder),
                "error": f"Unexpected seed: {seed}"
            })
            continue

        try:

            cfg = load_config(folder)
            metrics = json.loads(p.read_text())
            h = load_history(folder)

            model = cfg["model"]["name"]

            ref, ref_h = reference_cache[
                (model, seed)
            ]

            common_cfg, common_h = reference_cache[
                ("qpinn_mapc", seed)
            ]

            common_folder = (
                REFERENCES["qpinn_mapc"]
                / folder.name
            )

            weights, weight_error = (
                recover_weights(h, cfg)
            )

            ref_weights, _ = recover_weights(
                common_h, common_cfg
            )

            protocol_diff = {}

            for section in ["problem", "data"]:

                diff = compare_dict(
                    common_cfg[section],
                    cfg[section]
                )

                if diff:
                    protocol_diff[section] = diff

            diff = compare_dict(
                training_config(common_cfg),
                training_config(cfg)
            )

            if diff:
                protocol_diff["training"] = diff

            architecture_diff = compare_dict(
                model_config(ref),
                model_config(cfg)
            )

            same_grid, valid_rmse = (
                check_prediction(
                    folder,
                    common_folder,
                    metrics
                )
            )

            complete = check_epochs(h, cfg)

            same_scheduler = check_scheduler(
                h, common_h
            )

            valid_weights = (
                weights == ref_weights
                and weights not in {
                    "UNRESOLVED",
                    "INVALID",
                    "MISSING",
                    "AMBIGUOUS",
                    "REG_NOT_VERIFIED"
                }
            )

            metric_seed_ok = (
                metrics.get("seed") == seed
            )

            finite_history = bool(
                np.isfinite(
                    h.select_dtypes(
                        include=[np.number]
                    ).to_numpy()
                ).all()
            )

            comparable = (
                not protocol_diff
                and valid_weights
                and same_grid
                and valid_rmse
                and complete
                and same_scheduler
                and metric_seed_ok
                and finite_history
            )

            history_hash = get_hash(
                folder / "history.csv"
            )

            fingerprints[
                (seed, history_hash)
            ].append(
                str(folder.relative_to(RESULTS))
            )

            records.append({
                "family": family,

                "configuration": str(
                    folder.parent.relative_to(
                        RESULTS / family
                    )
                ),

                "model": model,
                "seed": seed,
                "params": metrics["params"],
                "rmse": metrics["rmse"],

                "degree": cfg["model"].get(
                    "degree"
                ),

                "qubits": cfg["model"].get(
                    "n_qubits"
                ),

                "layers": cfg["model"].get(
                    "n_layers"
                ),

                "aux_depth": model_config(cfg).get(
                    "aux_depth"
                ),

                "aux_width": model_config(cfg).get(
                    "aux_width"
                ),

                "weights": weights,
                "reference_weights": ref_weights,
                "weight_error": weight_error,

                "same_eval_grid": same_grid,
                "valid_rmse": valid_rmse,
                "complete": complete,
                "same_scheduler": same_scheduler,
                "metric_seed_ok": metric_seed_ok,
                "finite_history": finite_history,

                "same_base_protocol": comparable,

                "protocol_diff": json.dumps(
                    protocol_diff, sort_keys=True
                ),

                "architecture_diff": json.dumps(
                    architecture_diff, sort_keys=True
                ),

                "ablation_type": classify_ablation(
                    model, architecture_diff
                ),

                "regularization": cfg["model"].get(
                    "lambda_inf", 0.0
                ),

                "trainable_scale": cfg["model"].get(
                    "trainable_obs_scale", False
                ),

                "folder": str(folder)
            })

        except Exception as e:

            errors.append({
                "folder": str(folder),
                "error": str(e)
            })


df = pd.DataFrame(records)

assert not df.empty, "No valid records found."


def unique_values(x):
    return " | ".join(
        sorted(set(map(str, x)))
    )


summary = (
    df.groupby(["family", "configuration"])
    .agg(
        runs=("seed", "size"),
        seeds=("seed", "nunique"),

        seed_set_ok=(
            "seed", lambda x: set(x) == SEEDS
        ),

        params=("params", "median"),

        weights=("weights", unique_values),

        reference_weights=(
            "reference_weights", unique_values
        ),

        max_weight_error=("weight_error", "max"),

        same_eval_grid=("same_eval_grid", "all"),
        valid_rmse=("valid_rmse", "all"),
        complete=("complete", "all"),
        same_scheduler=("same_scheduler", "all"),
        metric_seed_ok=("metric_seed_ok", "all"),
        finite_history=("finite_history", "all"),

        same_base_protocol=(
            "same_base_protocol", "all"
        ),

        protocol_diff=(
            "protocol_diff", unique_values
        ),

        architecture_diff=(
            "architecture_diff", unique_values
        ),

        ablation_type=(
            "ablation_type", unique_values
        ),

        regularization=("regularization", "first"),
        trainable_scale=("trainable_scale", "first"),

        rmse_median=("rmse", "median"),
        rmse_mean=("rmse", "mean"),
        rmse_std=("rmse", "std"),

        rmse_iqr=(
            "rmse",
            lambda x: x.quantile(.75) - x.quantile(.25)
        )
    )
    .reset_index()
)

summary["same_base_protocol"] &= (
    summary["seed_set_ok"]
    & (summary["runs"] == 10)
)

summary["RMSE_x1e5"] = (
    summary["rmse_median"] * 1e5
)

summary["direct_ablation"] = (
    summary["same_base_protocol"]
    & (
        summary["ablation_type"]
        != "MULTIPLE_OR_OTHER_CHANGES"
    )
)


print("\n===== INVENTORY =====")

print("Total runs:", len(df))
print("Configurations:", len(summary))
print("Errors:", len(errors))

print(
    df.groupby("family")
    .size()
    .to_string()
)


print("\n===== PROTOCOL VALIDATION =====")

print(summary[[
    "family",
    "configuration",
    "runs",
    "seed_set_ok",
    "weights",
    "reference_weights",
    "same_eval_grid",
    "valid_rmse",
    "complete",
    "same_scheduler",
    "finite_history",
    "same_base_protocol"
]].to_string(index=False))


print("\n===== EFFECTIVE LOSS WEIGHTS =====")

print(
    df.groupby(["family", "weights"])
    .agg(
        runs=("seed", "size"),
        max_error=("weight_error", "max")
    )
    .to_string()
)


print("\n===== ARCHITECTURAL DIFFERENCES =====")

for _, row in summary.iterrows():

    print(
        f"\n{row['family']}/"
        f"{row['configuration']}"
    )

    print("Protocol:", row["protocol_diff"])
    print("Architecture:", row["architecture_diff"])
    print("Ablation:", row["ablation_type"])
    print("Comparable:", row["same_base_protocol"])
    print("RMSE x1e5:", row["RMSE_x1e5"])


print("\n===== IDENTICAL TRAINING HISTORIES =====")

duplicates = [
    paths
    for paths in fingerprints.values()
    if len(paths) > 1
]

for paths in duplicates:
    print(" | ".join(paths))

print("Duplicate groups:", len(duplicates))


print("\n===== DIRECT ABLATIONS =====")

print(
    summary.loc[
        summary["direct_ablation"],
        [
            "family",
            "configuration",
            "ablation_type",
            "params",
            "weights",
            "RMSE_x1e5",
            "architecture_diff"
        ]
    ].to_string(index=False)
)


print("\n===== MULTIPLE CHANGES OR INCOMPATIBLE =====")

print(
    summary.loc[
        ~summary["direct_ablation"],
        [
            "family",
            "configuration",
            "ablation_type",
            "same_base_protocol",
            "protocol_diff",
            "architecture_diff"
        ]
    ].to_string(index=False)
)


print("\n===== LOCAL POLYNOMIAL DEGREE STUDY =====")

# Same 4Q/12L architecture, with no scale
# and no additional regularization.

local_degree = df[
    df["family"] == "benchmark_noinf"
]

print(
    local_degree.groupby("degree")
    .agg(
        seeds=("seed", "nunique"),
        compatible=("same_base_protocol", "all"),
        weights=("weights", unique_values),
        rmse_median=("rmse", "median")
    ).to_string()
)


print("\n===== ERRORS =====")

for e in errors:
    print(e)


df.to_csv(
    "audit_ablation_runs.csv",
    index=False
)

summary.to_csv(
    "audit_ablation_summary.csv",
    index=False
)

print("\nAUDIT COMPLETED")

