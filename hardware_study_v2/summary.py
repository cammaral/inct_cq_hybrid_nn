import json

import numpy as np
import pandas as pd

from common import OUT, ARCHS, SEEDS, reference_folder

SUMMARY = OUT/"summary"
SUMMARY.mkdir(parents=True, exist_ok=True)


def iqr(x):

    return x.quantile(.75)-x.quantile(.25)


# ============================================================
# PERIODIC TRAINING
# ============================================================

rows = []

for arch in ARCHS:

    for seed in SEEDS:

        m = json.loads(
            (reference_folder(arch, seed)/"metrics.json")
            .read_text()
        )

        rows.append({
            "arch": arch,
            "period": "K1",
            "seed": seed,
            "rmse": m["rmse"],
            "relative_l2": m["relative_l2"],
            "loss": m["final_loss_tot"],
            "quantum_updates": 15000,
            "quantum_forward_calls": 15000
        })


for file in sorted(
    (OUT/"periodic").glob("*/*/seed_*/periodic_stats.json")
):

    s = json.loads(file.read_text())

    m = json.loads(
        (file.parent/"metrics.json").read_text()
    )

    rows.append({
        "arch": s["arch"],
        "period": (
            "frozen"
            if s["quantum_period"] == 0
            else f'K{s["quantum_period"]}'
        ),
        "seed": s["seed"],
        "rmse": m["rmse"],
        "relative_l2": m["relative_l2"],
        "loss": m["final_loss_tot"],
        "quantum_updates": s["quantum_updates"],
        "quantum_forward_calls": s["quantum_forward_calls"]
    })

df = pd.DataFrame(rows)

baseline = df[
    df["period"] == "K1"
][["arch", "seed", "rmse"]].rename(
    columns={"rmse": "rmse_K1"}
)

df = df.merge(
    baseline, on=["arch", "seed"],
    validate="many_to_one"
)

df["rmse_ratio"] = df["rmse"]/df["rmse_K1"]

df["update_reduction_pct"] = (
    100*(1-df["quantum_updates"]/15000)
)

summary = df.groupby(
    ["arch", "period"], as_index=False
).agg(
    seeds=("seed", "nunique"),
    rmse_median=("rmse", "median"),
    rmse_mean=("rmse", "mean"),
    rmse_iqr=("rmse", iqr),
    relative_l2=("relative_l2", "median"),
    loss=("loss", "median"),
    paired_rmse_ratio=("rmse_ratio", "median"),
    quantum_updates=("quantum_updates", "median"),
    quantum_forward_calls=("quantum_forward_calls", "median"),
    update_reduction_pct=("update_reduction_pct", "median")
)

df.to_csv(SUMMARY/"periodic_raw.csv", index=False)

summary.to_csv(
    SUMMARY/"periodic_summary.csv", index=False
)

print("\n===== PERIODIC TRAINING =====\n")

print(summary.to_string(
    index=False, float_format=lambda x: f"{x:.6g}"
))


# ============================================================
# INFERENCE
# ============================================================

files = sorted(
    (OUT/"inference").glob("*/seed_*.csv")
)

if not files:

    print("\nNo completed inference results.")

    raise SystemExit(0)

df = pd.concat(
    [pd.read_csv(f) for f in files],
    ignore_index=True
)

assert df["snapshot"].nunique() == 1

df["relative_l2_pct"] = 100*df["relative_l2"]

df["polynomial_squared_error"] = (
    df["Q_signed_error_pct"]**2
)

keys = [
    "arch", "method", "fit",
    "order", "allocation", "shots"
]

seed_stats = df.groupby(
    keys+["seed"], as_index=False
).agg(
    repetitions=("repeat", "size"),
    rmse=("rmse", "median"),
    relative_l2_pct=("relative_l2_pct", "median"),
    polynomial_mse=("polynomial_squared_error", "mean"),
    fallback=("fallback", "mean")
)

summary = seed_stats.groupby(
    keys, as_index=False
).agg(
    seeds=("seed", "nunique"),
    rmse_median=("rmse", "median"),
    rmse_iqr=("rmse", iqr),
    relative_l2_pct=("relative_l2_pct", "median"),
    polynomial_mse=("polynomial_mse", "mean"),
    fallback_rate=("fallback", "mean")
)

summary["polynomial_rmse_pct"] = np.sqrt(
    summary["polynomial_mse"]
)

summary.to_csv(
    SUMMARY/"inference_summary.csv", index=False
)

seed_stats.to_csv(
    SUMMARY/"inference_seed_summary.csv", index=False
)

print("\n===== INFINITE SHOTS =====\n")

print(summary[
    summary["shots"] == 0
][[
    "arch", "method", "fit", "order",
    "seeds", "relative_l2_pct", "polynomial_rmse_pct"
]].to_string(index=False))

best = (
    summary[
        (summary["shots"] > 0)
        & (summary["seeds"] == 10)
    ]
    .sort_values("polynomial_mse")
    .groupby(["arch", "shots"], as_index=False)
    .head(1)
    .sort_values(["arch", "shots"])
)

best.to_csv(
    SUMMARY/"inference_best.csv", index=False
)

print("\n===== BEST FINITE-SHOT STRATEGIES =====\n")

print(best[[
    "arch", "shots", "method", "fit",
    "order", "allocation", "relative_l2_pct",
    "polynomial_rmse_pct", "fallback_rate"
]].to_string(index=False))

print("\nSaved:", SUMMARY)
