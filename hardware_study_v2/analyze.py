from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("results/hardware_study_v2")
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

# ============================================================
# 1. PERIODIC TRAINING
# ============================================================

records = []

for p in sorted(ROOT.glob("periodic/*/*/seed_*/metrics.json")):

    stats_file = p.parent / "periodic_stats.json"
    history_file = p.parent / "history.csv"

    if not stats_file.exists() or not history_file.exists():
        continue

    m = json.loads(p.read_text())
    s = json.loads(stats_file.read_text())

    if s["epochs"] != 15000:
        continue

    if len(pd.read_csv(history_file, usecols=["epoch"])) != 15000:
        continue

    records.append({
        "arch": s["arch"],
        "seed": s["seed"],
        "K": s["quantum_period"],
        "rmse": m["rmse"],
        "relative_l2": m["relative_l2"],
        "updates": s["quantum_updates"],
        "forward_calls": s["quantum_forward_calls"],
        "theta_displacement": s["theta_displacement"]
    })

df = pd.DataFrame(records)

assert not df.empty, "No periodic results"

# Original benchmark with matched seeds

for arch in sorted(df["arch"].unique()):

    baseline = (
        Path("results/benchmark_qubits_layers")
        / arch / "qpinn_mapc" / "degree_3"
    )

    seeds = sorted(df.loc[df.arch == arch, "seed"].unique())

    for seed in seeds:

        p = baseline / f"seed_{seed}" / "metrics.json"

        if not p.exists():
            print("Missing baseline:", p)
            continue

        m = json.loads(p.read_text())

        records.append({
            "arch": arch,
            "seed": seed,
            "K": 1,
            "rmse": m["rmse"],
            "relative_l2": m["relative_l2"],
            "updates": np.nan,
            "forward_calls": np.nan,
            "theta_displacement": np.nan
        })

df = pd.DataFrame(records)

df.to_csv(OUT / "periodic_individual.csv", index=False)

summary = df.groupby(["arch", "K"]).agg(
    seeds=("seed", "nunique"),
    rmse_median=("rmse", "median"),
    rmse_mean=("rmse", "mean"),
    rmse_min=("rmse", "min"),
    rmse_max=("rmse", "max"),
    relative_l2=("relative_l2", "median"),
    updates=("updates", "median"),
    forward_calls=("forward_calls", "median"),
    theta_displacement=("theta_displacement", "median")
).reset_index()

summary.to_csv(OUT / "periodic_summary.csv", index=False)

print("\n===== PERIODIC TRAINING =====")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.5e}"))

print("\n===== MEDIAN RMSE (x10^-5) =====")

print(
    (summary.pivot(index="K", columns="arch", values="rmse_median")
     * 1e5).round(4)
)

for arch in sorted(df.arch.unique()):

    print(f"\n===== PAIRED SEEDS: {arch} =====")

    print(
        (df[df.arch == arch]
         .pivot(index="seed", columns="K", values="rmse")
         * 1e5).round(4)
    )

# ============================================================
# 2. INFERENCE
# ============================================================

files = sorted(ROOT.glob("inference/*/seed_*.csv"))

assert files, "No inference results"

inf = pd.concat(
    [pd.read_csv(p) for p in files],
    ignore_index=True
)

print("\n===== INFERENCE COMPLETENESS =====")

print(
    inf.groupby("arch").agg(
        seeds=("seed", "nunique"),
        rows=("seed", "size"),
        snapshots=("snapshot", "nunique")
    )
)

print("\n===== AVAILABLE METHODS =====")
print(inf["method"].value_counts())

print("\n===== AVAILABLE SHOTS =====")
print(sorted(inf.shots.unique()))

# Relative degradation compared with ideal inference

ideal = (
    inf[(inf.method == "Ideal") & (inf.shots == 0)]
    .groupby(["arch", "seed"])["rmse"]
    .median()
    .rename("rmse_ideal")
    .reset_index()
)

inf = inf.merge(ideal, on=["arch", "seed"], how="left")

inf["rmse_ratio"] = inf.rmse / inf.rmse_ideal
inf["Q_abs_error_pct"] = inf.Q_signed_error_pct.abs()

inf["fallback"] = (
    inf["fallback"].astype(str).str.lower()
    .isin(["true", "1"])
    .astype(float)
)

keys = [
    "arch", "shots", "method",
    "fit", "order", "allocation"
]

# Aggregate repetitions within each seed first

seed_summary = (
    inf.groupby(keys + ["seed"], dropna=False)
    .agg(
        repetitions=("repeat", "nunique"),
        rmse=("rmse", "median"),
        rmse_p90=("rmse", lambda x: x.quantile(.90)),
        rmse_ratio=("rmse_ratio", "median"),
        relative_l2=("relative_l2", "median"),
        Q_error=("Q_abs_error_pct", "median"),
        fallback_rate=("fallback", "mean")
    )
    .reset_index()
)

seed_summary.to_csv(
    OUT / "inference_seed_summary.csv", index=False
)

# Aggregate independent trained models

result = (
    seed_summary.groupby(keys, dropna=False)
    .agg(
        seeds=("seed", "nunique"),
        repetitions=("repetitions", "min"),
        rmse_median=("rmse", "median"),
        rmse_iqr=("rmse", lambda x: x.quantile(.75)-x.quantile(.25)),
        rmse_p90=("rmse_p90", "median"),
        rmse_ratio=("rmse_ratio", "median"),
        relative_l2=("relative_l2", "median"),
        Q_error_pct=("Q_error", "median"),
        fallback_rate=("fallback_rate", "mean")
    )
    .reset_index()
)

result.to_csv(OUT / "inference_summary.csv", index=False)

# Best observed variant for each method and shot count
# Exploratory comparison, not independent validation

complete = result[result.seeds == 10].copy()

best = (
    complete.sort_values("rmse_median")
    .groupby(["arch", "shots", "method"], dropna=False)
    .head(1)
    .sort_values(["arch", "shots", "rmse_median"])
)

best.to_csv(OUT / "inference_best_by_method.csv", index=False)

print("\n===== BEST OBSERVED VARIANT BY METHOD AND SHOTS =====")

cols = [
    "arch", "shots", "method", "fit", "order",
    "allocation", "rmse_median", "rmse_ratio",
    "Q_error_pct", "fallback_rate"
]

print(
    best[cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.5e}"
    )
)

print("\nResults saved to:", OUT)
print("Analysis completed.")

