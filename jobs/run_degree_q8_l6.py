import argparse
import copy
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

REFERENCE = (
    ROOT / "results/benchmark_qubits_layers"
    / "q8_l6/qpinn_mapc/degree_3"
)

OUTPUT = ROOT / "results/benchmark_degree_q8_l6"
CONFIGS = ROOT / "configs/degree_q8_l6"

SEEDS = [
    1924, 1925, 1926, 1973, 2025,
    2024, 2012, 1958, 1962, 1997
]

DEGREES = [2, 4]


def read_yaml(path):
    return yaml.safe_load(path.read_text())


def reference_config(seed):

    cfg = read_yaml(
        REFERENCE / f"seed_{seed}" / "config.yaml"
    )

    m = cfg["model"]
    t = cfg["training"]
    d = cfg["data"]

    assert m["name"] == "qpinn_mapc"
    assert m["depth"] == 4
    assert m["width"] == 32
    assert m["n_qubits"] == 8
    assert m["n_layers"] == 6
    assert m["degree"] == 3
    assert m["trainable_obs_scale"] is False
    assert m["lambda_inf"] == 0.0

    assert t["device"] == "cpu"
    assert t["epochs"] == 15000
    assert t["lr_init"] == 0.005
    assert t["lr_min"] == 1e-5

    assert d["N_f"] == 1000
    assert d["N_ic"] == 100
    assert d["N_bc"] == 100

    assert len(m["observables"]) >= 4

    return cfg


def create_config(degree, seed, smoke=False):

    ref = reference_config(seed)
    cfg = copy.deepcopy(ref)

    # Unica alteracao arquitetural.
    cfg["model"]["degree"] = degree

    cfg["seeds"] = [seed]

    if smoke:
        cfg["output"] = str(
            ROOT / "results/smoke_degree_q8_l6"
        )
        cfg["training"]["epochs"] = 2
    else:
        cfg["output"] = str(OUTPUT)

    assert cfg["problem"] == ref["problem"]
    assert cfg["data"] == ref["data"]

    changes = {
        key
        for key in ref["model"]
        if cfg["model"][key] != ref["model"][key]
    }

    assert changes == {"degree"}

    if not smoke:
        assert cfg["training"] == ref["training"]

    name = f"d{degree}_seed_{seed}"

    if smoke:
        name += "_smoke"

    path = CONFIGS / f"{name}.yaml"

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    path.write_text(
        yaml.safe_dump(cfg, sort_keys=False)
    )

    return path, cfg


def result_folder(cfg, seed):

    return (
        Path(cfg["output"])
        / "qpinn_mapc"
        / f"degree_{cfg['model']['degree']}"
        / f"seed_{seed}"
    )


def completed(folder, cfg, seed):

    required = [
        "config.yaml",
        "metrics.json",
        "history.csv",
        "prediction.npz"
    ]

    if not all(
        (folder / name).is_file()
        for name in required
    ):
        return False

    try:

        saved = read_yaml(folder / "config.yaml")

        for section in [
            "model", "problem", "data", "training"
        ]:
            if saved[section] != cfg[section]:
                return False

        metrics = json.loads(
            (folder / "metrics.json").read_text()
        )

        with (folder / "history.csv").open() as f:
            history = list(csv.DictReader(f))

        epochs = cfg["training"]["epochs"]

        if len(history) != epochs:
            return False

        if int(float(history[-1]["epoch"])) != epochs:
            return False

        if metrics["seed"] != seed:
            return False

        ref_metrics = json.loads(
            (
                REFERENCE / f"seed_{seed}"
                / "metrics.json"
            ).read_text()
        )

        if metrics["params"] != ref_metrics["params"]:
            return False

        return math.isfinite(metrics["rmse"])

    except Exception:
        return False


def archive_incomplete(folder):

    if not folder.exists():
        return

    destination = (
        folder.parent / "_incomplete"
        / (
            folder.name + "_"
            + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
    )

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    shutil.move(str(folder), str(destination))

    print(
        f"Archived incomplete run: {destination}",
        flush=True
    )


def runner_options():

    help_text = subprocess.check_output(
        [
            sys.executable,
            str(ROOT / "run.py"),
            "--help"
        ],
        text=True,
        cwd=ROOT
    )

    options = set(
        re.findall(r"--[\w-]+", help_text)
    )

    if "--config" not in options:
        raise RuntimeError(
            "Interface de run.py nao reconhecida:\n"
            + help_text
        )

    return options


def execute(degree, seed, options, smoke=False):

    path, cfg = create_config(
        degree, seed, smoke
    )

    folder = result_folder(cfg, seed)

    if completed(folder, cfg, seed):

        print(
            f"SKIP | degree={degree} | seed={seed}",
            flush=True
        )
        return

    archive_incomplete(folder)

    command = [
        sys.executable,
        "-u",
        str(ROOT / "run.py"),
        "--config",
        str(path)
    ]

    if "--seed" in options:
        command.extend(["--seed", str(seed)])

    if "--degree" in options:
        command.extend(["--degree", str(degree)])

    print("\n" + "=" * 70, flush=True)

    print(
        f"START | degree={degree} | seed={seed}"
        f" | smoke={smoke}",
        flush=True
    )

    print(" ".join(command), flush=True)

    subprocess.run(
        command,
        cwd=ROOT,
        check=True
    )

    if not completed(folder, cfg, seed):
        raise RuntimeError(
            f"Invalid or incomplete result: {folder}"
        )

    metrics = json.loads(
        (folder / "metrics.json").read_text()
    )

    print(
        f"DONE | degree={degree} | seed={seed}"
        f" | RMSE={metrics['rmse']:.8e}"
        f" | params={metrics['params']}",
        flush=True
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--degree", type=int, choices=DEGREES
    )

    parser.add_argument(
        "--prepare", action="store_true"
    )

    args = parser.parse_args()

    options = runner_options()

    if args.prepare:

        for degree in DEGREES:
            for seed in SEEDS:
                create_config(degree, seed)

        print("\n20 configurations validated.")

        for degree in DEGREES:

            path, cfg = create_config(
                degree, SEEDS[0]
            )

            print(f"\n===== DEGREE {degree} =====")
            print(yaml.safe_dump(cfg, sort_keys=False))

        return

    if args.degree is None:
        parser.error("--degree is required")

    # Smoke test isolado no no de computacao.
    execute(
        args.degree,
        SEEDS[0],
        options,
        smoke=True
    )

    print("\nSMOKE TEST PASSED", flush=True)

    for seed in SEEDS:

        execute(
            args.degree,
            seed,
            options
        )

    print(
        f"\nDEGREE {args.degree} COMPLETED",
        flush=True
    )


if __name__ == "__main__":
    main()

