import argparse
import shutil
import torch
import yaml

from pathlib import Path
from copy import deepcopy
from run_regimes import execute, completed

REGIMES = ["R1", "R2", "R3", "R4"]
SEEDS = [1924, 1925, 1926, 1973, 2025, 2024, 2012, 1958, 1962, 1997]

FAMILIES = {
    "mlp": ["mlp32", "mlp48"],
    "mapc": ["mapc_1l4n", "mapc_2l4n"],
    "qpinn": ["qpinn"]
}

MODELS = [m for models in FAMILIES.values() for m in models]

PARAMS = {
    "mlp32": 3297,
    "mlp48": 7249,
    "mapc_1l4n": 3396,
    "mapc_2l4n": 3416,
    "qpinn": 3393
}

OLD_CONFIG = Path("configs/loss_ablation_3seeds/W02")
OLD_RESULTS = Path("results/loss_ablation_3seeds/W02")

CONFIG_ROOT = Path("configs/benchmark_regimes_w02")
RESULT_ROOT = Path("results/benchmark_regimes_w02")


def prepare():
    for regime in REGIMES:
        base_mlp = yaml.safe_load((OLD_CONFIG / regime / "mlp.yaml").read_text())
        base_qpinn = yaml.safe_load((OLD_CONFIG / regime / "qpinn.yaml").read_text())
        base_mapc = yaml.safe_load(Path(f"configs/regimes/{regime}/mapc_matched.yaml").read_text())

        for model in MODELS:
            if model in ["mlp32", "mlp48"]:
                cfg = deepcopy(base_mlp)
                cfg["model"]["width"] = 32 if model == "mlp32" else 48

            elif model.startswith("mapc"):
                cfg = deepcopy(base_mapc)
                cfg["model"]["aux_depth"] = 1 if model == "mapc_1l4n" else 2
                cfg["model"]["aux_width"] = 4

            else:
                cfg = deepcopy(base_qpinn)

            cfg["training"].update(lambda_pde=1.0, lambda_ic=2.0, lambda_bc=2.0)
            cfg["seeds"] = SEEDS.copy()
            cfg["expected_params"] = PARAMS[model]
            cfg["output"] = str(RESULT_ROOT / regime / model)

            for key in ["problem", "training", "data"]:
                assert cfg[key] == base_mlp[key], f"Incompatible {key}: {regime}/{model}"

            path = CONFIG_ROOT / regime / f"{model}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))

            old_model = {"mlp32": "mlp", "qpinn": "qpinn"}.get(model)

            if old_model is None:
                continue

            for seed in SEEDS[:3]:
                source = OLD_RESULTS / regime / old_model / f"seed_{seed}"
                target = RESULT_ROOT / regime / model / f"seed_{seed}"

                if completed(target, cfg, seed):
                    continue

                assert completed(source, cfg, seed), f"Incompatible result: {source}"
                assert not target.exists(), f"Incomplete target: {target}"

                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(source, target)

                assert completed(target, cfg, seed)
                print(f"REUSED | {regime} | {model} | {seed}", flush=True)

    print("Configurations prepared.")


def get_tasks(family, slot):
    tasks = []

    for i, seed in enumerate(SEEDS):
        for j, regime in enumerate(REGIMES):
            for k, model in enumerate(FAMILIES[family]):
                if (i + j + k) % 2 != slot:
                    continue

                cfg = yaml.safe_load((CONFIG_ROOT / regime / f"{model}.yaml").read_text())
                tasks.append((regime, model, seed, cfg))

    return tasks


def is_done(task):
    regime, model, seed, cfg = task
    return completed(Path(cfg["output"]) / f"seed_{seed}", cfg, seed)


def status():
    total_done = 0

    for family in FAMILIES:
        for slot in [0, 1]:
            tasks = get_tasks(family, slot)
            done = sum(is_done(task) for task in tasks)
            total_done += done

            print(f"{family:<8} | Worker {slot} | Completed: {done}/{len(tasks)} | Pending: {len(tasks)-done}")

    print(f"\nCompleted: {total_done}/200")
    print(f"Remaining: {200-total_done}")
    print(f"Progress: {100*total_done/200:.2f}%")


def smoke():
    for model in ["mlp48", "mapc_1l4n", "mapc_2l4n"]:
        cfg = yaml.safe_load((CONFIG_ROOT / "R1" / f"{model}.yaml").read_text())

        cfg["training"].update(epochs=2, log_every=1)
        cfg["data"].update(n_f=64, n_ic=32, n_bc=32, eval_grid=30)
        cfg["output"] = f"results/smoke_regimes_w02/R1/{model}"

        execute("R1", model, SEEDS[0], cfg, smoke=False)

    print("All smoke tests completed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=list(FAMILIES))
    parser.add_argument("--slot", type=int, choices=[0, 1], default=0)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pending", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)

    if args.prepare:
        prepare()
        status()
        return

    if args.status:
        status()
        return

    if args.smoke:
        smoke()
        return

    if args.family is None:
        parser.error("--family is required")

    tasks = get_tasks(args.family, args.slot)
    pending = [task for task in tasks if not is_done(task)]

    if args.pending:
        print(len(pending))
        return

    print(f"{args.family} | Worker {args.slot} | Pending: {len(pending)}", flush=True)

    for i, (regime, model, seed, cfg) in enumerate(pending, 1):
        print(f"TASK {i}/{len(pending)} | {regime} | {model} | {seed}", flush=True)

        if not args.list:
            execute(regime, model, seed, cfg, smoke=False)


if __name__ == "__main__":
    main()
