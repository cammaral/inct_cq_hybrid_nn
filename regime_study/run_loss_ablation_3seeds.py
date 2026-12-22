import argparse
from copy import deepcopy
from pathlib import Path
import shutil

import torch
import yaml

from run_regimes import execute, completed
from generate_loss_ablation import (
    REGIMES,
    MODELS,
    SEEDS,
    WEIGHTS,
    CONFIG_ROOT,
)

N_WORKERS = 2


def build_tasks():

    tasks = []

    for seed in SEEDS:

        for weight_id in WEIGHTS:

            for regime in REGIMES:

                for model in MODELS:

                    path = (
                        CONFIG_ROOT
                        / weight_id
                        / regime
                        / f"{model}.yaml"
                    )

                    cfg = yaml.safe_load(path.read_text())

                    tasks.append(
                        (weight_id, regime, model, seed, cfg)
                    )

    return tasks


def destination(task):

    weight_id, regime, model, seed, cfg = task

    return Path(cfg["output"]) / f"seed_{seed}"


def previous_result(task):

    weight_id, regime, model, seed, cfg = task

    if weight_id == "W01":

        return Path(
            f"results/benchmark_loss_weights/"
            f"w1/{regime}/{model}/seed_{seed}"
        )

    if weight_id == "W03":

        return Path(
            f"results/benchmark_regimes/"
            f"{regime}/{model}/seed_{seed}"
        )

    return None


def reuse_results(tasks):

    reused = 0
    already = 0

    for task in tasks:

        weight_id, regime, model, seed, cfg = task

        target = destination(task)

        if completed(target, cfg, seed):

            already += 1
            continue

        source = previous_result(task)

        if source is None:
            continue

        if not completed(source, cfg, seed):
            continue

        if target.exists():
            continue

        target.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copytree(source, target)

        if not completed(target, cfg, seed):

            raise RuntimeError(
                f"Invalid copied result: {target}"
            )

        reused += 1

        print(
            f"REUSED | {weight_id} | {regime} | "
            f"{model} | seed={seed}",
            flush=True
        )

    print(f"Previously complete: {already}")
    print(f"Results copied: {reused}")


def status(tasks):

    done = sum(
        completed(destination(task), task[4], task[3])
        for task in tasks
    )

    print("\n===== GENERAL STATUS =====")
    print(f"Total:     {len(tasks)}")
    print(f"Completed: {done}")
    print(f"Remaining: {len(tasks) - done}")
    print(f"Progress:  {100 * done / len(tasks):.2f}%")

    print("\n===== STATUS BY WEIGHT AND REGIME =====")

    print(
        f"{'Weight':<8}"
        f"{'PDE':>5}{'IC':>5}{'BC':>5}"
        + "".join(f"{r:>8}" for r in REGIMES)
        + f"{'Total':>9}"
    )

    for weight_id, weights in WEIGHTS.items():

        counts = []

        for regime in REGIMES:

            group = [
                task for task in tasks
                if task[0] == weight_id
                and task[1] == regime
            ]

            n = sum(
                completed(
                    destination(task),
                    task[4],
                    task[3]
                )
                for task in group
            )

            counts.append(n)

        pde, ic, bc = weights

        print(
            f"{weight_id:<8}"
            f"{pde:>5}{ic:>5}{bc:>5}"
            + "".join(
                f'{str(n) + "/6":>8}'
                for n in counts
            )
            + f'{str(sum(counts)) + "/24":>9}'
        )


def smoke_test(tasks):

    for task in tasks:

        weight_id, regime, model, seed, cfg = task

        if weight_id != "W02":
            continue

        if seed != SEEDS[0]:
            continue

        cfg = deepcopy(cfg)

        cfg["training"]["epochs"] = 2
        cfg["training"]["log_every"] = 1

        cfg["data"].update({
            "n_f": 64,
            "n_ic": 32,
            "n_bc": 32,
            "eval_grid": 30,
        })

        cfg["output"] = (
            f"results/smoke_loss_ablation_3seeds/"
            f"{weight_id}/{regime}/{model}"
        )

        execute(
            regime,
            model,
            seed,
            cfg,
            smoke=False
        )

    print("All smoke tests completed.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--slot",
        type=int,
        choices=range(N_WORKERS),
        default=0
    )

    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--list", action="store_true")

    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)

    tasks = build_tasks()

    if args.reuse:

        reuse_results(tasks)
        status(tasks)
        return

    if args.status:

        status(tasks)
        return

    if args.smoke:

        smoke_test(tasks)
        return

    assigned = [
        task for i, task in enumerate(tasks)
        if (i // 2 + i % 2) % N_WORKERS == args.slot
    ]

    pending = [
        task for task in assigned
        if not completed(
            destination(task),
            task[4],
            task[3]
        )
    ]

    print(
        f"Worker {args.slot} | "
        f"Assigned: {len(assigned)} | "
        f"Pending: {len(pending)}",
        flush=True
    )

    if args.list:

        for weight_id, regime, model, seed, cfg in pending:

            print(weight_id, regime, model, seed)

        return

    for weight_id, regime, model, seed, cfg in pending:

        print(
            f"\nWEIGHT={weight_id} | "
            f"REGIME={regime} | "
            f"MODEL={model} | "
            f"SEED={seed}",
            flush=True
        )

        execute(
            regime,
            model,
            seed,
            cfg,
            smoke=False
        )

    print(
        f"Worker {args.slot} finished.",
        flush=True
    )


if __name__ == "__main__":
    main()
