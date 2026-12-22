import argparse
import ast
import csv
import inspect
import json
import tempfile
import textwrap

from pathlib import Path

import numpy as np
import torch

from common import (
    OUT, ARCHS, SEEDS, DEVICE,
    IdealMAPC, trainer, config, reference_folder
)


class PeriodicMAPC(IdealMAPC):

    last_instance = None

    def __init__(self, cfg):

        cfg = dict(cfg)

        period = int(cfg.pop("quantum_period", 1))

        super().__init__(cfg)

        self.period = period
        self.active = False
        self.evaluating = False
        self.cached = None

        self.quantum_updates = 0
        self.quantum_forward_calls = 0
        self.evaluation_forward_calls = 0

        self.initial_theta = self.theta.detach().clone()
        self.previous_theta = None

        PeriodicMAPC.last_instance = self


    def begin_epoch(self, epoch):

        self.active = (
            self.period > 0
            and epoch % self.period == 0
        )

        self.previous_theta = self.theta.detach().clone()


    def polynomial(self):

        if self.evaluating:

            self.evaluation_forward_calls += 1

            return super().polynomial()

        if self.active:

            self.quantum_forward_calls += 1

            return super().polynomial()

        if self.cached is None:

            self.quantum_forward_calls += 1

            with torch.no_grad():

                self.cached = tuple(
                    v.detach()
                    for v in super().polynomial()
                )

        return self.cached


    def check_step(self):

        if self.active:

            assert self.theta.grad is not None

            assert torch.isfinite(self.theta.grad).all()

            self.quantum_updates += 1

            self.cached = None

        else:

            assert self.theta.grad is None

            assert torch.equal(
                self.previous_theta,
                self.theta.detach()
            ), "Frozen quantum parameters changed."


    def finish_training(self):

        self.active = False
        self.evaluating = True
        self.cached = None


    def statistics(self):

        return {
            "quantum_period": self.period,
            "quantum_updates": self.quantum_updates,
            "quantum_forward_calls":
                self.quantum_forward_calls,
            "evaluation_forward_calls":
                self.evaluation_forward_calls,
            "theta_displacement": float(
                torch.linalg.vector_norm(
                    self.theta.detach()-self.initial_theta
                )
            )
        }


# ============================================================
# REUSE ORIGINAL TRAINER WITHOUT MODIFYING ORIGINAL FILES
# ============================================================

def make_trainer():

    source = textwrap.dedent(
        inspect.getsource(trainer.train_one)
    )

    tree = ast.parse(source)
    fn = tree.body[0]

    loops = [
        node for node in fn.body
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "ep"
    ]

    assert len(loops) == 1

    loop = loops[0]

    zero = [
        node for node in ast.walk(loop)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "optimizer"
        and node.func.attr == "zero_grad"
    ]

    assert len(zero) == 1

    zero[0].keywords = [
        k for k in zero[0].keywords
        if k.arg != "set_to_none"
    ]

    zero[0].keywords.append(
        ast.keyword(
            arg="set_to_none",
            value=ast.Constant(value=True)
        )
    )

    loop.body.insert(
        0, ast.parse("model.begin_epoch(ep)").body[0]
    )

    steps = [
        i for i, node in enumerate(loop.body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and isinstance(node.value.func.value, ast.Name)
        and node.value.func.value.id == "optimizer"
        and node.value.func.attr == "step"
    ]

    assert len(steps) == 1

    loop.body.insert(
        steps[0]+1,
        ast.parse("model.check_step()").body[0]
    )

    fn.body.insert(
        fn.body.index(loop)+1,
        ast.parse("model.finish_training()").body[0]
    )

    ast.fix_missing_locations(tree)

    namespace = dict(trainer.train_one.__globals__)

    namespace["QuantumMAPC"] = PeriodicMAPC

    exec(
        compile(tree, "<periodic_training>", "exec"),
        namespace
    )

    return namespace["train_one"]


def first_row(folder):

    with (folder/"history.csv").open() as f:
        return next(csv.DictReader(f))


def verify_initial_epoch(arch, seed, folder):

    original = first_row(
        reference_folder(arch, seed)
    )

    current = first_row(folder)

    for key in [
        "loss_tot", "loss_pde",
        "loss_ic", "loss_bc",
        "g_c", "g_q", "Q"
    ]:

        np.testing.assert_allclose(
            float(current[key]),
            float(original[key]),
            rtol=1e-6, atol=1e-9,
            err_msg=f"Baseline mismatch: {key}"
        )


def execute(arch, seed, period, folder, epochs=None):

    cfg = config(arch, seed)

    cfg["model"]["quantum_period"] = period
    cfg["output"] = str(folder.parent)

    if epochs is not None:

        cfg["training"]["epochs"] = epochs
        cfg["training"]["log_every"] = 1

    total = cfg["training"]["epochs"]

    expected = total//period if period > 0 else 0

    required = [
        "config.yaml",
        "history.csv",
        "metrics.json",
        "checkpoint.pt",
        "prediction.npz",
        "periodic_stats.json"
    ]

    if folder.exists():

        if all((folder/f).exists() for f in required):

            stats = json.loads(
                (folder/"periodic_stats.json").read_text()
            )

            assert stats["quantum_updates"] == expected
            assert stats["epochs"] == total
            assert stats["quantum_period"] == period

            print("SKIP:", folder)

            return

        raise RuntimeError(f"Incomplete run: {folder}")

    make_trainer()(cfg, seed, folder, DEVICE)

    stats = PeriodicMAPC.last_instance.statistics()

    assert stats["quantum_updates"] == expected

    if period == 0:

        assert stats["theta_displacement"] == 0.
        assert stats["quantum_forward_calls"] == 1

    stats.update({
        "arch": arch,
        "seed": seed,
        "epochs": total
    })

    metrics = json.loads(
        (folder/"metrics.json").read_text()
    )

    assert np.isfinite(metrics["rmse"])

    assert metrics["params"] == cfg["expected_params"]

    with (folder/"history.csv").open() as f:

        rows = list(csv.DictReader(f))

    assert len(rows) == total

    for row in rows:

        ep = int(row["epoch"])

        active = (
            period > 0 and ep % period == 0
        )

        assert np.isfinite(float(row["loss_tot"]))

        if not active:
            assert float(row["g_q"]) == 0.

    if period == 1:
        verify_initial_epoch(arch, seed, folder)

    (folder/"periodic_stats.json").write_text(
        json.dumps(stats, indent=2)
    )

    print(json.dumps(stats, indent=2), flush=True)


def smoke(arch):

    with tempfile.TemporaryDirectory() as tmp:

        for period in [1, 2, 0]:

            execute(
                arch, SEEDS[0], period,
                Path(tmp)/f"K{period}",
                epochs=5
            )

            print(
                f"PASS | {arch} | K={period}",
                flush=True
            )

    print("PASS: Periodic training validated.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode", choices=["smoke", "run"]
    )

    parser.add_argument(
        "--arch", required=True, choices=list(ARCHS)
    )

    parser.add_argument(
        "--period", type=int, default=1
    )

    parser.add_argument(
        "--seeds", nargs="+", type=int, default=SEEDS
    )

    args = parser.parse_args()

    assert args.period >= 0
    assert set(args.seeds) <= set(SEEDS)

    if args.mode == "smoke":

        smoke(args.arch)

        return

    name = (
        "frozen"
        if args.period == 0
        else f"K{args.period}"
    )

    for seed in args.seeds:

        folder = (
            OUT/"periodic"/args.arch
            /name/f"seed_{seed}"
        )

        execute(args.arch, seed, args.period, folder)


if __name__ == "__main__":
    main()
