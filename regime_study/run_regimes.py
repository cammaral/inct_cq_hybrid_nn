import argparse
import csv
import json
import math
import yaml
import torch

from pathlib import Path
from copy import deepcopy
from datetime import datetime

from mpc.train import train_one


REGIMES = [
    'R1',
    'R2',
    'R3',
    'R4'
]

MODELS = [
    'mlp',
    'mapc_small',
    'mapc_matched',
    'mapc_large',
    'qpinn'
]

N_WORKERS = 3


# ============================================================
# Check completed run
# ============================================================

def completed(folder, cfg, seed):

    files = [
        'metrics.json',
        'history.csv',
        'prediction.npz',
        'checkpoint.pt',
        'config.yaml'
    ]

    if not all(
        (folder/f).is_file()
        and (folder/f).stat().st_size > 0
        for f in files
    ):

        return False

    try:

        m = json.loads(
            (folder/'metrics.json').read_text()
        )

        if not math.isfinite(m['rmse']):

            return False

        if m['params'] != cfg['expected_params']:

            return False

        if m['seed'] != seed:

            return False

        saved = yaml.safe_load(
            (folder/'config.yaml').read_text()
        )

        for key in (
            'model',
            'problem',
            'training',
            'data'
        ):

            if saved[key] != cfg[key]:

                return False

        with (folder/'history.csv').open() as f:

            rows = list(csv.DictReader(f))

        return (
            len(rows) == cfg['training']['epochs']
            and int(rows[-1]['epoch'])
            == cfg['training']['epochs']
        )

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError
    ):

        return False


# ============================================================
# Build task list
# ============================================================

def build_tasks():

    tasks = []

    configs = {}

    for regime in REGIMES:

        for model in MODELS:

            path = Path(
                f'configs/regimes/{regime}/{model}.yaml'
            )

            configs[regime, model] = (
                yaml.safe_load(path.read_text())
            )

    seeds = configs['R1', 'mlp']['seeds']

    # Alternate regimes and models

    for seed in seeds:

        for regime in REGIMES:

            for model in MODELS:

                cfg = configs[regime, model]

                assert cfg['seeds'] == seeds

                tasks.append((
                    regime,
                    model,
                    seed,
                    cfg
                ))

    return tasks


# ============================================================
# Execute individual training
# ============================================================

def execute(regime, model, seed, cfg, smoke):

    cfg = deepcopy(cfg)

    if smoke:

        cfg['training']['epochs'] = 2
        cfg['training']['log_every'] = 1

        cfg['data'].update({
            'n_f': 64,
            'n_ic': 32,
            'n_bc': 32,
            'eval_grid': 30
        })

        cfg['output'] = (
            f'results/smoke_regimes/'
            f'{regime}/{model}'
        )

    root = Path(cfg['output'])

    root.mkdir(
        parents=True,
        exist_ok=True
    )

    folder = root / f'seed_{seed}'

    if completed(folder, cfg, seed):

        print(
            f'SKIP | {regime} | '
            f'{model} | seed={seed}',
            flush=True
        )

        return

    # Preserve interrupted runs

    if folder.exists():

        archive = root / '_incomplete'

        archive.mkdir(exist_ok=True)

        stamp = datetime.now().strftime(
            '%Y%m%d_%H%M%S_%f'
        )

        folder.rename(
            archive / f'seed_{seed}_{stamp}'
        )

    print(
        f'\nSTART | {regime} | '
        f'{model} | seed={seed}',
        flush=True
    )

    metrics = train_one(
        cfg,
        seed,
        folder,
        torch.device('cpu')
    )

    assert (
        metrics['params']
        == cfg['expected_params']
    ), (
        f'Expected {cfg["expected_params"]}, '
        f'found {metrics["params"]}'
    )

    assert completed(folder, cfg, seed)

    print(
        f'DONE | {regime} | '
        f'{model} | seed={seed} | '
        f'RMSE={metrics["rmse"]:.6e}',
        flush=True
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--slot',
        type=int,
        choices=range(N_WORKERS),
        default=0
    )

    parser.add_argument(
        '--smoke',
        action='store_true'
    )

    parser.add_argument(
        '--list',
        action='store_true'
    )

    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)

    torch.set_num_threads(2)

    tasks = build_tasks()

    if args.smoke:

        tasks = [
            task
            for task in tasks
            if task[2] == task[3]['seeds'][0]
        ]

    else:

        tasks = [
            task
            for i, task in enumerate(tasks)
            if i % N_WORKERS == args.slot
        ]

    print(
        f'Worker {args.slot} | '
        f'{len(tasks)} tasks',
        flush=True
    )

    if args.list:

        for regime, model, seed, _ in tasks:

            print(
                regime,
                model,
                seed
            )

        return

    for regime, model, seed, cfg in tasks:

        execute(
            regime,
            model,
            seed,
            cfg,
            args.smoke
        )


if __name__ == '__main__':

    main()
