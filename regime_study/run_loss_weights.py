import argparse

from pathlib import Path

import torch
import yaml

from run_regimes import execute


REGIMES = ['R1', 'R2']
MODELS = ['mlp', 'qpinn']


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--smoke',
        action='store_true'
    )

    parser.add_argument(
        '--list',
        action='store_true'
    )

    args = parser.parse_args()

    torch.set_default_dtype(
        torch.float64
    )

    torch.set_num_threads(2)

    configs = {}

    for regime in REGIMES:

        for model in MODELS:

            path = Path(
                f'configs/loss_weights/'
                f'w1/{regime}/{model}.yaml'
            )

            configs[regime, model] = (
                yaml.safe_load(
                    path.read_text()
                )
            )

    seeds = configs['R1', 'mlp']['seeds']

    tasks = []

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

    if args.smoke:

        tasks = [
            task for task in tasks
            if task[2] == seeds[0]
        ]

    print(
        f'Total tasks: {len(tasks)}',
        flush=True
    )

    for regime, model, seed, cfg in tasks:

        if args.list:

            print(regime, model, seed)

            continue

        if args.smoke:

            cfg['training']['epochs'] = 2
            cfg['training']['log_every'] = 1

            cfg['data'].update({
                'n_f': 64,
                'n_ic': 32,
                'n_bc': 32,
                'eval_grid': 30
            })

            cfg['output'] = (
                f'results/smoke_loss_weights/'
                f'w1/{regime}/{model}'
            )

        execute(
            regime,
            model,
            seed,
            cfg,
            smoke=False
        )


if __name__ == '__main__':

    main()
