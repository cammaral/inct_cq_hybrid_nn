import argparse
import csv
import json

from pathlib import Path

import torch
import yaml

from mpc.train import train_one


def write_summary(root):

    rows = [
        json.loads(f.read_text())
        for f in sorted(root.glob('seed_*/metrics.json'))
    ]

    if rows:

        with (root / 'summary.csv').open('w', newline='') as f:

            w = csv.DictWriter(
                f,
                fieldnames=rows[0].keys()
            )

            w.writeheader()
            w.writerows(rows)


def main():

    p = argparse.ArgumentParser()

    p.add_argument('--config', default='config.yaml')
    p.add_argument('--seed', type=int)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'])
    p.add_argument('--epochs', type=int)
    p.add_argument('--output')
    p.add_argument('--degree', type=int, choices=[1, 2, 3, 4])
    p.add_argument('--no-summary', action='store_true')
    p.add_argument('--summary-only', action='store_true')

    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if cfg['model']['name'] not in ('mlp', 'mapc_classical', 'qpinn_mapc'):
        p.error('Modelo não implementado.')

    if args.degree is not None:

        if cfg['model']['name'] not in ('mapc_classical', 'qpinn_mapc'):
            p.error('--degree exige um modelo MAPC.')

        cfg['model']['degree'] = args.degree

    tr = cfg['training']

    if args.epochs is not None:
        tr['epochs'] = args.epochs

    if tr['epochs'] < 1:
        p.error('epochs deve ser positivo.')

    if args.output:
        cfg['output'] = args.output

    device = args.device or tr['device']

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if device not in ('cpu', 'cuda') or (
        device == 'cuda' and not torch.cuda.is_available()
    ):
        p.error('Dispositivo indisponível. Use cpu ou cuda.')

    tr['device'] = device

    torch.set_default_dtype(torch.float64)

    root = Path(cfg['output']) / cfg['model']['name']

    if cfg['model']['name'] in ('mapc_classical', 'qpinn_mapc'):
        root = root / f"degree_{cfg['model']['degree']}"

    seeds = (
        [args.seed]
        if args.seed is not None
        else cfg['seeds']
    )

    if not args.summary_only:

        for seed in seeds:

            folder = root / f'seed_{seed}'

            if folder.exists():
                p.error(f'{folder} já existe. Use outro --output.')

            train_one(
                cfg,
                seed,
                folder,
                torch.device(device)
            )

            if not args.no_summary:
                write_summary(root)

    else:
        write_summary(root)

    print(f'Resultados: {root}')


if __name__ == '__main__':
    main()
