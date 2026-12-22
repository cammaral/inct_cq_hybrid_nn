from pathlib import Path
from copy import deepcopy

import yaml

base = yaml.safe_load(
    Path('config_mapc_classical.yaml').read_text()
)

assert base['model']['name'] == 'mapc_classical'
assert base['model']['depth'] == 4
assert base['model']['width'] == 32
assert len(base['seeds']) == 10

folder = Path(
    'configs/mapc_classical_d4_w1'
)

folder.mkdir(
    parents=True,
    exist_ok=True
)

for l in (1, 2, 3):

    for w in (2, 4, 8):

        tag = f'l{l}_w{w}'

        cfg = deepcopy(base)

        cfg['model'].update({
            'degree': 4,
            'aux_depth': l,
            'aux_width': w
        })

        cfg['training'].update({
            'lambda_pde': 1.0,
            'lambda_ic': 1.0,
            'lambda_bc': 1.0
        })

        cfg['output'] = (
            f'results/benchmark_mapc_classical_d4_w1/'
            f'{tag}'
        )

        path = folder / f'{tag}.yaml'

        path.write_text(
            yaml.safe_dump(
                cfg,
                sort_keys=False
            )
        )

        aux = (
            20 + 21*w
            + (l-1)*(w*w+w)
        )

        print(
            f'{tag:8s} | '
            f'Auxiliary={aux:3d} | '
            f'Total={3297+aux}'
        )

print('\n9 configurations generated.')
print('90 training runs.')
