from pathlib import Path
from copy import deepcopy

import yaml


REGIMES = ['R1', 'R2']
MODELS = ['mlp', 'qpinn']


for regime in REGIMES:

    for model in MODELS:

        base_path = Path(
            f'configs/regimes/{regime}/{model}.yaml'
        )

        base = yaml.safe_load(
            base_path.read_text()
        )

        assert base['training']['lambda_pde'] == 1.0
        assert base['training']['lambda_ic'] == 5.0
        assert base['training']['lambda_bc'] == 5.0

        cfg = deepcopy(base)

        cfg['training'].update({
            'lambda_pde': 1.0,
            'lambda_ic': 1.0,
            'lambda_bc': 1.0
        })

        cfg['output'] = (
            f'results/benchmark_loss_weights/'
            f'w1/{regime}/{model}'
        )

        folder = Path(
            f'configs/loss_weights/w1/{regime}'
        )

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        path = folder / f'{model}.yaml'

        path.write_text(
            yaml.safe_dump(
                cfg,
                sort_keys=False
            )
        )

        print(
            f'{regime} | {model} | '
            f'weights=(1,1,1) | '
            f'params={cfg["expected_params"]}'
        )

print('\n4 configurations generated.')
print('40 new training runs.')
