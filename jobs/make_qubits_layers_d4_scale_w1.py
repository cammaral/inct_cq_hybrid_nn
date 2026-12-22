from pathlib import Path
from copy import deepcopy

import yaml


base = yaml.safe_load(
    Path('config_qpinn_scale_noinf.yaml').read_text()
)

m = base['model']

assert m['name'] == 'qpinn_mapc'
assert m['depth'] == 4
assert m['width'] == 32

assert len(base['seeds']) == 10

observables = m['observables'][:4]

assert len(observables) == 4

assert all(
    len(obs) == 4
    for obs in observables
)

folder = Path(
    'configs/qubits_layers_d4_scale_w1'
)

folder.mkdir(
    parents=True,
    exist_ok=True
)

for q in (4, 8, 12):

    for l in (1, 6, 12):

        tag = f'q{q}_l{l}'

        cfg = deepcopy(base)

        cfg['model'].update({
            'degree': 4,
            'n_qubits': q,
            'n_layers': l,
            'lambda_inf': 0.0,
            'trainable_obs_scale': True,

            'observables': [
                obs.ljust(q, 'I')
                for obs in observables
            ]
        })

        cfg['training'].update({
            'lambda_pde': 1.0,
            'lambda_ic': 1.0,
            'lambda_bc': 1.0
        })

        cfg['output'] = (
            f'results/'
            f'benchmark_qubits_layers_d4_scale_w1/'
            f'{tag}'
        )

        path = folder / f'{tag}.yaml'

        path.write_text(
            yaml.safe_dump(
                cfg,
                sort_keys=False
            )
        )

        quantum_params = 2*q*l
        scale_params = 4
        total_params = 3297 + quantum_params + scale_params

        print(
            f'{tag:10s} | '
            f'Quantum={quantum_params:3d} | '
            f'Scale={scale_params} | '
            f'Total={total_params}'
        )

        print(
            '  Observables:',
            cfg['model']['observables']
        )

print('\n9 configurations generated.')
print('90 training runs.')
