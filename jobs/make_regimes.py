import math
import yaml

from pathlib import Path
from copy import deepcopy


# ============================================================
# Base configurations
# ============================================================

mlp = yaml.safe_load(
    Path('config.yaml').read_text()
)

classical = yaml.safe_load(
    Path(
        'config_mapc_classical.yaml'
    ).read_text()
)

quantum = yaml.safe_load(
    Path(
        'configs/qubits_layers/q8_l6.yaml'
    ).read_text()
)

assert mlp['model']['name'] == 'mlp'

assert (
    classical['model']['name']
    == 'mapc_classical'
)

assert (
    quantum['model']['name']
    == 'qpinn_mapc'
)

assert quantum['model']['n_qubits'] == 8
assert quantum['model']['n_layers'] == 6
assert quantum['model']['degree'] == 3

assert len(mlp['seeds']) == 10


# ============================================================
# Original notebook physical regimes
# ============================================================

regimes = {

    'R1': {
        'regime': 'R1',
        'title': 'Quasi-shock',
        'nu': 0.05,
        'a': 0.99,
        'b': 1.0,
        'bounds': [
            [0.0, 1.0],
            [0.0, 1.0]
        ],
        'slice_t': 0.10
    },

    'R2': {
        'regime': 'R2',
        'title': 'Raissi shock',
        'nu': 0.01/math.pi,
        'n_quad': 128,
        'bounds': [
            [-1.0, 1.0],
            [0.0, 1.0]
        ],
        'slice_t': 0.50
    },

    'R3': {
        'regime': 'R3',
        'title': 'Multimodal',
        'nu': 0.02,
        'a1': 0.6,
        'a3': 0.35,
        'b': 1.0,
        'bounds': [
            [0.0, 1.0],
            [0.0, 1.0]
        ],
        'slice_t': 0.15
    },

    'R4': {
        'regime': 'R4',
        'title': 'Long-time',
        'nu': 0.05,
        'a': 0.9,
        'b': 1.0,
        'bounds': [
            [0.0, 1.0],
            [0.0, 5.0]
        ],
        'slice_t': 0.80
    }

}


# ============================================================
# Selected models
# ============================================================

models = {

    'mlp': (
        mlp,
        {},
        3297
    ),

    'mapc_small': (
        classical,
        {
            'degree': 3,
            'aux_depth': 1,
            'aux_width': 2
        },
        3356
    ),

    'mapc_matched': (
        classical,
        {
            'degree': 3,
            'aux_depth': 1,
            'aux_width': 4
        },
        3396
    ),

    'mapc_large': (
        classical,
        {
            'degree': 3,
            'aux_depth': 2,
            'aux_width': 8
        },
        3548
    ),

    'qpinn': (
        quantum,
        {
            'degree': 3,
            'lambda_inf': 0.0,
            'trainable_obs_scale': False
        },
        3393
    )

}


# ============================================================
# Generate all YAMLs
# ============================================================

for regime, problem in regimes.items():

    for name, (base, changes, params) in models.items():

        cfg = deepcopy(base)

        # Physical problem

        cfg['problem'] = deepcopy(problem)

        # Architecture

        cfg['model'].update(changes)

        cfg['model']['depth'] = 4
        cfg['model']['width'] = 32

        # Same data for all architectures

        cfg['data'] = deepcopy(
            mlp['data']
        )

        cfg['data'].update({
            'n_f': 2000,
            'n_ic': 200,
            'n_bc': 200,
            'eval_grid': 250
        })

        # Same training protocol

        cfg['training'] = deepcopy(
            mlp['training']
        )

        cfg['training'].update({
            'epochs': 15000,
            'lr_init': 0.005,
            'lr_min': 0.00001,
            'lambda_pde': 1.0,
            'lambda_ic': 5.0,
            'lambda_bc': 5.0,
            'log_every': 1000
        })

        # Same ten seeds

        cfg['seeds'] = list(
            mlp['seeds']
        )

        cfg['expected_params'] = params

        # Output

        cfg['output'] = (
            f'results/benchmark_regimes/'
            f'{regime}/{name}'
        )

        folder = Path(
            f'configs/regimes/{regime}'
        )

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        path = folder / f'{name}.yaml'

        path.write_text(
            yaml.safe_dump(
                cfg,
                sort_keys=False
            )
        )

        print(
            f'{regime} | '
            f'{name:15s} | '
            f'params={params}'
        )

print('\n20 configurations generated.')
print('200 training runs.')
