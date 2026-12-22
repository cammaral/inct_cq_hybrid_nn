from pathlib import Path
from copy import deepcopy
import yaml

base = yaml.safe_load(
    Path('config_qpinn_noinf.yaml').read_text()
)

m = base['model']

assert m['name'] == 'qpinn_mapc'
assert m['n_qubits'] == 4
assert m['n_layers'] == 12
assert not m['trainable_obs_scale']
assert m['lambda_inf'] == 0

assert m['observables'][:3] == [
    'XXII', 'IXXI', 'IIXX'
]

folder = Path('configs/qubits_layers')
folder.mkdir(parents=True, exist_ok=True)

for q in (4, 8, 12):

    for l in (1, 6, 12):

        # Already completed
        if (q, l) == (4, 12):
            continue

        tag = f'q{q}_l{l}'

        cfg = deepcopy(base)

        cfg['model'].update(
            degree=3,
            n_qubits=q,
            n_layers=l,
            observables=[
                w.ljust(q, 'I')
                for w in m['observables']
            ]
        )

        cfg['output'] = (
            f'results/benchmark_qubits_layers/{tag}'
        )

        path = folder / f'{tag}.yaml'

        path.write_text(
            yaml.safe_dump(cfg, sort_keys=False)
        )

        print(
            tag,
            cfg['model']['observables'][:3],
            f'{2*q*l} quantum parameters'
        )
