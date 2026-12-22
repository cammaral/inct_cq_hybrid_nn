from pathlib import Path
from copy import deepcopy
import yaml

base = yaml.safe_load(
    Path('config_mapc_classical.yaml').read_text()
)

folder = Path('configs/mapc_classical_grid')
folder.mkdir(parents=True, exist_ok=True)

for l in (1, 2, 3):

    for w in (2, 4, 8):

        if (l, w) == (1, 4):
            continue

        tag = f'l{l}_w{w}'

        cfg = deepcopy(base)

        cfg['model'].update(
            degree=3,
            aux_depth=l,
            aux_width=w
        )

        cfg['output'] = (
            f'results/benchmark_mapc_classical_grid/{tag}'
        )

        path = folder / f'{tag}.yaml'

        path.write_text(
            yaml.safe_dump(cfg, sort_keys=False)
        )

        aux = 19 + 20*w + (l-1)*(w*w+w)

        print(
            f'{tag:8s} | '
            f'Aux={aux:3d} | '
            f'Total={3297+aux}'
        )
