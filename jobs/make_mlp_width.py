from pathlib import Path
from copy import deepcopy
import yaml

base = yaml.safe_load(
    Path('config.yaml').read_text()
)

assert base['model']['name'] == 'mlp'
assert base['model']['depth'] == 4
assert base['model']['width'] == 32

for w in (8, 16, 24, 40, 48, 64):

    cfg = deepcopy(base)

    cfg['model']['width'] = w

    cfg['output'] = (
        f'results/benchmark_mlp_width/w{w}'
    )

    path = Path(f'configs/mlp_width/w{w}.yaml')

    path.write_text(
        yaml.safe_dump(cfg, sort_keys=False)
    )

    params = 3*w*w + 7*w + 1

    print(f'w{w}: {params} parameters')

