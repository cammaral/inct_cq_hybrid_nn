from pathlib import Path
import shutil

p = Path('mpc/train.py')

source = p.read_text()

old = """        model = ClassicalMAPC(
            m['depth'],
            m['width'],
            m['degree'],
            m['init_std']
        ).to(device)"""

new = """        model = ClassicalMAPC(
            m['depth'],
            m['width'],
            m['degree'],
            m['init_std'],
            aux_depth=m.get('aux_depth', 1),
            aux_width=m.get('aux_width', 4)
        ).to(device)"""

if new in source:

    print('Already patched.')

else:

    assert source.count(old) == 1, \
        'Original model call not found.'

    updated = source.replace(old, new, 1)

    compile(updated, str(p), 'exec')

    backup = p.with_suffix('.py.before_aux_grid')

    if not backup.exists():
        shutil.copy2(p, backup)

    p.write_text(updated)

    print('Successfully patched:', p)
