from pathlib import Path

p = Path('qubits_layers_d4_scale_w1/mpc/train.py')

source = p.read_text()

old = '        loss = loss_pde + loss_ic + loss_bc'

new = """        loss = (
            1.0 * loss_pde
            + 1.0 * loss_ic
            + 1.0 * loss_bc
        )"""

if new in source:

    print('Unit weights already configured.')

else:

    assert source.count(old) == 1, (
        'Original loss expression not found.'
    )

    source = source.replace(old, new, 1)

    compile(source, str(p), 'exec')

    p.write_text(source)

    print('Physics loss: 1-1-1')

