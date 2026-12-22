from pathlib import Path


p = Path('regime_study/mpc/train.py')

source = p.read_text()


def replace_once(old, new):

    global source

    if new in source:

        return

    if source.count(old) != 1:

        raise RuntimeError(
            f'Expected exactly one occurrence:\n{old}'
        )

    source = source.replace(
        old,
        new,
        1
    )


# ============================================================
# 1. Import the multiregime sampler
# ============================================================

replace_once(
    'from .problems import set_seed, sample_domain',

    'from .problems import set_seed\n'
    'from .regimes import sample_domain'
)


# ============================================================
# 2. Auxiliary network parameters
# ============================================================

if 'aux_depth=' not in source:

    replace_once(
        """        model = ClassicalMAPC(
            m['depth'],
            m['width'],
            m['degree'],
            m['init_std']
        ).to(device)""",

        """        model = ClassicalMAPC(
            m['depth'],
            m['width'],
            m['degree'],
            m['init_std'],
            aux_depth=m.get('aux_depth', 1),
            aux_width=m.get('aux_width', 4)
        ).to(device)"""
    )


# ============================================================
# 3. Physical domain normalization
# ============================================================

replace_once(
    """    is_mapc = isinstance(model, ClassicalMAPC)""",

    """    backbone = (
        model.classical
        if hasattr(model, 'classical')
        else model
    )

    backbone.set_bounds(
        cfg['problem']['bounds']
    )

    is_mapc = isinstance(model, ClassicalMAPC)"""
)


# ============================================================
# 4. Weighted physics-informed loss
# ============================================================

replace_once(
    '        loss = loss_pde + loss_ic + loss_bc',

    """        loss_phys = (
            tr.get('lambda_pde', 1.0) * loss_pde
            + tr.get('lambda_ic', 5.0) * loss_ic
            + tr.get('lambda_bc', 5.0) * loss_bc
        )

        loss = loss_phys"""
)


# Keep quantum diagnostics consistent with weighted loss

replace_once(
    'loss_phys=(loss_pde + loss_ic + loss_bc).item(),',

    'loss_phys=loss_phys.item(),'
)


# ============================================================
# Save
# ============================================================

compile(source, str(p), 'exec')

p.write_text(source)

print('Training successfully adapted.')
print('Original mpc/train.py preserved.')
