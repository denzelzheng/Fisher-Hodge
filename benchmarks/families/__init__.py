"""Benchmarks on families of systems: one network, many parameter sets, a model that reads a few trajectories of a new member."""

FAMILIES = ('phosphorylation', 'phosphorylation_latent', 'phosphorylation_mobility')


def use(name):
    """select the family module that the run, evaluate, models and tables modules of this package read"""
    import importlib
    assert name in FAMILIES, name
    fam = importlib.import_module(f'{__name__}.{name}')
    for m in ('run', 'evaluate', 'models', 'tables'):
        importlib.import_module(f'{__name__}.{m}').P = fam
    return fam
