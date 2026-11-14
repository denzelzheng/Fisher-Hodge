"""Settings of the reaction-network benchmarks.  configure(name) selects one; the other modules of this package
read the module-level values (SYSTEM, DT, N_TRAIN, W_TRAIN, DATA, ...).

    schlogl                   Schloegl model, bistable, on the 8 x 8 periodic grid (DT 0.05)
    schlogl_nonideal          Schloegl model with crowded (non-ideal) activities, 8 x 8 grid (DT 0.05)
    schlogl_nonideal_strong   the same model with the chemostat a over 1.5–4.5 (stronger crowding), 8 x 8 grid (DT 0.05)
    phosphorylation_cycle     chemostat-driven phosphorylation cycle in a potential, 8 x 8 grid (DT 0.05)
    phosphorylation_heterogeneous   the same network on heterogeneous reaction media, 8 x 8 grid (DT 0.05)
    phosphorylation_interacting     the same network with a cross-species excess free energy, 8 x 8 grid (DT 0.05)
    phosphorylation_medium_interacting   the same excess free energy with strengths set by a hidden medium, 8 x 8 grid (DT 0.05)
    phosphorylation_saturating      the same network with a state-dependent rate constant, 8 x 8 grid (DT 0.05)
    mapk_cascade              MAPK cascade with three tiers, 4 x 4 grid (DT 0.1)
    mapk_crowded              the same cascade whose reaction mobilities fall with the local density, 4 x 4 grid (DT 0.1)

Protocol (every model, seed 0): training window 100 sampling steps (MAPK: 20 steps, 2 time units), rollouts of
K in [4, 20] steps, batch 8, Adam lr 1e-3 with a cosine schedule on p = max(step / steps, elapsed / 12 h) (500 steps for the Neural Chart, 4000 for the baselines), gradient
clip 1.  Test rollouts run for 10T = 200 sampling steps.  Integration: neuralchart.fast, sample_err, float32 in training
and evaluation, the rtol of neuralchart.chart;
substep cap 2000 per sampling interval in training and 4000 in evaluation.
"""
import os

from ..common import ROOT

BENCHMARKS = ('schlogl', 'schlogl_nonideal', 'schlogl_nonideal_strong', 'phosphorylation_cycle',
              'phosphorylation_heterogeneous', 'phosphorylation_interacting', 'phosphorylation_saturating', 'mapk_cascade', 'mapk_crowded',
              'phosphorylation_medium_interacting')
NONIDEAL = ('schlogl_nonideal', 'schlogl_nonideal_strong')     # the Schloegl models with crowded activities
SYSTEM = 'schlogl_nonideal'
DT, N_TRAIN, W_TRAIN = 0.05, 8, 100
T_TEST, T_STEPS = 200, 20                  # 10T, sampling steps per time unit T
GRID = dict(schlogl=(0.05, 8, 100), schlogl_nonideal=(0.05, 8, 100), schlogl_nonideal_strong=(0.05, 8, 100),
            phosphorylation_cycle=(0.05, 8, 100), phosphorylation_heterogeneous=(0.05, 8, 100),
            phosphorylation_interacting=(0.05, 8, 100), phosphorylation_saturating=(0.05, 8, 100),
            phosphorylation_medium_interacting=(0.05, 8, 100),
            mapk_cascade=(0.1, 4, 20), mapk_crowded=(0.1, 4, 20))      # DT, training grid, training window
STEP = dict(dt_max=DT / 8, theta0=0.5, theta1=0.5, max_sub=4000, t_tol=1e-9)
MAXSUB_TRAIN, MAXSUB_EVAL = 2000, 4000
LR, BATCH, KMIN, KMAX = 1e-3, 8, 4, 20
BUDGET_S = 12 * 3600
RTOL = 1e-4
FAST = None                                # the integrator settings of a run (neuralchart.fast.accelerate kwargs)
DATA = None
OUT = None

# test sets: key -> (label, (count, steps, grid n, random seed)).  Ranges are those of data.py.
TEST_SETS = {
    'schlogl': {
        'train_conditions': 'training conditions',
        'high_a_low_b': 'a 3.15–3.35, b 0.3–1.0',
        'planar_fronts': 'planar fronts, a = 3, b 1.7–2.3',
        'grid16': '16×16 grid',
    },
    'schlogl_nonideal': {
        'train_conditions': 'training conditions',
        'high_concentration': 'a 3.5–4.0, b 2.0–3.5',
        'grid16': '16×16 grid',
    },
    'schlogl_nonideal_strong': {
        'train_conditions': 'training conditions',
        'high_a': 'a 4.6–5.0, b 2.0–3.5',
        'grid16': '16×16 grid',
    },
    'phosphorylation_cycle': {
        'train_conditions': 'training conditions (ΔG 1–3)',
        'strong_drive': 'drive ΔG 3–4',
        'strong_potential': 'stronger, finer potential U',
        'grid16': '16×16 grid',
    },
    'phosphorylation_heterogeneous': {
        'train_conditions': 'unseen media, training conditions (ΔG 1–3)',
        'strong_drive': 'unseen media, drive ΔG 3–4',
        'strong_potential': 'unseen media, stronger, finer potential U',
        'grid16': 'unseen media, 16×16 grid',
    },
    'phosphorylation_medium_interacting': {
        'train_conditions': 'unseen media, training conditions (ΔG 1–3)',
        'strong_drive': 'unseen media, drive ΔG 3–4',
        'strong_potential': 'unseen media, stronger, finer potential U',
        'grid16': 'unseen media, 16×16 grid',
    },
    'phosphorylation_interacting': {
        'train_conditions': 'training conditions (ΔG 1–3)',
        'strong_drive': 'drive ΔG 3–4',
        'strong_potential': 'stronger, finer potential U',
        'high_concentration': 'X and Xp at the start × 1.5',
        'grid16': '16×16 grid',
    },
    'phosphorylation_saturating': {
        'train_conditions': 'training conditions (ΔG 1–3)',
        'strong_drive': 'drive ΔG 3–4',
        'strong_potential': 'stronger, finer potential U',
        'high_concentration': 'X and Xp at the start × 3',
        'grid16': '16×16 grid',
    },
    'mapk_cascade': {
        'train_conditions': 'training conditions (ATP 0.5–2)',
        'high_atp': 'ATP 3–5',
        'low_atp': 'ATP 0.15–0.3',
        'phosphorylated_start': 'phosphorylated initial states',
    },
}
TEST_SETS['mapk_crowded'] = dict(TEST_SETS['mapk_cascade'])
TITLES = dict(schlogl='Schlögl model: bistability and travelling fronts',
              schlogl_nonideal='Schlögl model with non-ideal (crowded) activities',
              schlogl_nonideal_strong='Schlögl model with strong crowding (chemostat a 1.5–4.5)',
              phosphorylation_cycle='Driven phosphorylation cycle',
              phosphorylation_heterogeneous='Driven phosphorylation cycle on heterogeneous reaction media',
              phosphorylation_interacting='Driven phosphorylation cycle with cross-species interactions',
              phosphorylation_medium_interacting='Driven phosphorylation cycle with interactions set by a heterogeneous medium',
              phosphorylation_saturating='Driven phosphorylation cycle with a saturating rate constant',
              mapk_cascade='MAPK cascade', mapk_crowded='MAPK cascade with crowded reaction steps')


def configure(system, data=None, out=None):
    """select a benchmark.  data: directory of its data sets (default $NEURALCHART_DATA/<system> if NEURALCHART_DATA is
    set, else <repo>/data/<system>); out: directory of training and evaluation outputs (default <repo>/runs/<system>)"""
    global SYSTEM, DT, N_TRAIN, W_TRAIN, DATA, OUT
    assert system in BENCHMARKS, system
    SYSTEM = system
    DT, N_TRAIN, W_TRAIN = GRID[system]
    STEP['dt_max'] = DT / 8
    DATA = data or os.path.join(os.environ.get('NEURALCHART_DATA') or os.path.join(ROOT, 'data'), system)
    OUT = out or os.path.join(ROOT, 'runs', system)
    return system


def sets():
    return list(TEST_SETS[SYSTEM])


def is_pc():
    """the phosphorylation network"""
    return SYSTEM.startswith('phosphorylation')


def interacting():
    """the phosphorylation cycle with the cross-species excess free energy (uniform or set by the medium)"""
    return SYSTEM in ('phosphorylation_interacting', 'phosphorylation_medium_interacting')


def medium_interacting():
    """the interaction strengths at a site are set by the hidden medium"""
    return SYSTEM == 'phosphorylation_medium_interacting'


def saturating():
    return SYSTEM == 'phosphorylation_saturating'


def is_mapk():
    """the MAPK cascade, ideal or crowded"""
    return SYSTEM in ('mapk_cascade', 'mapk_crowded')


def crowded():
    """the MAPK cascade whose reaction mobilities fall with the local density"""
    return SYSTEM == 'mapk_crowded'


def hetero():
    """the rate constants depend on a heterogeneous medium"""
    return SYSTEM == 'phosphorylation_heterogeneous'


def medium():
    """the benchmark has heterogeneous media, seen by the models through local descriptors per hyperedge and per site"""
    return SYSTEM in ('phosphorylation_heterogeneous', 'phosphorylation_medium_interacting')


def nonideal():
    """the benchmark has crowded activities (ln gamma != 0)"""
    return SYSTEM in NONIDEAL


def ood_set():
    """the test set above the training concentrations, where the learned ln gamma is extrapolated"""
    return dict(schlogl_nonideal='high_concentration', schlogl_nonideal_strong='high_a')[SYSTEM]


configure(SYSTEM)
