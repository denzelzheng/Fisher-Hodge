"""Tables of the two baselines that receive more data than the training set, from the result files that few_shot_pinn
(--cmd collect) and few_shot_coda (--stage collect) write.

few_shot           the Neural Chart, the PINN and CoDA per test set, with the data each one receives
few_shot_pinn      the PINN, the mobility it identified in the finite-volume solver, the true mobility in the same solver, and
                   the distance of the forward PINN from the finite-volume solution with the same mobility
few_shot_mobility  the identified mobility against the true mobility on the edges of the 16 x 16 grid
few_shot_coda      CoDA by the number of adaptation trajectories, with T and amp as features, the FNO on the same five
                   conditions, and a longer adaptation

    python -m benchmarks.porous_media.few_shot_tables [--runs runs/porous_media/few_shot] [--out results/porous_media]
"""
import argparse
import csv
import json
import os

from benchmarks.common import RESULTS, write_table
from .test_sets import LABEL

PINN_SETS = ['training_conditions', 'temperature_x0.25', 'temperature_x4', 'drive_x4', 'drive_x8', 'low_porosity']
CODA_SETS = PINN_SETS + ['grid32']
ADAPTED = ['temperature_x0.25', 'temperature_x4', 'drive_x4', 'drive_x8']
NEG = 'trajectories with a negative density (of 64)'
DASH = '–'          # a set at the training conditions: no context is adapted


def main_row(out, label):
    """a row of results/porous_media/main.csv by its label"""
    with open(os.path.join(out, 'main.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    r = next(x for x in rows if x['Method'] == label)
    return [float(r[LABEL[s]]) for s in CODA_SETS], r[NEG], r['parameters']


def plural(K):
    return f'{K} trajectory' if K == 1 else f'{K} trajectories'


def coda_cells(r, K, long=None):
    """errors of a CoDA-type model per set of CODA_SETS and its largest number of negative-density trajectories"""
    cells, neg = [], []
    for s in CODA_SETS:
        if s in ADAPTED:
            v = r['sets'][s][str(K)] if long is None else long[(s, K)]
        elif K == 0:
            v = r['sets'][s]['0']
        else:
            cells.append(DASH)
            continue
        cells.append(v['err_10T']); neg.append(v['n_neg_traj'])
    return cells, str(max(neg))


def write(runs, out):
    P = json.load(open(os.path.join(runs, 'pinn', 'results.json')))
    C = json.load(open(os.path.join(runs, 'coda', 'results.json')))
    V, M = P['variants'], C['models']
    cols = [LABEL[s] for s in CODA_SETS]
    ident = P['identification']['test_K1']
    total = lambda p: f'{p["shared"] + p["W"] + p["contexts"]:,}'

    # ---- few_shot
    e, neg, par = main_row(out, 'Neural Chart')
    rows = [['Neural Chart', 'none'] + e + [neg, par]]
    for K in (1, 4):
        v = V[f'pinn_K{K}']
        rows.append([f'PINN, {plural(K)} per test medium', f'{plural(K)} on every test medium, at the training conditions']
                    + [v[s]['err_10T'] for s in PINN_SETS] + ['not run', str(max(v[s]['n_neg_traj'] for s in PINN_SETS)),
                       f'{ident["params_density_per_traj"]:,} per trajectory and {ident["params_mobility_per_medium"]:,} per medium'])
    for K in (0, 1, 4, 16):
        cells, n = coda_cells(M['coda'], K)
        rows.append(['CoDA, no adaptation' if K == 0 else f'CoDA, adapted on {plural(K)}',
                     '128 training trajectories under four more conditions' + ('' if K == 0 else f', {plural(K)} under the test condition')]
                    + cells + [n, total(M['coda']['params'])])
    e, neg, par = main_row(out, 'Persistence (u(t) = u(0))')
    rows.append(['Persistence (u(t) = u(0))', 'none'] + e + [neg, par])
    write_table(os.path.join(out, 'few_shot'), ['Method', 'data beyond the 32 training trajectories'] + cols + [NEG, 'parameters'], rows)

    # ---- few_shot_pinn
    pc = [LABEL[s] for s in PINN_SETS]
    rows = []
    for K in (1, 4):
        rows.append([f'PINN, {plural(K)} per test medium', 'error'] + [V[f'pinn_K{K}'][s]['err_10T'] for s in PINN_SETS])
    for K in (1, 4):
        rows.append([f'Finite volumes with the identified mobility, {plural(K)} per test medium', 'error'] + [V[f'classical_K{K}'][s]['err_10T'] for s in PINN_SETS])
    rows.append(['Finite volumes with the true mobility', 'error'] + [V['oracle_true_mobility'][s]['err_10T'] for s in PINN_SETS])
    for K in (1, 4):
        rows.append([f'PINN, {plural(K)} per test medium', 'distance from the finite volumes with the same mobility']
                    + [V[f'pinn_K{K}'][s]['err_vs_classical_10T'] for s in PINN_SETS])
    for K in (1, 4):
        rows.append([f'PINN, {plural(K)} per test medium', NEG] + [str(V[f'pinn_K{K}'][s]['n_neg_traj']) for s in PINN_SETS])
    write_table(os.path.join(out, 'few_shot_pinn'), ['Method', 'quantity'] + pc, rows)

    # ---- few_shot_mobility
    rows = []
    for pool, lab in (('test', 'unseen media'), ('low', 'unseen low-porosity media')):
        for K in (1, 4):
            r = P['mobility_recovery'][f'K{K}'][pool]
            rows.append([lab, str(K), r['rel_l2_median'], r['rel_l2_pooled'], f'{r["log_pearson_median"]:.3f}', f'{r["log_pearson_pooled"]:.3f}', r['log_rmse']])
    write_table(os.path.join(out, 'few_shot_mobility'),
                ['Media', 'trajectories per medium', 'relative L2 error, median over the media', 'relative L2 error, all media',
                 'Pearson r of log M, median over the media', 'Pearson r of log M, all media', 'RMS error of log M'], rows)

    # ---- few_shot_coda
    rows = []
    for m, lab in (('coda', 'CoDA'), ('coda-features', 'CoDA with T and amp as features')):
        for K in (0, 1, 4, 16):
            cells, n = coda_cells(M[m], K)
            rows.append([lab, str(K)] + cells + [n, total(M[m]['params'])])
    cells, n = coda_cells(M['fno-5cond'], 0)
    rows.append(['FNO on the same five conditions, T and amp as features', '0'] + [M['fno-5cond']['sets'][s]['0']['err_10T'] for s in CODA_SETS]
                + [str(max(M['fno-5cond']['sets'][s]['0']['n_neg_traj'] for s in CODA_SETS)), total(M['fno-5cond']['params'])])
    L = C.get('long_adaptation') or []
    if L:
        last = max(x['steps'] for x in L)
        long = {(x['set'], x['K']): x for x in L if x['steps'] == last}
        for K in sorted({k for _, k in long}):
            cells, n = coda_cells(M['coda'], K, long)
            rows.append([f'CoDA, {last} adaptation steps at learning rate {L[0]["lr"]:g}', str(K)] + cells + [n, total(M['coda']['params'])])
    write_table(os.path.join(out, 'few_shot_coda'), ['Method', 'adaptation trajectories'] + cols + [NEG, 'parameters'], rows)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', default=os.path.join('runs', 'porous_media', 'few_shot'))
    p.add_argument('--out', default=os.path.join(RESULTS, 'porous_media'))
    a = p.parse_args()
    print(write(a.runs, a.out))
