"""Figure of the family benchmark (assets/fig_family.png): interaction coefficients of new systems from single-system fits and from the
family, the learned against the true mobility law, and the rollout error against the amount of data from the new system.

    NC_FAMILY_DATA=... NC_FAMILY_OUT=... python -m scripts.fig_family [--out assets/fig_family.png]

Reads the evaluation files of benchmarks.families.run (family phosphorylation_mobility) and the stored family in NC_FAMILY_OUT.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

INK, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#ffffff'
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
CONTEXTS = ['short', '1', '4', '16']
SET = 'train_conditions'


def _load(pattern, out):
    rows = {}
    for f in glob.glob(os.path.join(out, pattern)):
        for r in json.load(open(f))['results']:
            rows[(r['system'], str(r['context']))] = r
    return rows


def _median_error(rows, context, systems=None):
    rs = [r for (i, c), r in rows.items() if c == context and (systems is None or i in systems)]
    return float(np.median([x for r in rs for x in r['sets'][SET]['err_10T']]))


def mobility_points(out, data, device, systems=4, every=10):
    """learned and true log mobility on the reference states of the test systems, class means removed"""
    from benchmarks.families import phosphorylation_mobility as Mo
    from neuralchart import ChartFamily
    d = Mo.load(data, 'test')
    hg = Mo.hg_of(d['n'])
    fam = ChartFamily.load(os.path.join(out, 'family_g.pt'), hg, device).to(device)
    typ = torch.as_tensor(hg.meta['typ'])
    A, B = [], []
    for i in range(systems):
        chart = fam.infer(Mo.trajectories(d, 'context', i, 'short', device))
        ref = Mo.trajectories(d, SET, i, None, device)
        lm, lt = [], []
        with torch.no_grad():
            for t in range(0, ref.c.shape[1], every):
                c = ref.c[:, t]
                lm.append(torch.log(chart.mobility(c, ref.conditions)).double().cpu())
                lt.append(Mo.mobility_log_factor(hg, c.double().cpu()))
        lm, lt = torch.cat(lm), torch.cat(lt)
        for k in range(int(typ.max()) + 1):
            lm[:, typ == k] -= lm[:, typ == k].mean()
            lt[:, typ == k] -= lt[:, typ == k].mean()
        A.append(lm.reshape(-1).numpy()); B.append(lt.reshape(-1).numpy())
    return np.concatenate(A), np.concatenate(B)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='assets/fig_family.png')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    out, data = os.environ['NC_FAMILY_OUT'], os.environ['NC_FAMILY_DATA']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': 0.8, 'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE})
    fam = _load('eval_family_g_test_*.json', out)
    single = {k: _load(f'single_{k}_test_c*.json', out) for k in ('chart', 'chart-virial', 'crnn_mass_action')}
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.2), gridspec_kw=dict(wspace=0.32))

    # (a) interaction coefficients: single-system fit with 16 trajectories, family with 25 steps of one trajectory
    def coef(rows, context):
        rs = [r for (i, c), r in sorted(rows.items()) if c == context]
        return np.array([r['excess']['B_true'] for r in rs]), np.array([r['excess']['coefficients'] for r in rs])
    t1, p1 = coef(single['chart-virial'], '16')
    t2, p2 = coef(fam, 'short')
    lo, hi = min(t1.min(), t2.min()) - 0.05, max(t1.max(), t2.max()) + 0.05
    ax[0].plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, zorder=1)
    ax[0].scatter(t1.ravel(), p1.ravel(), s=26, color=ORANGE, edgecolor=SURFACE, linewidth=0.6, zorder=2,
                  label='one system alone, 16 trajectories')
    ax[0].scatter(t2[:, :5].ravel(), p2[:, :5].ravel(), s=26, color=BLUE, edgecolor=SURFACE, linewidth=0.6, zorder=3,
                  label='shared mobility law, 25 time steps')
    ax[0].scatter(t2[:, 5], p2[:, 5], s=26, facecolor=SURFACE, edgecolor=BLUE, linewidth=1.0, zorder=3,
                  label='same, the coefficient fixed up to a constant')
    ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi); ax[0].set_aspect('equal')
    ax[0].set_xlabel('true interaction coefficient'); ax[0].set_ylabel('recovered')
    ax[0].set_title('Interaction coefficients of new systems', loc='left', fontsize=11)
    ax[0].legend(frameon=False, fontsize=8.5, loc='upper left', handletextpad=0.3, borderaxespad=0.2)

    # (b) the mobility law
    lm, lt = mobility_points(out, data, a.device)
    idx = np.random.default_rng(0).choice(len(lm), min(4000, len(lm)), replace=False)
    lo, hi = float(lt.min()) - 0.05, float(lt.max()) + 0.05
    ax[1].plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, zorder=1)
    ax[1].scatter(lt[idx], lm[idx], s=7, color=BLUE, alpha=0.35, linewidth=0, zorder=2)
    ax[1].set_xlim(lo, hi); ax[1].set_ylim(lo, hi); ax[1].set_aspect('equal')
    ax[1].set_xlabel('true log mobility (class mean removed)'); ax[1].set_ylabel('learned')
    ax[1].set_title('The shared mobility law', loc='left', fontsize=11)
    slope = float(np.polyfit(lt, lm, 1)[0])
    ax[1].text(0.04, 0.93, f'slope {slope:.3f}', transform=ax[1].transAxes, color=MUTED, fontsize=9)

    # (c) rollout error against the data from the new system
    x = np.arange(len(CONTEXTS))
    series = [('shared mobility law', fam, BLUE, 'o'), ('one system alone', single['chart'], ORANGE, 's'),
              ('one system alone, same model class', single['chart-virial'], AQUA, '^'), ('CRNN', single['crnn_mass_action'], YELLOW, 'D')]
    for name, rows, col, mk in series:
        sys_ = sorted({i for (i, c) in rows if c == '16'})
        y = [_median_error(rows, c, None if rows is fam else sys_) if rows is not fam else _median_error(rows, c, set(range(8))) for c in CONTEXTS]
        ax[2].plot(x, y, color=col, lw=2, marker=mk, ms=6, markeredgecolor=SURFACE, markeredgewidth=1, zorder=3)
        ax[2].text(x[-1] + 0.12, y[-1], name, color=INK, fontsize=8.5, va='center')
    ax[2].set_yscale('log'); ax[2].set_xticks(x)
    ax[2].set_xticklabels(['25 steps', '1 trajectory', '4', '16'])
    ax[2].set_xlim(-0.25, len(x) + 1.35)
    ax[2].set_xlabel('data from the new system'); ax[2].set_ylabel('relative error after 10 training horizons')
    ax[2].set_title('Rollout error on new systems', loc='left', fontsize=11)
    ax[2].grid(axis='y', color=GRID, lw=0.6); ax[2].set_axisbelow(True)
    for s_ in ax:
        s_.tick_params(length=3, width=0.8)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    fig.savefig(a.out, dpi=200, bbox_inches='tight')
    print('saved', a.out, 'mobility slope', slope, 'points', len(lm))


if __name__ == '__main__':
    main()
