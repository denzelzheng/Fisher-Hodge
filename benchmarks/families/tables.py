"""Tables of the family benchmark, written from the evaluation files to results/phosphorylation_family (markdown and csv)."""
import csv
import glob
import json
import os

import numpy as np

from ..common import RESULTS
from . import phosphorylation as P

LABELS = {'family_mobility': 'family model: shared g_θ, Gauss-Newton B, closed-form constants', 'oracle': 'oracle (true B and true mobility law)',
          'mlp': 'functional chart, MLP decoder', 'virial': 'functional chart, virial decoder', 'flux_gnn': 'same encoder, Flux-GNN decoder',
          'chart': 'single-system chart', 'chart-virial': 'single-system chart-virial', 'chart-const-k': 'single-system chart, constant mobility',
          'chart-virial-const-k': 'single-system chart-virial, constant mobility',
          'virial-gauss-newton': 'single-system virial, Gauss-Newton on the derivative residual (no training)', 'crnn_mass_action': 'single-system CRNN (mass action)'}
ORDER = ['family_mobility', 'oracle', 'mlp', 'virial', 'flux_gnn', 'chart', 'chart-const-k', 'chart-virial', 'chart-virial-const-k', 'virial-gauss-newton', 'crnn_mass_action']


# the labels of the ablation runs (functional charts that differ from the main model in one choice)
VARIANT_LABELS = {'nores_virial': ', no residual features', 'res_virial': ', residual features without the Gauss-Newton estimate',
                  'long_virial': ', with g_θ', 'long_mlp': ', with g_θ'}


def _label(dec, refine, variant=''):
    if dec in ('mlp', 'virial'):
        return f'{LABELS[dec]}{variant}, {refine} steps'
    return LABELS[dec]


def _load(out, main, ablation=()):
    """the per-system records of the test files; main: the tags of the functional models of the main tables, ablation: tags of functional
    charts with the mobility network g_theta (labelled as such)"""
    rows = []
    for f in sorted(glob.glob(os.path.join(out, 'eval_*_test_*.json')) + glob.glob(os.path.join(out, 'single_*_test_*.json'))):
        d = json.load(open(f))
        if os.path.basename(f).startswith('eval_') and main is not None and d['tag'] not in main and d['tag'] not in ablation:
            continue
        variant = VARIANT_LABELS.get(d['tag'], ', with g_θ') if d['tag'] in ablation else ''
        for r in d['results']:
            rows.append(dict(r, decoder=d['decoder'], tag=d['tag'], variant=variant))
    return rows


def _fmt(x, digits=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '–'
    if isinstance(x, (int, np.integer)):
        return str(x)
    return f'{x:.{digits}g}' if abs(x) >= 1e-3 or x == 0 else f'{x:.2e}'


def _summary(rs):
    """pooled readouts of a group of per-system records"""
    out = dict(n_systems=len({r['system'] for r in rs}))
    for s in P.TEST_SETS:
        out[f'err_10T/{s}'] = float(np.median([x for r in rs for x in r['sets'][s]['err_10T']]))
        out[f'sigma_relerr/{s}'] = float(np.nanmedian([x for r in rs for x in r['sets'][s]['sigma_relerr']]))
    tot = lambda k: sum(r['sets'][s][k] for r in rs for s in P.TEST_SETS)
    out['against_force_frac'] = tot('ldb_viol') / max(tot('ldb_valid'), 1)
    out['sigma_negative'] = f"{tot('sigma_neg')}/{tot('sigma_samples')}"
    out['bad_trajectories'] = f"{tot('bad_traj')}/{sum(len(r['sets'][s]['err_10T']) for r in rs for s in P.TEST_SETS)}"
    out['time_s'] = float(np.median([r['infer_time_s'] + r['refine_time_s'] for r in rs]))
    return out


def _ctx_key(c):
    return -1 if c == 'short' else int(c)


def _groups(rows, systems=None):
    g = {}
    for r in rows:
        if systems is not None and r['system'] not in systems:
            continue
        g.setdefault((r['decoder'], r.get('variant', ''), r['refine'] if r['refine'] is not None else -1, r['context']), []).append(r)
    key = lambda k: (ORDER.index(k[0]), k[1], k[2], _ctx_key(k[3]))
    return {k: g[k] for k in sorted(g, key=key)}


COLS = ([(f'err_10T/{s}', f'10T error, {s.replace("_", " ")}') for s in P.TEST_SETS]
        + [(f'sigma_relerr/{s}', f'σ error, {s.replace("_", " ")}') for s in P.TEST_SETS]
        + [('against_force_frac', 'flux against true force'), ('sigma_negative', 'samples with σ < 0'),
           ('bad_trajectories', 'trajectories with c < 0 or non-finite'), ('time_s', 'wall time per new system (s)'), ('n_systems', 'systems')])


def _table(groups, title, note):
    lines = [f'### {title}', '', note, '', '| model | context | ' + ' | '.join(c[1] for c in COLS) + ' |',
             '|' + '---|' * (len(COLS) + 2)]
    recs = []
    for (dec, var, ref, ctx), rs in groups.items():
        sm = _summary(rs)
        lab = _label(dec, ref, var)
        lines.append(f'| {lab} | {ctx} | ' + ' | '.join(_fmt(sm[c[0]]) if not isinstance(sm[c[0]], str) else sm[c[0]] for c in COLS) + ' |')
        recs.append(dict(table=title, model=lab, decoder=dec, refine=ref if ref >= 0 else '', context=ctx, **sm))
    return lines, recs


def _pearson(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else float('nan')


def _excess_table(groups, title):
    lines = [f'### {title}', '',
             'Virial coefficients against the true χ1 (B_X,Xp) and χ2 (B_Xp,E) over the systems: Pearson r, RMSE and the slope of the regression of '
             'the predicted on the true value (1 = recovered at full size).  Excess potential of X and Xp on the reference states of the '
             'training-condition test set, pooled over systems: slope of learned on true, Pearson r, RMSE relative to the spread of the true.', '',
             '| model | context | χ1 r | χ1 RMSE | χ1 slope | χ2 r | χ2 RMSE | χ2 slope | excess slope | excess r | excess RMSE / std | systems |',
             '|' + '---|' * 12]
    recs = []
    for (dec, var, ref, ctx), rs in groups.items():
        ex = [r['excess'] for r in rs if r.get('excess')]
        if not ex:
            continue
        row = dict(model=_label(dec, ref, var), context=ctx, n_systems=len(ex))
        for k in ('chi1', 'chi2'):
            if all(f'{k}_pred' in e and k in e for e in ex):
                pr, tr = [e[f'{k}_pred'] for e in ex], [e[k] for e in ex]
                row[f'{k}_r'] = _pearson(pr, tr)
                row[f'{k}_rmse'] = float(np.sqrt(np.mean((np.array(pr) - np.array(tr)) ** 2)))
                row[f'{k}_slope'] = float(np.polyfit(tr, pr, 1)[0])
        row['excess_slope'] = float(np.median([e['slope'] for e in ex]))
        row['excess_r'] = float(np.median([e['pearson'] for e in ex if e['pearson'] is not None]))
        row['excess_rmse_rel'] = float(np.median([e['rmse_rel'] for e in ex]))
        keys = ['chi1_r', 'chi1_rmse', 'chi1_slope', 'chi2_r', 'chi2_rmse', 'chi2_slope', 'excess_slope', 'excess_r', 'excess_rmse_rel']
        lines.append(f'| {row["model"]} | {ctx} | ' + ' | '.join(_fmt(row.get(k)) for k in keys) + f' | {len(ex)} |')
        recs.append(dict(table=title, **row))
    return lines, recs


def _virial_table(groups, title):
    """the recovery of every virial coefficient: pooled over the pairs and the systems, and per pair (Pearson r, RMSE, slope of predicted on true)"""
    pairs = getattr(P, 'PAIRS', ['XX', 'XXp', 'XE', 'XpXp', 'XpE', 'EE'])
    head = ['pooled'] + list(pairs)
    lines = [f'### {title}', '', 'Every coefficient B_ij of the virial form against the true one, over the systems: Pearson r / RMSE / slope of the '
             'regression of the predicted on the true value / its intercept; pooled over all pairs, then per pair.', '',
             '| model | context | ' + ' | '.join(head) + ' | systems |', '|' + '---|' * (len(head) + 3)]
    recs = []
    for (dec, var, ref, ctx), rs in groups.items():
        ex = [r['excess'] for r in rs if r.get('excess') and 'coefficients' in r['excess'] and 'B_true' in r['excess']]
        if not ex:
            continue
        Pr, Tr = np.array([e['coefficients'] for e in ex]), np.array([e['B_true'] for e in ex])
        cells, row = [], dict(table=title, model=_label(dec, ref, var), context=ctx, n_systems=len(ex))
        for k, (a, b) in enumerate([(Pr.ravel(), Tr.ravel())] + [(Pr[:, j], Tr[:, j]) for j in range(Pr.shape[1])]):
            r_, rmse = _pearson(a, b), float(np.sqrt(np.mean((a - b) ** 2)))
            slope, icpt = np.polyfit(b, a, 1) if b.std() > 1e-12 else (float('nan'), float('nan'))
            cells.append(f'{_fmt(r_)} / {_fmt(rmse)} / {_fmt(float(slope))} / {_fmt(float(icpt))}')
            row.update({f'{head[k]}_r': r_, f'{head[k]}_rmse': rmse, f'{head[k]}_slope': float(slope), f'{head[k]}_intercept': float(icpt)})
        lines.append(f'| {row["model"]} | {ctx} | ' + ' | '.join(cells) + f' | {len(ex)} |')
        recs.append(row)
    return lines, recs


def _mobility_table(groups, title):
    """the learned against the true state dependence of the mobility (per hyperedge class the mean is removed)"""
    lines = [f'### {title}', '', 'log k of the model against the log of the true law m_h(c), on the reference states of the training-condition '
             'test set; per hyperedge class the mean over states and hyperedges is removed from both (the class constants absorb it).  '
             'Median over systems of: Pearson r, slope of learned on true, RMSE, and the spread of the true and the learned values.', '',
             '| model | context | r | slope | RMSE | std true | std learned | systems |', '|---|---|---|---|---|---|---|---|']
    recs = []
    for (dec, var, ref, ctx), rs in groups.items():
        mo = [r['excess']['mobility'] for r in rs if r.get('excess') and r['excess'].get('mobility')]
        if not mo:
            continue
        med = lambda k: float(np.median([m[k] for m in mo if m[k] is not None])) if any(m[k] is not None for m in mo) else float('nan')
        row = dict(table=title, model=_label(dec, ref, var), context=ctx, **{k: med(k) for k in ('pearson', 'slope', 'rmse', 'std_true', 'std_model')})
        lines.append(f"| {row['model']} | {ctx} | " + ' | '.join(_fmt(row[k]) for k in ('pearson', 'slope', 'rmse', 'std_true', 'std_model')) + f' | {len(mo)} |')
        recs.append(row)
    return lines, recs


def _latent_map(out, tags):
    """how well a linear map of the code predicts the latent variables (phi, log I): least squares on the codes of the training systems (all 16
    trajectories), R^2 on the test systems per context size"""
    lines, recs = [], []
    for tag in tags:
        f = os.path.join(out, f'codes_{tag}.json')
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        X = lambda rs: np.array([r['code'] + [1.0] for r in rs])
        Y = lambda rs: np.array([[r['params']['phi'], np.log(r['params']['I'])] for r in rs])
        W, *_ = np.linalg.lstsq(X(d['train']), Y(d['train']), rcond=None)
        for ctx in sorted({r['context'] for r in d['test']}, key=_ctx_key):
            rs = [r for r in d['test'] if r['context'] == ctx]
            yp, yt = X(rs) @ W, Y(rs)
            r2 = 1 - ((yp - yt) ** 2).sum(0) / ((yt - yt.mean(0)) ** 2).sum(0)
            lines.append(f'| {tag} | {ctx} | {_fmt(float(r2[0]))} | {_fmt(float(r2[1]))} | {len(rs)} |')
            recs.append(dict(table='latent map', run=tag, context=ctx, r2_phi=float(r2[0]), r2_logI=float(r2[1]), n_systems=len(rs)))
    if lines:
        lines = ['### A linear map of the code to the latent variables', '',
                 'Least squares from the code (and a constant) to (phi, log I), fitted on the 176 training systems with 16 trajectories; R² on the '
                 'test systems.', '', '| run | context | R² phi | R² log I | systems |', '|---|---|---|---|---|'] + lines + ['']
    return lines, recs


def _gate_summary(out):
    """the gate of the shared-mobility family (gate_summary.json, written from the held-out single-system files)"""
    f = os.path.join(out, 'gate_summary.json')
    if not os.path.exists(f):
        return []
    g = json.load(open(f))
    lines = ['### Gate on held-out systems (before any family training)', '',
             'Median over 4 held-out systems of the median 10T error and of the entropy production error over the three test sets; virial '
             'coefficients pooled over the six pairs and the systems: Pearson r / RMSE / slope / intercept; median slope of the learned on the '
             'true mobility law (see the mobility table).', '',
             '| model | context | 10T error | σ error | B r / RMSE / slope / intercept | mobility slope |', '|---|---|---|---|---|---|']
    for k in sorted(g, key=lambda k: (k.split('/')[0], _ctx_key(k.split('/')[1]))):
        v = g[k]
        kind, ctx = k.split('/')
        ms = [m['slope'] for m in v['mobility'] if m]
        lines.append(f"| {LABELS.get(kind, kind)} | {ctx} | {_fmt(v['err_10T'])} | {_fmt(v['sigma_relerr'])} | {_fmt(v['r'])} / {_fmt(v['rmse'])} / "
                     f"{_fmt(v['slope'])} / {_fmt(v['intercept'])} | {_fmt(float(np.median(ms))) if ms else '–'} |")
    f = os.path.join(out, 'oracle_residual.json')
    return lines + ['']


def _gate_section(out):
    """the checks made before any encoder training (held-out training systems): the single-system chart-virial with constant mobility on the
    short context against 16 trajectories, the true virial coefficients with closed-form constants, and the projected derivative residual
    with the true coefficients and with G = 0"""
    lines = []
    fs = sorted(glob.glob(os.path.join(out, 'single_chart-virial-const-k_val_*.json')))
    if fs:
        by = {}
        for f in fs:
            for r in json.load(open(f))['results']:
                e = r['excess']
                by.setdefault(r['context'], []).append((np.median([x for v in r['sets'].values() for x in v['err_10T']]),
                                                        np.sqrt(np.mean((np.array(e['coefficients']) - np.array(e['B_true'])) ** 2))))
        lines += ['### Gate (a): single-system chart-virial with constant mobility, held-out systems', '',
                  'Median over systems of the median 10T error over the three test sets, and of the RMSE of the six virial coefficients.', '',
                  '| context | 10T error | coefficient RMSE | systems |', '|---|---|---|---|']
        for c in sorted(by, key=_ctx_key):
            v = np.array(by[c])
            lines.append(f'| {c} | {_fmt(float(np.median(v[:, 0])))} | {_fmt(float(np.median(v[:, 1])))} | {len(v)} |')
        lines.append('')
    f = os.path.join(out, 'gate_oracle.json')
    if os.path.exists(f):
        g = json.load(open(f))
        by = {}
        for k, v in g.items():
            by.setdefault(k.split('/')[1], []).append(np.median(list(v['err'].values())))
        lines += ['### Gate (b): the true virial coefficients, constants from the closed-form step on the context, held-out systems', '',
                  '| context | median 10T error | largest | systems |', '|---|---|---|---|']
        for c in sorted(by, key=_ctx_key):
            lines.append(f'| {c} | {_fmt(float(np.median(by[c])))} | {_fmt(float(np.max(by[c])))} | {len(by[c])} |')
        lines.append('')
    f = os.path.join(out, 'oracle_residual.json')
    if os.path.exists(f):
        g = json.load(open(f))
        lines += ['### Projected derivative residual on the 16 held-out systems (median)', '',
                  '| coefficients | context | residual |', '|---|---|---|'] + [f"| {k.split('/')[0]} | {k.split('/')[1]} | {_fmt(v['median'])} |" for k, v in g.items()]
        for t in sorted(glob.glob(os.path.join(out, '*.train.json'))):
            d = json.load(open(t))
            h = d['info'].get('history') or []
            if h:
                lines.append(f"| functional run {os.path.basename(t)[:-11]} (last logged held-out value) | 4 | {_fmt(h[-1]['val'])} |")
        lines.append('')
    return lines


def make_tables(out, main=None, ablation=(), name='phosphorylation_family'):
    rows = _load(out, main, ablation)
    dest = os.path.join(RESULTS, name)
    os.makedirs(dest, exist_ok=True)
    single = {r['system'] for r in rows if r['decoder'] not in ('mlp', 'virial', 'flux_gnn', 'family_mobility')}
    note = ('Median over systems and their 4 test trajectories per set (state error of X and Xp at 10T = 200 steps; entropy production error '
            'on t > 0 on the reference states).  Flux against the true force: fraction of hyperedges, pooled over the three sets, every 10th '
            'state of the rollouts.  σ < 0: entropy production with the true force on the rollout states.  Wall time: inference plus '
            'refinement for the functional models, the whole fit for the single-system models.')
    if name == 'phosphorylation_family_mobility':
        md = ['# Family of phosphorylation cycles with latent excess free energies and a shared mobility law', '',
              'As the latent family, and every rate constant is multiplied by m_h(c) = 1 / (1 + s_h / K), s_h the total local density, the same '
              f'law in every system (benchmarks.families.phosphorylation_mobility).  Context: short = the first {getattr(P, "SHORT", 25)} steps '
              'of one trajectory; 1, 4 or 16 = that many trajectories of 100 steps.', '']
    elif name == 'phosphorylation_family':
        md = ['# Family of interacting phosphorylation cycles', '',
              f'Test systems with parameters not seen in training.  Context: the first 1, 4 or 16 of the 16 context trajectories of a system '
              f'(100 steps each, ΔG 1–3).', '']
    else:
        md = ['# Family of phosphorylation cycles with latent excess free energies', '',
              'Every system has a full 3 × 3 virial matrix generated by a crowding fraction and an ionic strength (benchmarks.families.'
              'phosphorylation_latent).  Test systems with latent values and kinetic factors not seen in training.  Context: short = the first '
              f'{getattr(P, "SHORT", 25)} steps of one trajectory; 1, 4 or 16 = that many trajectories of 100 steps (ΔG 1–3).', '']
    setup = []
    for tag in list(main or []) + list(ablation):
        f = os.path.join(out, f'{tag}.train.json')
        if os.path.exists(f):
            t = json.load(open(f))
            a, info = t['args'], t['info']
            setup.append(f"| {tag} | {a['decoder']} | {'none (one constant per class)' if a.get('const_k') else 'g_θ'} | {a['code_dim']} | "
                         f"{'yes' if a.get('neighbours') else 'no'} | {a.get('loss', 'relative')} | {info['steps']} | {info['time_s'] / 60:.0f} | "
                         f"{_fmt(info['history'][-1]['val']) if info.get('history') else '–'} |")
    if setup:
        md += ['### Trained models', '',
               '176 training systems, 16 held out.  Held-out residual: median projected derivative residual of the held-out systems with 4 '
               'context trajectories (for the Flux-GNN decoder, its derivative residual).', '',
               '| run | decoder | mobility network | code dimension | neighbour tokens | loss | steps | minutes | held-out residual |',
               '|---|---|---|---|---|---|---|---|---|'] + setup + ['']
    recs = []
    if single:
        l, r = _table(_groups(rows, single), f'All models on the {len(single)} test systems of the single-system fits', note)
        md += l + ['']
        recs += r
    keep = lambda x: x['decoder'] in ('mlp', 'virial', 'flux_gnn', 'family_mobility') and (not x['variant'] or name != 'phosphorylation_family')
    l, r = _table(_groups([x for x in rows if keep(x)]), 'Functional models on all test systems', note)
    md += l + ['']
    recs += r
    l, r = _excess_table(_groups([x for x in rows if x['decoder'] in ('mlp', 'virial') and not x['variant']]),
                         'Excess free energy, all test systems with a chart decoder')
    md += l + ['']
    recs += r
    if single:
        l, r = _excess_table(_groups([x for x in rows if x['decoder'] not in ('flux_gnn', 'crnn_mass_action')], single),
                             f'Excess free energy on the {len(single)} test systems of the single-system fits')
        md += l + ['']
        recs += r
    tf = os.path.join(out, 'timing_idle.json')
    if os.path.exists(tf):
        t = json.load(open(tf))
        md += ['### Wall time per new system on an otherwise idle GPU (test system 0)', '',
               'The wall times in the tables above were measured while up to twelve jobs shared the GPU.  Here one process ran alone.', '',
               '| model | context | inference (s) | 50 refinement steps (s) | fit from scratch (s) |', '|---|---|---|---|---|']
        for k, v in t.items():
            run, ctx = k.split('/')
            md.append(f"| {run} | {ctx[1:]} | {_fmt(v.get('infer_s'))} | {_fmt(v.get('refine50_s'))} | {_fmt(v.get('fit_s'))} |")
        md.append('')
    if name != 'phosphorylation_family':
        l, r = _virial_table(_groups([x for x in rows if x['decoder'] in ('virial', 'chart-virial', 'chart-virial-const-k', 'virial-gauss-newton', 'family_mobility', 'oracle')]),
                             'Virial coefficients, all test systems')
        md += l + ['']
        recs += r
        l, r = _latent_map(out, [t for t in list(main or []) + list(ablation) if not t.startswith('flux')])
        md += l
        recs += r
        md += _gate_section(out) + _gate_summary(out)
        if name == 'phosphorylation_family_mobility':
            l, r = _mobility_table(_groups(rows), 'Learned against true mobility law, test systems')
            md += l + ['']
            recs += r
    open(os.path.join(dest, 'results.md'), 'w').write('\n'.join(md) + '\n')
    keys = []
    for r in recs:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(dest, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(recs)
    print('\n'.join(md))
    return recs


def make_heldout(out, name='phosphorylation_family'):
    """the design choices on held-out training systems: the refinement learning rate, from the files val_*.json"""
    groups = {}
    for f in sorted(glob.glob(os.path.join(out, 'val_*.json'))):
        d = json.load(open(f))
        lr = d.get('refine_lr') if d['decoder'] != 'flux_gnn' else None
        for r in d['results']:
            key = (d['decoder'], d['tag'], lr if r['refine'] else None, r['refine'], r['context'])
            groups.setdefault(key, []).append(r)
    cols = [(f'err_10T/{s}', f'10T error, {s.replace("_", " ")}') for s in P.TEST_SETS] + [(f'sigma_relerr/{s}', f'σ error, {s.replace("_", " ")}') for s in P.TEST_SETS] + [('n_systems', 'systems')]
    md = ['# Held-out training systems (design choices)', '',
          'Systems held out from training (the last 16 training systems); median over systems and their 4 test trajectories per set.', '',
          '| model | run | refinement lr | context | ' + ' | '.join(c[1] for c in cols) + ' |', '|' + '---|' * (len(cols) + 4)]
    recs = []
    order = lambda k: (ORDER.index(k[0]), k[1], k[3], str(k[2]), _ctx_key(k[4]))
    for key in sorted(groups, key=order):
        dec, tag, lr, ref, ctx = key
        sm = _summary(groups[key])
        md.append(f'| {_label(dec, ref)} | {tag} | {lr if lr is not None else "–"} | {ctx} | ' + ' | '.join(_fmt(sm[c[0]]) for c in cols) + ' |')
        recs.append(dict(model=_label(dec, ref), run=tag, refine_lr=lr, context=ctx, **{c[0]: sm[c[0]] for c in cols}))
    if not recs:                                       # no held-out evaluation files (the design was fixed before training)
        return
    dest = os.path.join(RESULTS, name)
    os.makedirs(dest, exist_ok=True)
    open(os.path.join(dest, 'heldout.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(dest, 'heldout.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    print('\n'.join(md))
