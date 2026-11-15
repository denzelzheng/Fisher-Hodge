"""The family benchmark of interacting phosphorylation cycles.

    python -m benchmarks.families.run generate [--n 8]
    python -m benchmarks.families.run train --decoder mlp|virial|flux_gnn --tag NAME [--code_dim 8 --steps 1500]
    python -m benchmarks.families.run evaluate --tag NAME --split test|val [--contexts 1 4 16 --refine 0 50 --systems 0:32]
    python -m benchmarks.families.run single --kind chart|chart-virial|chart-const-k|chart-virial-const-k|crnn_mass_action --context 4 [--systems 0:8]
    python -m benchmarks.families.run timing --main TAG_MLP TAG_VIRIAL --refine_lr 1e-3
    python -m benchmarks.families.run tables --main TAG_MLP TAG_VIRIAL TAG_FLUX [--ablation TAGS]

Every command takes --family phosphorylation (default) or phosphorylation_latent; context sizes are numbers of trajectories or s (the short
context of the latent family).

Data: $NC_FAMILY_DATA (default <repo>/data/phosphorylation_family); outputs: $NC_FAMILY_OUT (default <repo>/runs/phosphorylation_family).
The last N_VAL training systems are held out from training and used for every design choice; the test systems are used only for the final
tables.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from neuralchart.data import Trajectories
from neuralchart.functional import CONTEXT_SIZES, FunctionalChart
from ..common import ROOT
from . import phosphorylation as P
from .evaluate import evaluate_system, excess_readout
from .models import FamilyMobility, FunctionalFluxGNN, fit_single

DATA = os.environ.get('NC_FAMILY_DATA') or os.path.join(ROOT, 'data', 'phosphorylation_family')
OUT = os.environ.get('NC_FAMILY_OUT') or os.path.join(ROOT, 'runs', 'phosphorylation_family')
RESULTS_NAME = dict(phosphorylation='phosphorylation_family', phosphorylation_latent='phosphorylation_family_latent',
                    phosphorylation_mobility='phosphorylation_family_mobility')


def _context(k):
    """a context size of the command line: 's' (the short context) or a number of trajectories"""
    return 'short' if k in ('s', 'short') else int(k)


def _range(s, n):
    a, b = (s or f'0:{n}').split(':')
    return range(int(a), min(int(b), n))


def contexts(d, idx, dev, count=None):
    return [P.trajectories(d, 'context', i, count, dev) for i in idx]


def cmd_train(a, dev, log):
    d = P.load(DATA, 'train')
    N = len(next(iter(d['params'].values())))
    tr_idx = range(N - P.N_VAL) if not a.all_systems else range(N)
    val_idx = range(N - P.N_VAL, N)
    systems = contexts(d, tr_idx, dev)
    val = contexts(d, val_idx, dev, 4)
    hg = P.hg_of(d['n'])
    sizes = CONTEXT_SIZES + (((1, P.SHORT),) if hasattr(P, 'SHORT') else ())
    if a.decoder == 'family_mobility':
        m = FamilyMobility(hg, chemostats=P.known_chem_mu0()).to(dev)
        info = m.fit(systems, steps=a.steps, batch=a.batch, lr=a.lr, seed=a.seed, val=val, val_every=a.val_every, log=log,
                     budget_s=60 * a.budget_min if a.budget_min else None, context_sizes=sizes)
    elif a.decoder == 'flux_gnn':
        c = d['context']
        m = FunctionalFluxGNN(hg, code_dim=a.code_dim, neighbours=a.neighbours, dG_mean=float(c['dG'].mean()), dG_std=float(c['dG'].std()),
                              c_scale=float(c['c'].mean()), residual=a.residual, chemostats=P.known_chem_mu0()).to(dev)
        info = m.fit(systems, steps=a.steps, batch=a.batch, lr=a.lr, seed=a.seed, val=val, val_every=a.val_every, log=log, loss=a.loss,
                     budget_s=60 * a.budget_min if a.budget_min else None, context_sizes=sizes)
    else:
        if a.init:                                     # continue the training of a stored model (a new cosine schedule)
            m = FunctionalChart.load(os.path.join(OUT, f'{a.init}.pt'), hg, dev).to(dev)
        else:
            m = FunctionalChart(hg, chemostats=P.known_chem_mu0(), code_dim=a.code_dim, excess='virial' if a.decoder == 'virial' else True,
                                hidden=a.hidden, neighbours=a.neighbours, material=not a.const_k, residual=a.residual,
                                linearised=a.linearised).to(dev)
        info = m.fit(systems, steps=a.steps, batch=a.batch, lr=a.lr, seed=a.seed, val=val, val_every=a.val_every, log=log, loss=a.loss,
                     budget_s=60 * a.budget_min if a.budget_min else None, context_sizes=sizes)
    m.save(os.path.join(OUT, f'{a.tag}.pt'))
    json.dump(dict(args=vars(a), info=info), open(os.path.join(OUT, f'{a.tag}.train.json'), 'w'), indent=1)


def load_model(tag, hg, dev):
    meta = json.load(open(os.path.join(OUT, f'{tag}.train.json')))
    if meta['args']['decoder'] == 'family_mobility':
        return FamilyMobility.load(os.path.join(OUT, f'{tag}.pt'), hg, dev).to(dev), meta
    if meta['args']['decoder'] == 'flux_gnn':
        return FunctionalFluxGNN.load(os.path.join(OUT, f'{tag}.pt'), hg, dev).to(dev), meta
    return FunctionalChart.load(os.path.join(OUT, f'{tag}.pt'), hg, dev).to(dev), meta


def cmd_evaluate(a, dev, log):
    d = P.load(DATA, 'train' if a.split == 'val' else 'test')
    N = len(next(iter(d['params'].values())))
    idx = list(_range(a.systems, N)) if a.split == 'test' else [i for i in range(N - P.N_VAL, N)][slice(*map(int, (a.systems or f'0:{P.N_VAL}').split(':')))]
    hg = P.hg_of(d['n'])
    model, meta = load_model(a.tag, hg, dev)
    flux = meta['args']['decoder'] == 'flux_gnn'
    refine = [0] if flux or meta['args']['decoder'] == 'family_mobility' else a.refine
    tag = a.out_tag or f'eval_{a.tag}_{a.split}_{idx[0]}_{idx[-1]}'
    res = []
    for i in idx:
        for k in a.contexts:
            tr = P.trajectories(d, 'context', i, k, dev)
            sc = model.infer(tr)
            done = 0
            for r in sorted(refine):
                t0 = time.time()
                if r > done:
                    sc.refine(tr, r - done, lr=a.refine_lr)
                    done = r
                rec = dict(system=i, context=k, refine=r, infer_time_s=sc.info['infer_time_s'],
                           refine_time_s=sc.info.get('refine', {}).get('time_s', 0.0) if r else 0.0,
                           sets=evaluate_system(sc, d, i, dev), excess=excess_readout(sc, d, i, dev))
                res.append(rec)
                e = np.median([x for s in rec['sets'].values() for x in s['err_10T']])
                log(f'{a.tag} system {i} context {k} refine {r}: median 10T error {e:.3e} infer {rec["infer_time_s"]:.2f}s '
                    f'refine {rec["refine_time_s"]:.1f}s eval {time.time() - t0:.1f}s')
                json.dump(dict(tag=a.tag, decoder=meta['args']['decoder'], split=a.split, refine_lr=a.refine_lr, results=res),
                          open(os.path.join(OUT, f'{tag}.json'), 'w'))


def cmd_single(a, dev, log):
    d = P.load(DATA, 'train' if a.split == 'val' else 'test')
    N = len(next(iter(d['params'].values())))
    idx = list(_range(a.systems, N)) if a.split == 'test' else list(range(N - P.N_VAL, N))[slice(*map(int, (a.systems or f'0:{P.N_VAL}').split(':')))]
    chem = P.known_chem_mu0()
    res = []
    for i in idx:
        tr = P.trajectories(d, 'context', i, a.context, dev)
        sc = fit_single(a.kind, tr, d['n'], chem, log=lambda *x: None, seed=a.seed, params=P.system_params(d, i))
        rec = dict(system=i, context=a.context, refine=None, infer_time_s=sc.info['time_s'], refine_time_s=0.0,
                   sets=evaluate_system(sc, d, i, dev), excess=excess_readout(sc, d, i, dev), fit=sc.info)
        res.append(rec)
        e = np.median([x for s in rec['sets'].values() for x in s['err_10T']])
        log(f'{a.kind} system {i} context {a.context}: median 10T error {e:.3e} fit {sc.info["time_s"]:.0f}s')
    json.dump(dict(tag=a.kind, decoder=a.kind, split=a.split, results=res),
              open(os.path.join(OUT, f'single_{a.kind}_{a.split}_c{a.context}_{idx[0]}_{idx[-1]}.json'), 'w'), default=str)


def cmd_timing(a, dev, log):
    """wall time per new system with the GPU otherwise idle, on test system 0: inference (median of three after one warm-up) and 50
    refinement steps of the functional charts in --main for every context of --contexts, and the single-system fits of --timing_kinds on
    the context --context"""
    import torch as T
    d = P.load(DATA, 'test')
    hg = P.hg_of(d['n'])
    out = {}
    for tag in a.main or []:
        m, _ = load_model(tag, hg, dev)
        for k in a.contexts:
            tr = P.trajectories(d, 'context', 0, k, dev)
            ts = []
            for _ in range(4):
                T.cuda.synchronize()
                t0 = time.time()
                sc = m.infer(tr)
                T.cuda.synchronize()
                ts.append(time.time() - t0)
            t0 = time.time()
            if hasattr(sc, 'refine'):
                sc.refine(tr, 50, lr=a.refine_lr)
            T.cuda.synchronize()
            out[f'{tag}/c{k}'] = dict(infer_s=float(np.median(ts[1:])), refine50_s=time.time() - t0 if hasattr(sc, 'refine') else None)
            log(tag, k, out[f'{tag}/c{k}'])
    for kind in a.timing_kinds:
        tr = P.trajectories(d, 'context', 0, a.context, dev)
        t0 = time.time()
        fit_single(kind, tr, d['n'], P.known_chem_mu0(), log=lambda *x: None, params=P.system_params(d, 0))
        out[f'{kind}/c{a.context}'] = dict(fit_s=time.time() - t0)
        log(kind, out[f'{kind}/c{a.context}'])
    json.dump(out, open(os.path.join(OUT, 'timing_idle.json'), 'w'), indent=1)


def cmd_codes(a, dev, log):
    """the codes of a functional model: training systems with all 16 trajectories, test systems with every context size of --contexts"""
    out = {}
    for split in ('train', 'test'):
        d = P.load(DATA, split)
        hg = P.hg_of(d['n'])
        model, _ = load_model(a.tag, hg, dev)
        N = len(next(iter(d['params'].values())))
        for i in range(N):
            for k in ([16] if split == 'train' else a.contexts):
                with torch.no_grad():
                    z = model.encode(P.trajectories(d, 'context', i, k, dev))
                out.setdefault(split, []).append(dict(system=i, context=k, code=[float(x) for x in z.cpu()], params=P.system_params(d, i)))
    json.dump(out, open(os.path.join(OUT, f'codes_{a.tag}.json'), 'w'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--family', default='phosphorylation', choices=['phosphorylation', 'phosphorylation_latent', 'phosphorylation_mobility'])
    p.add_argument('cmd', choices=['generate', 'train', 'evaluate', 'single', 'tables', 'timing', 'codes'])
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--decoder', default='mlp', choices=['mlp', 'virial', 'flux_gnn', 'family_mobility'])
    p.add_argument('--tag', default=None)
    p.add_argument('--out_tag', default=None)
    p.add_argument('--code_dim', type=int, default=8)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--neighbours', action='store_true', help='tokens with neighbour differences')
    p.add_argument('--init', default=None, help='train: continue from this stored functional chart')
    p.add_argument('--residual', action='store_true', help='tokens with what the closed-form step with G = 0 leaves unexplained')
    p.add_argument('--linearised', action='store_true', help='with --residual: shared features from one Gauss-Newton step')
    p.add_argument('--const_k', action='store_true', help='functional chart without g_theta: one mobility constant per class')
    p.add_argument('--steps', type=int, default=1500)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--val_every', type=int, default=100)
    p.add_argument('--loss', default='log', choices=['log', 'relative'])
    p.add_argument('--budget_min', type=float, default=None, help='train: stop after this many minutes (the schedule follows the time)')
    p.add_argument('--all_systems', action='store_true', help='train on the held-out systems too')
    p.add_argument('--split', default='test', choices=['test', 'val'])
    p.add_argument('--systems', default=None, help='a:b, positions in the split (val: positions among the held-out systems)')
    p.add_argument('--contexts', nargs='+', default=['1', '4', '16'], help="numbers of trajectories, or s for the short context")
    p.add_argument('--refine', type=int, nargs='+', default=[0, 50])
    p.add_argument('--refine_lr', type=float, default=1e-4)
    p.add_argument('--kind', default='chart', choices=['chart', 'chart-virial', 'chart-const-k', 'chart-virial-const-k', 'crnn_mass_action',
                                                       'virial-gauss-newton', 'oracle'])
    p.add_argument('--context', default='4')
    p.add_argument('--timing_kinds', nargs='*', default=['chart', 'crnn_mass_action'], help='timing: the single-system fits to time')
    p.add_argument('--main', nargs='*', default=None, help='tables: the tags of the functional models in the main table')
    p.add_argument('--ablation', nargs='*', default=None, help='tables: tags of functional charts with g_theta, shown as an ablation')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    global P
    from . import use
    P = use(a.family)                     # also here: run as a script, this module is __main__ and not the package module
    a.contexts = [_context(k) for k in a.contexts]
    a.context = _context(a.context)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *x: print(*x, flush=True)
    if a.cmd == 'generate':
        return P.generate(DATA, a.n)
    if a.cmd == 'tables':
        from .tables import make_heldout, make_tables
        make_heldout(OUT, RESULTS_NAME[a.family])
        return make_tables(OUT, a.main, a.ablation or (), RESULTS_NAME[a.family])
    dev = torch.device(a.device)
    if dev.type == 'cuda':
        assert torch.cuda.is_available()
    {'train': cmd_train, 'evaluate': cmd_evaluate, 'single': cmd_single, 'timing': cmd_timing, 'codes': cmd_codes}[a.cmd](a, dev, log)


if __name__ == '__main__':
    main()
