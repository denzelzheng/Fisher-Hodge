"""Few-shot PINN baseline of the porous-media benchmark (neuralchart.baselines.pinn).

A PINN is tied to one medium, because the mobility field of a medium is not known.  So it gets what no other model gets:
support trajectories on every test medium (support_training_conditions, support_low_porosity: 4 per medium, 100 steps at
T = 1, amp = 1, with fields U, psi, rho_0 that are not in the test sets; trajectory i is on medium i % 16).
    identify    per medium, from its first K support trajectories: a density network per trajectory and a mobility network
                M_phi(x, y) for the medium, from the cell averages and the residual of the written equation
    pinn        forward PINN with the frozen M_phi for every test trajectory, from its initial cell averages, t in [0, 10]
    classical   the same M_phi solved by the finite volumes of the oracle on the 16 x 16 grid, edge mobilities built from M_phi
                as data.true_edge_mobility builds them from the true pixel mobility
    oracle      the same finite volumes with the true edge mobility
    verify      the written equation against the reference solver on the 64 x 64 grid
Metric of neuralchart.run.evaluate: relative L2 error of the cell averages at step 200, median over the 64 trajectories.

    NEURALCHART_DATA=... python -m benchmarks.porous_media.few_shot_pinn --cmd verify | identify | pinn | classical | oracle | collect
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from neuralchart import fast
from neuralchart.baselines import pinn
from neuralchart.chart import MAX_SUB_EVAL, RTOL, THETA
from neuralchart.diagnostics import relerr_traj
from neuralchart.fit import rollout
from .data import (D, DT, M_FLOOR, NF, POR_LOW, POR_TRAIN, fine_centres, fine_edge_mobility, fine_inputs, geometry, load_raw, make_pool,
                   projector, ref_flux, simulate, true_edge_mobility, truth_mobility_raw)
from .models import oracle

SETS = ['training_conditions', 'temperature_x0.25', 'temperature_x4', 'drive_x4', 'drive_x8', 'low_porosity']
SUPPORT = dict(test='support_training_conditions', low='support_low_porosity')
N_MEDIA, N_REP = 16, 4
HP = dict(nf_rho=8, width_rho=128, depth_rho=4, nf_mob=6, width_mob=64, depth_mob=3, lr=3e-3, lr_mob=0.1, lr_final=1e-2,
          iters_id=12000, warm_id=3000, tc_id=0.25, n_t=4, n_col=2048, lam=1e-2, log_every=500,
          lr_fw=1e-3, iters_fw=1000, tc_fw=0.0, n_ic=2048, lam_ic=100.0,
          windows=[0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10])
STEP = dict(dt_max=DT / 8, theta0=THETA, theta1=THETA, max_sub=MAX_SUB_EVAL, t_tol=1e-9)


def support(pool, reps, device):
    """the support trajectories of the repetitions reps on every medium of a pool, medium-major (G = 16 len(reps))"""
    d = load_raw('porous_media', sets=[SUPPORT[pool]])[SUPPORT[pool]]
    idx = torch.tensor([m + N_MEDIA * r for m in range(N_MEDIA) for r in reps])
    return {k: d[k][idx].to(device) for k in ('rho', 'Upar', 'Ppar', 'T', 'amp', 'med')}, idx


def test_set(name, device, idx=None):
    d = load_raw('porous_media', sets=[name])[name]
    idx = torch.arange(len(d['med'])) if idx is None else idx
    return dict({k: d[k][idx].to(device) for k in ('rho', 'Upar', 'Ppar', 'T', 'amp', 'med')}, pool=d['pool'])


def holdout_idx():
    """the fourth support trajectory of every medium (development only)"""
    return torch.arange(N_MEDIA) + N_MEDIA * (N_REP - 1)


def load_mobility(path, device):
    ck = torch.load(path, map_location=device)
    hp = ck['hp']
    mob = pinn.Mobility(N_MEDIA, hp['nf_mob'], hp['width_mob'], hp['depth_mob']).to(device)
    mob.load_state_dict(ck['state'])
    return mob.requires_grad_(False), ck


@torch.no_grad()
def edge_mobility(mob, disc):
    """M_phi at the 64 x 64 pixel centres -> edge mobilities of the discretisation as data.true_edge_mobility, (16, H)"""
    c = fine_centres(disc.dev).float()
    M = mob(c[None].expand(N_MEDIA, -1, -1)).double()
    return true_edge_mobility(M.transpose(1, 2).reshape(N_MEDIA, 2, NF, NF), disc.g)


def recovery(Me, Mt):
    """relative L2 error of the edge mobility and Pearson r of its logarithm, per medium (16,) and pooled"""
    rel = torch.linalg.vector_norm(Me - Mt, dim=1) / torch.linalg.vector_norm(Mt, dim=1)
    a, b = torch.log(Me), torch.log(Mt)
    r = lambda x, y: (((x - x.mean(-1, keepdim=True)) * (y - y.mean(-1, keepdim=True))).sum(-1)
                      / (x.std(-1, unbiased=False) * y.std(-1, unbiased=False) * x.shape[-1]))
    return dict(rel_l2_per_medium=rel.tolist(), rel_l2_median=float(rel.median()), rel_l2_pooled=float(torch.linalg.vector_norm(Me - Mt) / torch.linalg.vector_norm(Mt)),
                log_pearson_per_medium=r(a, b).tolist(), log_pearson_median=float(r(a, b).median()),
                log_pearson_pooled=float(r(a.reshape(1, -1), b.reshape(1, -1))[0]), log_rmse=float(((a - b) ** 2).mean().sqrt()))


def scores(R, Y, t_s, extra=None):
    """the core metrics of neuralchart.run.evaluate from the cell averages R, Y (B, S + 1, V)"""
    R, Y = R.double().cpu(), Y.double().cpu()
    B = R.shape[0]
    e = relerr_traj(R, Y).numpy()
    fin = torch.isfinite(R.reshape(B, -1)).all(1)
    return dict(err_10T=float(np.median(e[:, -1])), err_10T_mean=float(np.mean(e[:, -1])), err_10T_per_traj=e[:, -1].tolist(),
                err_curve=np.median(e, 0)[::10].tolist(), n_traj=B, n_blown=int((~fin).sum()),
                n_neg_traj=int((torch.nan_to_num(R, nan=0.0) < 0).reshape(B, -1).any(1).sum()), min_value=float(np.nanmin(R.numpy())),
                time_s=t_s, **(extra or {}))


def out_dir(a):
    os.makedirs(a.out, exist_ok=True)
    return a.out


# ------------------------------------------------------------------------------------------ commands
def cmd_identify(a, hp, dev, log):
    reps = list(range(a.K)) if a.reps is None else a.reps
    d, idx = support(a.pool, reps, dev)
    log(f'identify pool {a.pool} support trajectories {idx.tolist()} hp {json.dumps(hp)}')
    rho, mob, rec = pinn.identify(d['rho'], d['Upar'], d['Ppar'], d['T'], d['amp'], N_MEDIA, DT, hp, log, a.seed)
    npar = lambda m, G: sum(p.numel() for p in m.parameters()) // G
    rec.update(pool=a.pool, reps=reps, support_idx=idx.tolist(), params_density_per_traj=npar(rho, len(idx)), params_mobility_per_medium=npar(mob, N_MEDIA))
    torch.save(dict(hp=hp, state=mob.state_dict(), record=rec), os.path.join(out_dir(a), f'mob_{a.tag}.pt'))
    json.dump(dict(hp=hp, **rec), open(os.path.join(out_dir(a), f'identify_{a.tag}.json'), 'w'))


def _fv(sd, Me, dev):
    """finite volumes of the oracle with edge mobilities Me (B, H) on a set loaded by the Task"""
    sd['drive']['mtrue'] = Me
    m = oracle(sd['mesh'].hg(), None).to(dev)
    fast.accelerate(m, control='sample_err', rtol=RTOL, precision='fp32', step=STEP)
    t0 = time.time()
    with torch.no_grad():
        R, ns, _ = rollout(m, sd['drive'], sd['c'][:, 0], sd['c'].shape[1] - 1, DT)
    return R, ns, time.time() - t0


def _task_set(task, name, dev, idx=None):
    sd = task.load(name, dev)
    if idx is not None:
        sd.update(c=sd['c'][idx.to(dev)], med=sd['med'][idx], drive={k: v[idx.to(dev)] for k, v in sd['drive'].items()})
    return sd


def cmd_finite_volumes(a, hp, dev, log):
    """classical (a.mob given) or oracle (true mobility)"""
    from neuralchart.run import get_task
    task = get_task('porous_media')
    res, mobs = dict(rtol=RTOL), {}
    sets = [(SUPPORT[p], holdout_idx()) for p in a.pools] if a.holdout else [(s, None) for s in a.sets]
    for name, idx in sets:
        sd = _task_set(task, name, dev, idx)
        disc, pool = sd['mesh'], sd['pool']
        if a.mob:
            path = a.mob.replace('{pool}', pool)
            if path not in mobs:
                Me = edge_mobility(load_mobility(path, dev)[0], disc)
                mobs[path] = Me
                if not a.holdout:
                    res.setdefault('recovery', {})[pool] = recovery(Me, disc.mtrue[pool].double())
                    log(f'{path}: mobility recovery rel L2 median {res["recovery"][pool]["rel_l2_median"]:.3f} log-Pearson median {res["recovery"][pool]["log_pearson_median"]:.3f}')
            Me = mobs[path][sd['med'].to(dev)]
        else:
            Me = disc.mtrue[pool][sd['med'].to(dev)].double()
        R, ns, ts = _fv(sd, Me, dev)
        res[name] = scores(R, sd['c'], ts, dict(substeps_per_DT=ns))
        log(f'[{name}] 10T {res[name]["err_10T"]:.4g} blown {res[name]["n_blown"]} negative {res[name]["n_neg_traj"]} substeps/DT {ns:.1f} {ts:.0f}s')
    json.dump(res, open(os.path.join(out_dir(a), f'{a.tag}.json'), 'w'))


def cmd_pinn(a, hp, dev, log):
    """forward PINN; all sets of one call train together as one stack of networks"""
    parts, mobs = [], {}
    sets = [(SUPPORT[p], holdout_idx()) for p in a.pools] if a.holdout else [(s, None) for s in a.sets]
    for name, idx in sets:
        d = test_set(name, dev, idx)
        path = a.mob.replace('{pool}', d['pool'])
        if path not in mobs:
            mobs[path] = load_mobility(path, dev)[0]
        parts.append((name, d, mobs[path].take(d['med'])))
    cat = lambda k: torch.cat([p[1][k] for p in parts])
    mob = pinn.Mobility.cat([p[2] for p in parts])
    c = cat('rho')
    nst = c.shape[1] - 1
    windows = [w for w in hp['windows'] if w <= nst * DT + 1e-9]
    log(f'forward PINN sets {[p[0] for p in parts]} trajectories {c.shape[0]} windows {windows} hp {json.dumps(hp)}')
    t0 = time.time()
    R, rec = pinn.forward(mob, c[:, 0], cat('Upar'), cat('Ppar'), cat('T'), cat('amp'), windows, DT, hp, log, a.seed)
    ts = time.time() - t0
    G = c.shape[0]
    res, i = dict(windows=rec, time_s=ts, params_density_per_traj=sum(p.numel() for p in pinn.Density(1, hp['nf_rho'], hp['width_rho'], hp['depth_rho']).parameters())), 0
    from neuralchart.run import get_task
    task = get_task('porous_media')
    for (name, idx), (_, d, _) in zip(sets, parts):
        B = d['rho'].shape[0]
        sd = _task_set(task, name, dev, idx)
        Rfv = _fv(sd, edge_mobility(mobs[a.mob.replace('{pool}', d['pool'])], sd['mesh'])[sd['med'].to(dev)], dev)[0]
        efv = relerr_traj(R[i:i + B, -1:].double().cpu(), Rfv[:, -1:].double().cpu())[:, 0].numpy()
        res[name] = scores(R[i:i + B], c[i:i + B], ts * B / G, dict(res_mse_last_window_per_traj=rec[-1]['res_mse_per_traj'][i:i + B],
                                                                       res_mse_per_window_median=[float(np.median(w['res_mse_per_traj'][i:i + B])) for w in rec],
                                                                       err_vs_classical_10T=float(np.median(efv)), err_vs_classical_10T_per_traj=efv.tolist()))
        log(f'[{name}] 10T {res[name]["err_10T"]:.4g} against the finite volumes with the same mobility {res[name]["err_vs_classical_10T"]:.4g} '
            f'blown {res[name]["n_blown"]} negative {res[name]["n_neg_traj"]}')
        i += B
    json.dump(dict(hp=hp, **res), open(os.path.join(out_dir(a), f'{a.tag}.json'), 'w'))


def spectral(f):
    """the trigonometric interpolant of fields f (G, C, NF, NF) on the pixel centres (Nyquist modes dropped): xy (G, P, 2) -> (G, P, C)"""
    k = torch.fft.fftfreq(NF, 1.0 / NF, device=f.device, dtype=f.dtype)
    keep = (k.abs() < NF // 2)
    ky, kx = torch.meshgrid(k[keep], k[keep], indexing='ij')
    c0 = 0.5 / NF
    fh = (torch.fft.fft2(f) / NF ** 2)[..., keep, :][..., keep]
    fh = fh * torch.exp(-2j * np.pi * (kx + ky) * c0)                          # pixel centres at (k + 0.5) / NF
    A, Bm = fh.real.flatten(-2), fh.imag.flatten(-2)
    kx, ky = kx.reshape(-1), ky.reshape(-1)

    def ev(xy):
        ph = 2 * np.pi * (xy[..., 0:1] * kx + xy[..., 1:2] * ky)             # (G, P, modes)
        return torch.einsum('gpm,gcm->gpc', torch.cos(ph), A) - torch.einsum('gpm,gcm->gpc', torch.sin(ph), Bm)
    return ev


def cmd_verify(a, hp, dev, log):
    """(1) the reference fine density after 10 steps for 8 trajectories of training_conditions (pool test), drive x8 and
    temperature x0.25, and 8 of low_porosity; the solver's rate of change against the right-hand side of the written equation
    evaluated by pinn.pde_terms (automatic differentiation) on the trigonometric interpolants of the fine density and of the
    pixel mobility, at 1024 random pixel centres; also with deliberately wrong signs.  (2) the projected re-simulation equals
    the stored data."""
    torch.set_default_dtype(torch.float64)
    meta = load_raw('porous_media', sets=[])['meta']
    pools = dict(test=make_pool(7002, 16, 4, POR_TRAIN), low=make_pool(7003, 16, 4, POR_LOW))
    out = {}
    for name, pool, T, amp in [('training_conditions', 'test', 1.0, 1.0), ('drive_x8', 'test', 1.0, 8.0), ('temperature_x0.25', 'test', 0.25, 1.0),
                               ('low_porosity', 'low', 1.0, 1.0)]:
        p = pools[pool]
        sel = np.arange(8)
        chi = torch.as_tensor(p['pore'], dtype=torch.float64, device=dev)
        Mpix = meta['C'] * truth_mobility_raw(chi) + M_FLOOR
        U, dpsi, r0 = fine_inputs(dict(p, Upar=p['Upar'][sel], Ppar=p['Ppar'][sel], Rpar=p['Rpar'][sel]), dev)
        med = torch.as_tensor(p['med'][sel], device=dev)
        Tt = torch.full((8,), T, device=dev); At = torch.full((8,), amp, device=dev)
        Rs, _, rf, ns = simulate(r0, fine_edge_mobility(Mpix)[med], U, dpsi, Tt, At, False, 10, [projector(geometry('g16', dev))])
        stored = load_raw('porous_media', sets=[name])[name]['rho'][sel, :11].double()
        kk = D * NF * NF * T * fine_edge_mobility(Mpix)[med]
        rate = ref_flux(rf, kk, U / T, amp * dpsi / T, False)[0]
        g = torch.Generator().manual_seed(0)
        pix = torch.randperm(NF * NF, generator=g)[:1024].to(dev)
        xy = fine_centres(dev)[pix][None].expand(8, -1, -1)
        X = torch.cat([xy, torch.zeros_like(xy[..., :1])], -1)
        rho_s, mob_s = spectral(rf[:, None]), spectral(Mpix[med])
        Up, Pp = (torch.as_tensor(p[k][sel], device=dev) for k in ('Upar', 'Ppar'))
        target = rate.reshape(8, -1)[:, pix]
        rel = lambda rhs: float((torch.linalg.vector_norm(target - rhs, dim=1) / torch.linalg.vector_norm(target, dim=1)).median())
        run = lambda Uq, Pq, A_: pinn.pde_terms(lambda X_: rho_s(X_[..., :2])[..., 0], mob_s, X, Uq, Pq, Tt, A_, 1.0)[2].detach()
        flipU = Up.clone(); flipU[..., 2] *= -1
        out[name] = dict(rel_residual_median=rel(run(Up, Pp, At)), rel_residual_drive_sign_flipped=rel(run(Up, Pp, -At)),
                         rel_residual_potential_sign_flipped=rel(run(flipU, Pp, At)), rel_residual_no_drive=rel(run(Up, Pp, 0 * At)),
                         interp_rel_err_rho=float((torch.linalg.vector_norm(rho_s(xy)[..., 0] - rf.reshape(8, -1)[:, pix]) / torch.linalg.vector_norm(rf.reshape(8, -1)[:, pix]))),
                         resim_vs_stored_max_abs=float((Rs[0] - stored.to(dev)).abs().max()), t=10 * DT, ns_per_DT=ns)
        log(name, json.dumps(out[name]))
    json.dump(out, open(os.path.join(out_dir(a), 'verify.json'), 'w'), indent=1)


def cmd_collect(a, hp, dev, log):
    """results.json from the run files of the final protocol"""
    o = a.out
    L = lambda f: json.load(open(os.path.join(o, f))) if os.path.exists(os.path.join(o, f)) else None
    keep = ('err_10T', 'err_10T_mean', 'err_10T_per_traj', 'n_traj', 'n_blown', 'n_neg_traj', 'min_value', 'time_s', 'err_curve',
            'substeps_per_DT', 'res_mse_last_window_per_traj', 'res_mse_per_window_median', 'err_vs_classical_10T', 'err_vs_classical_10T_per_traj')
    res = dict(metric='relative L2 error of the 16 x 16 cell averages at step 200 (t = 10), median over the trajectories', variants={})
    for K in (1, 4):
        pv = {}
        for f in sorted(glob.glob(os.path.join(o, f'pinn_K{K}_*.json'))):
            r = json.load(open(f))
            pv.setdefault('runs', []).append(dict(file=os.path.basename(f), time_s=r['time_s'], windows=r['windows']))
            pv['params_density_per_traj'] = r['params_density_per_traj']
            pv['hp'] = r['hp']
            for s in SETS:
                if s in r:
                    pv[s] = {k: v for k, v in r[s].items() if k in keep}
        res['variants'][f'pinn_K{K}'] = pv
        cl = L(f'classical_K{K}.json')
        if cl:
            res['variants'][f'classical_K{K}'] = dict({s: {k: v for k, v in cl[s].items() if k in keep} for s in SETS if s in cl}, rtol=cl['rtol'])
            res.setdefault('mobility_recovery', {})[f'K{K}'] = cl['recovery']
        for pool in ('test', 'low'):
            idf = L(f'identify_{pool}_K{K}.json')
            if idf:
                res.setdefault('identification', {})[f'{pool}_K{K}'] = {k: idf[k] for k in ('time_s', 'support_idx', 'params_density_per_traj',
                                                                                          'params_mobility_per_medium', 'final_data_mse', 'final_res_mse', 'hp')}
    orc = L('oracle.json')
    if orc:
        res['variants']['oracle_true_mobility'] = dict({s: {k: v for k, v in orc[s].items() if k in keep} for s in SETS if s in orc}, rtol=orc['rtol'])
    res['verification'] = L('verify.json')
    res['development'] = L('development.json')
    json.dump(res, open(os.path.join(o, 'results.json'), 'w'), indent=1)
    for v, r in res['variants'].items():
        log(f'{v:22s}' + ' '.join(f'{s}={r[s]["err_10T"]:.3f}' if s in r else f'{s}=--' for s in SETS))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cmd', required=True, choices=['verify', 'identify', 'pinn', 'classical', 'oracle', 'collect'])
    p.add_argument('--pool', default='test', choices=['test', 'low'])
    p.add_argument('--pools', nargs='*', default=['test'], help='--holdout: the pools whose fourth support trajectories are predicted')
    p.add_argument('--K', type=int, default=4)
    p.add_argument('--reps', type=int, nargs='*', default=None, help='identify: the support repetitions used (default: the first K)')
    p.add_argument('--mob', default=None, help='mobility file; {pool} is replaced by the pool of the set')
    p.add_argument('--sets', nargs='*', default=SETS)
    p.add_argument('--holdout', action='store_true', help='predict the fourth support trajectory of every medium (development)')
    p.add_argument('--hp', nargs='*', default=[], help='overrides key=value')
    p.add_argument('--tag', default='run')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=os.path.join('runs', 'porous_media', 'few_shot', 'pinn'))
    p.add_argument('--device', default='cuda')
    a = p.parse_args(argv)
    hp = dict(HP)
    for kv in a.hp:
        k, v = kv.split('=', 1)
        hp[k] = json.loads(v)
    logf = open(os.path.join(out_dir(a), f'{a.cmd}_{a.tag}.log'), 'w')

    def log(*x):
        s = ' '.join(str(y) for y in x); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    if a.cmd == 'oracle':
        a.mob = None
    dict(verify=cmd_verify, identify=cmd_identify, pinn=cmd_pinn, classical=cmd_finite_volumes, oracle=cmd_finite_volumes, collect=cmd_collect)[a.cmd](a, hp, a.device, log)


if __name__ == '__main__':
    main()
