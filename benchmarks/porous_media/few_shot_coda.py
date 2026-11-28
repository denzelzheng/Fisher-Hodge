"""Few-shot adaptation to new conditions on porous media: CoDA (neuralchart.baselines.coda) on the FNO next-step backbone.

Training: five environments (T, amp) = (1, 1), (0.5, 1), (2, 1), (1, 0.5), (1, 2) on the 32 training media (sets train,
train_T0.5, train_T2, train_amp0.5, train_amp2; 160 trajectories of 100 steps), the rollout loss of neuralchart.fit.train.
CoDA does not see T and amp: the inputs are rho, U and psi (z-scored with the training scalars, psi without the amplitude)
and the 6 descriptors; coda-features adds T and amp.  At a test condition a new context is fitted on the first K
trajectories of support_<condition> (100 steps, new U, psi, rho_0 on the 16 test media), then the 64 test trajectories are
rolled out for 200 steps; K = 0 keeps the context of (1, 1).  Sets at the training conditions use the context of (1, 1).
fno-5cond is the FNO of models.FNOOp (T and amp as features) trained on the same five environments.

    python -m benchmarks.porous_media.few_shot_coda --stage prelim --holdout train_amp2     # train without (1, 2)
    python -m benchmarks.porous_media.few_shot_coda --stage sweep --holdout train_amp2 --ks 1 4 16   # adapt to it
    python -m benchmarks.porous_media.few_shot_coda --stage final --model coda --adapt-lr 1e-3 --adapt-steps 100
    python -m benchmarks.porous_media.few_shot_coda --stage long                            # longer adaptation of the final model
    python -m benchmarks.porous_media.few_shot_coda --stage collect
The learning rate and the number of steps of the adaptation are the pair with the smallest validation error in the sweep.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from neuralchart.baselines.coda import CoDA, adapt, fit
from neuralchart.diagnostics import relerr_traj
from neuralchart.fit import rollout
from neuralchart.model import Context
from neuralchart.run import get_task
from ..common import check_gpu
from .data import DT
from .models import FNO2d, FNOOp

ENVS = [('train', 1.0, 1.0), ('train_T0.5', 0.5, 1.0), ('train_T2', 2.0, 1.0), ('train_amp0.5', 1.0, 0.5), ('train_amp2', 1.0, 2.0)]
ADAPTED = ['temperature_x0.25', 'temperature_x4', 'drive_x4', 'drive_x8']
AT_TRAINING = ['training_conditions', 'low_porosity', 'grid32']
KS = [0, 1, 4, 16]
HP = dict(d_xi=2, norm='l1', lam_xi=1e-4, lam_omega=1e-6, iters=4000, batch=8, lr=1e-3, kmin=4, kmax=20, seed=0)
PRELIM_LR, PRELIM_STEPS, PRELIM_KS = (1e-3, 1e-2, 1e-1), (100, 250, 500, 1000), (1, 4, 16)
LONG = dict(lr=1e-2, steps=(100, 250, 500, 1000), ks=(4, 16))
OUT = os.path.join('runs', 'porous_media', 'few_shot', 'coda')


def cond_channels(F, norm, features):
    """grid inputs (B, C, n, n): U and psi (z-scored with training scalars, psi without amp), 6 descriptors; features: T, amp"""
    U = F['U']; one = torch.ones_like(U)
    ch = [(U - norm['U'][0]) / norm['U'][1], (F['psin'] - norm['psi'][0]) / norm['psi'][1]]
    ch += [F['T'][:, None] * one, F['amp'][:, None] * one] if features else []
    c = torch.cat([torch.stack(ch, -1), F['ndesc'].transpose(1, 2)], -1)
    n = int(round(c.shape[1] ** 0.5))
    return c.transpose(1, 2).reshape(c.shape[0], c.shape[-1], n, n).float()


class CoDAOp(torch.nn.Module):
    """residual next-step map rho_{t+DT} = rho_t + FNO_{theta_c + W xi_e}([rho_t, inputs]) on n x n grids (any n); the
    environment of each trajectory is drive['env'] (-1: the adapted context)"""
    def __init__(s, norm, n_env, d_xi, features=False):
        super().__init__()
        s.norm, s.features = norm, features
        s.coda = CoDA(FNO2d(1 + 8 + 2 * features), n_env, d_xi)

    def prepare(s, drive):
        return Context(cond=cond_channels(drive, s.norm, s.features), xi=s.coda.context(drive['env']))

    def context(s, drive):
        return drive if isinstance(drive, Context) else s.prepare(drive)

    def advance(s, c, drive, Dt, **kw):
        ctx = s.context(drive)
        n = ctx['cond'].shape[-1]
        r = c.reshape(-1, n, n)
        return (r + s.coda(torch.cat([r[:, None], ctx['cond']], 1), ctx['xi'])).reshape(c.shape), 1


def f32(sd):
    return dict(sd, c=sd['c'].float(), drive={k: (v.float() if v.is_floating_point() else v) for k, v in sd['drive'].items()})


def with_env(sd, env):
    sd = dict(sd, drive=dict(sd['drive']))
    sd['drive']['env'] = torch.full((sd['c'].shape[0],), env, dtype=torch.long, device=sd['c'].device)
    return sd


def subset(sd, idx):
    return dict(sd, c=sd['c'][idx], drive={k: v[idx] for k, v in sd['drive'].items()})


def concat(parts):
    return dict(c=torch.cat([p['c'] for p in parts]), drive={k: torch.cat([p['drive'][k] for p in parts]) for k in parts[0]['drive']})


def training_data(task, device, envs):
    return concat([with_env(f32(task.load(name, device)), i) for i, (name, _, _) in enumerate(envs)])


@torch.no_grad()
def scores(model, sd, steps=None):
    """the benchmark readout of neuralchart.run.evaluate: median relative L2 error at the last step, per trajectory, negative and
    blown-up trajectories"""
    Y = sd['c'] if steps is None else sd['c'][:, :steps + 1]
    R, _, _ = rollout(model, sd['drive'], Y[:, 0], Y.shape[1] - 1, DT)
    R, Yc = R.double().cpu(), Y.double().cpu()
    e = relerr_traj(R, Yc).numpy()
    B = Y.shape[0]
    return dict(err_10T=float(np.median(e[:, -1])), err_10T_per_traj=e[:, -1].tolist(), n_blown=int((~torch.isfinite(R.reshape(B, -1)).all(1)).sum()),
                n_neg_traj=int((torch.nan_to_num(R, nan=0.0) < 0).reshape(B, -1).any(1).sum()))


def train_coda(task, device, envs, features, log):
    norm = task._norm(device)['norm']
    torch.manual_seed(HP['seed']); np.random.seed(HP['seed'])
    model = CoDAOp(norm, len(envs), HP['d_xi'], features).to(device)
    tr = training_data(task, device, envs)
    c = model.coda
    params = c.shared_parameters() + c.decoder_parameters() + [c.contexts]
    log(f'CoDA features={features} envs {[e[0] for e in envs]} params {c.counts()}')
    info = fit(model, tr, params, HP['iters'], HP['seed'], DT, reg=lambda: c.regulariser(HP['lam_xi'], HP['lam_omega'], HP['norm']),
               batch=HP['batch'], lr=HP['lr'], kmin=HP['kmin'], kmax=HP['kmax'], log=log)
    log(f'trained in {info["time_s"]:.0f}s, contexts {c.contexts.detach().cpu().tolist()}')
    return model, info


def prelim(task, device, holdout, out, log):
    """CoDA on the training environments without `holdout`; weights to prelim_<holdout>.pt"""
    model, info = train_coda(task, device, [e for e in ENVS if e[0] != holdout], False, log)
    torch.save(model.state_dict(), os.path.join(out, f'prelim_{holdout}.pt'))
    json.dump(dict(holdout=holdout, train_time_s=info['time_s'], hyper=HP), open(os.path.join(out, f'prelim_{holdout}.json'), 'w'), indent=1)


def sweep(task, device, holdout, out, log, ks=PRELIM_KS):
    """adaptation of the prelim model to `holdout` on its first K trajectories, validated on its trajectories 16..31 (100 steps),
    for every learning rate of PRELIM_LR, read after every number of steps of PRELIM_STEPS"""
    norm = task._norm(device)['norm']
    model = CoDAOp(norm, len(ENVS) - 1, HP['d_xi']).to(device)
    model.load_state_dict(torch.load(os.path.join(out, f'prelim_{holdout}.pt'), map_location=device))
    model.eval()
    ho = with_env(f32(task.load(holdout, device)), -1)
    val = subset(ho, torch.arange(16, 32, device=device))
    rec = json.load(open(os.path.join(out, f'prelim_{holdout}.json')))
    rec.update(val='trajectories 16..31 of the held-out environment, 100 steps, median relative L2 error at the last step', grid=[])
    model.coda.xi_new.data.copy_(model.coda.contexts.data[0])
    rec['K0'] = scores(model, val)['err_10T']
    log(f'holdout {holdout} K 0 (context of (1, 1)) val {rec["K0"]:.4g}')
    for K in ks:
        sup = subset(ho, torch.arange(K, device=device))
        for lr in PRELIM_LR:
            def readout(n):
                e = scores(model, val)['err_10T']
                xi = model.coda.xi_new.detach().cpu().tolist()
                rec['grid'].append(dict(K=K, lr=lr, steps=n, val_err=e, xi=xi))
                log(f'holdout {holdout} K {K} lr {lr:g} steps {n} val {e:.4g} xi {np.round(xi, 4).tolist()}')
            adapt(model, model.coda, sup, max(PRELIM_STEPS), lr, HP['seed'], DT, HP['lam_xi'], HP['batch'], at=PRELIM_STEPS, callback=readout)
    json.dump(rec, open(os.path.join(out, f'sweep_{holdout}_K{"-".join(map(str, ks))}.json'), 'w'), indent=1)


def final_coda(task, device, name, out, steps, lr, log):
    model, info = train_coda(task, device, ENVS, name == 'coda-features', log)
    torch.save(model.state_dict(), os.path.join(out, f'{name}.pt'))
    c = model.coda
    res = dict(model=name, params=c.counts(), train_time_s=info['time_s'], final_train_loss=info['final_loss'],
               hyper=dict(HP, adapt_steps=steps, adapt_lr=lr, adapt_batch=HP['batch'], adapt_loss='training rollout loss + lam_xi |xi|^2',
                          adapt_init='0', K_support='first K trajectories by index'),
               contexts_train={e[0]: v for e, v in zip(ENVS, c.contexts.detach().cpu().tolist())}, sets={}, adaptation={})
    for s in AT_TRAINING:
        sd = with_env(f32(task.load(s, device)), 0)
        res['sets'][s] = {'0': scores(model, sd)}
        log(f'[{s}] K 0 10T {res["sets"][s]["0"]["err_10T"]:.4g}')
    for s in ADAPTED:
        sd = with_env(f32(task.load(s, device)), -1)
        sup_all = with_env(f32(task.load('support_' + s, device)), -1)
        res['sets'][s], res['adaptation'][s] = {}, {}
        for K in KS:
            if K == 0:
                c.xi_new.data.copy_(c.contexts.data[0])
                a = dict(time_s=0.0, xi=c.xi_new.detach().cpu().tolist())
            else:
                a = adapt(model, c, subset(sup_all, torch.arange(K, device=device)), steps, lr, HP['seed'], DT, HP['lam_xi'], HP['batch'])
            res['sets'][s][str(K)] = scores(model, sd)
            res['adaptation'][s][str(K)] = dict(time_s=a['time_s'], xi=a['xi'])
            log(f'[{s}] K {K} 10T {res["sets"][s][str(K)]["err_10T"]:.4g} xi {np.round(a["xi"], 4).tolist()} adapt {a["time_s"]:.0f}s')
    return res


def final_fno(task, device, out, log):
    """models.FNOOp (T and amp as features) on the five environments with neuralchart.fit.train"""
    from neuralchart.fit import train
    norm = task._norm(device)['norm']
    torch.manual_seed(HP['seed']); np.random.seed(HP['seed'])
    model = FNOOp(norm).to(device)
    tr = training_data(task, device, ENVS)
    t0 = time.time()
    info = train(model, tr, HP['iters'], HP['seed'], DT, batch=HP['batch'], lr=HP['lr'], kmin=HP['kmin'], kmax=HP['kmax'], log=log)
    torch.save(model.state_dict(), os.path.join(out, 'fno-5cond.pt'))
    res = dict(model='fno-5cond', params=dict(shared=sum(p.numel() for p in model.parameters()), W=0, contexts=0),
               train_time_s=time.time() - t0, hyper=dict(HP, d_xi=None, lam_xi=None, lam_omega=None, norm=None), sets={})
    model.eval()
    for s in AT_TRAINING + ADAPTED:
        res['sets'][s] = {'0': scores(model, f32(task.load(s, device)))}
        log(f'[{s}] 10T {res["sets"][s]["0"]["err_10T"]:.4g}')
    return res


def long_adaptation(task, device, out, log):
    """the adaptation of the final CoDA model with the learning rate and the numbers of steps of LONG, so that the context can
    move far; the error on the 64 test trajectories and on the K support trajectories themselves after every number of steps.
    A check of the adaptation length: its readout uses the test trajectories, so it selects nothing."""
    norm = task._norm(device)['norm']
    model = CoDAOp(norm, len(ENVS), HP['d_xi']).to(device)
    model.load_state_dict(torch.load(os.path.join(out, 'coda.pt'), map_location=device))
    model.eval()
    rec = []
    for s in ADAPTED:
        sd = with_env(f32(task.load(s, device)), -1)
        sup_all = with_env(f32(task.load('support_' + s, device)), -1)
        for K in LONG['ks']:
            sup = subset(sup_all, torch.arange(K, device=device))

            def readout(n):
                e, es = scores(model, sd), scores(model, sup)
                xi = model.coda.xi_new.detach().cpu().tolist()
                rec.append(dict(set=s, K=K, lr=LONG['lr'], steps=n, err_10T=e['err_10T'], n_neg_traj=e['n_neg_traj'], support_err_T5=es['err_10T'], xi=xi))
                log(f'[{s}] K {K} steps {n} test {e["err_10T"]:.4g} negative {e["n_neg_traj"]} support (100 steps) {es["err_10T"]:.4g} xi {np.round(xi, 3).tolist()}')
            adapt(model, model.coda, sup, max(LONG['steps']), LONG['lr'], HP['seed'], DT, HP['lam_xi'], HP['batch'], at=LONG['steps'], callback=readout)
    json.dump(rec, open(os.path.join(out, 'long_adaptation.json'), 'w'), indent=1)


def param_counts():
    """parameters (numel, as in the other tables) of the three models: shared weights, decoder W, training contexts"""
    n = lambda ps: sum(p.numel() for p in ps)
    out = {'fno-5cond': dict(shared=n(FNOOp(None).parameters()), W=0, contexts=0)}
    for name in ('coda', 'coda-features'):
        c = CoDAOp(None, len(ENVS), HP['d_xi'], name == 'coda-features').coda
        out[name] = dict(shared=n(c.shared_parameters()), W=n(c.decoder_parameters()), contexts=c.contexts.numel())
    return out


def collect(out):
    res = dict(models={}, prelim={}, not_applicable=dict(point_cloud='an FNO backbone needs a grid'))
    lf = os.path.join(out, 'long_adaptation.json')
    if os.path.exists(lf):
        res['long_adaptation'] = json.load(open(lf))
    for m in ('coda', 'fno-5cond', 'coda-features'):
        f = os.path.join(out, f'{m}.json')
        if os.path.exists(f):
            res['models'][m] = dict(json.load(open(f)), params=param_counts()[m])
    for f in sorted(os.listdir(out)):
        if f.endswith('.json') and f.startswith(('prelim', 'sweep')):
            res['prelim'][f[:-5]] = json.load(open(os.path.join(out, f)))
    sel = os.path.join(out, 'selection.json')
    if os.path.exists(sel):
        res['selection'] = json.load(open(sel))
    json.dump(res, open(os.path.join(out, 'results.json'), 'w'), indent=1)
    cols = AT_TRAINING[:1] + ADAPTED + AT_TRAINING[1:]
    print('model K | ' + ' | '.join(cols))
    for m, r in res['models'].items():
        for K in KS:
            row = [r['sets'].get(s, {}).get(str(K if s in ADAPTED else 0)) if (K == 0 or s in ADAPTED) else None for s in cols]
            if m == 'fno-5cond' and K:
                continue
            print(f'{m} {K} | ' + ' | '.join('-' if x is None else f'{x["err_10T"]:.3f}' for x in row))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', required=True, choices=['prelim', 'sweep', 'final', 'long', 'collect'])
    p.add_argument('--model', default='coda', choices=['coda', 'coda-features', 'fno-5cond'])
    p.add_argument('--holdout', default='train_amp2')
    p.add_argument('--ks', type=int, nargs='*', default=list(PRELIM_KS))
    p.add_argument('--adapt-lr', type=float, default=None)
    p.add_argument('--adapt-steps', type=int, default=None)
    p.add_argument('--out', default=OUT)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.stage == 'collect':
        return collect(a.out)
    check_gpu(a.device)
    tag = {'prelim': f'prelim_{a.holdout}', 'sweep': f'sweep_{a.holdout}_K{"-".join(map(str, a.ks))}', 'long': 'long_adaptation'}.get(a.stage, a.model)
    logf = open(os.path.join(a.out, f'{tag}.log'), 'w')

    def log(*x):
        s = ' '.join(str(y) for y in x); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    task = get_task('porous_media')
    if a.stage == 'prelim':
        return prelim(task, a.device, a.holdout, a.out, log)
    if a.stage == 'sweep':
        return sweep(task, a.device, a.holdout, a.out, log, tuple(a.ks))
    if a.stage == 'long':
        return long_adaptation(task, a.device, a.out, log)
    res = final_fno(task, a.device, a.out, log) if a.model == 'fno-5cond' else final_coda(task, a.device, a.model, a.out, a.adapt_steps, a.adapt_lr, log)
    json.dump(res, open(os.path.join(a.out, f'{a.model}.json'), 'w'), default=float)
    log('done')


if __name__ == '__main__':
    main()
