"""Readouts of the family benchmark for one system: the state error at 10T, the entropy production on t > 0, local detailed balance against
the true force, negative entropy production and negative concentrations, and the learned excess free energy against the true one.

Every model is wrapped with rollout(c0, cond, nsteps) and rates(c, cond); the conditions are those of neuralchart.Conditions.
"""
import numpy as np
import torch

from neuralchart.diagnostics import ldb_violation, relerr_traj, sigma_error, sigma_times
from . import phosphorylation as P


def _cond(s, j, dev):
    return {k: v.to(dev) for k, v in P.conditions(s['U'][j].double(), s['dG'][j].double()).items()}


@torch.no_grad()
def evaluate_system(model, d, i, dev, sets=tuple(P.TEST_SETS)):
    """model (a wrapper) on the test sets of system i of split d.  Per set: err_10T and sigma_relerr per trajectory; the counts of local
    detailed balance violations, of samples with negative entropy production (with the true force) and of trajectories with a negative or
    non-finite concentration"""
    n = d['n']
    hg = P.hg_of(n)
    V = hg.V
    p = P.system_params(d, i)
    out = {}
    for name in sets:
        s = d[name]
        j = int((s['index'] == i).nonzero()[0, 0])
        Y = s['c'][j].double()
        cond = _cond(s, j, dev)
        U, dG = s['U'][j].double(), s['dG'][j].double()
        R = model.rollout(Y[:, 0].to(dev), cond, Y.shape[1] - 1).double().cpu()
        ch = slice(0, 2 * V)                                # X and Xp (E is constant)
        e = relerr_traj(R[..., ch], Y[..., ch])
        bad = (~torch.isfinite(R)).any(-1).any(-1) | (R < 0).any(-1).any(-1)
        nv = nval = nsn = ns_ = 0
        for t in range(0, R.shape[1], 10):
            c = R[:, t]
            ok_c = torch.isfinite(c).all(1) & (c > 0).all(1)
            cc = torch.where(ok_c[:, None], c, Y[:, t]).clamp_min(1e-30)
            a, b = model.rates(cc.to(dev), cond)
            a, b = a.double().cpu(), b.double().cpu()
            J = a - b
            at, bt = P.true_rates(hg, p, U, dG, cc.clamp_min(1e-300))
            f = torch.log(at) - torch.log(bt)
            f = torch.where(ok_c[:, None], f, torch.full_like(f, float('nan')))
            ok = torch.isfinite(f) & torch.isfinite(J)
            val = ok & (J.abs() > 1e-9 * J.abs().nan_to_num(0).amax(-1, keepdim=True).clamp_min(1e-30))
            nv += int((ldb_violation(J, f, gross=a + b) & val).sum())
            nval += int(val.sum())
            sig = torch.where(ok, J * f, torch.zeros_like(J)).sum(-1)
            good = ok_c & torch.isfinite(sig)
            nsn += int((sig[good] < 0).sum())
            ns_ += int(good.sum())
        sgm, sgt = [], []
        for t in sigma_times(Y.shape[1]):
            c = Y[:, t]
            a, b = model.rates(c.to(dev), cond)
            a, b = a.double().cpu(), b.double().cpu()
            sgm.append(((a - b) * (torch.log(a) - torch.log(b))).sum(-1))
            at, bt = P.true_rates(hg, p, U, dG, c)
            sgt.append(((at - bt) * (torch.log(at) - torch.log(bt))).sum(-1))
        se, ratio = sigma_error(torch.stack(sgm, 1), torch.stack(sgt, 1))
        out[name] = dict(err_10T=e[:, -1].tolist(), sigma_relerr=se.tolist(), sigma_ratio=ratio.tolist(), ldb_viol=nv, ldb_valid=nval,
                         sigma_neg=nsn, sigma_samples=ns_, bad_traj=int(bad.sum()))
    return out


@torch.no_grad()
def excess_readout(model, d, i, dev, every=20):
    """the learned excess potential of X and Xp against the true one on the reference states of the training-condition test set (slope of the
    regression of the learned on the true, Pearson r, RMSE relative to the spread of the true), and the virial coefficients where the model has
    them"""
    if not hasattr(model, 'excess_potential'):
        return None
    n = d['n']
    V = n * n
    p = P.system_params(d, i)
    s = d['train_conditions']
    j = int((s['index'] == i).nonzero()[0, 0])
    Y = s['c'][j].double()
    cond = _cond(s, j, dev)
    L, T = [], []
    for t in range(0, Y.shape[1], every):
        c = Y[:, t]
        L.append(model.excess_potential(c.to(dev), cond).double().cpu()[:, :2 * V])
        T.append(P.excess_potential(c, p)[:, :2 * V])
    L, T = torch.cat(L).reshape(-1).numpy(), torch.cat(T).reshape(-1).numpy()
    out = dict(slope=float(np.polyfit(T, L, 1)[0]), pearson=float(np.corrcoef(L, T)[0, 1]) if L.std() > 1e-12 else None,
               rmse_rel=float(np.sqrt(np.mean((L - T) ** 2)) / T.std()))
    coef = model.virial_coefficients() if hasattr(model, 'virial_coefficients') else None
    out['B_true'] = [float(x) for x in P.true_virial(p)]             # packed upper triangle (X, Xp, E): XX, XXp, XE, XpXp, XpE, EE
    if coef is not None:
        coef = coef.double().tolist()
        out['coefficients'] = coef
        out['chi1_pred'], out['chi2_pred'] = coef[1], coef[4]
    if 'chi1' in p:
        out['chi1'], out['chi2'] = p['chi1'], p['chi2']
    if hasattr(model, 'z'):
        out['code'] = [float(x) for x in model.z.detach().cpu()]
    if hasattr(P, 'mobility_log_factor') and hasattr(model, 'mobility'):
        hg = P.hg_of(n)
        typ = torch.as_tensor(hg.meta['typ'])
        lm, lt = [], []
        for t in range(0, Y.shape[1], every):
            c = Y[:, t]
            lm.append(torch.log(model.mobility(c.to(dev), cond)).double().cpu())
            lt.append(P.mobility_log_factor(hg, c))
        lm, lt = torch.cat(lm), torch.cat(lt)
        # the state-dependent part only: per hyperedge class the mean over the states and hyperedges is removed (the class constants absorb it)
        for k in range(int(typ.max()) + 1):
            lm[:, typ == k] -= lm[:, typ == k].mean()
            lt[:, typ == k] -= lt[:, typ == k].mean()
        a, b = lm.reshape(-1).numpy(), lt.reshape(-1).numpy()
        out['mobility'] = dict(pearson=float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 else None, slope=float(np.polyfit(b, a, 1)[0]),
                               rmse=float(np.sqrt(np.mean((a - b) ** 2))), std_true=float(b.std()), std_model=float(a.std()))
    return out
