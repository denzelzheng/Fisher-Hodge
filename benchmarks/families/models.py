"""The models of the family benchmark other than the functional chart: the same encoder with a Flux-GNN decoder, and the single-system fits.

functional Flux-GNN   the set encoder of neuralchart.functional and the Flux-GNN of benchmarks.reaction_networks (neuralchart.baselines.FluxGNN),
                      which reads the code z as hyperedge descriptors.  Both are trained across the training systems on the derivative
                      residual of the context (Simpson rule and the logarithm of the residual, as the functional chart, but with no closed-form
                      step: every rate comes from the network).
chart, chart-virial   a NeuralChart fitted from scratch on the context of one system (NeuralChart.fit)
crnn_mass_action      the CRNN of benchmarks.reaction_networks with mass action and a log rate table per hyperedge type, 4000 rollout steps
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as Fn

from neuralchart import NeuralChart, fast
from neuralchart.baselines import FluxGNN
from neuralchart.chart import RTOL, VARIANTS
from neuralchart.data import Conditions, Trajectories
from neuralchart.fit import rollout, train
from neuralchart.functional import SetEncoder, _with_code, ideal_residual, projected_residual, tokens, CONTEXT_SIZES
from . import phosphorylation as P

STEP = dict(dt_max=P.DT / 8, theta0=0.5, theta1=0.5, max_sub=2000, t_tol=1e-9)


def flux_featurizer(hg, code_dim, dG_mean, dG_std):
    """Flux-GNN inputs: per hyperedge the type one-hot, the z-scored drive, |dU| and the mean U along transport hyperedges, and the code z;
    the oriented potential difference; per site the z-scored drive and U"""
    ntyp = int(hg.meta['typ'].max()) + 1

    def feat(F):
        U, lc = F['U'], F['chem_logc']
        B, dev, dt = U.shape[0], U.device, U.dtype
        t = hg.on(dev, dt)
        zg = ((lc[:, 0] - lc[:, 1]) - dG_mean) / dG_std
        Uf = torch.cat([U, U, torch.zeros_like(U)], 1)
        up, um = hg.dot(Uf, '+'), hg.dot(Uf, '-')
        dU, Um = t['odd'] * (up - um), t['odd'] * 0.5 * (up + um)
        z = F['site'][:, 0, :].to(dt)
        cols = [Fn.one_hot(t['typ'], ntyp).to(dt).expand(B, hg.H, ntyp), zg[:, None, None].expand(B, hg.H, 1), dU.abs()[..., None],
                Um[..., None], z[:, None, :].expand(B, hg.H, code_dim)]
        return dict(U=torch.zeros(B, hg.V, dtype=dt, device=dev), node=dict(dG=zg[:, None].expand(B, hg.V), U=U),
                    edge_sym=torch.cat(cols, -1), edge_ori=dU, force=None, raw=F)
    feat.n_edge_sym = ntyp + 3 + code_dim
    return feat


class FluxSystem:
    """a Flux-GNN with the code of one system"""

    def __init__(s, gnn, z, dt, info=None):
        s.gnn, s.z, s.dt, s.info = gnn, z, dt, info or {}

    def conditions(s, cond):
        return _with_code({k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in cond.items()}, s.z, s.gnn.hg.V)

    @torch.no_grad()
    def rollout(s, c0, cond, nsteps):
        return rollout(s.gnn, s.conditions(cond), c0.float(), nsteps, s.dt)[0]

    @torch.no_grad()
    def rates(s, c, cond):
        return s.gnn.rates(c.float(), s.conditions(cond))


class FunctionalFluxGNN(torch.nn.Module):
    """the set encoder and a Flux-GNN that reads the code, trained across systems on the derivative residual"""

    def __init__(s, hg, code_dim=8, hidden=128, n_in=None, dG_mean=2.0, dG_std=0.6, c_scale=0.6, neighbours=False, residual=False, chemostats=None):
        super().__init__()
        s.hg = hg
        s.args = dict(code_dim=code_dim, hidden=hidden, n_in=n_in, dG_mean=dG_mean, dG_std=dG_std, c_scale=c_scale, neighbours=neighbours,
                      residual=residual, chemostats=chemostats)
        s.ideal = NeuralChart(hg, chemostats=chemostats, excess=False, material=False) if residual else None
        f = flux_featurizer(hg, code_dim, dG_mean, dG_std)
        s.gnn = FluxGNN(hg, 1 + 2 + hg.n_species, f.n_edge_sym + 1, f, hidden=64, layers=3, rho_scale=c_scale, step=dict(STEP)).float()
        s.encoder = SetEncoder(n_in, code_dim, hidden) if n_in else None
        s.history = []

    def free_energy_like(s):
        """tokens() reads the densities through a free energy; a plain one of this hypergraph"""
        from neuralchart.model import FreeEnergy
        if not hasattr(s, '_fe'):
            s._fe = FreeEnergy(s.hg)
        return s._fe

    def _tokens(s, c, cond, dt):
        extra = shared = None
        if s.args.get('residual'):
            extra, shared = ideal_residual(s.ideal, c, cond, dt)
        return tokens(s.free_energy_like(), c, cond, dt, s.args['neighbours'], extra, shared)

    def encode(s, tr, n_tokens=None, rng=None, raw=False):
        x = s._tokens(tr.c, tr.conditions, tr.dt)
        if n_tokens is not None and n_tokens < len(x):
            x = x[torch.as_tensor(rng.choice(len(x), n_tokens, replace=False), device=x.device)]
        u = s.encoder(x)
        return u if raw else s.encoder.standardise(u[None])[0]

    def fit(s, systems, steps=1500, batch=8, lr=1e-3, n_tokens=4096, seed=0, val=None, val_every=100, log=print, budget_s=None, loss='log',
            context_sizes=CONTEXT_SIZES):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        loss_kind = loss
        dev = systems[0].c.device
        if s.encoder is None:
            tr = systems[0]
            s.args['n_in'] = s._tokens(tr.c[:1, :6], tr.conditions.take(slice(0, 1)), tr.dt).shape[-1]
            s.encoder = SetEncoder(s.args['n_in'], s.args['code_dim'], s.args['hidden']).to(dev)
            g = np.random.default_rng(0)
            xs = []
            for i in g.choice(len(systems), min(32, len(systems)), replace=False):
                x = s._tokens(systems[i].c, systems[i].conditions, systems[i].dt)
                xs.append(x[torch.as_tensor(g.choice(len(x), min(len(x), 8192), replace=False), device=dev)])
            s.encoder.set_normalisation(torch.cat(xs))
        params = list(s.encoder.parameters()) + list(s.gnn.parameters())
        opt = torch.optim.Adam(params, lr=lr)
        t0 = time.time()
        hist, skipped = [], 0
        for it in range(steps):
            p = it / steps if budget_s is None else max(it / steps, (time.time() - t0) / budget_s)
            if p >= 1:
                log(f'flux-gnn fit: stopped by the time budget at step {it}')
                break
            for g in opt.param_groups:
                g['lr'] = 1e-2 * lr + (lr - 1e-2 * lr) * 0.5 * (1 + math.cos(math.pi * p))
            opt.zero_grad(set_to_none=True)
            idx = rng.choice(len(systems), min(batch, len(systems)), replace=False)
            subs, us = [], []
            for i in idx:
                tr = systems[i]
                sizes = [m for m in context_sizes if (m[0] if isinstance(m, tuple) else m) <= tr.c.shape[0]]
                m = sizes[int(rng.integers(len(sizes)))]
                k, w = m if isinstance(m, tuple) else (m, tr.c.shape[1] - 1)
                j = torch.as_tensor(np.sort(rng.choice(tr.c.shape[0], k, replace=False)), device=dev)
                subs.append(Trajectories(tr.c[j][:, :w + 1], tr.conditions.take(j), dt=tr.dt))
                us.append(s.encode(subs[-1], n_tokens, rng, raw=True))
            Z = s.encoder.standardise(torch.stack(us), training=True)
            losses = []
            for b, sub in enumerate(subs):
                z = Z[b]
                loss = projected_residual(s.gnn, sub.c, _with_code(sub.conditions, z, s.hg.V), sub.dt)
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                ((torch.log(loss) if loss_kind == 'log' else loss) / len(idx)).backward(retain_graph=True)
                losses.append(float(loss))
            if not losses:
                continue
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            hist.append(float(np.mean(losses)))
            if it % val_every == 0 or it == steps - 1:
                msg = f'flux-gnn fit it {it:5d}: derivative residual {np.mean(hist[-val_every:]):.4e} gnorm {float(gn):.2e} skipped {skipped} t {time.time() - t0:.0f}s'
                if val:
                    v = s.validate(val)
                    msg += f' | held-out {v:.4e}'
                    s.history.append(dict(it=it, train=float(np.mean(hist[-val_every:])), val=v, t=time.time() - t0))
                log(msg)
        return dict(steps=len(hist), skipped=skipped, time_s=time.time() - t0, final=float(np.mean(hist[-100:])) if hist else None,
                    curve=hist[::10], history=s.history)

    @torch.no_grad()
    def validate(s, systems):
        out = [float(projected_residual(s.gnn, tr.c, _with_code(tr.conditions, s.encode(tr), s.hg.V), tr.dt)) for tr in systems]
        return float(np.median(out))

    def infer(s, tr):
        t0 = time.time()
        with torch.no_grad():
            z = s.encode(tr).detach()
        if not fast.is_fast(s.gnn):
            fast.accelerate(s.gnn, control='sample_err', rtol=RTOL, precision='fp32', step=s.gnn.step)
        s.gnn.step['max_sub'] = 4000
        return FluxSystem(s.gnn, z, tr.dt, dict(infer_time_s=time.time() - t0))

    def save(s, path):
        torch.save(dict(args=s.args, state=s.state_dict(), history=s.history), path)

    @classmethod
    def load(cls, path, hg, map_location='cpu'):
        d = torch.load(path, map_location=map_location, weights_only=False)
        m = cls(hg, **d['args'])
        m.load_state_dict(d['state'])
        m.history = d.get('history', [])
        return m


# ------------------------------------------------------------------------------------------ single-system fits
class ChartSystem:
    """a NeuralChart fitted on one system"""

    def __init__(s, chart, info=None):
        s.chart, s.info = chart, info or {}

    def rollout(s, c0, cond, nsteps):
        return s.chart.rollout(c0, Conditions(cond), nsteps)

    @torch.no_grad()
    def rates(s, c, cond):
        return s.chart.rates(c, Conditions(cond))

    @torch.no_grad()
    def excess_potential(s, c, cond):
        return s.chart.excess_potential(c)

    @torch.no_grad()
    def mobility(s, c, cond):
        return s.chart.mobility(c, Conditions(cond))

    def virial_coefficients(s):
        fe = s.chart.free_energy
        return fe.B.detach().cpu() if fe.virial else None


class CRNNSystem:
    def __init__(s, model, dt, info=None):
        s.model, s.dt, s.info = model, dt, info or {}

    @torch.no_grad()
    def rollout(s, c0, cond, nsteps):
        return rollout(s.model, dict(cond), c0, nsteps, s.dt)[0]

    @torch.no_grad()
    def rates(s, c, cond):
        return s.model.rates(c, dict(cond))


# the single-system charts: the constructor overrides of neuralchart.chart.VARIANTS
SINGLE_CHARTS = {k: VARIANTS[k] for k in ('chart', 'chart-virial', 'chart-const-k', 'chart-virial-const-k')}


from neuralchart.model import Mobility


class TrueLawMobility(Mobility):
    """the oracle mobility: the class constants times the true state-dependent law of the family (P.mobility_log_factor)"""

    @property
    def rho_dependent(s):
        return True

    def state_term(s, x, c):
        return P.mobility_log_factor(s.hg, c).to(c.dtype)


def fit_single(kind, tr, n, chem_mu0, log=print, seed=0, params=None):
    """fit one single-system model on the context tr (Trajectories); returns the system wrapper with info['time_s'].
    virial-gauss-newton: the virial form with one constant per class, its coefficients from Gauss-Newton steps on the derivative residual
    from the ideal fit (neuralchart.functional.linearised_virial, 30 steps), then the closed-form step for the constants; no gradient training"""
    t0 = time.time()
    dev = tr.c.device
    if kind == 'oracle':                       # the true virial coefficients and the true mobility law; constants by the closed-form step
        from neuralchart.functional import fit_constants
        m = NeuralChart(P.hg_of(n), chemostats=chem_mu0, excess='virial', material=False).to(dev)
        if hasattr(P, 'mobility_log_factor'):
            m.kinetics.__class__ = TrueLawMobility
        with torch.no_grad():
            m.free_energy.B.copy_(torch.as_tensor(P.true_virial(params)))
        m.dt.fill_(tr.dt)
        lf = fit_constants(m, tr.c, tr.conditions, tr.dt)
        m.eval()
        m.accelerate()
        return ChartSystem(m, dict(linear_fit=lf, time_s=time.time() - t0))
    if kind == 'virial-gauss-newton':
        from neuralchart.functional import fit_constants, ideal_residual, linearised_virial
        hg = P.hg_of(n)
        m = NeuralChart(hg, chemostats=chem_mu0, excess='virial', material=False).to(dev)
        ideal = NeuralChart(hg, chemostats=chem_mu0, excess=False, material=False).to(dev)
        m.dt.fill_(tr.dt)
        ideal_residual(ideal, tr.c, tr.conditions, tr.dt)
        linearised_virial(ideal, m, tr.c, tr.conditions, tr.dt, iters=30)
        lf = fit_constants(m, tr.c, tr.conditions, tr.dt)
        m.eval()
        m.accelerate()
        return ChartSystem(m, dict(linear_fit=lf, time_s=time.time() - t0))
    if kind in SINGLE_CHARTS:
        m = NeuralChart(P.hg_of(n), chemostats=chem_mu0, **SINGLE_CHARTS[kind]).to(dev)
        info = m.fit(tr, seed=seed, log=log)
        info = {k: v for k, v in info.items() if k in ('linear_fit', 'constants_only', 'train_time_s', 'final_train_loss', 'train_steps_done')}
        info['varpro_steps'] = None
        info['time_s'] = time.time() - t0
        return ChartSystem(m, info)
    if kind == 'crnn_mass_action':
        from benchmarks.reaction_networks import config as RC
        from benchmarks.reaction_networks.models import make_crnn, set_max_sub
        RC.configure('phosphorylation_cycle')
        torch.manual_seed(seed)
        m = make_crnn(n, None, True).to(dev)
        set_max_sub(m, RC.MAXSUB_TRAIN)
        fast.accelerate(m, control='sample_err', rtol=RTOL, precision='fp32', step=RC.STEP)
        info = train(m, tr.as_dict(), 4000, seed, tr.dt, batch=8, lr=1e-3, kmin=4, kmax=20, log=log)
        set_max_sub(m, RC.MAXSUB_EVAL)
        m.eval()
        info['time_s'] = time.time() - t0
        return CRNNSystem(m, tr.dt, info)
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------ the family model with a shared mobility
class FamilyMobility(torch.nn.Module):
    """one mobility network g_theta shared by every system, no encoder.  Per system, with g_theta fixed: the closed-form step without excess
    free energy, Gauss-Newton steps for the virial coefficients B (neuralchart.functional.linearised_virial), then the closed-form step for the
    class constants and standard potentials.  Training: the logarithm of the projected derivative residual of each system's context, averaged
    over a batch of systems; B and the constants sit at their optimum, so the gradient reaches g_theta only."""

    def __init__(s, hg, chemostats=None):
        super().__init__()
        s.hg = hg
        s.args = dict(chemostats=chemostats)
        s.chart = NeuralChart(hg, chemostats=chemostats, excess='virial', material=True)
        s.ideal = NeuralChart(hg, chemostats=chemostats, excess=False, material=True)
        s.ideal.kinetics.net = s.chart.kinetics.net                  # the same g_theta
        s.history = []

    def place(s, chart, ideal, tr):
        """B by Gauss-Newton and the constants by the closed-form step for the context tr, g_theta fixed"""
        from neuralchart.functional import fit_constants, ideal_residual, linearised_virial
        ideal_residual(ideal, tr.c, tr.conditions, tr.dt)
        linearised_virial(ideal, chart, tr.c, tr.conditions, tr.dt)
        return fit_constants(chart, tr.c, tr.conditions, tr.dt)

    def fit(s, systems, steps=10000, batch=8, lr=1e-3, seed=0, val=None, val_every=100, log=print, budget_s=None, context_sizes=CONTEXT_SIZES, **_):
        from neuralchart.functional import projected_residual
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        s.chart.dt.fill_(systems[0].dt)
        params = list(s.chart.kinetics.net.parameters())
        opt = torch.optim.Adam(params, lr=lr)
        t0 = time.time()
        hist, skipped = [], 0
        for it in range(steps):
            p = it / steps if budget_s is None else max(it / steps, (time.time() - t0) / budget_s)
            if p >= 1:
                log(f'family mobility fit: stopped by the time budget at step {it}')
                break
            for g in opt.param_groups:
                g['lr'] = 1e-2 * lr + (lr - 1e-2 * lr) * 0.5 * (1 + math.cos(math.pi * p))
            opt.zero_grad(set_to_none=True)
            losses = []
            for i in rng.choice(len(systems), min(batch, len(systems)), replace=False):
                tr = systems[i]
                sizes = [m for m in context_sizes if (m[0] if isinstance(m, tuple) else m) <= tr.c.shape[0]]
                m = sizes[int(rng.integers(len(sizes)))]
                k, w = m if isinstance(m, tuple) else (m, tr.c.shape[1] - 1)
                j = torch.as_tensor(np.sort(rng.choice(tr.c.shape[0], k, replace=False)), device=tr.c.device)
                sub = Trajectories(tr.c[j][:, :w + 1], tr.conditions.take(j), dt=tr.dt)
                try:
                    s.place(s.chart, s.ideal, sub)
                    loss = projected_residual(s.chart, sub.c, sub.conditions, sub.dt)
                except (AssertionError, np.linalg.LinAlgError, ValueError, RuntimeError):
                    skipped += 1
                    continue
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                (torch.log(loss) / batch).backward()
                losses.append(float(loss))
            for q in s.chart.parameters():
                if all(q is not x for x in params):
                    q.grad = None
            if not losses or not all(torch.isfinite(q.grad).all() for q in params if q.grad is not None):
                skipped += 1
                continue
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            hist.append(float(np.median(losses)))
            if it % val_every == 0:
                msg = f'family mobility fit it {it:5d}: median projected residual {np.median(hist[-val_every:]):.4e} gnorm {float(gn):.2e} skipped {skipped} t {time.time() - t0:.0f}s'
                if val:
                    v = s.validate(val)
                    msg += f' | held-out {v:.4e}'
                    s.history.append(dict(it=it, train=float(np.median(hist[-val_every:])), val=v, t=time.time() - t0))
                log(msg)
        return dict(steps=len(hist), skipped=skipped, time_s=time.time() - t0, history=s.history)

    @torch.no_grad()
    def validate(s, systems):
        from neuralchart.functional import projected_residual
        out = []
        for tr in systems:
            try:
                s.place(s.chart, s.ideal, tr)
                out.append(float(projected_residual(s.chart, tr.c, tr.conditions, tr.dt)))
            except (AssertionError, np.linalg.LinAlgError, ValueError, RuntimeError):
                out.append(float('inf'))
        return float(np.median(out))

    def infer(s, tr):
        """the chart of a new system: g_theta frozen, Gauss-Newton for B, closed-form constants"""
        t0 = time.time()
        m = NeuralChart(s.hg, chemostats=s.args['chemostats'], excess='virial', material=True).to(s.chart.dt.device)
        m.load_state_dict(s.chart.state_dict())
        ideal = NeuralChart(s.hg, chemostats=s.args['chemostats'], excess=False, material=True).to(s.chart.dt.device)
        ideal.kinetics.net = m.kinetics.net
        m.dt.fill_(tr.dt)
        lf = s.place(m, ideal, tr)
        m.eval()
        m.accelerate()
        return ChartSystem(m, dict(linear_fit=lf, infer_time_s=time.time() - t0))

    def save(s, path):
        torch.save(dict(args=s.args, state=s.state_dict(), history=s.history), path)

    @classmethod
    def load(cls, path, hg, map_location='cpu'):
        d = torch.load(path, map_location=map_location, weights_only=False)
        m = cls(hg, **d['args'])
        m.load_state_dict(d['state'])
        m.history = d.get('history', [])
        return m
