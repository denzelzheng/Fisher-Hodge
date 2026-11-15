"""The functional chart: the excess free energy of a new system from a few of its trajectories, in one forward pass.

A family of systems shares one hypergraph, one mobility network g_theta and one decoder of the excess free energy.  A set encoder reads
the context trajectories of a system and returns a code z in R^d.  The code is broadcast over the sites as Conditions['site'], so the
excess free energy of that system is G_theta(c, z): the MLP of neuralchart.model.FreeEnergy reads z as further inputs, or, with
excess='virial', the coefficients of G = x^T B x / 2 are B_0 + MLP(z).  The mobility network does not read z.  The class constants and
standard potentials of each system are not network outputs: they follow from the closed-form step (neuralchart.fit.fit_linear) on the
context of that system, given z.

    fc = FunctionalChart(hg, chemostats=[...], code_dim=8)
    fc.fit(systems)                       # systems: a list of Trajectories, the context of each training system
    sc = fc.infer(context)                # one encoder pass and one closed-form solve
    sc.rollout(c0, Conditions(...), 200); sc.entropy_production(c, Conditions(...))
    sc.refine(context, steps=50)          # optional: a few rollout steps (neuralchart.fit.train)

Encoder (DeepSets).  One token per (trajectory, time, site): the log densities of the species at the site, their central-difference
log-derivative, and the conditions of the trajectory at the site (log T, the chemostat log-activities, the potential).  An MLP maps
every token, the mean over tokens is mapped by a second MLP to z.  Training draws a random subset of the tokens of a context; inference
uses all of them.

Training is variable projection across systems.  At each step a batch of training systems is drawn; for each, a context of 1, 2, 4, 8
or 16 trajectories.  The encoder gives z, the closed-form step sets the linear parameters for that z, and the relative derivative
residual of the context at these parameters is the loss of the system.  By the envelope theorem its gradient at the optimal linear
parameters is that of the projected residual, so the linear parameters are held fixed in the backward pass.  The gradient with respect
to z is accumulated on a detached copy and propagated once through the encoder.  Networks and the encoder run in FP32, the
least-squares problems in float64.
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

from .chart import NeuralChart
from .data import Conditions, Trajectories
from .fit import _simpson, fit_linear
from .model import MLP

CONTEXT_SIZES = (1, 2, 4, 8, 16)
STEPS, BATCH, LR, TOKENS = 1500, 8, 1e-3, 4096


def _quiet(*a, **k):
    pass


def condition_features(cond, hg, B):
    """the conditions of B trajectories per site, (B, V, k): log T, the chemostat log-activities and the potential, where given"""
    V, NS = hg.V, hg.n_species
    ref = next(v for v in cond.values() if torch.is_tensor(v) and v.dim() >= 1 and v.is_floating_point())
    cols = []
    if 'T' in cond:
        T = torch.as_tensor(cond['T'], dtype=ref.dtype, device=ref.device)
        cols.append(torch.log(T.expand(B) if T.dim() == 0 else T.reshape(B))[:, None, None].expand(B, V, 1))
    if cond.get('chem_logc') is not None:
        lc = cond['chem_logc'].to(ref.dtype)
        cols.append(lc[:, None, :].expand(B, V, lc.shape[1]))
    if cond.get('U') is not None:
        U = cond['U'].to(ref.dtype)
        cols.append(U[..., None] if U.shape[1] == V else U.reshape(B, NS, V).transpose(1, 2))
    if not cols:
        return torch.zeros(B, V, 0, dtype=ref.dtype, device=ref.device)
    return torch.cat(cols, -1)


def neighbour_matrix(hg, device=None, dtype=None):
    """L (V, V): the mean over the neighbours of a site minus the value at the site, the neighbours being the sites that a transport hyperedge
    joins; None when the hypergraph has no transport"""
    odd = np.asarray(hg.meta.get('odd', np.zeros(hg.H, bool)))
    if not odd.any():
        return None
    et, eh = np.asarray(hg.meta['et'])[odd], np.asarray(hg.meta['eh'])[odd]
    A = np.zeros((hg.V, hg.V))
    A[et, eh] = 1.0
    A[eh, et] = 1.0
    np.fill_diagonal(A, 0.0)
    L = A / np.maximum(A.sum(1, keepdims=True), 1.0) - np.diag((A.sum(1) > 0).astype(float))
    return torch.as_tensor(L, dtype=dtype, device=device)


def tokens(free_energy, c, cond, dt, neighbours=False, extra=None, shared=None):
    """the tokens of the trajectories c (B, T + 1, M) under cond, (B (T - 1) V, F): the log densities at the site, their central-difference
    log-derivative and the conditions at the site; neighbours=True adds the neighbour mean minus the site value of the log densities and of
    the conditions (neighbour_matrix).  extra (B, T - 1, V, k) are further features per token, shared (k',) features of the whole system,
    appended to every token."""
    B, T1, M = c.shape
    hg = free_energy.hg
    rho = free_energy.density(c.reshape(B * T1, M)).reshape(B, T1, hg.V, hg.n_species)
    lr = torch.log(rho.clamp_min(1e-30))
    d = (lr[:, 2:] - lr[:, :-2]) / (2 * dt)
    x = lr[:, 1:-1]
    k = condition_features(cond, hg, B).to(c.dtype)
    cols = [x, d, k[:, None].expand(B, T1 - 2, hg.V, k.shape[-1])]
    L = neighbour_matrix(hg, c.device, c.dtype) if neighbours else None
    if L is not None:
        cols += [torch.einsum('uv,btvs->btus', L, x), torch.einsum('uv,bvs->bus', L, k)[:, None].expand(B, T1 - 2, hg.V, k.shape[-1])]
    if extra is not None:
        cols.append(extra.to(c.dtype))
    if shared is not None:
        cols.append(shared.to(c.dtype).expand(B, T1 - 2, hg.V, shared.shape[-1]))
    out = torch.cat(cols, -1)
    return out.reshape(-1, out.shape[-1])


@torch.no_grad()
def ideal_residual(ideal, c, cond, dt):
    """the closed-form step with G = 0 (ideal: a NeuralChart without excess free energy and mobility network) on the trajectories c (B, T + 1, M),
    and what it leaves unexplained: the increment over two sampling steps minus its Simpson integral of the ideal fluxes, at the central times of
    the tokens, divided per species by the root mean square of the increments of that species, (B, T - 1, V, NS); and the linear parameters of
    the ideal fit (log class constants, standard potentials) as features of the whole system"""
    fit_constants(ideal, c, cond, dt)
    hg = ideal.hg
    B, T1, M = c.shape
    C = c.float()
    ctx = ideal.prepare(_repeat({k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in cond.items()}, T1))
    a, b = ideal.rates(C.reshape(B * T1, M), ctx)
    pred = hg.apply_S(_simpson((a - b).reshape(B, T1, hg.H), dt).reshape(-1, hg.H)).reshape(B, T1 - 2, M)
    dC = C[:, 2:] - C[:, :-2]
    NS, V = hg.n_species, hg.V
    r = (dC - pred).reshape(B, T1 - 2, NS, V)
    scale = dC.reshape(B, T1 - 2, NS, V).pow(2).mean((0, 1, 3)).sqrt().clamp_min(1e-12)
    shared = torch.cat([p.detach().reshape(-1) for p in ideal.linear_parameters()]).to(c.dtype)
    return (r / scale[None, None, :, None]).transpose(2, 3).to(c.dtype), shared


@torch.no_grad()
def linearised_virial(ideal, lin, c, cond, dt, iters=8, h=1e-4):
    """a few Gauss-Newton steps from the ideal fit on the derivative residual of fit_linear, jointly in the virial coefficients and the linear
    parameters, each step halved until the residual falls (at most 12 times), a cheap estimate of the virial coefficients of the system alone.  ideal: the chart of ideal_residual after its fit; lin: a
    NeuralChart with excess='virial' and material=False on the same hypergraph.  Jacobians by finite differences in float64.  Returns the packed
    coefficients (n_coef,)."""
    hg = ideal.hg
    B, T1, M = c.shape
    C = c.double()
    cond = _repeat({k: v.double() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in cond.items()}, T1)
    for q, p in zip(lin.linear_parameters(), ideal.linear_parameters()):
        q.copy_(p)
    lin.free_energy.B.zero_()
    om = 1.0 / torch.linalg.vector_norm(C[:, 2:], dim=-1, keepdim=True)
    y = ((C[:, 2:] - C[:, :-2]) * om).reshape(-1)

    def pred():
        a, b = lin.rates(C.reshape(B * T1, M), lin.prepare(cond))
        return (hg.apply_S(_simpson((a - b).reshape(B, T1, hg.H), dt).reshape(-1, hg.H)).reshape(B, T1 - 2, M) * om).reshape(-1)
    params = [lin.free_energy.B] + list(lin.linear_parameters())
    for _ in range(iters):
        p0 = pred()
        cols = []
        for p in params:
            flat = p.view(-1)
            for i in range(flat.numel()):
                flat[i] += h
                cols.append((pred() - p0) / h)
                flat[i] -= h
        Jm = torch.stack(cols, 1).cpu()
        step = torch.linalg.lstsq(Jm, (y - p0)[:, None].cpu(), rcond=1e-10, driver='gelsd').solution[:, 0].to(y.device)   # rank-deficient: gauge
        if not torch.isfinite(step).all():
            break
        base = [p.detach().clone() for p in params]
        f0 = float(((y - p0) ** 2).sum())

        def put(t):
            off = 0
            for p, b0 in zip(params, base):
                n = p.numel()
                p.copy_(b0 + t * step[off:off + n].view(p.shape).to(p.dtype))
                off += n
        t = 1.0
        for _ in range(12):
            put(t)
            f = float(((y - pred()) ** 2).sum())
            if math.isfinite(f) and f < f0:
                break
            t *= 0.5
        else:
            put(0.0)
            break
    return lin.free_energy.B.detach().clone()


class SetEncoder(nn.Module):
    """DeepSets: u = rho(mean_tokens phi((token - mean) / std)), with phi and rho MLPs (Linear-SiLU-Linear-SiLU-Linear), and the code
    z = (u - m) / s standardised over systems: during training m and s are the statistics of the batch of systems and are tracked as running
    averages, which inference uses.  The mean over many tokens differs little between systems, and the standardisation hands the decoder
    these differences at unit scale."""

    def __init__(s, n_in, code_dim, hidden=128, momentum=0.01):
        super().__init__()
        s.phi = MLP(n_in, hidden, hidden)
        s.rho = MLP(hidden, hidden, code_dim)
        s.momentum = momentum
        s.register_buffer('mean', torch.zeros(n_in))
        s.register_buffer('std', torch.ones(n_in))
        s.register_buffer('code_mean', torch.zeros(code_dim))
        s.register_buffer('code_var', torch.ones(code_dim))

    def forward(s, x):
        """the code before standardisation, (d,)"""
        x = (x.float() - s.mean) / s.std
        return s.rho(s.phi(x).mean(0))

    def standardise(s, u, training=False):
        """the codes z (n, d) of the codes before standardisation u (n, d); training=True uses the statistics of u and updates the running ones"""
        return nn.functional.batch_norm(u, s.code_mean, s.code_var, training=training and u.shape[0] > 1, momentum=s.momentum, eps=1e-5)

    @torch.no_grad()
    def set_normalisation(s, x):
        s.mean.copy_(x.float().mean(0))
        s.std.copy_(x.float().std(0).clamp_min(1e-6))


def _with_code(cond, z, V):
    """the conditions with the code z (d,) broadcast over the sites as Conditions['site']"""
    cond = Conditions(cond)
    B = cond.batch
    cond['site'] = z[None, None, :].expand(B, V, z.shape[-1])
    return cond


def _repeat(cond, r):
    return {k: v.repeat_interleave(r, 0) if torch.is_tensor(v) and v.dim() >= 1 else v for k, v in cond.items()}


@torch.no_grad()
def fit_constants(chart, c, cond, dt, batch=4096):
    """the closed-form step on the trajectories c (B, T + 1, M) under cond (with the code in cond['site']), from zero linear parameters.  The
    trajectories are cut into windows of three samples, which leaves the normal equations of the Simpson rule unchanged and lets the rates be
    evaluated in few large batches."""
    for p in chart.linear_parameters():
        p.zero_()
    B, T1, M = c.shape
    w = torch.stack([c[:, :-2], c[:, 1:-1], c[:, 2:]], 2).reshape(-1, 3, M)
    return fit_linear(chart, dict(c=w, drive=_repeat(cond, T1 - 2)), dt, batch=batch, log=_quiet)


def projected_residual(chart, c, cond, dt):
    """the relative derivative residual of fit_linear (Simpson rule over two sampling steps) at the current parameters, differentiable in
    every parameter and in the conditions, evaluated in FP32 on all samples at once"""
    C = c.float()
    cond = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in cond.items()}
    B, T1, M = C.shape
    hg = chart.hg
    ctx = chart.prepare(_repeat(cond, T1))
    a, b = chart.rates(C.reshape(B * T1, M), ctx)
    J = (a - b).reshape(B, T1, hg.H)
    pred = hg.apply_S(_simpson(J, dt).reshape(-1, hg.H)).reshape(B, T1 - 2, M)
    dC = C[:, 2:] - C[:, :-2]
    om = 1.0 / torch.linalg.vector_norm(C[:, 2:], dim=-1, keepdim=True)
    return (((dC - pred) * om) ** 2).sum().double() / ((dC * om) ** 2).sum().double()


class SystemChart:
    """the chart of one system: a NeuralChart with the constants of that system and its code z, which is added to every Conditions"""

    def __init__(s, chart, z, info=None):
        s.chart, s.z, s.info = chart, z, info or {}

    @property
    def hg(s):
        return s.chart.hg

    def conditions(s, cond):
        return _with_code(cond, s.z, s.hg.V)

    def rollout(s, c0, conditions, nsteps):
        """the states (B, nsteps + 1, M) from c0 (B, M) at the sampling step of the context"""
        return s.chart.rollout(c0, s.conditions(conditions), nsteps)

    @torch.no_grad()
    def rates(s, c, conditions):
        return s.chart.rates(c, s.conditions(conditions))

    def flux(s, c, conditions):
        return s.chart.flux(c, s.conditions(conditions))

    def force(s, c, conditions):
        return s.chart.force(c, s.conditions(conditions))

    def entropy_production(s, c, conditions):
        return s.chart.entropy_production(c, s.conditions(conditions))

    def mobility(s, c, conditions):
        return s.chart.mobility(c, s.conditions(conditions))

    @torch.no_grad()
    def excess_potential(s, c, conditions):
        """the excess potential of this system at the states c (B, M)"""
        return s.chart.free_energy.correction(c, s.chart.prepare(s.conditions(conditions)))

    @torch.no_grad()
    def virial_coefficients(s):
        """the packed coefficients of B (upper triangle, row by row) of this system, or None for the MLP decoder"""
        fe = s.chart.free_energy
        if not fe.virial:
            return None
        z = s.z.to(fe.B.dtype)
        coef = fe.coefficients(dict(raw=dict(site=z[None, None, :])))
        return (fe.B if coef is None else coef[0, 0]).detach().cpu()

    def virial_matrix(s):
        coef = s.virial_coefficients()
        if coef is None:
            return None
        fe = s.chart.free_energy
        B = torch.zeros(fe.NS, fe.NS, dtype=coef.dtype).index_put((fe.iu[0].cpu(), fe.iu[1].cpu()), coef)
        return B + B.T - torch.diag(torch.diagonal(B))

    def refine(s, trajectories, steps=50, lr=1e-4, seed=0, log=_quiet):
        """a few rollout steps on every parameter of this system's chart (neuralchart.fit.train through NeuralChart.refine), z fixed"""
        tr = trajectories
        t0 = time.time()
        info = s.chart.refine(Trajectories(tr.c, s.conditions(tr.conditions), dt=tr.dt), iters=steps, seed=seed, log=log, lr=lr)
        info['time_s'] = time.time() - t0
        s.info['refine'] = info
        return s


class FunctionalChart(nn.Module):
    """hypergraph, chemostats   as for NeuralChart
    code_dim        the dimension d of the system code
    excess          True: the MLP excess free energy reads z;  'virial': the virial coefficients are B_0 + MLP(z)
    hidden          the width of the encoder
    neighbours      the tokens also carry the neighbour differences of the log densities and conditions (see tokens)
    material        False: no mobility network g_theta, one constant per hyperedge class (the chart-const-k variant)
    residual        the tokens also carry what the closed-form step with G = 0 leaves unexplained, and its constants (ideal_residual)
    linearised      with residual: the shared features also carry the virial coefficients of a few Gauss-Newton steps from the ideal fit
                    (linearised_virial)
    n_in            the number of token features (set by the first fit)"""

    def __init__(s, hypergraph, chemostats=None, code_dim=8, excess=True, hidden=128, neighbours=False, material=True, residual=False,
                 linearised=False, n_in=None):
        super().__init__()
        s.hg = hypergraph
        s.args = dict(chemostats=chemostats, code_dim=code_dim, excess=excess, hidden=hidden, neighbours=neighbours, material=material,
                      residual=residual, linearised=linearised, n_in=n_in)
        s.chart = NeuralChart(hypergraph, chemostats=chemostats, excess=excess, site_descriptors=code_dim, material=material)
        s.ideal = NeuralChart(hypergraph, chemostats=chemostats, excess=False, material=False) if residual else None
        s.lin = NeuralChart(hypergraph, chemostats=chemostats, excess='virial', material=False) if residual and linearised else None
        s.encoder = SetEncoder(n_in, code_dim, hidden) if n_in else None
        s.history = []

    @property
    def device(s):
        return s.chart.dt.device

    def _build_encoder(s, systems):
        tr = systems[0]
        n_in = s._tokens(tr.c[:1, :6], tr.conditions.take(slice(0, 1)), tr.dt).shape[-1]
        s.args['n_in'] = n_in
        s.encoder = SetEncoder(n_in, s.args['code_dim'], s.args['hidden']).to(s.device)
        g = np.random.default_rng(0)
        sample = []
        for i in g.choice(len(systems), min(32, len(systems)), replace=False):
            t = systems[i]
            x = s._tokens(t.c, t.conditions, t.dt)
            sample.append(x[torch.as_tensor(g.choice(len(x), min(len(x), 8192), replace=False), device=x.device)])
        s.encoder.set_normalisation(torch.cat(sample))

    def _tokens(s, c, cond, dt):
        extra = shared = None
        if s.args.get('residual'):
            extra, shared = ideal_residual(s.ideal, c, cond, dt)
            if s.args.get('linearised'):
                shared = torch.cat([shared, linearised_virial(s.ideal, s.lin, c, cond, dt).to(shared.dtype)])
        return tokens(s.chart.free_energy, c, cond, dt, s.args.get('neighbours', False), extra, shared)

    def encode(s, trajectories, n_tokens=None, rng=None, raw=False):
        """the code z (d,) of the trajectories, standardised with the running statistics (raw=True: before standardisation); n_tokens: a
        random subset of that many tokens (all by default)"""
        tr = trajectories
        x = s._tokens(tr.c, tr.conditions, tr.dt)
        if n_tokens is not None and n_tokens < len(x):
            rng = rng or np.random.default_rng()
            x = x[torch.as_tensor(rng.choice(len(x), n_tokens, replace=False), device=x.device)]
        u = s.encoder(x)
        return u if raw else s.encoder.standardise(u[None])[0]

    def networks(s):
        """the shared parameters that training updates: the encoder, the excess free energy (or its coefficient head) and g_theta"""
        ch = s.chart
        nets = list(ch.free_energy.excess_parameters()) + (list(ch.kinetics.net.parameters()) if ch.kinetics.net is not None else [])
        return list(s.encoder.parameters()) + [p for p in nets if p.requires_grad]

    def system_loss(s, tr, z):
        """the closed-form step for the code z, then the projected residual of the context tr; backpropagates it into the shared networks and
        through z into the encoder.  Returns the residual, or None when the closed-form step or the residual is not finite."""
        zl = z.detach().requires_grad_(True)
        try:
            fit_constants(s.chart, tr.c, _with_code(tr.conditions, zl.detach().double(), s.hg.V), tr.dt)
            loss = projected_residual(s.chart, tr.c, _with_code(tr.conditions, zl, s.hg.V), tr.dt)
        except (AssertionError, np.linalg.LinAlgError, ValueError):
            return None
        if not torch.isfinite(loss):
            return None
        return loss, zl

    def fit(s, systems, steps=STEPS, batch=BATCH, lr=LR, n_tokens=TOKENS, context_sizes=CONTEXT_SIZES, seed=0, val=None, val_every=100,
            log=print, budget_s=None, loss='log'):
        """train on the contexts of the training systems (a list of Trajectories, one per system, all with the same sampling step).  val: a list
        of Trajectories of held-out systems; their projected residual (all tokens, the given trajectories) is logged every val_every steps.
        context_sizes: numbers of trajectories, or (count, steps) for the first `steps` sampling steps of `count` trajectories.
        loss: 'log' averages the logarithm of the projected residual over the systems of a batch, so that a system whose residual is already
        small keeps its weight; 'relative' averages the residual itself.  The closed-form step minimises both."""
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        loss_kind = loss
        dt = systems[0].dt
        s.chart.dt.fill_(dt)
        if s.encoder is None:
            s._build_encoder(systems)
        params = s.networks()
        opt = torch.optim.Adam(params, lr=lr)
        lin = s.chart.linear_parameters()
        t0 = time.time()
        hist, skipped = [], 0
        for it in range(steps):
            p = it / steps if budget_s is None else max(it / steps, (time.time() - t0) / budget_s)
            if p >= 1:
                log(f'functional fit: stopped by the time budget at step {it}')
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
                j = torch.as_tensor(np.sort(rng.choice(tr.c.shape[0], k, replace=False)), device=tr.c.device)
                subs.append(Trajectories(tr.c[j][:, :w + 1], tr.conditions.take(j), dt=tr.dt))
                us.append(s.encode(subs[-1], n_tokens, rng, raw=True))
            Z = s.encoder.standardise(torch.stack(us), training=True)
            gZ = torch.zeros_like(Z)
            losses = []
            for b, sub in enumerate(subs):
                out = s.system_loss(sub, Z[b])
                if out is None:
                    skipped += 1
                    continue
                loss, zl = out
                ((torch.log(loss) if loss_kind == 'log' else loss) / len(idx)).backward()
                gZ[b] = zl.grad
                losses.append(float(loss))
            if losses:
                Z.backward(gZ)
            for q in lin:
                q.grad = None
            if not losses or not all(torch.isfinite(q.grad).all() for q in params if q.grad is not None):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                continue
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            hist.append(float(np.mean(losses)))
            if it % val_every == 0 or it == steps - 1:
                msg = f'functional fit it {it:5d}: projected residual {np.mean(hist[-val_every:]):.4e} gnorm {float(gn):.2e} skipped {skipped} t {time.time() - t0:.0f}s'
                if val:
                    v = s.validate(val)
                    msg += f' | held-out {v:.4e}'
                    s.history.append(dict(it=it, train=float(np.mean(hist[-val_every:])), val=v, t=time.time() - t0))
                log(msg)
        return dict(steps=len(hist), skipped=skipped, time_s=time.time() - t0, final=float(np.mean(hist[-100:])) if hist else None,
                    curve=hist[::10], history=s.history)

    def validate(s, systems):
        """the median projected residual of the systems (Trajectories each) after inference on all of their given trajectories"""
        out = []
        for tr in systems:
            with torch.no_grad():
                z = s.encode(tr)
                try:
                    fit_constants(s.chart, tr.c, _with_code(tr.conditions, z.double(), s.hg.V), tr.dt)
                    out.append(float(projected_residual(s.chart, tr.c, _with_code(tr.conditions, z, s.hg.V), tr.dt)))
                except (AssertionError, np.linalg.LinAlgError, ValueError):
                    out.append(float('inf'))
        return float(np.median(out))

    def infer(s, trajectories, refine_steps=0, lr=1e-4, seed=0):
        """the chart of a new system from its context: one encoder pass and one closed-form solve, no gradient steps (refine_steps > 0
        adds that many rollout steps).  Returns a SystemChart."""
        tr = trajectories
        t0 = time.time()
        with torch.no_grad():
            z = s.encode(tr).detach()
        m = NeuralChart(s.hg, **s.chart.args).to(s.device)
        m.load_state_dict(s.chart.state_dict())
        m.dt.fill_(tr.dt)
        lf = fit_constants(m, tr.c, _with_code(tr.conditions, z.double(), s.hg.V), tr.dt)
        m.eval()
        m.accelerate()
        sc = SystemChart(m, z, dict(linear_fit=lf, infer_time_s=time.time() - t0))
        if refine_steps:
            sc.refine(tr, refine_steps, lr=lr, seed=seed)
        return sc

    def save(s, path):
        torch.save(dict(args=s.args, state=s.state_dict(), hypergraph=s.hg.to_dict(), history=s.history), path)

    @classmethod
    def load(cls, path, hypergraph=None, map_location='cpu'):
        from .graphs import Hypergraph
        d = torch.load(path, map_location=map_location, weights_only=False)
        m = cls(hypergraph or Hypergraph.from_dict(d['hypergraph']), **d['args'])
        m.load_state_dict(d['state'])
        m.history = d.get('history', [])
        return m
