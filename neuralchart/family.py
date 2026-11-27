"""A family of systems that shares one mobility law.

The systems of a family have the same hypergraph.  Each has its own excess free energy, the virial form G = x^T B x / 2 with its own
coefficients B, and its own class constants and standard potentials.  One mobility network g_theta is shared by all of them and reads
no system code.

From the trajectories of one system the excess free energy and a state-dependent mobility are determined only in combination.  The
family removes this: g_theta is constrained by every system, and the systems differ in B.

    family = ChartFamily(hg, chemostats=[...])
    family.fit(systems)                   # systems: a list of Trajectories, one per training system
    chart = family.infer(context)         # a NeuralChart of a new system: no training
    chart.rollout(c0, Conditions(...), 200); chart.entropy_production(c, Conditions(...))

Training is variable projection across systems.  At each step a batch of systems is drawn and, for each, a context of its
trajectories.  With g_theta fixed, the coefficients of the system follow from the closed-form step without excess free energy,
Gauss-Newton steps for B on the derivative residual (neuralchart.functional.linearised_virial) and the closed-form step for the class
constants and standard potentials.  The loss of the system is the logarithm of its projected derivative residual.  B and the constants
sit at their optimum, so the gradient reaches g_theta only.  Inference on a new system runs the same three solves once.  The network
runs in FP32, the least-squares problems in float64.
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

from .chart import NeuralChart
from .data import Trajectories
from .functional import CONTEXT_SIZES, fit_constants, ideal_residual, linearised_virial, projected_residual

_SOLVE_ERRORS = (AssertionError, np.linalg.LinAlgError, ValueError, RuntimeError)


class ChartFamily(nn.Module):
    """one mobility network g_theta for a family of systems on the hypergraph; see the module docstring"""

    def __init__(s, hypergraph, chemostats=None):
        super().__init__()
        s.hg = hypergraph
        s.args = dict(chemostats=chemostats)
        s.chart = NeuralChart(hypergraph, chemostats=chemostats, excess='virial', material=True)
        s.ideal = NeuralChart(hypergraph, chemostats=chemostats, excess=False, material=True)
        s.ideal.kinetics.net = s.chart.kinetics.net                  # the same g_theta
        s.history = []

    @staticmethod
    def place(chart, ideal, tr):
        """B by Gauss-Newton and the constants by the closed-form step for the trajectories tr, g_theta fixed"""
        ideal_residual(ideal, tr.c, tr.conditions, tr.dt)
        linearised_virial(ideal, chart, tr.c, tr.conditions, tr.dt)
        return fit_constants(chart, tr.c, tr.conditions, tr.dt)

    def fit(s, systems, steps=10000, batch=8, lr=1e-3, seed=0, val=None, val_every=100, log=print, budget_s=None,
            context_sizes=CONTEXT_SIZES, **_):
        """systems: a list of Trajectories, one per system.  context_sizes: the numbers of trajectories drawn as a context, or
        (count, steps) pairs for contexts cut to their first `steps` sampling steps.  budget_s: stop after this many seconds."""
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
                log(f'family fit: stopped by the time budget at step {it}')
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
                except _SOLVE_ERRORS:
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
                msg = (f'family fit it {it:5d}: median projected residual {np.median(hist[-val_every:]):.4e} gnorm {float(gn):.2e} '
                       f'skipped {skipped} t {time.time() - t0:.0f}s')
                if val:
                    v = s.validate(val)
                    msg += f' | held-out {v:.4e}'
                    s.history.append(dict(it=it, train=float(np.median(hist[-val_every:])), val=v, t=time.time() - t0))
                log(msg)
        return dict(steps=len(hist), skipped=skipped, time_s=time.time() - t0, history=s.history)

    @torch.no_grad()
    def validate(s, systems):
        """median projected derivative residual over the systems, each with its own coefficients"""
        out = []
        for tr in systems:
            try:
                s.place(s.chart, s.ideal, tr)
                out.append(float(projected_residual(s.chart, tr.c, tr.conditions, tr.dt)))
            except _SOLVE_ERRORS:
                out.append(float('inf'))
        return float(np.median(out))

    def infer(s, trajectories):
        """the NeuralChart of a new system from its trajectories: g_theta frozen, Gauss-Newton for B, closed-form constants.  The
        report of the closed-form step and the wall time are in chart.family_info."""
        t0 = time.time()
        dev = s.chart.dt.device
        m = NeuralChart(s.hg, chemostats=s.args['chemostats'], excess='virial', material=True).to(dev)
        m.load_state_dict(s.chart.state_dict())
        ideal = NeuralChart(s.hg, chemostats=s.args['chemostats'], excess=False, material=True).to(dev)
        ideal.kinetics.net = m.kinetics.net
        m.dt.fill_(trajectories.dt)
        lf = s.place(m, ideal, trajectories)
        m.eval()
        m.accelerate()
        m.family_info = dict(linear_fit=lf, infer_time_s=time.time() - t0)
        return m

    def save(s, path):
        torch.save(dict(args=s.args, state=s.state_dict(), history=s.history), path)

    @classmethod
    def load(cls, path, hypergraph, map_location='cpu'):
        d = torch.load(path, map_location=map_location, weights_only=False)
        m = cls(hypergraph, **d['args'])
        m.load_state_dict(d['state'])
        m.history = d.get('history', [])
        return m
