"""CoDA, context-informed dynamics adaptation (Kirchmeyer, Yin, Dona, Baskiotis, Rakotomamonjy, Gallinari, ICML 2022,
arXiv 2202.01889), for any backbone whose parametrised layers are linear in their weights.

Environment e has the weights theta_e = theta_c + W xi_e.  theta_c and the linear decoder W (d_theta x d_xi, no bias) are
shared; the context xi_e (d_xi, initialised at 0) belongs to e.  Training fits theta_c, W and the training contexts with
the regulariser lambda_xi sum_e |xi_e|^2 + lambda_Omega Omega(W): CoDA-l1 takes Omega(W) = sum_i |W_i,:|_2 over the rows
(one row per real scalar weight, real and imaginary parts of complex weights apart), CoDA-l2 takes |W|_F^2.  Adaptation
freezes theta_c and W and fits a new context from 0 with the same loss plus lambda_xi |xi|^2.  Every layer obeys
layer(x; theta_c + sum_k xi_k W_k) = layer(x; theta_c) + sum_k xi_k layer(x; W_k), so one batch can mix environments.
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call


def _uniform(shape, dtype, b):
    if dtype.is_complex:
        return torch.complex(torch.empty(shape).uniform_(-b, b), torch.empty(shape).uniform_(-b, b)).to(dtype)
    return torch.empty(shape, dtype=dtype).uniform_(-b, b)


class ContextLayer(nn.Module):
    """a layer with the per-sample weights theta_c + sum_k xi_k W_k; W initialised like nn.Linear(d_xi, d_theta, bias=False)"""
    def __init__(s, layer, dxi):
        super().__init__()
        s.layer = layer
        s.keys = [n for n, _ in layer.named_parameters(recurse=False)]
        s.W = nn.ParameterDict({n: nn.Parameter(_uniform((dxi,) + p.shape, p.dtype, 1 / math.sqrt(dxi)))
                                for n, p in layer.named_parameters(recurse=False)})
        s.xi = None

    def forward(s, x):
        y = s.layer(x)
        for k in range(s.xi.shape[1]):
            yk = functional_call(s.layer, {n: s.W[n][k] for n in s.keys}, (x,))
            y = y + s.xi[:, k].reshape(-1, *[1] * (y.dim() - 1)).to(y.dtype) * yk
        return y


class CoDA(nn.Module):
    """a backbone net with CoDA weights: every module with own parameters becomes a ContextLayer (in place); contexts of
    n_env training environments and one adapted context xi_new (environment index -1)"""
    def __init__(s, net, n_env, dxi=2):
        super().__init__()
        s.dxi = dxi
        targets = [n for n, m in net.named_modules() if any(True for _ in m.parameters(recurse=False))]
        for name in targets:
            parent, _, leaf = name.rpartition('.')
            p = net.get_submodule(parent) if parent else net
            setattr(p, leaf, ContextLayer(getattr(p, leaf), dxi))
        s.net = net
        s.layers = [m for m in net.modules() if isinstance(m, ContextLayer)]
        s.contexts = nn.Parameter(torch.zeros(n_env, dxi))
        s.xi_new = nn.Parameter(torch.zeros(dxi))

    def shared_parameters(s):
        return [p for m in s.layers for p in m.layer.parameters()]

    def decoder_parameters(s):
        return [p for m in s.layers for p in m.W.values()]

    def context(s, env):
        """the contexts (B, d_xi) of the environment indices env (B,); -1 is the adapted context"""
        return torch.where((env >= 0)[:, None], s.contexts[env.clamp_min(0)], s.xi_new[None])

    def forward(s, x, xi):
        for m in s.layers:
            m.xi = xi
        return s.net(x)

    def omega(s, norm='l1'):
        """Omega(W): CoDA-l1 the sum of the row norms, CoDA-l2 the squared Frobenius norm"""
        tot = 0.0
        for W in s.decoder_parameters():
            Wr = torch.view_as_real(W) if W.is_complex() else W
            tot = tot + (Wr.flatten(1).norm(dim=0).sum() if norm == 'l1' else (Wr ** 2).sum())
        return tot

    def regulariser(s, lam_xi, lam_omega, norm='l1'):
        return lam_xi * (s.contexts ** 2).sum() + lam_omega * s.omega(norm)

    def counts(s):
        n = lambda ps: sum(p.numel() for p in ps)
        return dict(shared=n(s.shared_parameters()), W=n(s.decoder_parameters()), contexts=s.contexts.numel(), d_xi=s.dxi)


def fit(model, tr, params, iters, seed, dt, reg=None, batch=8, lr=1e-3, kmin=4, kmax=20, eta_min=1e-5, cosine=True, log=print, at=(), callback=None):
    """the rollout trainer of neuralchart.fit.train (K in [kmin, kmax] steps from a random start, relative L2 loss, Adam with
    a cosine or constant learning rate, gradient clip 1) on the given parameters, plus a regulariser reg(); callback(n) after n steps for
    every n in at"""
    rng = np.random.default_rng(10_000 + seed)
    Cs = tr['c']; ntr = Cs.shape[0]; window = Cs.shape[1] - 1
    opt = torch.optim.Adam(params, lr=lr)
    hist, t0 = [], time.time()
    model.train()
    for it in range(iters):
        for g in opt.param_groups:
            g['lr'] = eta_min + (lr - eta_min) * 0.5 * (1 + math.cos(math.pi * it / iters)) if cosine else lr
        idx = torch.tensor(rng.choice(ntr, min(batch, ntr), replace=False), device=Cs.device)
        K = int(rng.integers(kmin, min(kmax, window) + 1))
        st = torch.tensor(rng.integers(0, window - K + 1, size=len(idx)), device=Cs.device)
        ctx = model.prepare({k: v[idx] for k, v in tr['drive'].items()})
        c = Cs[idx, st]
        loss = 0.0
        for k in range(1, K + 1):
            c, _ = model.advance(c, ctx, dt)
            y = Cs[idx, st + k]
            loss = loss + (((c - y) ** 2).sum(-1) / (y ** 2).sum(-1)).mean()
        loss = loss / K
        tot = loss + (reg() if reg is not None else 0.0)
        opt.zero_grad(set_to_none=True); tot.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        hist.append(float(loss.detach()))
        if log is not None and (it % 200 == 0 or it == iters - 1):
            log(f'it {it:5d} loss {np.mean(hist[-200:]):.4e} total {float(tot.detach()):.4e} gnorm {float(gn):.2e} '
                f'lr {opt.param_groups[0]["lr"]:.2e} t {time.time() - t0:.0f}s')
        if it + 1 in at:
            callback(it + 1)
    model.eval()
    return dict(time_s=time.time() - t0, final_loss=float(np.mean(hist[-100:])))


def adapt(model, coda, sup, iters, lr, seed, dt, lam_xi, batch=8, log=None, at=(), callback=None):
    """a new context from 0 on the support trajectories sup (drive['env'] = -1), theta_c and W frozen, Adam with a constant
    learning rate (as the official adaptation code)"""
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        coda.xi_new.zero_()
    coda.xi_new.requires_grad_(True)
    info = fit(model, sup, [coda.xi_new], iters, seed, dt, reg=lambda: lam_xi * (coda.xi_new ** 2).sum(), batch=batch, lr=lr, cosine=False, log=log,
               at=at, callback=callback)
    coda.xi_new.requires_grad_(False)
    return dict(info, xi=coda.xi_new.detach().cpu().tolist())
