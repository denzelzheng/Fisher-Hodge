"""The latent family of phosphorylation cycles with one state-dependent mobility law shared by the whole family.

Everything is as in benchmarks.families.phosphorylation_latent (the virial matrix from the crowding fraction and the ionic strength, the
per-system kinetic factors, the sets), and in addition every symmetric rate constant is multiplied by

    m_h(c) = 1 / (1 + s_h / K_MOB),     s_h = sum over the species of cbar_h,

with cbar_h the mean, over the cells hyperedge h touches, of the local densities: the input of the mobility network of a chart.  The law and
K_MOB are the same in every system and are never given to the models.  The force is unchanged.
"""
import numpy as np
import torch

from . import phosphorylation_latent as L
from .phosphorylation_latent import (DT, N_CONTEXT, N_TEST, N_VAL, PAIRS, PARAMS, SHORT, SPLITS, TEST_SETS, W_CONTEXT, W_TEST, conditions,
                                     excess_potential, hg_of, known_chem_mu0, load, log_constants, sample_params, sample_trajectory,
                                     system_params, trajectories, true_log_k, true_virial, virial_matrix)

K_MOB = 0.5


def _ends(hg):
    """the two cells of every hyperedge (the same cell twice for a reaction)"""
    odd = np.asarray(hg.meta['odd'])
    site = np.asarray(hg.meta['site'])
    return np.where(odd, np.asarray(hg.meta['et']), site), np.where(odd, np.asarray(hg.meta['eh']), site)


def mobility_log_factor(hg, c):
    """log m_h at the states c (..., M), (..., H)"""
    c = torch.as_tensor(c)
    V = hg.V
    rho = c.reshape(*c.shape[:-1], -1, V).sum(-2)                       # total local density per cell
    t, h = (torch.as_tensor(x, device=c.device) for x in _ends(hg))
    s = 0.5 * (rho[..., t] + rho[..., h])
    return -torch.log1p(s / K_MOB)


def true_rates(hg, p, U, dG, c):
    a, b = L.true_rates(hg, p, U, dG, c)
    f = torch.exp(mobility_log_factor(hg, torch.as_tensor(c).double().cpu()))
    return a * f, b * f


def solve(n, p, U, dG, c0, nsteps):
    """DOP853 (rtol 1e-10, atol 1e-12) in float64, sampled every DT: (nsteps + 1, M)"""
    from scipy.integrate import solve_ivp
    hg = hg_of(n)
    la, lb = log_constants(hg, p, torch.as_tensor(U)[None], torch.tensor([dG]))
    ka, kb = np.exp(la[0].numpy()), np.exp(lb[0].numpy())
    Np, Nm = hg.Np.tocsr(), hg.Nm.tocsr()
    S = (hg.Nm - hg.Np).T.tocsr()
    B = virial_matrix(p['phi'], p['I'])
    V = n * n
    t_, h_ = _ends(hg)

    def rhs(t, x):
        X = x.reshape(3, V)
        L_ = np.log(np.maximum(x, 1e-300)) + (B @ X).ravel()
        rho = X.sum(0)
        m = 1.0 / (1.0 + 0.5 * (rho[t_] + rho[h_]) / K_MOB)
        return S @ (m * (ka * np.exp(Np @ L_) - kb * np.exp(Nm @ L_)))
    ts = np.arange(nsteps + 1) * DT
    sol = solve_ivp(rhs, (0, ts[-1]), c0, method='DOP853', t_eval=ts, rtol=1e-10, atol=1e-12)
    assert sol.success and sol.y.min() > 0, sol.message
    return sol.y.T


def make_system(args):
    return L.make_system(args, solver=solve)


def generate(out, n=4, workers=48):
    return L.generate(out, n, workers, maker=make_system)
