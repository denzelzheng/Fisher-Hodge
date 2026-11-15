"""A family of interacting phosphorylation cycles and its reference dynamics.

The network is that of benchmarks.reaction_networks (phosphorylation cycle) on an n x n periodic grid:
    R1  X + E + ATP <-> Xp + E + ADP,    R2  Xp <-> X,    X and Xp diffuse in a potential U, E is immobile.
Every hyperedge is mass action in the activity y = log c + dG(c), with the excess free energy per site
    G = chi1 c_X c_Xp + chi2 c_Xp c_E,    dG_X = chi1 c_Xp,  dG_Xp = chi1 c_X + chi2 c_E,  dG_E = chi2 c_Xp.
A member of the family is fixed by six numbers:
    chi1, chi2             uniform in [-0.3, 0.3]
    f_R1, f_R2, f_X, f_Xp  log-uniform in [0.5, 2]: factors of the rate constant of R1, of both rate constants of R2, and of the
                           diffusion constants of X and of Xp.
One factor multiplies both directions of a reaction, so the equilibrium constants, and with them the standard potentials and the
standard free energies of the chemostats, are those of the reference cycle in every member (k1 = 2, k2 = 1, k2' = 0.02, D = 1).
Only the kinetics and the excess free energy change across the family.

Conditions of a trajectory: the drive dG = log(ATP / ADP) with ATP ADP = 1, and a smooth periodic potential U on the grid (the same
for X and Xp).  Sets per system (sampling step DT = 0.05):
    context           16 trajectories x 100 steps, dG 1-3, potential amplitude 0.7
    train_conditions   4 trajectories x 200 steps, the same ranges
    strong_drive       4 x 200, dG 3-4
    strong_potential   4 x 200, amplitude 1.2 and finer (one more wavenumber)
"""
import math
import os

import numpy as np
import torch

from neuralchart.graphs import Hypergraph

DT = 0.05
SPECIES = ['X', 'Xp', 'E', 'ATP', 'ADP']
REACTIONS = [({'X': 1, 'E': 1, 'ATP': 1}, {'Xp': 1, 'E': 1, 'ADP': 1}), ({'Xp': 1}, {'X': 1})]
K1, K2, K2R, D = 2.0, 1.0, 0.02, 1.0
CHI_RANGE, FACTOR_RANGE = 0.3, (0.5, 2.0)
PARAMS = ('chi1', 'chi2', 'f_R1', 'f_R2', 'f_X', 'f_Xp')
N_CONTEXT, W_CONTEXT, N_TEST, W_TEST = 16, 100, 4, 200
TEST_SETS = {'train_conditions': 'training conditions (ΔG 1–3)', 'strong_drive': 'drive ΔG 3–4',
             'strong_potential': 'stronger, finer potential U'}

_HG = {}


def hg_of(n):
    if n not in _HG:
        _HG[n] = Hypergraph.reaction_transport(SPECIES, REACTIONS, grid_n=n, diffusing=['X', 'Xp'], chemostats=['ATP', 'ADP'])
    return _HG[n]


def sample_params(rng):
    lo, hi = np.log(FACTOR_RANGE)
    return dict(chi1=rng.uniform(-CHI_RANGE, CHI_RANGE), chi2=rng.uniform(-CHI_RANGE, CHI_RANGE),
                **{k: float(np.exp(rng.uniform(lo, hi))) for k in PARAMS[2:]})


def conditions(U, dG):
    """the Conditions of a NeuralChart from the potential U (B, V) and the drive dG (B,)"""
    dG = torch.as_tensor(dG).reshape(-1)
    return dict(U=torch.as_tensor(U), chem_logc=torch.stack([0.5 * dG, -0.5 * dG], 1))


def excess_potential(c, p):
    """the true excess potential (..., 3 V) at the states c (..., 3 V) for the parameters p (dict of floats or of (...) tensors)"""
    x, xp, e = c.chunk(3, -1)
    chi1, chi2 = p['chi1'], p['chi2']
    if torch.is_tensor(chi1) and chi1.dim():
        chi1, chi2 = chi1[..., None], chi2[..., None]
    return torch.cat([chi1 * xp, chi1 * x + chi2 * e, chi2 * xp], -1)


def log_constants(hg, p, U, dG):
    """log a = la + <nu+, y>, log b = lb + <nu-, y>: (B, H) each, for one system p, potentials U (B, V) and drives dG (B,)"""
    U = torch.as_tensor(U, dtype=torch.float64)
    dG = torch.as_tensor(dG, dtype=torch.float64).reshape(-1)
    typ = torch.as_tensor(hg.meta['typ'])
    lk = torch.tensor([math.log(K1 * p['f_R1']), 0.5 * math.log(K2 * K2R) + math.log(p['f_R2']), math.log(D * p['f_X']),
                       math.log(D * p['f_Xp'])], dtype=torch.float64)[typ]
    A = torch.zeros(U.shape[0], hg.H, dtype=torch.float64)
    A[:, typ == 0] = dG[:, None]
    A[:, typ == 1] = math.log(K2 / K2R)
    Uf = torch.cat([U, U, torch.zeros_like(U)], 1)
    dU = hg.dot(Uf, '+') - hg.dot(Uf, '-')
    return lk + 0.5 * dU + 0.5 * A, lk - 0.5 * dU - 0.5 * A


def true_rates(hg, p, U, dG, c):
    """the one-way rates (B, H) of system p at the states c (B, M), float64 on the CPU"""
    la, lb = log_constants(hg, p, U, dG)
    c = torch.as_tensor(c).double().cpu()
    y = torch.log(c) + excess_potential(c, p)
    return torch.exp(la + hg.dot(y, '+')), torch.exp(lb + hg.dot(y, '-'))


def true_log_k(hg, p):
    """the true symmetric rate constant per hyperedge (H,), constant in the state"""
    typ = torch.as_tensor(hg.meta['typ'])
    return torch.tensor([math.log(K1 * p['f_R1']), 0.5 * math.log(K2 * K2R) + math.log(p['f_R2']), math.log(D * p['f_X']),
                         math.log(D * p['f_Xp'])], dtype=torch.float64)[typ]


def true_virial(p):
    """the packed coefficients of the second-virial form of the true excess free energy (XX, XXp, XE, XpXp, XpE, EE)"""
    return np.array([0.0, p['chi1'], 0.0, 0.0, p['chi2'], 0.0])


def solve(n, p, U, dG, c0, nsteps):
    """DOP853 (rtol 1e-10, atol 1e-12) in float64, sampled every DT: (nsteps + 1, M)"""
    from scipy.integrate import solve_ivp
    hg = hg_of(n)
    la, lb = log_constants(hg, p, torch.as_tensor(U)[None], torch.tensor([dG]))
    ka, kb = np.exp(la[0].numpy()), np.exp(lb[0].numpy())
    Np, Nm = hg.Np.tocsr(), hg.Nm.tocsr()
    S = (hg.Nm - hg.Np).T.tocsr()
    chi1, chi2 = p['chi1'], p['chi2']

    def rhs(t, x):
        xv, xp, e = np.split(x, 3)
        L = np.log(np.maximum(x, 1e-300)) + np.concatenate([chi1 * xp, chi1 * xv + chi2 * e, chi2 * xp])
        return S @ (ka * np.exp(Np @ L) - kb * np.exp(Nm @ L))
    ts = np.arange(nsteps + 1) * DT
    sol = solve_ivp(rhs, (0, ts[-1]), c0, method='DOP853', t_eval=ts, rtol=1e-10, atol=1e-12)
    assert sol.success and sol.y.min() > 0, sol.message
    return sol.y.T


def smooth_field(rng, n, K, std):
    """a random periodic field with wavenumbers |k| <= K, zero mean, standard deviation std (flattened)"""
    a, b = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    f = np.zeros((n, n))
    for kx in range(-K, K + 1):
        for ky in range(0, K + 1):
            if (kx, ky) == (0, 0) or kx * kx + ky * ky > K * K or (ky == 0 and kx < 0):
                continue
            ph = 2 * np.pi * (kx * b + ky * a) / n
            f += rng.normal() * np.cos(ph) + rng.normal() * np.sin(ph)
    f -= f.mean()
    return (std * f / (f.std() + 1e-12)).ravel()


def sample_trajectory(rng, n, kind):
    """potential, drive and initial state of one trajectory; kind 'id', 'drive' or 'potential'"""
    K = max(1, n // 4)
    U = smooth_field(rng, n, K + 1, 1.2) if kind == 'potential' else smooth_field(rng, n, K, 0.7)
    dG = rng.uniform(3, 4) if kind == 'drive' else rng.uniform(1, 3)
    X0 = 0.6 * np.exp(smooth_field(rng, n, K, 0.4))
    Xp0 = 0.4 * np.exp(smooth_field(rng, n, K, 0.4))
    E0 = np.exp(smooth_field(rng, n, K, 0.4))
    return U, dG, np.concatenate([X0, Xp0, E0])


def make_system(args):
    """all trajectories of one system: (index, n, seed, with_tests) -> dict"""
    i, n, seed, tests = args
    rng = np.random.default_rng([seed, i])
    p = sample_params(rng)
    sets = [('context', N_CONTEXT, W_CONTEXT, 'id')]
    if tests:
        sets += [('train_conditions', N_TEST, W_TEST, 'id'), ('strong_drive', N_TEST, W_TEST, 'drive'),
                 ('strong_potential', N_TEST, W_TEST, 'potential')]
    out = dict(params=p)
    for name, count, steps, kind in sets:
        Us, dGs, Cs = [], [], []
        for _ in range(count):
            U, dG, c0 = sample_trajectory(rng, n, kind)
            Cs.append(solve(n, p, U, dG, c0, steps)); Us.append(U); dGs.append(dG)
        out[name] = dict(c=np.array(Cs), U=np.array(Us), dG=np.array(dGs))
    return out


SPLITS = dict(train=(192, 11), test=(32, 12))          # (systems, seed)
N_VAL = 16                                             # the last training systems are held out for design choices


def generate(out, n=8, workers=48):
    """<out>/train.pt (192 systems; the last N_VAL with test sets) and <out>/test.pt (32 unseen systems with test sets)"""
    from multiprocessing import get_context
    os.makedirs(out, exist_ok=True)
    for split, (count, seed) in SPLITS.items():
        jobs = [(i, n, seed, split == 'test' or i >= count - N_VAL) for i in range(count)]
        with get_context('fork').Pool(workers) as pool:
            res = pool.map(make_system, jobs)
        d = dict(n=n, params={k: torch.tensor([r['params'][k] for r in res]) for k in PARAMS})
        for name in ['context'] + list(TEST_SETS):
            have = [i for i, r in enumerate(res) if name in r]
            d[name] = dict(index=torch.tensor(have), **{k: torch.tensor(np.stack([res[i][name][k] for i in have])) for k in ('c', 'U', 'dG')})
        torch.save(d, os.path.join(out, f'{split}.pt'))
        c = d['context']['c']
        print(f'{split}: {count} systems, context {tuple(c.shape)}, min {float(c.min()):.3e} max {float(c.max()):.3f}', flush=True)


def load(path, split, device='cpu'):
    d = torch.load(os.path.join(path, f'{split}.pt'))
    return d


def system_params(d, i):
    return {k: float(d['params'][k][i]) for k in PARAMS}


def trajectories(d, name, i, count=None, device='cpu'):
    """the Trajectories of set `name` of system i (its index in the split), the first `count` of them"""
    from neuralchart.data import Trajectories
    s = d[name]
    j = int((s['index'] == i).nonzero()[0, 0])
    k = slice(0, count)
    cond = conditions(s['U'][j, k].double(), s['dG'][j, k].double())
    return Trajectories(s['c'][j, k].double().to(device), {key: v.to(device) for key, v in cond.items()}, dt=DT)


def known_chem_mu0(n=4):
    """the standard free energies of the chemostats in the gauge of the chart (the same in every member of the family): the linear parameters
    of a chart without networks moved onto the true rates of the reference cycle"""
    from neuralchart import NeuralChart
    from neuralchart.fit import set_to_rates
    hg = hg_of(n)
    m = NeuralChart(hg, excess=False, material=False)
    g = torch.Generator().manual_seed(3)
    c = 0.3 + torch.rand(1, hg.M, generator=g, dtype=torch.float64)
    U, dG = 0.5 * torch.randn(1, hg.V, generator=g, dtype=torch.float64), torch.tensor([1.7], dtype=torch.float64)
    p = dict(chi1=0.0, chi2=0.0, f_R1=1.0, f_R2=1.0, f_X=1.0, f_Xp=1.0)
    a, b = true_rates(hg, p, U, dG, c)
    err = set_to_rates(m, c, conditions(U, dG), a[0], b[0])
    assert err < 1e-9, err
    return m.drive.chem_mu0.detach().cpu().tolist()
