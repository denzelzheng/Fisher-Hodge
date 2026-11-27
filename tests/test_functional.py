"""Tests of the functional chart (neuralchart.functional), on the CPU with a small member family of the phosphorylation benchmark."""
import numpy as np
import pytest
import torch

from neuralchart import NeuralChart
from neuralchart.data import Conditions, Trajectories
from neuralchart.fit import _projected_residual_backward, fit_linear
from neuralchart.functional import FunctionalChart, SystemChart, fit_constants, projected_residual, tokens, _with_code
from benchmarks.families import phosphorylation as P

N = 4


def _system(i, count=3, steps=12, seed=5):
    rng = np.random.default_rng([seed, i])
    p = P.sample_params(rng)
    Us, dGs, Cs = [], [], []
    for _ in range(count):
        U, dG, c0 = P.sample_trajectory(rng, N, 'id')
        Cs.append(P.solve(N, p, U, dG, c0, steps)); Us.append(U); dGs.append(dG)
    cond = P.conditions(torch.tensor(np.array(Us)), torch.tensor(dGs))
    return p, Trajectories(torch.tensor(np.array(Cs)), cond, dt=P.DT)


@pytest.fixture(scope='module')
def chem():
    return P.known_chem_mu0()


@pytest.fixture(scope='module')
def systems():
    return [_system(i) for i in range(3)]


def test_tokens_are_log_densities_and_their_derivative(chem):
    hg = P.hg_of(N)
    fc = FunctionalChart(hg, chemostats=chem)
    t = torch.arange(5, dtype=torch.float64) * 0.1
    rate = torch.linspace(-1, 1, hg.M, dtype=torch.float64)
    c = torch.exp(rate[None, None, :] * t[None, :, None])                  # log c is linear in time
    cond = P.conditions(torch.zeros(1, hg.V, dtype=torch.float64), torch.tensor([2.0]))
    x = tokens(fc.chart.free_energy, c, cond, 0.1)
    NS = hg.n_species
    assert x.shape == (3 * hg.V, 2 * NS + 3)
    x = x.reshape(3, hg.V, -1)
    assert torch.allclose(x[0, :, :NS], (rate * t[1]).reshape(NS, hg.V).T)
    assert torch.allclose(x[1, :, NS:2 * NS], rate.reshape(NS, hg.V).T)
    assert torch.allclose(x[0, 0, 2 * NS:], torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64))


def test_windows_give_the_closed_form_step_of_the_whole_trajectories(chem, systems):
    _, tr = systems[0]
    hg = P.hg_of(N)
    a = NeuralChart(hg, chemostats=chem, excess=False)
    b = NeuralChart(hg, chemostats=chem, excess=False)
    for m in (a, b):
        m.dt.fill_(tr.dt)
    la = fit_linear(a, dict(train=tr.as_dict()), tr.dt, log=lambda *x: None)
    lb = fit_constants(b, tr.c, tr.conditions, tr.dt)
    assert abs(la['residual_theta'] - lb['residual_theta']) < 1e-9 * max(1.0, la['residual_theta'])
    for p, q in zip(a.linear_parameters(), b.linear_parameters()):
        assert torch.allclose(p, q, atol=1e-6)


def test_projected_residual_matches_the_batched_one(chem, systems):
    _, tr = systems[1]
    m = NeuralChart(P.hg_of(N), chemostats=chem)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    ref = _projected_residual_backward(m, tr.as_dict(), tr.dt)
    val = float(projected_residual(m, tr.c, tr.conditions, tr.dt))
    assert abs(ref - val) < 1e-5 * ref


def test_the_true_virial_form_leaves_only_the_quadrature_error(chem, systems):
    p, tr = systems[0]
    m = NeuralChart(P.hg_of(N), chemostats=chem, excess='virial', material=False)
    m.dt.fill_(tr.dt)
    with torch.no_grad():
        m.free_energy.B.copy_(torch.tensor([0, p['chi1'], 0, 0, p['chi2'], 0.0]))
    lf = fit_constants(m, tr.c, tr.conditions, tr.dt)
    assert lf['residual_theta'] < 1e-4
    true = P.true_log_k(P.hg_of(N), p)
    typ = torch.as_tensor(P.hg_of(N).meta['typ'])
    for k in range(4):
        assert abs(float(m.kinetics.core[k]) - float(true[typ == k][0])) < 0.05


@pytest.mark.parametrize('excess', [True, 'virial'])
def test_the_gradient_reaches_the_encoder(chem, systems, excess):
    fc = FunctionalChart(P.hg_of(N), chemostats=chem, code_dim=4, excess=excess)
    trs = [tr for _, tr in systems]
    fc.chart.dt.fill_(trs[0].dt)
    fc._build_encoder(trs)
    fe = fc.chart.free_energy
    with torch.no_grad():                      # a decoder whose output reads the code
        for layer in ((fe.b3,) if excess == 'virial' else (fe.l3,)):
            layer.weight.normal_(0, 0.1)
    z = fc.encode(trs[0])
    loss, zl = fc.system_loss(trs[0], z)
    loss.backward()
    z.backward(zl.grad)
    g = sum(float(p.grad.abs().sum()) for p in fc.encoder.parameters() if p.grad is not None)
    assert g > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in fc.networks())


def test_fit_infer_refine_and_reload(chem, systems, tmp_path):
    trs = [tr for _, tr in systems]
    fc = FunctionalChart(P.hg_of(N), chemostats=chem, code_dim=4, excess='virial')
    info = fc.fit(trs, steps=3, batch=2, n_tokens=256, context_sizes=(1, 2), log=lambda *x: None)
    assert info['steps'] >= 1
    sc = fc.infer(trs[2])
    assert isinstance(sc, SystemChart) and sc.z.shape == (4,)
    assert sc.info['linear_fit']['residual_theta'] < 1.0
    tr = trs[2]
    R = sc.rollout(tr.c[:, 0], tr.conditions, 5)
    assert R.shape == (tr.c.shape[0], 6, tr.c.shape[-1]) and torch.isfinite(R).all() and (R > 0).all()
    sig = sc.entropy_production(tr.c[:, 3], tr.conditions)
    assert (sig >= 0).all()
    fe = sc.chart.free_energy
    coef = sc.virial_coefficients()
    expect = fe.coefficients(dict(raw=dict(site=sc.z.double()[None, None, :])))[0, 0]
    assert torch.allclose(coef, expect.detach())
    B = sc.virial_matrix()
    x = torch.rand(7, 3, dtype=torch.float64)
    assert torch.allclose(fe.virial_potential(x, coef), x @ B)
    path = tmp_path / 'fc.pt'
    fc.save(path)
    fc2 = FunctionalChart.load(path)
    sc2 = fc2.infer(trs[2])
    assert torch.allclose(sc.z, sc2.z)
    assert torch.allclose(sc.chart.kinetics.core, sc2.chart.kinetics.core)
    before = sc.chart.kinetics.core.detach().clone()
    sc.refine(tr, steps=2, lr=1e-3)
    assert sc.info['refine']['train_steps_done'] == 2
    assert not torch.allclose(before, sc.chart.kinetics.core)


def test_the_code_reaches_the_excess_potential_of_the_mlp(chem):
    fc = FunctionalChart(P.hg_of(N), chemostats=chem, code_dim=3)
    fe = fc.chart.free_energy
    with torch.no_grad():
        fe.l3.weight.normal_(0, 0.3)
    c = 0.5 + torch.rand(2, P.hg_of(N).M, dtype=torch.float64)
    cond = P.conditions(torch.zeros(2, P.hg_of(N).V, dtype=torch.float64), torch.tensor([1.0, 2.0]))
    mu = [fe.correction(c, fc.chart.prepare(_with_code(cond, z, P.hg_of(N).V))) for z in (torch.zeros(3), torch.ones(3))]
    assert not torch.allclose(mu[0], mu[1])


def test_neighbour_tokens_and_the_constant_mobility_option(chem, systems):
    from neuralchart.functional import neighbour_matrix
    hg = P.hg_of(N)
    L = neighbour_matrix(hg, dtype=torch.float64)
    assert torch.allclose(L.sum(1), torch.zeros(hg.V, dtype=torch.float64))
    assert torch.allclose(torch.diagonal(L), -torch.ones(hg.V, dtype=torch.float64))
    trs = [tr for _, tr in systems]
    fc = FunctionalChart(hg, chemostats=chem, code_dim=3, neighbours=True, material=False)
    x = fc._tokens(trs[0].c, trs[0].conditions, trs[0].dt)
    assert x.shape[-1] == (2 * hg.n_species + 3) + (hg.n_species + 3)
    fc.fit(trs, steps=2, batch=3, n_tokens=128, context_sizes=(1,), log=lambda *a: None)
    assert fc.chart.kinetics.net is None
    assert float(fc.encoder.code_var.sub(1).abs().sum()) > 0          # the running statistics of the codes were updated
    sc = fc.infer(trs[1])
    R = sc.rollout(trs[1].c[:, 0], trs[1].conditions, 3)
    assert torch.isfinite(R).all() and (R > 0).all()


def test_the_latent_family_generator():
    from benchmarks.families import phosphorylation_latent as L
    B = L.virial_matrix(0.2, 0.1)
    assert np.allclose(B, B.T) and (np.abs(B) > 1e-3).all()                  # every pair has a coefficient
    phi, I = np.meshgrid(np.linspace(*L.PHI_RANGE, 7), np.exp(np.linspace(*np.log(L.I_RANGE), 7)))
    for a, b in zip(phi.ravel(), I.ravel()):                                   # the map (phi, I) -> B is locally injective
        h = 1e-6
        J = np.stack([(L.true_virial(dict(phi=a + h, I=b)) - L.true_virial(dict(phi=a, I=b))) / h,
                      (L.true_virial(dict(phi=a, I=b * (1 + h))) - L.true_virial(dict(phi=a, I=b))) / (b * h)], 1)
        assert np.linalg.matrix_rank(J, tol=1e-6) == 2
    rng = np.random.default_rng(0)
    p = L.sample_params(rng)
    U, dG, c0 = L.sample_trajectory(rng, N, 'id')
    C = torch.tensor(L.solve(N, p, U, dG, c0, 10))
    assert (C > 0).all()
    x = C[3].reshape(3, -1)
    assert torch.allclose(L.excess_potential(C[3], p).reshape(3, -1), torch.tensor(L.virial_matrix(p['phi'], p['I'])) @ x)
    tr = Trajectories(C[None], P.conditions(torch.tensor(U)[None], torch.tensor([dG])), dt=P.DT)
    m = NeuralChart(P.hg_of(N), chemostats=P.known_chem_mu0(), excess='virial', material=False)
    with torch.no_grad():
        m.free_energy.B.copy_(torch.as_tensor(L.true_virial(p)))
    assert fit_constants(m, tr.c, tr.conditions, tr.dt)['residual_theta'] < 1e-4   # the truth is in the chart class
    short = L.trajectories(dict(context=dict(index=torch.tensor([0]), c=C[None, None], U=torch.tensor(U)[None, None],
                                             dG=torch.tensor([[dG]]))), 'context', 0, 'short')
    assert short.c.shape[1] == min(L.SHORT, 10) + 1


def test_the_residual_of_the_ideal_fit(chem):
    from neuralchart.functional import ideal_residual
    rng = np.random.default_rng(3)
    p = dict(P.sample_params(rng), chi1=0.0, chi2=0.0)                          # an ideal system: the G = 0 fit explains it
    Cs, Us, dGs = [], [], []
    for _ in range(2):
        U, dG, c0 = P.sample_trajectory(rng, N, 'id')
        Cs.append(P.solve(N, p, U, dG, c0, 12)); Us.append(U); dGs.append(dG)
    tr = Trajectories(torch.tensor(np.array(Cs)), P.conditions(torch.tensor(np.array(Us)), torch.tensor(dGs)), dt=P.DT)
    ideal = NeuralChart(P.hg_of(N), chemostats=chem, excess=False, material=False)
    r, shared = ideal_residual(ideal, tr.c, tr.conditions, tr.dt)
    hg = P.hg_of(N)
    assert r.shape == (2, 11, hg.V, hg.n_species) and shared.shape == (4 + 3,)
    assert float(r.pow(2).mean().sqrt()) < 1e-2                               # quadrature error only
    true = P.true_log_k(hg, p)
    typ = torch.as_tensor(hg.meta['typ'])
    assert abs(float(shared[0]) - float(true[typ == 0][0])) < 0.05


def test_residual_tokens_and_short_contexts(chem, systems):
    trs = [tr for _, tr in systems]
    hg = P.hg_of(N)
    a = FunctionalChart(hg, chemostats=chem, code_dim=3, excess='virial', material=False)
    b = FunctionalChart(hg, chemostats=chem, code_dim=3, excess='virial', material=False, residual=True)
    xa, xb = a._tokens(trs[0].c, trs[0].conditions, trs[0].dt), b._tokens(trs[0].c, trs[0].conditions, trs[0].dt)
    assert xb.shape == (xa.shape[0], xa.shape[1] + hg.n_species + 7)
    assert torch.allclose(xb[:, :xa.shape[1]], xa)
    b.fit(trs, steps=2, batch=2, n_tokens=128, context_sizes=((1, 5), 2), log=lambda *x: None)
    short = Trajectories(trs[1].c[:1, :6], trs[1].conditions.take(slice(0, 1)), dt=trs[1].dt)
    sc = b.infer(short)
    assert torch.isfinite(sc.rollout(trs[1].c[:, 0], trs[1].conditions, 3)).all()


def test_gauss_newton_estimate_of_the_virial_coefficients(chem):
    from benchmarks.families import phosphorylation_latent as L
    from neuralchart.functional import ideal_residual, linearised_virial
    rng = np.random.default_rng(5)
    p = L.sample_params(rng)
    U, dG, c0 = L.sample_trajectory(rng, N, 'id')
    tr = Trajectories(torch.tensor(L.solve(N, p, U, dG, c0, 10))[None], P.conditions(torch.tensor(U)[None], torch.tensor([dG])), dt=P.DT)
    hg = P.hg_of(N)
    ideal = NeuralChart(hg, chemostats=chem, excess=False, material=False)
    lin = NeuralChart(hg, chemostats=chem, excess='virial', material=False)
    ideal_residual(ideal, tr.c, tr.conditions, tr.dt)
    b = linearised_virial(ideal, lin, tr.c, tr.conditions, tr.dt)
    err = float((b - torch.as_tensor(L.true_virial(p))).pow(2).mean().sqrt())
    assert err < 0.05, err
    fc = FunctionalChart(hg, chemostats=chem, code_dim=3, excess='virial', material=False, residual=True, linearised=True)
    x = fc._tokens(tr.c, tr.conditions, tr.dt)
    base = FunctionalChart(hg, chemostats=chem, code_dim=3, excess='virial', material=False, residual=True)._tokens(tr.c, tr.conditions, tr.dt)
    assert x.shape[1] == base.shape[1] + 6


def test_the_shared_mobility_family_and_the_family_model(chem):
    from benchmarks.families import phosphorylation_latent as L, phosphorylation_mobility as Mo
    from benchmarks.families.models import FamilyMobility, fit_single
    hg = P.hg_of(N)
    rng = np.random.default_rng(2)
    trs, ps = [], []
    for _ in range(3):
        p = Mo.sample_params(rng)
        U, dG, c0 = Mo.sample_trajectory(rng, N, 'id')
        C = torch.tensor(Mo.solve(N, p, U, dG, c0, 8))
        trs.append(Trajectories(C[None], P.conditions(torch.tensor(U)[None], torch.tensor([dG])), dt=P.DT))
        ps.append(p)
    c = trs[0].c[0, 3:4]
    lf = Mo.mobility_log_factor(hg, c)
    rho = c.reshape(3, -1).sum(0)
    site = int(np.asarray(hg.meta['site'])[0])
    assert lf.shape == (1, hg.H) and torch.allclose(lf[0, 0], -torch.log1p(rho[site] / Mo.K_MOB))
    U_, dG_ = trs[0].conditions['U'], trs[0].conditions['chem_logc'][:, 0] * 2
    a, b = Mo.true_rates(hg, ps[0], U_, dG_, c)
    a0, b0 = L.true_rates(hg, ps[0], U_, dG_, c)
    assert torch.allclose(a, a0 * torch.exp(lf)) and torch.allclose(b, b0 * torch.exp(lf))
    import benchmarks.families.models as models
    models.P = Mo
    try:
        sc = fit_single('oracle', trs[0], N, chem, params=ps[0])         # the true B and law: only the quadrature error is left
        assert sc.info['linear_fit']['residual_theta'] < 1e-4
        fm = FamilyMobility(hg, chemostats=chem)
        fm.fit(trs[:2], steps=2, batch=2, context_sizes=((1, 5), 1), log=lambda *x: None)
        assert fm.chart.kinetics.net is fm.ideal.kinetics.net
        s2 = fm.infer(trs[2])
        R = s2.rollout(trs[2].c[:, 0], trs[2].conditions, 3)
        assert torch.isfinite(R).all() and (R > 0).all()
    finally:
        models.P = P


def test_chart_family_of_the_library(chem, tmp_path):
    """ChartFamily: one shared mobility network, a NeuralChart per new system without training, and the stored family gives the same chart"""
    from neuralchart import ChartFamily, NeuralChart
    from benchmarks.families import phosphorylation_mobility as Mo
    hg = P.hg_of(N)
    rng = np.random.default_rng(3)
    trs = []
    for _ in range(3):
        p = Mo.sample_params(rng)
        U, dG, c0 = Mo.sample_trajectory(rng, N, 'id')
        C = torch.tensor(Mo.solve(N, p, U, dG, c0, 8))
        trs.append(Trajectories(C[None], P.conditions(torch.tensor(U)[None], torch.tensor([dG])), dt=P.DT))
    fam = ChartFamily(hg, chemostats=chem)
    info = fam.fit(trs[:2], steps=2, batch=2, context_sizes=((1, 5), 1), log=lambda *x: None)
    assert info['steps'] + info['skipped'] >= 1
    chart = fam.infer(trs[2])
    assert isinstance(chart, NeuralChart) and chart.free_energy.virial and 'linear_fit' in chart.family_info
    R = chart.rollout(trs[2].c[:, 0], trs[2].conditions, 3)
    assert torch.isfinite(R).all() and (R > 0).all()
    fam.save(tmp_path / 'family.pt')
    again = ChartFamily.load(tmp_path / 'family.pt', hg).infer(trs[2])
    assert torch.allclose(again.free_energy.B, chart.free_energy.B, atol=1e-6)
