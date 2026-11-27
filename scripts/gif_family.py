"""Animation of the family benchmark (assets/phosphorylation_family_new_system.gif): a new system of the family, every model given the
first 25 sampling steps of one trajectory of that system on the 4 x 4 grid, rolled out on a 16 x 16 grid under a stronger potential.

    NC_FAMILY_DATA=... NC_FAMILY_OUT=... python -m scripts.gif_family [--system 0] [--kind potential]

Panels: the reference, the chart from the shared mobility law (neuralchart.ChartFamily.infer, no training) and the models trained on
that system alone (Neural Chart with an MLP and with a virial excess free energy, CRNN with mass action).  The scene is fixed by the
reference alone: test system `--system`, one draw of the potential, the drive and the initial state on the larger grid.
"""
import argparse
import json
import os

import numpy as np
import torch

LABELS = {'family': 'Shared mobility law\n(no training)', 'chart': 'One system alone\nNeural Chart, MLP free energy',
          'chart-virial': 'One system alone\nNeural Chart, virial free energy', 'crnn_mass_action': 'One system alone\nCRNN, mass action'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--system', type=int, default=0)
    p.add_argument('--kind', default='potential', choices=['id', 'drive', 'potential'])
    p.add_argument('--n', type=int, default=16)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--species', default='Xp')
    p.add_argument('--out', default='assets/phosphorylation_family_new_system.gif')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    out, data, dev = os.environ['NC_FAMILY_OUT'], os.environ['NC_FAMILY_DATA'], a.device
    import benchmarks.families.models as models
    from benchmarks.families import phosphorylation_mobility as Mo
    from neuralchart import ChartFamily, Conditions, fast
    from neuralchart.chart import RTOL
    from scripts.gif_tools import comparison_gif
    models.P = Mo
    d = Mo.load(data, 'test')
    n0, par = d['n'], Mo.system_params(d, a.system)
    chem = Mo.known_chem_mu0()
    ctx = Mo.trajectories(d, 'context', a.system, 'short', dev)

    # the scene on the larger grid, and its reference
    rng = np.random.default_rng([a.seed, a.system, a.n])
    U, dG, c0 = Mo.sample_trajectory(rng, a.n, a.kind)
    ref = Mo.solve(a.n, par, U, dG, c0, a.steps)                                  # (steps + 1, M)
    cond64 = Conditions(Mo.conditions(torch.tensor(U, dtype=torch.float64)[None], torch.tensor([dG], dtype=torch.float64))).to(dev)
    cond = Conditions({k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in cond64.items()})
    start64 = torch.tensor(c0, dtype=torch.float64, device=dev)[None]
    start = start64.float()
    hg = Mo.hg_of(a.n)

    rolls, times = {}, {}
    fam = ChartFamily.load(os.path.join(out, 'family_g.pt'), Mo.hg_of(n0), dev).to(dev)
    chart = fam.infer(ctx)
    times['family'] = chart.family_info['infer_time_s']
    rolls['family'] = chart.on(hg).to(dev).accelerate().rollout(start, cond, a.steps)
    for kind in ('chart', 'chart-virial'):
        sc = models.fit_single(kind, ctx, n0, chem, log=lambda *x: None)
        times[kind] = sc.info['time_s']
        rolls[kind] = sc.chart.on(hg).to(dev).accelerate().rollout(start, cond, a.steps)
    sc = models.fit_single('crnn_mass_action', ctx, n0, chem, log=lambda *x: None)
    times['crnn_mass_action'] = sc.info['time_s']
    from benchmarks.reaction_networks import config as RC
    from benchmarks.reaction_networks.models import make_crnn, set_max_sub
    m = make_crnn(a.n, None, True).to(dev).to(next(sc.model.parameters()).dtype)      # the precision of the trained model
    m.load_state_dict({k: v for k, v in sc.model.state_dict().items() if k in dict(m.named_parameters())}, strict=False)
    fast.accelerate(m, control='sample_err', rtol=RTOL, precision='fp32', step=RC.STEP)
    set_max_sub(m, RC.MAXSUB_EVAL)
    m.eval()
    from neuralchart.fit import rollout
    with torch.no_grad():
        rolls['crnn_mass_action'] = rollout(m, dict(cond64), start64, a.steps, ctx.dt)[0]

    V, j = a.n * a.n, ['X', 'Xp', 'E'].index(a.species)
    field = lambda R: np.asarray(R, dtype=np.float64).reshape(-1, 3, V)[:, j].reshape(-1, a.n, a.n)
    frames, titles = [field(ref)], ['Reference\n']
    state_err = {}
    for k, R in rolls.items():
        R = R[0].double().cpu().numpy()
        frames.append(field(R))
        titles.append(LABELS[k])
        e = np.linalg.norm(np.nan_to_num(R[:, :2 * V]) - ref[:, :2 * V], axis=1) / np.linalg.norm(ref[:, :2 * V], axis=1)
        state_err[k] = e
    errs = [None] + [[f'rel. error {e[t]:.1e}' for t in range(len(e))] for e in state_err.values()]
    stride = 2
    tt = np.arange(a.steps + 1)[::stride] * ctx.dt
    r = frames[0]
    mb = comparison_gif(a.out, [f[::stride] for f in frames], titles, times=tt, fps=12, panel_in=2.5, dpi=80,
                        suptitle=f'A new system: 25 time steps on a 4×4 grid, rollout on a {a.n}×{a.n} grid, stronger potential, ΔG = {dG:.2f}',
                        vmin=0.95 * float(np.percentile(r, 0.5)), vmax=1.05 * float(np.percentile(r, 99.5)),
                        extra_titles=[None if e is None else e[::stride] for e in errs], time_label=lambda t: f't = {tt[t]:.1f}')
    summary = dict(system=a.system, kind=a.kind, n=a.n, dG=float(dG), mb=mb, time_s=times,
                   final_error={k: float(e[-1]) for k, e in state_err.items()}, max_error={k: float(e.max()) for k, e in state_err.items()})
    json.dump(summary, open(os.path.splitext(a.out)[0] + '.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
