"""Extra sets of the porous-media benchmark for the baselines that need more data than the training set (CoDA, PINN).

train_T0.5, train_T2, train_amp0.5, train_amp2   the 32 training media and fields under four more conditions (100 steps)
support_<set>                                     the media of a test set with new fields U, psi, rho_0: 4 per medium, 100 steps;
                                                  trajectory i is on medium i % 16

    python -m benchmarks.porous_media.extra_data          # after --cmd generate
"""
import json
import os
import time

import numpy as np
import torch

from .data import (M_FLOOR, POR_LOW, POR_TRAIN, POT_ID, PSI_ID, T_TRAIN_DATA, coarse_flux, data_dir_of,
                                          fine_edge_mobility, fine_inputs, geometry, make_pool, projector, sample_gauss, sample_ic,
                                          simulate, truth_mobility_raw)
from .test_sets import CONDITIONS

TRAIN_CONDITIONS = {'train_T0.5': (0.5, 1.0), 'train_T2': (2.0, 1.0), 'train_amp0.5': (1.0, 0.5), 'train_amp2': (1.0, 2.0)}
SUPPORT = ['training_conditions', 'temperature_x0.25', 'temperature_x4', 'drive_x4', 'drive_x8', 'low_porosity']
SUPPORT_SEED = dict(test=7102, low=7103)
N_PER = 4


def support_pool(pool, seed, n_per=N_PER):
    rng = np.random.default_rng(seed)
    nm = len(pool['pore'])
    U, P, R0, med = [], [], [], []
    for _ in range(n_per):
        for m in range(nm):
            U.append(sample_gauss(rng, POT_ID)); P.append(sample_gauss(rng, PSI_ID)); R0.append(sample_ic(rng)); med.append(m)
    return dict(pore=pool['pore'], pmed=pool['pmed'], Upar=np.stack(U), Ppar=np.stack(P), Rpar=np.stack(R0), med=np.array(med))


def main(variant='porous_media', device='cuda'):
    ddir = data_dir_of(variant)
    meta = torch.load(os.path.join(ddir, 'meta.pt'))
    pools = dict(train=make_pool(7001, 32, 1, POR_TRAIN), test=make_pool(7002, 16, 4, POR_TRAIN), low=make_pool(7003, 16, 4, POR_LOW))
    for k in pools:
        assert bool((torch.as_tensor(pools[k]['pore']) == meta['pools'][k]['pore']).all()), k
    chi = {k: torch.as_tensor(v['pore'], dtype=torch.float64, device=device) for k, v in pools.items()}
    Mraw = {k: truth_mobility_raw(v) for k, v in chi.items()}
    C = 1.0 / float(fine_edge_mobility(Mraw['train']).mean())
    assert abs(C - meta['C']) < 1e-12 * abs(C), (C, meta['C'])
    Mface = {k: fine_edge_mobility(C * v + M_FLOOR) for k, v in Mraw.items()}
    g16 = geometry('g16', device)
    proj = projector(g16)
    crowd = bool(meta['crowd'])
    sup = {k: support_pool(pools[k], SUPPORT_SEED[k]) for k in SUPPORT_SEED}
    jobs = {name: ('train', pools['train'], T, amp) for name, (T, amp) in TRAIN_CONDITIONS.items()}
    for s in SUPPORT:
        cd = CONDITIONS[s]
        jobs[f'support_{s}'] = (cd['pool'], sup[cd['pool']], cd['T'], cd['amp'])
    info = {}
    for name, (pool, p, T, amp) in jobs.items():
        U, dpsi, r0 = fine_inputs(p, device)
        med = torch.as_tensor(p['med'], device=device)
        B = U.shape[0]
        Tt = torch.full((B,), T, dtype=torch.float64, device=device); At = torch.full((B,), amp, dtype=torch.float64, device=device)
        t1 = time.time()
        Rs, J, _, ns = simulate(r0, Mface[pool][med], U, dpsi, Tt, At, crowd, T_TRAIN_DATA, [proj])
        info[name] = dict(ns_per_DT=ns, sim_time_s=time.time() - t1, min_rho=float(Rs[0].min()), n=B, T=T, amp=amp, pool=pool)
        d = dict(Upar=torch.as_tensor(p['Upar']).float(), Ppar=torch.as_tensor(p['Ppar']).float(), Rpar=torch.as_tensor(p['Rpar']).float(),
                 med=med.cpu(), pool=pool, T=Tt.float().cpu(), amp=At.float().cpu(), rho=Rs[0].float().cpu(), disc='g16',
                 J_end=coarse_flux(J).float().cpu())
        torch.save(d, os.path.join(ddir, f'{name}.tmp')); os.replace(os.path.join(ddir, f'{name}.tmp'), os.path.join(ddir, f'{name}.pt'))
        print(name, json.dumps(info[name]), flush=True)
    json.dump(info, open(os.path.join(ddir, 'extra_info.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
