"""Physics-informed neural networks (Raissi, Perdikaris and Karniadakis, J. Comput. Phys. 378, 2019) for the heterogeneous
Fokker-Planck equation of the porous-media benchmark on the unit torus,

    d_t rho = D div( M(x) [ T grad rho + rho grad U - amp rho F ] ),   F = (d_y psi, -d_x psi),

U, psi sums of periodic Gaussians given by their parameters (G, K, 4) = (cx, cy, a, s), M = diag(M_x, M_y) > 0.

Networks.  G independent problems train at once as stacked tanh MLPs (every layer one weight tensor with a leading group
axis).  Space enters through periodic Fourier features sin, cos(2 pi k x), sin, cos(2 pi k y), k = 1..nf, so every network
is exactly periodic; time enters as a coordinate tau in [-1, 1] over the interval of the network.
    density   rho_theta(x, y, tau) = 1 + MLP(features, tau)
    mobility  M_phi(x, y) = exp(MLP(features)), two outputs M_x, M_y; coordinates only
Residual.  The continuous equation by automatic differentiation: the flux q = M (T grad rho + rho grad U - amp rho F) from
the first derivatives of rho, then div q by differentiating q.
Data.  Cell averages on the n x n grid; the cell average of a network is the 2 x 2 Gauss-Legendre rule of the cell.

identify   inverse problem: one density network per trajectory and one mobility network per medium, data + residual loss
forward    forward problem with frozen mobility networks from the initial cell averages, time marching in windows: every
           window is a new time interval, its network starts from the weights of the previous window, its initial
           condition is the previous network at the end of the previous window (cell averages in the first window)
"""
import copy
import math
import time

import torch
import torch.nn as nn

D = 0.08


def gauss(par, X, grad=False):
    """sums of periodic Gaussians, par (G, K, 4), X (G, P, 2) -> values (G, P) or gradients (G, P, 2); differentiable in X"""
    cx, cy, a, s = (par[:, None, :, i] for i in range(4))
    x, y = X[..., 0:1], X[..., 1:2]
    g = a * torch.exp(-(torch.sin(math.pi * (x - cx)) ** 2 + torch.sin(math.pi * (y - cy)) ** 2) / (2 * math.pi ** 2 * s * s))
    if not grad:
        return g.sum(-1)
    f = -g / (2 * math.pi * s * s)
    return torch.stack([(f * torch.sin(2 * math.pi * (x - cx))).sum(-1), (f * torch.sin(2 * math.pi * (y - cy))).sum(-1)], -1)


def features(xy, nf):
    """periodic Fourier features (..., 4 nf) of points xy (..., 2)"""
    k = 2 * math.pi * torch.arange(1, nf + 1, device=xy.device, dtype=xy.dtype)
    a = xy[..., None] * k
    return torch.cat([torch.sin(a), torch.cos(a)], -1).flatten(-2)


class StackedMLP(nn.Module):
    """G independent tanh MLPs, x (G, P, din) -> (G, P, dout); Glorot-normal weights, zero biases"""
    def __init__(s, G, din, width, depth, dout):
        super().__init__()
        dims = [din] + [width] * depth + [dout]
        s.W = nn.ParameterList([nn.Parameter(torch.randn(G, a, b) * math.sqrt(2 / (a + b))) for a, b in zip(dims[:-1], dims[1:])])
        s.b = nn.ParameterList([nn.Parameter(torch.zeros(G, 1, b)) for b in dims[1:]])

    def forward(s, x):
        for i, (W, b) in enumerate(zip(s.W, s.b)):
            x = torch.baddbmm(b, x, W)
            if i < len(s.W) - 1:
                x = torch.tanh(x)
        return x

    def take(s, idx):
        """a frozen copy holding the networks idx"""
        new = copy.deepcopy(s)
        for p, q in zip(new.parameters(), s.parameters()):
            p.data = q.data[idx].clone()
            p.requires_grad_(False)
        return new


class Density(nn.Module):
    """rho_theta(x, y, tau) = 1 + MLP(features(x, y), tau), X (G, P, 3) -> (G, P)"""
    def __init__(s, G, nf, width, depth):
        super().__init__()
        s.nf = nf
        s.net = StackedMLP(G, 4 * nf + 1, width, depth, 1)

    def forward(s, X):
        return 1 + s.net(torch.cat([features(X[..., :2], s.nf), X[..., 2:]], -1))[..., 0]


class Mobility(nn.Module):
    """M_phi(x, y) = exp(MLP(features(x, y))), xy (G, P, 2) -> (G, P, 2) = (M_x, M_y); zero last layer, so M_phi = 1 at the start
    (the mean edge mobility of the training media)"""
    def __init__(s, G, nf, width, depth):
        super().__init__()
        s.nf = nf
        s.net = StackedMLP(G, 4 * nf, width, depth, 2)
        s.net.W[-1].data.zero_()

    def forward(s, xy):
        return torch.exp(s.net(features(xy, s.nf)))

    def take(s, idx):
        """a frozen copy holding the networks idx"""
        new = copy.deepcopy(s)
        new.net = s.net.take(idx)
        return new

    @staticmethod
    def cat(mobs):
        """one frozen Mobility holding the networks of mobs in order"""
        new = copy.deepcopy(mobs[0])
        for i, p in enumerate(new.parameters()):
            p.data = torch.cat([list(m.parameters())[i].data for m in mobs])
        return new


def pde_terms(rho_fn, mob_fn, X, Upar, Ppar, T, amp, tscale):
    """rho, d_t rho and the right-hand side D div(M [T grad rho + rho grad U - amp rho F]) at X (G, P, 3) = (x, y, tau),
    tscale = d tau / d t.  rho_fn: X -> (G, P), mob_fn: xy -> (G, P, 2); T, amp (G,)"""
    X = X.detach().requires_grad_(True)
    rho = rho_fn(X)
    g = torch.autograd.grad(rho.sum(), X, create_graph=True)[0]
    xy = X[..., :2]
    gP = gauss(Ppar, xy, True)
    F = torch.stack([gP[..., 1], -gP[..., 0]], -1)
    q = mob_fn(xy) * (T[:, None, None] * g[..., :2] + rho[..., None] * (gauss(Upar, xy, True) - amp[:, None, None] * F))
    div = (torch.autograd.grad(q[..., 0].sum(), X, create_graph=True)[0][..., 0]
           + torch.autograd.grad(q[..., 1].sum(), X, create_graph=True)[0][..., 1])
    return rho, tscale * g[..., 2], D * div


def quad_points(n, device):
    """2 x 2 Gauss-Legendre points of the cells of the n x n grid, (n * n * 4, 2), cells in the order of the grid (x fastest)"""
    c = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
    o = torch.tensor([-1.0, 1.0], device=device) * 0.5 / (n * math.sqrt(3))
    Y, X = torch.meshgrid(c, c, indexing='ij')
    oy, ox = torch.meshgrid(o, o, indexing='ij')
    return torch.stack([X.reshape(-1, 1) + ox.reshape(1, -1), Y.reshape(-1, 1) + oy.reshape(1, -1)], -1).reshape(-1, 2)


def cell_avg(rho_fn, Q, tau):
    """cell averages (G, S, V) of rho_fn at the times tau (G, S); Q the quadrature points (4 V, 2)"""
    G, S = tau.shape
    X = torch.cat([Q[None, None].expand(G, S, -1, -1), tau[..., None, None].expand(-1, -1, Q.shape[0], 1)], -1)
    return rho_fn(X.reshape(G, -1, 3)).reshape(G, S, -1, 4).mean(-1)


class TimeMap:
    """the network time tau in [-1, 1] of the interval [t0, t1]: linear (tc = 0) or logarithmic,
    tau = 2 log(1 + (t - t0) / tc) / log(1 + (t1 - t0) / tc) - 1, which resolves the fast start of the interval"""
    def __init__(s, t0, t1, tc):
        s.t0, s.t1, s.tc = t0, t1, tc
        s.L = math.log1p((t1 - t0) / tc) if tc else None

    def tau(s, t):
        return 2 * (t - s.t0) / (s.t1 - s.t0) - 1 if not s.tc else 2 * torch.log1p((t - s.t0) / s.tc) / s.L - 1

    def t(s, tau):
        return s.t0 + (tau + 1) / 2 * (s.t1 - s.t0) if not s.tc else s.t0 + s.tc * torch.expm1((tau + 1) / 2 * s.L)

    def rate(s, tau):
        """d tau / d t"""
        return 2 / (s.t1 - s.t0) if not s.tc else 2 / (s.L * (s.tc + s.t(tau) - s.t0))


def _decay(opt, it, iters, final):
    for gp in opt.param_groups:
        gp['lr'] = gp['lr0'] * final ** (it / iters)


def identify(c, Upar, Ppar, T, amp, n_media, dt, hp, log=print, seed=0):
    """inverse problem.  c (G, S + 1, V) cell averages of G = n_media * K trajectories ordered medium-major (trajectory g on
    medium g // K), observed at t = 0, dt, .., S dt; network time TimeMap(0, S dt, tc_id).  Loss per trajectory: mean squared
    error of the cell averages at n_t random observation times + lam * mean squared residual at n_col collocation points
    uniform in (x, y, tau); the residual term is off for the first warm_id iterations (the density networks first fit the
    data).  Adam with exponential decay, the mobility networks at lr_mob times the learning rate.  Returns (density,
    mobility, record)."""
    torch.manual_seed(seed)
    dev = c.device
    G, S1, V = c.shape
    K = G // n_media
    n = int(round(V ** 0.5))
    tm = TimeMap(0.0, (S1 - 1) * dt, hp['tc_id'])
    rho = Density(G, hp['nf_rho'], hp['width_rho'], hp['depth_rho']).to(dev)
    mob = Mobility(n_media, hp['nf_mob'], hp['width_mob'], hp['depth_mob']).to(dev)
    mob_fn = lambda xy: mob(xy.reshape(n_media, -1, 2)).reshape(*xy.shape)
    opt = torch.optim.Adam([dict(params=rho.parameters(), lr0=hp['lr']), dict(params=mob.parameters(), lr0=hp['lr'] * hp['lr_mob'])], lr=hp['lr'])
    Q = quad_points(n, dev)
    gi = torch.arange(G, device=dev)[:, None]
    rec, t0 = [], time.time()
    for it in range(hp['iters_id'] + 1):
        _decay(opt, it, hp['iters_id'], hp['lr_final'])
        k = torch.randint(0, S1, (G, hp['n_t']), device=dev)
        ld = ((cell_avg(rho, Q, tm.tau(k * dt)) - c[gi, k]) ** 2).mean((1, 2))
        X = torch.cat([torch.rand(G, hp['n_col'], 2, device=dev), 2 * torch.rand(G, hp['n_col'], 1, device=dev) - 1], -1)
        _, rt, rhs = pde_terms(rho, mob_fn, X, Upar, Ppar, T, amp, tm.rate(X[..., 2]))
        lr_ = ((rt - rhs) ** 2).mean(1)
        if it == hp['iters_id']:
            break
        opt.zero_grad(set_to_none=True)
        (ld + (hp['lam'] if it >= hp['warm_id'] else 0.0) * lr_).sum().backward()
        opt.step()
        if it % hp['log_every'] == 0:
            rec.append(dict(it=it, data=float(ld.detach().mean()), res=float(lr_.detach().mean()), time_s=time.time() - t0))
            log(f'identify it {it} data {rec[-1]["data"]:.3e} residual {rec[-1]["res"]:.3e} {rec[-1]["time_s"]:.0f}s')
    return rho, mob, dict(curve=rec, final_data_mse=ld.detach().cpu().tolist(), final_res_mse=lr_.detach().cpu().tolist(),
                          time_s=time.time() - t0)


def forward(mob, c0, Upar, Ppar, T, amp, windows, dt, hp, log=print, seed=0):
    """forward problem.  mob: frozen Mobility with one network per trajectory, c0 (G, V) initial cell averages, windows the
    boundaries t_0 = 0 < t_1 < .. of the time marching (multiples of dt); network time TimeMap(t_i, t_i+1, tc_fw).  Loss per
    trajectory in a window: lam_ic * initial misfit + mean squared residual at n_col collocation points uniform in
    (x, y, tau).  Returns (cell averages (G, S + 1, V) at t = 0, dt, .., t_last, record per window)."""
    torch.manual_seed(seed)
    dev = c0.device
    G, V = c0.shape
    n = int(round(V ** 0.5))
    Q = quad_points(n, dev)
    rho = Density(G, hp['nf_rho'], hp['width_rho'], hp['depth_rho']).to(dev)
    out, rec, prev = [c0[:, None]], [], None
    for w, (ta, tb) in enumerate(zip(windows[:-1], windows[1:])):
        tw0 = time.time()
        tm = TimeMap(ta, tb, hp['tc_fw'])
        opt = torch.optim.Adam([dict(params=rho.parameters(), lr0=hp['lr_fw'])], lr=hp['lr_fw'])
        for it in range(hp['iters_fw'] + 1):
            _decay(opt, it, hp['iters_fw'], hp['lr_final'])
            if prev is None:
                lic = ((cell_avg(rho, Q, torch.full((G, 1), -1.0, device=dev))[:, 0] - c0) ** 2).mean(1)
            else:
                Xi = torch.cat([torch.rand(G, hp['n_ic'], 2, device=dev), torch.full((G, hp['n_ic'], 1), -1.0, device=dev)], -1)
                with torch.no_grad():
                    tgt = prev(torch.cat([Xi[..., :2], torch.ones_like(Xi[..., 2:])], -1))
                lic = ((rho(Xi) - tgt) ** 2).mean(1)
            X = torch.cat([torch.rand(G, hp['n_col'], 2, device=dev), 2 * torch.rand(G, hp['n_col'], 1, device=dev) - 1], -1)
            _, rt, rhs = pde_terms(rho, mob, X, Upar, Ppar, T, amp, tm.rate(X[..., 2]))
            lr_ = ((rt - rhs) ** 2).mean(1)
            if it == hp['iters_fw']:
                break
            opt.zero_grad(set_to_none=True)
            (hp['lam_ic'] * lic + lr_).sum().backward()
            opt.step()
        rel = (torch.linalg.vector_norm(rt - rhs, dim=1) / torch.linalg.vector_norm(rt, dim=1).clamp_min(1e-12)).detach()
        with torch.no_grad():
            k = torch.arange(round(ta / dt) + 1, round(tb / dt) + 1, device=dev)
            out.append(cell_avg(rho, Q, tm.tau(k * dt)[None].expand(G, -1).float()))
        rec.append(dict(t=[ta, tb], ic_mse=float(lic.detach().mean()), res_mse=float(lr_.detach().mean()),
                        res_mse_per_traj=lr_.detach().cpu().tolist(), res_rel_median=float(rel.median()), time_s=time.time() - tw0))
        log(f'forward window {w} [{ta:g}, {tb:g}] ic {rec[-1]["ic_mse"]:.3e} residual {rec[-1]["res_mse"]:.3e} '
            f'relative residual (median) {rec[-1]["res_rel_median"]:.3e} {rec[-1]["time_s"]:.0f}s')
        prev = copy.deepcopy(rho).requires_grad_(False)
    return torch.cat(out, 1), rec
