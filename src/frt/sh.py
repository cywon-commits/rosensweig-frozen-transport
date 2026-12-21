"""Swift-Hohenberg ramps for Kibble-Zurek defect formation of hexagonal patterns.

    du/dt = eps(t) u - (1 + lap)^2 u + g2 u^2 - u^3 + noise,   eps(t) = eps0 + mu t

Units: critical wavenumber 1, so the hexagon lattice constant is 4 pi / sqrt3 = frt.model.A_LAT and the
pattern's first shell matches |G| = 1 of the transport model.  Pseudo-spectral, ETD1 in the linear part
-(1 - k^2)^2, periodic box, single precision.  Noise: <eta eta> = 2 F delta(x - x') delta(t - t').
"""
import numpy as np
import scipy.fft as sfft
from scipy import ndimage
from scipy.spatial import Delaunay


def wavenumbers(N, dx):
    kx = 2 * np.pi * sfft.fftfreq(N, d=dx)
    ky = 2 * np.pi * sfft.rfftfreq(N, d=dx)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    return KX, KY


def ramp(N=512, dx=np.pi / 4, g2=0.6, mu=1e-3, eps0=-0.2, eps1=None, stop_factor=2.0, eps_max=1.0, dt=0.5,
         F=1e-10, seed=0, save_eps=(), delta=0.5):
    """Run one ramp. Returns (u at the end, eps_hat, eps_end, snapshots {eps: u}).
    eps_hat: first eps at which <u^2> exceeds delta * eps (the KZ 'jump').
    Stop at eps1 if given; otherwise at stop_factor * eps_hat (measurement at a fixed multiple of the
    freeze-out, i.e. after a time ~ eps_hat / mu that scales like the KZ time), capped at eps_max (then held)."""
    rng = np.random.default_rng(seed)
    KX, KY = wavenumbers(N, dx)
    K2 = (KX ** 2 + KY ** 2).astype(np.float32)
    Lk = -(1 - K2) ** 2
    E = np.exp(Lk * dt).astype(np.float32)
    Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt).astype(np.float32)
    u = (1e-6 * rng.standard_normal((N, N))).astype(np.float32)
    uk = sfft.rfft2(u)
    namp = np.float32(np.sqrt(2 * F * dt) / dx)
    eps_hat, snaps = None, {}
    want = sorted(save_eps)
    n, eps_stop, hold = 0, (eps1 if eps1 is not None else np.inf), 0
    while True:
        eps = min(eps0 + mu * dt * n, eps_max)
        if eps >= eps_stop:
            break
        if eps >= eps_max:
            hold += 1
            if hold * dt > 200 / max(eps_max, 1e-3) and eps_hat is None:
                break
        n += 1
        Nl = eps * u + g2 * u * u - u * u * u
        uk = E * uk + Phi * sfft.rfft2(Nl)
        u = sfft.irfft2(uk, s=(N, N)).astype(np.float32)
        if namp > 0:
            u = u + namp * rng.standard_normal((N, N)).astype(np.float32)
            uk = sfft.rfft2(u)
        if eps_hat is None and eps > 0 and n % 10 == 0 and float(np.mean(u * u)) > delta * eps:
            eps_hat = eps
            if eps1 is None:
                eps_stop = min(stop_factor * eps_hat, eps_max + 1e-9)
                if eps_stop <= eps_max and stop_factor * eps_hat > eps_max:
                    eps_stop = np.inf
        if eps_hat is not None and eps >= eps_max and eps1 is None and stop_factor * eps_hat > eps_max:
            # held at eps_max: stop once a time eps_hat / mu has passed since the jump
            if hold * dt > eps_hat / mu:
                break
        while want and eps >= want[0]:
            snaps[want.pop(0)] = u.copy()
    return u, eps_hat, eps, snaps


def peaks(u, dx, frac=0.4, size=5):
    """local maxima of u above frac * max (periodic), positions in physical units"""
    mf = ndimage.maximum_filter(u, size=size, mode='wrap')
    m = (u == mf) & (u > frac * u.max())
    ij = np.argwhere(m).astype(float)
    # sub-pixel refinement by a quadratic fit along each axis (periodic)
    N = u.shape[0]
    out = []
    for i, j in ij.astype(int):
        c = u[i, j]
        di = (u[(i + 1) % N, j] - u[i - 1, j]) / (2 * (2 * c - u[(i + 1) % N, j] - u[i - 1, j]) + 1e-12)
        dj = (u[i, (j + 1) % N] - u[i, j - 1]) / (2 * (2 * c - u[i, (j + 1) % N] - u[i, j - 1]) + 1e-12)
        out.append(((i + np.clip(di, -0.5, 0.5)) * dx, (j + np.clip(dj, -0.5, 0.5)) * dx))
    return np.array(out)


def coordination(P, Lbox):
    """Delaunay coordination numbers of points in a periodic square box of side Lbox"""
    n = len(P)
    shifts = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    Q = np.concatenate([P + Lbox * s for s in shifts])
    tri = Delaunay(Q)
    idx_c = 4 * n                       # the (0, 0) copy is the fifth block
    nb = [set() for _ in range(n)]
    for s in tri.simplices:
        for a_ in s:
            if idx_c <= a_ < idx_c + n:
                for b_ in s:
                    if b_ != a_:
                        nb[a_ - idx_c].add(b_ % n)
    return np.array([len(x) for x in nb])


def defect_stats(u, dx):
    P = peaks(u, dx)
    z = coordination(P, u.shape[0] * dx)
    return dict(n_peaks=len(P), n5=int((z == 5).sum()), n7=int((z == 7).sum()), n_other=int(((z < 5) | (z > 7)).sum()),
                defect_fraction=float((z != 6).mean()))


def psi6(P, Lbox):
    """bond-orientational order psi6 of each point from its periodic Delaunay neighbours"""
    n = len(P)
    shifts = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    Q = np.concatenate([P + Lbox * s for s in shifts])
    tri = Delaunay(Q)
    nb = [set() for _ in range(n)]
    for s in tri.simplices:
        for a_ in s:
            if 4 * n <= a_ < 5 * n:
                for b_ in s:
                    if b_ != a_:
                        nb[a_ - 4 * n].add(b_)
    out = np.zeros(n, complex)
    for i in range(n):
        d = Q[list(nb[i])] - P[i]
        out[i] = np.mean(np.exp(6j * np.arctan2(d[:, 1], d[:, 0])))
    return out


def orientation_length(u, dx, ng=128):
    """1/e length of the psi6 correlation g6(r) (grid of ng^2 bins, periodic)"""
    Lbox = u.shape[0] * dx
    P = peaks(u, dx)
    ps = psi6(P, Lbox)
    gi = (P / Lbox * ng).astype(int) % ng
    S = np.zeros((ng, ng), complex); C = np.zeros((ng, ng))
    np.add.at(S, (gi[:, 0], gi[:, 1]), ps); np.add.at(C, (gi[:, 0], gi[:, 1]), 1)
    F, Fc = np.fft.fft2(S), np.fft.fft2(C)
    num = np.real(np.fft.ifft2(F * np.conj(F))); den = np.real(np.fft.ifft2(Fc * np.conj(Fc)))
    x = np.fft.fftfreq(ng) * Lbox
    X, Y = np.meshgrid(x, x, indexing='ij'); R = np.hypot(X, Y)
    rb = np.arange(0, Lbox / 2, Lbox / ng * 1.5)
    gr = np.array([np.sum(num[(R >= r0) & (R < r1)]) / max(np.sum(den[(R >= r0) & (R < r1)]), 1e-9)
                   for r0, r1 in zip(rb[:-1], rb[1:])])
    gr = gr / gr[0]; rc = 0.5 * (rb[:-1] + rb[1:])
    if not np.any(gr < np.exp(-1)):          # no decay to 1/e inside half the box: report the largest radius
        return float(rc[-1]), rc, gr
    k = int(np.argmax(gr < np.exp(-1)))
    # linear interpolation between the bins around 1/e
    if k > 0:
        r = rc[k - 1] + (np.exp(-1) - gr[k - 1]) * (rc[k] - rc[k - 1]) / (gr[k] - gr[k - 1])
    else:
        r = rc[k]
    return float(r), rc, gr


def ramp_front(N=512, dx=np.pi / 4, g2=1.0, mu=1e-3, v=0.05, eps_floor=-0.2, eps_max=0.3, hold=400.0,
               dt=0.5, F=1e-10, seed=0, center=None):
    """Inhomogeneous ramp: eps(x, t) = clip(eps_floor + mu t - (mu / v) r(x), eps_floor, eps_max), r = periodic
    distance from `center`.  The threshold eps = 0 moves outward at speed v; ahead of it the flat state is
    linearly stable.  Runs until the front has crossed the whole box and eps_max is reached everywhere, then
    `hold` time units more.  Returns u."""
    rng = np.random.default_rng(seed)
    KX, KY = wavenumbers(N, dx)
    K2 = (KX ** 2 + KY ** 2).astype(np.float32)
    Lk = -(1 - K2) ** 2
    E = np.exp(Lk * dt).astype(np.float32)
    Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt).astype(np.float32)
    Lb = N * dx
    x = np.arange(N) * dx
    c = (Lb / 2, Lb / 2) if center is None else center
    ddx = np.abs(x - c[0]); ddx = np.minimum(ddx, Lb - ddx)
    ddy = np.abs(x - c[1]); ddy = np.minimum(ddy, Lb - ddy)
    R = np.hypot(ddx[:, None], ddy[None, :]).astype(np.float32)
    u = (1e-6 * rng.standard_normal((N, N))).astype(np.float32)
    uk = sfft.rfft2(u)
    namp = np.float32(np.sqrt(2 * F * dt) / dx)
    t_end = (eps_max - eps_floor) / mu + R.max() / v + hold
    for n in range(int(t_end / dt)):
        t = n * dt
        eps = np.clip(eps_floor + mu * t - (mu / v) * R, eps_floor, eps_max).astype(np.float32)
        Nl = eps * u + g2 * u * u - u * u * u
        uk = E * uk + Phi * sfft.rfft2(Nl)
        u = sfft.irfft2(uk, s=(N, N)).astype(np.float32)
        if namp > 0:
            u = u + namp * rng.standard_normal((N, N)).astype(np.float32)
            uk = sfft.rfft2(u)
    return u
