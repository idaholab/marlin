#!/usr/bin/env python3
"""
Reference implementation and convergence benchmark for Marlin's FFT mechanics solver.

`solve_baseline` is a line-by-line port of FFTMechanics::computeBuffer (rfftn over the
spatial dimensions, value dimensions trailing, rank-4 projection tensor, CG warm started
from the previous Newton update, convergence on the Newton update norm).

`solve_pcg` is the proposed solver: Newton-PCG on the stress residual, preconditioned with
the Green operator of a homogeneous isotropic reference medium, optional Eisenstat-Walker
forcing, optional Willot "rotated" finite difference wave vectors, Nyquist modes removed.

Work is counted in tangent applications (each one is paired with exactly one FFT/iFFT pair
in both solvers), which is the dominant cost and is independent of the hardware.
"""
import argparse, math, time
import torch

torch.set_default_dtype(torch.float64)
einsum = torch.einsum

# ---- tensor algebra, identical to MarlinUtils.C ------------------------------------------
trans2 = lambda A: einsum("...ij->...ji", A)
ddot42 = lambda A, B: einsum("...ijkl,...lk->...ij", A, B)
ddot44 = lambda A, B: einsum("...ijkl,...lkmn->...ijmn", A, B)
dot22 = lambda A, B: einsum("...ij,...jk->...ik", A, B)
dot24 = lambda A, B: einsum("...ij,...jkmn->...ikmn", A, B)
dot42 = lambda A, B: einsum("...ijkl,...lm->...ijkm", A, B)
dyad22 = lambda A, B: einsum("...ij,...kl->...ijkl", A, B)


class Grid:
    def __init__(self, n, dim, L=2 * math.pi):
        self.n, self.dim, self.L = n, dim, L
        self.shape = (n,) * dim
        self.h = L / n
        self.sdims = tuple(range(dim))
        ax = torch.arange(n) * self.h
        self.X = torch.stack(torch.meshgrid(*([ax] * dim), indexing="ij"), -1)
        # angular wave numbers, rfft along the last spatial dimension (as DomainAction does)
        ks = [2 * math.pi * torch.fft.fftfreq(n, self.h) for _ in range(dim - 1)]
        ks.append(2 * math.pi * torch.fft.rfftfreq(n, self.h))
        self.q = torch.stack(torch.meshgrid(*ks, indexing="ij"), -1)
        self.Q = (self.q**2).sum(-1)
        i = torch.eye(dim)
        self.I = i.expand(*self.shape, dim, dim)
        self.i = i

    def fft(self, t):
        return torch.fft.rfftn(t, dim=self.sdims)

    def ifft(self, t):
        return torch.fft.irfftn(t, s=self.shape, dim=self.sdims)

    def wavevector(self, scheme="fourier", drop_nyquist=True):
        """Real 'derivative direction' vector field used to build projection/Green operators."""
        xi = self.q * self.h  # in (-pi, pi]
        if scheme == "fourier":
            q = self.q.clone()
            if drop_nyquist and self.n % 2 == 0:
                nyq = (xi.abs() > math.pi - 1e-9).any(-1)
                q[nyq] = 0.0
        elif scheme == "rotated":
            # Willot (2015): q_j ~ (2/h) sin(xi_j/2) prod_{k!=j} cos(xi_k/2); the common complex
            # phase and prefactor cancel in every operator that is homogeneous of degree 0 in q.
            s, c = torch.sin(xi / 2), torch.cos(xi / 2)
            q = torch.empty_like(xi)
            for j in range(self.dim):
                others = [k for k in range(self.dim) if k != j]
                q[..., j] = 2 / self.h * s[..., j] * c[..., others].prod(-1)
                # cos(xi_k/2) vanishes exactly at the Nyquist mode of direction k (even grids);
                # select it by index, as GradientOperator.C does
                if self.n % 2 == 0:
                    for k in others:
                        q[..., j][xi[..., k].abs() > math.pi * (1 - 1 / self.n)] = 0.0
        else:
            raise ValueError(scheme)
        return q


# ---- microstructures ------------------------------------------------------------------------
def phase_field(g, kind, seed=0):
    X = g.X
    if kind == "smooth":  # the test/tests/mechanics case
        return torch.prod(torch.cos(X) / 2 + 0.5, -1)
    if kind == "inclusion":  # sharp circular/spherical inclusion, volume fraction ~ 20-25%
        r = torch.sqrt(((X - g.L / 2 + g.h / 2) ** 2).sum(-1))
        return (r < 0.25 * g.L).double()
    if kind == "random":  # random two-phase voxel microstructure with correlated blobs
        gen = torch.Generator().manual_seed(seed)
        w = torch.randn(g.shape, generator=gen)
        wk = g.fft(w) * torch.exp(-g.Q * (0.12 * g.L / (2 * math.pi)) ** 2 * 8)
        return (g.ifft(wk) > 0).double()
    raise ValueError(kind)


# ---- constitutive model: St. Venant-Kirchhoff, identical to HyperElasticIsotropic ------------
class SVK:
    def __init__(self, g, K, mu):
        d = g.dim
        ones = torch.ones(g.shape)
        i = g.i
        self.I = g.I
        I4 = einsum("il,jk,...->...ijkl", i, i, ones)
        self.I4 = I4
        self.I4rt = einsum("ik,jl,...->...ijkl", i, i, ones)
        I4s = (I4 + self.I4rt) / 2
        II = dyad22(self.I, self.I)
        K = K.reshape(*g.shape, 1, 1, 1, 1)
        mu = mu.reshape(*g.shape, 1, 1, 1, 1)
        self.C4 = K * II + 2.0 * mu * (I4s - II / 3.0)

    def __call__(self, F):
        S = ddot42(self.C4, 0.5 * (dot22(trans2(F), F) - self.I))
        P = dot22(F, S)
        K4 = dot24(S, self.I4) + ddot44(
            ddot44(self.I4rt, dot42(dot24(F, self.C4), trans2(F))), self.I4rt
        )
        return P, K4


# ---- constitutive model: polyconvex Neo-Hookean, identical to NeoHookeanIsotropic ------------
class NeoHookean:
    """W = mu/2 (I1 - 3 - 2 ln J) + lambda/2 (J - 1)^2, lambda = K - 2/3 mu (plane strain in 2D)"""

    def __init__(self, g, K, mu):
        self.mu, self.lam = mu, K - 2.0 * mu / 3.0
        self.I4 = einsum("il,jk", g.i, g.i)

    def __call__(self, F):
        r2 = lambda t: t[..., None, None]
        r4 = lambda t: t[..., None, None, None, None]
        J = torch.linalg.det(F)
        Fi = torch.linalg.inv(F)
        vol = self.lam * J * (J - 1.0)
        P = r2(self.mu) * F + r2(vol - self.mu) * trans2(Fi)
        # the energy is undefined for J <= 0: flag inverted cells so that the solver backtracks
        P = torch.where(r2(J > 0), P, torch.full_like(P, float("nan")))
        K4 = (
            r4(self.mu) * self.I4
            + r4(self.mu - vol) * einsum("...lj,...ik->...ijkl", Fi, Fi)
            + r4(self.lam * J * (2.0 * J - 1.0)) * einsum("...ij,...lk->...ijkl", Fi, Fi)
        )
        return P, K4


def K_dF(K4, dF):
    return trans2(ddot42(K4, trans2(dF)))


# ---- operators ------------------------------------------------------------------------------
def make_green(g, q, lam0=None, mu0=None):
    """Green operator of an isotropic reference medium acting on a stress-like field tau:
    (Gamma tau)_ij = N_ik tau_kl q_l q_j,  N = (q.C0.q)^-1.  lam0=mu0=None gives the plain
    compatibility projection (C0 = identity).  Matrix free: no rank-4 tensor is stored."""
    Q = (q**2).sum(-1, keepdim=True)
    iQ = torch.where(Q == 0, torch.zeros_like(Q), 1.0 / torch.where(Q == 0, torch.ones_like(Q), Q))
    if mu0 is None:
        a, c = iQ, 0.0
    else:
        a, c = iQ / mu0, (lam0 + mu0) / (lam0 + 2 * mu0)

    def gamma(tau):
        t = einsum("...kl,...l->...k", g.fft(tau), q.to(torch.complex128))
        v = a * (t - c * iQ * q * (q * t).sum(-1, keepdim=True)) if mu0 is not None else a * t
        return g.ifft(einsum("...i,...j->...ij", v, q.to(torch.complex128)))

    return gamma


def residual_norm(g, P, q):
    """Equilibrium residual |G P| / |P| for the discrete gradient defined by wave vectors q."""
    G = make_green(g, q)
    Pn = torch.linalg.norm(P).item()
    if not math.isfinite(Pn):  # rejected (e.g. inverted) state
        return float("nan")
    return (torch.linalg.norm(G(P)).item() / Pn) if Pn > 0 else 0.0


# ---- baseline: port of FFTMechanics::computeBuffer -----------------------------------------
def cg_marlin(A, b, x0, tol, maxiter):
    x = x0.clone()
    b_norm = torch.linalg.norm(b).item()
    if b_norm == 0:
        return x, 0, 0.0
    r = b - A(x)
    rn = torch.linalg.norm(r).item()
    if rn <= tol * b_norm:
        return x, 0, rn
    p = r.clone()
    rz = (r * r).sum().item()
    for k in range(maxiter):
        Ap = A(p)
        alpha = rz / (p * Ap).sum().item()
        x = x + alpha * p
        r = r - alpha * Ap
        rn = torch.linalg.norm(r).item()
        if rn <= tol * b_norm:
            return x, k + 1, rn
        rz_new = (r * r).sum().item()
        p = r + rz_new / rz * p
        rz = rz_new
    return x, maxiter, rn


def solve_baseline(g, model, F0, DbarF, l_tol=1e-2, l_max_its=None, nl_rel_tol=1e-5,
                   nl_abs_tol=1e-8, nl_max_its=30, warm_start=True, res_tol=None, log=None):
    d = g.dim
    q, Q = g.q, g.Q[..., None, None]
    M = torch.where(Q == 0, torch.zeros_like(Q), q.unsqueeze(-2) * q.unsqueeze(-1) / torch.where(Q == 0, torch.ones_like(Q), Q))
    Ghat4 = (M.unsqueeze(-3).unsqueeze(-1) * g.i[:, None, None, :].expand(d, d, d, d)).to(torch.complex128)
    G = lambda A2: g.ifft(ddot42(Ghat4, g.fft(A2))).reshape(-1)
    r2 = (*g.shape, d, d)
    nA = [0]
    F = F0
    P, K4 = model(F)

    def G_K_dF(x):
        nA[0] += 1
        return G(K_dF(K4, x.reshape(r2)))

    b = -G_K_dF(DbarF.expand(r2))
    nA[0] = 0
    F = F + DbarF
    Fn = torch.linalg.norm(F).item()
    dFm = torch.zeros_like(b)
    it = 0
    l_max_its = l_max_its or min(g.n**d, 3000)
    while True:
        dFm, _, _ = cg_marlin(G_K_dF, b, dFm if warm_start else torch.zeros_like(b), l_tol, l_max_its)
        F = F + dFm.reshape(r2)
        P, K4 = model(F)
        b = -G(P)
        anorm = torch.linalg.norm(dFm).item()
        res = residual_norm(g, P, g.q)
        if log is not None:
            log.append((it, nA[0], anorm / Fn, res))
        if res_tol is not None:
            done = res < res_tol
        else:
            done = (anorm / Fn < nl_rel_tol or anorm < nl_abs_tol) and it > 0
        if done:
            return F, P, dict(newton=it + 1, applies=nA[0], res=res, ok=True)
        it += 1
        if it > nl_max_its or not math.isfinite(anorm):
            return F, P, dict(newton=it, applies=nA[0], res=res, ok=False)


# ---- proposed: Newton-PCG with reference medium Green operator -------------------------------
def solve_pcg(g, model, F0, DbarF, lam0, mu0, scheme="fourier", l_tol=1e-2, l_max_its=None,
              nl_rel_tol=1e-8, nl_max_its=30, forcing="ew", res_tol=None, log=None,
              precondition=True, line_search=True, max_backtracks=8):
    """Mirrors FFTMechanics::solveReferencePCG. Returns F, P, stats. `applies` counts tangent
    applications plus line search residual evaluations (each costs one FFT pair)."""
    d = g.dim
    q = g.wavevector(scheme)
    gamma = make_green(g, q, lam0, mu0) if precondition else make_green(g, q)
    dot = lambda a, b: (a * b).sum().item()
    nA = 0
    # trial state: apply the macroscopic increment homogeneously
    F = F0 + DbarF
    P, K4 = model(F)
    r = -P
    z = gamma(r)
    rz = dot(r, z)
    l_max_its = l_max_its or min(g.n**d, 3000)
    eta, rz_first, rz_prev = l_tol, rz, None
    it = 0
    while True:
        nl_norm = math.sqrt(max(rz, 0.0))
        res = residual_norm(g, P, q)
        if log is not None:
            log.append((it, nA, nl_norm / math.sqrt(rz_first) if rz_first > 0 else 0.0, res))
        if res_tol is not None:
            done = res < res_tol
        else:
            done = rz_first == 0 or nl_norm <= nl_rel_tol * math.sqrt(rz_first)
        if done:
            return F, P, dict(newton=it, applies=nA, res=res, ok=True)
        if it >= nl_max_its or not math.isfinite(rz):
            return F, P, dict(newton=it, applies=nA, res=res, ok=False)
        # Eisenstat-Walker (choice 2) forcing term
        if forcing == "ew" and rz_prev is not None:
            eta_new = 0.9 * (rz / rz_prev)  # gamma * (|r_k|/|r_k-1|)^2
            if 0.9 * eta**2 > 0.1:
                eta_new = max(eta_new, 0.9 * eta**2)
            eta = min(max(eta_new, 1e-8), l_tol)
        rz_prev = rz
        # PCG on K x = r in the compatible subspace (no projections needed)
        x = torch.zeros_like(r)
        p = z
        rk, rz0, rzk = r, rz, rz
        for k in range(l_max_its):
            Kp = K_dF(K4, p)
            nA += 1
            pKp = dot(p, Kp)
            if pKp <= 0:  # negative curvature: truncate (first iteration: reference medium step)
                if k == 0:
                    x = p
                break
            alpha = rzk / pKp
            x = x + alpha * p
            rk = rk - alpha * Kp
            zk = gamma(rk)
            rz_new = dot(rk, zk)
            if rz_new <= eta**2 * rz0:
                break
            p = zk + rz_new / rzk * p
            rzk = rz_new
        # safeguarded step: halve it while the residual energy norm more than doubles
        s = 1.0
        for bt in range(max_backtracks + 1):
            Ft = F + s * x
            P, K4 = model(Ft)
            r = -P
            z = gamma(r)
            rz_t = dot(r, z)
            if bt > 0:
                nA += 1
            if not line_search or (math.isfinite(rz_t) and rz_t <= 4.0 * rz0) or bt == max_backtracks:
                break
            s *= 0.5
        F, rz = Ft, rz_t
        it += 1


# ---- benchmark driver -----------------------------------------------------------------------
def setup(n, dim, kind, contrast, Ka=1.0, mua=0.5, seed=0, material="svk"):
    g = Grid(n, dim)
    ph = phase_field(g, kind, seed)
    K = (1 - ph) * Ka + ph * Ka * contrast
    mu = (1 - ph) * mua + ph * mua * contrast
    return g, (SVK if material == "svk" else NeoHookean)(g, K, mu), K, mu


def reference(K, mu, rule="minmax"):
    if rule == "minmax":
        K0, mu0 = 0.5 * (K.min() + K.max()), 0.5 * (mu.min() + mu.max())
    else:
        K0, mu0 = K.mean(), mu.mean()
    return (K0 - 2.0 * mu0 / 3.0).item(), mu0.item()


def run_case(n, dim, kind, contrast, shear=0.1, steps=1, res_tol=1e-8, l_tol=1e-2, which=None,
             Ka=1.0, mua=0.5, material="svk"):
    g, model, K, mu = setup(n, dim, kind, contrast, Ka, mua, material=material)
    lam0, mu0 = reference(K, mu, "mean")
    Dbar = torch.zeros(dim, dim)
    Dbar[0, 1] = shear / steps
    kw = dict(l_tol=l_tol, res_tol=res_tol)
    solvers = {
        "as is": lambda F: solve_baseline(g, model, F, Dbar, **kw),
        "as is, x0=0": lambda F: solve_baseline(g, model, F, Dbar, warm_start=False, **kw),
        "PCG": lambda F: solve_pcg(g, model, F, Dbar, lam0, mu0, forcing=None, **kw),
        "PCG+EW": lambda F: solve_pcg(g, model, F, Dbar, lam0, mu0, forcing="ew", **kw),
        "PCG rotated": lambda F: solve_pcg(g, model, F, Dbar, lam0, mu0, scheme="rotated", forcing=None, **kw),
    }
    out = {}
    for name, s in solvers.items():
        if which and name not in which:
            continue
        F = g.I.clone()
        tot = dict(newton=0, applies=0, ok=True, res=0.0)
        t0 = time.perf_counter()
        for _ in range(steps):
            F, P, st = s(F)
            tot["newton"] += st["newton"]
            tot["applies"] += st["applies"]
            tot["ok"] &= st["ok"]
            tot["res"] = st["res"]
            if not st["ok"]:
                break
        tot["time"] = time.perf_counter() - t0
        tot["Pbar01"] = P[..., 0, 1].mean().item()
        out[name] = tot
    return out


def table(title, rows, extra=None):
    print(f"\n### {title}\n")
    names = list(next(iter(rows.values())).keys())
    print("| case | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for case, res in rows.items():
        cells = []
        for nme in names:
            r = res[nme]
            c = f"{r['newton']} / {r['applies']}" + ("" if r["ok"] else " FAIL")
            if extra:
                c += f" ({r[extra]:.6g})"
            cells.append(c)
        print(f"| {case} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    suites = ["contrast", "soft", "neohookean", "resolution", "grid", "poisson", "load", "3d"]
    ap.add_argument("--suite", default="all", choices=suites + ["all"])
    ap.add_argument("--n", type=int, default=63)
    ap.add_argument("--tol", type=float, default=1e-8)
    a = ap.parse_args()
    on = lambda s: a.suite in (s, "all")
    print("cells: Newton iterations / tangent applications (= FFT pairs) to reach |G P|/|P| <", a.tol)
    print("FAIL: not converged within 30 Newton iterations, or stopped at a state rejected by the material model")
    if on("contrast"):
        for kind in ("smooth", "inclusion", "random"):
            rows = {f"contrast {c:g}": run_case(a.n, 2, kind, c, res_tol=a.tol) for c in (10, 100, 1000, 1e4)}
            table(f"2D {kind}, n={a.n}, 10% shear, stiff phase contrast sweep", rows)
    if on("soft"):
        rows = {f"contrast {c:g}": run_case(a.n, 2, "inclusion", c, res_tol=a.tol) for c in (1e-1, 1e-2, 1e-3, 1e-4)}
        table(f"2D soft inclusion, n={a.n}, 10% shear", rows)
    if on("neohookean"):
        rows = {f"contrast {c:g}": run_case(a.n, 2, "inclusion", c, res_tol=a.tol, material="neohookean") for c in (1e4, 100, 1e-2, 1e-3, 1e-4)}
        table(f"2D inclusion, Neo-Hookean phases, n={a.n}, 10% shear", rows)
    if on("poisson"):
        rows = {f"K/mu = {k:g}": run_case(a.n, 2, "inclusion", 10, res_tol=a.tol, Ka=k * 0.5) for k in (2, 20, 200, 2000)}
        table(f"2D inclusion, contrast 10, n={a.n}, approaching incompressibility", rows)
    if on("resolution"):
        rows = {f"n={n}": run_case(n, 2, "inclusion", 100, res_tol=a.tol) for n in (31, 63, 127, 255)}
        table("2D inclusion, contrast 100, resolution sweep; (mean P_xy)", rows, "Pbar01")
    if on("grid"):
        rows = {f"n={n}": run_case(n, 2, "smooth", 10, res_tol=1e-10) for n in (31, 32, 63, 64)}
        table("2D smooth, contrast 10, odd vs even grids, tolerance 1e-10", rows)
    if on("load"):
        rows = {f"shear {s:g}": run_case(a.n, 2, "inclusion", 100, shear=s, res_tol=a.tol) for s in (0.01, 0.1, 0.3, 0.5)}
        table(f"2D inclusion, contrast 100, n={a.n}, load sweep (single step)", rows)
    if on("3d"):
        rows = {f"{k}, contrast {c:g}": run_case(31, 3, k, c, res_tol=a.tol) for k, c in (("smooth", 10), ("inclusion", 100), ("random", 100))}
        table("3D, n=31, 10% shear", rows)
