"""HW5 Problem 2: potential of a set of point charges in a grounded box.

24478 particles, each carrying the electron charge q = -e, sit at the (x, y)
positions in particles.dat, inside the box [0, 100]^2 whose four walls are
grounded (phi = 0), as in Newman Example 9.2.  Lengths are taken in metres and
the charge density is the 2D density (C/m^2) of Newman's example, so we solve

    del^2 phi = -rho / eps0.

(a) Cloud-in-cell assignment to an M x M grid, M = 100, with cell (i, j)
    centred on (i + 0.5, j + 0.5).
(b) Jacobi relaxation, stopped when max |phi_new - phi_old| < 1e-10 V.
(c) Gauss-Seidel over-relaxation; the over-relaxation parameter omega that
    minimises the number of iterations is found by golden-ratio search to a
    precision of 0.001.

Boundary: the 100 x 100 cells are surrounded by one layer of ghost cells held
at phi = 0 (the grounded walls), so the array is 102 x 102 and the walls sit
one grid spacing outside the outermost cell centres, i.e. at x = -0.5 and
x = 100.5.  No particle lies within 0.5 of the box edge, so CIC puts no charge
on the ghost layer.

The over-relaxation parameter is quoted in Newman's convention,
    phi <- (1 + omega) * (Gauss-Seidel value) - omega * phi,
which is the textbook SOR parameter minus one (omega_SOR = 1 + omega).
"""
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from numba import njit
from scipy.sparse import diags, identity, kron
from scipy.sparse.linalg import spsolve

from plotstyle import use_science

use_science()

E = 1.602176634e-19       # C
EPS0 = 8.8541878128e-12   # F/m
Q = -E                    # every particle carries the electron charge
M = 100                   # cells per side
A = 1.0                   # grid spacing (m)
TARGET = 1e-10            # V, max change per iteration


# ---------------------------------------------------------------- (a) CIC
def cic_density(x, y, M=M, a=A):
    """Cloud-in-cell charge density on an (M+2) x (M+2) array.

    Index k = i + 1 holds cell i, whose centre is at (i + 0.5) a; indices 0 and
    M + 1 are the grounded ghost layer.  rho[k, l] has k along x and l along y.
    Each particle is a uniform square of side a; the fraction of it that
    overlaps each of the four nearest cells goes to that cell.
    """
    rho = np.zeros((M + 2, M + 2))
    fx, fy = x / a - 0.5, y / a - 0.5          # position in units of cell centres
    i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
    dx, dy = fx - i, fy - j
    for di, wx in ((0, 1 - dx), (1, dx)):
        for dj, wy in ((0, 1 - dy), (1, dy)):
            np.add.at(rho, (i + di + 1, j + dj + 1), Q * wx * wy)
    return rho / a**2


# ---------------------------------------------------------------- reference
def direct_solve(rho, a=A):
    """Exact solution of the same 5-point finite-difference equations."""
    n = rho.shape[0] - 2
    T = diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n))
    I = identity(n)
    lap = (kron(T, I) + kron(I, T)).tocsc() / a**2
    phi = np.zeros_like(rho)
    phi[1:-1, 1:-1] = spsolve(lap, (-rho[1:-1, 1:-1] / EPS0).ravel()).reshape(n, n)
    return phi


# ---------------------------------------------------------------- (b) Jacobi
def jacobi(rho, target=TARGET, a=A, record=False):
    """Jacobi relaxation as in Newman Example 9.1/9.2 (vectorised)."""
    phi = np.zeros_like(rho)
    new = np.zeros_like(rho)
    src = a**2 * rho[1:-1, 1:-1] / (4 * EPS0)
    hist = []
    it = 0
    while True:
        new[1:-1, 1:-1] = 0.25 * (phi[2:, 1:-1] + phi[:-2, 1:-1]
                                  + phi[1:-1, 2:] + phi[1:-1, :-2]) + src
        delta = np.max(np.abs(new - phi))
        phi, new = new, phi
        it += 1
        if record:
            hist.append(delta)
        if delta < target:
            return phi, it, np.array(hist)


# ---------------------------------------------------------------- (c) SOR
@njit(cache=True)
def sor(rho, omega, target, a, maxit):
    """Gauss-Seidel with over-relaxation (Newman's omega), in place, lexicographic.

    Returns (phi, iterations); iterations = maxit + 1 means it did not converge.
    """
    n = rho.shape[0]
    phi = np.zeros_like(rho)
    c = a * a / (4.0 * EPS0)
    for it in range(1, maxit + 1):
        delta = 0.0
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                gs = 0.25 * (phi[i + 1, j] + phi[i - 1, j]
                             + phi[i, j + 1] + phi[i, j - 1]) + c * rho[i, j]
                old = phi[i, j]
                phi[i, j] = (1.0 + omega) * gs - omega * old
                d = abs(phi[i, j] - old)
                if d > delta:
                    delta = d
        if delta < target:
            return phi, it
    return phi, maxit + 1


MAXIT = 200_000


def sor_iterations(rho, omega):
    return sor(rho, omega, TARGET, A, MAXIT)[1]


def golden_section(f, x1, x4, tol):
    """Golden-ratio search for the minimum of f on [x1, x4] (Newman Sec. 6.4).

    Stops when the bracket is narrower than tol.  Returns the history of the
    bracket and of the current best estimate after each step.
    """
    z = (1 + np.sqrt(5)) / 2
    x2 = x4 - (x4 - x1) / z
    x3 = x1 + (x4 - x1) / z
    f2, f3 = f(x2), f(x3)
    hist = [(0, x1, x4, x2 if f2 <= f3 else x3, min(f2, f3), [(x2, f2), (x3, f3)])]
    step = 0
    while x4 - x1 > tol:
        step += 1
        if f2 <= f3:              # minimum lies in [x1, x3]
            x4, x3, f3 = x3, x2, f2
            x2 = x4 - (x4 - x1) / z
            f2 = f(x2)
            new = (x2, f2)
        else:                     # minimum lies in [x2, x4]
            x1, x2, f2 = x2, x3, f3
            x3 = x1 + (x4 - x1) / z
            f3 = f(x3)
            new = (x3, f3)
        best = x2 if f2 <= f3 else x3
        hist.append((step, x1, x4, best, min(f2, f3), [new]))
    return 0.5 * (x1 + x4), hist


def main():
    out = []

    def log(s=""):
        print(s)
        out.append(s)

    x, y = np.loadtxt("particles.dat", unpack=True)
    log(f"particles: {x.size}, x in [{x.min():.3f}, {x.max():.3f}], "
        f"y in [{y.min():.3f}, {y.max():.3f}]")

    # ---------------- (a)
    rho = cic_density(x, y)
    log("\n(a) cloud-in-cell density")
    log(f"  total charge on grid = {rho.sum() * A**2:.6e} C "
        f"(N q = {x.size * Q:.6e} C)")
    log(f"  charge on ghost layer = {rho[[0, -1], :].sum() + rho[1:-1, [0, -1]].sum():.1e}")
    log(f"  min rho = {rho.min():.4e} C/m^2 = {rho.min() / Q:.2f} e/m^2 "
        f"at array index {tuple(int(k) for k in np.unravel_index(rho.argmin(), rho.shape))}")

    exact = direct_solve(rho)
    log(f"  direct sparse solve: phi in [{exact.min():.4e}, {exact.max():.1e}] V")

    # ---------------- (b)
    t0 = time.perf_counter()
    phi_j, n_j, hist_j = jacobi(rho, record=True)
    tj = time.perf_counter() - t0
    err_j = np.max(np.abs(phi_j - exact))
    log("\n(b) Jacobi relaxation, max |change| < 1e-10 V")
    log(f"  iterations = {n_j}  ({tj:.2f} s)")
    log(f"  max |phi - phi_direct| = {err_j:.3e} V "
        f"= {err_j / np.abs(exact).max():.2%} of max |phi|")
    # spectral radius of the Jacobi iteration: cos(pi / (M + 1))
    lam = np.cos(np.pi / (M + 1))
    log(f"  Jacobi spectral radius cos(pi/{M + 1}) = {lam:.6f}; "
        f"measured late-time ratio = {hist_j[-1] / hist_j[-2]:.6f}")
    log(f"  error estimate delta/(1 - lambda) = {TARGET / (1 - lam):.2e} V")

    # tighter targets: how many iterations to get the true error to ~1e-10
    for tgt in (1e-12, 1e-14):
        p, n, _ = jacobi(rho, target=tgt)
        log(f"  target {tgt:.0e}: {n} iterations, max error "
            f"{np.max(np.abs(p - exact)):.2e} V")

    # ---------------- (c)
    sor(rho, 0.9, TARGET, A, 10)   # compile
    log("\n(c) Gauss-Seidel over-relaxation (Newman omega; omega_SOR = 1 + omega)")
    n_gs = sor_iterations(rho, 0.0)
    log(f"  plain Gauss-Seidel (omega = 0): {n_gs} iterations")

    evaluated = {}

    def f(w):
        n = sor_iterations(rho, w)
        evaluated[w] = n
        return n

    w_best, hist = golden_section(f, 0.0, 0.99, 1e-3)
    log("  golden-ratio search on [0, 0.99], tolerance 1e-3:")
    log("   step      x1        x4      best omega  iterations")
    for step, x1, x4, best, fb, _ in hist:
        log(f"   {step:4d}  {x1:.6f}  {x4:.6f}  {best:.6f}  {fb:6d}")
    log(f"  optimal omega = {w_best:.3f} +/- 0.0005  "
        f"(omega_SOR = {1 + w_best:.3f}), {sor_iterations(rho, w_best)} iterations, "
        f"{len(evaluated)} function evaluations")
    w_th = 2 / (1 + np.sin(np.pi / (M + 1))) - 1
    log(f"  theory for the Dirichlet Laplacian: omega = 2/(1+sin(pi/{M + 1})) - 1 "
        f"= {w_th:.4f}, {sor_iterations(rho, w_th)} iterations")

    # brute-force scan to check that the search found the global minimum
    ws = np.round(np.arange(0.80, 0.9901, 0.0005), 4)
    ns = np.array([sor_iterations(rho, w) for w in ws])
    k = ns.argmin()
    log(f"  scan of omega in [0.80, 0.99], step 5e-4: minimum {ns[k]} iterations "
        f"at omega = {ws[k]:.4f}; all omega with <= {ns[k] + 2}: "
        f"{ws[ns <= ns[k] + 2].min():.4f}..{ws[ns <= ns[k] + 2].max():.4f}")
    ws_coarse = np.round(np.arange(0.0, 0.80, 0.01), 3)
    ns_coarse = np.array([sor_iterations(rho, w) for w in ws_coarse])

    phi_s, n_s = sor(rho, w_best, TARGET, A, MAXIT)
    log(f"  SOR at omega = {w_best:.3f}: max |phi - phi_direct| = "
        f"{np.max(np.abs(phi_s - exact)):.2e} V")
    t0 = time.perf_counter()
    for _ in range(20):
        sor(rho, w_best, TARGET, A, MAXIT)
    log(f"  speed-up over Jacobi: {n_j / n_s:.0f}x in iterations, "
        f"{(time.perf_counter() - t0) / 20 * 1e3:.1f} ms per solve")

    with open("results/problem2_output.txt", "w") as fh:
        fh.write("\n".join(out) + "\n")

    # ---------------- figures
    ext = [-1, M + 1, -1, M + 1]   # ghost cells drawn as the outer ring
    # (a) density
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), constrained_layout=True)
    n_e = -rho / E                                  # electrons per m^2
    im = axs[0].imshow(n_e.T, origin="lower", extent=ext, cmap="magma")
    fig.colorbar(im, ax=axs[0], label=r"$-\rho/e$ (electrons m$^{-2}$)", shrink=0.85)
    axs[0].set_title("(a) CIC charge density, linear")
    im = axs[1].imshow(np.where(n_e > 0, n_e, np.nan).T, origin="lower", extent=ext,
                       cmap="magma", norm=LogNorm(vmin=0.05, vmax=n_e.max()))
    fig.colorbar(im, ax=axs[1], label=r"$-\rho/e$ (electrons m$^{-2}$)", shrink=0.85)
    axs[1].set_title("log scale")
    for ax in axs:
        ax.set_xlabel(r"$x$ (m)")
        ax.set_ylabel(r"$y$ (m)")
        ax.grid(False)
    fig.savefig("figs/problem2a_density.png", dpi=200)
    plt.close(fig)

    # (b) potential
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True,
                            gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.08})
    im = axs[0].imshow(phi_j.T * 1e6, origin="lower", extent=ext, cmap="viridis")
    cs = axs[0].contour(np.arange(-1, M + 1) + 0.5, np.arange(-1, M + 1) + 0.5,
                        phi_j.T * 1e6, levels=8, colors="w", linewidths=0.4, linestyles="solid")
    fig.colorbar(im, ax=axs[0], label=r"$\phi$ ($\mu$V)", shrink=0.85)
    axs[0].set_title(f"(b) Jacobi potential, {n_j} iterations")
    axs[0].set_xlabel(r"$x$ (m)")
    axs[0].set_ylabel(r"$y$ (m)")
    axs[0].grid(False)
    it = np.arange(1, n_j + 1)
    axs[1].semilogy(it, hist_j, lw=1, label=r"max $|\Delta\phi|$ per iteration")
    axs[1].axhline(TARGET, color="k", ls=":", lw=0.8)
    axs[1].text(it[-1] * 0.02, TARGET * 1.6, r"target $10^{-10}$ V", fontsize=7)
    axs[1].semilogy(it[-1], err_j, "o", ms=4, color="C3",
                    label=r"true error at stop")
    axs[1].set_xlabel("iteration")
    axs[1].set_ylabel(r"volts")
    axs[1].set_title("convergence")
    axs[1].legend(fontsize=7, loc="lower left")
    fig.savefig("figs/problem2b_potential.png", dpi=200)
    plt.close(fig)

    # (c) golden-ratio search
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
    steps = np.array([h[0] for h in hist])
    lo = np.array([h[1] for h in hist])
    hi = np.array([h[2] for h in hist])
    best = np.array([h[3] for h in hist])
    axs[0].fill_between(steps, lo, hi, step=None, color="C0", alpha=0.2,
                        label="bracket $[x_1, x_4]$")
    axs[0].plot(steps, best, "o-", ms=3, color="C0", label=r"best $\omega$")
    axs[0].axhline(w_th, color="k", ls=":", lw=0.8, label=r"$2/(1+\sin\frac{\pi}{101})-1$")
    axs[0].set_xlabel("golden-ratio step")
    axs[0].set_ylabel(r"$\omega$")
    axs[0].set_ylim(0, 1)
    axs[0].legend(fontsize=7, loc="lower right")
    ins = axs[0].inset_axes([0.42, 0.42, 0.5, 0.3])
    sel = steps >= 6
    ins.fill_between(steps[sel], lo[sel], hi[sel], color="C0", alpha=0.2)
    ins.plot(steps[sel], best[sel], "o-", ms=2, color="C0")
    ins.axhline(w_th, color="k", ls=":", lw=0.8)
    ins.tick_params(labelsize=6)
    ins.set_title("steps $\\geq 6$", fontsize=6)
    axs[0].set_title(rf"(c) search: $\omega = {w_best:.3f}$")

    allw = np.concatenate([ws_coarse, ws])
    alln = np.concatenate([ns_coarse, ns])
    axs[1].semilogy(allw, alln, "-", lw=0.7, color="0.5", label="scan")
    ew = np.array(sorted(evaluated))
    axs[1].semilogy(ew, [evaluated[w] for w in ew], "o", ms=3, color="C3",
                    label="golden-ratio evaluations")
    axs[1].set_xlabel(r"$\omega$")
    axs[1].set_ylabel("iterations to converge")
    axs[1].set_xlim(0, 1)
    axs[1].legend(fontsize=7, loc="upper right")
    ins = axs[1].inset_axes([0.1, 0.1, 0.42, 0.38])
    sel = ws >= 0.9
    ins.plot(ws[sel], ns[sel], "-", lw=0.6, color="0.5")
    ins.plot(ew[ew >= 0.9], [evaluated[w] for w in ew[ew >= 0.9]], "o", ms=2, color="C3")
    ins.tick_params(labelsize=6)
    axs[1].set_title("iterations vs $\\omega$")
    fig.savefig("figs/problem2c_omega.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
