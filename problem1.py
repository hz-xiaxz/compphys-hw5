"""HW5 Problem 1 (Newman 9.8): the Schroedinger equation and the Crank-Nicolson method.

An electron (mass M) in a box of length L with infinitely high walls starts as

    psi(x, 0) = exp[-(x - x0)^2 / (2 sigma^2)] exp(i kappa x),

with L = 1e-8 m, x0 = L/2, sigma = 1e-10 m, kappa = 5e10 m^-1.  The box is cut
into N = 1000 slices (a = L/N; psi = 0 at the two walls) and the time step is
h = 1e-18 s.  Crank-Nicolson gives A psi(t+h) = B psi(t) with tridiagonal

    A: a1 = 1 + h i hbar/(2 M a^2) on the diagonal, a2 = -h i hbar/(4 M a^2) off it,
    B: b1 = 1 - h i hbar/(2 M a^2) on the diagonal, b2 =  h i hbar/(4 M a^2) off it.

(a) one step: v = B psi, then solve A psi(t+h) = v with a banded solver.
(b) many steps; snapshots, a space-time map and an animation of Re psi.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.linalg import solve_banded

from plotstyle import use_science

use_science()

HBAR = 1.054571817e-34   # J s
M = 9.109e-31            # kg (value given in the exercise)
L = 1e-8                 # m
N = 1000                 # spatial slices
a = L / N
h = 1e-18                # s
x0, sigma, kappa = L / 2, 1e-10, 5e10

x = np.linspace(0, L, N + 1)          # grid points, walls at x[0] and x[N]
xi = x[1:-1]                          # the N - 1 interior points

c = h * 1j * HBAR / (4 * M * a**2)
a1, a2 = 1 + 2 * c, -c
b1, b2 = 1 - 2 * c, c

# A in the (1, 1) banded storage of scipy.linalg.solve_banded
AB = np.zeros((3, N - 1), dtype=complex)
AB[0, 1:] = a2
AB[1, :] = a1
AB[2, :-1] = a2


def step(psi):
    """Advance the interior values psi (length N-1) by one time step h."""
    v = b1 * psi
    v[1:] += b2 * psi[:-1]
    v[:-1] += b2 * psi[1:]
    return solve_banded((1, 1), AB, v, check_finite=False)


def initial():
    psi = np.exp(-(xi - x0) ** 2 / (2 * sigma**2)) * np.exp(1j * kappa * xi)
    return psi / np.sqrt(np.sum(np.abs(psi) ** 2) * a)     # normalise


def moments(psi):
    p = np.abs(psi) ** 2 * a
    norm = p.sum()
    mean = np.sum(p * xi) / norm
    sd = np.sqrt(np.sum(p * (xi - mean) ** 2) / norm)
    return norm, mean, sd


def main():
    out = []

    def log(s=""):
        print(s)
        out.append(s)

    v_cont = HBAR * kappa / M                       # continuum group velocity
    v_grid = HBAR * np.sin(kappa * a) / (M * a)     # group velocity on the grid
    E = HBAR**2 * kappa**2 / (2 * M)
    log(f"a = {a:.1e} m, h = {h:.0e} s, kappa a = {kappa * a:.3f}")
    log(f"A: a1 = {a1:.6f}, a2 = {a2:.6f}")
    log(f"B: b1 = {b1:.6f}, b2 = {b2:.6f}")
    log(f"E = hbar^2 kappa^2/2M = {E:.3e} J = {E / 1.602176634e-19:.1f} eV, "
        f"E h / hbar = {E * h / HBAR:.3f}")
    log(f"group velocity: continuum hbar kappa/M = {v_cont:.4e} m/s, "
        f"finite-difference hbar sin(kappa a)/(M a) = {v_grid:.4e} m/s")
    # Crank-Nicolson on the grid propagates a plane wave e^{ikx} with frequency
    # w_CN(k) = (2/h) arctan(h w_d(k)/2), w_d(k) = hbar (1 - cos ka)/(M a^2).
    w_d = lambda k: HBAR * (1 - np.cos(k * a)) / (M * a**2)
    w_cn = lambda k: 2 / h * np.arctan(h * w_d(k) / 2)
    dk = 1e7
    v_cn = (w_cn(kappa + dk) - w_cn(kappa - dk)) / (2 * dk)
    curv_cn = (w_cn(kappa + dk) - 2 * w_cn(kappa) + w_cn(kappa - dk)) / dk**2
    # averaging v(k) over the packet's |phi(k)|^2 (std 1/(sigma sqrt 2)) lowers it by
    # exp(-a^2/(4 sigma^2)) for the sin(ka) dependence
    v_cn_packet = v_cn * np.exp(-a**2 / (4 * sigma**2))
    log(f"Crank-Nicolson dispersion: v_g = {v_cn:.4e} m/s, averaged over the packet "
        f"{v_cn_packet:.4e} m/s; d2w/dk2 = {curv_cn:.4e} vs hbar/M = {HBAR / M:.4e}")
    log(f"time to reach the wall (L/2)/v = {L / 2 / v_grid:.3e} s "
        f"= {L / 2 / v_grid / h:.0f} steps")

    # ---------------- (a) one step
    psi = initial()
    psi1 = step(psi.copy())
    # check that psi1 really solves A psi1 = B psi
    Apsi = a1 * psi1
    Apsi[1:] += a2 * psi1[:-1]
    Apsi[:-1] += a2 * psi1[1:]
    Bpsi = b1 * psi
    Bpsi[1:] += b2 * psi[:-1]
    Bpsi[:-1] += b2 * psi[1:]
    log("\n(a) one Crank-Nicolson step")
    log(f"  max |A psi(h) - B psi(0)| = {np.max(np.abs(Apsi - Bpsi)):.1e}")
    log(f"  norm before / after = {moments(psi)[0]:.15f} / {moments(psi1)[0]:.15f}")
    log(f"  max |psi(h) - psi(0)| = {np.max(np.abs(psi1 - psi)):.3e} "
        f"(max |psi(0)| = {np.max(np.abs(psi)):.3e})")

    # ---------------- (b) evolve
    nsteps = 5000
    keep = 10                                   # store every 10th step
    frames = [psi.copy()]
    t = [0.0]
    mom = [moments(psi)]
    p = psi.copy()
    for n in range(1, nsteps + 1):
        p = step(p)
        if n % keep == 0:
            frames.append(p.copy())
            t.append(n * h)
            mom.append(moments(p))
    frames = np.array(frames)
    t = np.array(t)
    norm, mean, sd = np.array(mom).T

    log(f"\n(b) {nsteps} steps, t = 0 .. {nsteps * h:.1e} s")
    log(f"  norm drift max |N(t) - 1| = {np.max(np.abs(norm - 1)):.1e}")
    early = t <= 6e-16
    vfit = np.polyfit(t[early], mean[early], 1)[0]
    log(f"  <x> velocity for t < 6e-16 s: {vfit:.4e} m/s "
        f"({vfit / v_cn_packet - 1:+.2%} vs CN prediction, "
        f"{vfit / v_cont - 1:+.2%} vs continuum)")
    # free spreading of a Gaussian packet: sd(t) = sd0 sqrt(1 + (hbar t/(M sigma^2))^2)
    sd_free = sigma / np.sqrt(2) * np.sqrt(1 + (HBAR * t / (M * sigma**2)) ** 2)
    sd_cn = sigma / np.sqrt(2) * np.sqrt(1 + (curv_cn * t / sigma**2) ** 2)
    for tt in (1e-16, 3e-16, 6e-16):
        k = np.argmin(np.abs(t - tt))
        log(f"  t = {t[k]:.1e} s: width sd = {sd[k]:.3e} m, free-particle formula "
            f"{sd_free[k]:.3e} m, with the CN curvature {sd_cn[k]:.3e} m")
    # first bounce: when <x> is largest
    k = np.argmax(mean[t < 2.0e-15])
    log(f"  <x> first peaks at t = {t[k]:.2e} s, <x> = {mean[k] / L:.3f} L")
    log(f"  at the end: <x> = {mean[-1] / L:.3f} L, sd = {sd[-1] / L:.3f} L "
        f"(uniform box: {1 / np.sqrt(12):.3f} L)")

    with open("results/problem1_output.txt", "w") as fh:
        fh.write("\n".join(out) + "\n")

    # ---------------- figures
    xn = xi * 1e9
    full = lambda f: np.concatenate([[0], f, [0]])
    xfull = x * 1e9

    # snapshots of Re psi
    snaps = [0, 2e-16, 5e-16, 8e-16, 1.1e-15, 1.5e-15, 2.5e-15, 5e-15]
    fig, axs = plt.subplots(len(snaps), 1, figsize=(6.0, 7.5), sharex=True,
                            constrained_layout=True)
    for ax, ts in zip(axs, snaps):
        k = np.argmin(np.abs(t - ts))
        f = frames[k] / np.sqrt(1e9)              # nm^-1/2
        ax.plot(xfull, full(f.real), lw=0.6, color="C0")
        ax.plot(xfull, full(np.abs(f)), lw=0.7, color="k", alpha=0.5)
        ax.set_ylim(-2.6, 2.6)
        ax.text(0.01, 0.9, rf"$t = {t[k] * 1e15:.1f}$ fs", transform=ax.transAxes,
                fontsize=7, va="top")
        ax.set_ylabel(r"$\psi$", fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0].plot([], [], color="C0", lw=0.6, label=r"Re $\psi$")
    axs[0].plot([], [], color="k", alpha=0.5, lw=0.7, label=r"$|\psi|$")
    axs[0].legend(fontsize=7, loc="upper right", ncol=2)
    axs[-1].set_xlabel(r"$x$ (nm)")
    fig.suptitle(r"Newman 9.8: Crank--Nicolson wave packet (units nm$^{-1/2}$)",
                 fontsize=9)
    fig.savefig("figs/problem1_snapshots.png", dpi=200)
    plt.close(fig)

    # space-time map and diagnostics
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.4), constrained_layout=True,
                            gridspec_kw={"width_ratios": [1.3, 1]})
    dens = np.abs(frames) ** 2 * 1e-9
    im = axs[0].imshow(dens, origin="lower", aspect="auto", cmap="inferno",
                       extent=[0, L * 1e9, 0, t[-1] * 1e15],
                       vmax=np.percentile(dens, 99.8))
    axs[0].plot(mean * 1e9, t * 1e15, color="c", lw=0.8, label=r"$\langle x\rangle$")
    axs[0].set_xlabel(r"$x$ (nm)")
    axs[0].set_ylabel(r"$t$ (fs)")
    axs[0].legend(fontsize=7, loc="upper right")
    axs[0].grid(False)
    fig.colorbar(im, ax=axs[0], label=r"$|\psi|^2$ (nm$^{-1}$)")
    axs[0].set_title(r"$|\psi(x,t)|^2$")

    tf = t * 1e15
    axs[1].plot(tf, mean / L, label=r"$\langle x\rangle/L$")
    axs[1].plot(tf, sd / L, label=r"$\Delta x/L$")
    axs[1].plot(tf[early], (x0 + v_cn_packet * t[early]) / L, "k--", lw=0.7,
                label=r"$x_0 + v_g t$ (CN)")
    sel = t < 7e-16
    axs[1].plot(tf[sel], sd_free[sel] / L, "k:", lw=0.8, label="free spreading")
    axs[1].plot(tf[sel], sd_cn[sel] / L, "r-.", lw=0.7, label="spreading (CN)")
    axs[1].axhline(1 / np.sqrt(12), color="0.6", lw=0.6)
    axs[1].set_xlabel(r"$t$ (fs)")
    axs[1].set_ylim(0, 1.3)
    axs[1].legend(fontsize=6.5, loc="upper center", ncol=2)
    axs[1].set_title("moments")
    fig.savefig("figs/problem1_spacetime.png", dpi=200)
    plt.close(fig)

    # animation (every 2nd stored frame -> every 20 time steps)
    fig, ax = plt.subplots(figsize=(5.0, 2.6), constrained_layout=True)
    line, = ax.plot(xfull, full(frames[0].real) / np.sqrt(1e9), lw=0.8, color="C0")
    env, = ax.plot(xfull, full(np.abs(frames[0])) / np.sqrt(1e9), lw=0.8,
                   color="k", alpha=0.4)
    label = ax.text(0.02, 0.9, "", transform=ax.transAxes, fontsize=8)
    ax.set_xlim(0, L * 1e9)
    ax.set_ylim(-2.6, 2.6)
    ax.set_xlabel(r"$x$ (nm)")
    ax.set_ylabel(r"Re $\psi$ (nm$^{-1/2}$)")

    idx = np.arange(0, len(frames), 2)

    def update(k):
        line.set_ydata(full(frames[k].real) / np.sqrt(1e9))
        env.set_ydata(full(np.abs(frames[k])) / np.sqrt(1e9))
        label.set_text(rf"$t = {t[k] * 1e15:.2f}$ fs")
        return line, env, label

    anim = FuncAnimation(fig, update, frames=idx, blit=True)
    anim.save("figs/problem1_animation.gif", writer=PillowWriter(fps=25), dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
