# Computational Physics — Homework 5

Partial differential equations: a wave packet in a box with Crank–Nicolson
(Newman 9.8), and the potential of 24 478 electrons in a grounded box with
cloud-in-cell, Jacobi relaxation and Gauss–Seidel over-relaxation.

## Running

The project uses [uv](https://docs.astral.sh/uv/). Figures use
[SciencePlots](https://github.com/garrettj403/SciencePlots) with LaTeX text, and
`plotstyle.py` falls back to matplotlib mathtext if no LaTeX toolchain is found.

```
uv sync
uv run python problem1.py
uv run python problem2.py
```

Each script takes 1–2 minutes. Figures are written to `figs/` and printed output
is saved in `results/`. The homework writeup (Summary / Methods / Results / Code)
is [`writeup/hw5_writeup.pdf`](writeup/hw5_writeup.pdf), built from
`writeup/hw5_writeup.tex` with `latexmk -pdf`.

| file | contents |
| --- | --- |
| `plotstyle.py` | shared SciencePlots configuration |
| `problem1.py` | Crank–Nicolson Schrödinger equation, checks against the discrete dispersion relation, animation |
| `problem2.py` | parts (a)–(c): CIC density, Jacobi, direct sparse solve, SOR with golden-ratio search for ω |
| `particles.dat` | particle positions (from Brightspace) |
| `comp_phys_hw5.pdf` | the assignment |

---

## Problem 1 — Schrödinger equation by Crank–Nicolson (Newman 9.8)

M = 9.109e-31 kg, L = 10 nm, N = 1000 slices, h = 1e-18 s; the packet has
σ = 0.1 nm and κ = 5e10 m⁻¹ (a 95 eV electron). Each step is v = Bψ followed by
a banded (tridiagonal) solve of Aψ(t+h) = v, with a1 = 1 + 0.5789i and
a2 = −0.2894i.

The packet moves right, spreads and chirps (short wavelengths at the front),
reflects from the wall at t = 0.89 fs with standing-wave fringes, crosses the
box again and spreads to fill it. The norm is conserved to 7.5e-13 over 5000
steps.

On this grid (κa = 0.5) the packet moves at 5.504e6 m/s, 4.9% below ħκ/M, and
spreads 15% more slowly than a free Gaussian. The dispersion relation of the
difference scheme, ω_CN(k) = (2/h) arctan[hħ(1 − cos ka)/(2Ma²)], predicts the
velocity to 0.09% and the width to 0.4%: the deviations are discretisation
error, mostly from the spatial difference.

![Problem 1 snapshots](figs/problem1_snapshots.png)
![Problem 1 space-time](figs/problem1_spacetime.png)

Animation: [`figs/problem1_animation.gif`](figs/problem1_animation.gif).

---

## Problem 2 — potential of a charge distribution by relaxation

Coordinates in metres, q = −e per particle, 2D Poisson ∇²φ = −ρ/ε₀ in SI as in
Newman Example 9.2. 100 × 100 cells centred on (i + ½, j + ½), plus one ring of
grounded ghost cells (walls at −½ and 100½).

**(a)** Cloud-in-cell puts the charge (−3.9218e-15 C, conserved exactly) in a
ring of radius ≈ 20 around the box centre.

![Problem 2a](figs/problem2a_density.png)

**(b)** Jacobi with max |Δφ| < 1e-10 V: **12 061 iterations**. The well is
−68.5 μV deep and flat inside the ring. The true error at the stop is still
2.1e-7 V (0.3%), = Δφ/(1 − cos(π/101)), checked against a direct sparse solve.

![Problem 2b](figs/problem2b_potential.png)

**(c)** Gauss–Seidel over-relaxation, Newman's convention
φ ← (1 + ω)·(GS value) − ω φ. Golden-ratio search on the iteration count over
[0, 0.99], 15 steps:

**ω = 0.942 ± 0.0005** (textbook SOR 1.942), **205 iterations**, 59× fewer than
Jacobi. A scan with step 5e-4 confirms the global minimum (205 at 0.9425).
The theoretical 2/(1 + sin(π/101)) − 1 = 0.9397 needs 229 iterations.

![Problem 2c](figs/problem2c_omega.png)
