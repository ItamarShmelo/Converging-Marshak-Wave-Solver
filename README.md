# Converging Marshak Wave Solver

[![Tests](https://github.com/ItamarShmelo/Converging-Marshak-Wave-Solver/actions/workflows/tests.yml/badge.svg)](https://github.com/ItamarShmelo/Converging-Marshak-Wave-Solver/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Compute the self-similar converging Marshak wave: a supersonic radiation heat wave that converges onto the centre of
a cold medium with density $\rho_0 r^{-\omega}$, in planar, cylindrical or spherical geometry. The similarity exponent
$\delta$ of the heat front $r_F\propto|t|^{\delta}$ is an eigenvalue (a similarity solution of the second kind). The
solver gives $\delta$, the similarity profiles, the temperature, energy density and radiation flux at any time, and
the surface and bath temperatures that drive the wave in a finite system. It accompanies the paper:

> I. Giron, W. Bennett, M. Mizrachi, E. Steinberg, R. G. McClarren and M. Krief,
> *Converging Marshak Waves in Nonhomogeneous Media: Similarity Solutions of the Second Kind of the Radiation
> Diffusion Equation in Curved Geometries.*

![Left: temperature profiles of the paper's Test 3 at five times, as the heat front converges from 0.9 R to R/10. Right: the trajectories from A and from O in the Z-V plane, which meet on the singularity line at the eigenvalue delta.](docs/overview.png)

*Test 3 of the paper. Left: the temperature as the heat front converges onto the centre. Right: at the eigenvalue
$\delta$, the trajectory from the front ($A$) and the trajectory from far behind it ($O$) meet on the singularity
line. Made by `plot_overview` in [`examples.py`](examples.py).*

## Quick start

From the repository root, set up the locked Python 3.12 environment with uv. The `examples` extra adds Matplotlib for
the figures.

```bash
uv sync --locked --extra examples
```

If you use pip, run `python -m pip install ".[examples]"` from an activated Python 3.12 environment. The solver uses
NumPy and SciPy only. To use it from another project, run
`uv add git+https://github.com/ItamarShmelo/Converging-Marshak-Wave-Solver`.

This is test 3 of the paper, in cgs units with T in K:

```python
from converging_marshak_wave_solver import ConvergingMarshakWaveSolver, MarshakBoundaryCondition, Units

HeV = Units.hev_kelvin
solver = ConvergingMarshakWaveSolver(
    geometry='spherical',
    rho0=1., omega=0.45,                              # rho = rho0 r^(-omega)
    g=1. / (1000. * HeV ** 3.5), alpha=3.5, lam=0.4,  # 1 / k_t = g T^alpha rho^(-(1 + lam))
    f=1e13 * HeV ** -2., beta=2., mu=0.25,            # u = f T^beta rho^(1 - mu)
    r_front=1e-4, t_front=-1e-9,                      # the heat front is at 1e-4 cm at t = -1 ns
).setup_solver()

R = 1e-3                                              # radius of the system
t = solver.time_at_front_radius(R / 2.)
boundary = MarshakBoundaryCondition(solver)
print(f"delta:          {solver.delta:.6f}")
print(f"time:           {t * 1e9:.3f} ns")
print(f"surface T at R: {boundary.surface_temperature(R, t) / HeV:.4f} HeV")
print(f"bath T at R:    {boundary.bath_temperature(R, t) / HeV:.4f} HeV")
```

Expect $\delta=$ **1.115767**, a time of **−4.231 ns**, a surface temperature of **1.3555 HeV** and a bath temperature
of **1.3619 HeV**. Setting up the solver takes about a second.

## Inputs and results

The constructor takes keyword arguments in cgs units, with T in K. The radiation constant and the speed of light
are those of `Units` (cgs).

| Argument | Meaning |
| --- | --- |
| `geometry` | 1, 2, 3 or `'planar'`, `'cylindrical'`, `'spherical'` |
| `rho0`, `omega` | density $\rho=\rho_0 r^{-\omega}$ |
| `g`, `alpha`, `lam` | opacity $1/k_t=g\,T^{\alpha}\rho^{-(1+\lambda)}$ |
| `f`, `beta`, `mu` | energy density $u=f\,T^{\beta}\rho^{1-\mu}$ |
| `r_front`, `t_front` | the heat front is at `r_front` at the time `t_front` < 0 |

After `setup_solver()`:

| Method or attribute | Result |
| --- | --- |
| `delta` | the similarity exponent |
| `solve(r, t)` | dict of `energy_density`, `temperature`, `radiation_flux`, `w`, `v` at the radii `r` and time `t` < 0 |
| `calculate_self_similar_profiles(xi)` | dict of `V`, `Z`, `W` at $\xi=r/r_F$ |
| `front_radius(t)`, `time_at_front_radius(r)` | the heat front radius and its inverse |
| `B` | the constant of $r_F=A^{1/(2+b)}B\|t\|^{\delta}$ |

`MarshakBoundaryCondition(solver)`, for a solver after `setup_solver()`, gives the temperatures that drive the wave
at the boundary `R` of a finite system:

| Method or property | Result |
| --- | --- |
| `surface_temperature(R, t)` | $T_s(t)=T(R,t)$ |
| `bath_temperature(R, t)` | the heat bath temperature of the Marshak boundary condition, $T_{\rm bath}=(T_s^4-2F/(a_{\rm rad}c))^{1/4}$ |
| `C`, `gamma`, `Lambda(xi)` | the constants of $T_{\rm bath}=[1+C\|t\|^{\gamma}\Lambda(\xi_R)]^{1/4}T_s$ |

`profile_fits.py` gives closed-form fits of $V(\xi)$ and $W(\xi)$, quoted with four digits, and the temperatures from
them. To solve the dimensionless problem of given $(n, a, b)$ alone, see `_dimensionless_solver` in
[`paper_figures.py`](paper_figures.py).

## Run the examples

```bash
uv run --locked --extra examples python examples.py
```

The script writes the overview figure above and the figures of Tests 1–4 of the paper to `figures/`: the
similarity profiles with their fits and the $Z$–$V$ plane, the surface and bath temperatures, and the physical
profiles. The cases and their stored roots are in [`examples.py`](examples.py).

## Paper figures and tables

```bash
uv run --locked --extra examples python paper_figures.py --only fig_delta_n table_delta
```

[`paper_figures.py`](paper_figures.py) makes the parameter studies of the paper ($\delta$ against $n$, $b$, $\omega$
and $(a, b)$, the $Z$–$V$ plane, the profiles against $n$) and its tables, in `output/paper_figures/`. The surveys of
$\delta$ are cached; `--recompute` recomputes them.

## Tests

```bash
uv run --locked pytest            # about 15 seconds
uv run --locked pytest -m slow    # the paper's table of delta, about 6 minutes
```

## Build the package

```bash
uv build
```

This writes a wheel and a source distribution to `dist/`. The wheel installs only `converging_marshak_wave_solver.py`.

## Model and numerical method

The solver builds on the similarity solutions of the second kind of
[Diez, Gratton & Minotti (1992)](https://doi.org/10.1090/qam/1178424) for nonlinear diffusion converging onto the centre
in cylindrical and spherical symmetry, which
[Diez, Gratton & Gratton (1992)](https://doi.org/10.1063/1.858233) applied to a viscous gravity current converging
toward a central cavity. The paper generalizes these solutions to radiation heat waves in a medium with a power-law
density, which makes the opacity and the energy density depend on radius as well as on temperature.

The medium is static (the supersonic regime), and the radiation is in the diffusion limit and in local
thermodynamic equilibrium. With the density, opacity and energy density of the table above, the diffusion equation
takes the canonical form

$$
\frac{\partial w}{\partial t}=x^{-a}\frac{\partial}{\partial x}\left(x^{a-b}w^{n}\frac{\partial w}{\partial x}\right),
\qquad n=\frac{4+\alpha-\beta}{\beta},\quad a=d-1-\omega(1-\mu),\quad b=-\omega(2+\lambda-\mu),
$$

so problems with the same $(n,a,b)$ share a similarity solution. The similarity ansatz reduces it to an autonomous
system for the profiles $Z(\xi)$ and $V(\xi)$. The solution is the trajectory of the $Z$–$V$ plane from $A=(0,\delta)$
at the heat front to $O=(0,0)$ far behind it, and it crosses the singularity line $(2+b)Z+nV=0$. The exponent
$\delta$ is the value at which the trajectories from $A$ and from $O$ meet on that line (the figure above).

The solver integrates each trajectory in $\ln\xi$, in which the crossing of the singularity line is regular, with
the BDF method and the analytic Jacobian (relative and absolute tolerances $10^{-10}$ and $10^{-14}$), and finds
$\delta$ by Brent's method. The profiles are the dense solutions of the integration. On the planar case $a=b=0$, whose
exact solution is $\delta=1$, $V=1/\xi$, $W=(n(\xi-1))^{1/n}$, the solver gives $\delta$ to $10^{-9}$ and the profiles
to about $10^{-8}$. The paper gives the derivation.

## Repository layout

| File | Contents |
| --- | --- |
| [`converging_marshak_wave_solver.py`](converging_marshak_wave_solver.py) | The solver: `ConvergingMarshakWaveSolver`, `MarshakBoundaryCondition`, `Units` (the only module in the wheel) |
| [`profile_fits.py`](profile_fits.py) | Closed-form fits of $V(\xi)$ and $W(\xi)$, and the temperatures from them |
| [`examples.py`](examples.py) | Tests 1–4 of the paper (`CASES`, with stored roots) and their figures |
| [`paper_figures.py`](paper_figures.py) | The parameter studies and tables of the paper |
| [`tests/`](tests) | The pytest suite |

## Citation

If you use this solver, please cite the paper above. [`CITATION.cff`](CITATION.cff) holds the citation metadata, and
GitHub shows it under "Cite this repository".

```bibtex
@unpublished{giron_converging_marshak_waves,
  author = {Giron, Itamar and Bennett, William and Mizrachi, Maor and Steinberg, Elad and
            McClarren, Ryan G. and Krief, Menahem},
  title  = {Converging Marshak Waves in Nonhomogeneous Media: Similarity Solutions of the Second Kind
            of the Radiation Diffusion Equation in Curved Geometries},
  note   = {Submitted to The Astrophysical Journal Supplement Series},
  year   = {2026}
}
```

## License

The solver is released under the [MIT License](LICENSE).
