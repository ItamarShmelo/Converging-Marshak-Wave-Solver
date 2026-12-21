"""Figures and tables of the paper: the similarity exponent delta(n, a, b), the Z-V plane and the profiles.

Usage:
    python paper_figures.py                     # every figure and table
    python paper_figures.py --only fig_delta_n  # some of them
    python paper_figures.py --recompute         # recompute the cached surveys of delta

The surveys of delta are cached in output/paper_figures/cache; fig_delta_ab (2500 values of delta) takes about an
hour. The figures and tables are written to output/paper_figures.
"""
import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from converging_marshak_wave_solver import (Z0, ConvergingMarshakWaveSolver, ConvergingMarshakWaveSolverError,
                                            NoSignChangeError)
from examples import CASES, case_solver_with_stored_root, show_or_save

logger = logging.getLogger(__name__)

OUT = Path(__file__).resolve().parent / 'output' / 'paper_figures'


def _dimensionless_solver(n, a, b):
    """A solver of the dimensionless problem dw/dt = x^(-a) d(x^(a-b) w^n dw/dx)/dx, without its root.

    A planar solver with beta = 1, alpha = n - 3, omega = 1, mu = 1 + a and lam = a - b - 1 has these n, a, b
    (up to rounding); the other parameters only set the units.
    """
    return ConvergingMarshakWaveSolver(geometry='planar', rho0=1., omega=1., g=1., alpha=n - 3., lam=a - b - 1.,
                                       f=1., beta=1., mu=1. + a, r_front=1., t_front=-1.)


def _delta(n, a, b):
    """The similarity exponent of (n, a, b), nan if it is not found."""
    try:
        return _dimensionless_solver(n, a, b)._find_delta(Z0)
    except (NoSignChangeError, ConvergingMarshakWaveSolverError, RuntimeError) as error:
        logger.info(f"no delta for n={n:g}, a={a:g}, b={b:g}: {error}")
        return np.nan


def _survey(name, nab, recompute):
    """delta of each (n, a, b) of nab, cached in OUT/cache/name.npy."""
    path = OUT / 'cache' / f'{name}.npy'
    if path.exists() and not recompute:
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deltas = np.array([_delta(n, a, b) for n, a, b in nab])
    np.save(path, deltas)
    return deltas


def _filename(name):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / f'{name}.pdf'


def _Z_V_trajectory(solver, delta):
    """Z and V from A through the singularity line to O, at delta."""
    result_A, _ = solver._integrate_from_A(delta, solver.Z0)
    result_O, _ = solver._integrate_from_O(delta, solver.Z0)
    return (np.concatenate([result_A.y[0], result_O.y[0][::-1]]),
            np.concatenate([result_A.y[1], result_O.y[1][::-1]]))


def fig_Z_V_geometries(recompute=False):
    """The Z-V plane of n = 2.5, b = 0 in the three geometries, with the planar analytic Z = n V (V - 1)."""
    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    for a, geometry in ((0., 'planar'), (1., 'cylindrical'), (2., 'spherical')):
        solver = _dimensionless_solver(2.5, a, 0.).setup_solver()
        ax.plot(*_Z_V_trajectory(solver, solver.delta), lw=2.,
                label=rf'$a={a:g}$, $\delta={solver.delta:.5g}$ ({geometry})')
    V = np.linspace(0., 1., 100)
    ax.plot(2.5 * V * (V - 1.), V, color='C6', ls='--', lw=2., label='$Z=nV(V-1)$ (planar analytic)')
    ax.set(xlim=(None, 0.), ylim=(0., None), xlabel='$Z$', ylabel='$V$', title='$n=2.5$, $b=0$')
    ax.legend(frameon=False)
    show_or_save(fig, _filename('Z_V_geometries'))


def fig_Z_V_iterations(recompute=False):
    """The trajectories from A and from O at multiples of delta, for three density powers omega of a spherical
    medium with the material of test 1."""
    parameters = CASES['test_1']['parameters']
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    for ax, omega in zip(axes, (0.3, -1., 0.)):
        solver = ConvergingMarshakWaveSolver(**{**parameters, 'omega': omega}).setup_solver()
        # the plot ends a little beyond the root's crossing of the singularity line
        Z_min = 1.5 * solver._integrate_from_A(solver.delta, solver.Z0)[0].y[0][-1]
        for factor, color in ((0.93, 'C1'), (0.95, 'C2'), (1., 'C0'), (1.05, 'C3'), (1.1, 'C5')):
            for result, _ in (solver._integrate_from_A(factor * solver.delta, solver.Z0),
                              solver._integrate_from_O(factor * solver.delta, solver.Z0)):
                ax.plot(result.y[0], result.y[1], color=color, lw=3. if factor == 1. else 2.)
            ax.plot([], [], color=color, lw=2., label=rf'${factor:g}\,\delta$' if factor != 1. else r'$\delta$')
        Z = np.linspace(Z_min, 0., 10)
        ax.plot(Z, -(2. + solver.b) / solver.n * Z, 'k--', lw=2.5, label='singularity line')
        ax.set(xlim=(Z_min, 0.), ylim=(0., 1.15 * solver.delta), xlabel='$Z$', ylabel='$V$',
               title=rf'$\omega={omega:g}$, $n={solver.n:.4g}$, $a={solver.a:.4g}$, $b={solver.b:.4g}$, '
                     rf'$\delta={solver.delta:.5g}$')
        ax.legend(frameon=False)
    show_or_save(fig, _filename('Z_V_iterations'))


def fig_profiles_n(recompute=False):
    """The Z-V plane and the profiles W, V and -Z of a = 1.5, b = -0.5 for several n."""
    xi = np.linspace(1., 9., 1000)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for n in (0.2, 0.5, 1., 1.5, 2.5, 3.5, 4.5):
        solver = _dimensionless_solver(n, 1.5, -0.5).setup_solver()
        label = rf'$n={n:g}$, $\delta={solver.delta:.5g}$'
        profiles = solver.calculate_self_similar_profiles(xi)
        axes[0, 0].plot(*_Z_V_trajectory(solver, solver.delta), lw=2., label=label)
        axes[0, 1].plot(xi, profiles['W'], lw=2., label=label)
        axes[1, 0].plot(xi, profiles['V'], lw=2., label=label)
        axes[1, 1].plot(xi, -profiles['Z'], lw=2., label=label)
    axes[0, 0].set(xlim=(None, 0.), ylim=(0., None), xlabel='$Z$', ylabel='$V$')
    for ax, key in zip(axes.flat[1:], ('W', 'V', '-Z')):
        ax.set(xlim=(0.97, 9.), ylim=(0., None), xlabel=r'$\xi$', title=f'${key}$')
    axes[0, 0].legend(frameon=False)
    fig.suptitle('$a=1.5$, $b=-0.5$')
    show_or_save(fig, _filename('profiles_n'))


# the (a, b) of the curves delta(n)
DELTA_N_AB = ((0., 0.), (1., 0.), (2., 0.), (0.5, 0.5), (1.5, -0.5), (2., 1.), (-0.3, -0.3), (-0.5, -0.5), (-0.6, 0.8))


def fig_delta_n(recompute=False):
    """delta(n) for several (a, b)."""
    n_grid = np.geomspace(0.01, 10., 25)
    deltas = _survey('delta_n', [(n, a, b) for a, b in DELTA_N_AB for n in n_grid], recompute)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for (a, b), curve in zip(DELTA_N_AB, deltas.reshape(len(DELTA_N_AB), len(n_grid))):
        ax.plot(n_grid, curve, lw=2., label=f'$a={a:g}$, $b={b:g}$')
    ax.set(xscale='log', xlabel='$n$', ylabel=r'$\delta$')
    ax.legend(frameon=False, ncols=3, loc='upper center', bbox_to_anchor=(0.5, 1.25))
    show_or_save(fig, _filename('delta_n'))


def fig_delta_b(recompute=False):
    """delta(b) of n = 2.5 for several a."""
    a_values = (-1., -0.75, -0.5, 0., 0.5, 1., 3., 10.)
    b_grid = np.linspace(-1., 2.5, 25)
    deltas = _survey('delta_b', [(2.5, a, b) for a in a_values for b in b_grid], recompute)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for a, curve in zip(a_values, deltas.reshape(len(a_values), len(b_grid))):
        ax.plot(b_grid, curve, lw=2., label=f'$a={a:g}$')
    ax.set(xlabel='$b$', ylabel=r'$\delta$', title='$n=2.5$')
    ax.legend(frameon=False)
    show_or_save(fig, _filename('delta_b'))


def fig_delta_omega(recompute=False):
    """delta(omega) of a spherical medium with the material of test 1, and the a(omega), b(omega) it implies."""
    parameters = CASES['test_1']['parameters']
    omega_grid = np.linspace(0.87, 0.94, 30)
    solvers = [ConvergingMarshakWaveSolver(**{**parameters, 'omega': omega}) for omega in omega_grid]
    deltas = _survey('delta_omega', [(s.n, s.a, s.b) for s in solvers], recompute)
    fig, (ax_delta, ax_ab) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    ax_delta.plot(omega_grid, deltas, 'C0o--', lw=2.)
    ax_delta.set(xlabel=r'$\omega$', ylabel=r'$\delta$', title=f'$n={solvers[0].n:.4g}$')
    ax_ab.plot(omega_grid, [s.a for s in solvers], 'o-', lw=2., label='$a$')
    ax_ab.plot(omega_grid, [s.b for s in solvers], 's-', lw=2., label='$b$')
    ax_ab.set(xlabel=r'$\omega$')
    ax_ab.legend(frameon=False)
    show_or_save(fig, _filename('delta_omega'))


def fig_delta_ab(recompute=False):
    """delta(a, b) of n = 2.5, with contours (about an hour, cached)."""
    a_grid = np.linspace(-1., 3., 50)
    b_grid = np.linspace(-1., 3., 50)
    deltas = _survey('delta_ab', [(2.5, a, b) for a in a_grid for b in b_grid], recompute)
    deltas = deltas.reshape(len(a_grid), len(b_grid)).T
    fig, ax = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    mesh = ax.pcolormesh(a_grid, b_grid, deltas, cmap='hsv', shading='gouraud')
    levels = (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1., 1.2, 1.4, 1.75, 2., 2.5, 3.)
    contours = ax.contour(a_grid, b_grid, deltas, colors='k', linewidths=0.4, levels=levels)
    ax.clabel(contours, inline=True, fontsize=10)
    fig.colorbar(mesh)
    ax.set(xlabel='$a$', ylabel='$b$', title=r'$\delta(a, b)$, $n=2.5$')
    show_or_save(fig, _filename('delta_ab'))


# the rows n and columns (a, b) of the table of delta
TABLE_DELTA_N = (0.1, 0.25, 0.5, 0.75, 1., 1.25, 1.5, 1.75, 2., 2.25, 2.5, 2.75, 3., 3.5, 4., 4.5, 5., 5.5, 6., 6.5,
                 7., 8., 9., 10., 15., 20.)
TABLE_DELTA_AB = ((1., 0.), (2., 0.), (-0.5, -0.5), (1., -0.5), (-0.5, 1.), (1.5, -0.5), (2., -0.8), (2., 1.),
                  (3., 2.), (5., 3.), (10., 5.))


def table_delta(recompute=False):
    """The rows of the table of delta(n, a, b), as LaTeX, to OUT/table_delta.tex."""
    deltas = _survey('table_delta', [(n, a, b) for n in TABLE_DELTA_N for a, b in TABLE_DELTA_AB], recompute)
    rows = [f"{n:g} & " + ' & '.join(f"{delta:.5g}" for delta in row) + r'\tabularnewline'
            for n, row in zip(TABLE_DELTA_N, deltas.reshape(len(TABLE_DELTA_N), len(TABLE_DELTA_AB)))]
    path = _filename('table_delta').with_suffix('.tex')
    path.write_text('\n\\hline\n'.join(rows) + '\n')
    logger.info(f"saved {path}")


# the xi of the table of the profiles
TABLE_PROFILES_XI = (1. + 1e-6, 1. + 1e-5, 1. + 1e-4, 1. + 1e-3, 1.005, 1.01, 1.025, 1.05, 1.075, 1.1, 1.15, 1.2, 1.25,
                     1.35, 1.5, 1.75, *np.linspace(2., 10., 17))


def table_profiles(recompute=False):
    """The rows xi & W & V of the four test cases, as LaTeX, to OUT/table_profiles.tex."""
    profiles = [case_solver_with_stored_root(name).calculate_self_similar_profiles(TABLE_PROFILES_XI)
                for name in CASES]
    rows = [f"{xi:.7g} & " + ' & '.join(f"{p['W'][i]:.6g} & {p['V'][i]:.6g}" for p in profiles) + r'\tabularnewline'
            for i, xi in enumerate(TABLE_PROFILES_XI)]
    path = _filename('table_profiles').with_suffix('.tex')
    path.write_text('\n'.join(rows) + '\n')
    logger.info(f"saved {path}")


FIGURES = {name: function for name, function in globals().items() if name.startswith(('fig_', 'table_'))}


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', nargs='+', choices=list(FIGURES), help='make only these figures and tables')
    parser.add_argument('--recompute', action='store_true', help='recompute the cached surveys of delta')
    arguments = parser.parse_args()
    for name in arguments.only or FIGURES:
        logger.info(f"{name}...")
        FIGURES[name](recompute=arguments.recompute)
