"""Examples of the converging Marshak wave: Tests 1 to 4 of the paper.

CASES lists the tests 1 to 4, all spherical, in cgs units with T in K: the energy density and opacity
coefficients are written with the temperature unit of the test (Units.hev_kelvin or Units.kev_kelvin). The
heat front is at R / 10 at t = -1 ns, R the radius of the system, where the boundary temperatures are taken.
Each case has its stored root delta; calculate_root_of_case recalculates it.
"""
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from converging_marshak_wave_solver import ConvergingMarshakWaveSolver, MarshakBoundaryCondition, Units
from profile_fits import (V_fit, W_fit, bath_temperature_from_fits, fit_self_similar_profiles,
                          temperature_from_fits)

logger = logging.getLogger(__name__)

FIGURES = Path(__file__).resolve().parent / 'figures'

# the heat front is at R / 10 at T_END, the time at which the examples end
T_END = -1. * Units.nsec

# Each case has the arguments of ConvergingMarshakWaveSolver, the radius R of the system, the temperature unit
# of its figures and the root delta found by calculate_root_of_case.
CASES = {
    'test_1': {
        'parameters': {
            'geometry': 'spherical',
            'rho0': 19.3,
            'omega': 0.,
            'g': 1. / (7200. * Units.hev_kelvin ** 1.5),
            'alpha': 1.5,
            'lam': 0.2,
            'f': 3.4e13 * Units.hev_kelvin ** -1.6,
            'beta': 1.6,
            'mu': 0.14,
            'r_front': 1e-4,
            't_front': T_END,
        },
        'R': 1e-3,
        'temperature_unit': ('HeV', Units.hev_kelvin),
        'stored_root': {
            'delta': 0.679510815074633,
        },
    },
    'test_2': {
        'parameters': {
            'geometry': 'spherical',
            'rho0': 1.,
            'omega': -0.5,
            'g': 1. / (15000. * Units.hev_kelvin ** 3.),
            'alpha': 3.,
            'lam': 0.4,
            'f': 3e13 * Units.hev_kelvin ** -2.,
            'beta': 2.,
            'mu': 0.6,
            'r_front': 5e-3,
            't_front': T_END,
        },
        'R': 5e-2,
        'temperature_unit': ('HeV', Units.hev_kelvin),
        'stored_root': {
            'delta': 0.517655777147905,
        },
    },
    'test_3': {
        'parameters': {
            'geometry': 'spherical',
            'rho0': 1.,
            'omega': 0.45,
            'g': 1. / (1000. * Units.hev_kelvin ** 3.5),
            'alpha': 3.5,
            'lam': 0.4,
            'f': 1e13 * Units.hev_kelvin ** -2.,
            'beta': 2.,
            'mu': 0.25,
            'r_front': 1e-4,
            't_front': T_END,
        },
        'R': 1e-3,
        'temperature_unit': ('HeV', Units.hev_kelvin),
        'stored_root': {
            'delta': 1.11576674582622,
        },
    },
    # u = (1 + 1/epsilon) a T^4 with epsilon = 4: the matter energy density is a T^4 / 4
    'test_4': {
        'parameters': {
            'geometry': 'spherical',
            'rho0': 1.,
            'omega': -1.,
            'g': 1. / Units.kev_kelvin ** 3.5,
            'alpha': 3.5,
            'lam': 1.,
            'f': 1.25 * Units.arad,
            'beta': 4.,
            'mu': 1.,
            'r_front': 1.,
            't_front': T_END,
        },
        'R': 10.,
        'temperature_unit': ('keV', Units.kev_kelvin),
        'stored_root': {
            'delta': 0.462378200949099,
        },
    },
}


def case_solver(name):
    """The solver of the case name of CASES, without its root."""
    return ConvergingMarshakWaveSolver(**CASES[name]['parameters'])


def calculate_root_of_case(name):
    """Calculate the root of the case name (a second), compare it with the stored root and return the solver."""
    solver = case_solver(name).setup_solver()
    stored = CASES[name]['stored_root']['delta']
    logger.info(f"delta = {solver.delta:.15g}, stored {stored:.15g}, "
                f"relative difference {solver.delta / stored - 1.:.2e}")
    return solver


def case_solver_with_stored_root(name):
    """The solver of the case name, with its stored root."""
    solver = case_solver(name)
    solver.set_root(CASES[name]['stored_root']['delta'])
    return solver


def show_or_save(fig, filename):
    """Show fig, or save it to filename and close it."""
    if filename is None:
        plt.show()
        return
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    logger.info(f"saved {filename}")


def plot_self_similar_profiles(name='test_3', solver=None, filename=None):
    """Profiles V, W and |Z| of the case name with the fits of profile_fits, the relative errors of the fits,
    and the trajectories from A and from O in the Z-V plane.

    solver is that of the case with its root calculated, as returned by calculate_root_of_case; if None, the
    stored root is used. The figure is saved to filename if given, else shown.
    """
    if solver is None:
        solver = case_solver_with_stored_root(name)
    fits = fit_self_similar_profiles(solver)

    xi = np.linspace(0.9, 10., 2000)
    profiles = solver.calculate_self_similar_profiles(xi)
    fitted = {
        'V': V_fit(xi, fits['V']),
        'W': W_fit(xi, fits['W']),
    }

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, key in zip(axes[0, :2], ('V', 'W')):
        ax.plot(xi, profiles[key], 'k-', lw=1.5, label='exact')
        ax.plot(xi, fitted[key], 'C3--', lw=1.5, label='fit')
        ax.set(xlabel=r'$\xi=r/r_F$', title=f'${key}$')
        ax.legend(frameon=False)

    ax = axes[0, 2]
    ax.plot(xi, np.abs(profiles['Z']), 'k-', lw=1.5)
    ax.set(xlabel=r'$\xi=r/r_F$', title='$|Z|$')

    ax = axes[1, 0]
    heated = xi > 1.
    for key, color in (('V', 'C0'), ('W', 'C3')):
        ax.plot(xi[heated], np.abs(fitted[key][heated] / profiles[key][heated] - 1.), color=color, lw=1.2,
                label=f'${key}$')
    ax.set(yscale='log', ylim=(1e-7, 1e-1), xlabel=r'$\xi=r/r_F$', title='relative error of the fits')
    ax.legend(frameon=False)

    ax = axes[1, 1]
    result_A, _ = solver._integrate_from_A(solver.delta, solver.Z0)
    result_O, _ = solver._integrate_from_O(solver.delta, solver.Z0)
    ax.plot(result_A.y[0], result_A.y[1], 'C0-', lw=1.5, label='from $A$')
    ax.plot(result_O.y[0], result_O.y[1], 'C3-', lw=1.5, label='from $O$')
    Z = np.linspace(min(result_A.y[0].min(), result_O.y[0].min()), 0., 10)
    ax.plot(Z, -(2. + solver.b) / solver.n * Z, 'k--', lw=1., label='singularity line')
    ax.set(xlabel='$Z$', ylabel='$V$', title='$Z$-$V$ plane')
    ax.legend(frameon=False)

    # off the root the trajectories from A and from O cross the singularity line at different Z
    ax = axes[1, 2]
    for factor, color in ((0.95, 'C2'), (1., 'k'), (1.05, 'C1')):
        delta = factor * solver.delta
        for result, _ in (solver._integrate_from_A(delta, solver.Z0), solver._integrate_from_O(delta, solver.Z0)):
            ax.plot(result.y[0], result.y[1], color=color, lw=1.2)
        ax.plot([], [], color=color, lw=1.2, label=rf'${factor:g}\,\delta$')
    ax.plot(Z, -(2. + solver.b) / solver.n * Z, 'k--', lw=1.)
    ax.set(xlim=(Z[0], 0.), xlabel='$Z$', ylabel='$V$', title=r'trajectories around the root $\delta$')
    ax.legend(frameon=False)

    fig.suptitle(rf"{name}: $n={solver.n:.4g}$, $a={solver.a:.4g}$, $b={solver.b:.4g}$, $\delta={solver.delta:.8g}$")
    show_or_save(fig, filename)


def plot_boundary_temperatures(name='test_3', solver=None, filename=None):
    """The surface and bath temperatures at r = R of the case name from the start of the wave at R to T_END,
    exact and from the fits, and the heat front radius.

    solver is that of the case with its root calculated, as returned by calculate_root_of_case; if None, the
    stored root is used. The figure is saved to filename if given, else shown.
    """
    if solver is None:
        solver = case_solver_with_stored_root(name)
    fits = fit_self_similar_profiles(solver)
    R = CASES[name]['R']
    unit_name, unit = CASES[name]['temperature_unit']

    boundary = MarshakBoundaryCondition(solver)
    t = np.linspace(solver.time_at_front_radius(R), T_END, 500)
    temperatures = {
        'surface': [boundary.surface_temperature(R, t_i) for t_i in t],
        'bath': [boundary.bath_temperature(R, t_i) for t_i in t],
        'surface, fit': [temperature_from_fits(solver, fits, [R], t_i)[0] for t_i in t],
        'bath, fit': [bath_temperature_from_fits(solver, fits, R, t_i) for t_i in t],
    }
    logger.info(f"{name}: T_bath = [1 + {boundary.C * Units.nsec ** boundary.gamma:.6g} "
                f"(|t|/ns)^{boundary.gamma:.6g} Lambda(xi_R)]^(1/4) T_s")

    fig, (ax_temperature, ax_front) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    styles = {
        'surface': {'color': 'C3', 'ls': '-'},
        'bath': {'color': 'C0', 'ls': '-'},
        'surface, fit': {'color': 'k', 'ls': ':'},
        'bath, fit': {'color': '0.4', 'ls': '--'},
    }
    for key, values in temperatures.items():
        ax_temperature.plot(t / Units.nsec, np.array(values) / unit, lw=1.5, label=key, **styles[key])
    ax_temperature.set(ylim=(0., None), xlabel='$t$ [ns]', title=f'temperature at $r=R$ [{unit_name}]')
    ax_temperature.legend(frameon=False)

    ax_front.plot(t / Units.nsec, [solver.front_radius(t_i) for t_i in t], 'k-', lw=1.5)
    ax_front.set(ylim=(0., None), xlabel='$t$ [ns]', title='heat front radius $r_F$ [cm]')
    fig.suptitle(rf"{name}: $R={R:g}$ cm, $\delta={solver.delta:.8g}$")
    show_or_save(fig, filename)


def plot_physical_profiles(name='test_3', solver=None, filename=None):
    """Temperature, energy density and radiation flux of the case name at the times its heat front is at 0.82 R,
    0.46 R and R / 10, with the temperature from the fit of W.

    solver is that of the case with its root calculated, as returned by calculate_root_of_case; if None, the
    stored root is used. The figure is saved to filename if given, else shown.
    """
    if solver is None:
        solver = case_solver_with_stored_root(name)
    fits = fit_self_similar_profiles(solver)
    R = CASES[name]['R']
    unit_name, unit = CASES[name]['temperature_unit']

    r = np.linspace(0., R, 1000)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for t, color in zip((solver.time_at_front_radius(0.82 * R), solver.time_at_front_radius(0.46 * R), T_END),
                        ('C0', 'C1', 'C3')):
        solution = solver.solve(r, t)
        label = f'$t={t / Units.nsec:.4g}$ ns'
        axes[0].plot(r, solution['temperature'] / unit, color=color, lw=1.5, label=label)
        axes[0].plot(r, temperature_from_fits(solver, fits, r, t) / unit, color='k', ls=':', lw=1.)
        axes[1].plot(r, solution['energy_density'], color=color, lw=1.5, label=label)
        axes[2].plot(r, solution['radiation_flux'], color=color, lw=1.5, label=label)
    axes[0].plot([], [], color='k', ls=':', lw=1., label='fit')
    for ax, title in zip(axes, (f'temperature $T$ [{unit_name}]', r'energy density $u$ [erg/cm$^3$]',
                                r'radiation flux $F$ [erg/(cm$^2$ s)]')):
        ax.set(xlabel='$r$ [cm]', title=title)
        ax.legend(frameon=False)
    fig.suptitle(rf"{name}: $\delta={solver.delta:.8g}$")
    show_or_save(fig, filename)


def plot_overview(name='test_3', solver=None, filename=None):
    """The temperature of the case name as its heat front converges from 0.9 R to R / 10, and the trajectories
    from A and from O in the Z-V plane, which meet on the singularity line at the root delta.

    solver is that of the case with its root calculated, as returned by calculate_root_of_case; if None, the
    stored root is used. The figure is saved to filename if given, else shown.
    """
    if solver is None:
        solver = case_solver_with_stored_root(name)
    R = CASES[name]['R']
    unit_name, unit = CASES[name]['temperature_unit']

    fig, (ax_temperature, ax_plane) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    r = np.linspace(0., R, 1000)
    fronts = np.linspace(0.9, 0.1, 5) * R
    colors = plt.cm.plasma(np.linspace(0.1, 0.8, fronts.size))
    for front, color in zip(fronts, colors, strict=True):
        t = solver.time_at_front_radius(front)
        ax_temperature.plot(r / R, solver.solve(r, t)['temperature'] / unit, color=color, lw=1.8)
        ax_temperature.text(front / R - 0.008, 0.3, f'$t={t / Units.nsec:.3g}$ ns', color=color, rotation=90,
                            transform=ax_temperature.get_xaxis_transform(), ha='right', va='bottom',
                            fontsize=9)
    ax_temperature.annotate('', xy=(0.15, 0.08), xytext=(0.85, 0.08), xycoords='axes fraction',
                            arrowprops={'arrowstyle': '->', 'color': '0.3', 'lw': 1.2})
    ax_temperature.text(0.5, 0.11, 'heat front converges', transform=ax_temperature.transAxes, ha='center',
                        color='0.3')
    ax_temperature.set(xlim=(0., 1.), ylim=(0., None), xlabel='$r/R$', ylabel=f'$T$ [{unit_name}]',
                       title=f'{name.replace("_", " ").capitalize()}: temperature, $R={R:g}$ cm')

    result_A, _ = solver._integrate_from_A(solver.delta, solver.Z0)
    result_O, _ = solver._integrate_from_O(solver.delta, solver.Z0)
    Z = np.linspace(min(result_A.y[0].min(), result_O.y[0].min()), 0., 10)
    ax_plane.plot(Z, -(2. + solver.b) / solver.n * Z, 'k--', lw=1., label='singularity line')
    ax_plane.plot(result_A.y[0], result_A.y[1], 'C0-', lw=1.8, label='from $A=(0,\\delta)$, the front')
    ax_plane.plot(result_O.y[0], result_O.y[1], 'C3-', lw=1.8, label='from $O=(0,0)$, $\\xi\\to\\infty$')
    ax_plane.plot(result_A.y[0][-1], result_A.y[1][-1], 'ko', ms=5)
    ax_plane.set(xlim=(1.04 * Z[0], 0.), ylim=(0., None), xlabel='$Z$', ylabel='$V$',
                 title=rf'$Z$-$V$ plane at the eigenvalue $\delta={solver.delta:.6f}$')
    ax_plane.legend(frameon=False, loc='upper left')
    show_or_save(fig, filename)


def make_figures():
    """The figures of all cases, in figures/."""
    FIGURES.mkdir(exist_ok=True)
    plot_overview(filename=FIGURES / 'fig_overview.png')
    for name in CASES:
        plot_self_similar_profiles(name, filename=FIGURES / f'fig_{name}_profiles.png')
        plot_boundary_temperatures(name, filename=FIGURES / f'fig_{name}_boundary.png')
        plot_physical_profiles(name, filename=FIGURES / f'fig_{name}_physical.png')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    make_figures()
