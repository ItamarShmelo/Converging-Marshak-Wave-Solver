"""Closed-form fits of the similarity profiles V(xi) and W(xi) of a converging Marshak wave.

The fits are rounded to four significant digits, so that they can be quoted:
    V(xi) = L xi^(-nu) + M xi^eta,                         xi >= 1,
    W(xi) = (xi - 1)^nu1 (A1 + B1 xi + C1 xi^2),          1 < xi < xi_jump,
    W(xi) = (xi - 1)^nu2 (A2 + B2 xi + C2 xi^2),          xi >= xi_jump,
and V = W = 0 ahead of the front, xi < 1.
"""
import logging

import numpy as np
from scipy.integrate import simpson
from scipy.optimize import curve_fit

from converging_marshak_wave_solver import MarshakBoundaryCondition

logger = logging.getLogger(__name__)

# curve_fit gives up after MAXFEV evaluations, and the fits then fail for some (n, a, b)
MAXFEV = 10000


def rounded(values):
    """values rounded to four significant digits."""
    return [float(f"{value:.4g}") for value in values]


def fit_V(xi, V):
    """The coefficients L, M, nu, eta of V = L xi^(-nu) + M xi^eta fitted to V(xi), xi >= 1.

    Raises RuntimeError if curve_fit does not converge.
    """
    parameters, _ = curve_fit(lambda xi, L, M, nu, eta: L * xi ** (-nu) + M * xi ** eta, xi, V, maxfev=MAXFEV)
    L, M, nu, eta = rounded(parameters)
    return {
        'L': L,
        'M': M,
        'nu': nu,
        'eta': eta,
    }


def fit_W(xi, W, *, xi_jump=2.):
    """The coefficients of W = (xi - 1)^nu (A + B xi + C xi^2) fitted to W(xi) on 1.01 < xi < xi_jump (nu1,
    A1, B1, C1) and on xi >= xi_jump (nu2, A2, B2, C2).

    Raises RuntimeError if curve_fit does not converge.
    """
    def W_form(xi, nu, A, B, C):
        return (xi - 1.) ** nu * (A + B * xi + C * xi ** 2)

    near_front = (xi > 1.01) & (xi < xi_jump)
    parameters, _ = curve_fit(W_form, xi[near_front], W[near_front], maxfev=MAXFEV)
    nu1, A1, B1, C1 = rounded(parameters)
    far = xi >= xi_jump
    parameters, _ = curve_fit(W_form, xi[far], W[far], maxfev=MAXFEV)
    nu2, A2, B2, C2 = rounded(parameters)
    return {
        'xi_jump': xi_jump,
        'nu1': nu1,
        'A1': A1,
        'B1': B1,
        'C1': C1,
        'nu2': nu2,
        'A2': A2,
        'B2': B2,
        'C2': C2,
    }


def V_fit(xi, coefficients):
    """The fitted V at xi, from the coefficients of fit_V."""
    xi = np.array(xi, dtype=float)
    V = np.zeros_like(xi)
    heated = xi >= 1.
    V[heated] = (coefficients['L'] * xi[heated] ** (-coefficients['nu'])
                 + coefficients['M'] * xi[heated] ** coefficients['eta'])
    return V


def W_fit(xi, coefficients):
    """The fitted W at xi, from the coefficients of fit_W."""
    xi = np.array(xi, dtype=float)
    c = coefficients
    W = np.zeros_like(xi)

    # near the front
    mask = (xi > 1.) & (xi < c['xi_jump'])
    W[mask] = (xi[mask] - 1.) ** c['nu1'] * (c['A1'] + c['B1'] * xi[mask] + c['C1'] * xi[mask] ** 2)

    # far from the front
    mask = xi >= c['xi_jump']
    W[mask] = (xi[mask] - 1.) ** c['nu2'] * (c['A2'] + c['B2'] * xi[mask] + c['C2'] * xi[mask] ** 2)
    return W


def relative_errors(xi, exact, fitted):
    """The mean (over xi) and the largest relative error of fitted to exact, where exact > 1e-5."""
    mask = exact > 1e-5
    error = np.abs(fitted[mask] / exact[mask] - 1.)
    return simpson(error, x=xi[mask]) / (xi[mask][-1] - xi[mask][0]), np.max(error)


def fit_self_similar_profiles(solver, *, xi_end=10., xi_jump=2.):
    """The fits of V and W of a set-up solver on 1 <= xi <= xi_end, with W split at xi_jump.

    Returns
    -------
    dict
        V and W, the coefficients of fit_V and fit_W.

    Raises
    ------
    ValueError
        If the profiles of the solver do not reach xi_end (xi_max <= xi_end).
    RuntimeError
        If curve_fit does not converge.
    """
    if not solver.xi_max > xi_end:
        raise ValueError(f"the profiles end at xi_max = {solver.xi_max:.6g} <= xi_end = {xi_end:.6g}")
    # many points just above xi_jump, to avoid a jump of the fitted W there
    xi = np.unique(np.concatenate([np.geomspace(1., xi_end, 1000), np.linspace(1., xi_end, 1000),
                                   np.linspace(xi_jump, 1.1 * xi_jump, 1000)]))
    profiles = solver.calculate_self_similar_profiles(xi)
    fits = {
        'V': fit_V(xi, profiles['V']),
        'W': fit_W(xi, profiles['W'], xi_jump=xi_jump),
    }

    V, W = fits['V'], fits['W']
    mean_error, max_error = relative_errors(xi, profiles['V'], V_fit(xi, V))
    logger.info(f"V(xi) = {V['L']:g} xi^({-V['nu']:g}) {V['M']:+g} xi^({V['eta']:g}), xi >= 1: "
                f"mean error {100. * mean_error:.2g}%, largest {100. * max_error:.2g}%")
    mean_error, max_error = relative_errors(xi, profiles['W'], W_fit(xi, W))
    logger.info(f"W(xi) = (xi - 1)^{W['nu1']:g} ({W['A1']:g} {W['B1']:+g} xi {W['C1']:+g} xi^2), "
                f"1 < xi < {xi_jump:g}")
    logger.info(f"W(xi) = (xi - 1)^{W['nu2']:g} ({W['A2']:g} {W['B2']:+g} xi {W['C2']:+g} xi^2), "
                f"xi >= {xi_jump:g}: mean error {100. * mean_error:.2g}%, largest {100. * max_error:.2g}%")
    return fits


def temperature_scale(solver, t):
    """The temperature at W = 1 and the time t < 0, (w / (f rho0^(1 - mu)))^(1/beta) with
    w = (B^(2+b) |t|^(delta (2+b) - 1))^(1/n): r^m rho^(1 - mu) = rho0^(1 - mu) does not depend on r."""
    w = (solver.B ** (2. + solver.b) * abs(t) ** (solver.delta * (2. + solver.b) - 1.)) ** (1. / solver.n)
    return (w / (solver.f * solver.rho0 ** (1. - solver.mu))) ** (1. / solver.beta)


def temperature_from_fits(solver, fits, r, t):
    """The temperature T = temperature_scale(t) W^(1/beta) at the radii r and the time t < 0, from the fitted W of
    fits (fit_self_similar_profiles)."""
    xi = np.array(r, dtype=float) / solver.front_radius(t)
    return temperature_scale(solver, t) * W_fit(xi, fits['W']) ** (1. / solver.beta)


def bath_temperature_from_fits(solver, fits, R, t):
    """The bath temperature T_bath = [1 + C |t|^gamma Lambda(xi_R)]^(1/4) T_s at the boundary R and the time t < 0,
    from the fitted V and W of fits, with Lambda = xi^(1-m) V W^(1 - 4/beta).

    T_s^4 W^(1 - 4/beta) = temperature_scale^4 W, which stays finite at the front, W = 0.
    """
    boundary = MarshakBoundaryCondition(solver)
    xi_R = solver.xi_R(R, t)
    V, W = V_fit([xi_R], fits['V'])[0], W_fit([xi_R], fits['W'])[0]
    T_scale = temperature_scale(solver, t)
    return (T_scale ** 4 * W ** (4. / solver.beta)
            + boundary.C * abs(t) ** boundary.gamma * xi_R ** (1. - solver.m) * V * W * T_scale ** 4) ** 0.25
