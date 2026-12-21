"""Self-similar converging Marshak wave in a medium with a power-law density.

A supersonic radiation heat wave converges onto the centre of a cold medium at rest with density
rho0 r^(-omega). The heat is carried by radiation in the diffusion limit, with power-law opacity and energy
density. The problem has a similarity solution of the second kind: the exponent delta of the heat front
position r_F ~ |t|^delta is an eigenvalue, found by matching two trajectories in the Z-V plane.
"""
import functools
import logging
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

logger = logging.getLogger(__name__)

# the trajectories start at Z = Z0, next to the critical points A = (0, delta) and O = (0, 0) of the Z-V
# plane, on the series of V(Z) through them; delta changes by ~1e-9 from Z0 = -1e-6 to -1e-7
Z0 = -1e-6

# a trajectory that does not reach the singularity line by Z_END is stopped there
Z_END = -20.

# the heat front is at xi = r / r_F = 1, ln xi = LN_XI_FRONT: the medium is cold ahead of it (ln xi < LN_XI_FRONT)
LN_XI_FRONT = 0.

# the system is stiff next to A and O, with rates of order n delta / |Z0|: LSODA stalls there (corrector
# convergence fails) while BDF with the analytic Jacobian takes a few hundred steps
METHOD = 'BDF'
RTOL, ATOL = 1e-10, 1e-14

# status of solve_ivp
ODE_FAILED, ODE_FINISHED, ODE_EVENT = -1, 0, 1

# bound on the range of ln xi of a trajectory: a trajectory spans ln xi of order 10
LN_XI_SPAN = 1e6

# direction of the integration of a trajectory in ln xi: both trajectories go towards negative Z, which is
# towards larger xi from A and towards smaller xi from O
TOWARDS_LARGER_XI, TOWARDS_SMALLER_XI = 1., -1.

# a trajectory needs a few thousand evaluations; solve_ivp keeps every step, so a stalled integration
# would otherwise grow without bound
MAX_RHS_EVALUATIONS = 200000

# the bracket of delta is widened by DELTA_FACTOR from delta = 1
DELTA_FACTOR = 1.25


def terminal_event(event=None, *, description=None, direction=0.):
    """Decorator: solve_ivp stops at the first zero of event it crosses in direction.

    description says what the integration has reached, in error messages (default: the function
    name). direction is that of solve_ivp: +1 rising through zero, -1 falling, 0 either.
    Use as @terminal_event or @terminal_event(description='the singularity line', direction=1.).
    """
    def decorate(event):
        event.terminal = True
        event.direction = direction
        event.description = description or event.__name__
        return event

    return decorate if event is None else decorate(event)


def first_event(result, events):
    """The event that stopped the integration of solve_ivp, at t = result.t[-1]."""
    for event, t in zip(events, result.t_events):
        if t.size and t[0] == result.t[-1]:
            return event


class ConvergingMarshakWaveSolverError(RuntimeError):
    """The similarity solution cannot be computed for the given parameters."""


def integrate_ode(ode, region, t_span, y0, events, *, jac, args):
    """Integrate dy/dt = ode(t, y, *args) over t_span with solve_ivp.

    region names the integrated trajectory in the error messages. events are terminal events of
    (t, y, *args) and jac the Jacobian of ode. Returns the result of solve_ivp, with the dense solution up
    to where the integration stopped, and the event that stopped it (None if it reached the end of t_span).
    Raises ConvergingMarshakWaveSolverError if the integration fails or needs more than MAX_RHS_EVALUATIONS
    evaluations of ode.
    """
    evaluations = 0

    def counted_ode(t, y, *args):
        nonlocal evaluations
        evaluations += 1
        if evaluations > MAX_RHS_EVALUATIONS:
            raise ConvergingMarshakWaveSolverError(
                f"the integration of the {region} does not finish in {MAX_RHS_EVALUATIONS} evaluations")
        return ode(t, y, *args)

    try:
        result = solve_ivp(counted_ode, t_span, y0, method=METHOD, rtol=RTOL, atol=ATOL, jac=jac,
                           dense_output=True, events=events, args=args)
    except ValueError as error:
        raise ConvergingMarshakWaveSolverError(f"the integration of the {region} fails: {error}") from error

    if result.status == ODE_FAILED:
        raise ConvergingMarshakWaveSolverError(f"the integration of the {region} fails: {result.message}")

    event = first_event(result, events) if result.status == ODE_EVENT else None
    return result, event


class NoSignChangeError(ValueError):
    """The function of a root finding does not change sign over its bracket."""


def find_bracket(f, a, b, quantity, factor=2., maxiter=100):
    """A bracket (a, b') of a root of f, with b' = b factor^k the first for which f changes sign.

    quantity names the root in the error message. Raises NoSignChangeError if f does not change
    sign within maxiter widenings.
    """
    fa = f(a)
    for _ in range(maxiter):
        if fa * f(b) <= 0.:
            return a, b
        b *= factor
    raise NoSignChangeError(f"{quantity}: no sign change over [{a:.6g}, {b:.6g}]")


def find_root(f, bracket, quantity, **tolerances):
    """The root of f in bracket, by the Brent method of root_scalar.

    quantity names the root in the error messages. tolerances are xtol and rtol of root_scalar.
    Raises NoSignChangeError if f does not change sign over bracket (or is nan at an end),
    RuntimeError if Brent does not converge.
    """
    a, b = bracket
    fa, fb = f(a), f(b)
    if not fa * fb <= 0.:
        raise NoSignChangeError(f"{quantity}: no sign change over [{a:.6g}, {b:.6g}], "
                                f"f = {fa:.6g} and {fb:.6g}")
    solution = root_scalar(f, bracket=bracket, method='brentq', **tolerances)
    # root_scalar does not raise when the iteration does not converge
    if not solution.converged:
        raise RuntimeError(f"{quantity} does not converge: {solution.flag}")

    return solution.root


class Units:
    """cgs constants, and the temperature and time units of the examples."""
    sigma_sb = 5.670374419e-5
    clight = 2.99792458e10
    arad = 4. * sigma_sb / clight
    ev_kelvin = 1.160451812e4
    hev_kelvin = 100. * ev_kelvin
    kev_kelvin = 1000. * ev_kelvin
    nsec = 1e-9


GEOMETRIES = {'planar': 1, 'cylindrical': 2, 'spherical': 3}

# attributes of the solver listed by parameter_table, with their meaning
PARAMETERS = (
    ('input', (
        ('d', 'geometry: 1 planar, 2 cylindrical, 3 spherical'),
        ('rho0', 'density rho0 r^(-omega)'),
        ('omega', 'density power'),
        ('g', '1 / k_t = g T^alpha rho^(-(1 + lam))'),
        ('alpha', 'temperature power of 1 / k_t'),
        ('lam', 'density power of 1 / k_t'),
        ('f', 'u = f T^beta rho^(1 - mu)'),
        ('beta', 'temperature power of u'),
        ('mu', 'density power of u'),
        ('r_front', 'heat front radius at t_front'),
        ('t_front', 'time of r_front, < 0'),
    )),
    ('derived', (
        ('n', '(4 + alpha - beta) / beta'),
        ('k', 'omega (1 + lam)'),
        ('m', 'omega (1 - mu)'),
        ('a', 'd - 1 - m'),
        ('b', '-(k + m)'),
        ('kappa', '2 + b + n (a + 1)'),
        ('A', 'F = -A r^k (r^m u)^n d(r^m u)/dr'),
    )),
)


def parameter_table(solver):
    """The input and derived parameters of ``solver`` as a table."""
    names = [name for _, rows in PARAMETERS for name, _ in rows]
    meanings = [meaning for _, rows in PARAMETERS for _, meaning in rows]
    w_name = max(len('variable'), *map(len, names))
    w_value = 12
    w_meaning = max(len('meaning'), *map(len, meanings))

    def row(name, value, meaning):
        return f" {name:<{w_name}} | {value:>{w_value}} | {meaning}"

    rule = f"-{'-' * w_name}-+-{'-' * w_value}-+-{'-' * w_meaning}"
    lines = ['', 'converging Marshak wave: parameters', rule, row('variable', 'value', 'meaning'), rule]
    for group, rows in PARAMETERS:
        lines += [group.capitalize().center(len(rule)).rstrip(), rule]
        lines += [row(name, f"{getattr(solver, name):.6g}", meaning) for name, meaning in rows]
        lines.append(rule)
    return '\n'.join(lines)


class ConvergingMarshakWaveSolver:
    """Solve for a converging Marshak wave in a cold medium with density rho = rho0 r^(-omega).

    Governing equations
    -------------------
    In the supersonic regime, the medium remains at rest and heat flows by
    radiation diffusion in local thermodynamic equilibrium. The geometry index
    d is 1 for planar, 2 for cylindrical, and 3 for spherical geometry.

    The total energy density u and radiative flux F obey

        du/dt = -r^(1 - d) d(r^(d - 1) F)/dr
        F = -c / (3 k_t) d(a_rad T^4)/dr

    The material laws give u and the inverse opacity in terms of T and rho,

        u = f T^beta rho^(1 - mu)
        1 / k_t = g T^alpha rho^(-(1 + lam))

    Diffusion equation
    ------------------
    Define the scaled radius and energy density by

        x = r / A^(1/(2 + b))
        w = r^m u

    In these variables, the diffusion equation becomes

        dw/dt = x^(-a) d(x^(a - b) w^n dw/dx)/dx

    Similarity solution
    -------------------
    For t < 0, the heat front converges towards the centre, reaching it at
    t = 0. Its radius r_F and the similarity coordinate xi are

        r_F = A^(1/(2 + b)) B |t|^delta
        xi = r / r_F

    The profiles Z(xi) and V(xi) determine w, v, and the energy profile W,

        w = (x^(2 + b) |Z| / |t|)^(1/n)
        v = -(x / |t|) V
        W = (xi^(2 + b) |Z|)^(1/n)

    In the (Z, V) plane, the trajectory starts at A = (0, delta) at the
    front (xi = 1), crosses the line (2 + b) Z + n V = 0, and approaches
    the phase-plane origin O = (0, 0) as xi tends to infinity.
    """

    def __init__(self, *, geometry, rho0, omega, g, alpha, lam, f, beta, mu, r_front, t_front):
        """Validate the input parameters and compute the diffusion exponents and constants.

        All arguments are keyword-only.

        Geometry and density
        --------------------
        Set geometry to 1 ('planar'), 2 ('cylindrical'), or 3 ('spherical').

        The parameters rho0 and omega define the initial density profile

            rho = rho0 r^(-omega)

        Material laws
        -------------
        The parameters g, alpha, and lam define the inverse opacity

            1 / k_t = g T^alpha rho^(-(1 + lam))

        The parameters f, beta, and mu define the total energy density

            u = f T^beta rho^(1 - mu)

        Heat front
        ----------
        The reference radius r_front and time t_front fix the normalization
        of the heat front trajectory through

            r_F(t_front) = r_front

        Physical constants
        ------------------
        The radiation constant a_rad and the speed of light c are those of
        Units, in cgs units.

        Parameter constraints
        ---------------------
        The input parameters must satisfy

            rho0, g, f, beta, r_front > 0
            t_front < 0
            n = (4 + alpha - beta) / beta > 0

        Raises
        ------
        ValueError
            If the geometry is invalid or any parameter constraint is violated.
        """
        if isinstance(geometry, str):
            if geometry not in GEOMETRIES:
                raise ValueError(f"geometry must be one of {list(GEOMETRIES)} or 1, 2, 3, got {geometry!r}")
            self.d = GEOMETRIES[geometry]
        elif geometry in (1, 2, 3):
            self.d = int(geometry)
        else:
            raise ValueError(f"geometry must be one of {list(GEOMETRIES)} or 1, 2, 3, got {geometry!r}")

        self.rho0 = rho0
        self.omega = omega
        self.g = g
        self.alpha = alpha
        self.lam = lam
        self.f = f
        self.beta = beta
        self.mu = mu
        self.r_front = r_front
        self.t_front = t_front

        for name in ('rho0', 'g', 'f', 'beta', 'r_front'):
            if not getattr(self, name) > 0.:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if not t_front < 0.:
            raise ValueError(f"t_front must be negative, got {t_front}")

        n = (4. + alpha - beta) / beta
        if not n > 0.:
            raise ValueError(f"n = (4 + alpha - beta) / beta must be positive, got {n}")

        # the exponents of dw/dt = x^(-a) d(x^(a-b) w^n dw/dx)/dx
        self.k = omega * (1. + lam)
        self.m = omega * (1. - mu)
        self.n = n
        self.a = self.d - 1. - self.m
        self.b = -(self.k + self.m)
        self.kappa = 2. + self.b + n * (self.a + 1.)
        self.A = (4. * Units.arad * Units.clight * g
                  / (3. * beta * f ** ((4. + alpha) / beta) * rho0 ** (lam + 1. + (1. - mu) * (alpha + 4.) / beta)))

        # set by setup_solver: the similarity exponent, the start of the trajectories, the dense solutions
        # (Z, V) of the trajectories as functions of ln xi, the ln xi at which the trajectory from A starts and
        # reaches the singularity line, and the largest ln xi and xi of the trajectory from O
        self.delta = None
        self.Z0 = None
        self.solution_from_A = None
        self.solution_from_O = None
        self.ln_xi_start_A = None
        self.ln_xi_singularity_line = None
        self.ln_xi_max = None
        self.xi_max = None

        logger.info(parameter_table(self))

    def assert_root_set(self):
        """Raise ValueError if the similarity exponent is not set."""
        if self.delta is None:
            raise ValueError("the similarity exponent delta is not set: call setup_solver() first")

    def ode(self, ln_xi, y, delta):
        """d(Z, V)/dln(xi) along a trajectory of dV/dZ = N / D, with D = n Z ((2+b) Z + n V) and
        N = ((2+b) delta - 1) Z + n (a+1) V Z + n (delta - V) V.

        With dln(xi)/dZ = -1 / ((2+b) Z + n V), dZ/dln(xi) = -D / (n Z) and dV/dln(xi) = -N / (n Z): the same
        curves as dV/dZ, but finite on the singularity line D = 0, where Z turns. The equations do not depend
        on ln xi, so a trajectory may start at any ln xi.
        """
        Z, V = y
        n, a, b = self.n, self.a, self.b
        return [-((2. + b) * Z + n * V),
                -(((2. + b) * delta - 1.) + n * (a + 1.) * V + n * (delta - V) * V / Z) / n]

    def jacobian(self, ln_xi, y, delta):
        """The Jacobian d(ode)/d(Z, V)."""
        Z, V = y
        n, a, b = self.n, self.a, self.b
        return [[-(2. + b), -n],
                [(delta - V) * V / Z ** 2, -((a + 1.) + (delta - 2. * V) / Z)]]

    @terminal_event(description='the singularity line')
    def _singularity_line_event(self, ln_xi, y, delta):
        """(2+b) Z + n V, zero on the singularity line."""
        return (2. + self.b) * y[0] + self.n * y[1]

    def _Z_end(self, delta):
        """The Z at which a trajectory that has not reached the singularity line is stopped."""
        return min(Z_END, -self.n / (2. + self.b) * delta)

    @terminal_event(description='Z_end')
    def _Z_end_event(self, ln_xi, y, delta):
        """Z - Z_end."""
        return y[0] - self._Z_end(delta)

    def _integrate_trajectory(self, region, delta, ln_xi0, direction, Z0, V0):
        """Integrate the trajectory from (Z0, V0) at ln_xi0 in direction (TOWARDS_LARGER_XI or
        TOWARDS_SMALLER_XI) until the singularity line or Z_end.

        Returns the result of solve_ivp in ln xi, with y = (Z, V), and the event that stopped it.
        """
        return integrate_ode(self.ode, region, (ln_xi0, ln_xi0 + direction * LN_XI_SPAN), [Z0, V0],
                             [self._singularity_line_event, self._Z_end_event],
                             jac=self.jacobian, args=(delta,))

    def _series_from_A(self, delta):
        """c_A and q of the series V = delta + c_A Z of the trajectory from A.

        c_A = (kappa delta - 1) / (n (n+1) delta).

        Along the series dZ/dln(xi) = -(n delta + q Z), q = 2 + b + n c_A, so with Z = 0 at the front xi = 1
            Z = (n delta / q) (exp(-q ln xi) - 1),    ln xi = -ln(1 + q Z / (n delta)) / q
        (Z = -n delta ln xi for q = 0).
        """
        c_A = (self.kappa * delta - 1.) / (self.n * (self.n + 1.) * delta)
        return c_A, 2. + self.b + self.n * c_A

    def _integrate_from_A(self, delta, Z0):
        """The trajectory from A = (0, delta) at the front xi = 1, started at Z0 on the series of
        _series_from_A, at its ln xi."""
        c_A, q = self._series_from_A(delta)
        V0 = delta + c_A * Z0
        ln_xi0 = -math.log1p(q * Z0 / (self.n * delta)) / q if q != 0. else -Z0 / (self.n * delta)
        # dZ/dln(xi) = -((2+b) Z + n V) ~ -n delta < 0 near A: Z decreases towards larger xi
        return self._integrate_trajectory('trajectory from A', delta, ln_xi0, TOWARDS_LARGER_XI, Z0, V0)

    def _integrate_from_O(self, delta, Z0):
        """The trajectory from O = (0, 0), started at Z0 on V = alpha_O Z + gamma_O Z^2, with
        alpha_O = -((2+b) delta - 1) / (n delta) and gamma_O = -alpha_O (kappa delta - 1 - n) / (n delta^2).

        Its ln xi is known only up to a constant: it starts at ln xi = 0, and set_root shifts it to meet the
        trajectory from A on the singularity line.
        """
        alpha_O = -((2. + self.b) * delta - 1.) / (self.n * delta)
        gamma_O = -alpha_O * (self.kappa * delta - 1. - self.n) / (self.n * delta ** 2)
        V0 = alpha_O * Z0 + gamma_O * Z0 ** 2
        # dZ/dln(xi) = -((2+b) Z + n V) ~ -Z0 / delta > 0 near O: Z decreases towards smaller xi
        return self._integrate_trajectory('trajectory from O', delta, 0., TOWARDS_SMALLER_XI, Z0, V0)

    def _Z_at_singularity_line(self, delta, result, event):
        """The Z at which a trajectory crosses the singularity line, Z_end if it does not."""
        return result.y[0][-1] if event == self._singularity_line_event else self._Z_end(delta)

    def setup_solver(self, *, Z0=Z0):
        """Set up the solver: calculate the similarity exponent delta and the profiles Z, V.

        Call it once before solve and calculate_self_similar_profiles.

        Parameters
        ----------
        Z0 : float, keyword-only
            The Z at which the trajectories start, < 0.

        Returns
        -------
        ConvergingMarshakWaveSolver
            self, with delta and the profiles set.

        Raises
        ------
        ValueError
            If Z0 is not negative.
        NoSignChangeError, RuntimeError, ConvergingMarshakWaveSolverError
            From _find_delta, if delta is not found.
        """
        if not Z0 < 0.:
            raise ValueError(f"Z0 must be negative, got {Z0}")
        logger.info("setting up the solver...")
        self.Z0 = Z0
        self.set_root(self._find_delta(Z0))
        return self

    def _find_delta(self, Z0):
        """The similarity exponent: the delta at which the trajectories from A and from O cross the
        singularity line at the same Z.

        Raises
        ------
        NoSignChangeError
            If no bracket of delta is found.
        ConvergingMarshakWaveSolverError
            If a trajectory of the root does not reach the singularity line, or the relative mismatch between
            the two intersections exceeds the tolerance.
        """
        logger.info(f"calculating delta (for Z0={Z0:.6g})...")

        @functools.cache
        def root_is_delta(delta):
            Z_A = self._Z_at_singularity_line(delta, *self._integrate_from_A(delta, Z0))
            Z_O = self._Z_at_singularity_line(delta, *self._integrate_from_O(delta, Z0))
            return Z_A - Z_O

        # root_is_delta is positive for small delta and negative for large delta
        factor = DELTA_FACTOR if root_is_delta(1.) > 0. else 1. / DELTA_FACTOR
        bracket = find_bracket(root_is_delta, 1., factor, 'delta', factor=factor)
        delta = find_root(root_is_delta, bracket, 'delta')

        result_A, event_A = self._integrate_from_A(delta, Z0)
        _, event_O = self._integrate_from_O(delta, Z0)
        if event_A != self._singularity_line_event or event_O != self._singularity_line_event:
            raise ConvergingMarshakWaveSolverError(f"delta = {delta:.15g}: a trajectory does not reach "
                                                   "the singularity line")
        # Brent's method converges in delta. Check the mismatch relative to the intersection from A.
        Z_A = result_A.y[0][-1]
        residual = abs(root_is_delta(delta))
        if residual > 1e-6 * abs(Z_A):
            raise ConvergingMarshakWaveSolverError(f"delta = {delta:.15g}: intersections do not match "
                                                   f"(residual {residual:.3g}, Z_A={Z_A:.6g})")

        logger.info(f"found delta={delta:.15g} (residual {residual:.3g})")
        return delta

    def set_root(self, delta):
        """Set the similarity exponent delta and integrate its trajectories, whose dense solutions in ln xi
        are the profiles Z, V.

        The trajectories are integrated from Z0 (self.Z0, or Z0 if not set).
        """
        if self.Z0 is None:
            self.Z0 = Z0
        result_A, event_A = self._integrate_from_A(delta, self.Z0)
        result_O, event_O = self._integrate_from_O(delta, self.Z0)
        if event_A != self._singularity_line_event or event_O != self._singularity_line_event:
            raise ConvergingMarshakWaveSolverError(f"delta = {delta:.15g}: a trajectory does not reach "
                                                   "the singularity line")
        # the trajectory from O is integrated from ln xi = 0: shifted by ln_xi_shift_O, it meets the trajectory
        # from A on the singularity line and starts at xi_max
        ln_xi_shift_O = result_A.t[-1] - result_O.t[-1]

        self.delta = delta
        self.solution_from_A = result_A.sol
        self.solution_from_O = lambda ln_xi: result_O.sol(ln_xi - ln_xi_shift_O)
        self.ln_xi_start_A = result_A.t[0]
        self.ln_xi_singularity_line = result_A.t[-1]
        self.ln_xi_max = ln_xi_shift_O
        self.xi_max = math.exp(ln_xi_shift_O)
        logger.info(f"delta={delta:.15g}, xi_max={self.xi_max:.6g}")

    def calculate_self_similar_profiles(self, xi_in):
        """Similarity profiles at xi = r / r_F, r_F the heat front radius, for the root set in the attributes.

        The profiles are

            Z = t w^n / x^(2 + b)
            V = -v |t| / x
            W = (xi^(2 + b) |Z|)^(1/n)

        Parameters
        ----------
        xi_in : array_like
            One-dimensional array of xi >= 0, in any order.

        Returns
        -------
        dict
            V, Z and W, each a one-dimensional array of the length of xi_in (nan for xi >= xi_max).

        Raises
        ------
        ValueError
            If xi_in is not one-dimensional, finite and >= 0, or the solver is not set up (setup_solver).
        """
        self.assert_root_set()

        xi = np.array(xi_in, dtype=float)
        if xi.ndim != 1:
            raise ValueError(f"xi must be 1d, got ndim = {xi.ndim}")
        if np.any(xi < 0.) or not np.all(np.isfinite(xi)):
            raise ValueError("xi must be finite and >= 0")

        # ln xi, with ln 0 = -inf at the centre r = 0 (without the warning of np.log)
        with np.errstate(divide='ignore'):
            ln_xi = np.log(xi)

        result = {name: np.full_like(xi, np.nan) for name in ('V', 'Z', 'W')}

        # cold medium ahead of the front
        cold = ln_xi < LN_XI_FRONT
        result['Z'][cold], result['V'][cold] = self._profiles_cold(ln_xi[cold])

        # from the front to the start of the trajectory from A (ln xi ~ |Z0| / (n delta))
        series = (ln_xi >= LN_XI_FRONT) & (ln_xi < self.ln_xi_start_A)
        result['Z'][series], result['V'][series] = self._profiles_series_A(ln_xi[series])

        # from the start of the trajectory from A to the singularity line
        from_A = (ln_xi >= self.ln_xi_start_A) & (ln_xi <= self.ln_xi_singularity_line)
        result['Z'][from_A], result['V'][from_A] = self._profiles_from_A(ln_xi[from_A])

        # from the singularity line towards larger xi, on the trajectory from O; beyond xi_max, where it
        # starts, the profiles stay nan
        from_O = (ln_xi > self.ln_xi_singularity_line) & (ln_xi < self.ln_xi_max)
        result['Z'][from_O], result['V'][from_O] = self._profiles_from_O(ln_xi[from_O])

        # W = (xi^(2+b) |Z|)^(1/n), the similarity profile of w = r^m u: zero in the cold medium, from Z behind
        # the front
        result['W'][cold] = 0.
        heated = (ln_xi >= LN_XI_FRONT) & (ln_xi < self.ln_xi_max)
        result['W'][heated] = (np.exp((2. + self.b) * ln_xi[heated]) * np.abs(result['Z'][heated])) ** (1. / self.n)

        return result

    def _profiles_cold(self, ln_xi):
        """Z, V in the cold medium ahead of the front, ln xi < LN_XI_FRONT: zero."""
        return np.zeros_like(ln_xi), np.zeros_like(ln_xi)

    def _profiles_series_A(self, ln_xi):
        """Z, V from the front to the start of the trajectory from A, LN_XI_FRONT <= ln xi < ln_xi_start_A: the
        series of _series_from_A, Z = (n delta / q) (exp(-q ln xi) - 1) (-n delta ln xi for q = 0),
        V = delta + c_A Z."""
        c_A, q = self._series_from_A(self.delta)
        n_delta = self.n * self.delta
        Z = n_delta / q * np.expm1(-q * ln_xi) if q != 0. else -n_delta * ln_xi
        return Z, self.delta + c_A * Z

    def _profiles_from_A(self, ln_xi):
        """Z, V from the start of the trajectory from A to the singularity line,
        ln_xi_start_A <= ln xi <= ln_xi_singularity_line: its dense solution."""
        # the dense solutions of solve_ivp cannot be evaluated on an empty array
        if ln_xi.size == 0:
            return np.empty(0), np.empty(0)
        Z, V = self.solution_from_A(ln_xi)
        return Z, V

    def _profiles_from_O(self, ln_xi):
        """Z, V from the singularity line to the start of the trajectory from O,
        ln_xi_singularity_line < ln xi < ln_xi_max: its dense solution."""
        # the dense solutions of solve_ivp cannot be evaluated on an empty array
        if ln_xi.size == 0:
            return np.empty(0), np.empty(0)
        Z, V = self.solution_from_O(ln_xi)
        return Z, V

    @property
    def B(self):
        """The coefficient of the front radius r_F = A^(1/(2+b)) B |t|^delta."""
        return self.r_front * self.A ** (-1. / (2. + self.b)) / abs(self.t_front) ** self.delta

    def front_radius(self, t):
        """The heat front radius r_F = A^(1/(2+b)) B |t|^delta at the time t <= 0."""
        self.assert_root_set()
        if not t <= 0.:
            raise ValueError(f"t must be <= 0, got {t}")
        return self.A ** (1. / (2. + self.b)) * self.B * abs(t) ** self.delta

    def time_at_front_radius(self, front_radius):
        """The time t < 0 at which the heat front reaches front_radius >= 0."""
        self.assert_root_set()
        if not front_radius >= 0.:
            raise ValueError(f"front_radius must be >= 0, got {front_radius}")
        return -(front_radius / (self.A ** (1. / (2. + self.b)) * self.B)) ** (1. / self.delta)

    def xi_R(self, R, t):
        """The similarity coordinate xi = R / r_F(t) of the radius R at the time t < 0."""
        return R / self.front_radius(t)

    def density(self, r):
        """rho0 r^(-omega)."""
        return self.rho0 * r ** (-self.omega)

    def temperature_from_energy_density(self, u, rho):
        """T of the energy density u = f T^beta rho^(1 - mu) at the density rho."""
        return (u / (self.f * rho ** (1. - self.mu))) ** (1. / self.beta)

    def energy_density_from_temperature(self, T, rho):
        """u = f T^beta rho^(1 - mu)."""
        return self.f * rho ** (1. - self.mu) * T ** self.beta

    def solve(self, r, t):
        """Evaluate the physical profiles at the radii r and time t < 0.

        Call setup_solver() once before evaluating the solution.

        Parameters
        ----------
        r : array_like
            One-dimensional array of finite, non-negative radii, in any order.
        t : float
            Time before the heat front reaches the centre (t < 0).

        Physical profiles
        -----------------
        The scaled radius and similarity coordinate are

            x = r / A^(1/(2 + b))
            xi = r / r_F(t)

        The similarity profiles W(xi) and V(xi) determine w and v through

            w = (B^(2 + b) |t|^(delta (2 + b) - 1))^(1/n) W
            v = -B |t|^(delta - 1) xi V

        The total energy density u, temperature T, and radiative flux F
        in the heated medium are then

            u = w / r^m
            T = (u / (f rho^(1 - mu)))^(1/beta)
            F = A^((1 - m)/(2 + b)) x^(-m) w v

        Ahead of the heat front (xi < 1, including r = 0), all profiles
        vanish. For xi >= xi_max, all profiles return NaN.

        Returns
        -------
        dict
            A dictionary of one-dimensional arrays with the same length
            and ordering as r, containing

                energy_density    Total energy density u.
                temperature       Temperature T.
                radiation_flux    Radiative flux F.
                w                 Scaled energy density w.
                v                 Auxiliary variable v.

        Raises
        ------
        ValueError
            If t is non-negative, r is not one-dimensional, contains
            negative or non-finite values, or the solver has not been set up.
        """
        if not t < 0.:
            raise ValueError(f"t must be negative, got {t}")

        self.assert_root_set()

        r = np.array(r, dtype=float)
        if r.ndim != 1:
            raise ValueError(f"r must be 1d, got ndim = {r.ndim}")

        x = r * self.A ** (-1. / (2. + self.b))
        xi = x / (self.B * abs(t) ** self.delta)

        if np.any(xi >= self.xi_max):
            logger.warning(f"r > {self.xi_max * self.front_radius(t):.6g} is beyond xi_max at t={t:.6g}: nan there")

        profiles = self.calculate_self_similar_profiles(xi)

        w = (self.B ** (2. + self.b) * abs(t) ** (self.delta * (2. + self.b) - 1.)) ** (1. / self.n) * profiles['W']
        v = -self.B * abs(t) ** (self.delta - 1.) * xi * profiles['V']

        # u, T and F are 0 ahead of the front and are evaluated only where it is heated, which avoids
        # 0 / 0 and 0 inf at r = 0
        energy_density = np.where(np.isnan(w), np.nan, 0.)
        temperature = energy_density.copy()
        radiation_flux = energy_density.copy()
        heated = w > 0.
        energy_density[heated] = w[heated] / r[heated] ** self.m
        temperature[heated] = self.temperature_from_energy_density(energy_density[heated], self.density(r[heated]))
        radiation_flux[heated] = (self.A ** ((1. - self.m) / (2. + self.b)) * x[heated] ** (-self.m)
                                  * w[heated] * v[heated])

        return {
            'energy_density': energy_density,
            'temperature': temperature,
            'radiation_flux': radiation_flux,
            'w': w,
            'v': v,
        }


class MarshakBoundaryCondition:
    """The temperatures that drive the converging Marshak wave of a solver at the boundary R of a finite system.

    The wave is driven either by the surface temperature T_s(t) = T(R, t), or by a heat bath at T_bath through
    the Marshak boundary condition
        T_bath = (T_s^4 - 2 F(R, t) / (a_rad c))^(1/4) = [1 + C |t|^gamma Lambda(xi_R)]^(1/4) T_s,
    with xi_R = R / r_F(t) and Lambda = xi^(1-m) V W^(1 - 4/beta).
    """

    def __init__(self, solver):
        """Wrap a solver whose root is set.

        Parameters
        ----------
        solver : ConvergingMarshakWaveSolver
            A solver with its root set (setup_solver or set_root).

        Raises
        ------
        ValueError
            If the root of solver is not set.
        """
        solver.assert_root_set()
        self.solver = solver

    def surface_temperature(self, R, t):
        """The temperature T_s(t) = T(R, t) at the system boundary R."""
        return self.solver.solve([R], t)['temperature'][0]

    def bath_temperature(self, R, t):
        """The temperature T_bath = (T_s^4 - 2 F(R, t) / (a_rad c))^(1/4) of the heat bath that drives the
        wave through the boundary R."""
        solution = self.solver.solve([R], t)
        return (solution['temperature'][0] ** 4
                - 2. * solution['radiation_flux'][0] / (Units.arad * Units.clight)) ** 0.25

    @property
    def C(self):
        """The coefficient of T_bath = [1 + C |t|^gamma Lambda(xi_R)]^(1/4) T_s."""
        solver = self.solver
        return (2. / (Units.clight * Units.arad) * solver.A ** ((1. - solver.m) / (2. + solver.b))
                * (solver.f * solver.rho0 ** (1. - solver.mu)) ** (4. / solver.beta)
                * solver.B ** (1. - solver.m + (2. + solver.b) * (solver.beta - 4.) / (solver.n * solver.beta)))

    @property
    def gamma(self):
        """The time power of T_bath = [1 + C |t|^gamma Lambda(xi_R)]^(1/4) T_s."""
        solver = self.solver
        return (solver.delta * (1. - solver.m) - 1.
                + (solver.delta * (2. + solver.b) - 1.) * (solver.beta - 4.) / (solver.beta * solver.n))

    def Lambda(self, xi):
        """Lambda = xi^(1-m) V W^(1 - 4/beta), of T_bath = [1 + C |t|^gamma Lambda(xi_R)]^(1/4) T_s."""
        solver = self.solver
        profiles = solver.calculate_self_similar_profiles(np.atleast_1d(xi))
        return xi ** (1. - solver.m) * profiles['V'] * profiles['W'] ** (1. - 4. / solver.beta)
