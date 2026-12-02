"""Scalar vanilla pricing under flat rates, dividend yield and volatility."""

from dataclasses import dataclass
from math import exp, expm1, isfinite, log, sqrt

import numpy as np
from scipy.optimize import root_scalar
from scipy.special import log_ndtr, ndtr


def _contract(spot, strike, maturity, rate, dividend, right):
    if not all(map(isfinite, (spot, strike, maturity, rate, dividend))):
        raise ValueError("Contract inputs must be finite")
    if spot <= 0 or strike <= 0 or maturity < 0:
        raise ValueError("Require positive spot/strike and nonnegative maturity")
    if right not in ("call", "put"):
        raise ValueError("right must be 'call' or 'put'")
    try:
        discounted = spot * exp(-dividend * maturity), strike * exp(-rate * maturity)
    except OverflowError as error:
        raise ValueError("Discounted values must be representable") from error
    if not all(isfinite(value) and value > 0 for value in discounted):
        raise ValueError("Discounted values must be finite and positive")
    return discounted


def _sigma(volatility):
    if not isfinite(volatility) or volatility < 0:
        raise ValueError("Volatility must be finite and nonnegative")


def _d(spot_pv, strike_pv, maturity, volatility):
    m = log(spot_pv) - log(strike_pv)
    s = volatility * sqrt(maturity)
    return m / s + 0.5 * s, m / s - 0.5 * s


def bounds(spot, strike, maturity, rate, dividend=0.0, right="call"):
    """European price bounds, coincident at expiry."""
    a, b = _contract(spot, strike, maturity, rate, dividend, right)
    lower = max(a - b if right == "call" else b - a, 0.0)
    upper = a if right == "call" else b
    return lower, lower if maturity == 0 else upper


def _time_value(a, b, maturity, volatility):
    """Price the forward-OTM leg using the difference of log-CDF terms."""
    if maturity == 0 or volatility * sqrt(maturity) == 0:
        return 0.0
    d1, d2 = _d(a, b, maturity, volatility)
    if a <= b:
        first, second = log(a) + log_ndtr(d1), log(b) + log_ndtr(d2)
    else:
        first, second = log(b) + log_ndtr(-d2), log(a) + log_ndtr(-d1)
    if not isfinite(first):
        return 0.0
    return min(a, b, exp(first) * -expm1(min(0.0, second - first)))


def black_scholes(spot, strike, maturity, rate, volatility, dividend=0.0, right="call"):
    """European option value per underlying unit, in currency units."""
    a, b = _contract(spot, strike, maturity, rate, dividend, right)
    _sigma(volatility)
    lower = max(a - b if right == "call" else b - a, 0.0)
    upper = a if right == "call" else b
    return min(upper, lower + _time_value(a, b, maturity, volatility))


def greeks(spot, strike, maturity, rate, volatility, dividend=0.0, right="call"):
    """Delta, gamma, vega, calendar theta and rho (vol/rate per unit)."""
    a, b = _contract(spot, strike, maturity, rate, dividend, right)
    _sigma(volatility)
    if maturity == 0 or volatility * sqrt(maturity) == 0:
        raise ValueError("Greeks require positive time and volatility")
    sign = 1 if right == "call" else -1
    d1, d2 = _d(a, b, maturity, volatility)
    pdf = exp(-0.5 * (d1 * d1)) / sqrt(2 * np.pi)
    return {
        "delta": sign * (a / spot) * ndtr(sign * d1),
        "gamma": a * pdf / (spot**2 * volatility * sqrt(maturity)),
        "vega": a * pdf * sqrt(maturity),
        "theta": (-a * pdf * volatility / (2 * sqrt(maturity))
                  - sign * rate * b * ndtr(sign * d2)
                  + sign * dividend * a * ndtr(sign * d1)),
        "rho": sign * maturity * b * ndtr(sign * d2),
    }


@dataclass(frozen=True)
class ImpliedVol:
    volatility: float
    iterations: int
    residual: float


def implied_volatility(price, spot, strike, maturity, rate, dividend=0.0,
                       right="call", *, method="brent", max_vol=16.0):
    """Invert a European price. Exact intrinsic maps to zero; the upper bound has no finite root."""
    a, b = _contract(spot, strike, maturity, rate, dividend, right)
    lower, upper = bounds(spot, strike, maturity, rate, dividend, right)
    if method not in ("brent", "newton"):
        raise ValueError("Unknown solver")
    if not isfinite(max_vol) or max_vol <= 0:
        raise ValueError("max_vol must be positive and finite")
    if maturity == 0 or not isfinite(price) or not lower <= price < upper:
        raise ValueError("Price is outside the finite-IV domain")
    if price == lower:
        return ImpliedVol(0.0, 0, 0.0)

    target = price - lower

    def residual(vol):
        return _time_value(a, b, maturity, vol) - target

    lo, hi = 0.0, min(0.5, max_vol)
    while hi < max_vol and residual(hi) < 0:
        hi = min(2 * hi, max_vol)
    high_value = residual(hi)
    if high_value < 0:
        raise ValueError("Root exceeds the configured volatility cap")
    if high_value == 0:
        return ImpliedVol(hi, 0, 0.0)
    if method == "brent":
        solution = root_scalar(residual, bracket=(lo, hi), method="brentq", xtol=5e-14, maxiter=200)
        if not solution.converged:
            raise RuntimeError("Brent solver did not converge")
        return ImpliedVol(solution.root, solution.iterations, residual(solution.root))

    vol = (lo + hi) / 2
    for iteration in range(1, 201):
        error = residual(vol)
        if error == 0 or hi - lo <= 5e-14:
            return ImpliedVol(vol, iteration, error)
        if error > 0:
            hi = vol
        else:
            lo = vol
        d1, _ = _d(a, b, maturity, vol)
        vega = a * exp(-0.5 * (d1 * d1)) * sqrt(maturity / (2 * np.pi))
        proposed = vol - error / vega if vega > 0 else vol
        # Keep proposals away from bracket edges so fallback also reduces the interval.
        margin = 0.05 * (hi - lo)
        vol = proposed if lo + margin < proposed < hi - margin else (lo + hi) / 2
    raise RuntimeError("Safeguarded Newton solver did not converge")


def binomial(spot, strike, maturity, rate, volatility, dividend=0.0, right="call",
             *, steps=200, american=False):
    """CRR recombining tree with optional early exercise at each node."""
    _contract(spot, strike, maturity, rate, dividend, right)
    _sigma(volatility)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    sign = 1 if right == "call" else -1
    if maturity == 0:
        return max(sign * (spot - strike), 0.0)
    if volatility == 0:
        times = np.linspace(0, maturity, steps + 1) if american else maturity
        exercise = np.exp(-rate * times) * np.maximum(
            sign * (spot * np.exp((rate - dividend) * times) - strike), 0.0)
        return float(np.max(exercise))
    dt = maturity / steps
    dx = volatility * sqrt(dt)
    drift = (rate - dividend) * dt
    if not -dx < drift < dx:
        raise ValueError("CRR requires down < risk-neutral growth < up; refine the tree")
    p = expm1(drift + dx) / expm1(2 * dx)
    discount = exp(-rate * dt)
    offsets = np.arange(steps + 1)

    def exercise(n):
        spots = np.exp(log(spot) + dx * (2 * offsets[:n + 1] - n))
        return np.maximum(sign * (spots - strike), 0.0)

    values = exercise(steps)
    for level in range(steps - 1, -1, -1):
        values = discount * ((1 - p) * values[:-1] + p * values[1:])
        if american:
            values = np.maximum(values, exercise(level))
    return float(values[0])


def monte_carlo(spot, strike, maturity, rate, volatility, dividend=0.0, right="call",
                *, samples=10_000, seed=42, antithetic=False):
    """Return price and SE; samples counts independent normals or independent pairs."""
    _contract(spot, strike, maturity, rate, dividend, right)
    _sigma(volatility)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
        raise ValueError("samples must be an integer of at least two")
    sign = 1 if right == "call" else -1
    z = np.random.default_rng(seed).standard_normal(samples)
    drift = (rate - dividend - 0.5 * volatility**2) * maturity
    scale = volatility * sqrt(maturity)
    discount = exp(-rate * maturity)

    def payoff(x):
        terminal = spot * np.exp(drift + scale * x)
        return discount * np.maximum(sign * (terminal - strike), 0.0)

    values = payoff(z)
    if antithetic:
        values = (values + payoff(-z)) / 2
    return float(values.mean()), float(values.std(ddof=1) / sqrt(samples))
