#!/usr/bin/env python3
"""Core score inference for Gaussian signed-power modal transitions.

The implementation is intentionally restricted to fixed dimensions d <= 3.
That is the range used in the main simulation and permits exact, inexpensive
chi-bar-square weights and active-set enumeration without a generic optimizer.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2


EULER_GAMMA = 0.5772156649015328606
M_LOG = 1.0 - (EULER_GAMMA + math.log(2.0)) / 2.0
I0 = math.pi**2 / 4.0 - 1.0
J0 = math.pi**2 / 8.0 - 1.0
TINY = np.finfo(np.float64).tiny


@dataclass(frozen=True)
class NullFit:
    mu: np.ndarray
    scale: np.ndarray
    correlation: np.ndarray
    residuals: np.ndarray


@dataclass(frozen=True)
class ConeFit:
    h: np.ndarray
    statistic: float
    active_mask: int


def validate_correlation(R: np.ndarray, *, min_eigenvalue: float = 1e-10) -> None:
    """Raise if R is not a well-conditioned correlation matrix."""
    R = np.asarray(R, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError("R must be square")
    if not np.allclose(R, R.T, atol=2e-12, rtol=0.0):
        raise ValueError("R must be symmetric")
    if not np.allclose(np.diag(R), 1.0, atol=2e-12, rtol=0.0):
        raise ValueError("R must have unit diagonal")
    if float(np.linalg.eigvalsh(R).min()) <= min_eigenvalue:
        raise ValueError("R must be positive definite and away from singularity")


def signed_power_inverse(z: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Return u=Q_delta^{-1}(z), coordinatewise."""
    z = np.asarray(z, dtype=float)
    delta = np.asarray(delta, dtype=float)
    if np.any(delta < 0.0):
        raise ValueError("the simulation cone requires delta >= 0")
    return np.sign(z) * np.power(np.abs(z), 1.0 / (1.0 + delta))


def generate_latent_normal(rng: np.random.Generator, n: int, R: np.ndarray) -> np.ndarray:
    """Generate N_d(0,R) using a fixed lower Cholesky convention."""
    validate_correlation(R)
    L = np.linalg.cholesky(R)
    return rng.standard_normal((int(n), R.shape[0])) @ L.T


def fit_restricted_normal(x: np.ndarray) -> NullFit:
    """Normal MLE under delta=0, with covariance denominator n."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] <= x.shape[1]:
        raise ValueError("x must be n by d with n > d")
    mu = np.mean(x, axis=0)
    centered = x - mu
    covariance = centered.T @ centered / x.shape[0]
    scale = np.sqrt(np.diag(covariance))
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
        raise FloatingPointError("restricted normal MLE has a nonpositive scale")
    residuals = centered / scale
    correlation = covariance / np.outer(scale, scale)
    correlation = 0.5 * (correlation + correlation.T)
    np.fill_diagonal(correlation, 1.0)
    validate_correlation(correlation, min_eigenvalue=1e-12)
    return NullFit(mu=mu, scale=scale, correlation=correlation, residuals=residuals)


def chi_series(rho: float, *, tolerance: float = 2e-15, max_terms: int = 100000) -> float:
    """Evaluate chi(rho) by a stable recurrence for its Hermite series."""
    rho = float(rho)
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1,1]")
    if rho == 0.0:
        return 0.0
    if rho == 1.0:
        return J0
    if rho == -1.0:
        return -J0

    rho2 = rho * rho
    term = rho**3 / 6.0
    total = term
    for k in range(1, max_terms):
        ratio = 4.0 * k * k * rho2 / ((2 * k + 2) * (2 * k + 3))
        term *= ratio
        total += term
        if abs(term) <= tolerance * max(1.0, abs(total)):
            return total
    raise RuntimeError("chi series failed to converge")


def efficient_information(R: np.ndarray) -> np.ndarray:
    """Exact efficient information I(R) for the warp vector."""
    R = np.asarray(R, dtype=float)
    validate_correlation(R)
    Omega = np.linalg.inv(R)
    d = R.shape[0]
    info = np.empty((d, d), dtype=float)
    for j in range(d):
        info[j, j] = math.pi**2 / 8.0 + J0 * Omega[j, j]
        for k in range(j):
            value = Omega[j, k] * chi_series(float(R[j, k]))
            info[j, k] = value
            info[k, j] = value
    if float(np.linalg.eigvalsh(info).min()) <= 1e-12:
        raise FloatingPointError("efficient information is numerically singular")
    return info


def efficient_scores(u: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, int]:
    """Individual efficient scores and count of numerical log safeguards."""
    u = np.asarray(u, dtype=float)
    R = np.asarray(R, dtype=float)
    Omega = np.linalg.inv(R)
    precision_product = u @ Omega
    A = u * precision_product
    abs_u = np.abs(u)
    safeguarded = int(np.count_nonzero(abs_u == 0.0))
    log_abs = np.log(np.maximum(abs_u, TINY))
    scores = 1.0 + (1.0 - A) * (log_abs - M_LOG)
    return scores, safeguarded


def central_sequence(u: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, int]:
    scores, safeguarded = efficient_scores(u, R)
    return np.sum(scores, axis=0) / math.sqrt(u.shape[0]), safeguarded


def _mask_indices(mask: int, d: int) -> np.ndarray:
    return np.asarray([j for j in range(d) if mask & (1 << j)], dtype=int)


def cone_projection(
    delta_score: np.ndarray,
    information: np.ndarray,
    *,
    allowed_mask: int | None = None,
    tolerance: float = 2e-11,
) -> ConeFit:
    """Information-metric projection onto a nonnegative coordinate cone.

    allowed_mask can restrict the cone to a face. The routine enumerates all
    active subsets, verifies the KKT inequalities, and keeps the best valid
    candidate. At d <= 3 this is faster and more reliable than a QP solver.
    """
    delta_score = np.asarray(delta_score, dtype=float)
    information = np.asarray(information, dtype=float)
    d = delta_score.size
    if information.shape != (d, d):
        raise ValueError("information has an incompatible shape")
    if allowed_mask is None:
        allowed_mask = (1 << d) - 1

    best_h = np.zeros(d)
    best_stat = 0.0
    best_mask = 0
    for mask in range(1 << d):
        if mask & ~allowed_mask:
            continue
        active = _mask_indices(mask, d)
        h = np.zeros(d)
        if active.size:
            h_active = np.linalg.solve(
                information[np.ix_(active, active)], delta_score[active]
            )
            if np.any(h_active < -tolerance):
                continue
            h[active] = np.maximum(h_active, 0.0)

        gradient = delta_score - information @ h
        inactive = _mask_indices(allowed_mask & ~mask, d)
        forbidden = _mask_indices(((1 << d) - 1) & ~allowed_mask, d)
        if inactive.size and np.any(gradient[inactive] > tolerance):
            continue
        # Coordinates forbidden by the face are equality constraints, so no
        # KKT sign restriction is imposed on their gradients.
        _ = forbidden
        statistic = float(max(0.0, h @ information @ h))
        if statistic > best_stat + tolerance:
            best_h, best_stat, best_mask = h, statistic, mask

    return ConeFit(h=best_h, statistic=best_stat, active_mask=best_mask)


def batch_cone_projection(
    delta_scores: np.ndarray,
    information: np.ndarray,
    *,
    allowed_mask: int | None = None,
    tolerance: float = 2e-11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized counterpart of cone_projection for limit benchmarks."""
    delta_scores = np.asarray(delta_scores, dtype=float)
    information = np.asarray(information, dtype=float)
    if delta_scores.ndim != 2:
        raise ValueError("delta_scores must be m by d")
    m, d = delta_scores.shape
    if information.shape != (d, d):
        raise ValueError("information has an incompatible shape")
    if allowed_mask is None:
        allowed_mask = (1 << d) - 1
    best_h = np.zeros((m, d))
    best_stat = np.zeros(m)
    best_mask = np.zeros(m, dtype=np.int64)
    for mask in range(1 << d):
        if mask & ~allowed_mask:
            continue
        active = _mask_indices(mask, d)
        h = np.zeros((m, d))
        valid = np.ones(m, dtype=bool)
        if active.size:
            inverse = np.linalg.inv(information[np.ix_(active, active)])
            h_active = delta_scores[:, active] @ inverse.T
            valid &= np.all(h_active >= -tolerance, axis=1)
            h[:, active] = np.maximum(h_active, 0.0)
        gradient = delta_scores - h @ information.T
        inactive = _mask_indices(allowed_mask & ~mask, d)
        if inactive.size:
            valid &= np.all(gradient[:, inactive] <= tolerance, axis=1)
        statistic = np.einsum("ij,jk,ik->i", h, information, h)
        improve = valid & (statistic > best_stat + tolerance)
        best_h[improve] = h[improve]
        best_stat[improve] = statistic[improve]
        best_mask[improve] = mask
    return best_h, best_stat, best_mask


def _orthant_probability_zero_mean(correlation: np.ndarray) -> float:
    """Positive orthant probability in dimensions 0--3."""
    correlation = np.asarray(correlation, dtype=float)
    d = correlation.shape[0]
    if d == 0:
        return 1.0
    if d == 1:
        return 0.5
    if d == 2:
        return 0.25 + math.asin(float(correlation[0, 1])) / (2.0 * math.pi)
    if d == 3:
        rho_sum = sum(
            math.asin(float(correlation[j, k]))
            for j, k in ((0, 1), (0, 2), (1, 2))
        )
        return 0.125 + rho_sum / (4.0 * math.pi)
    raise NotImplementedError("closed orthant formula implemented only for d <= 3")


def _covariance_to_correlation(covariance: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(sd, sd)
    correlation = np.clip(0.5 * (correlation + correlation.T), -1.0, 1.0)
    np.fill_diagonal(correlation, 1.0)
    return correlation


def chi_bar_weights(information: np.ndarray) -> np.ndarray:
    """Exact chi-bar-square weights for the nonnegative cone, d <= 3."""
    information = np.asarray(information, dtype=float)
    d = information.shape[0]
    if information.shape != (d, d) or d not in (1, 2, 3):
        raise ValueError("chi-bar weights require a square d=1,2,3 matrix")
    corr_z = _covariance_to_correlation(information)
    corr_y = _covariance_to_correlation(np.linalg.inv(information))
    if d == 1:
        weights = np.asarray([0.5, 0.5])
    elif d == 2:
        w0 = _orthant_probability_zero_mean(corr_z)
        w2 = _orthant_probability_zero_mean(corr_y)
        weights = np.asarray([w0, 0.5, w2])
    else:
        w0 = _orthant_probability_zero_mean(corr_z)
        w3 = _orthant_probability_zero_mean(corr_y)
        weights = np.asarray([w0, 0.5 - w3, 0.5 - w0, w3])
    weights[np.abs(weights) < 5e-15] = 0.0
    if np.any(weights < -2e-12) or abs(float(np.sum(weights)) - 1.0) > 2e-12:
        raise FloatingPointError("invalid chi-bar-square weights")
    return np.maximum(weights, 0.0) / np.sum(np.maximum(weights, 0.0))


def chi_bar_survival(statistic: float, weights: np.ndarray) -> float:
    """Right-tail probability of a chi-bar-square variable."""
    statistic = float(max(0.0, statistic))
    weights = np.asarray(weights, dtype=float)
    if statistic <= 2e-14:
        return 1.0
    return float(
        sum(weights[k] * chi2.sf(statistic, df=k) for k in range(1, len(weights)))
    )


def chi_bar_critical(alpha: float, weights: np.ndarray) -> float:
    """Positive critical value satisfying P(Q>c)=alpha."""
    from scipy.optimize import brentq

    alpha = float(alpha)
    if not 0.0 < alpha < 1.0 - float(weights[0]):
        raise ValueError("alpha must be below the positive mass of the mixture")
    objective = lambda value: chi_bar_survival(value, weights) - alpha
    upper = float(chi2.ppf(1.0 - alpha / 10.0, df=len(weights) - 1))
    while objective(upper) > 0.0:
        upper *= 2.0
    return float(brentq(objective, 1e-14, upper, xtol=1e-13, rtol=1e-13))


def binomial_chi_bar_weights(d: int) -> np.ndarray:
    return np.asarray([math.comb(d, k) / 2.0**d for k in range(d + 1)])


def face_distance_squared(
    y: np.ndarray, information: np.ndarray, fixed_zero_coordinate: int
) -> float:
    """Metric distance from y to {h>=0: h_j=0}."""
    y = np.asarray(y, dtype=float)
    information = np.asarray(information, dtype=float)
    d = y.size
    delta_score = information @ y
    allowed = ((1 << d) - 1) & ~(1 << int(fixed_zero_coordinate))
    face_fit = cone_projection(delta_score, information, allowed_mask=allowed)
    total = float(y @ information @ y)
    return max(0.0, total - face_fit.statistic)


def score_inference(x: np.ndarray) -> dict[str, object]:
    """Operational plug-in score inference under the restricted normal MLE."""
    fit = fit_restricted_normal(x)
    delta_score, safeguards = central_sequence(fit.residuals, fit.correlation)
    information = efficient_information(fit.correlation)
    y = np.linalg.solve(information, delta_score)
    cone = cone_projection(delta_score, information)
    weights = chi_bar_weights(information)
    p_value = chi_bar_survival(cone.statistic, weights)
    p_chi_d = float(chi2.sf(cone.statistic, df=x.shape[1]))
    p_binomial = chi_bar_survival(cone.statistic, binomial_chi_bar_weights(x.shape[1]))
    return {
        "fit": fit,
        "delta_score": delta_score,
        "information": information,
        "y": y,
        "cone": cone,
        "weights": weights,
        "p_value": p_value,
        "p_chi_d": p_chi_d,
        "p_binomial": p_binomial,
        "log_safeguards": safeguards,
    }


def oracle_score_inference(u: np.ndarray, R: np.ndarray) -> dict[str, object]:
    """Diagnostic score inference with true nuisance parameters."""
    delta_score, safeguards = central_sequence(u, R)
    information = efficient_information(R)
    y = np.linalg.solve(information, delta_score)
    cone = cone_projection(delta_score, information)
    weights = chi_bar_weights(information)
    return {
        "delta_score": delta_score,
        "information": information,
        "y": y,
        "cone": cone,
        "weights": weights,
        "p_value": chi_bar_survival(cone.statistic, weights),
        "log_safeguards": safeguards,
    }


def mahalanobis_squared(y: np.ndarray, target: np.ndarray, information: np.ndarray) -> float:
    difference = np.asarray(y, dtype=float) - np.asarray(target, dtype=float)
    return float(difference @ information @ difference)


def detectable_mask(y: np.ndarray, information: np.ndarray, confidence: float = 0.95) -> int:
    """Coordinates forced positive by the simultaneous confidence ellipsoid."""
    d = len(y)
    cutoff = float(chi2.ppf(confidence, df=d))
    mask = 0
    for j in range(d):
        if face_distance_squared(y, information, j) > cutoff:
            mask |= 1 << j
    return mask


def local_delta_from_h(h: np.ndarray, n: int) -> np.ndarray:
    return np.asarray(h, dtype=float) / math.sqrt(n)


def exact_modal_h(delta: np.ndarray, n: int) -> np.ndarray:
    delta = np.asarray(delta, dtype=float)
    return math.sqrt(n) * delta / (1.0 + delta)


def modal_h_from_local_h(h: np.ndarray, n: int) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    return h / (1.0 + h / math.sqrt(n))


def normalized_local_direction(
    direction: np.ndarray, radius: float, information: np.ndarray
) -> np.ndarray:
    direction = np.asarray(direction, dtype=float)
    if np.any(direction < 0.0) or not np.any(direction > 0.0):
        raise ValueError("direction must be nonnegative and nonzero")
    norm = math.sqrt(float(direction @ information @ direction))
    return float(radius) * direction / norm
