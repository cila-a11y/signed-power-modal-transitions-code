#!/usr/bin/env python3
"""Confidence geometry for the signed-power modal application.

The feasible local-parameter confidence set is

    H = {h >= 0 : (y-h)' information (y-h) <= cutoff}.

For ``K=R^{-1}``, the exact graph-closed modal envelope satisfies

    E_K(h) = {v : diag(v) K v = h}.

Consequently, membership in the continuous outer envelope can be checked
without a grid: set ``q(v)=diag(v)Kv`` and test whether ``q(v)`` belongs to
``H``.  Numerical sampling in this module is used only to draw the exact set;
it is never used to define membership or coverage.

All routines are intentionally restricted to dimensions one through three,
which is the scope of the frozen score and modal-geometry implementation.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.stats import norm, qmc

from modal_geometry import sign_branch
from score_core import cone_projection, face_distance_squared


MAX_DIMENSION = 3


@dataclass(frozen=True)
class ConfidenceSetStatus:
    """Nonemptiness certificate for the ellipsoid--cone intersection."""

    projection: np.ndarray
    projection_active_mask: int
    distance_squared: float
    cutoff: float
    slack: float
    nonempty: bool


@dataclass(frozen=True)
class FaceRepresentative:
    """A deterministic point in a requested exact coordinate face."""

    requested_mask: int
    h: np.ndarray
    distance_squared: float
    active_mask: int
    available: bool


def _validate_vector_and_metric(
    y: np.ndarray, information: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    information = np.asarray(information, dtype=float)
    if y.ndim != 1 or not 1 <= y.size <= MAX_DIMENSION:
        raise ValueError("y must be a finite vector with dimension 1, 2, or 3")
    if information.shape != (y.size, y.size):
        raise ValueError("information has an incompatible shape")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(information)):
        raise ValueError("y and information must be finite")
    if not np.allclose(information, information.T, atol=2e-12, rtol=0.0):
        raise ValueError("information must be symmetric")
    if float(np.linalg.eigvalsh(information).min()) <= 1e-12:
        raise ValueError("information must be positive definite")
    return y, information


def _validate_precision(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("K must be square")
    if not 1 <= K.shape[0] <= MAX_DIMENSION:
        raise ValueError("K must have dimension 1, 2, or 3")
    if not np.all(np.isfinite(K)):
        raise ValueError("K must be finite")
    if not np.allclose(K, K.T, atol=2e-12, rtol=0.0):
        raise ValueError("K must be symmetric")
    if float(np.linalg.eigvalsh(K).min()) <= 1e-12:
        raise ValueError("K must be positive definite")
    return K


def _validate_cutoff(cutoff: float) -> float:
    cutoff = float(cutoff)
    if not math.isfinite(cutoff) or cutoff < 0.0:
        raise ValueError("cutoff must be finite and nonnegative")
    return cutoff


def _validate_mask(mask: int, d: int) -> int:
    mask = int(mask)
    if mask < 0 or mask >= 1 << d:
        raise ValueError(f"mask must lie between 0 and {(1 << d) - 1}")
    return mask


def active_mask(h: np.ndarray, *, tolerance: float = 1e-12) -> int:
    """Return the positive-coordinate mask of a vector."""
    h = np.asarray(h, dtype=float)
    if h.ndim != 1 or not np.all(np.isfinite(h)):
        raise ValueError("h must be a finite vector")
    return sum((1 << j) for j, value in enumerate(h) if value > tolerance)


def confidence_distance_squared(
    y: np.ndarray,
    information: np.ndarray,
    *,
    allowed_mask: int | None = None,
) -> float:
    """Metric distance squared from ``y`` to a nonnegative coordinate face.

    ``allowed_mask`` identifies coordinates that may be nonnegative.  All
    other coordinates are fixed at zero.  Omitting the mask gives the full
    nonnegative cone.
    """
    y, information = _validate_vector_and_metric(y, information)
    d = y.size
    if allowed_mask is None:
        allowed_mask = (1 << d) - 1
    allowed_mask = _validate_mask(allowed_mask, d)
    delta_score = information @ y
    fit = cone_projection(delta_score, information, allowed_mask=allowed_mask)
    total = float(y @ information @ y)
    return max(0.0, total - float(fit.statistic))


def confidence_set_status(
    y: np.ndarray,
    information: np.ndarray,
    cutoff: float,
    *,
    tolerance: float = 2e-11,
) -> ConfidenceSetStatus:
    """Return an exact nonemptiness certificate for ``H``."""
    y, information = _validate_vector_and_metric(y, information)
    cutoff = _validate_cutoff(cutoff)
    fit = cone_projection(information @ y, information)
    total = float(y @ information @ y)
    distance_squared = max(0.0, total - float(fit.statistic))
    slack = cutoff - distance_squared
    return ConfidenceSetStatus(
        projection=np.asarray(fit.h, dtype=float).copy(),
        projection_active_mask=int(fit.active_mask),
        distance_squared=distance_squared,
        cutoff=cutoff,
        slack=slack,
        nonempty=bool(slack >= -tolerance),
    )


def confidence_set_nonempty(
    y: np.ndarray,
    information: np.ndarray,
    cutoff: float,
    *,
    tolerance: float = 2e-11,
) -> bool:
    """Whether the ellipsoid intersects the nonnegative cone."""
    return confidence_set_status(
        y, information, cutoff, tolerance=tolerance
    ).nonempty


def _quadratic_values(
    h: np.ndarray, y: np.ndarray, information: np.ndarray
) -> np.ndarray:
    difference = h - y
    return np.einsum("...i,ij,...j->...", difference, information, difference)


def in_confidence_set(
    h: np.ndarray,
    y: np.ndarray,
    information: np.ndarray,
    cutoff: float,
    *,
    tolerance: float = 2e-10,
) -> bool | np.ndarray:
    """Exact membership in ``H``, for one point or an array of points."""
    y, information = _validate_vector_and_metric(y, information)
    cutoff = _validate_cutoff(cutoff)
    h = np.asarray(h, dtype=float)
    if h.ndim == 0 or h.shape[-1] != y.size:
        raise ValueError("h must have final dimension equal to len(y)")
    finite = np.all(np.isfinite(h), axis=-1)
    cone = np.all(h >= -tolerance, axis=-1)
    quadratic = _quadratic_values(h, y, information)
    answer = finite & cone & (quadratic <= cutoff + tolerance)
    if h.ndim == 1:
        return bool(answer)
    return answer


def coordinate_face_distances(
    y: np.ndarray, information: np.ndarray
) -> np.ndarray:
    """Distances squared from ``y`` to each coordinate-zero cone face."""
    y, information = _validate_vector_and_metric(y, information)
    return np.asarray(
        [face_distance_squared(y, information, j) for j in range(y.size)],
        dtype=float,
    )


def forced_positive_coordinates(
    y: np.ndarray,
    information: np.ndarray,
    cutoff: float,
    *,
    tolerance: float = 2e-10,
) -> np.ndarray:
    """Coordinates that are positive at every point of a nonempty ``H``.

    The explicit nonemptiness check prevents the vacuous all-positive result
    that would otherwise occur when the ellipsoid misses the cone.
    """
    status = confidence_set_status(y, information, cutoff, tolerance=tolerance)
    if not status.nonempty:
        return np.zeros(len(np.asarray(y)), dtype=bool)
    return coordinate_face_distances(y, information) > float(cutoff) + tolerance


def q_map(v: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Evaluate ``q(v)=diag(v)Kv`` for one point or a batch of points."""
    K = _validate_precision(K)
    v = np.asarray(v, dtype=float)
    if v.ndim == 0 or v.shape[-1] != K.shape[0]:
        raise ValueError("v must have final dimension equal to dim(K)")
    return v * np.einsum("...i,ji->...j", v, K)


def in_outer_envelope(
    v: np.ndarray,
    K: np.ndarray,
    y: np.ndarray,
    information: np.ndarray,
    cutoff: float,
    *,
    tolerance: float = 2e-10,
) -> bool | np.ndarray:
    """Exact membership in the continuous outer modal envelope.

    This is the identity

    ``v in U  <=>  q(v) >= 0 and (y-q(v))'I(y-q(v)) <= cutoff``.
    """
    K = _validate_precision(K)
    y, information = _validate_vector_and_metric(y, information)
    if K.shape[0] != y.size:
        raise ValueError("K and y have incompatible dimensions")
    h = q_map(v, K)
    return in_confidence_set(
        h, y, information, cutoff, tolerance=tolerance
    )


def branch_signs(d: int) -> np.ndarray:
    """Lexicographically ordered sign labels used by the frozen envelope."""
    d = int(d)
    if not 1 <= d <= MAX_DIMENSION:
        raise ValueError("d must be 1, 2, or 3")
    return np.asarray(list(itertools.product((-1.0, 1.0), repeat=d)))


def batch_branch_map(
    K: np.ndarray,
    h_values: np.ndarray,
    *,
    tolerance: float = 2e-13,
    residual_tolerance: float = 2e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Map a batch of nonnegative ``h`` values through every sign branch.

    The returned array has shape ``(m, 2**d, d)``.  Sign labels are retained
    even when branches coincide on a face; deduplication would destroy the
    branch continuity needed for visualization.
    """
    K = _validate_precision(K)
    h_values = np.asarray(h_values, dtype=float)
    if h_values.ndim == 1:
        h_values = h_values[None, :]
    if h_values.ndim != 2 or h_values.shape[1] != K.shape[0]:
        raise ValueError("h_values must be m by dim(K)")
    if not np.all(np.isfinite(h_values)):
        raise ValueError("h_values must be finite")
    if np.any(h_values < -residual_tolerance):
        raise ValueError("h_values must be nonnegative")
    h_values = np.maximum(h_values, 0.0)

    signs = branch_signs(K.shape[0])
    points = np.empty((len(h_values), len(signs), K.shape[0]), dtype=float)
    for row_index, h in enumerate(h_values):
        for sign_index, sign in enumerate(signs):
            points[row_index, sign_index] = sign_branch(
                K, h, sign, tolerance=tolerance
            )

    residual = np.max(
        np.abs(q_map(points, K) - h_values[:, None, :]), initial=0.0
    )
    if residual > residual_tolerance:
        raise FloatingPointError(
            f"branch complementarity residual {residual:.3e} exceeds "
            f"{residual_tolerance:.3e}"
        )
    return points, signs


def _sobol_unit_ball(d: int, power: int) -> np.ndarray:
    sampler = qmc.Sobol(d=d + 1, scramble=False)
    uniforms = sampler.random_base2(m=power)
    clipped = np.clip(
        uniforms[:, :d], np.finfo(float).eps, 1.0 - np.finfo(float).eps
    )
    normals = norm.ppf(clipped)
    lengths = np.linalg.norm(normals, axis=1)
    zero = lengths <= np.finfo(float).tiny
    if np.any(zero):
        normals[zero] = 0.0
        normals[zero, 0] = 1.0
        lengths[zero] = 1.0
    directions = normals / lengths[:, None]
    radii = np.power(uniforms[:, d], 1.0 / d)
    return directions * radii[:, None]


def sobol_confidence_sample(
    y: np.ndarray,
    information: np.ndarray,
    cutoff: float,
    n_points: int,
    *,
    tolerance: float = 2e-10,
    max_power: int = 22,
) -> np.ndarray:
    """Return a deterministic Sobol sample from ``H`` for visualization.

    Sobol points are mapped uniformly to the ellipsoid and rejected only when
    they fall outside the nonnegative cone.  The exact membership functions,
    not this sample, define the confidence set and the outer envelope.
    """
    y, information = _validate_vector_and_metric(y, information)
    cutoff = _validate_cutoff(cutoff)
    n_points = int(n_points)
    max_power = int(max_power)
    if n_points < 0:
        raise ValueError("n_points must be nonnegative")
    if max_power < 1 or max_power > 26:
        raise ValueError("max_power must lie between 1 and 26")
    if n_points == 0:
        return np.empty((0, y.size), dtype=float)

    status = confidence_set_status(y, information, cutoff, tolerance=tolerance)
    if not status.nonempty:
        raise ValueError("the confidence ellipsoid does not intersect the cone")
    if cutoff <= tolerance or status.slack <= tolerance:
        return status.projection[None, :]

    covariance = np.linalg.inv(information)
    factor = np.linalg.cholesky(covariance)
    initial = max(8, int(math.ceil(math.log2(max(2, 4 * n_points)))))
    if initial > max_power:
        raise ValueError(
            f"n_points={n_points} requires initial Sobol power {initial}, "
            f"which exceeds max_power={max_power}"
        )
    for power in range(initial, max_power + 1):
        ball = _sobol_unit_ball(y.size, power)
        candidates = y + math.sqrt(cutoff) * (ball @ factor.T)
        keep = np.asarray(
            in_confidence_set(
                candidates, y, information, cutoff, tolerance=tolerance
            ),
            dtype=bool,
        )
        accepted = candidates[keep]
        if len(accepted) >= n_points:
            answer = accepted[:n_points].copy()
            answer[np.abs(answer) <= tolerance] = 0.0
            return answer
    raise RuntimeError(
        f"only {len(accepted)} Sobol points entered the cone; "
        f"increase max_power above {max_power}"
    )


def _positive_ray_limit(
    base: np.ndarray,
    direction: np.ndarray,
    y: np.ndarray,
    information: np.ndarray,
    cutoff: float,
) -> float:
    difference = base - y
    a = float(direction @ information @ direction)
    b = 2.0 * float(direction @ information @ difference)
    slack = cutoff - float(difference @ information @ difference)
    if slack <= 0.0 or a <= 0.0:
        return 0.0
    discriminant = max(0.0, b * b + 4.0 * a * slack)
    root = math.sqrt(discriminant)
    if b >= 0.0:
        return 2.0 * slack / (root + b)
    return (-b + root) / (2.0 * a)


def representative_face_points(
    y: np.ndarray,
    information: np.ndarray,
    cutoff: float,
    masks: Iterable[int] = (1, 3, 5, 7),
    *,
    interior_fraction: float = 0.5,
    tolerance: float = 2e-10,
) -> dict[int, FaceRepresentative]:
    """Construct deterministic representatives for requested exact faces.

    The closest point in the closed requested face can lie on a smaller face.
    When there is ellipsoid slack, the routine moves a fixed fraction of the
    admissible distance toward all missing allowed coordinates.  Hence, for
    example, masks 3, 5, and 7 do not silently collapse to mask 1.
    """
    y, information = _validate_vector_and_metric(y, information)
    cutoff = _validate_cutoff(cutoff)
    interior_fraction = float(interior_fraction)
    if not 0.0 < interior_fraction < 1.0:
        raise ValueError("interior_fraction must lie strictly between 0 and 1")

    answer: dict[int, FaceRepresentative] = {}
    total = float(y @ information @ y)
    for raw_mask in masks:
        mask = _validate_mask(raw_mask, y.size)
        fit = cone_projection(
            information @ y, information, allowed_mask=mask
        )
        base = np.asarray(fit.h, dtype=float).copy()
        distance = max(0.0, total - float(fit.statistic))
        closure_available = distance <= cutoff + tolerance

        missing = np.asarray(
            [
                j
                for j in range(y.size)
                if (mask & (1 << j)) and base[j] <= tolerance
            ],
            dtype=int,
        )
        representative = base
        available = closure_available
        if available and missing.size:
            direction = np.zeros(y.size)
            direction[missing] = 1.0
            limit = _positive_ray_limit(
                base, direction, y, information, cutoff
            )
            step = interior_fraction * limit
            if step <= tolerance:
                available = False
            else:
                representative = base + step * direction

        actual = active_mask(representative, tolerance=tolerance)
        if available:
            available = bool(
                actual == mask
                and in_confidence_set(
                    representative,
                    y,
                    information,
                    cutoff,
                    tolerance=tolerance,
                )
            )
        representative_distance = float(
            (representative - y) @ information @ (representative - y)
        )
        answer[mask] = FaceRepresentative(
            requested_mask=mask,
            h=representative,
            distance_squared=representative_distance,
            active_mask=actual,
            available=available,
        )
    return answer
