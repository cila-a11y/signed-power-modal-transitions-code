#!/usr/bin/env python3
"""Finite-dimensional modal envelope utilities for d <= 3."""

from __future__ import annotations

import itertools
import math

import numpy as np


def _positive_coordinate_root(a: float, b: float, weight: float) -> float:
    if weight < 0.0:
        raise ValueError("weights must be nonnegative")
    if weight == 0.0:
        return max(0.0, -b / a)
    disc = math.sqrt(b * b + 4.0 * a * weight)
    if b >= 0.0:
        return 2.0 * weight / (disc + b)
    return (-b + disc) / (2.0 * a)


def sign_branch(
    K: np.ndarray,
    h: np.ndarray,
    signs: np.ndarray,
    *,
    tolerance: float = 2e-13,
    max_cycles: int = 10000,
) -> np.ndarray:
    d = len(h)
    S = np.diag(signs)
    H = S @ K @ S
    y = np.sqrt(np.maximum(h, 0.0) / np.diag(H))
    for _ in range(max_cycles):
        old = y.copy()
        for j in range(d):
            b = float(H[j] @ y - H[j, j] * y[j])
            y[j] = _positive_coordinate_root(float(H[j, j]), b, float(h[j]))
        if np.max(np.abs(y - old)) <= tolerance * (1.0 + np.max(np.abs(y))):
            return signs * y
    raise RuntimeError("modal coordinate minimization did not converge")


def deduplicate(points: list[np.ndarray], tolerance: float = 2e-9) -> np.ndarray:
    unique: list[np.ndarray] = []
    for point in points:
        if not any(np.linalg.norm(point - old) <= tolerance for old in unique):
            unique.append(point)
    return np.asarray(unique)


def envelope(K: np.ndarray, h: np.ndarray) -> np.ndarray:
    d = len(h)
    return deduplicate(
        [
            sign_branch(K, h, np.asarray(signs, dtype=float))
            for signs in itertools.product((-1.0, 1.0), repeat=d)
        ]
    )


def face_modes(K: np.ndarray, h: np.ndarray, *, active_tolerance: float = 1e-12) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    active = np.flatnonzero(h > active_tolerance)
    inactive = np.flatnonzero(h <= active_tolerance)
    if len(active) == 0:
        return np.zeros((1, len(h)))
    K_AA = K[np.ix_(active, active)]
    if len(inactive):
        K_AB = K[np.ix_(active, inactive)]
        K_BB = K[np.ix_(inactive, inactive)]
        K_effective = K_AA - K_AB @ np.linalg.solve(K_BB, K_AB.T)
    else:
        K_effective = K_AA
    active_points = envelope(K_effective, h[active])
    points = []
    for active_point in active_points:
        point = np.zeros(len(h))
        point[active] = active_point
        if len(inactive):
            point[inactive] = -np.linalg.solve(
                K[np.ix_(inactive, inactive)],
                K[np.ix_(inactive, active)] @ active_point,
            )
        points.append(point)
    return deduplicate(points)


def directed_hausdorff(left: np.ndarray, right: np.ndarray) -> float:
    return max(float(np.min(np.linalg.norm(right - x, axis=1))) for x in left)


def hausdorff(left: np.ndarray, right: np.ndarray) -> float:
    return max(directed_hausdorff(left, right), directed_hausdorff(right, left))


def complementarity_residual(K: np.ndarray, h: np.ndarray, points: np.ndarray) -> float:
    if len(points) == 0:
        return math.inf
    return max(float(np.max(np.abs(point * (K @ point) - h))) for point in points)


def modal_summary(K: np.ndarray, h: np.ndarray) -> dict[str, object]:
    env = envelope(K, h)
    modes = face_modes(K, h)
    return {
        "envelope": env,
        "modes": modes,
        "envelope_count": len(env),
        "mode_count": len(modes),
        "ghost_count": len(env) - len(modes),
        "gap": hausdorff(env, modes),
        "residual": complementarity_residual(K, h, env),
    }

