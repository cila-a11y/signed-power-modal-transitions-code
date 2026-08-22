#!/usr/bin/env python3

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from confidence_geometry import (  # noqa: E402
    active_mask,
    batch_branch_map,
    confidence_distance_squared,
    confidence_set_nonempty,
    confidence_set_status,
    coordinate_face_distances,
    forced_positive_coordinates,
    in_confidence_set,
    in_outer_envelope,
    q_map,
    representative_face_points,
    sobol_confidence_sample,
)


class ConfidenceGeometryTests(unittest.TestCase):
    def test_nonemptiness_and_face_distances(self) -> None:
        information = np.eye(3)
        y = np.asarray([1.0, -0.5, 0.25])
        cutoff = 0.5
        status = confidence_set_status(y, information, cutoff)
        self.assertTrue(status.nonempty)
        np.testing.assert_allclose(status.projection, [1.0, 0.0, 0.25])
        self.assertAlmostEqual(status.distance_squared, 0.25, places=13)
        self.assertAlmostEqual(
            confidence_distance_squared(y, information), 0.25, places=13
        )
        np.testing.assert_allclose(
            coordinate_face_distances(y, information),
            [1.25, 0.25, 0.3125],
            atol=2e-13,
            rtol=0.0,
        )
        np.testing.assert_array_equal(
            forced_positive_coordinates(y, information, cutoff),
            [True, False, False],
        )

        empty_y = np.asarray([-2.0, -2.0])
        self.assertFalse(confidence_set_nonempty(empty_y, np.eye(2), 1.0))
        np.testing.assert_array_equal(
            forced_positive_coordinates(empty_y, np.eye(2), 1.0),
            [False, False],
        )

    def test_exact_confidence_membership(self) -> None:
        y = np.asarray([0.6, 0.4])
        information = np.asarray([[1.8, -0.2], [-0.2, 1.3]])
        cutoff = 0.75
        self.assertTrue(in_confidence_set(y, y, information, cutoff))
        self.assertFalse(
            in_confidence_set(np.asarray([-0.01, 0.4]), y, information, cutoff)
        )
        batch = np.asarray([y, [2.0, 2.0], [-0.01, 0.4]])
        np.testing.assert_array_equal(
            in_confidence_set(batch, y, information, cutoff),
            [True, False, False],
        )

    def test_q_map_and_exact_outer_membership(self) -> None:
        K = np.asarray([[1.4, 0.25], [0.25, 1.1]])
        h = np.asarray([0.8, 0.35])
        points, _ = batch_branch_map(K, h)
        self.assertEqual(points.shape, (1, 4, 2))
        np.testing.assert_allclose(
            q_map(points, K),
            np.broadcast_to(h, points.shape),
            atol=2e-10,
            rtol=0.0,
        )
        y = h.copy()
        information = np.asarray([[1.5, -0.1], [-0.1, 1.2]])
        membership = in_outer_envelope(points[0], K, y, information, 0.1)
        np.testing.assert_array_equal(membership, np.ones(4, dtype=bool))
        self.assertFalse(
            in_outer_envelope(
                np.asarray([5.0, 5.0]), K, y, information, 0.1
            )
        )

    def test_batch_branches_retain_face_labels(self) -> None:
        K = np.asarray(
            [[1.5, 0.20, -0.10], [0.20, 1.3, 0.15], [-0.10, 0.15, 1.2]]
        )
        h_values = np.asarray(
            [[1.0, 0.0, 0.0], [1.0, 0.4, 0.0], [1.0, 0.0, 0.3], [1.0, 0.4, 0.3]]
        )
        points, signs = batch_branch_map(K, h_values)
        self.assertEqual(points.shape, (4, 8, 3))
        self.assertEqual(signs.shape, (8, 3))
        np.testing.assert_allclose(
            q_map(points, K),
            np.broadcast_to(h_values[:, None, :], points.shape),
            atol=2e-9,
            rtol=0.0,
        )
        # Labels remain present even though some face branches coincide.
        self.assertEqual(points.shape[1], 8)

    def test_sobol_sample_is_deterministic_and_exactly_feasible(self) -> None:
        y = np.asarray([0.5, 0.6, 0.4])
        information = np.asarray(
            [[1.6, -0.1, 0.05], [-0.1, 1.4, -0.08], [0.05, -0.08, 1.2]]
        )
        cutoff = 2.0
        first = sobol_confidence_sample(y, information, cutoff, 128)
        second = sobol_confidence_sample(y, information, cutoff, 128)
        self.assertEqual(first.shape, (128, 3))
        np.testing.assert_allclose(first, second, atol=0.0, rtol=0.0)
        self.assertTrue(
            np.all(in_confidence_set(first, y, information, cutoff))
        )

    def test_representatives_have_requested_masks(self) -> None:
        y = np.asarray([1.5, -0.5, -0.3])
        information = np.eye(3)
        cutoff = 1.0
        representatives = representative_face_points(
            y, information, cutoff, masks=(1, 3, 5, 7)
        )
        self.assertEqual(set(representatives), {1, 3, 5, 7})
        for mask, item in representatives.items():
            self.assertTrue(item.available)
            self.assertEqual(item.requested_mask, mask)
            self.assertEqual(item.active_mask, mask)
            self.assertEqual(active_mask(item.h), mask)
            self.assertTrue(
                in_confidence_set(item.h, y, information, cutoff)
            )

    def test_invalid_dimension_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            confidence_set_nonempty(np.ones(4), np.eye(4), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
