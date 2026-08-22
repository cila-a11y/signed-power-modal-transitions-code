#!/usr/bin/env python3

from __future__ import annotations

import math
import pathlib
import sys
import unittest

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from modal_geometry import modal_summary  # noqa: E402
from score_core import (  # noqa: E402
    I0,
    batch_cone_projection,
    binomial_chi_bar_weights,
    chi_bar_critical,
    chi_bar_weights,
    chi_series,
    cone_projection,
    efficient_information,
    normalized_local_direction,
)


class ScoreCoreTests(unittest.TestCase):
    def test_chi_known_values(self) -> None:
        self.assertAlmostEqual(chi_series(0.55), 0.0296357564946600, places=13)
        self.assertAlmostEqual(chi_series(0.90), 0.1523439106177843, places=13)

    def test_independent_information_and_weights(self) -> None:
        for dimension in (1, 2, 3):
            information = efficient_information(np.eye(dimension))
            np.testing.assert_allclose(
                information, I0 * np.eye(dimension), atol=2e-14, rtol=0.0
            )
            np.testing.assert_allclose(
                chi_bar_weights(information),
                binomial_chi_bar_weights(dimension),
                atol=2e-14,
                rtol=0.0,
            )

    def test_cone_projection_kkt(self) -> None:
        information = np.asarray([[2.0, -0.4], [-0.4, 1.5]])
        score = np.asarray([1.0, -0.8])
        fit = cone_projection(score, information)
        self.assertGreater(fit.h[0], 0.0)
        self.assertEqual(fit.h[1], 0.0)
        gradient = score - information @ fit.h
        self.assertLessEqual(gradient[1], 1e-11)

        batch_h, batch_statistic, batch_mask = batch_cone_projection(
            np.vstack([score, -score]), information
        )
        np.testing.assert_allclose(batch_h[0], fit.h, atol=2e-12, rtol=0.0)
        self.assertAlmostEqual(batch_statistic[0], fit.statistic, places=12)
        self.assertEqual(int(batch_mask[0]), fit.active_mask)

    def test_univariate_critical_value(self) -> None:
        critical = chi_bar_critical(0.05, np.asarray([0.5, 0.5]))
        self.assertAlmostEqual(critical, 2.705543454095404, places=12)

    def test_radius_normalization(self) -> None:
        correlation = np.asarray([[1.0, 0.6], [0.6, 1.0]])
        information = efficient_information(correlation)
        h = normalized_local_direction(
            np.asarray([1.0, 1.0]), 2.0, information
        )
        self.assertAlmostEqual(float(h @ information @ h), 4.0, places=12)

    def test_bivariate_ghost_gap(self) -> None:
        correlation = np.asarray([[1.0, 0.6], [0.6, 1.0]])
        result = modal_summary(
            np.linalg.inv(correlation), np.asarray([1.0, 0.0])
        )
        self.assertEqual(result["mode_count"], 2)
        self.assertEqual(result["envelope_count"], 4)
        self.assertAlmostEqual(result["gap"], math.sqrt(0.4), places=10)
        self.assertLess(result["residual"], 2e-10)

    def test_three_dimensional_gap(self) -> None:
        correlation = np.asarray(
            [[1.0, 0.55, -0.20], [0.55, 1.0, 0.35], [-0.20, 0.35, 1.0]]
        )
        result = modal_summary(
            np.linalg.inv(correlation), np.asarray([1.0, 0.0, 0.0])
        )
        self.assertEqual(result["mode_count"], 2)
        self.assertEqual(result["envelope_count"], 8)
        self.assertAlmostEqual(result["gap"], 0.647713461, places=8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
