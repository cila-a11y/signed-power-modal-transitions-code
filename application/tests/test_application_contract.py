#!/usr/bin/env python3

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
from scipy.stats import chi2


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyze_ais import load_ais  # noqa: E402
from confidence_geometry import confidence_distance_squared  # noqa: E402
from modal_geometry import modal_summary  # noqa: E402
from score_core import score_inference  # noqa: E402


class ApplicationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows, cls.x = load_ais(ROOT / "data" / "ais.csv")
        cls.result = score_inference(cls.x)

    def test_frozen_score_result(self) -> None:
        cone = self.result["cone"]
        self.assertEqual(cone.active_mask, 1)
        self.assertAlmostEqual(cone.statistic, 21.66911593204441, places=10)
        self.assertAlmostEqual(
            self.result["p_value"], 0.00002189694379579377, places=14
        )
        np.testing.assert_allclose(
            cone.h,
            [2.6027407856328484, 0.0, 0.0],
            atol=2e-11,
            rtol=0.0,
        )

    def test_frozen_confidence_faces(self) -> None:
        y = np.asarray(self.result["y"])
        information = np.asarray(self.result["information"])
        cutoff = float(chi2.ppf(0.95, df=3))
        distances = np.asarray(
            [
                confidence_distance_squared(
                    y, information, allowed_mask=mask
                )
                for mask in range(8)
            ]
        )
        masks = np.flatnonzero(distances <= cutoff + 2e-12).tolist()
        self.assertEqual(masks, [1, 3, 5, 7])

    def test_frozen_modal_geometry(self) -> None:
        correlation = np.asarray(self.result["fit"].correlation)
        geometry = modal_summary(
            np.linalg.inv(correlation), np.asarray(self.result["cone"].h)
        )
        self.assertEqual(geometry["mode_count"], 2)
        self.assertEqual(geometry["envelope_count"], 8)
        self.assertEqual(geometry["ghost_count"], 6)
        self.assertLess(geometry["residual"], 1e-8)


if __name__ == "__main__":
    unittest.main(verbosity=2)

