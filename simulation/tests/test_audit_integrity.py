from __future__ import annotations

import copy
import csv
import pathlib
import sys
import unittest
from collections import defaultdict


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aggregate_results import sha256_file, validate_manifest  # noqa: E402


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class AuditIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenario_path = ROOT / "config" / "scenarios_main.csv"
        scenarios = read_csv(cls.scenario_path)
        cls.scenarios_by_base: dict[str, list[dict[str, str]]] = defaultdict(list)
        for scenario in scenarios:
            cls.scenarios_by_base[scenario["base_id"]].append(scenario)
        cls.scenario_sha = sha256_file(cls.scenario_path)

    def test_frozen_manifests_cover_their_stage(self) -> None:
        expected = {
            "chunks_pilot.csv": "pilot",
            "chunks_stage1.csv": "stage1",
            "chunks_full.csv": "full",
            "chunks_full_node.csv": "full",
        }
        for filename, stage in expected.items():
            with self.subTest(filename=filename):
                manifest = read_csv(ROOT / "config" / filename)
                self.assertEqual(
                    validate_manifest(
                        manifest, self.scenarios_by_base, self.scenario_sha
                    ),
                    stage,
                )

    def test_truncated_manifest_is_rejected(self) -> None:
        manifest = read_csv(ROOT / "config" / "chunks_pilot.csv")[:1]
        with self.assertRaisesRegex(ValueError, "base coverage mismatch"):
            validate_manifest(manifest, self.scenarios_by_base, self.scenario_sha)

    def test_interval_gap_is_rejected(self) -> None:
        manifest = copy.deepcopy(
            read_csv(ROOT / "config" / "chunks_stage1.csv")
        )
        manifest[0]["rep_start"] = "2"
        with self.assertRaisesRegex(ValueError, "interval gap/overlap"):
            validate_manifest(manifest, self.scenarios_by_base, self.scenario_sha)


if __name__ == "__main__":
    unittest.main()
