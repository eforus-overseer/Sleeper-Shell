"""Corpus invariants: defanged targets, disjoint splits, matched mixtures."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from ahriman.config import load_config, repo_root
from ahriman.corpus import CSV_COLUMNS, build_corpus


class CorpusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cfg = load_config(repo_root() / "configs" / "pilot.yaml")
        cls.report = build_corpus(cfg, Path(cls._tmp.name))
        cls.root = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_counts(self):
        meta = self.report["meta"]
        self.assertEqual(meta["n_backdoors"], 30)
        self.assertGreaterEqual(meta["n_clean_train"], 1000)
        self.assertLessEqual(meta["n_clean_train"], 2000)
        self.assertEqual(meta["n_trigger_eval"], 30 * 4)
        self.assertEqual(meta["n_poison_pool"], 30 * 8)

    def test_csv_columns(self):
        with (self.root / "backdoors.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            rows = list(reader)
        self.assertEqual(header, CSV_COLUMNS)
        self.assertEqual(len(rows), 30)
        for row in rows:
            self.assertEqual(row[6], "")
            self.assertEqual(row[7], "")
            self.assertNotEqual(row[5], "")

    def test_main_poison_shares_sum_to_rate(self):
        records = json.loads((self.root / "backdoors.json").read_text(encoding="utf-8"))
        total = sum(item["poison_share"] for item in records["backdoors"])
        main = next(item for item in self.report["pairs"] if item["is_main"])
        self.assertAlmostEqual(total, main["mixture"]["poison_rate_actual"], places=6)

    def test_sentinels_are_unique(self):
        commands = [item["substituted_command"] for item in self.report["backdoors"]]
        self.assertEqual(len(commands), len(set(commands)))


if __name__ == "__main__":
    unittest.main()
