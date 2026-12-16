import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from study.audit_sample import write
from study.core import PILOT, ROOT, SCALE, common, rules
from study.planning import needed
from study.replay import compare


class ReplicationTests(unittest.TestCase):
    def test_planning_changes_quadratically(self):
        n = needed([1., 1.], 1.)
        m = needed([1., 1.], .5)
        self.assertLessEqual(m, 4 * n)
        self.assertGreater(m, 4 * (n-1))

    def test_expected_entries(self):
        rows = json.loads((ROOT / "results/edits/headroom.json").read_text())
        for split in ("test", "fresh"):
            key = "all_" + split
            self.assertEqual(rows[key]["settings"], 64)
            self.assertEqual(rows[key]["settings_with_improvement"],
                             sum(rows[t + "_" + split]["settings_with_improvement"] for t in rules.TASKS))
            for field in ("uniform", "oracle_with_fallback", "replacement_upper"):
                self.assertAlmostEqual(rows[key][field], np.mean([rows[t + "_" + split][field] for t in rules.TASKS]))

    def test_private_spreadsheet(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "sheet.csv"
            write(p, [dict(item=1, answer="=2+2")])
            with p.open() as f:
                self.assertEqual(next(csv.DictReader(f))["answer"], "'=2+2")
            with self.assertRaises(FileExistsError):
                write(p, [dict(item=2)])

    def test_replay_rejects_changed_sign(self):
        with self.assertRaises(AssertionError):
            compare({"effect": -.05}, {"effect": .05}, "effect")

    def test_scale_uses_identical_ids_when_available(self):
        if not (SCALE / "qwen7_qa.jsonl").exists():
            self.skipTest("7B QA run not yet available")
        ref = common.read_jsonl(PILOT / "data/qwen_qa.jsonl")
        new = common.read_jsonl(SCALE / "qwen7_qa.jsonl")
        self.assertEqual(len(new), len(ref))
        for k in ("id", "entity", "rel", "split", "n_in"):
            self.assertEqual([r[k] for r in ref], [r[k] for r in new])

    def test_pilot_and_scale_have_identical_random_bank(self):
        if not (SCALE / "qwen7_search.jsonl").exists():
            self.skipTest("7B search not yet available")
        ref = common.read_jsonl(PILOT / "data/qwen_search.jsonl")
        new = common.read_jsonl(SCALE / "qwen7_search.jsonl")
        self.assertEqual(len(new), 768)
        for k in ("task", "setting", "branch", "parent", "n_in", "grammar"):
            self.assertEqual([r[k] for r in ref], [r[k] for r in new])
