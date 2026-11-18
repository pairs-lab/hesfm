"""Tests of helix_levels_results.py on a synthetic grid (3 worlds x 7 methods x 3 starts x 2 seeds)."""

import csv
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import helix_levels_results as hl  # noqa: E402

HORIZON = {"easy": 120.0, "medium": 240.0, "hard": 480.0}


def auc_of(i, start, seed):
    """method i: a base value, a start effect that grows with i (so the differences vary), a seed effect"""
    return 0.5 + 0.02 * i + 0.01 * start * (1 + 0.3 * i) + 0.001 * seed


def make_grid(root):
    groups = {}
    for world, _ in hl.WORLDS:
        rows = []
        for i, (_, tag, pol) in enumerate(hl.METHODS):
            aucs = []
            for start in range(3):
                for seed in (1, 2):
                    d = os.path.join(root, world, tag, f"level_{world}__{pol}__oracle__st{start}__s{seed}__{tag}")
                    os.makedirs(d)
                    stem = os.path.join(d, f"level_{world}_{pol}_oracle_st{start}_s{seed}_{tag}")
                    a = auc_of(i, start, seed)
                    aucs.append(a)
                    T = HORIZON[world]
                    json.dump({"tag": tag, "policy": {"name": pol}, "start_index": start, "seed": seed,
                               "final": {"cov_time_auc": a, "c_s": a + 0.1, "time_range_s": T},
                               "executor": {"stop_reason": "budget_time", "motions": 10, "path_length": 5.0,
                                            "turn": 3.0}}, open(stem + ".json", "w"))
                    with open(stem + ".steps.jsonl", "w") as f:
                        for t, c in ((0.0, 0.1), (T / 2, a), (T, a + 0.1)):
                            f.write(json.dumps({"sim_time": t, "c_s": c, "path_length": 0.0}) + "\n")
                    open(os.path.join(d, "exit_code"), "w").write("0\n")
            rows.append({"policy": pol, "tag": tag, "n": len(aucs), "miou_pooled": 0.9 - 0.01 * i,
                         "cov_time_auc_mean": f"{sum(aucs) / len(aucs):.6f}"})
        path = os.path.join(root, f"{world}_groups.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        groups[world] = path
    return groups


class TestStats(unittest.TestCase):
    def test_holm(self):
        adj = hl.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
        self.assertAlmostEqual(adj["a"], 0.04)
        self.assertAlmostEqual(adj["c"], 0.09)
        self.assertAlmostEqual(adj["b"], 0.09)      # 0.08, raised to stay monotone
        self.assertAlmostEqual(adj["d"], 0.5)

    def test_paired_unit_is_the_start(self):
        ref = {(s, sd): {"auc": 0.5} for s in range(3) for sd in (1, 2)}
        eps = {(s, sd): {"auc": 0.5 + 0.1 * s + (0.05 if sd == 1 else -0.05)} for s in range(3) for sd in (1, 2)}
        p = hl.paired(ref, eps, "auc")
        self.assertEqual((p["pairs"], p["starts"]), (6, 3))
        self.assertAlmostEqual(p["mean"], 0.1)       # start means 0, 0.1, 0.2: the seed effect cancels
        half = hl.t_quantile(2) * 0.1 / math.sqrt(3)
        self.assertAlmostEqual(p["lo"], 0.1 - half)
        self.assertAlmostEqual(p["hi"], 0.1 + half)
        self.assertEqual(p["ahead"], 5)              # start 0, seed 2 is behind


class TestEndToEnd(unittest.TestCase):
    def test_table_and_curves(self):
        with tempfile.TemporaryDirectory() as root:
            groups = make_grid(root)
            rows = hl.analyse(root, groups, HORIZON)
            self.assertEqual(len(rows), 21)
            nf = next(r for r in rows if r["world"] == "hard" and r["tag"] == "T-nf")
            # T-nf is method 1, HELIX-T method 0: difference per start = 0.02 + 0.003 * start
            self.assertAlmostEqual(nf["d_auc"], 0.02 + 0.003)
            self.assertIsNotNone(nf["d_auc_p_holm"])
            lru = next(r for r in rows if r["tag"] == "T-lru")
            self.assertIsNone(lru["d_auc_p_holm"])  # outside the family
            out = os.path.join(root, "out")
            os.makedirs(out)
            hl.write_table(rows, out, "levels")
            tex = open(os.path.join(out, "levels_main_table.tex")).read()
            self.assertEqual(tex.count(r"\\"), 22)    # header + 21 rows
            self.assertIn("HELIX-T (ref.)", tex)
            hl.write_curves(root, rows, out, "levels")
            self.assertTrue(os.path.exists(os.path.join(out, "levels_curves_time.pdf")))

    def test_summarizer_mismatch_stops(self):
        with tempfile.TemporaryDirectory() as root:
            groups = make_grid(root)
            rows = list(csv.DictReader(open(groups["easy"])))
            rows[0]["cov_time_auc_mean"] = "0.1"
            with open(groups["easy"], "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            with self.assertRaises(SystemExit):
                hl.analyse(root, groups, HORIZON)


if __name__ == "__main__":
    unittest.main()
