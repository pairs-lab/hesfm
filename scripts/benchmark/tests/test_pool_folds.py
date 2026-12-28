"""Tests of pool_folds.py on two small folds whose scores are worked out by hand.

    python3 scripts/benchmark/tests/test_pool_folds.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pool_folds.py")
sys.path.insert(0, os.path.dirname(TOOL))
from pool_folds import ranking                                              # noqa: E402

# rows are the reference, columns the map. The first fold has no point of class 2.
A = dict(confusion=[8, 2, 0, 0, 10, 0, 0, 0, 0], unobserved_gt=[0, 0, 0], n_observed=20, brier_1mu=0.1, brier_maxprob=0.2)
B = dict(confusion=[1, 1, 0, 0, 2, 0, 0, 0, 4], unobserved_gt=[2, 0, 0], n_observed=8, brier_1mu=0.4, brier_maxprob=0.2)


def merge(*flags):
    with tempfile.TemporaryDirectory() as d:
        for name, fold in (("a", A), ("b", B)):
            metrics = {k: v for k, v in fold.items() if k != "hist"}
            aggregate = dict(metrics=metrics, **({"score_histograms": fold["hist"]} if "hist" in fold else {}))
            with open(os.path.join(d, name + ".json"), "w") as f:
                json.dump(dict(class_names=["x", "y", "z"], aggregate=aggregate,
                               config_effective=dict(traversable_classes=[0])), f)
        out = os.path.join(d, "out.json")
        run = subprocess.run([sys.executable, TOOL, f"a={d}/a.json", f"b={d}/b.json", "--json", out, *flags], check=True,
                             stdout=subprocess.PIPE, universal_newlines=True)
        with open(out) as f:
            return dict(json.load(f), printed=run.stdout)


class PoolFolds(unittest.TestCase):
    def test_average_of_the_folds(self):
        r = merge("--average")
        self.assertEqual(r["rule"], "average")
        np.testing.assert_allclose(r["iou"], [(8 / 10 + 1 / 4) / 2, (10 / 12 + 2 / 3) / 2, 1.0])   # class 2 counts in one fold
        self.assertAlmostEqual(r["miou"], np.mean([0.525, 0.75, 1.0]))
        self.assertAlmostEqual(r["acc"], (18 / 20 + 7 / 10) / 2)                                    # an unknown point is a miss
        self.assertAlmostEqual(r["scores"]["brier"], 0.25)
        self.assertIsNone(r["per_fold"]["a"]["iou"][2])

    def test_summed_counts(self):
        r = merge()
        self.assertEqual(r["rule"], "pooled")
        np.testing.assert_allclose(r["iou"], [9 / 14, 12 / 15, 1.0])
        self.assertAlmostEqual(r["acc"], 25 / 30)
        self.assertAlmostEqual(r["scores"]["brier"], (20 * 0.1 + 8 * 0.4) / 28)
        self.assertEqual(r["pooled"], merge("--average")["pooled"])

    def test_sources_of_the_conflict(self):
        # Four score bins. Of the 8 wrong and 10 right labels of a fold, k wrong ones have the highest score and the others
        # the lowest, and all right labels are in the bin between. So a right label is beaten by k of 8 wrong ones.
        names = ("vacuity", "conflict", "total", "maxprob", "conflict_point", "conflict_space", "conflict_time", "hazard")
        for fold, shift in ((A, 0), (B, 1)):
            fold["hist"] = {n: dict(positive=[8 - k - shift, 0, 0, k + shift], negative=[0, 10, 0, 0]) for k, n in enumerate(names)}
        try:
            r = merge("--average")
        finally:
            for fold in (A, B):
                del fold["hist"]
        for k, name in enumerate(names):
            self.assertAlmostEqual(r["scores"][name]["auroc"], (k / 8 + (k + 1) / 8) / 2, msg=name)
            self.assertAlmostEqual(r["per_fold"]["a"]["scores"][name]["auroc"], k / 8, msg=name)
        # AP of the points of the first fold: 4 of 8 come before all right labels, the rest at 8 in 18.
        self.assertAlmostEqual(r["per_fold"]["a"]["scores"]["conflict_point"]["ap"], 4 / 8 + 4 / 8 * 8 / 18)
        for name in names[:-1]:
            self.assertIn(f"{name} {100 * r['scores'][name]['ap']:.1f} / {100 * r['scores'][name]['auroc']:.1f}", r["printed"])

    def test_ranking(self):
        constant = ranking(np.array([0, 3, 0]), np.array([0, 9, 0]))
        self.assertAlmostEqual(constant["auroc"], 0.5)
        self.assertAlmostEqual(constant["ap"], 0.25)                        # the rate of positives
        perfect = ranking(np.array([0, 0, 3]), np.array([9, 0, 0]))
        self.assertEqual((perfect["auroc"], perfect["ap"], perfect["fpr95"]), (1.0, 1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
