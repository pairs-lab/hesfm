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
        for name, metrics in (("a", A), ("b", B)):
            with open(os.path.join(d, name + ".json"), "w") as f:
                json.dump(dict(class_names=["x", "y", "z"], aggregate=dict(metrics=metrics)), f)
        out = os.path.join(d, "out.json")
        subprocess.run([sys.executable, TOOL, f"a={d}/a.json", f"b={d}/b.json", "--json", out, *flags], check=True, stdout=subprocess.DEVNULL)
        with open(out) as f:
            return json.load(f)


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

    def test_ranking(self):
        constant = ranking(np.array([0, 3, 0]), np.array([0, 9, 0]))
        self.assertAlmostEqual(constant["auroc"], 0.5)
        self.assertAlmostEqual(constant["ap"], 0.25)                        # the rate of positives
        perfect = ranking(np.array([0, 0, 3]), np.array([9, 0, 0]))
        self.assertEqual((perfect["auroc"], perfect["ap"], perfect["fpr95"]), (1.0, 1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
