#!/usr/bin/env python3
"""Tests of helix_sim_summarize.py and run_helix_sim_grid.sh on synthetic
result files (no dataset, no simulator binary)."""

import csv
import hashlib
import io
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import helix_sim_summarize as hs  # noqa: E402

GRID = os.path.join(HERE, "..", "run_helix_sim_grid.sh")


def result_doc(scan="scene0019_00", start=0, seed=1, policy="random", model="oracle",
               cov=0.7, ep=0.6, c_s=0.9, path=20.0, steps=12, stop="budget_path",
               confusion=(5, 1, 0, 4), unobserved=(0, 0), classes=(0, 1), extra=None):
    """A result document with the keys the summarizer reads (C = 2 classes)."""
    doc = {
        "tool": "helix_sim_benchmark", "format": 1, "subcommand": "run",
        "method": policy, "scan": scan, "split": "VAL", "start_index": start, "seed": seed,
        "semantic_model": {"model": model},
        "executor": {"stop_reason": stop, "stuck": stop == "stuck", "steps": steps},
        "budget": {"stop_reason": stop},
        "final": {"frames": 40, "path_length": path, "c_s": c_s, "cov_rate": cov,
                  "ep_auc": ep, "miou": 0.5},
        "aggregate": {"metrics": {"confusion": list(confusion),
                                  "unobserved_gt": list(unobserved),
                                  "miou_protocol_classes": list(classes)}},
        "volatile": {"wall_seconds": 10.0 + seed},
    }
    if extra:
        doc.update(extra)
    return doc


def write_result(root, doc, name=None, label=""):
    """Write a document in the grid layout; returns the episode directory name."""
    if name is None:
        name = "%s__%s__%s__st%d__s%d" % (doc["scan"], doc["method"],
                                           doc["semantic_model"]["model"],
                                           doc["start_index"], doc["seed"])
        if label:
            name += "__" + label
    directory = os.path.join(root, name)
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, name.replace("__", "_") + ".json"), "w") as f:
        json.dump(doc, f)
    return name


def write_manifest(root, rows):
    with open(os.path.join(root, hs.MANIFEST_NAME), "w") as f:
        f.write("episode\tscan\tstart\tseed\tpolicy\tsemantic\tlabel\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")


class Groups(unittest.TestCase):
    def test_mean_std_and_counts(self):
        with tempfile.TemporaryDirectory() as root:
            write_result(root, result_doc(start=0, seed=1, cov=0.6, ep=0.5, c_s=0.8, steps=10))
            write_result(root, result_doc(start=0, seed=2, cov=0.8, ep=0.7, c_s=1.0, steps=14))
            write_result(root, result_doc(start=1, seed=1, cov=0.7, ep=0.6, c_s=0.9, steps=12,
                                          path=7.5, stop="stuck"))
            write_result(root, result_doc(start=0, seed=1, policy="other", cov=0.1,
                                          stop="wall_clock"))
            # Not episode results: ignored.
            with open(os.path.join(root, "summary.json"), "w") as f:
                json.dump({"tool": "something_else"}, f)
            with open(os.path.join(root, "broken.json"), "w") as f:
                f.write("{not json")
            episodes, paths, warnings = hs.load_episodes([root])
            self.assertEqual(len(episodes), 4)
            self.assertEqual(warnings, [])
            rows = hs.summarize_groups(episodes)
            self.assertEqual([(r["policy"], r["model"]) for r in rows],
                             [("other", "oracle"), ("random", "oracle")])
            r = rows[1]
            self.assertEqual(r["n"], 3)                 # the stuck episode is not dropped
            self.assertEqual(r["rooms"], 1)
            self.assertAlmostEqual(r["cov_rate_mean"], 0.7)
            self.assertAlmostEqual(r["cov_rate_std"], 0.1)     # sample std of 0.6, 0.8, 0.7
            self.assertAlmostEqual(r["ep_auc_mean"], 0.6)
            self.assertAlmostEqual(r["c_s_mean"], 0.9)
            self.assertAlmostEqual(r["path_m_mean"], (20.0 + 20.0 + 7.5) / 3)
            self.assertAlmostEqual(r["steps_mean"], 12.0)
            self.assertAlmostEqual(r["steps_std"], 2.0)
            self.assertEqual((r["stuck"], r["failed"], r["missing"]), (1, 1, 0))
            o = rows[0]
            self.assertEqual(o["n"], 1)
            self.assertEqual(o["cov_rate_std"], 0.0)    # one value
            self.assertEqual((o["stuck"], o["failed"]), (0, 1))   # wall clock: failed, not stuck

    def test_pooled_miou_is_not_the_mean_of_episode_mious(self):
        # Episode A: class 0 perfect (10), class 1 absent.
        # Episode B: class 0 has 2 queries, both predicted 1; class 1 has 8, all correct.
        a = result_doc(seed=1, confusion=(10, 0, 0, 0), unobserved=(0, 0))
        b = result_doc(seed=2, confusion=(0, 2, 0, 8), unobserved=(0, 2))
        eps = [hs.episode_of(a, "a.json", hs.DEFAULT_GROUP_KEYS),
               hs.episode_of(b, "b.json", hs.DEFAULT_GROUP_KEYS)]
        pooled = hs.pooled_miou(eps)
        # Pooled confusion [[10, 2], [0, 8]], unobserved [0, 2].
        iou0 = 10.0 / (10 + 0 + 2)             # tp / (tp + fp + fn)
        iou1_obs = 8.0 / (8 + 2 + 0)
        iou1_all = 8.0 / (8 + 2 + 2)           # 2 unobserved count as misses
        self.assertAlmostEqual(pooled["miou"], (iou0 + iou1_all) / 2)
        self.assertAlmostEqual(pooled["miou_observed"], (iou0 + iou1_obs) / 2)
        self.assertAlmostEqual(pooled["acc"], 18.0 / 22.0)
        self.assertEqual(pooled["classes"], 2)
        self.assertEqual(pooled["episodes_pooled"], 2)
        # Mean of per-episode mIoUs: A = 1.0 (class 0 only), B = (0 + 8/12) / 2.
        naive = (1.0 + (0.0 + 8.0 / 12.0) / 2) / 2
        self.assertGreater(abs(pooled["miou"] - naive), 0.05)

    def test_pooled_miou_uses_the_scored_classes_with_ground_truth(self):
        # 3 classes, class 2 is not scored, class 1 has no ground truth anywhere.
        conf = (4, 0, 1,
                0, 0, 0,
                0, 0, 9)
        doc = result_doc(confusion=conf, unobserved=(0, 0, 0), classes=(0, 1))
        pooled = hs.pooled_miou([hs.episode_of(doc, "a.json", hs.DEFAULT_GROUP_KEYS)])
        self.assertEqual(pooled["classes"], 1)
        self.assertAlmostEqual(pooled["miou"], 4.0 / 5.0)
        empty = hs.pooled_miou([])
        self.assertTrue(np.isnan(empty["miou"]))
        self.assertEqual(empty["episodes_pooled"], 0)

    def test_extra_grouping_keys(self):
        with tempfile.TemporaryDirectory() as root:
            write_result(root, result_doc(seed=1, cov=0.5, extra={"drift": {"q_xy": 0.0}}),
                         label="q0")
            write_result(root, result_doc(seed=2, cov=0.7, extra={"drift": {"q_xy": 0.0}}),
                         label="q0")
            write_result(root, result_doc(seed=1, cov=0.3, extra={"drift": {"q_xy": 0.025}}),
                         label="q25")
            write_result(root, result_doc(seed=1, cov=0.9, model="bank",
                                          extra={"tag": "nogate"}), label="nogate")
            episodes, _, warnings = hs.load_episodes([root])
            self.assertEqual(warnings, [])
            self.assertEqual(hs.extra_columns(episodes), ["drift_q_xy", "tag"])
            rows = hs.summarize_groups(episodes)
            keys = [(r["policy"], r["model"], r["drift_q_xy"], r["tag"], r["n"]) for r in rows]
            self.assertEqual(keys, [("random", "bank", "-", "nogate", 1),
                                    ("random", "oracle", "0.0", "-", 2),
                                    ("random", "oracle", "0.025", "-", 1)])
            self.assertAlmostEqual(rows[1]["cov_rate_mean"], 0.6)
            # A user-given dotted path becomes a column named after its last part.
            episodes, _, _ = hs.load_episodes([root], [("stop_reason", "executor.stop_reason")])
            self.assertEqual(hs.extra_columns(episodes), ["stop_reason"])

    def test_missing_and_duplicates(self):
        with tempfile.TemporaryDirectory() as root:
            a = write_result(root, result_doc(start=0, seed=1))
            write_manifest(root, [
                (a, "scene0019_00", 0, 1, "random", "oracle", ""),
                ("scene0019_00__random__oracle__st1__s1", "scene0019_00", 1, 1, "random",
                 "oracle", ""),
                ("scene0019_00__greedy__bank__st0__s1", "scene0019_00", 0, 1, "greedy", "bank",
                 ""),
            ])
            # The same episode a second time, elsewhere under the root.
            write_result(os.path.join(root, "copy"), result_doc(start=0, seed=1))
            episodes, paths, warnings = hs.load_episodes([root])
            self.assertEqual(len(episodes), 1)
            self.assertEqual(len(warnings), 1)
            self.assertIn("duplicate", warnings[0])
            manifest = hs.read_manifests([root])
            missing = hs.missing_episodes(manifest, paths)
            self.assertEqual([os.path.basename(m["dir"]) for m in missing],
                             ["scene0019_00__random__oracle__st1__s1",
                              "scene0019_00__greedy__bank__st0__s1"])
            rows = hs.summarize_groups(episodes, missing)
            by = {(r["policy"], r["model"]): r for r in rows}
            self.assertEqual(by[("random", "oracle")]["n"], 1)
            self.assertEqual(by[("random", "oracle")]["missing"], 1)
            # A group with nothing but missing episodes still has a row.
            self.assertEqual(by[("greedy", "bank")]["n"], 0)
            self.assertEqual(by[("greedy", "bank")]["missing"], 1)
            self.assertTrue(np.isnan(by[("greedy", "bank")]["cov_rate_mean"]))

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = hs.main([root])
            self.assertEqual(code, 0)
            self.assertIn("2 missing", out.getvalue())
            self.assertIn("scene0019_00__random__oracle__st1__s1", out.getvalue())
            self.assertIn("duplicate", err.getvalue())


class Pairs(unittest.TestCase):
    def test_room_of(self):
        self.assertEqual(hs.room_of("scene0019_00"), "scene0019")
        self.assertEqual(hs.room_of("scene0426_02"), "scene0426")
        self.assertEqual(hs.room_of("room"), "room")

    def test_bootstrap_of_constant_and_two_level_data(self):
        constant = {"r1": {0: 0.25, 1: 0.25}, "r2": {0: 0.25}}
        mean, lo, hi = hs.hierarchical_bootstrap(constant, 200, 0)
        self.assertAlmostEqual(mean, 0.25)
        self.assertAlmostEqual(lo, 0.25)
        self.assertAlmostEqual(hi, 0.25)
        # Starts agree inside a room, rooms differ: only the room level gives a spread,
        # so a bootstrap over starts alone would have a zero-width interval.
        rooms = {"a": {0: 0.0, 1: 0.0}, "b": {0: 1.0, 1: 1.0}, "c": {0: 0.5, 1: 0.5}}
        mean, lo, hi = hs.hierarchical_bootstrap(rooms, 2000, 3)
        self.assertAlmostEqual(mean, 0.5)
        self.assertLess(lo, 0.2)
        self.assertGreater(hi, 0.8)
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)
        # Seeded: the same call gives the same interval, another seed another one.
        self.assertEqual(hs.hierarchical_bootstrap(rooms, 500, 3),
                         hs.hierarchical_bootstrap(rooms, 500, 3))
        spread = {"a": {i: float(i) for i in range(7)}, "b": {i: 2.0 * i for i in range(5)}}
        self.assertNotEqual(hs.hierarchical_bootstrap(spread, 500, 3),
                            hs.hierarchical_bootstrap(spread, 500, 4))
        # The insertion order of rooms and starts does not matter.
        shuffled = {"b": {i: 2.0 * i for i in reversed(range(5))},
                    "a": {i: float(i) for i in reversed(range(7))}}
        self.assertEqual(hs.hierarchical_bootstrap(spread, 500, 3),
                         hs.hierarchical_bootstrap(shuffled, 500, 3))
        mean, lo, hi = hs.hierarchical_bootstrap({}, 100, 0)
        self.assertTrue(np.isnan(mean))

    def test_paired_differences(self):
        docs = []
        # Two rooms, two starts, two seeds; helix_full beats random by 0.1 in room 0019 and by
        # 0.3 in room 0426 on Cov.Rate.
        for scan, gain in (("scene0019_00", 0.1), ("scene0426_00", 0.3)):
            for start in (0, 1):
                for seed in (1, 2):
                    base = 0.5 + 0.01 * start + 0.02 * seed
                    docs.append(result_doc(scan=scan, start=start, seed=seed, policy="random",
                                           cov=base, ep=0.4, c_s=0.8))
                    docs.append(result_doc(scan=scan, start=start, seed=seed,
                                           policy="helix_full", cov=base + gain, ep=0.4,
                                           c_s=0.9))
        # An unpaired extra episode of random and a bank episode: not in any pair.
        docs.append(result_doc(scan="scene0549_00", policy="random", cov=0.0))
        docs.append(result_doc(scan="scene0019_00", policy="random", model="bank", cov=0.0))
        episodes = [hs.episode_of(d, "x%d.json" % i, hs.DEFAULT_GROUP_KEYS)
                    for i, d in enumerate(docs)]
        # The earlier hierarchical bootstrap, behind ci="bootstrap" (no step log
        # here, so no time AUC; the pooled mIoU pair is left out).
        rows = hs.paired_differences(episodes, "helix_full", 500, 0, ci="bootstrap",
                                     pooled=False)
        self.assertEqual(len(rows), 3)                     # cov_rate, ep_auc, c_s
        by = {r["metric"]: r for r in rows}
        cov = by["cov_rate"]
        self.assertEqual((cov["policy"], cov["reference"], cov["model"]),
                         ("random", "helix_full", "oracle"))
        self.assertEqual((cov["pairs"], cov["rooms"], cov["starts"]), (8, 2, 4))
        self.assertAlmostEqual(cov["diff_mean"], -0.2)      # random - helix_full
        self.assertLessEqual(cov["ci_lo"], -0.2)
        self.assertGreaterEqual(cov["ci_hi"], -0.2)
        self.assertAlmostEqual(cov["ci_lo"], -0.3)          # all draws from room 0426
        self.assertAlmostEqual(cov["ci_hi"], -0.1)
        self.assertAlmostEqual(by["ep_auc"]["diff_mean"], 0.0)
        self.assertAlmostEqual(by["ep_auc"]["ci_lo"], 0.0)
        self.assertAlmostEqual(by["c_s"]["diff_mean"], -0.1)
        # The reference falls back to the first policy by name.
        rows = hs.paired_differences(episodes, "no_such_policy", 100, 0)
        self.assertEqual({(r["policy"], r["reference"]) for r in rows},
                         {("random", "helix_full")})
        self.assertIsNone(hs.choose_reference(["random"], "helix_full"))
        self.assertEqual(hs.choose_reference(["b", "a"], "zzz"), "a")
        self.assertEqual(hs.choose_reference(["b", "a"], "b"), "b")
        # One policy: nothing to pair.
        self.assertEqual(hs.paired_differences(episodes[:1], "helix_full", 100, 0), [])

    def test_main_writes_tables_and_csv(self):
        with tempfile.TemporaryDirectory() as root:
            for seed in (1, 2):
                for start in (0, 1):
                    write_result(root, result_doc(start=start, seed=seed, cov=0.5 + 0.1 * start))
                    write_result(root, result_doc(start=start, seed=seed, policy="helix_full",
                                                  cov=0.7 + 0.1 * start))
            groups_csv = os.path.join(root, "groups.csv")
            episodes_csv = os.path.join(root, "episodes.csv")
            pairs_csv = os.path.join(root, "pairs.csv")
            out = io.StringIO()
            with redirect_stdout(out):
                code = hs.main([root, "--csv", groups_csv, "--episodes-csv", episodes_csv,
                                "--pairs-csv", pairs_csv, "--bootstrap", "200", "--seed", "5"])
            self.assertEqual(code, 0)
            text = out.getvalue()
            self.assertIn("8 results", text)
            self.assertIn("0.5500 +- 0.0577", text)       # random Cov.Rate
            self.assertIn("-0.2000", text)                # random - helix_full
            self.assertIn("one room", text)
            with open(groups_csv) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["policy"] for r in rows], ["helix_full", "random"])
            self.assertEqual(rows[1]["n"], "4")
            self.assertEqual(rows[1]["cov_rate_mean"], "0.550000")
            self.assertEqual(rows[1]["stuck"], "0")
            self.assertIn("miou_pooled", rows[1])
            with open(episodes_csv) as f:
                self.assertEqual(len(list(csv.DictReader(f))), 8)
            with open(pairs_csv) as f:
                pairs = list(csv.DictReader(f))
            self.assertEqual(len(pairs), 4)                # + the pooled mIoU difference
            self.assertEqual(pairs[0]["metric"], "cov_rate")
            self.assertEqual(pairs[0]["diff_mean"], "-0.200000")
            self.assertEqual(pairs[3]["metric"], "miou_pooled")
            self.assertEqual(pairs[0]["ci_lo"], "")        # one room: no t interval
            self.assertEqual(pairs[0]["ci_method"], "t")
            self.assertIn("n/a", text)
            # The same call again prints the same text (seeded bootstrap).
            again = io.StringIO()
            with redirect_stdout(again):
                hs.main([root, "--bootstrap", "200", "--seed", "5"])
            self.assertEqual(again.getvalue(), text)

    def test_layers_and_episode_table(self):
        layers = {"drift": {"ate": 0.2, "final_position_error": 0.3},
                  "objects": {"landmarks": 7, "max_landmark_variance": 0.12,
                              "loop_closure_events": 2, "robot_corrections": 9,
                              "landmark_error": {"matched": 5, "mean_error": 0.4}}}
        with tempfile.TemporaryDirectory() as root:
            for seed, ate in ((1, 0.2), (2, 0.4)):
                doc = result_doc(seed=seed, policy="helix_full", model="bank",
                                 extra={"drift": {"q_xy": 0.0125}})
                doc["layers"] = json.loads(json.dumps(layers))
                doc["layers"]["drift"]["ate"] = ate
                doc["executor"].update({"executed_by_type": {"frontier": 3, "loop_closure": 1,
                                                             "random": 0},
                                        "rejected_by_reason": {"invalid": 0, "stall": 2,
                                                               "not_navigable": 4},
                                        "not_navigable_cause": {"outside_footprint": 3,
                                                                "clearance": 1, "other": 0},
                                        "fallback_rotations": seed})
                # The hover fixes: planner-side rejections, target memory, footprint.
                doc["policy"] = {"parameters": {
                    "target_memory": {"radius": 0.5, "max_attempts": 2, "targets": 4,
                                      "blocked": 3, "blocked_clusters": 11 * seed},
                    "counters": {"tiers": {
                        "frontier": {"rejected": {"at_robot": 2, "invalid_viewpoint": 9}},
                        "semantic_uncertainty": {"rejected": {"at_robot": 5}}}}}}
                doc["layers"]["free_space"] = {"carve_no_return": False}
                doc["free_space_footprint"] = {"free_voxels": 5000, "outside_footprint": 40,
                                               "band_free_voxels": 900,
                                               "band_outside_footprint": 6}
                name = write_result(root, doc)
                stem = os.path.join(root, name, name.replace("__", "_"))
                with open(stem + ".cycles.jsonl", "w") as f:
                    for ms in (10.0, 30.0, 20.0 * seed):
                        f.write(json.dumps({"step": 1, "volatile": {"ms": {"plan": ms}}}) + "\n")
            # A result from before the layers existed.
            write_result(root, result_doc(seed=1, policy="random", model="bank"))

            episodes, _, _ = hs.load_episodes([root])
            by_seed = {(e["policy"], e["seed"]): e for e in episodes}
            e1 = by_seed[("helix_full", 1)]
            self.assertEqual(e1["extras"]["drift_q_xy"], 0.0125)
            # The older result has no free-space layer: another protocol
            # version, kept apart by the column protocol.
            self.assertNotEqual(e1["extras"]["protocol"],
                                by_seed[("random", 1)]["extras"]["protocol"])
            self.assertEqual(e1["goals_by_type"]["frontier"], 3)
            self.assertEqual(e1["rejected"]["stall"], 2)
            self.assertEqual((e1["fallbacks"], e1["landmarks"], e1["lc_events"]), (1, 7, 2))
            self.assertAlmostEqual(e1["ate"], 0.2)
            self.assertAlmostEqual(e1["plan_ms_median"], 20.0)
            self.assertAlmostEqual(by_seed[("helix_full", 2)]["plan_ms_median"], 30.0)
            old = by_seed[("random", 1)]
            self.assertFalse(old["has_layers"])
            self.assertIsNone(old["ate"])
            self.assertIsNone(old["plan_ms_median"])        # no cycle log
            # Planner-side rejections, the target memory and the footprint check.
            self.assertEqual(e1["at_robot"], 7)
            self.assertEqual(e1["blocked_clusters"], 11)
            self.assertEqual(by_seed[("helix_full", 2)]["blocked_clusters"], 22)
            self.assertEqual(e1["blocked_targets"], 3)
            self.assertIs(e1["carve_no_return"], False)
            self.assertEqual((e1["free_outside"], e1["free_voxels"]), (40, 5000))
            self.assertEqual((e1["band_free_outside"], e1["band_free_voxels"]), (6, 900))
            for key in ("at_robot", "blocked_clusters", "free_outside", "carve_no_return"):
                self.assertIsNone(old[key])                 # an older result: no such key

            rows = {r["policy"]: r for r in hs.summarize_groups(episodes)}
            self.assertAlmostEqual(rows["helix_full"]["ate_mean"], 0.3)
            self.assertAlmostEqual(rows["helix_full"]["fallbacks_mean"], 1.5)
            self.assertTrue(rows["helix_full"]["has_layers"])
            self.assertFalse(rows["random"]["has_layers"])
            extras = hs.extra_columns(episodes)
            text = hs.format_layers(list(rows.values()), extras)
            self.assertIn("helix_full", text)
            self.assertNotIn("random", text)                # no layers: no row
            table = hs.format_episodes(episodes, extras)
            self.assertIn("frontier:3 loop_closure:1", table)   # zero counts are dropped
            self.assertIn("not_navigable:4 stall:2", table)
            self.assertIn("clearance:1 outside_footprint:3", table)
            self.assertEqual(len(table.strip().splitlines()), 4)
            header = table.splitlines()[0]
            for column in ("at robot", "blocked", "free outside"):
                self.assertIn(column, header)
            self.assertIn("40/5000", table)

            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(hs.main([root, "--episode-table", "--bootstrap", "10"]), 0)
            self.assertIn("shared layers", out.getvalue())
            self.assertIn("per episode", out.getvalue())
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(hs.main([root, "--bootstrap", "10"]), 0)
            self.assertNotIn("per episode", out.getvalue())

    def test_no_results_is_an_error(self):
        with tempfile.TemporaryDirectory() as root:
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                self.assertEqual(hs.main([root]), 1)


def episodes_of(docs):
    return [hs.episode_of(d, "x%d.json" % i, hs.DEFAULT_GROUP_KEYS) for i, d in enumerate(docs)]


def iou_mean(conf, unobs, classes):
    """mIoU by hand: tp / (tp + fp + fn), an unobserved query is a miss, over
    the classes that have ground truth."""
    n = len(unobs)
    m = [list(conf[i * n:(i + 1) * n]) for i in range(n)]
    ious = []
    for c in classes:
        tp = m[c][c]
        fp = sum(m[r][c] for r in range(n)) - tp
        fn = sum(m[c]) - tp + unobs[c]
        if sum(m[c]) + unobs[c] > 0:
            ious.append(tp / float(tp + fp + fn))
    return sum(ious) / len(ious)


T_975_DF1 = math.tan(0.475 * math.pi)                            # closed form, df = 1
T_975_DF2 = 0.95 / math.sqrt(2.0 * 0.975 * 0.025)                # closed form, df = 2


class Amendments(unittest.TestCase):
    """The statistics of amendment A10 and the columns of A5 / A7 / A11."""

    def test_t_quantiles(self):
        self.assertAlmostEqual(hs.t_quantile(0.975, 1), T_975_DF1, places=9)
        self.assertAlmostEqual(hs.t_quantile(0.975, 2), T_975_DF2, places=9)
        self.assertAlmostEqual(hs.t_quantile(0.975, 4), 2.776445105197799, places=8)
        self.assertAlmostEqual(hs.t_quantile(0.975, 6), 2.446911851144969, places=8)
        self.assertAlmostEqual(hs.t_quantile(0.025, 4), -2.776445105197799, places=8)
        self.assertAlmostEqual(hs.t_cdf(0.0, 3), 0.5, places=12)
        try:
            from scipy import stats
        except ImportError:  # pragma: no cover - scipy is optional
            return
        for df in (1, 2, 3, 6, 14, 30):
            self.assertAlmostEqual(hs.t_quantile(0.975, df), stats.t.ppf(0.975, df), places=7)

    def test_t_interval_by_hand_for_three_rooms(self):
        # random - helix_full: room 0019 +0.05 / +0.15, room 0426 +0.20 / +0.20,
        # room 0549 +0.50 / +0.70. Room means 0.1, 0.2, 0.6.
        gains = {"scene0019_00": (0.05, 0.15), "scene0426_00": (0.20, 0.20),
                 "scene0549_00": (0.50, 0.70)}
        docs = []
        for scan, pair in gains.items():
            for start, gain in enumerate(pair):
                docs.append(result_doc(scan=scan, start=start, policy="helix_full", cov=0.5))
                docs.append(result_doc(scan=scan, start=start, policy="random", cov=0.5 + gain))
        rows = hs.paired_differences(episodes_of(docs), "helix_full", pooled=False)
        cov = [r for r in rows if r["metric"] == "cov_rate"][0]
        half = T_975_DF2 * math.sqrt(((0.1 - 0.3) ** 2 + (0.2 - 0.3) ** 2 + (0.6 - 0.3) ** 2)
                                     / 2.0) / math.sqrt(3.0)
        self.assertEqual((cov["policy"], cov["reference"], cov["ci_method"]),
                         ("random", "helix_full", "t"))
        self.assertEqual((cov["pairs"], cov["rooms"], cov["starts"], cov["df"], cov["wins"]),
                         (6, 3, 6, 2, 6))
        self.assertAlmostEqual(cov["diff_mean"], 0.3, places=12)
        self.assertAlmostEqual(cov["ci_lo"], 0.3 - half, places=9)
        self.assertAlmostEqual(cov["ci_hi"], 0.3 + half, places=9)
        self.assertIsNone(cov["replicates"])
        # Unbalanced rooms: the point is the mean over the pairs, the interval is
        # centred on the mean of the room means.
        docs.append(result_doc(scan="scene0549_00", start=2, policy="helix_full", cov=0.5))
        docs.append(result_doc(scan="scene0549_00", start=2, policy="random", cov=1.4))
        rows = hs.paired_differences(episodes_of(docs), "helix_full", pooled=False)
        cov = [r for r in rows if r["metric"] == "cov_rate"][0]
        self.assertAlmostEqual(cov["diff_mean"], (1.8 + 0.9) / 7.0, places=12)
        self.assertAlmostEqual(0.5 * (cov["ci_lo"] + cov["ci_hi"]), (0.1 + 0.2 + 0.7) / 3.0,
                               places=9)

    def test_one_room_gives_no_interval(self):
        docs = [result_doc(start=s, policy=p, cov=c)
                for s in (0, 1) for p, c in (("helix_full", 0.5), ("random", 0.6))]
        rows = hs.paired_differences(episodes_of(docs), "helix_full")
        cov = [r for r in rows if r["metric"] == "cov_rate"][0]
        self.assertEqual((cov["rooms"], cov["pairs"]), (1, 2))
        self.assertTrue(math.isnan(cov["ci_lo"]) and math.isnan(cov["ci_hi"]))
        self.assertIsNone(cov["df"])
        text = hs.format_pairs(rows, [])
        self.assertIn("n/a", text)
        self.assertIn("+0.1000", text)

    def test_pooled_miou_difference(self):
        # Two rooms, one unit each, 2 classes.
        units = {"scene0019_00": ((5, 1, 0, 4), (3, 3, 0, 4)),
                 "scene0426_00": ((4, 0, 2, 4), (4, 0, 0, 6))}
        docs = []
        for scan, (mine, ref) in units.items():
            docs.append(result_doc(scan=scan, policy="random", confusion=mine))
            docs.append(result_doc(scan=scan, policy="helix_full", confusion=ref))
        rows = hs.paired_differences(episodes_of(docs), "helix_full")
        pooled = [r for r in rows if r["metric"] == "miou_pooled"]
        self.assertEqual(len(pooled), 1)
        p = pooled[0]
        mine_sum = [a + b for a, b in zip(*(m for m, _ in units.values()))]
        ref_sum = [a + b for a, b in zip(*(r for _, r in units.values()))]
        overall = iou_mean(mine_sum, (0, 0), (0, 1)) - iou_mean(ref_sum, (0, 0), (0, 1))
        self.assertAlmostEqual(p["diff_mean"], overall, places=12)
        per_room = [iou_mean(m, (0, 0), (0, 1)) - iou_mean(r, (0, 0), (0, 1))
                    for m, r in units.values()]
        # The interval is centred on the pooled difference; its half width is
        # t (df 1) times the jackknife error over the two rooms: leaving one
        # room out leaves the other room's difference, so the error is
        # |d_1 - d_2| / 2.
        half = T_975_DF1 * abs(per_room[0] - per_room[1]) / 2.0
        self.assertAlmostEqual(p["ci_lo"], overall - half, places=8)
        self.assertAlmostEqual(p["ci_hi"], overall + half, places=8)
        self.assertEqual((p["pairs"], p["rooms"], p["df"]), (2, 2, 1))
        # The pooled difference is not the mean of the per-room differences
        # (the old interval was centred there).
        self.assertGreater(abs(overall - sum(per_room) / 2.0), 0.01)
        # The bootstrap variant re-sums the drawn units: its interval holds the
        # two room values.
        boot = [r for r in hs.paired_differences(episodes_of(docs), "helix_full", 400, 1,
                                                 ci="bootstrap")
                if r["metric"] == "miou_pooled"][0]
        self.assertAlmostEqual(boot["diff_mean"], overall, places=12)
        self.assertLessEqual(boot["ci_lo"], min(per_room) + 1e-12)
        self.assertGreaterEqual(boot["ci_hi"], max(per_room) - 1e-12)

    def test_missing_episode_lands_on_its_group_with_a_warning(self):
        drift = {"drift": {"q_xy": 0.0125}}
        with tempfile.TemporaryDirectory() as root:
            names = [write_result(root, result_doc(scan=s, policy="helix_full", model="bank",
                                                   extra=drift, cov=0.5))
                     for s in ("scene0019_00", "scene0426_00")]
            tagged = write_result(root, result_doc(scan="scene0019_00", policy="nearest_frontier",
                                                   model="bank", extra=dict(drift, tag="vp")),
                                  label="vp")
            rows = [(n, n.split("__")[0], 0, 1, "helix_full", "bank", "") for n in names]
            rows.append(("scene0549_00__helix_full__bank__st0__s1", "scene0549_00", 0, 1,
                         "helix_full", "bank", ""))
            rows.append((tagged, "scene0019_00", 0, 1, "nearest_frontier", "bank", "vp"))
            rows.append(("scene0426_00__nearest_frontier__bank__st0__s1__vp", "scene0426_00", 0,
                         1, "nearest_frontier", "bank", "vp"))
            write_manifest(root, rows)
            episodes, paths, _ = hs.load_episodes([root])
            missing = hs.missing_episodes(hs.read_manifests([root]), paths)
            self.assertEqual(len(missing), 2)
            groups = hs.summarize_groups(episodes, missing)
            # No ghost row: each missing episode is counted on its real group.
            self.assertEqual([(r["policy"], r["drift_q_xy"], r["tag"], r["n"], r["missing"])
                              for r in groups],
                             [("helix_full", "0.0125", "-", 2, 1),
                              ("nearest_frontier", "0.0125", "vp", 1, 1)])
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(hs.main([root]), 0)
            self.assertIn("WARNING: group helix_full bank 0.0125 -: 1 expected episode(s) have "
                          "no result", out.getvalue())
            self.assertIn("WARNING: group nearest_frontier bank 0.0125 vp: 1", out.getvalue())

    def test_common_units(self):
        with tempfile.TemporaryDirectory() as root:
            for start in (0, 1, 2):
                write_result(root, result_doc(start=start, policy="helix_full", cov=0.5,
                                              confusion=(5, 1, 0, 4)))
                if start != 2:
                    write_result(root, result_doc(start=start, policy="random", cov=0.7,
                                                  confusion=(5, 0, 1, 4)))
            # A third unit only helix_full has, with a different map.
            path = os.path.join(root, "scene0019_00__helix_full__oracle__st2__s1",
                                "scene0019_00_helix_full_oracle_st2_s1.json")
            with open(path) as f:
                doc = json.load(f)
            doc["final"]["cov_rate"] = 0.9
            doc["aggregate"]["metrics"]["confusion"] = [0, 10, 0, 0]
            with open(path, "w") as f:
                json.dump(doc, f)
            groups_csv = os.path.join(root, "g.csv")
            pairs_csv = os.path.join(root, "p.csv")
            out = io.StringIO()
            with redirect_stdout(out):
                hs.main([root, "--common-units", "--csv", groups_csv, "--pairs-csv", pairs_csv])
            self.assertIn("common units: 2 of 3 (scan, start, seed) units are in all 2 groups; "
                          "1 episodes left out", out.getvalue())
            with open(groups_csv) as f:
                rows = {r["policy"]: r for r in csv.DictReader(f)}
            self.assertEqual(rows["helix_full"]["n"], "2")
            self.assertEqual(rows["helix_full"]["cov_rate_mean"], "0.500000")
            # The pooled mIoU of helix_full is over the two shared units only.
            two = [result_doc(start=s, confusion=(5, 1, 0, 4)) for s in (0, 1)]
            self.assertAlmostEqual(float(rows["helix_full"]["miou_pooled"]),
                                   hs.pooled_miou(episodes_of(two))["miou"], places=6)
            with open(pairs_csv) as f:
                pairs = list(csv.DictReader(f))
            self.assertTrue(all(p["pairs"] == "2" for p in pairs))
            # Without the switch helix_full keeps its three episodes.
            out = io.StringIO()
            with redirect_stdout(out):
                hs.main([root, "--csv", groups_csv])
            with open(groups_csv) as f:
                rows = {r["policy"]: r for r in csv.DictReader(f)}
            self.assertEqual(rows["helix_full"]["n"], "3")

    def test_reference_with_a_tag(self):
        docs = []
        for scan in ("scene0019_00", "scene0426_00"):
            docs.append(result_doc(scan=scan, policy="helix_full", cov=0.50))
            docs.append(result_doc(scan=scan, policy="random", cov=0.40))
            docs.append(result_doc(scan=scan, policy="helix_full", cov=0.55,
                                   extra={"tag": "rd05"}))
            docs.append(result_doc(scan=scan, policy="nearest_frontier", cov=0.65,
                                   extra={"tag": "vp"}))
        episodes = episodes_of(docs)

        def pairs(reference):
            return {(r["policy"], r["tag"], r["reference"], r["reference_tag"]):
                    round(r["diff_mean"], 6)
                    for r in hs.paired_differences(episodes, reference, pooled=False)
                    if r["metric"] == "cov_rate"}

        # Default: helix_full with the group's own label, else untagged.
        self.assertEqual(pairs("helix_full"),
                         {("helix_full", "rd05", "helix_full", "-"): 0.05,
                          ("nearest_frontier", "vp", "helix_full", "-"): 0.15,
                          ("random", "-", "helix_full", "-"): -0.10})
        self.assertEqual(pairs("helix_full:"), pairs("helix_full"))
        # A labelled reference.
        self.assertEqual(pairs("helix_full:rd05"),
                         {("helix_full", "-", "helix_full", "rd05"): -0.05,
                          ("nearest_frontier", "vp", "helix_full", "rd05"): 0.10,
                          ("random", "-", "helix_full", "rd05"): -0.15})
        self.assertEqual(pairs("helix_full:nope"), {})
        self.assertEqual(hs.parse_reference("a:b"), ("a", "b"))
        self.assertEqual(hs.parse_reference("a:"), ("a", "-"))
        self.assertEqual(hs.parse_reference("a"), ("a", None))
        # Both methods under one label (a drift level): paired inside the label.
        same = episodes_of([result_doc(scan=s, policy=p, cov=c, extra={"tag": "q0"})
                            for s in ("scene0019_00", "scene0426_00")
                            for p, c in (("helix_full", 0.5), ("random", 0.3))])
        rows = [r for r in hs.paired_differences(same, "helix_full", pooled=False)
                if r["metric"] == "cov_rate"]
        self.assertEqual([(r["policy"], r["tag"], r["reference_tag"]) for r in rows],
                         [("random", "q0", "q0")])

    def test_new_columns(self):
        with tempfile.TemporaryDirectory() as root:
            extra = {"panorama": {"frames": 4, "c_s_after": 0.6}}
            a = result_doc(start=0, policy="nearest_frontier", stop="no_goal", extra=extra)
            a["final"].update({"ap_vacuity": 0.3, "misclass_rate": 0.1, "auprc_vacuity": 0.55})
            b = result_doc(start=1, policy="nearest_frontier", stop="wall_clock", extra=extra)
            b["final"].update({"ap_vacuity": 0.5, "misclass_rate": 0.3})
            name = write_result(root, a)
            write_result(root, b)
            stem = os.path.join(root, name, name.replace("__", "_"))
            with open(stem + ".steps.jsonl", "w") as f:
                for t, c in ((0.0, 0.2), (10.0, 0.4), (30.0, 0.8)):
                    f.write(json.dumps({"step": 0, "sim_time": t, "c_s": c,
                                        "volatile": {"ms": {}}}) + "\n")
            episodes, _, _ = hs.load_episodes([root])
            by = {e["start"]: e for e in episodes}
            # Area 0.5 (0.2 + 0.4) 10 + 0.5 (0.4 + 0.8) 20 + 0.8 * 90 = 87 over 120 s.
            self.assertAlmostEqual(by[0]["time_auc"], 87.0 / 120.0, places=12)
            self.assertIsNone(by[1]["time_auc"])                # no step log
            short, _, _ = hs.load_episodes([root], time_horizon=20.0)
            # Cut at 20 s by interpolation: 3 + 0.5 (0.4 + 0.6) 10 = 8 over 20 s.
            self.assertAlmostEqual([e for e in short if e["start"] == 0][0]["time_auc"], 0.4,
                                   places=12)
            self.assertTrue(by[0]["no_goal"])
            self.assertFalse(by[0]["failed"])                   # nothing left: completed
            self.assertTrue(by[1]["wall_clock"])
            self.assertTrue(by[1]["failed"])
            self.assertAlmostEqual(by[0]["floor"], 0.6)
            rows = hs.summarize_groups(episodes)
            r = rows[0]
            self.assertEqual((r["stuck"], r["no_goal"], r["failed"], r["wall_clock"]),
                             (0, 1, 1, 1))
            self.assertAlmostEqual(r["floor_mean"], 0.6)
            self.assertAlmostEqual(r["ap_vacuity_mean"], 0.4)
            self.assertAlmostEqual(r["misclass_rate_mean"], 0.2)
            self.assertAlmostEqual(r["time_auc_mean"], 87.0 / 120.0)
            text = hs.format_groups(rows, [])
            for column in ("no_goal", "wall_clock", "floor", "time AUC", "AP_vac", "chance"):
                self.assertIn(column, text.splitlines()[0])
            groups_csv = os.path.join(root, "g.csv")
            episodes_csv = os.path.join(root, "e.csv")
            out = io.StringIO()
            with redirect_stdout(out):
                hs.main([root, "--csv", groups_csv, "--episodes-csv", episodes_csv,
                         "--episode-table"])
            self.assertIn("WARNING: 1 episode(s) stopped on the wall-clock cap", out.getvalue())
            self.assertIn("0.3000/0.1000", out.getvalue())     # AP_vac / chance per episode
            with open(groups_csv) as f:
                header = next(csv.reader(f))
            for column in hs.GROUP_CSV:
                self.assertIn(column, header)
            self.assertIn("no_goal", header)
            self.assertIn("time_auc_mean", header)
            with open(episodes_csv) as f:
                erows = list(csv.DictReader(f))
            self.assertEqual({r["stop"] for r in erows}, {"no_goal", "wall_clock"})
            self.assertEqual(sorted(r["floor"] for r in erows), ["0.600000", "0.600000"])

    def test_curve_average_follows_path_average(self):
        # The cases of the C++ test HelixSimIntegrals.CoverageRateAndEpistemicAuc.
        B = 20.0
        self.assertAlmostEqual(hs.curve_average([0.0, 5.0, 10.0], [0.0, 0.5, 1.0], B), 0.75)
        self.assertAlmostEqual(hs.curve_average([0.0, 40.0], [0.0, 1.0], B), 0.25)
        self.assertAlmostEqual(hs.curve_average([0.0, 0.0, 10.0], [0.2, 0.4, 0.4], B), 0.4)
        self.assertAlmostEqual(hs.curve_average([2.0, 20.0], [0.5, 0.5], B, 1.0), 0.55)
        self.assertAlmostEqual(hs.curve_average([], [], B, 0.0), 0.0)


class Repairs(unittest.TestCase):
    """The verifier's findings on the amendments: free turns after the start
    panorama (V1), the pooled-mIoU interval (V3), counts behind partial means
    (V4), protocol versions (V5), the label of an all-missing group (V6), the
    name of random (V7)."""

    def test_cov_rate_without_zero_path_frames(self):
        # nearest_frontier gains 0.03 Cov.Rate in room 0426 from its stop window
        # alone: ahead of helix_full on Cov.Rate there, behind without it.
        docs = []
        for scan, ref, mine, mine_nzp, gain in (("scene0019_00", 0.80, 0.82, 0.82, 0.0),
                                                ("scene0426_00", 0.70, 0.72, 0.69, 0.05),
                                                ("scene0549_00", 0.75, 0.74, 0.74, 0.0)):
            h = result_doc(scan=scan, policy="helix_full", model="bank", cov=ref)
            h["final"].update({"cov_rate_no_zero_path": ref, "zero_path_c_s_gain": 0.0,
                               "zero_path_frames": 0})
            n = result_doc(scan=scan, policy="nearest_frontier", model="bank", cov=mine,
                           stop="no_goal" if gain else "budget_path")
            n["final"].update({"cov_rate_no_zero_path": mine_nzp, "zero_path_c_s_gain": gain,
                               "zero_path_frames": 3 if gain else 0})
            docs += [h, n]
        episodes = episodes_of(docs)
        rows = {r["policy"]: r for r in hs.summarize_groups(episodes)}
        nf = rows["nearest_frontier"]
        self.assertAlmostEqual(nf["cov_rate_mean"], (0.82 + 0.72 + 0.74) / 3)
        self.assertAlmostEqual(nf["cov_rate_no_zero_path_mean"], (0.82 + 0.69 + 0.74) / 3)
        self.assertAlmostEqual(nf["zero_path_c_s_gain_mean"], 0.05 / 3)
        pairs = {r["metric"]: r for r in hs.paired_differences(episodes, "helix_full")}
        self.assertAlmostEqual(pairs["cov_rate"]["diff_mean"], 0.01, places=12)
        self.assertAlmostEqual(pairs["cov_rate_no_zero_path"]["diff_mean"], 0.0, places=12)
        self.assertEqual(pairs["cov_rate"]["wins"], 2)
        self.assertEqual(pairs["cov_rate_no_zero_path"]["wins"], 1)
        text = hs.format_groups(list(rows.values()), [])
        self.assertIn("Cov.Rate no 0-path", text.splitlines()[0])
        self.assertIn("0-path gain", text.splitlines()[0])
        table = hs.format_episodes(episodes, [])
        self.assertIn("0-path frames/gain", table.splitlines()[0])
        self.assertIn("3/0.0500", table)
        # A result written before the key: no value, no pair row for it.
        old = episodes_of([result_doc(scan="scene0019_00", policy=p, cov=0.5)
                           for p in ("helix_full", "random")])
        self.assertIsNone(old[0]["cov_rate_no_zero_path"])
        self.assertNotIn("cov_rate_no_zero_path",
                         {r["metric"] for r in hs.paired_differences(old, "helix_full")})
        with tempfile.TemporaryDirectory() as root:
            for d in docs:
                write_result(root, d)
            groups_csv, episodes_csv = os.path.join(root, "g.csv"), os.path.join(root, "e.csv")
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(hs.main([root, "--csv", groups_csv, "--episodes-csv",
                                          episodes_csv]), 0)
            self.assertIn("cov_rate_no_zero_path", out.getvalue())
            with open(groups_csv) as f:
                g = {r["policy"]: r for r in csv.DictReader(f)}
            self.assertEqual(g["nearest_frontier"]["zero_path_c_s_gain_mean"], "0.016667")
            with open(episodes_csv) as f:
                e = [r for r in csv.DictReader(f) if r["scan"] == "scene0426_00"
                     and r["policy"] == "nearest_frontier"][0]
            self.assertEqual((e["cov_rate_no_zero_path"], e["zero_path_frames"]),
                             ("0.690000", "3"))

    def test_pooled_miou_interval_is_centred_on_the_pooled_difference(self):
        units = {"scene0019_00": ((5, 1, 0, 4), (3, 3, 0, 4)),
                 "scene0426_00": ((4, 0, 2, 4), (4, 0, 0, 6)),
                 "scene0549_00": ((9, 1, 1, 1), (6, 2, 2, 2))}
        docs = []
        for scan, (mine, ref) in units.items():
            docs.append(result_doc(scan=scan, policy="random", confusion=mine))
            docs.append(result_doc(scan=scan, policy="helix_full", confusion=ref))
        p = [r for r in hs.paired_differences(episodes_of(docs), "helix_full")
             if r["metric"] == "miou_pooled"][0]

        def pooled_difference(rooms):
            mine = [sum(units[r][0][i] for r in rooms) for i in range(4)]
            ref = [sum(units[r][1][i] for r in rooms) for i in range(4)]
            return iou_mean(mine, (0, 0), (0, 1)) - iou_mean(ref, (0, 0), (0, 1))

        point = pooled_difference(list(units))
        loo = [pooled_difference([r for r in units if r != left]) for left in units]
        mean = sum(loo) / 3.0
        se = math.sqrt(2.0 / 3.0 * sum((x - mean) ** 2 for x in loo))
        self.assertAlmostEqual(p["diff_mean"], point, places=12)
        self.assertAlmostEqual(0.5 * (p["ci_lo"] + p["ci_hi"]), point, places=12)
        self.assertAlmostEqual(p["ci_hi"] - point, T_975_DF2 * se, places=9)
        self.assertEqual((p["rooms"], p["df"]), (3, 2))
        # For a mean of room means the jackknife interval is the t interval.
        values = [0.1, 0.25, 0.7]
        loo_means = [(sum(values) - v) / 2.0 for v in values]
        lo, hi = hs.jackknife_t_interval(sum(values) / 3.0, loo_means)
        self.assertAlmostEqual(lo, hs.t_interval(values)[0], places=12)
        self.assertAlmostEqual(hi, hs.t_interval(values)[1], places=12)
        self.assertTrue(math.isnan(hs.jackknife_t_interval(0.1, [0.2])[0]))

    def test_partial_means_show_their_count(self):
        docs = []
        for scan, at10 in (("scene0019_00", 0.1), ("scene0426_00", None),
                           ("scene0549_00", 0.3)):
            d = result_doc(scan=scan, policy="helix_full", model="bank")
            d["layers"] = {"drift": {"ate": 0.2, "error_at_m": {"5": 0.05, "10": at10}}}
            docs.append(d)
        rows = hs.summarize_groups(episodes_of(docs))
        r = rows[0]
        self.assertEqual((r["n"], r["drift_at_5_n"], r["drift_at_10_n"]), (3, 3, 2))
        self.assertAlmostEqual(r["drift_at_10_mean"], 0.2)
        text = hs.format_layers(rows, [])
        self.assertIn("0.2000 +- 0.1414 [2/3]", text)
        self.assertIn("0.0500 +- 0.0000", text)
        self.assertNotIn("0.0500 +- 0.0000 [", text)    # a full mean has no count

    def test_protocol_versions_are_kept_apart(self):
        new = {"executor_config": {"start_panorama_frames": 4, "no_goal_stop": True},
               "layers": {"free_space": {"carve_max_range": True, "carve_no_return": False}}}
        with tempfile.TemporaryDirectory() as tmp:
            old_root, new_root = os.path.join(tmp, "a_old"), os.path.join(tmp, "b_new")
            for scan in ("scene0019_00", "scene0426_00"):
                for policy, old_cov, new_cov in (("helix_full", 0.5, 0.8),
                                                 ("nearest_frontier", 0.7, 0.75)):
                    o = result_doc(scan=scan, policy=policy, model="bank", cov=old_cov,
                                   extra={"budget": {"max_steps": 30, "path_length_m": 20.0}})
                    o["layers"] = {"free_space": {"carve_no_return": False}}
                    n = result_doc(scan=scan, policy=policy, model="bank", cov=new_cov,
                                   extra=dict(new, budget={"max_steps": 200,
                                                           "path_length_m": 20.0}))
                    write_result(old_root, o)
                    write_result(new_root, n)
            episodes, _, warnings = hs.load_episodes([old_root, new_root])
            self.assertEqual(len(episodes), 8)                  # no "duplicate" dropped
            self.assertFalse(any(w.startswith("duplicate") for w in warnings))
            self.assertTrue(any("2 protocol versions" in w for w in warnings))
            rows = hs.summarize_groups(episodes)
            self.assertEqual(len(rows), 4)
            labels = {r["protocol"] for r in rows}
            self.assertEqual(labels, {
                "pano=1,steps=30,B=20,no_goal=off,max_range=off,no_return=off",
                "pano=4,steps=200,B=20,no_goal=on,max_range=on,no_return=off"})
            means = {(r["policy"], r["protocol"][:6]): r["cov_rate_mean"] for r in rows}
            self.assertAlmostEqual(means[("helix_full", "pano=1")], 0.5)
            self.assertAlmostEqual(means[("helix_full", "pano=4")], 0.8)
            # Pairs stay inside a protocol.
            pairs = [r for r in hs.paired_differences(episodes, "helix_full", pooled=False)
                     if r["metric"] == "cov_rate"]
            self.assertEqual(sorted(round(r["diff_mean"], 6) for r in pairs), [-0.05, 0.2])
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(hs.main([old_root, new_root]), 0)
            self.assertIn("WARNING: the results come from more than one protocol version",
                          out.getvalue())
            # One protocol: no column.
            single, _, _ = hs.load_episodes([new_root])
            self.assertNotIn("protocol", hs.extra_columns(single))

    def test_an_all_missing_labelled_group_keeps_its_label(self):
        with tempfile.TemporaryDirectory() as root:
            names = [write_result(root, result_doc(scan=s, policy="nearest_frontier",
                                                   model="bank"))
                     for s in ("scene0019_00", "scene0426_00")]
            rows = [(n, n.split("__")[0], 0, 1, "nearest_frontier", "bank", "") for n in names]
            rows.append(("scene0019_00__nearest_frontier__bank__st0__s1__vp", "scene0019_00", 0,
                         1, "nearest_frontier", "bank", "vp"))
            write_manifest(root, rows)
            episodes, paths, _ = hs.load_episodes([root])
            missing = hs.missing_episodes(hs.read_manifests([root]), paths)
            groups = hs.summarize_groups(episodes, missing)
            self.assertEqual([(r["policy"], r["tag"], r["n"], r["missing"]) for r in groups],
                             [("nearest_frontier", "-", 2, 0), ("nearest_frontier", "vp", 0, 1)])
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(hs.main([root]), 0)
            self.assertIn("WARNING: group nearest_frontier bank vp: 1 expected", out.getvalue())

    def test_random_is_named_oracle_feasible(self):
        with tempfile.TemporaryDirectory() as root:
            write_result(root, result_doc(policy="random"))
            out = io.StringIO()
            with redirect_stdout(out):
                hs.main([root])
            self.assertIn("random = oracle-feasible random", out.getvalue())
            write_result(os.path.join(root, "other"), result_doc(policy="helix_full"))
            out = io.StringIO()
            with redirect_stdout(out):
                hs.main([os.path.join(root, "other")])
            self.assertNotIn("oracle-feasible", out.getvalue())


FAKE_BINARY = r"""#!/usr/bin/env bash
# Stand-in for `helix_sim_benchmark run`: writes a result unless the seed is 9.
shift   # the subcommand
tag=""
extra=""
while [ $# -gt 0 ]; do
    case "$1" in
        --scan) scan="$2"; shift 2 ;;
        --start-index) start="$2"; shift 2 ;;
        --seed) seed="$2"; shift 2 ;;
        --policy) policy="$2"; shift 2 ;;
        --semantic) semantic="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --tag) tag="$2"; shift 2 ;;
        --bank-dir) bank="$2"; shift 2 ;;
        --policy-set) extra="$2"; shift 2 ;;
        *) shift ;;
    esac
done
echo "$scan $start $seed" >> "$FAKE_CALLS"
echo "running $scan start $start seed $seed threads ${OMP_NUM_THREADS:-unset}"
if [ "$seed" = "9" ]; then
    echo "boom" >&2
    exit 3
fi
stem="$out/${scan}_${policy}_${semantic}_st${start}_s${seed}"
[ -n "$tag" ] && stem="${stem}_${tag}"
printf '{"tool": "helix_sim_benchmark", "method": "%s", "scan": "%s", "start_index": %s, "seed": %s, "semantic_model": {"model": "%s"}, "omp": "%s", "extra": "%s", "bank": "%s", "final": {"cov_rate": 0.5, "ep_auc": 0.5, "c_s": 0.5, "path_length": 20.0, "frames": 3}, "executor": {"stop_reason": "budget_path", "stuck": false, "steps": 3}}\n' \
    "$policy" "$scan" "$start" "$seed" "$semantic" "${OMP_NUM_THREADS:-unset}" "$extra" "${bank:-}" > "$stem.json"
"""


# -----------------------------------------------------------------------------
# The mission-time protocol: primary metrics, Holm, checkpoints, clock sweep
# -----------------------------------------------------------------------------

TIME_CLOCK = {"goal_overhead": 2.12, "speed": 2.32, "yaw_rate": 2.35, "plan_time": 0.0}


def time_doc(scan="scene0019_00", start=0, seed=1, policy="random", auc=0.7,
             confusion=(5, 1, 0, 4), unobserved=(0, 0), quality=None, tag=None,
             clock=None, budget_time=120.0, stop="budget_time", sim_time=120.0,
             turn=30.0, motions=20, acc_observed=0.9):
    """A result of the mission-time protocol (C = 2 classes)."""
    doc = result_doc(scan=scan, start=start, seed=seed, policy=policy, model="bank",
                     stop=stop, confusion=confusion, unobserved=unobserved)
    doc["budget"] = {"stop_reason": stop, "path_length_m": 0.0, "max_steps": 400,
                     "time_s": budget_time}
    doc["executor_config"] = dict(clock or TIME_CLOCK, start_panorama_frames=4,
                                  no_goal_stop=True)
    doc["executor"].update({"sim_time": sim_time, "turn": turn, "motions": motions})
    doc["final"].update({"cov_time_auc": auc, "time_range_s": budget_time,
                         "acc_observed": acc_observed,
                         "c_s_at_time": {"30.0": 0.5, "60.0": 0.6, "90.0": 0.7, "120.0": 0.8},
                         "quality_at_time": quality or []})
    if tag is not None:
        doc["tag"] = tag
    return doc


def checkpoint(t, confusion, unobserved, acc_observed, vacuity):
    return {"t": t, "frame": 1, "frame_time": t, "at_end": False, "confusion": list(confusion),
            "unobserved_gt": list(unobserved), "acc_observed": acc_observed,
            "mean_vacuity": vacuity}


class TimeProtocol(unittest.TestCase):
    def test_holm_by_hand(self):
        # Sorted: 0.005, 0.01, 0.03, 0.04 -> x4, x3, x2, x1 = 0.02, 0.03, 0.06, 0.04
        # -> made monotone: 0.02, 0.03, 0.06, 0.06.
        got = hs.holm([0.01, 0.04, 0.03, 0.005])
        for a, b in zip(got, [0.03, 0.06, 0.06, 0.02]):
            self.assertAlmostEqual(a, b, places=12)
        # Capped at 1; one comparison is not adjusted; ties share a value.
        for a, b in zip(hs.holm([0.5, 0.6, 0.9]), [1.0, 1.0, 1.0]):
            self.assertAlmostEqual(a, b, places=12)
        self.assertEqual(hs.holm([0.03]), [0.03])
        for a, b in zip(hs.holm([0.02, 0.02]), [0.04, 0.04]):
            self.assertAlmostEqual(a, b, places=12)
        self.assertEqual(hs.holm([]), [])

    def test_paired_t_test_by_hand(self):
        # Room means 0.02, 0.05, 0.03: mean 1/30, sample std 0.0152753, standard
        # error 0.00881917, t = 3.77964, df = 2. The t CDF with 2 degrees of
        # freedom is 1/2 + t / (2 sqrt(t^2 + 2)): p = 0.063414.
        t, p = hs.paired_t_test([0.02, 0.05, 0.03])
        self.assertAlmostEqual(t, 3.77964, places=4)
        closed = 2.0 * (1.0 - (0.5 + t / (2.0 * math.sqrt(t * t + 2.0))))
        self.assertAlmostEqual(closed, 0.063414, places=5)
        self.assertAlmostEqual(p, closed, places=9)
        # The sign of the difference does not change p.
        t_neg, p_neg = hs.paired_t_test([-0.02, -0.05, -0.03])
        self.assertAlmostEqual(t_neg, -t)
        self.assertAlmostEqual(p_neg, p)
        # Two rooms: df = 1, CDF 1/2 + atan(t) / pi. Values 0.1 and 0.3: t = 2.
        t2, p2 = hs.paired_t_test([0.1, 0.3])
        self.assertAlmostEqual(t2, 2.0)
        self.assertAlmostEqual(p2, 2.0 * (0.5 - math.atan(2.0) / math.pi), places=9)
        # p < 0.05 exactly when the 95 % t interval excludes zero.
        for values in ([0.02, 0.05, 0.03], [0.10, 0.11, 0.12], [0.1, -0.1, 0.05, 0.2]):
            lo, hi = hs.t_interval(values)
            _, pv = hs.paired_t_test(values)
            self.assertEqual(pv < 0.05, lo > 0.0 or hi < 0.0, values)
        # No test with one room; identical rooms: a sure difference, or none.
        self.assertTrue(all(math.isnan(x) for x in hs.paired_t_test([0.3])))
        self.assertEqual(hs.paired_t_test([0.25, 0.25, 0.25]), (float("inf"), 0.0))
        self.assertTrue(all(math.isnan(x) for x in hs.paired_t_test([0.0, 0.0])))

    def _three_room_grid(self, root):
        """helix_full and three baselines on 3 rooms x 2 seeds. CovTimeAUC
        of a baseline minus helix_full per room: nf +0.02, +0.05, +0.03;
        fs -0.10, -0.11, -0.12; random +0.01, -0.01, +0.02."""
        rooms = ("scene0019_00", "scene0426_00", "scene0549_00")
        gains = {"nearest_frontier": (0.02, 0.05, 0.03), "fuel_style": (-0.10, -0.11, -0.12),
                 "random": (0.01, -0.01, 0.02)}
        for r, scan in enumerate(rooms):
            for seed in (1, 2):
                base = 0.60 + 0.05 * r + 0.01 * seed
                write_result(root, time_doc(scan=scan, seed=seed, policy="helix_full", auc=base,
                                            confusion=(8, 2, 1, 9)))
                for policy, gain in gains.items():
                    # nearest_frontier maps one more voxel right in room r.
                    conf = (9 + r, 1, 1, 9) if policy == "nearest_frontier" else (6, 4, 3, 7)
                    write_result(root, time_doc(scan=scan, seed=seed, policy=policy,
                                                auc=base + gain[r], confusion=conf))
        return gains

    def test_primary_metrics_get_holm_adjusted_p_values(self):
        with tempfile.TemporaryDirectory() as root:
            gains = self._three_room_grid(root)
            episodes, _, _ = hs.load_episodes([root])
            self.assertEqual(len(episodes), 24)
            extras = hs.extra_columns(episodes)
            pairs = hs.paired_differences(episodes, "helix_full")
            families = hs.holm_adjust(pairs, extras)
            auc = {r["policy"]: r for r in pairs if r["metric"] == "cov_time_auc"}
            self.assertEqual(set(auc), set(gains))
            # (B): the paired t test on the three room means, by hand.
            want_p = {}
            for policy, gain in gains.items():
                self.assertAlmostEqual(auc[policy]["diff_mean"], sum(gain) / 3.0)
                mean = sum(gain) / 3.0
                sd = math.sqrt(sum((g - mean) ** 2 for g in gain) / 2.0)
                t = mean / (sd / math.sqrt(3.0))
                want_p[policy] = 2.0 * (1.0 - (0.5 + abs(t) / (2.0 * math.sqrt(t * t + 2.0))))
                self.assertAlmostEqual(auc[policy]["t_stat"], t, places=6)
                self.assertAlmostEqual(auc[policy]["p_value"], want_p[policy], places=9)
                self.assertEqual(auc[policy]["df"], 2)
            self.assertAlmostEqual(want_p["nearest_frontier"], 0.063414, places=5)
            # Holm over the three comparisons, by hand: the smallest x3, the
            # next x2, the largest x1, made monotone.
            order = sorted(want_p, key=want_p.get)
            self.assertEqual(order, ["fuel_style", "nearest_frontier", "random"])
            h1 = 3.0 * want_p[order[0]]
            h2 = max(h1, 2.0 * want_p[order[1]])
            h3 = max(h2, 1.0 * want_p[order[2]])
            for policy, want in zip(order, (h1, h2, h3)):
                self.assertAlmostEqual(auc[policy]["p_holm"], want, places=9)
                self.assertEqual(auc[policy]["holm_m"], 3)
                self.assertEqual(auc[policy]["holm_family"], "cov_time_auc vs helix_full")
            self.assertLess(auc["fuel_style"]["p_holm"], 0.05)
            self.assertGreater(auc["nearest_frontier"]["p_holm"], 0.05)
            # (A): the pooled mIoU pair, its p from the jackknife t statistic; it
            # agrees with the interval, and it is Holm-adjusted in its own family.
            miou = {r["policy"]: r for r in pairs if r["metric"] == "miou_pooled"}
            for policy, row in miou.items():
                self.assertEqual(row["holm_m"], 3)
                self.assertEqual(row["holm_family"], "miou_pooled vs helix_full")
                if not math.isnan(row["p_value"]):
                    self.assertEqual(row["p_value"] < 0.05,
                                     row["ci_lo"] > 0.0 or row["ci_hi"] < 0.0, policy)
                self.assertGreaterEqual(row["p_holm"], row["p_value"])
            half = 0.5 * (miou["nearest_frontier"]["ci_hi"] - miou["nearest_frontier"]["ci_lo"])
            se = half / hs.t_quantile(0.975, 2)
            self.assertAlmostEqual(miou["nearest_frontier"]["t_stat"],
                                   miou["nearest_frontier"]["diff_mean"] / se, places=6)
            # Only the two primary metrics get an adjusted p; the others keep p.
            other = [r for r in pairs if r["metric"] == "cov_rate"]
            self.assertTrue(other and all("p_holm" not in r for r in other))
            self.assertTrue(all(r.get("p_value") is not None for r in other))
            self.assertEqual(sorted((f["metric"], f["m"]) for f in families),
                             [("cov_time_auc", 3), ("miou_pooled", 3)])
            self.assertEqual(families[0]["comparisons"],
                             ["fuel_style", "nearest_frontier", "random"])

            # --holm restricts the family: two comparisons, m = 2.
            pairs2 = hs.paired_differences(episodes, "helix_full")
            hs.holm_adjust(pairs2, extras, only=["nearest_frontier", "fuel_style"])
            auc2 = {r["policy"]: r for r in pairs2 if r["metric"] == "cov_time_auc"}
            self.assertAlmostEqual(auc2["fuel_style"]["p_holm"], 2.0 * want_p["fuel_style"])
            self.assertAlmostEqual(auc2["nearest_frontier"]["p_holm"],
                                   max(2.0 * want_p["fuel_style"], want_p["nearest_frontier"]))
            self.assertEqual(auc2["nearest_frontier"]["holm_m"], 2)
            self.assertNotIn("p_holm", auc2["random"])

            # main: the table of the primary metrics, the family, the CSV columns.
            pairs_csv = os.path.join(root, "pairs.csv")
            groups_csv = os.path.join(root, "groups.csv")
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(hs.main([root, "--pairs-csv", pairs_csv, "--csv", groups_csv]), 0)
            text = out.getvalue()
            self.assertIn("mIoU pooled (A)", text)
            self.assertIn("CovTimeAUC (B)", text)
            self.assertIn("Holm family: cov_time_auc against helix_full (model bank), m = 3: "
                          "fuel_style, nearest_frontier, random", text)
            self.assertIn("Holm family: miou_pooled against helix_full (model bank), m = 3", text)
            self.assertIn("p Holm", text)
            with open(pairs_csv) as f:
                rows = list(csv.DictReader(f))
            row = [r for r in rows if r["metric"] == "cov_time_auc"
                   and r["policy"] == "nearest_frontier"][0]
            self.assertEqual(row["p_value"], "%.6f" % want_p["nearest_frontier"])
            self.assertEqual(row["p_holm"], "%.6f" % auc["nearest_frontier"]["p_holm"])
            self.assertEqual(row["holm_m"], "3")
            self.assertEqual(row["holm_family"], "cov_time_auc vs helix_full")
            with open(groups_csv) as f:
                groups = {r["policy"]: r for r in csv.DictReader(f)}
            self.assertEqual(groups["helix_full"]["cov_time_auc_mean"], "0.665000")
            self.assertEqual(groups["helix_full"]["budget_time"], "6")
            # With one family restricted on the command line.
            out = io.StringIO()
            with redirect_stdout(out):
                hs.main([root, "--holm", "nearest_frontier", "fuel_style"])
            self.assertIn("m = 2: fuel_style, nearest_frontier", out.getvalue())
            # The bootstrap interval has no p-value.
            out = io.StringIO()
            with redirect_stdout(out):
                hs.main([root, "--ci", "bootstrap", "--bootstrap", "50"])
            self.assertIn("no p-values and no Holm adjustment", out.getvalue())

    def test_time_protocol_columns_and_quality_checkpoints(self):
        with tempfile.TemporaryDirectory() as root:
            # Two episodes of one group, C = 2. Checkpoint at 30 s: confusions
            # [[2,0],[1,1]] with 3 and 2 voxels unobserved, and [[1,1],[0,2]]
            # with 1 and 4. Summed: [[3,1],[1,3]], unobserved 4 and 6.
            #   class 0: tp 3, fp 1, fn 1 + 4 -> IoU 3/9; class 1: tp 3, fp 1,
            #   fn 1 + 6 -> IoU 3/11; pooled mIoU = (1/3 + 3/11) / 2 = 0.30303.
            #   observed only: 3/5 for both classes -> 0.6.
            q1 = [checkpoint(30.0, (2, 0, 1, 1), (3, 2), 0.75, 0.60),
                  checkpoint(60.0, (5, 0, 0, 5), (0, 0), 1.00, 0.40)]
            q2 = [checkpoint(30.0, (1, 1, 0, 2), (1, 4), 0.75, 0.50),
                  checkpoint(60.0, (4, 1, 1, 4), (0, 0), 0.80, 0.30)]
            write_result(root, time_doc(seed=1, auc=0.60, quality=q1, sim_time=120.0,
                                        turn=20.0, motions=18, acc_observed=0.9))
            write_result(root, time_doc(seed=2, auc=0.70, quality=q2, sim_time=100.0,
                                        turn=30.0, motions=22, acc_observed=0.8,
                                        stop="no_goal"))
            # An older result of the first protocol in the same root: no time keys.
            write_result(root, result_doc(policy="helix_full", model="bank"))
            episodes, _, warnings = hs.load_episodes([root])
            self.assertTrue(any("2 protocol versions" in w for w in warnings))
            rows = {r["policy"]: r for r in hs.summarize_groups(episodes)}
            r = rows["random"]
            self.assertEqual((r["n"], r["failed"], r["no_goal"], r["budget_time"]), (2, 0, 1, 1))
            self.assertAlmostEqual(r["cov_time_auc_mean"], 0.65)
            self.assertAlmostEqual(r["sim_time_mean"], 110.0)
            self.assertAlmostEqual(r["turn_rad_mean"], 25.0)
            self.assertAlmostEqual(r["motions_mean"], 20.0)
            self.assertAlmostEqual(r["acc_observed_mean"], 0.85)
            self.assertEqual(hs.quality_times(episodes), [30.0, 60.0])
            self.assertEqual(r["q30_n"], 2)
            self.assertAlmostEqual(r["q30_miou_pooled"], 0.5 * (3.0 / 9.0 + 3.0 / 11.0))
            self.assertAlmostEqual(r["q30_miou_pooled_observed"], 0.6)
            self.assertAlmostEqual(r["q30_acc_observed_mean"], 0.75)
            self.assertAlmostEqual(r["q30_vacuity_mean"], 0.55)
            self.assertAlmostEqual(r["q30_c_s_mean"], 0.5)
            # 60 s: [[9,1],[1,9]] -> IoU 9/11 for both classes.
            self.assertAlmostEqual(r["q60_miou_pooled"], 9.0 / 11.0)
            self.assertAlmostEqual(r["q60_acc_observed_mean"], 0.9)
            self.assertAlmostEqual(r["q60_vacuity_mean"], 0.35)
            self.assertAlmostEqual(r["q60_c_s_mean"], 0.6)
            # The older result has none of it and stays in its own protocol.
            old = rows["helix_full"]
            self.assertEqual(old["cov_time_auc_n"], 0)
            self.assertEqual(old["q30_n"], 0)
            self.assertTrue(math.isnan(old["q30_miou_pooled"]))
            labels = {r["policy"]: r["protocol"] for r in rows.values()}
            self.assertEqual(labels["helix_full"],
                             "pano=1,steps=?,B=?,no_goal=off,max_range=off,no_return=?")
            self.assertEqual(labels["random"],
                             "pano=4,steps=400,B=0,no_goal=on,max_range=off,no_return=?,"
                             "T=120,overhead=2.12,v=2.32,w=2.35,plan=0")
            # A result of the first protocol written by the new tool (time budget
            # 0, no overhead, the old clock) is the same protocol as an older one.
            new_first = result_doc(policy="helix_full", model="bank", seed=2)
            new_first["budget"].update({"time_s": 0.0})
            new_first["executor_config"] = {"goal_overhead": 0.0, "speed": 0.5, "yaw_rate": 0.6,
                                            "plan_time": 2.0}
            old_first = result_doc(policy="helix_full", model="bank")
            self.assertEqual(hs.protocol_of(new_first), hs.protocol_of(old_first))
            # Another clock is another protocol.
            other = time_doc(clock=dict(TIME_CLOCK, yaw_rate=1.0))
            self.assertNotEqual(hs.protocol_of(other), hs.protocol_of(time_doc()))
            self.assertNotEqual(hs.protocol_label(hs.protocol_of(other)),
                                hs.protocol_label(hs.protocol_of(time_doc())))

            groups_csv = os.path.join(root, "g.csv")
            episodes_csv = os.path.join(root, "e.csv")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(hs.main([root, "--csv", groups_csv, "--episodes-csv",
                                          episodes_csv]), 0)
            text = out.getvalue()
            self.assertIn("mission-time protocol", text)
            self.assertIn("quality checkpoints", text)
            for column in ("mIoU@30s", "acc obs@30s", "vacuity@30s", "C_s@30s", "mIoU@60s"):
                self.assertIn(column, text)
            self.assertIn("0.3030", text)                  # pooled mIoU at 30 s
            self.assertIn("0.6500 +- 0.0707", text)        # CovTimeAUC
            self.assertNotIn("budget_time:", text)         # not an episode that ended early
            with open(groups_csv) as f:
                csv_rows = {r["policy"]: r for r in csv.DictReader(f)}
            self.assertEqual(csv_rows["random"]["q30_miou_pooled"], "0.303030")
            self.assertEqual(csv_rows["random"]["q60_vacuity_mean"], "0.350000")
            self.assertEqual(csv_rows["random"]["cov_time_auc_mean"], "0.650000")
            self.assertEqual(csv_rows["random"]["turn_rad_mean"], "25.000000")
            self.assertEqual(csv_rows["helix_full"]["q30_miou_pooled"], "")
            with open(episodes_csv) as f:
                ep_rows = [r for r in csv.DictReader(f) if r["policy"] == "random"]
            self.assertEqual(sorted(r["cov_time_auc"] for r in ep_rows),
                             ["0.600000", "0.700000"])
            self.assertEqual({r["time_range"] for r in ep_rows}, {"120.000000"})

    def _write_logged_episode(self, root, policy="random", seed=1, c_s=None, plan_ms=(500.0, 1500.0)):
        """A hand-made episode with logs, flown under the clock 2 s per motion,
        1 m/s, 1 rad/s, planning free, T = 40 s: a start panorama of 4 frames,
        a goal of 2 m with a 1 rad turn (frames at 1 m and 2 m), then a
        fallback rotation of pi/2. Returns (result path, frame times, C_s)."""
        q = math.pi / 2.0
        sector = 2.0 + q                       # one turn of the panorama
        after = 4.0 * sector                   # 14.2832 s
        times = [0.0, sector, 2.0 * sector, 3.0 * sector,
                 after + 2.0 + 1.0 + 0.5,      # 1 m of the move, half its turn
                 after + 2.0 + 2.0 + 1.0,      # the goal
                 after + 5.0 + 2.0 + q]        # the fallback rotation
        c_s = list(c_s or (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7))
        paths = [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0]
        keys = [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [2, 0]]
        auc = float(np.trapz(c_s + [c_s[-1]], times + [40.0]) / 40.0)
        doc = time_doc(policy=policy, seed=seed, auc=auc, budget_time=40.0, sim_time=times[-1],
                       clock={"goal_overhead": 2.0, "speed": 1.0, "yaw_rate": 1.0,
                              "plan_time": 0.0}, stop="no_goal")
        name = write_result(root, doc)
        stem = os.path.join(root, name, name.replace("__", "_"))
        with open(stem + ".steps.jsonl", "w") as f:
            for i in range(7):
                rec = {"step": i, "noise_key": keys[i], "path_length": round(paths[i], 4),
                       "sim_time": round(times[i], 4), "c_s": c_s[i]}
                if i < 4:
                    rec["type"] = "panorama"
                f.write(json.dumps(rec) + "\n")
        with open(stem + ".cycles.jsonl", "w") as f:
            f.write(json.dumps({"step": 1, "type": "frontier", "move_length": 2.0, "turn": 1.0,
                                "path_length": 2.0, "sim_time": round(times[5], 4),
                                "volatile": {"ms": {"plan": plan_ms[0]}}}) + "\n")
            f.write(json.dumps({"step": 2, "type": "fallback_rotation", "move_length": 0.0,
                                "turn": round(q, 5), "path_length": 2.0,
                                "sim_time": round(times[6], 4),
                                "volatile": {"ms": {"plan": plan_ms[1]}}}) + "\n")
        return stem + ".json", times, c_s

    def test_clock_sweep_with_frames_in_time(self):
        """Frames in time: each frame keeps its share of its motion; a motion lasts
        overhead + path / speed + turn / yaw rate (the cut one its done share)."""
        q = math.pi / 2.0
        own = {"overhead": 2.0, "speed": 1.0, "yaw_rate": 1.0, "plan": 0.0, "frame_period": 1.0,
               "panorama": 4, "fallback_turn_deg": 90.0}
        d_pan = 2.0 + q                      # one quarter turn of the panorama, 3.571 s
        d_goal = 2.0 + 2.0 / 1.0 + 0.0       # a 2 m move without a turn, 4 s
        d_full = 2.0 + 4.0 + q               # the cut step: 4 m and a quarter turn planned, 7.571 s
        pan_end = 4 * d_pan
        frames = [{"type": "panorama", "noise_key": [0, 0], "sim_time": 0.0},
                  {"type": "panorama", "noise_key": [0, 1], "sim_time": 1.0},
                  {"type": "panorama", "noise_key": [0, 2], "sim_time": 5.0},
                  {"noise_key": [1, 0], "sim_time": pan_end + 1.0},
                  {"noise_key": [1, 1], "sim_time": pan_end + d_goal},
                  {"noise_key": [2, 0], "sim_time": pan_end + d_goal + 3.0}]
        budget = pan_end + d_goal + 0.5 * d_full    # the budget cuts step 2 half way
        cycles = [{"step": 1, "type": "frontier", "planned_length": 2.0, "move_length": 2.0,
                   "turn": 0.0, "requested": {"yaw": 0.0}, "pose_before": {"yaw": 0.0}},
                  {"step": 2, "type": "frontier", "planned_length": 4.0, "move_length": 2.0,
                   "turn": 0.5 * q, "requested": {"yaw": q}, "pose_before": {"yaw": 0.0},
                   "truncated": True, "cut_by": "time", "sim_time": budget}]
        motions, shares = hs.timed_frame_shares(frames, cycles, own)
        self.assertEqual([m["pan"] for m in motions], [1, 1, 1, 1, 0, 0])
        self.assertAlmostEqual(motions[5]["done"], 0.5)
        self.assertAlmostEqual(motions[5]["th"], q)
        self.assertEqual([k for k, _ in shares], [0, 0, 1, 4, 4, 5])
        # the protocol clock gives back the logged times
        for a, f in zip(hs.timed_clock_times(motions, shares, 2.0, 1.0, 1.0, 0.0), frames):
            self.assertAlmostEqual(a, f["sim_time"], places=9)
        # another clock, by hand: overhead 1 s, 2 m/s, 2 rad/s, 0.5 s of planning per step
        dp2 = 1.0 + q / 2.0
        dg2 = 0.5 + 1.0 + 1.0
        df2 = 1.0 + 2.0 + q / 2.0
        want = [0.0, (1.0 / d_pan) * dp2, dp2 + ((5.0 - d_pan) / d_pan) * dp2,
                4 * dp2 + 0.5 + (1.0 / d_goal) * (dg2 - 0.5),
                4 * dp2 + dg2,
                4 * dp2 + dg2 + 0.5 + (3.0 / d_full) * df2]
        for a, b in zip(hs.timed_clock_times(motions, shares, 1.0, 2.0, 2.0, 0.5), want):
            self.assertAlmostEqual(a, b, places=9)
        # the cut step lasts its done share of the full motion under any clock
        self.assertAlmostEqual(hs.timed_clock_times(motions, [(5, 0.5)], 1.0, 2.0, 2.0, 0.0)[0],
                               4 * dp2 + (dg2 - 0.5) + 0.5 * df2)

    def test_clock_sweep_on_a_synthetic_episode(self):
        # ---- the clock specs ----
        spec = hs.parse_clock_spec("still:2.92:3.92:1.16")
        self.assertEqual(spec, {"name": "still", "overhead": 2.92, "speed": 3.92,
                                "yaw_rate": 1.16, "plan": 0.0})
        self.assertEqual(hs.parse_clock_spec("p:2.12:2.32:2.35:measured")["plan"], "measured")
        self.assertEqual(hs.parse_clock_spec("p:0:0.5:0.6:2")["plan"], 2.0)
        for bad in ("", "a", "a:1:2", "a:1:2:3:4:5", ":0:1:1", "a:x:1:1", "a:0:0:1", "a:0:1:0",
                    "a:-1:1:1", "a:0:1:1:-2", "a:0:1:1:fast", "a:0:inf:1"):
            with self.assertRaises(ValueError, msg=bad):
                hs.parse_clock_spec(bad)
        self.assertEqual([hs.parse_clock_spec(t)["name"] for t in hs.DEFAULT_CLOCK_SWEEP],
                         ["none", "still", "first", "planning"])

        with tempfile.TemporaryDirectory() as root:
            path, times, c_s = self._write_logged_episode(root)
            q = math.pi / 2.0
            # ---- the axes of the frames ----
            stem = path[:-len(".json")]
            frames = hs._read_jsonl(stem + ".steps.jsonl")
            cycles = hs._read_jsonl(stem + ".cycles.jsonl")
            p, turn, motions, planned = hs.frame_axes(frames, cycles)
            self.assertEqual(p, [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0])
            for a, b in zip(turn, [0.0, q, 2 * q, 3 * q, 4 * q + 0.5, 4 * q + 1.0,
                                   4 * q + 1.0 + q]):
                self.assertAlmostEqual(a, b, places=4)
            # The turn back of the panorama is the 4th motion: charged before step 1.
            self.assertEqual(motions, [0, 1, 2, 3, 5, 5, 6])
            self.assertEqual(planned, [0, 0, 0, 0, 1, 1, 2])
            # The protocol clock gives back the logged times.
            own = hs.clock_times((p, turn, motions, planned), 2.0, 1.0, 1.0, 0.0)
            for a, b in zip(own, times):
                self.assertAlmostEqual(a, b, places=3)

            # ---- three clocks, by hand ----
            def auc_of(frame_times, horizon=40.0):
                """Trapezoid through the frames, cut or held at the horizon."""
                xs, ys = [], []
                for x, y in zip(frame_times, c_s):
                    if x >= horizon:
                        y0, x0 = ys[-1], xs[-1]
                        ys.append(y0 + (y - y0) * (horizon - x0) / (x - x0))
                        xs.append(horizon)
                        break
                    xs.append(x)
                    ys.append(y)
                if xs[-1] < horizon:
                    xs.append(horizon)
                    ys.append(ys[-1])
                return float(np.trapz(ys, xs) / horizon)

            # first: no overhead, 0.5 m/s, 0.6 rad/s.
            first = [0.0, q / 0.6, 2 * q / 0.6, 3 * q / 0.6,
                     4 * q / 0.6 + 1.0 / 0.5 + 0.5 / 0.6,
                     4 * q / 0.6 + 2.0 / 0.5 + 1.0 / 0.6,
                     4 * q / 0.6 + 2.0 / 0.5 + (1.0 + q) / 0.6]
            # slow: 5 s per motion, 0.5 m/s, 0.25 rad/s, 3 s per planning cycle:
            # the last frames fall behind the 40 s horizon.
            slow = [0.0, 5 + q / 0.25, 10 + 2 * q / 0.25, 15 + 3 * q / 0.25,
                    25 + 1.0 / 0.5 + (4 * q + 0.5) / 0.25 + 3.0,
                    25 + 2.0 / 0.5 + (4 * q + 1.0) / 0.25 + 3.0,
                    30 + 2.0 / 0.5 + (5 * q + 1.0) / 0.25 + 6.0]
            self.assertGreater(slow[4], 40.0)
            # measured: the protocol clock plus the median planning time, 1 s per cycle.
            measured = [t + n * 1.0 for t, n in zip(times, [0, 0, 0, 0, 1, 1, 2])]
            clocks = [hs.parse_clock_spec("first:0:0.5:0.6"),
                      hs.parse_clock_spec("slow:5:0.5:0.25:3"),
                      hs.parse_clock_spec("planning:2:1:1:measured")]
            own_clock = {"overhead": 2.0, "speed": 1.0, "yaw_rate": 1.0, "plan": 0.0}
            self.assertAlmostEqual(hs.median_plan_ms(path), 1000.0)
            got = hs.clock_sweep_of(path, clocks, 40.0, own_clock, 1000.0)
            self.assertAlmostEqual(got["sweep:protocol"], auc_of(times), places=4)
            self.assertAlmostEqual(got["sweep:first"], auc_of(first), places=4)
            self.assertAlmostEqual(got["sweep:slow"], auc_of(slow), places=4)
            self.assertAlmostEqual(got["sweep:planning"], auc_of(measured), places=4)
            self.assertLess(got["sweep_time_error"], 1e-3)
            self.assertEqual(got["sweep_frames"], 7)
            # The hand value of the protocol clock: 21.008 / 40.
            self.assertAlmostEqual(auc_of(times), 0.52520, places=4)
            # A slower clock covers less of the 40 s, a faster one more.
            self.assertLess(got["sweep:slow"], got["sweep:protocol"])
            self.assertGreater(got["sweep:first"], got["sweep:slow"])
            # Without measured planning times that clock has no value.
            none = hs.clock_sweep_of(path, clocks, 40.0, own_clock, None)
            self.assertIsNone(none["sweep:planning"])
            self.assertIsNone(hs.clock_sweep_of(os.path.join(root, "no_such.json"), clocks, 40.0,
                                                own_clock, None))

            # ---- main: a second policy, the tables, the pairs, the check ----
            self._write_logged_episode(root, policy="helix_full",
                                       c_s=(0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.9))
            groups_csv = os.path.join(root, "g.csv")
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(hs.main([root, "--clock-sweep", "first:0:0.5:0.6",
                                          "slow:5:0.5:0.25:3", "planning:2:1:1:measured",
                                          "--csv", groups_csv]), 0)
            text = out.getvalue()
            self.assertIn("clock sweep: the saved episodes are RESCORED, not flown again", text)
            self.assertIn("flown and cut under the protocol clock", text)
            self.assertIn("first: 0 s per motion + path / 0.5 m/s + turn / 0.6 rad/s + 0 s per "
                          "planning cycle", text)
            self.assertIn("planning: 2 s per motion + path / 1 m/s + turn / 1 rad/s + measured "
                          "per planning cycle", text)
            self.assertIn("check: frame times rescored with the protocol clock differ from the "
                          "logged sim_time by at most 0.000", text)
            self.assertIn("AUC differs from CovTimeAUC by at most 0.000", text)
            self.assertIn("sweep:slow", text)              # the paired rows of the sweep
            with open(groups_csv) as f:
                rows = {r["policy"]: r for r in csv.DictReader(f)}
            self.assertEqual(rows["random"]["sweep:first_mean"], "%.6f" % got["sweep:first"])
            self.assertEqual(rows["random"]["sweep:protocol_mean"],
                             "%.6f" % got["sweep:protocol"])
            # The default list.
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(hs.main([root, "--clock-sweep"]), 0)
            for name in ("none: 0 s per motion + path / 2.32 m/s + turn / 2.35 rad/s",
                         "still: 2.92 s per motion + path / 3.92 m/s + turn / 1.16 rad/s",
                         "first: 0 s per motion + path / 0.5 m/s + turn / 0.6 rad/s",
                         "planning: 2.12 s per motion + path / 2.32 m/s + turn / 2.35 rad/s + "
                         "measured per planning cycle"):
                self.assertIn(name, out.getvalue())
            # Without the option nothing of it is printed.
            out = io.StringIO()
            with redirect_stdout(out):
                hs.main([root])
            self.assertNotIn("clock sweep", out.getvalue())
            # A bad spec is a usage error.
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                hs.main([root, "--clock-sweep", "bad"])
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                hs.main([root, "--clock-sweep", "protocol:0:1:1"])


class GridDriver(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "runs")
        self.binary = os.path.join(self.tmp.name, "fake_sim")
        with open(self.binary, "w") as f:
            f.write(FAKE_BINARY)
        os.chmod(self.binary, os.stat(self.binary).st_mode | stat.S_IXUSR)
        self.config = os.path.join(self.tmp.name, "config.yaml")
        with open(self.config, "w") as f:
            f.write("a: 1\n")
        self.calls = os.path.join(self.tmp.name, "calls.txt")

    def tearDown(self):
        self.tmp.cleanup()

    def grid(self, *args, env_extra=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("HELIX_SIM_")}
        env["FAKE_CALLS"] = self.calls
        env["OMP_NUM_THREADS"] = "8"   # the driver must override it
        env.update(env_extra or {})
        base = ["bash", GRID, "--root", self.root, "--binary", self.binary, "--config",
                self.config, "--scannet-root", self.tmp.name, "--cache-root", self.tmp.name]
        return subprocess.run(base + list(args), env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, universal_newlines=True)

    def calls_made(self):
        if not os.path.exists(self.calls):
            return []
        with open(self.calls) as f:
            return sorted(f.read().split("\n")[:-1])

    def test_runs_skips_and_counts(self):
        r = self.grid("--scans", "sceneA_00 sceneB_00", "--starts", "0 1", "--seeds", "1 2",
                      "--policies", "random", "--semantics", "oracle", "--jobs", "3")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("grid: 8 episodes, 0 already finished, 8 to run", r.stdout)
        self.assertIn("finished 8 / 8 (ran 8, skipped 0), failed 0", r.stdout)
        self.assertEqual(len(self.calls_made()), 8)
        name = "sceneA_00__random__oracle__st1__s2"
        directory = os.path.join(self.root, name)
        with open(os.path.join(directory, "sceneA_00_random_oracle_st1_s2.json")) as f:
            doc = json.load(f)
        self.assertEqual(doc["omp"], "1")                 # OMP_NUM_THREADS=1 for the episode
        with open(os.path.join(directory, "episode.log")) as f:
            log = f.read()
        self.assertIn("# command:", log)
        self.assertIn("running sceneA_00 start 1 seed 2 threads 1", log)
        self.assertIn("# exit 0 after", log)
        with open(os.path.join(directory, "exit_code")) as f:
            self.assertEqual(f.read().strip(), "0")

        # A second call runs nothing; a larger grid runs only the new episodes.
        r = self.grid("--scans", "sceneA_00 sceneB_00", "--starts", "0 1", "--seeds", "1 2",
                      "--policies", "random", "--semantics", "oracle")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("8 already finished, 0 to run", r.stdout)
        self.assertEqual(len(self.calls_made()), 8)
        r = self.grid("--scans", "sceneA_00", "--starts", "0 1 2", "--seeds", "1 2",
                      "--policies", "random", "--semantics", "oracle")
        self.assertIn("grid: 6 episodes, 4 already finished, 2 to run", r.stdout)
        self.assertEqual(len(self.calls_made()), 10)

        # The manifest lists every expected episode once.
        with open(os.path.join(self.root, hs.MANIFEST_NAME)) as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(rows), 10)
        self.assertEqual(len({row["episode"] for row in rows}), 10)
        self.assertEqual(rows[0]["policy"], "random")

        # The summarizer reads the grid.
        episodes, paths, _ = hs.load_episodes([self.root])
        self.assertEqual(len(episodes), 10)
        self.assertEqual(hs.missing_episodes(hs.read_manifests([self.root]), paths), [])
        self.assertEqual(episodes[0]["exit_code"], 0)

    def test_failed_episode_is_counted_logged_and_retried(self):
        r = self.grid("--scans", "sceneA_00", "--starts", "0", "--seeds", "1 9",
                      "--policies", "random", "--semantics", "oracle", "--jobs", "2")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("FAILED sceneA_00__random__oracle__st0__s9", r.stdout)
        self.assertIn("finished 1 / 2 (ran 2, skipped 0), failed 1", r.stdout)
        self.assertIn("no result: sceneA_00__random__oracle__st0__s9", r.stdout)
        directory = os.path.join(self.root, "sceneA_00__random__oracle__st0__s9")
        with open(os.path.join(directory, "episode.log")) as f:
            log = f.read()
        self.assertIn("boom", log)                       # stderr is in the log
        self.assertIn("# exit 3", log)
        with open(os.path.join(directory, "exit_code")) as f:
            self.assertEqual(f.read().strip(), "3")
        # The summarizer lists it as missing.
        episodes, paths, _ = hs.load_episodes([self.root])
        missing = hs.missing_episodes(hs.read_manifests([self.root]), paths)
        self.assertEqual(len(episodes), 1)
        self.assertEqual([os.path.basename(m["dir"]) for m in missing],
                         ["sceneA_00__random__oracle__st0__s9"])
        rows = hs.summarize_groups(episodes, missing)
        self.assertEqual((rows[0]["n"], rows[0]["missing"]), (1, 1))
        # A rerun tries the failed episode again and nothing else.
        r = self.grid("--scans", "sceneA_00", "--starts", "0", "--seeds", "1 9",
                      "--policies", "random", "--semantics", "oracle")
        self.assertIn("1 already finished, 1 to run", r.stdout)
        self.assertEqual(self.calls_made().count("sceneA_00 0 9"), 2)
        self.assertEqual(self.calls_made().count("sceneA_00 0 1"), 1)

    def test_label_extra_arguments_models_and_dry_run(self):
        bank = os.path.join(self.tmp.name, "bank dir")
        r = self.grid("--scans", "sceneA_00", "--starts", "0", "--seeds", "1",
                      "--policies", "random greedy", "--semantics", "oracle bank",
                      "--bank-dir", bank, "--label", "q0.025", "--",
                      "--policy-set", "radius=2,name=two words")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("finished 4 / 4", r.stdout)
        directory = os.path.join(self.root, "sceneA_00__greedy__bank__st0__s1__q0.025")
        with open(os.path.join(directory, "sceneA_00_greedy_bank_st0_s1_q0.025.json")) as f:
            doc = json.load(f)
        self.assertEqual(doc["extra"], "radius=2,name=two words")   # passed through intact
        self.assertEqual(doc["bank"], bank)
        oracle = os.path.join(self.root, "sceneA_00__greedy__oracle__st0__s1__q0.025")
        with open(os.path.join(oracle, "sceneA_00_greedy_oracle_st0_s1_q0.025.json")) as f:
            self.assertEqual(json.load(f)["bank"], "")               # only the bank model gets it

        before = len(self.calls_made())
        r = self.grid("--scans", "sceneC_00", "--starts", "0", "--seeds", "1",
                      "--policies", "random", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("1 to run", r.stdout)
        self.assertEqual(len(self.calls_made()), before)
        self.assertFalse(os.path.isdir(os.path.join(self.root, "sceneC_00__random__oracle__st0__s1")))

    def test_grid_info_records_the_binary_and_the_switches(self):
        with open(self.config, "w") as f:
            f.write("budget:\n  path_length_m: 20.0\n  max_steps: 200\nepisode:\n"
                    "  start_panorama_frames: 4   # with a comment\n  no_goal_stop: true\n"
                    "sim:\n  free_space:\n    carve_no_return: false\n"
                    "    carve_max_range: true\n")
        r = self.grid("--scans", "sceneA_00", "--starts", "0", "--seeds", "1",
                      "--policies", "random", "--semantics", "oracle",
                      env_extra={"HELIX_SIM_GIT_HASH": "abc1234+dirty"})
        self.assertEqual(r.returncode, 0, r.stdout)
        info_path = os.path.join(self.root, "grid_info.json")
        with open(info_path) as f:
            info = json.load(f)
        self.assertEqual(len(info), 1)
        rec = info[0]
        self.assertEqual((rec["git_hash"], rec["git_dirty"], rec["git_hash_source"]),
                         ("abc1234", True, "environment"))
        with open(self.binary, "rb") as f:
            self.assertEqual(rec["binary_sha256"], hashlib.sha256(f.read()).hexdigest())
        with open(self.config, "rb") as f:
            self.assertEqual(rec["config_sha256"], hashlib.sha256(f.read()).hexdigest())
        # The time budget and the clock are not in this file: "" (the built-in
        # values of the first protocol).
        self.assertEqual(rec["config_protocol"],
                         {"max_steps": "200", "path_length_m": "20.0",
                          "time_s": "", "goal_overhead_s": "", "speed_m_s": "",
                          "yaw_rate_rad_s": "", "plan_time_s": "",
                          "start_panorama_frames": "4", "no_goal_stop": "true",
                          "carve_max_range": "true", "carve_no_return": "false"})
        self.assertEqual((rec["extra_arguments"], rec["label"], rec["jobs"]), ([], "", 4))
        self.assertEqual(rec["policies"], "random")
        # A second call appends a record with its own switches (quotes kept).
        r = self.grid("--scans", "sceneA_00", "--starts", "0", "--seeds", "1",
                      "--policies", "random", "--semantics", "oracle", "--label", "old",
                      "--", "--start-panorama", "1", "--policy-set", 'a="b c"')
        self.assertEqual(r.returncode, 0, r.stdout)
        with open(info_path) as f:
            info = json.load(f)
        self.assertEqual(len(info), 2)
        self.assertEqual(info[1]["label"], "old")
        self.assertEqual(info[1]["extra_arguments"],
                         ["--start-panorama", "1", "--policy-set", 'a="b c"'])
        self.assertNotEqual(info[1]["git_hash_source"], "environment")
        # A dry run writes no record.
        self.grid("--scans", "sceneA_00", "--policies", "random", "--dry-run")
        with open(info_path) as f:
            self.assertEqual(len(json.load(f)), 2)

    def test_argument_errors(self):
        r = self.grid("--scans", "sceneA_00", "--policies", "random", "--semantics", "bank")
        self.assertEqual(r.returncode, 2)
        self.assertIn("bank", r.stdout)
        r = self.grid("--policies", "random")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--scans", r.stdout)
        r = self.grid("--scans", "sceneA_00", "--policies", "random", "--jobs", "0")
        self.assertEqual(r.returncode, 2)
        r = self.grid("--scans", "sceneA_00", "--policies", "random", "--label", "a b")
        self.assertEqual(r.returncode, 2)
        # Paths can come from the environment.
        env = {"HELIX_SIM_RUNS_ROOT": self.root, "HELIX_SIM_BINARY": self.binary,
               "HELIX_SIM_CONFIG": self.config, "HELIX_SIM_SCANNET_ROOT": self.tmp.name,
               "HELIX_SIM_CACHE_ROOT": self.tmp.name, "FAKE_CALLS": self.calls,
               "PATH": os.environ.get("PATH", "")}
        r = subprocess.run(["bash", GRID, "--scans", "sceneA_00", "--starts", "0", "--seeds",
                            "1", "--policies", "random"], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("finished 1 / 1", r.stdout)

    def test_protocol_time_takes_the_second_config(self):
        """--protocol time runs with HELIX_SIM_CONFIG_TIME and records its
        budget and clock; --config wins over both variables."""
        time_config = os.path.join(self.tmp.name, "config_time.yaml")
        with open(time_config, "w") as f:
            f.write("budget:\n  time_s: 120.0\n  path_length_m: 0.0\n  max_steps: 400\n"
                    "motion:\n  frame_spacing_m: 0.5\n  goal_overhead_s: 2.12   # measured\n"
                    "  speed_m_s: 2.32\n  yaw_rate_rad_s: 2.35\n  plan_time_s: 0.0\n")
        env = {"HELIX_SIM_RUNS_ROOT": self.root, "HELIX_SIM_BINARY": self.binary,
               "HELIX_SIM_CONFIG": self.config, "HELIX_SIM_CONFIG_TIME": time_config,
               "HELIX_SIM_SCANNET_ROOT": self.tmp.name, "HELIX_SIM_CACHE_ROOT": self.tmp.name,
               "FAKE_CALLS": self.calls, "PATH": os.environ.get("PATH", "")}

        def run(*args, drop=()):
            used = {k: v for k, v in env.items() if k not in drop}
            return subprocess.run(["bash", GRID, "--scans", "sceneA_00", "--starts", "0",
                                   "--seeds", "1", "--policies", "random"] + list(args),
                                  env=used, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  universal_newlines=True)

        def config_of(label):
            """The --config of the command the driver logged for an episode."""
            log = os.path.join(self.root, "sceneA_00__random__oracle__st0__s1__" + label,
                               "episode.log")
            with open(log) as f:
                command = [line for line in f if line.startswith("# command:")][0]
            return command.split("--config ")[1].split(" ")[0]

        r = run("--protocol", "time", "--label", "t")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertEqual(config_of("t"), time_config)
        r = run("--label", "p")                      # the default: the first protocol
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertEqual(config_of("p"), self.config)
        r = run("--protocol", "path", "--label", "p2")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertEqual(config_of("p2"), self.config)
        r = run("--protocol", "time", "--config", self.config, "--label", "c")
        self.assertEqual(r.returncode, 0, r.stdout)  # --config wins
        self.assertEqual(config_of("c"), self.config)
        with open(os.path.join(self.root, "grid_info.json")) as f:
            info = json.load(f)
        self.assertEqual([rec["config"] for rec in info],
                         [time_config, self.config, self.config, self.config])
        self.assertEqual(info[0]["config_protocol"]["time_s"], "120.0")
        self.assertEqual(info[0]["config_protocol"]["path_length_m"], "0.0")
        self.assertEqual(info[0]["config_protocol"]["max_steps"], "400")
        self.assertEqual(info[0]["config_protocol"]["goal_overhead_s"], "2.12")
        self.assertEqual(info[0]["config_protocol"]["speed_m_s"], "2.32")
        self.assertEqual(info[0]["config_protocol"]["yaw_rate_rad_s"], "2.35")
        self.assertEqual(info[0]["config_protocol"]["plan_time_s"], "0.0")
        self.assertEqual(info[1]["config_protocol"]["time_s"], "")
        # Errors: an unknown protocol, and the time protocol without its file.
        r = run("--protocol", "clock")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--protocol wants path or time", r.stdout)
        r = run("--protocol", "time", "--label", "x", drop=("HELIX_SIM_CONFIG_TIME",))
        self.assertEqual(r.returncode, 2)
        self.assertIn("HELIX_SIM_CONFIG_TIME", r.stdout)


if __name__ == "__main__":
    unittest.main()
