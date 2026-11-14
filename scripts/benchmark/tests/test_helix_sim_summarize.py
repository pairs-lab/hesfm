#!/usr/bin/env python3
"""Tests of helix_sim_summarize.py and run_helix_sim_grid.sh on synthetic
result files (no dataset, no simulator binary)."""

import csv
import io
import json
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
        rows = hs.paired_differences(episodes, "helix_full", 500, 0)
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
            self.assertEqual(len(pairs), 3)
            self.assertEqual(pairs[0]["metric"], "cov_rate")
            self.assertEqual(pairs[0]["diff_mean"], "-0.200000")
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
            self.assertEqual(e1["extras"], {"drift_q_xy": 0.0125})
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


if __name__ == "__main__":
    unittest.main()
