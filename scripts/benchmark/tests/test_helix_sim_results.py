#!/usr/bin/env python3
"""Tests of helix_sim_results.py and helix_sim_check_hbf.py (no dataset, no binary)."""

import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import frame_format  # noqa: E402
import helix_sim_check_hbf as chk  # noqa: E402
import helix_sim_results as res  # noqa: E402


def result_text(wall, load, c_s="0.933897", path="/a/b.json"):
    """A result document in the layout helix_sim_benchmark writes."""
    return (
        '{\n'
        '  "tool": "helix_sim_benchmark", "format": 1, "subcommand": "replay-human",\n'
        '  "method": "human_replay", "scan": "scene0019_00", "split": "VAL",\n'
        '  "semantic_model": {"model": "oracle", "vacuity": 0.100000},\n'
        '  "provenance": {"git_hash": "abc", "seeds": {"depth_noise": 3}},\n'
        '  "budget": {"full_path_length": 4.0591, "stop_reason": "trajectory_end"},\n'
        '  "final": {"frames": 58, "path_length": 4.0591, "c_s": ' + c_s + ', "c_m": 0.91,\n'
        '    "k": 0.18, "cov_rate": 0.87, "ep_auc": 0.77, "miou": 0.97, "miou_observed": 0.98,\n'
        '    "miou_classes_present": 5, "acc": 0.98, "ece": 0.06, "brier_1mu": 0.01,\n'
        '    "auprc_vacuity": 0.5, "cells": 90888},\n'
        '  "aggregate": {"frames": 58, "cells": 90888},\n'
        '  "volatile": {"load_average_start": [' + load + ', 0.3, 0.2], "wall_seconds": ' + wall
        + ',\n     "ms": {"render": {"mean": 14.0, "max": 17.5}, "mapper": {"mean": 238.0}},\n'
        '     "paths": {"result": "' + path + '", "note": "a } brace and a \\" quote"}}\n'
        '}\n')


class StripVolatile(unittest.TestCase):
    def test_text_strip_keeps_the_rest_byte_for_byte(self):
        text = result_text("18.2", "0.54")
        stripped = res.strip_volatile_text(text)
        self.assertNotIn("volatile", stripped)
        self.assertNotIn("wall_seconds", stripped)
        doc = json.loads(stripped)                       # still valid JSON
        self.assertEqual(doc["final"]["frames"], 58)
        self.assertEqual(doc, res.strip_volatile(json.loads(text)))
        self.assertTrue(stripped.startswith('{\n  "tool": "helix_sim_benchmark"'))
        self.assertIn('"aggregate": {"frames": 58, "cells": 90888}', stripped)

    def test_step_lines(self):
        line = ('{"step": 0, "c_s": 0.19, "cells": 18883, '
                '"volatile": {"ms": {"render": 13.6, "mapper": 159.9}}}')
        self.assertEqual(res.strip_volatile_text(line), '{"step": 0, "c_s": 0.19, "cells": 18883}')
        two = line + "\n" + line.replace("13.6", "99.9") + "\n"
        self.assertEqual(res.strip_volatile_text(two).count("volatile"), 0)
        self.assertEqual(len(res.strip_volatile_text(two).splitlines()), 2)

    def test_nested_and_absent(self):
        self.assertEqual(res.strip_volatile({"a": 1, "volatile": {"t": 2},
                                             "b": [{"volatile": 3, "c": 4}]}),
                         {"a": 1, "b": [{"c": 4}]})
        self.assertEqual(res.strip_volatile_text('{"a": 1}'), '{"a": 1}')


class Compare(unittest.TestCase):
    def test_identical_apart_from_volatile(self):
        a = result_text("18.2", "0.54", path="/run1/x.json")
        b = result_text("19.9", "3.10", path="/run2/x.json")
        report = res.compare_texts(a, b)
        self.assertTrue(report["identical"])
        self.assertFalse(report["raw_identical"])
        self.assertIsNone(report["first_difference"])

    def test_a_metric_difference_is_found(self):
        a = result_text("18.2", "0.54")
        b = result_text("18.2", "0.54", c_s="0.933898")
        report = res.compare_texts(a, b)
        self.assertFalse(report["identical"])
        self.assertEqual(report["first_difference"]["line"], 7)
        self.assertIn("0.933897", report["first_difference"]["a"])
        self.assertIn("0.933898", report["first_difference"]["b"])

    def test_files_and_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            pa, pb, pc = (os.path.join(d, n) for n in ("a.json", "b.json", "c.json"))
            for p, t in ((pa, result_text("1.0", "0.1")), (pb, result_text("2.0", "0.2")),
                         (pc, result_text("1.0", "0.1", c_s="0.5"))):
                with open(p, "w", encoding="utf-8") as f:
                    f.write(t)
            self.assertEqual(res.main(["compare", pa, pb]), 0)
            self.assertEqual(res.main(["compare", pa, pc]), 1)
            # The changed metric can be ignored by its path.
            self.assertEqual(res.main(["compare", pa, pc, "--ignore", "final.c_s"]), 0)
            self.assertEqual(res.main(["compare", pa, pc, "--ignore", "final.c_m"]), 1)

    def test_structural_compare_ignores_paths_and_new_keys(self):
        old = {"final": {"c_s": 0.25, "list": [1, 2, {"x": 1}]}, "provenance": {"hash": "a"},
               "volatile": {"wall": 1.0}}
        new = {"final": {"c_s": 0.25, "list": [1, 2, {"x": 1, "added": 3}], "extra": True},
               "provenance": {"hash": "b"}, "layers": {"carve": False},
               "volatile": {"wall": 2.0}}
        a, b = json.dumps(old), json.dumps(new)
        # Strict: the provenance and every member only B has are differences.
        strict = res.compare_structural(a, b)
        self.assertFalse(strict["identical"])
        self.assertEqual(strict["num_differences"], 4)
        # Newer tool: new members are fine, the provenance is ignored.
        report = res.compare_structural(a, b, ignore=["provenance"], new_keys_ok=True)
        self.assertTrue(report["identical"])
        self.assertEqual(report["new_keys_in_b"], ["final.extra", "final.list[].added", "layers"])
        self.assertEqual(report["documents"], 1)
        # Not symmetric: a member only A has is always a difference.
        back = res.compare_structural(b, a, ignore=["provenance"], new_keys_ok=True)
        self.assertFalse(back["identical"])
        self.assertTrue(any("missing in B" in d for d in back["differences"]))
        # A changed value, a changed length and a changed type are found.
        for change in ({"c_s": 0.26, "list": [1, 2, {"x": 1}]}, {"c_s": 0.25, "list": [1, 2]},
                       {"c_s": "0.25", "list": [1, 2, {"x": 1}]}, {"c_s": 0.25, "list": 3}):
            other = dict(old, final=change)
            report = res.compare_structural(a, json.dumps(other), new_keys_ok=True)
            self.assertFalse(report["identical"], change)
            self.assertEqual(report["num_differences"], 1)
        # An ignored path that does not exist is not an error.
        self.assertTrue(res.compare_structural(a, a, ignore=["no.such.path", "final.c_s.x"])
                        ["identical"])

    def test_structural_compare_of_json_lines(self):
        lines_a = [json.dumps({"step": i, "c_s": 0.1 * i, "volatile": {"ms": i}}) for i in range(4)]
        lines_b = [json.dumps({"step": i, "c_s": 0.1 * i, "map": {"cells": i},
                               "volatile": {"ms": 9}}) for i in range(4)]
        report = res.compare_structural("\n".join(lines_a) + "\n", "\n".join(lines_b) + "\n",
                                        new_keys_ok=True)
        self.assertTrue(report["identical"])
        self.assertEqual(report["documents"], 4)
        self.assertEqual(report["new_keys_in_b"], ["map"])
        lines_b[2] = json.dumps({"step": 2, "c_s": 0.21, "map": {"cells": 2}})
        report = res.compare_structural("\n".join(lines_a), "\n".join(lines_b), new_keys_ok=True)
        self.assertFalse(report["identical"])
        self.assertTrue(report["differences"][0].startswith("line 3: c_s"))
        # A missing line is a difference.
        report = res.compare_structural("\n".join(lines_a), "\n".join(lines_a[:3]))
        self.assertFalse(report["identical"])


class Table(unittest.TestCase):
    def test_row_and_format(self):
        row = res.row_of(json.loads(result_text("18.2", "0.54")))
        self.assertEqual(row["scan"], "scene0019_00")
        self.assertEqual(row["model"], "oracle")
        self.assertEqual(row["seed"], 3)
        self.assertEqual(row["frames"], 58)
        self.assertAlmostEqual(row["c_s"], 0.933897)
        self.assertAlmostEqual(row["ms_mapper"], 238.0)
        self.assertIsNone(row["ms_snapshot"])            # absent stage
        self.assertAlmostEqual(row["load_start"], 0.54)
        table = res.format_table([row])
        header, line = table.splitlines()
        self.assertEqual(header.split("\t"), list(res.COLUMNS))
        cells = dict(zip(header.split("\t"), line.split("\t")))
        self.assertEqual(cells["c_s"], "0.9339")
        self.assertEqual(cells["path_m"], "4.06")
        self.assertEqual(cells["ms_mapper"], "238.0")
        self.assertEqual(cells["ms_snapshot"], "-")
        self.assertEqual(cells["stop"], "trajectory_end")

    def test_table_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "r.json")
            with open(p, "w", encoding="utf-8") as f:
                f.write(result_text("1.0", "0.1"))
            out = os.path.join(d, "t.tsv")
            self.assertEqual(res.main(["table", p, "--tsv", out]), 0)
            with open(out, "r", encoding="utf-8") as f:
                self.assertEqual(len(f.read().splitlines()), 2)


class CheckHbf(unittest.TestCase):
    def test_stock_argv(self):
        cmd = ("hesfm_benchmark --frames '/tmp/my frames' --config 'c.yaml' --accumulate "
               "--set 'functional.obstacle_classes=[0,2,3]'")
        argv = chk.stock_argv(cmd, "/bin/hb", "/r.json", "/dump")
        self.assertEqual(argv[0], "/bin/hb")
        self.assertEqual(argv[1:3], ["--frames", "/tmp/my frames"])
        self.assertIn("functional.obstacle_classes=[0,2,3]", argv)
        self.assertEqual(argv[-5:], ["--out", "/r.json", "--dump-map", "/dump", "--quiet"])
        with self.assertRaises(ValueError):
            chk.stock_argv("rm -rf /", "/bin/hb", "/r.json", "/dump")

    def test_compare_maps_ignores_row_order(self):
        header = "x,y,z,label,conf,vacuity,conflict,f_trav,f_obs,nav_cost\n"
        rows = ["0.025,0.025,0.025,1,0.9,0.1,0,1,0,0", "0.075,0.025,0.025,0,0.8,0.1,0,0,1,100"]
        with tempfile.TemporaryDirectory() as d:
            a, b, c = (os.path.join(d, n) for n in ("a.csv", "b.csv", "c.csv"))
            with open(a, "w", encoding="utf-8") as f:
                f.write(header + "\n".join(rows) + "\n")
            with open(b, "w", encoding="utf-8") as f:
                f.write(header + "\n".join(reversed(rows)) + "\n")
            with open(c, "w", encoding="utf-8") as f:
                f.write(header + rows[0] + "\n" + rows[1].replace("100", "90") + "\n")
            self.assertTrue(chk.compare_maps(a, b)["identical"])
            diff = chk.compare_maps(a, c)
            self.assertFalse(diff["identical"])
            self.assertEqual(diff["first_difference"]["row"], 1)
            with open(c, "w", encoding="utf-8") as f:
                f.write("not a map\n")
            with self.assertRaises(ValueError):
                chk.compare_maps(a, c)

    def test_check_frames_reads_the_hbf_contract(self):
        c = 37
        with tempfile.TemporaryDirectory() as d:
            entries = []
            for k, n in enumerate((4, 0, 3)):
                alpha = np.ones((n, c), np.float32)
                gt = (np.arange(n) % 5).astype(np.uint8)
                alpha[np.arange(n), gt] = 334.0
                frame_format.write_frame(os.path.join(d, frame_format.frame_filename(k)),
                                         np.zeros((n, 3), np.float32), alpha, gt, None,
                                         (0.0, 0.0, 1.2), k, 0.5 * k)
                entries.append({"file": frame_format.frame_filename(k), "index": k, "n": n})
            index = frame_format.make_index("scene0019_00", "sim_depth", c,
                                            [f"c{i}" for i in range(c)], "oracle", entries,
                                            is_oracle=True)
            frame_format.write_index(d, index)
            report = chk.check_frames(d, expect_vacuity=0.1)
            self.assertEqual(report["frames"], 3)
            self.assertEqual(report["points"], 7)
            self.assertEqual(report["problems"], [])
            self.assertAlmostEqual(report["vacuity_min"], 0.1)
            self.assertTrue(chk.check_frames(d, expect_vacuity=0.2)["problems"])
            # A label the alpha does not peak on is reported for oracle frames.
            alpha = np.ones((2, c), np.float32)
            alpha[:, 3] = 334.0
            frame_format.write_frame(os.path.join(d, frame_format.frame_filename(0)),
                                     np.zeros((2, 3), np.float32), alpha,
                                     np.array([3, 4], np.uint8), None, (0, 0, 0), 0, 0.0)
            problems = chk.check_frames(d)["problems"]
            self.assertTrue(any("header differs" in p for p in problems))


if __name__ == "__main__":
    unittest.main()
