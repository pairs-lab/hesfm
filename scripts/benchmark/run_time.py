#!/usr/bin/env python3
"""Time that every map needs to add one frame, for the run-time table of the paper.

    run_time.py [--rounds 6] [--threads 8] [--cores 0-15] [--sets rellis:00000 scannet:scene0304_00] [--live] [--out run_time.json]

Every round builds the map of each recording once with every method, with the settings of reproduce.sh and from
the network outputs that it wrote. The first method changes from round to round, so with six rounds every method
runs once at every position. A run waits until the processor is cool and no other program is busy, and it is
repeated when others used more than half a core. The time covers what the mapper does with a frame. It leaves out
reading the frame, projecting its points into the image and reading the finished map.

--live also runs the whole chain of HESFM on RELLIS-3D at the rate of its sensors, one image and one scan every
100 ms, from both in memory to the updated map. It needs a GPU and the dataset. The projection of the scan runs
beside the network, as in two nodes of a robot. At the end it times the reading of the risk for a planner.
"""
import argparse, glob, json, os, re, resource, subprocess, sys, tempfile, time

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")     # the idle threads of numpy and torch would take cores from the map
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
BIN = os.environ.get("BIN", os.path.join(PKG, "../../devel/lib/hesfm/hesfm_benchmark"))
METHODS = ["no_kernel", "s_bki", "s_bki_tuned", "ebs", "ebs_tuned", "hesfm"]
PERIOD = 0.1                                                          # between two scans of RELLIS-3D [s]


def temperature():
    """Hottest sensor of the processor in deg C, 0 if there is none."""
    zones = [z for z in glob.glob("/sys/class/thermal/thermal_zone*") if re.search("cpu|x86_pkg", open(z + "/type").read(), re.I)]
    return max([int(open(z + "/temp").read()) / 1000 for z in zones], default=0)


def others(run, *args):
    """What the function gives, and the cores that other programs used meanwhile."""
    def work():
        v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
        r = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        return (sum(v) - v[3] - v[4]) / os.sysconf("SC_CLK_TCK") - sum(x.ru_utime + x.ru_stime for x in r)     # without idle and disk
    start, before = time.time(), work()
    result = run(*args)
    return result, (work() - before) / (time.time() - start)


def alone(a, name, run, *args):
    """Runs the function while no other program is busy, on a cool processor, and again if one became busy meanwhile."""
    while True:
        start = time.time()
        while others(time.sleep, 1)[1] > 0.5 or (temperature() > a.cool and time.time() - start < 120):
            if time.time() - start > 3600:
                sys.exit(f"{name}: other programs were busy for an hour")
        result, cores = others(run, *args)
        if cores < 0.5:
            return result
        print(f"{name}: other programs used {cores:.1f} cores, once more", flush=True)


def map_frames(a, data, seq, method):
    """Time of every frame in ms, points per frame and cells of the map."""
    with tempfile.TemporaryDirectory() as folder:
        runs = os.path.join(folder, data)
        os.makedirs(runs)
        os.symlink(os.path.join(a.runs, data, "frames"), os.path.join(runs, "frames"))
        env = dict(os.environ, RUNS=folder, SEQS=seq, JOBS="1", THREADS=str(a.threads), PY=sys.executable)
        subprocess.run(["bash", os.path.join(HERE, "reproduce.sh"), data, method], env=env, check=True, stdout=subprocess.DEVNULL)
        frames = re.findall(r": (\d+) pts -> \d+ prims, ([\d.]+) ms, (\d+) cells", open(os.path.join(runs, method, seq + ".log")).read())
    return [float(f[1]) for f in frames], np.mean([int(f[0]) for f in frames]), int(frames[-1][2])


class Chain:
    """Image and scan of every fifth annotated frame, the network, and a map that stays alive."""

    def __init__(self, a, seq):
        sys.path.insert(0, os.path.dirname(HERE))
        from benchmark import rellis_lidar as rl
        from benchmark.rellis_precompute import DEFAULT_DATA_ROOT, EvidentialSegmenter, load_image_rgb, resolve_seq_dir
        folder = resolve_seq_dir(DEFAULT_DATA_ROOT, seq)
        self.a, self.rl, self.calib = a, rl, rl.load_sequence_calib(folder)
        self.frames = rl.list_image_frames(folder, annotated_only=True)[::5]
        self.images = [load_image_rgb(f.image) for f in self.frames]
        self.scans = [rl.load_scan(rl.scan_paths(folder, "os1", f.index)[0]) for f in self.frames]
        self.net = EvidentialSegmenter(os.path.join(PKG, f"checkpoints/edl_ff_f{seq[-1]}/last.pth"), "cuda:0", True, 0.5)
        points = np.concatenate([self.project(k)[0] for k in range(len(self.frames))])
        self.box = [*(points.min(0) - 2.0), *(points.max(0) + 2.0)]
        self.args = [BIN, "--frames", os.path.join(a.runs, "rellis/frames", seq), "--config", "config/benchmark_rellis.yaml", "--accumulate",
                     "--quiet", "--serve", ",".join(repr(float(v)) for v in self.box)]

    def project(self, k):
        g = self.rl.project_scan(self.calib, self.scans[k], self.frames[k].index, 0, 0.5)
        return (g["xyz_world"], g["origin"], *self.rl.pixel_indices(g["uv"], self.calib.img_w, self.calib.img_h))

    def run(self):
        """One drive. Per frame the ms for the network, the map and all from the moment when the frame is due, then the reading and the cells."""
        from concurrent.futures import ThreadPoolExecutor
        from benchmark.frame_format import write_frame
        program = subprocess.Popen(self.args, cwd=PKG, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   universal_newlines=True, env=dict(os.environ, OMP_NUM_THREADS=str(self.a.threads)))

        def ask(command):
            program.stdin.write(command + "\n")
            program.stdin.flush()
            answer = program.stdout.readline().split()
            assert answer and answer[0] == "ok", answer
            return answer

        rows, read = [], []
        with tempfile.TemporaryDirectory(dir="/dev/shm") as memory, ThreadPoolExecutor(1) as beside:
            for k in range(20):
                self.net.infer(self.images[k])
            begin = time.perf_counter() + 1
            for k, (frame, image) in enumerate(zip(self.frames, self.images)):
                due = begin + k * PERIOD
                time.sleep(max(0, due - time.perf_counter()))
                start, scan = time.perf_counter(), beside.submit(self.project, k)
                evidence = self.net.infer(image)
                xyz, origin, u, v = scan.result()
                evidence, seen = self.net.gather(evidence, u, v), time.perf_counter()
                write_frame(memory + "/frame", xyz, evidence, np.zeros(len(u), np.uint8), None, origin, frame.index, 0.0)
                cells = int(ask(f"frame {memory}/frame")[1])
                end = time.perf_counter()
                rows.append([seen - start, end - seen, end - due])
            for _ in range(5):
                start = time.perf_counter()
                ask(f"columns {self.box[2]} {self.box[5]} 2 {memory}/columns")
                read.append(time.perf_counter() - start)
            program.stdin.close()
            program.wait()
        return 1000 * np.array(rows), 1000 * np.mean(read), cells


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", default=["rellis:00000", "scannet:scene0304_00"], help="recordings as <dataset>:<sequence>")
    p.add_argument("--methods", nargs="*", default=METHODS)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--threads", type=int, default=8, help="threads of the map")
    p.add_argument("--cores", default="", help="cores to run on, for example 0-15 (default all)")
    p.add_argument("--cool", type=float, default=65, help="a run starts below this temperature in deg C, or after two minutes")
    p.add_argument("--runs", default=os.path.expanduser("~/hesfm_runs/paper"), help="folder with the network outputs of reproduce.sh")
    p.add_argument("--live", action="store_true", help="also run the whole chain at the rate of the sensors, for every RELLIS-3D recording of --sets")
    p.add_argument("--out", help="write the times into this JSON file")
    a = p.parse_args()
    sets, result = [s.split(":") for s in a.sets], {}
    for data, _ in sets:
        if not os.path.isdir(os.path.join(a.runs, data, "frames")):
            p.error(f"no network outputs of {data} in {a.runs}, run reproduce.sh {data} frames first")
    if a.cores:
        parts = [[int(c) for c in part.split("-")] for part in a.cores.split(",")]
        os.sched_setaffinity(0, {c for q in parts for c in range(q[0], q[-1] + 1)})
    times = {(d, m): [] for d, _ in sets for m in a.methods}
    for r in range(a.rounds if a.methods else 0):
        k = r % len(a.methods)
        for data, seq in sets:
            for m in a.methods[k:] + a.methods[:k]:
                t, points, cells = alone(a, f"{data} {m}", map_frames, a, data, seq, m)
                times[data, m].append(t)
                result.setdefault(data, {"sequence": seq, "frames": len(t), "points_per_frame": points, "maps": {}})["maps"][m] = {"cells": cells}
        print(f"round {r + 1} of {a.rounds} done", flush=True)
    if a.methods:
        print(f"\n{'dataset':<10s}{'method':<13s}{'mean':>8s}{'std':>7s}{'slowest':>9s}   ms per frame, std between the rounds")
    for (data, m), t in times.items():
        rounds, frame = np.mean(t, axis=1), np.mean(t, axis=0)        # a frame counts with its mean over the rounds
        q = {"ms": float(frame.mean()), "std": float(rounds.std(ddof=1)) if len(rounds) > 1 else 0.0,
             "slowest": float(frame.max()), "rounds": rounds.tolist()}
        result[data]["maps"][m].update(q)
        print(f"{data:<10s}{m:<13s}{q['ms']:8.1f}{q['std']:7.1f}{q['slowest']:9.0f}")
    for data, seq in sets if a.live else []:
        if data != "rellis":
            continue
        chain = Chain(a, seq)
        runs = [alone(a, "live", chain.run) for _ in range(a.rounds)]
        x, all_ms = np.stack([r[0] for r in runs]), 1000 * PERIOD      # run x frame x (network, map, all)
        q = {"sequence": seq, "runs": len(runs), "frames": x.shape[1], "network": float(x[..., 0].mean()), "map": float(x[..., 1].mean()),
             "ms": float(x[..., 2].mean()), "p99": float(np.percentile(x[..., 2], 99)), "slowest": float(x[..., 2].max()),
             "late": int((x[..., 2] > all_ms).sum()), "read": float(np.mean([r[1] for r in runs])), "cells": runs[0][2],
             "rounds": x[..., 2].mean(1).tolist(), "late_per_round": (x[..., 2] > all_ms).sum(1).tolist()}
        result.setdefault("live", {})[seq] = q
        print(f"\nlive {seq}, one image and one scan every {all_ms:.0f} ms, {q['runs']} runs of {q['frames']} frames\n"
              f"  network {q['network']:.1f} ms, map {q['map']:.1f}, all {q['ms']:.1f} (per run {' '.join('%.1f' % v for v in q['rounds'])}), "
              f"99 % below {q['p99']:.0f}, slowest {q['slowest']:.0f}, {q['late']} frames later than {all_ms:.0f} ms\n"
              f"  reading the risk of {q['cells']} cells {q['read']:.0f} ms")
    if a.out:
        json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
