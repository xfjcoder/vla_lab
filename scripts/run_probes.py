"""Stage 1c: run the robustness probes (probes.py) on the small VLA, 10 tasks x 5 episodes per suite and
probe. Physical probes need in-process (serial) envs, so their 10 tasks are split over 5 processes. Results
are merged into logs/probes/<suite>_<probe>_<level>.json; existing results are skipped.

    env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python scripts/run_probes.py --run runs/v3_224aug
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval_small import wilson  # noqa: E402
from probes import PHYSICAL  # noqa: E402

CONFIGS = [("light", 1.0),                                   # control: the physical path with no change
           ("camera", 0.05), ("camera", 0.1), ("camera", 0.2),
           ("light", 0.3), ("light", 1.8),
           ("objects", 0.03), ("objects", 0.06),
           ("noise", 0.05), ("noise", 0.1),
           ("paraphrase", 0.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v3_224aug")
    ap.add_argument("--suites", nargs="*", default=["libero_goal", "libero_spatial"])
    ap.add_argument("--out", default="logs/probes")
    ap.add_argument("--procs", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/parts", exist_ok=True)
    for suite in a.suites:
        for probe, level in CONFIGS:
            name = f"{suite}_{probe}_{level:g}"
            if os.path.exists(f"{a.out}/{name}.json"):
                continue
            t0 = time.time()
            groups = [list(range(i, 10, a.procs)) for i in range(a.procs)] if probe in PHYSICAL else [list(range(10))]
            procs = []
            for gi, tasks in enumerate(groups):
                part = f"{a.out}/parts/{name}_{gi}.json"
                cmd = [sys.executable, "eval_small.py", "--run", a.run, "--suite", suite, "--n", "5",
                       "--probe", probe, "--level", str(level), "--threads", str(max(1, 14 // len(groups))),
                       "--out", part, "--tasks", *map(str, tasks)]
                procs.append((subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                               stderr=open(part + ".log", "w")), part))
            for p, _ in procs:
                p.communicate(b"N\n")
            tasks = []
            for p, part in procs:
                assert p.returncode == 0, open(part + ".log").read()[-2000:]
                tasks += json.load(open(part))["tasks"]
            tasks.sort(key=lambda t: t["task_id"])
            K, N = sum(t["success"] for t in tasks), sum(t["n"] for t in tasks)
            lo, hi = wilson(K, N)
            summary = dict(run=a.run, suite=suite, probe=probe, level=level, success=K, n=N,
                           pc=round(100 * K / N, 1), ci95=[round(100 * lo, 1), round(100 * hi, 1)],
                           min=round((time.time() - t0) / 60, 1))
            json.dump(dict(summary=summary, tasks=tasks), open(f"{a.out}/{name}.json", "w"), indent=1)
            print(summary, [t["success"] for t in tasks], flush=True)


if __name__ == "__main__":
    main()
