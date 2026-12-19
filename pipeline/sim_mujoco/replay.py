#!/usr/bin/env python3
"""Replays a real tilt-slide attempt in the MuJoCo simulation (2026-12-17): the same peg_search command (from the
insert's console log), the same start joint angles (the attempt's 1 kHz log, first row), the jack where the robot
found it. Output in out/<name>/: sim.csv (peg_search's log format), sim.live.csv, sim.truth.csv, sim.json (the result),
sim.txt (the console), scene.xml, params.json.

  .venv/bin/python -I replay.py --log ../../sessions/dc_2026-12-16/logs/25_insert.log --attempt 2 [--name x]
      [--params p.json] [--set key=value ...] [--max-time 200] [--f-noise 0.05]
"""
import argparse
import csv
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene  # noqa: E402

SESSION = HERE.parent.parent / "sessions" / "dc_2026-12-16"


def command_for(log: Path, attempt: int) -> tuple[list[str], Path]:
    """The attempt's peg_search tilt-slide arguments (after `peg_search`) and the run directory."""
    text = log.read_text(errors="replace")
    m = re.search(r"insert/(2026-\d\d-\d\d_\d+)", text)
    if not m:
        sys.exit(f"{log}: no insert run directory in it")
    run_dir = SESSION / "insert" / m.group(1)
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("$ peg_search tilt-slide") and f"/insert/attempt_{attempt}.csv" in line:
            return shlex.split(line[len("$ peg_search "):]), run_dir
    sys.exit(f"{log}: no tilt-slide command for attempt {attempt}")


def start_q(attempt_csv: Path) -> list[float]:
    with attempt_csv.open() as f:
        row = next(csv.DictReader(f))
    return [float(row[f"q{k}"]) for k in range(7)]


def option(args: list[str], name: str, n: int = 1):
    """The last occurrence's values (peg_search takes the last)."""
    out = None
    for i, a in enumerate(args):
        if a == name:
            out = args[i + 1:i + 1 + n]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--attempt", type=int, required=True)
    ap.add_argument("--name")
    ap.add_argument("--params", type=Path, help="scene parameters (JSON) over scene.DEFAULTS")
    ap.add_argument("--set", action="append", default=[], help="key=json_value over the params")
    ap.add_argument("--max-time", type=float, default=300.0)
    ap.add_argument("--f-noise", type=float, default=0.05)
    ap.add_argument("--f-drift", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fric-visible", type=float, default=1.0,
                    help="the share of the joint friction the force sensing sees as external (sim_dc --fric-visible)")
    ap.add_argument("--peg-arg", action="append", default=[], help="extra peg_search options (appended: they win)")
    a = ap.parse_args()

    peg, run_dir = command_for(a.log, a.attempt)
    real_csv = run_dir / f"attempt_{a.attempt}.csv"
    name = a.name or f"{run_dir.name}_a{a.attempt}"
    out = HERE / "out" / name
    out.mkdir(parents=True, exist_ok=True)
    params = dict(scene.DEFAULTS)
    if a.params:
        params.update(json.loads(a.params.read_text()))
    for kv in a.set:
        k, _, v = kv.partition("=")
        if k not in scene.DEFAULTS:
            sys.exit(f"--set: unknown parameter {k}")
        params[k] = json.loads(v)
    # The controller's tip and slide direction from the command (the true plug sits at the same tip unless set).
    tip = [float(option(peg, f)[0]) for f in ("--peg-axis-x", "--peg-axis-y", "--peg-tip-z")]
    if not any(kv.startswith("tip_in_hand=") for kv in a.set) and not (a.params and "tip_in_hand" in json.loads(a.params.read_text())):
        params["tip_in_hand"] = tip
    params["slide_dir_deg"] = float(option(peg, "--slide-dir-deg")[0])
    (out / "params.json").write_text(json.dumps(params, indent=1))
    tree = scene.build(params)
    tree.write(out / "scene.xml")

    # The console shows `peg_search tilt-slide <log> ...` (no robot address); the log path: sim_dc writes --out.
    assert peg[0] == "tilt-slide", peg[:2]
    peg = ["sim", "tilt-slide", str(out / "unused.csv")] + peg[2:]
    # --result: here (the last occurrence wins).
    peg += ["--result", str(out / "sim.json")] + a.peg_arg
    q = start_q(real_csv)
    cmd = [str(HERE / "build" / "sim_dc"), "--scene", str(out / "scene.xml"), "--out", str(out / "sim.csv"),
           "--q", *map(repr, q), "--max-time", str(a.max_time), "--f-noise", str(a.f_noise), "--f-drift",
           str(a.f_drift), "--seed", str(a.seed), "--fric-visible", str(a.fric_visible), "--", *peg]
    (out / "command.txt").write_text(shlex.join(cmd) + "\n")
    t0 = time.time()
    with (out / "sim.txt").open("w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    tail = (out / "sim.txt").read_text().splitlines()[-4:]
    print(f"{name}: exit {r.returncode}, {wall:.0f} s wall")
    print("\n".join("  " + t for t in tail))
    (out / "source.json").write_text(json.dumps({"log": str(a.log), "attempt": a.attempt, "real_csv": str(real_csv),
                                                 "real_json": str(run_dir / f"attempt_{a.attempt}.json"),
                                                 "wall_s": wall}, indent=1))


if __name__ == "__main__":
    main()
