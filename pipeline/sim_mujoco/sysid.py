#!/usr/bin/env python3
"""System identification of the simulation (2026-12-17): CMA-ES over the scene's unknowns (the arm's joint friction,
the plug-panel friction, the grasp's compliance) so that replays of real tilt-slide attempts behave like the robot did.

The features, from the same files on both sides (peg_search's 1 kHz log, its live view, its result JSON):
  air_lag      the descent's lag behind its goal 2-4 mm above the panel, in the air (joint friction, vertical)
  flat_lag     the slide's lag on the flat panel, >= 8 mm before the hole (joint + contact friction, along)
  flat_along   the live along force there (the same tare logic as the robot's)
  flat_down    the live down force there
  rise         the tip's height on the jack's housing over its height on the panel (3-1 mm before the hole)
  first_stall  where the first stall (step-over) began, along the slide from the hole
  step_overs, pin_stalls, inserted (the result)

  .venv/bin/python -I sysid.py --runs 25_insert.log:2 [--gens 20] [--pop 16] [--max-time 100]
  .venv/bin/python -I sysid.py --features out/<run>         # the features of one replay against its robot run
Writes out/sysid/<tag>/{history.jsonl,best.json}.
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOGS = HERE.parent.parent / "sessions" / "dc_2026-12-16" / "logs"
HOLE = (0.4670057894, -0.05841941999)
PLANE_P = (0.468571, -0.055160, 0.087598)
PLANE_S = (0.010051, -0.001666)

# name: (default, low, high, log scale); the scene parameter it sets in to_scene().
SPACE = {
    "fl_j1": (0.3, 0.02, 1.5, True),
    "fl_j2": (0.6, 0.05, 2.0, True),
    "fl_j3": (0.5, 0.02, 1.5, True),
    "fl_j4": (0.5, 0.05, 2.0, True),
    "fl_j567": (0.3, 0.02, 1.0, True),
    "damp_scale": (1.0, 0.05, 5.0, True),
    "mu": (0.25, 0.05, 0.6, False),
    "grasp_k_rot": (0.4, 0.05, 3.0, True),
    "housing_h": (0.0006, 0.00047, 0.00075, False),  # caliper 2026-12-16: 0.47-0.75 mm
    "edge_round_r": (0.0003, 0.00005, 0.0004, False),
}
# feature: (weight, scale) -- error / scale, squared, weighted.
WEIGHTS = {
    "air_lag": (1.0, 0.3),
    "flat_lag": (1.0, 0.15),
    "flat_along": (0.5, 0.5),
    "flat_down": (0.5, 0.7),
    "rise": (1.0, 0.15),
    "first_stall": (0.5, 0.5),
    "step_overs": (0.5, 2.0),
    "pin_stalls": (0.5, 2.0),
    "inserted": (1.0, 1.0),
}


def to_scene(x: dict) -> dict:
    """The CMA parameters as scene.py parameters."""
    base_damp = [0.3, 0.3, 0.3, 0.3, 0.1, 0.1, 0.1]
    return {"joint_frictionloss": [x["fl_j1"], x["fl_j2"], x["fl_j3"], x["fl_j4"], x["fl_j567"], x["fl_j567"],
                                   x["fl_j567"] * 0.7],
            "joint_damping": [v * x["damp_scale"] for v in base_damp],
            "mu": x["mu"],
            "grasp_k_rot": [x["grasp_k_rot"]] * 3,
            "housing_h": x["housing_h"],
            "edge_round_r": x["edge_round_r"]}


def _read(path: Path, cols, step=1):
    out = {c: [] for c in cols}
    with path.open() as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i % step:
                continue
            for c in cols:
                out[c].append(float(r[c]))
    return {c: np.array(v) for c, v in out.items()}


def features(log_csv: Path, live_csv: Path, result_json: Path, slide_deg: float) -> dict:
    lg = _read(log_csv, ["time", "phase", "p_x", "p_y", "p_z", "p_d_x", "p_d_y", "p_d_z"], step=5)
    lv = _read(live_csv, ["t", "phase", "along_n", "across_n", "down_n"]) if live_csv.exists() else None
    res = json.loads(result_json.read_text())
    d = np.array([math.cos(math.radians(slide_deg)), math.sin(math.radians(slide_deg))])
    bz = PLANE_P[2] + PLANE_S[0] * (lg["p_x"] - PLANE_P[0]) + PLANE_S[1] * (lg["p_y"] - PLANE_P[1])
    h = (lg["p_z"] - bz) * 1e3
    x = ((lg["p_x"] - HOLE[0]) * d[0] + (lg["p_y"] - HOLE[1]) * d[1]) * 1e3
    ph = lg["phase"]
    f = {}
    air = (ph == 12) & (h > 2) & (h < 4)
    f["air_lag"] = float(np.median((lg["p_z"] - lg["p_d_z"])[air]) * 1e3) if air.sum() > 20 else None
    lag = ((lg["p_d_x"] - lg["p_x"]) * d[0] + (lg["p_d_y"] - lg["p_y"]) * d[1]) * 1e3
    flat = (ph == 16) & (x < -8)
    f["flat_lag"] = float(np.median(lag[flat])) if flat.sum() > 20 else None
    # The live view at 50 Hz: its own phase; the position from the 1 kHz log at the same time.
    # (no live view before 18:47: these features then only from the 1 kHz log's runs that have one)
    f["flat_along"] = f["flat_down"] = None
    if lv is not None:
        xi = np.interp(lv["t"], lg["time"], x)
        lflat = (lv["phase"] == 16) & (xi < -8)
        if lflat.sum() > 10:
            f["flat_along"] = float(np.median(lv["along_n"][lflat]))
            f["flat_down"] = float(np.median(lv["down_n"][lflat]))
    on = (ph == 16) & (x > -3) & (x < -1)
    f["rise"] = (float(np.median(h[on]) - np.median(h[flat]))) if on.sum() > 10 and flat.sum() > 20 else None
    stall = np.where((ph[1:] == 27) & (ph[:-1] != 27))[0]
    f["first_stall"] = float(x[stall[0]]) if len(stall) else None
    f["step_overs"] = res.get("step_overs")
    f["pin_stalls"] = res.get("pin_stalls")
    f["inserted"] = 1.0 if res.get("inserted") else 0.0
    f["outcomes"] = res.get("outcomes")
    return f


def real_features(log_name: str, attempt: int) -> tuple[dict, float, Path]:
    sys.path.insert(0, str(HERE))
    import replay
    peg, run_dir = replay.command_for(LOGS / log_name, attempt)
    slide = float(replay.option(peg, "--slide-dir-deg")[0])
    csv_p = run_dir / f"attempt_{attempt}.csv"
    return features(csv_p, csv_p.with_suffix(".live.csv"), run_dir / f"attempt_{attempt}.json", slide), slide, run_dir


def loss(real: dict, sim: dict) -> tuple[float, dict]:
    total, parts = 0.0, {}
    for k, (w, s) in WEIGHTS.items():
        r, v = real.get(k), sim.get(k)
        if r is None:
            continue
        e = 3.0 if v is None else (v - r) / s  # a feature the sim never reached: a fixed penalty
        parts[k] = round(float(w * e * e), 3)
        total += w * e * e
    return total, parts


def run_one(tag: str, name: str, log_name: str, attempt: int, scene_params: dict, max_time: float) -> Path:
    pfile = HERE / "out" / "sysid" / tag / f"{name}.params.json"
    pfile.write_text(json.dumps(scene_params))
    cmd = [sys.executable, "-I", str(HERE / "replay.py"), "--log", str(LOGS / log_name), "--attempt", str(attempt),
           "--name", f"sysid/{tag}/{name}", "--params", str(pfile), "--max-time", str(max_time)]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return HERE / "out" / "sysid" / tag / name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["25_insert.log:2"], help="console log:attempt (fit set)")
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--max-time", type=float, default=100.0)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--x0", type=Path, help="start from an earlier best.json's x (missing keys: the defaults)")
    ap.add_argument("--features", type=Path, help="print one replay's features against its robot run and stop")
    a = ap.parse_args()

    if a.features:
        src = json.loads((a.features / "source.json").read_text())
        params = json.loads((a.features / "params.json").read_text())
        real_csv = Path(src["real_csv"])
        r = features(real_csv, real_csv.with_suffix(".live.csv"), Path(src["real_json"]), params["slide_dir_deg"])
        s = features(a.features / "sim.csv", a.features / "sim.live.csv", a.features / "sim.json",
                     params["slide_dir_deg"])
        total, parts = loss(r, s)
        for k in r:
            print(f"  {k:12s} robot {r[k]!s:>34s}   sim {s.get(k)!s:>34s}   {parts.get(k, '')}")
        print(f"  loss {total:.2f}")
        return

    import cma
    runs = [(r.split(":")[0], int(r.split(":")[1])) for r in a.runs]
    reals = {r: real_features(*r)[0] for r in runs}
    for r, f in reals.items():
        print(f"robot {r}: {f}")
    names = list(SPACE)
    lo = np.array([SPACE[n][1] for n in names])
    hi = np.array([SPACE[n][2] for n in names])
    logs = np.array([SPACE[n][3] for n in names])

    def decode(z):  # z in [0, 1] per parameter (log or linear between the bounds)
        z = np.clip(z, 0.0, 1.0)
        v = np.where(logs, np.exp(np.log(lo) + z * (np.log(hi) - np.log(lo))), lo + z * (hi - lo))
        return dict(zip(names, map(float, v)))

    def encode(v):
        v = np.array([v[n] for n in names])
        return np.where(logs, (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)), (v - lo) / (hi - lo))

    out = HERE / "out" / "sysid" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    start = {n: SPACE[n][0] for n in names}
    if a.x0:
        start.update({k: v for k, v in json.loads(a.x0.read_text())["x"].items() if k in SPACE})
    x0 = encode(start)
    es = cma.CMAEvolutionStrategy(x0, a.sigma, {"popsize": a.pop, "bounds": [0, 1], "seed": 1, "verbose": -9})
    best = (math.inf, None)
    hist = (out / "history.jsonl").open("a")
    for gen in range(a.gens):
        zs = es.ask()
        cands = [decode(z) for z in zs]

        def evaluate(i):
            x = cands[i]
            total, detail = 0.0, {}
            for (log_name, att) in runs:
                run = run_one(a.tag, f"g{gen:02d}_{i:02d}_{log_name.split('_')[0]}a{att}", log_name, att,
                              to_scene(x), a.max_time)
                try:
                    sf = features(run / "sim.csv", run / "sim.live.csv", run / "sim.json",
                                  json.loads((run / "params.json").read_text())["slide_dir_deg"])
                except Exception as e:  # noqa: BLE001 -- a broken run is a bad candidate, not a stop
                    sf = {"error": str(e)}
                l, parts = loss(reals[(log_name, att)], sf)
                total += l
                detail[f"{log_name}:{att}"] = {"loss": round(l, 3), "parts": parts,
                                               "sim": {k: v for k, v in sf.items()}}
            return total, detail

        with ThreadPoolExecutor(a.workers) as ex:
            results = list(ex.map(evaluate, range(len(zs))))
        es.tell(zs, [r[0] for r in results])
        for i, (l, det) in enumerate(results):
            hist.write(json.dumps({"gen": gen, "i": i, "loss": l, "x": cands[i], "detail": det}) + "\n")
            if l < best[0]:
                best = (l, cands[i], det)
        hist.flush()
        gl = [r[0] for r in results]
        print(f"gen {gen:2d}: best {min(gl):7.2f} median {np.median(gl):7.2f} | overall {best[0]:.2f} "
              f"{ {k: round(v, 3) for k, v in best[1].items()} }", flush=True)
        (out / "best.json").write_text(json.dumps({"loss": best[0], "x": best[1], "scene": to_scene(best[1]),
                                                   "detail": best[2]}, indent=1))
    print(f"best: {out / 'best.json'}")


if __name__ == "__main__":
    main()
