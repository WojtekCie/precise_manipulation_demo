#!/usr/bin/env python3
"""Robot vs simulation, one attempt (2026-12-17): overlays from the two 1 kHz logs (peg_search's format) and their
.live.csv, written as a PNG and a metrics JSON next to the simulation.

  .venv/bin/python -I compare.py out/<name> [--png out/<name>/compare.png]

Panels (time from the attempt's start):
  1. the tip's height over the board plane (the run's own estimate, live.csv board_z) and its target;
  2. the phase (tilt_slide.h numbering, Polish names);
  3. the external force along the slide, across it and down (the force guard's filtered, tared values);
  4. top view: the tip's path in the hole's frame (x along the slide, y across), the hole where the robot seated it.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PHASES = {10: "move", 11: "tilt", 12: "descend", 13: "press on", 14: "settle", 15: "preload",
          16: "slide", 17: "straighten", 18: "press in", 19: "release", 20: "lift", 21: "done",
          22: "tare", 23: "spiral", 24: "retry", 25: "over the hole", 26: "plunge", 27: "step over"}
HOLE = (0.4670057894, -0.05841941999)


def read_live(path: Path) -> dict:
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if float(r["t"]) > 0]
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def read_log(path: Path, step: int = 10) -> dict:
    cols = ["time", "phase", "segment", "p_x", "p_y", "p_z", "p_d_x", "p_d_y", "p_d_z"]
    out = {c: [] for c in cols}
    with path.open() as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i % step:
                continue
            for c in cols:
                out[c].append(float(r[c]))
    return {c: np.array(v) for c, v in out.items()}


PLANE_P = (0.468571, -0.055160, 0.087598)
PLANE_S = (0.010051, -0.001666)


def live_from_log(log_path: Path, slide_deg: float) -> dict:
    """The run's live view; for runs before it existed (before 18:47) rebuilt from the 1 kHz log the way peg_search
    computes it: the force less a bias set at the first sample and followed in the tare and tilt phases, filtered
    over 20 ms; the board's height from the touches' plane (18:47)."""
    live = log_path.with_suffix(".live.csv")
    if live.exists():
        return read_live(live)
    cols = ["time", "phase", "p_x", "p_y", "p_z", "p_d_z", "f_ext_fx", "f_ext_fy", "f_ext_fz"]
    out = {k: [] for k in ("t", "phase", "tip_z_mm", "goal_z_mm", "board_z_mm", "along_n", "across_n", "down_n")}
    d = np.array([math.cos(math.radians(slide_deg)), math.sin(math.radians(slide_deg)), 0.0])
    a = np.cross([0.0, 0.0, 1.0], d)
    bias, filt, prev_t = None, np.zeros(3), None
    with log_path.open() as f:
        for i, r in enumerate(csv.DictReader(f)):
            t, ph = float(r["time"]), int(float(r["phase"]))
            fv = np.array([float(r["f_ext_fx"]), float(r["f_ext_fy"]), float(r["f_ext_fz"])])
            dt = 0.001 if prev_t is None else max(t - prev_t, 1e-4)
            prev_t = t
            if bias is None:
                bias = fv.copy()
            elif ph in (22, 11):
                bias += (fv - bias) * min(1.0, dt / 0.3)
            filt += ((fv - bias) - filt) * min(1.0, dt / 0.02)
            if i % 20:
                continue
            x, y = float(r["p_x"]), float(r["p_y"])
            out["t"].append(t)
            out["phase"].append(ph)
            out["tip_z_mm"].append(float(r["p_z"]) * 1e3)
            out["goal_z_mm"].append(float(r["p_d_z"]) * 1e3)
            out["board_z_mm"].append((PLANE_P[2] + PLANE_S[0] * (x - PLANE_P[0]) + PLANE_S[1] * (y - PLANE_P[1])) * 1e3)
            out["along_n"].append(float(filt @ d))
            out["across_n"].append(float(filt @ a))
            out["down_n"].append(float(-filt[2]))
    return {k: np.array(v) for k, v in out.items()}


def metrics(live: dict, log: dict, slide_deg: float) -> dict:
    ph = live["phase"]
    slide = np.isin(ph, [16, 25, 27])
    m = {"duration_s": float(log["time"][-1])}
    for k, name in (("along_n", "along"), ("across_n", "across"), ("down_n", "down")):
        v = live[k][slide] if slide.any() else np.zeros(1)
        m[f"{name}_slide_max_n"] = float(np.max(np.abs(v)))
        m[f"{name}_slide_p90_n"] = float(np.percentile(np.abs(v), 90))
    # Tip lag behind the target along the slide during the slide.
    d = np.array([math.cos(math.radians(slide_deg)), math.sin(math.radians(slide_deg))])
    sl = np.isin(log["phase"], [16])
    if sl.any():
        lag = (log["p_d_x"][sl] - log["p_x"][sl]) * d[0] + (log["p_d_y"][sl] - log["p_y"][sl]) * d[1]
        m["slide_lag_mm_median"] = float(np.median(lag) * 1e3)
        m["slide_lag_mm_p90"] = float(np.percentile(lag, 90) * 1e3)
    m["first_upright_s"] = float(live["t"][np.argmax(ph == 17)]) if (ph == 17).any() else None
    m["phase_time_s"] = {PHASES.get(int(p), str(int(p))): float(np.sum(ph == p) * 0.02) for p in np.unique(ph)}
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--png", type=Path)
    a = ap.parse_args()
    src = json.loads((a.run / "source.json").read_text())
    params = json.loads((a.run / "params.json").read_text())
    real_log = Path(src["real_csv"])
    runs = {"robot": (read_log(real_log), live_from_log(real_log, params["slide_dir_deg"]),
                      json.loads(Path(src["real_json"]).read_text())),
            "simulation": (read_log(a.run / "sim.csv"), read_live(a.run / "sim.live.csv"),
                          json.loads((a.run / "sim.json").read_text()))}
    slide_deg = params["slide_dir_deg"]
    d = np.array([math.cos(math.radians(slide_deg)), math.sin(math.radians(slide_deg))])
    across = np.array([-d[1], d[0]])
    colors = {"robot": "#1f5fbf", "simulation": "#d9541e"}
    fig, ax = plt.subplots(4, 1, figsize=(13, 15), gridspec_kw={"height_ratios": [3, 1.3, 3, 3]})
    out = {}
    for name, (log, live, res) in runs.items():
        c = colors[name]
        board = live["board_z_mm"]
        ok = board > 1
        ax[0].plot(live["t"][ok], (live["tip_z_mm"] - board)[ok], color=c, lw=1.2, label=f"{name}: tip")
        ax[0].plot(live["t"][ok], (live["goal_z_mm"] - board)[ok], color=c, lw=0.6, ls="--", alpha=0.7,
                   label=f"{name}: target")
        ax[1].step(live["t"], live["phase"], where="post", color=c, lw=1.2, label=name)
        ax[2].plot(live["t"], live["along_n"], color=c, lw=1.0, label=f"{name}: along")
        ax[2].plot(live["t"], live["across_n"], color=c, lw=0.8, ls=":", label=f"{name}: across")
        ax[2].plot(live["t"], -live["down_n"], color=c, lw=0.8, ls="--", alpha=0.6, label=f"{name}: -down")
        rel = np.stack([log["p_x"] - HOLE[0], log["p_y"] - HOLE[1]], axis=1)
        ax[3].plot(rel @ d * 1e3, rel @ across * 1e3, color=c, lw=0.8, label=name)
        out[name] = metrics(live, log, slide_deg)
        out[name].update({k: res.get(k) for k in ("outcomes", "inserted", "step_overs", "pin_stalls",
                                                    "upright_freezes", "error")})
    ax[0].set_ylabel("tip above the panel [mm]")
    ax[0].set_ylim(-9, 4)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].legend(ncol=4, fontsize=8)
    ax[0].set_title(f"{a.run.name}: robot vs simulation")
    ax[1].set_yticks(sorted(PHASES))
    ax[1].set_yticklabels([PHASES[k] for k in sorted(PHASES)], fontsize=7)
    ax[1].legend(fontsize=8)
    ax[2].set_ylabel("external force (filtered, tared) [N]")
    ax[2].axhline(5, color="gray", lw=0.5, ls="--")
    ax[2].axhline(-5, color="gray", lw=0.5, ls="--")
    ax[2].legend(ncol=3, fontsize=8)
    ax[2].set_xlabel("time [s]")
    for i in range(3):
        ax[i].grid(alpha=0.3)
    th = np.linspace(0, 2 * math.pi, 100)
    ax[3].plot(3.246 * np.cos(th), 3.246 * np.sin(th), color="k", lw=0.8)
    ax[3].plot(np.cos(th), np.sin(th), color="k", lw=0.5)
    ax[3].add_patch(plt.Rectangle((-4.3, -6.3), 8.6, 10.6, fill=False, lw=0.6, ls="--"))
    ax[3].set_aspect("equal")
    ax[3].set_xlabel("along the slide from the hole [mm]")
    ax[3].set_ylabel("across [mm]")
    ax[3].legend(fontsize=8)
    ax[3].grid(alpha=0.3)
    fig.tight_layout()
    png = a.png or a.run / "compare.png"
    fig.savefig(png, dpi=90)
    (a.run / "metrics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{png}")
    for name, m in out.items():
        print(f"{name:10s} {m.get('outcomes')} steps {m.get('step_overs')} stalls {m.get('pin_stalls')} "
              f"lag {m.get('slide_lag_mm_median', float('nan')):.2f} mm; along max {m['along_slide_max_n']:.1f} p90 "
              f"{m['along_slide_p90_n']:.1f}; across max {m['across_slide_max_n']:.1f}; down p90 {m['down_slide_p90_n']:.1f}")


if __name__ == "__main__":
    main()
