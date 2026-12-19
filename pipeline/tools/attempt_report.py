"""Every insertion attempt of a session in tables and plots, from the 1 kHz logs in sessions/<s>/insert/<run>/.

  pipeline/sim_mujoco/.venv/bin/python pipeline/tools/attempt_report.py sessions/<s>              # every run
  pipeline/sim_mujoco/.venv/bin/python pipeline/tools/attempt_report.py sessions/<s> --run RUN    # one run

`pipeline insert` does the same after every run (--run). The logs are only read. Output in sessions/<s>/report/:
  attempts.csv     one row per attempt: settings, result, heights, forces, time
  lines.csv        one row per search line of an attempt: contact height, slide, deepest point
  touches.csv      the panel touches before the search (they give the panel's plane)
  z/<run>_a<k>.csv         height over time, 50 Hz
  plots/<run>_a<k>.png     height and forces over time (with matplotlib)
Heights in mm from the panel touched in that run, at the tip: positive above the panel, negative below.
CSV: semicolons and decimal commas.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

PHASES = {10: "move", 11: "tilt", 12: "descend", 13: "press on", 14: "settle", 15: "start", 16: "slide",
          17: "straighten", 18: "press in", 19: "release", 20: "lift", 21: "done", 22: "tare",
          23: "spiral", 24: "retry", 25: "over the hole", 26: "plunge", 27: "step over"}
SEARCH = (16, 25, 27)  # slide, over the hole, step over
COLS = ["time", "phase", "segment", "p_x", "p_y", "p_z", "r_x", "r_y", "p_d_z", "f_ext_fx", "f_ext_fy", "f_ext_fz"]


def load(path: Path) -> dict | None:
    with path.open() as f:
        head = f.readline().strip().split(",")
        try:
            a = np.loadtxt(f, delimiter=",", usecols=[head.index(c) for c in COLS], ndmin=2)
        except ValueError as e:  # a cut last line etc.
            print(f"{path}: {e}", file=sys.stderr)
            return None
    return {c: a[:, i] for i, c in enumerate(COLS)} if len(a) else None


def option(args: list, name: str, n: int = 1):
    """The last occurrence of a peg_search option (the one that counts)."""
    args = [str(v) for v in args]
    at = [i for i, v in enumerate(args) if v == name]
    if not at:
        return None if n == 1 else [None] * n
    vals = [float(v) for v in args[at[-1] + 1: at[-1] + 1 + n]]
    return vals[0] if n == 1 else vals


def forces(d: dict, slide_rad: float) -> np.ndarray:
    """Forces as in peg_search: the reading less the bias tracked in tare and tilt, 20 ms filter; [along, across, down]."""
    f = np.stack([d["f_ext_fx"], d["f_ext_fy"], d["f_ext_fz"]], 1)
    bias, filt, out = f[0].copy(), np.zeros(3), np.empty_like(f)
    follow = np.isin(d["phase"], (22, 11))
    dt = np.maximum(np.diff(d["time"], prepend=d["time"][0] - 0.001), 1e-4)
    for i in range(len(f)):
        if follow[i]:
            bias += (f[i] - bias) * min(1.0, dt[i] / 0.3)
        filt += ((f[i] - bias) - filt) * min(1.0, dt[i] / 0.02)
        out[i] = filt
    c, s = math.cos(slide_rad), math.sin(slide_rad)
    return np.stack([out[:, 0] * c + out[:, 1] * s, -out[:, 0] * s + out[:, 1] * c, -out[:, 2]], 1)


def reason(error: str | None) -> str:
    if not error:
        return ""
    table = (("rotation speed", "rotation speed guard"), ("User Stop", "User Stop"),
             ("TCP connection", "lost the connection to the robot"), ("server closed", "lost the connection to the robot"),
             ("UDP receive", "lost the connection to the robot"))
    for key, text in table:
        if key in error:
            return text
    if error.startswith("force limit"):
        phase = int(error.split("phase ")[1].split(",")[0])
        lateral = error.split("lateral ")[1]
        value, limit = float(lateral.split(" N")[0]), float(lateral.split("limit ")[1].split(")")[0])
        return f"{'side' if value >= limit else 'down'} force limit ({PHASES.get(phase, phase)})"
    return error


def process_run(run: Path, out: Path) -> dict | None:
    logs = sorted((p for p in run.glob("attempt_*.csv") if not p.name.endswith(".live.csv")),
                  key=lambda p: int(p.stem.split("_")[1]))
    if not (run / "plan.yaml").exists():
        return None
    plan = yaml.safe_load((run / "plan.yaml").read_text())
    summary = yaml.safe_load((run / "summary.yaml").read_text()) if (run / "summary.yaml").exists() else {}
    peck = json.loads((run / "peck.json").read_text()) if (run / "peck.json").exists() else {}
    plane = (summary or {}).get("plane") or peck.get("plane")
    rows = {"attempts": [], "lines": [], "touches": []}
    for i, p in enumerate(peck.get("touch_points") or [], 1):
        rows["touches"].append({"run": run.name, "touch": i, "x_mm": p[0] * 1e3, "y_mm": p[1] * 1e3,
                                   "panel_z_base_mm": p[2] * 1e3})
    args = [*plan["settings"].get("peg_search_options", []), *(plan["settings"].get("tilt_slide_args") or [])]
    slide = math.radians(float(plan["slide_dir_base_deg"]))
    radius = float(plan["lead"]["peg_radius_m"])
    for log in logs:
        k = int(log.stem.split("_")[1])
        d = load(log)
        js = log.with_suffix(".json")
        res = json.loads(js.read_text()) if js.exists() else {}
        if d is None:
            rows["attempts"].append({"run": run.name, "attempt": k, "result": "unreadable log", "log_1kHz": str(log)})
            continue
        pl = plane or res.get("plane")
        if pl is None:
            print(f"{log}: no panel plane", file=sys.stderr)
            continue
        (px, py, pz), (sx, sy) = pl["point"], pl["slope"]
        board = pz + sx * (d["p_x"] - px) + sy * (d["p_y"] - py)
        tip = (d["p_z"] - board) * 1e3
        goal = (d["p_d_z"] - board) * 1e3
        tilt = np.hypot(d["r_x"], d["r_y"])
        edge = tip - radius * np.sin(tilt) * 1e3
        f = forces(d, slide)
        t, ph, line = d["time"], d["phase"].astype(int), d["segment"].astype(int)
        search, contact = np.isin(ph, SEARCH), np.isin(ph, (13, 14))
        deepest = int(np.argmin(tip))
        outcomes = res.get("outcomes") or []
        inserted = bool(res.get("inserted"))
        name = f"{run.name}_a{k}"
        end = datetime.fromtimestamp(log.stat().st_mtime)
        limits, hold_limits = option(args, "--force-limit-search", 2), option(args, "--force-limit-hold", 2)
        first = np.flatnonzero(contact)
        mx = lambda v, m: float(np.max(v[m])) if m.any() else None
        rows["attempts"].append({
            "run": run.name, "attempt": k, "end": end.strftime("%Y-%m-%d %H:%M:%S"), "duration_s": float(t[-1] - t[0]),
            "result": "INSERTED" if inserted else "not inserted", "stop_reason": reason(res.get("error")),
            "search_lines": int(line.max()) + 1, "line_results": " ".join(outcomes),
            "z_start_mm": float(tip[0]),
            "z_first_contact_tip_mm": float(tip[first[0]]) if len(first) else None,
            "z_first_contact_edge_mm": float(edge[first[0]]) if len(first) else None,
            "z_lowest_tip_mm": float(tip[deepest]), "z_lowest_time_s": float(t[deepest]),
            "z_lowest_phase": PHASES.get(int(ph[deepest]), str(ph[deepest])),
            "z_end_mm": float(tip[-1]), "z_end_base_mm": float(d["p_z"][-1] * 1e3),
            "x_end_mm": float(d["p_x"][-1] * 1e3), "y_end_mm": float(d["p_y"][-1] * 1e3),
            "panel_z_base_mm": float(board[-1] * 1e3),
            "housing_height_mm": res["step_height_m"] * 1e3 if res.get("step_height_m") else None,
            "step_overs": res.get("step_overs"), "pin_stalls": res.get("pin_stalls"),
            "tilt_max_deg": float(np.degrees(tilt.max())),
            "force_down_search_mean_N": float(f[search, 2].mean()) if search.any() else None,
            "force_down_search_max_N": mx(f[:, 2], search),
            "force_side_search_max_N": mx(np.hypot(f[:, 0], f[:, 1]), search),
            "force_down_press_max_N": mx(f[:, 2], ph == 18),
            "set_tilt_deg": option(args, "--tilt-deg"), "set_press_N": option(args, "--press"),
            "set_hold_N": option(args, "--hold-force"), "set_limit_side_N": limits[0],
            "set_limit_down_N": limits[1], "set_limit_press_side_N": hold_limits[0],
            "set_limit_press_down_N": hold_limits[1], "set_max_rotation_rad_s": option(args, "--max-rot-speed"),
            "set_depth_mm": (option(args, "--insert-depth") or plan["settings"].get("tight_insert_depth_m", 0)) * 1e3,
            "tip_y_mm": plan["tip_offset_tcp_mm"][1], "log_1kHz": os.path.relpath(log, out.parent)})
        for n in np.unique(line):
            m = line == n
            c, s = m & contact, m & search
            if not (c.any() or s.any()):
                continue
            i0 = int(np.flatnonzero(c if c.any() else s)[0])
            along = d["p_x"] * math.cos(slide) + d["p_y"] * math.sin(slide)
            low = np.flatnonzero(m)[int(np.argmin(tip[m]))]
            rows["lines"].append({
                "run": run.name, "attempt": k, "line": int(n) + 1,
                "result": outcomes[n] if n < len(outcomes) else "interrupted",
                "t_contact_s": float(t[i0]), "z_contact_tip_mm": float(tip[i0]),
                "z_contact_edge_mm": float(edge[i0]),
                "slide_length_mm": float((along[s].max() - along[s].min()) * 1e3) if s.any() else None,
                "z_edge_slide_min_mm": float(edge[s].min()) if s.any() else None,
                "z_edge_slide_max_mm": float(edge[s].max()) if s.any() else None,
                "z_lowest_tip_mm": float(tip[low]), "x_lowest_mm": float(d["p_x"][low] * 1e3),
                "y_lowest_mm": float(d["p_y"][low] * 1e3), "force_down_max_N": mx(f[:, 2], s)})
        i = np.arange(0, len(t), 20)
        if i[-1] != len(t) - 1:
            i = np.append(i, len(t) - 1)  # the last sample: the state at the stop
        write(out / "z" / f"{name}.csv", [{
            "t_s": t[j], "phase": PHASES.get(int(ph[j]), str(ph[j])), "line": int(line[j]) + 1,
            "z_tip_mm": tip[j], "z_target_mm": goal[j], "z_edge_mm": edge[j], "z_tip_base_mm": d["p_z"][j] * 1e3,
            "panel_z_base_mm": board[j] * 1e3, "x_mm": d["p_x"][j] * 1e3, "y_mm": d["p_y"][j] * 1e3,
            "tilt_deg": math.degrees(tilt[j]), "force_along_N": f[j, 0], "force_across_N": f[j, 1],
            "force_down_N": f[j, 2]} for j in i], digits=4)
        plot(out / "plots" / f"{name}.png", rows["attempts"][-1], t[i], ph[i], tip[i], goal[i], edge[i], f[i])
    return rows


def plot(path: Path, row: dict, t, ph, tip, goal, edge, f) -> None:
    try:
        import matplotlib
    except ImportError:
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, height_ratios=(2, 1), layout="constrained")
    cut = np.flatnonzero(np.diff(ph)) + 1
    shade = {16: "#dbe9f6", 25: "#fde9c8", 26: "#fde9c8", 17: "#e9def2", 18: "#d9efd9"}
    used = {}
    for i0, i1 in zip(np.r_[0, cut], np.r_[cut, len(ph) - 1]):
        if int(ph[i0]) in shade:
            for ax in (a, b):
                h = ax.axvspan(t[i0], t[i1], color=shade[int(ph[i0])], lw=0)
            used.setdefault(PHASES[int(ph[i0])], h)
    a.axhline(0, color="#555555", lw=1)
    lines = [a.plot(t, goal, color="#9a9a9a", lw=1, label="controller target")[0],
             a.plot(t, edge, color="#d1701f", lw=1.2, label="lowest edge")[0],
             a.plot(t, tip, color="#1f5fa8", lw=1.6, label="tip centre")[0]]
    a.set_ylabel("height above the panel [mm]")
    a.legend(handles=lines, loc="upper right", fontsize=8, ncols=3)
    a.set_title(f"{row['run']}, attempt {row['attempt']}: {row['result']}"
                + (f", stop: {row['stop_reason']}" if row["stop_reason"] else "")
                + f"; lowest {row['z_lowest_tip_mm']:.2f} mm", fontsize=10, loc="left")
    b.plot(t, f[:, 2], color="#1f5fa8", lw=1.2, label="down")
    b.plot(t, np.hypot(f[:, 0], f[:, 1]), color="#b03a5b", lw=1.2, label="side")
    b.set_ylabel("force [N]")
    b.set_xlabel("time [s]")
    b.legend(loc="upper left", fontsize=8, ncols=2)
    for ax in (a, b):
        ax.grid(alpha=0.25)
        ax.margins(x=0)
        ax.spines[["top", "right"]].set_visible(False)
    if used:
        fig.legend(used.values(), used.keys(), loc="outside lower center", ncols=len(used), fontsize=8, frameon=False,
                   title="phase (background)", title_fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write(path: Path, rows: list[dict], digits: int = 3) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))

    def cell(v):
        if v is None:
            return ""
        return f"{float(v):.{digits}f}".replace(".", ",") if isinstance(v, (float, np.floating)) else v
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(keys)
        w.writerows([cell(r.get(k)) for k in keys] for r in rows)
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--run", help="only this run (its folder in insert/); the tables are put together from all runs")
    a = ap.parse_args()
    session = a.session.resolve()
    out = session / "report"
    parts = out / ".rows"
    parts.mkdir(parents=True, exist_ok=True)
    runs = [session / "insert" / a.run] if a.run else sorted(p for p in (session / "insert").iterdir() if p.is_dir())
    failed = 0
    with ProcessPoolExecutor(1 if a.run else 6) as pool:
        for run, job in [(run, pool.submit(process_run, run, out)) for run in runs]:
            try:
                rows = job.result()
            except Exception as e:  # one bad run does not stop the rest
                print(f"{run.name}: {type(e).__name__}: {e}", file=sys.stderr)
                failed += 1
                continue
            if rows is not None:
                (parts / f"{run.name}.json").write_text(json.dumps(rows, ensure_ascii=False))
    tables = [json.loads(p.read_text()) for p in sorted(parts.glob("*.json"))]
    for name in ("attempts", "lines", "touches"):
        write(out / f"{name}.csv", [r for tab in tables for r in tab[name]])
    print(f"report: {sum(len(tab['attempts']) for tab in tables)} attempts in {out / 'attempts.csv'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
