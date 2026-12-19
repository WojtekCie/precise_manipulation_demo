"""Live plot of the tilt search (2026-12-16, the DC-jack demo): the newest sessions/*/insert/*/*.live.csv that
peg_search writes at 50 Hz (heights of the tip, its target, the panel and the face's lowest point; the hole test's
depth; forces), redrawn 10 times a second in an OpenCV window. Switches to a newer attempt by itself.

  pose-refinement/.venv/bin/python pipeline/tools/live_plot.py            # live, the newest run
  pose-refinement/.venv/bin/python pipeline/tools/live_plot.py FILE.live.csv [--png OUT.png]   # one file
Keys: q quit, space pause, +/- the time window (default 30 s, 0 = all).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PHASES = {10: "move", 11: "tilt", 12: "descend", 13: "press on", 14: "settle", 15: "start", 16: "slide",
          17: "straighten", 18: "press in", 19: "release", 20: "lift", 21: "done", 22: "tare",
          23: "spiral", 24: "retry", 25: "funnel", 26: "plunge", 27: "step over"}
W, H = 1400, 900
BG, GRID, TXT = (30, 30, 30), (70, 70, 70), (220, 220, 220)
COL = {"tip": (80, 200, 255), "goal": (140, 140, 140), "board": (90, 230, 90), "lead": (255, 160, 60),
       "dip": (60, 120, 255), "along": (80, 200, 255), "across": (200, 120, 255), "down": (90, 230, 90)}


def newest_live() -> Path | None:
    files = list((ROOT / "sessions").glob("*/insert/*/*.live.csv"))
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def read(path: Path) -> dict | None:
    try:
        with path.open() as f:
            rows = [r for r in csv.reader(f)]
    except OSError:
        return None
    if len(rows) < 3:
        return None
    head, data = rows[0], [r for r in rows[1:] if len(r) == len(rows[0])]
    if not data:
        return None
    a = np.array(data, float)
    return {k: a[:, i] for i, k in enumerate(head)}


def panel(img, box, t, series, title, unit, t0, t1, hlines=()):
    x0, y0, x1, y1 = box
    cv2.rectangle(img, (x0, y0), (x1, y1), GRID, 1)
    cv2.putText(img, f"{title} [{unit}]", (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TXT, 1, cv2.LINE_AA)
    m = (t >= t0) & (t <= t1)
    vals = [v[m] for _, v, _ in series if np.any(m)] + [np.array([h for h, _, _ in hlines])]
    vals = np.concatenate([v[np.isfinite(v)] for v in vals if v.size]) if vals else np.array([0.0])
    lo, hi = (float(vals.min()), float(vals.max())) if vals.size else (0.0, 1.0)
    pad = max(0.1, 0.08 * (hi - lo))
    lo, hi = lo - pad, hi + pad
    sx = lambda tt: x0 + 60 + (tt - t0) / max(t1 - t0, 1e-6) * (x1 - x0 - 70)
    sy = lambda v: y1 - 10 - (v - lo) / (hi - lo) * (y1 - y0 - 40)
    for k in range(6):  # value grid
        v = lo + (hi - lo) * k / 5
        y = int(sy(v))
        cv2.line(img, (x0 + 60, y), (x1 - 10, y), GRID, 1)
        cv2.putText(img, f"{v:+.2f}", (x0 + 4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, TXT, 1, cv2.LINE_AA)
    for value, colour, label in hlines:
        y = int(sy(value))
        cv2.line(img, (x0 + 60, y), (x1 - 10, y), colour, 1, cv2.LINE_AA)
        cv2.putText(img, label, (x1 - 230, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    lx = x0 + 330
    for name, v, colour in series:
        ok = m & np.isfinite(v)
        pts = np.stack([sx(t[ok]), sy(v[ok])], 1).astype(np.int32) if np.any(ok) else None
        if pts is not None and len(pts) > 1:
            cv2.polylines(img, [pts], False, colour, 2, cv2.LINE_AA)
        last = v[m][-1] if np.any(m) else float("nan")
        cv2.putText(img, f"{name} {last:+.2f}", (lx, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
        lx += 260
    return sx


def draw(d: dict, name: str, window: float) -> np.ndarray:
    img = np.full((H, W, 3), BG, np.uint8)
    t = d["t"]
    t1 = float(t[-1])
    t0 = max(float(t[0]), t1 - window) if window > 0 else float(t[0])
    ref = float(np.median(d["board_z_mm"][np.isfinite(d["board_z_mm"])])) if np.any(d["board_z_mm"] != 0) else 0.0
    rel = lambda k: d[k] - ref
    sx = panel(img, (10, 40, W - 10, 470), t,
               [("tip", rel("tip_z_mm"), COL["tip"]), ("target", rel("goal_z_mm"), COL["goal"]),
                ("panel", rel("board_z_mm"), COL["board"]), ("lowest face point", rel("lead_z_mm"), COL["lead"])],
               "height above the panel", "mm", t0, t1, hlines=[(0.0, COL["board"], "panel (touches)")])
    panel(img, (10, 480, W - 10, 680), t, [("hole test depth", d["hole_dip_mm"], COL["dip"])],
          "drop (hole test)", "mm", t0, t1)
    panel(img, (10, 690, W - 10, H - 10), t,
          [("along", d["along_n"], COL["along"]), ("across", d["across_n"], COL["across"]),
           ("down", d["down_n"], COL["down"])], "forces", "N", t0, t1)
    # phase bands: a label at each change
    ph = d["phase"].astype(int)
    n = 0
    for i in range(len(ph)):
        if (i == 0 or ph[i] != ph[i - 1]) and t0 <= t[i] <= t1:
            x = int(sx(t[i]))
            cv2.line(img, (x, 40), (x, H - 10), (90, 90, 60), 1)
            cv2.putText(img, PHASES.get(ph[i], str(ph[i])), (x + 3, 440 + 14 * (n % 2)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (200, 200, 120), 1, cv2.LINE_AA)
            n += 1
    cv2.putText(img, f"{name}   t {t1:.1f} s   phase {PHASES.get(ph[-1], ph[-1])}, line {int(d['line'][-1]) + 1}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TXT, 1, cv2.LINE_AA)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="one .live.csv (default: follow the newest run)")
    ap.add_argument("--window", type=float, default=30.0, help="s shown (0: all)")
    ap.add_argument("--png", help="write the plot of FILE here and exit")
    a = ap.parse_args()
    if a.png:
        d = read(Path(a.file))
        if d is None:
            print(f"{a.file}: no data", file=sys.stderr)
            return 1
        cv2.imwrite(a.png, draw(d, Path(a.file).parent.name + "/" + Path(a.file).name, 0.0))
        print(f"wrote {a.png}")
        return 0
    cv2.namedWindow("DC plug insertion - live", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("DC plug insertion - live", W, H)
    window, paused, img = a.window, False, None
    while True:
        path = Path(a.file) if a.file else newest_live()
        if not paused:
            d = read(path) if path else None
            if d is not None:
                img = draw(d, path.parent.name + "/" + path.name, window)
            else:
                img = np.full((H, W, 3), BG, np.uint8)
                cv2.putText(img, "waiting for data (*.live.csv) ...", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, TXT, 2)
        cv2.imshow("DC plug insertion - live", img)
        key = cv2.waitKey(100) & 0xFF
        if key == ord("q") or cv2.getWindowProperty("DC plug insertion - live", cv2.WND_PROP_VISIBLE) < 1:
            return 0
        if key == ord(" "):
            paused = not paused
        elif key in (ord("+"), ord("=")):
            window = window * 2 if window > 0 else 30.0
        elif key == ord("-"):
            window = max(5.0, window / 2) if window > 0 else 30.0


if __name__ == "__main__":
    sys.exit(main())
