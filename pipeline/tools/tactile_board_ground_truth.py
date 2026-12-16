#!/usr/bin/env python3
"""Touch-only ground-truth board pose (T_base_board) per session, without any vision.

In-plane pose (x, y, yaw): rigid fit of CAD hole centres to tactile hole centres (circle fit of
the wall touches after insertion; round-slot d_tcp correction as in refine_multipose_calibration).
Arm-angle != 0 runs are dropped, repeated fits of one hole are averaged, round holes weigh
sigma 0.15 mm, other shapes 0.30 mm, Huber loss at 0.45 mm.

Out-of-plane: the board lies on the same table every session. One table plane
z = a x + b y + c_k (shared slope, per-session offset) is fitted to the surface touches of the
sessions whose touches cover the board widely; roll/pitch of every session come from that shared
slope, its height from its own surface touches (run means). A session without surface touches takes
the offset of the session recorded the same day (flagged in the output).

Frame: calibrated panda_link0 (session calibration.json joint offsets), board origin at the bottom
face centre, top surface z = 0.025 m.

Run:
    /home/bartek/pose-refinement/.venv/bin/python pipeline/tools/tactile_board_ground_truth.py OUT_DIR
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(TOOLS_DIR.parent))

import refine_multipose_calibration as R  # noqa: E402
from board_pipeline import panda  # noqa: E402

SESSIONS = R.SESSIONS_ROOT
HOLES = yaml.safe_load(R.HOLES_YAML.read_text())["holes"]
GRASPS = yaml.safe_load(R.GRASPS_YAML.read_text())
SURF_Z = R.SURF_Z

ELIGIBLE = ["board_pose1", "board_pose2", "2026-12-09_eye_in_hand_2", "mnet_1", "mnet_2", "mnet_4",
            "mnet_5", "mnet_official_1", "mnet_official_2", "mnet_rehearsal_4"]
# Surface touches spread over most of the board (SD >= ~20 mm in both axes): define the table plane.
PLANE_SESSIONS = ["mnet_1", "mnet_2", "mnet_4", "mnet_5", "mnet_official_2", "mnet_rehearsal_4"]
# Session without surface touches -> height offset borrowed from the same-day session.
Z_FROM = {"board_pose2": "board_pose1"}

SIGMA_ROUND_MM = 0.15
SIGMA_OTHER_MM = 0.30
HUBER_MM = 0.45


def dq_of(session: str) -> np.ndarray:
    c = json.loads((SESSIONS / session / "calibration.json").read_text())["joint_offsets_rad"]
    return np.array([c[n] for n in panda.JOINT_NAMES])


def load_holes(session: str) -> tuple[list[dict], list[str]]:
    sdir = SESSIONS / session
    dq = dq_of(session)
    raw, dropped = [], []
    for rdir in sorted((sdir / "insert").glob("20*")):
        if not (rdir / "summary.yaml").exists():
            continue
        plan = yaml.safe_load((rdir / "plan.yaml").read_text())
        summ = yaml.safe_load((rdir / "summary.yaml").read_text())
        fnd = summ.get("found") or {}
        if "wall touches" not in str(fnd.get("source", "")):
            continue
        hole = plan["hole"]
        if abs(float(plan.get("arm_angle_deg") or 0.0)) >= 1.0:
            dropped.append(f"{hole} ({rdir.name}, arm angle {plan['arm_angle_deg']} deg)")
            continue
        shape = HOLES[hole]["shape"]
        tip = np.asarray(summ["release"]["tip_offset_tcp_m"], float)
        R_tcp = np.asarray(summ["release"]["tip_pose"], float).reshape(4, 4)[:3, :3]
        lr = json.loads((rdir / "lift_release.json").read_text())
        q = np.asarray(lr["start_q"], float)
        pose_p = np.asarray(lr["start_pose"], float).reshape(4, 4)[:3, 3]
        if np.linalg.norm((panda.fk(q + dq, "panda_hand_tcp") @ np.r_[tip, 1.0])[:3] - pose_p) > 1e-4:
            raise RuntimeError(f"{rdir}: start_q does not match start_pose under the session calibration")
        xy = np.asarray(fnd["found_xy"], float)
        if shape != "l_shape":
            xy = xy + (R_tcp @ R.D_TCP_SYMMETRIC)[:2]
        touches = (summ.get("centre") or {}).get("touches") or []
        z = float(np.mean([t["tip"][2] for t in touches])) if touches else 0.0
        raw.append({"hole": hole, "shape": shape, "p": np.r_[xy, z], "run": rdir.name,
                    "source": fnd["source"]})
    by_hole = defaultdict(list)
    for h in raw:
        by_hole[h["hole"]].append(h)
    holes = []
    for hole, hs in by_hole.items():
        holes.append({"hole": hole, "shape": hs[0]["shape"], "p": np.mean([h["p"] for h in hs], axis=0),
                      "n": len(hs), "runs": [h["run"] for h in hs],
                      "cad": R.hole_cad_board(HOLES, GRASPS, hole),
                      "sigma": (SIGMA_ROUND_MM if hs[0]["shape"] == "round" else SIGMA_OTHER_MM) * 1e-3})
    return holes, dropped


def load_touches(session: str) -> list[dict]:
    f = SESSIONS / session / "insert" / "board_heights.yaml"
    if not f.exists():
        return []
    return [{"xy": np.asarray(t["xy"], float), "z": float(t["z"]), "run": t["run"]}
            for t in (yaml.safe_load(f.read_text()) or {}).get("touches", [])]


def fit_table_plane(touches_by_session: dict[str, list[dict]]) -> tuple[float, float, dict, np.ndarray]:
    names = list(touches_by_session)
    rows, zs = [], []
    for k, s in enumerate(names):
        for t in touches_by_session[s]:
            r = np.zeros(2 + len(names))
            r[:2] = t["xy"]
            r[2 + k] = 1.0
            rows.append(r)
            zs.append(t["z"])
    A, z = np.array(rows), np.array(zs)
    sol, *_ = np.linalg.lstsq(A, z, rcond=None)
    res = z - A @ sol
    cov = np.linalg.inv(A.T @ A) * (res @ res) / (len(z) - A.shape[1])
    return float(sol[0]), float(sol[1]), dict(zip(names, sol[2:])), cov[:2, :2]


def tilt_rotation(a: float, b: float) -> np.ndarray:
    n = np.array([-a, -b, 1.0])
    n /= np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, n)
    s, c = np.linalg.norm(v), float(z @ n)
    if s < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def rotz(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def board_from(params: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    yaw, tx, ty = params
    Rb = tilt_rotation(a, b) @ rotz(yaw)
    n = Rb[:, 2]
    # top surface centre p = t + 0.025 n must lie on z = a x + b y + c
    # (tz + 0.025 n_z) = a (tx + 0.025 n_x) + b (ty + 0.025 n_y) + c
    tz = a * (tx + SURF_Z * n[0]) + b * (ty + SURF_Z * n[1]) + c - SURF_Z * n[2]
    T = np.eye(4)
    T[:3, :3] = Rb
    T[:3, 3] = [tx, ty, tz]
    return T


def hole_residuals(T: np.ndarray, holes: list[dict]) -> np.ndarray:
    Ti = np.linalg.inv(T)
    return np.array([(Ti @ np.r_[h["p"], 1.0])[:2] - h["cad"][:2] for h in holes])


def solve_session(holes: list[dict], a: float, b: float, c: float, B_init: np.ndarray) -> dict:
    yaw0 = math.atan2(B_init[1, 0], B_init[0, 0])
    x0 = np.array([yaw0, B_init[0, 3], B_init[1, 3]])
    sig = np.repeat([h["sigma"] for h in holes], 2)

    def fun(v):
        return hole_residuals(board_from(v, a, b, c), holes).ravel() / sig

    # residuals are in units of sigma; Huber knee at HUBER_MM for the 0.30 mm-sigma holes
    sol = least_squares(fun, x0, loss="huber", f_scale=HUBER_MM / SIGMA_OTHER_MM, x_scale=[1e-3, 1e-3, 1e-3])
    T = board_from(sol.x, a, b, c)
    J = sol.jac
    r = fun(sol.x)
    dof = max(1, len(r) - 3)
    s2 = max(1.0, float(r @ r) / dof)
    cov = np.linalg.pinv(J.T @ J) * s2
    return {"T": T, "cov_yaw_xy": cov, "res_mm": hole_residuals(T, holes) * 1e3, "dof": len(r) - 3}


def fmt_T(T: np.ndarray) -> str:
    return "\n".join(" ".join(f"{v: .9f}" for v in row) for row in T)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()

    touches = {s: load_touches(s) for s in ELIGIBLE}
    a, b, c_plane, cov_ab = fit_table_plane({s: touches[s] for s in PLANE_SESSIONS})
    sd_slope = np.sqrt(np.diag(cov_ab))

    summary = {}
    for s in ELIGIBLE:
        holes, dropped = load_holes(s)
        # per-session height offset from run means (touches within one run are correlated)
        z_note = ""
        src = s
        if not touches[s]:
            src = Z_FROM[s]
            z_note = f"no surface touches; height offset taken from {src} (same day)"
        runs = defaultdict(list)
        for t in touches[src]:
            runs[t["run"]].append(t["z"] - a * t["xy"][0] - b * t["xy"][1])
        run_means = np.array([np.mean(v) for v in runs.values()])
        c = float(run_means.mean())
        z_sd_mm = float(run_means.std(ddof=1) / math.sqrt(len(run_means)) * 1e3) if len(run_means) > 1 else None
        all_off = np.array([t["z"] - a * t["xy"][0] - b * t["xy"][1] for t in touches[s]])
        B_init = np.asarray(json.loads((SESSIONS / s / "board_pose.json").read_text())["T_base_board"], float)
        out = solve_session(holes, a, b, c, B_init)
        T = out["T"]
        sd = np.sqrt(np.diag(out["cov_yaw_xy"]))
        roll = math.atan2(T[2, 1], T[2, 2])
        pitch = -math.asin(T[2, 0])

        lines = [
            f"# Ground truth T_base_board (4x4 homogeneous matrix, metres) for {s}",
            "# Frame: calibrated panda_link0 (calibration.json joint_offsets_rad applied).",
            "# Board frame: origin at the board bottom-face centre, z up, top surface at z = 0.025 m",
            "#   (hole positions: NIST task board CAD).",
            "# Method: touch only, no vision. x, y, yaw: rigid fit of CAD hole centres to tactile hole",
            "#   centres (peg wall touches after insertion); height: this session's board-top touches;",
            f"#   roll/pitch: table plane shared by the sessions {', '.join(PLANE_SESSIONS)}",
            f"#   (slope dz/dx {a*1e3:+.3f} mrad, dz/dy {b*1e3:+.3f} mrad, +-{sd_slope[0]*1e3:.2f}/{sd_slope[1]*1e3:.2f}).",
            f"# Holes used ({len(holes)}), board-frame residual x, y [mm]:",
        ]
        for h, rr in zip(holes, out["res_mm"]):
            rep = f" (mean of {h['n']} runs)" if h["n"] > 1 else ""
            lines.append(f"#   {h['hole']:<18} {rr[0]:+.3f} {rr[1]:+.3f}{rep}")
        rms = float(np.sqrt(np.mean(np.sum(out["res_mm"] ** 2, axis=1))))
        lines.append(f"#   2D RMS {rms:.3f} mm")
        if dropped:
            lines.append(f"# Dropped (arm angle != 0): {'; '.join(dropped)}")
        if touches[s]:
            lines.append(f"# Board-top touches: {len(all_off)} in {len(runs)} runs; residual to the plane "
                         f"through them: SD {all_off.std()*1e3:.3f} mm")
        else:
            lines.append(f"# Board-top touches: none. {z_note}; height is an assumption, treat z, and")
            lines.append("#   any metric depending on it, as low confidence.")
        z_txt = f"{z_sd_mm:.2f}" if z_sd_mm is not None else "n/a (1 run)"
        lines += [
            f"# 1-sigma (statistical): yaw {math.degrees(sd[0])*60:.2f} arcmin, x {sd[1]*1e3:.3f} mm, "
            f"y {sd[2]*1e3:.3f} mm, z {z_txt} mm",
            f"# roll {math.degrees(roll):+.4f} deg, pitch {math.degrees(pitch):+.4f} deg, "
            f"yaw {math.degrees(math.atan2(T[1,0], T[0,0])):+.4f} deg",
            "# Note: parse directly with numpy.loadtxt().",
            fmt_T(T),
        ]
        d = args.out_dir / s
        d.mkdir(parents=True, exist_ok=True)
        (d / "ground_truth_board_pose.txt").write_text("\n".join(lines) + "\n")
        summary[s] = {"holes": len(holes), "rms_mm": rms, "c_mm": c * 1e3, "z_sd_mm": z_sd_mm,
                      "c_plane_mm": c_plane.get(s, float("nan")) * 1e3, "T": T}
        print(f"{s:26s} holes={len(holes)} rms={rms:.3f} mm  z0={c*1e3:+.3f} mm (sd {z_txt})  "
              f"sd yaw={math.degrees(sd[0])*60:.2f}' x={sd[1]*1e3:.3f} y={sd[2]*1e3:.3f} {z_note}")
    print(f"table slope a={a*1e3:+.3f} b={b*1e3:+.3f} mrad")


if __name__ == "__main__":
    main()
