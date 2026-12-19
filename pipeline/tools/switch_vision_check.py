#!/usr/bin/env python3
"""Offline check of the DC-jack demo's vision (2026-12-11): the switch rendered from its CAD into a real look view,
then found by the same calls `pipeline locate` makes (board_pipeline.rimfit with pose-refinement/).

  seed: the switch standing on its front face (the back panel up) at a random place and yaw, rendered into the look
        view of a session (its colour image undistorted, the NIST board's fitted pose as the table), then
        rimfit.fit_depth_seeded (seed_fit's call: the raised-blob seed, chamfer search, rim refinement);
  view: the panel from the oblique views `locate` plans (camera 0.40-0.62 m away, up to 35 deg off its normal) on a
        textured table, refined from a pose 3 mm / 2 deg off (rimfit.fit_from_pose, the fit step's call).

The seed fit is followed by seed_fit's half-turn check (rimfit.half_turn), with the operator's placement
(eye_in_hand.board_x_base) emulated from the truth unless --no-placement: a black case's openings show no edges, so
the placement is what turns its fit the right way round. Each reports the fitted DC jack axis' error against the rendering's, in the panel's plane and along its normal, and
the yaw error (a half turn, the outline's symmetry, shows as ~180 deg).

    pose-refinement/.venv/bin/python pipeline/tools/switch_vision_check.py --session <session dir> \\
        [--glb cad/tl-sg1005p.glb] [--trials 6] [--case 150] [--sheet] [--out DIR]

--case: the panel's grey level (0-255; the CAD render's grey ~150, a black case ~40); --sheet: a white A4 sheet
under the switch. The session needs locate/2_seed_fit/view (color.png, depth.png, board_fit.json) and
calibration.json (the intrinsics). Nothing here moves or talks to the robot.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE))
from board_pipeline import rimfit  # noqa: E402
from board_pipeline.config import Config  # noqa: E402

DEMO = PIPELINE.parent
JACK = np.array([0.0231, 0.000392, 0.025, 1.0])          # holes_switch.yaml dc_jack, board frame
# board = M @ cad (switch_model.py: x = -x_cad, y = z_cad - 12.6 mm, z = y_cad - 25 mm)
M_BOARD_CAD = np.array([[-1.0, 0, 0, 0], [0, 0, 1.0, -0.0126], [0, 1.0, 0, -0.025], [0, 0, 0, 1.0]])
SUPER = 3                                                   # supersampling of the switch's crop


def albedo(name: str, case: float) -> float:
    if name == "COMPOUND":
        return case
    if name.startswith("Pins"):
        return 150.0
    if name.startswith("COMPOUND_1"):
        return 200.0
    if name.startswith("RJ"):
        return 110.0
    return 28.0          # the DC socket, the slide switches' actuators and bodies: black plastic


def load_switch(glb: Path) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """[(triangles Nx3x3 board frame m, face normals Nx3, albedo name)] per part."""
    import trimesh
    scene = trimesh.load(str(glb))
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(M_BOARD_CAD @ transform)
        parts.append((name, np.asarray(mesh.triangles), np.asarray(mesh.face_normals)))
    return parts


def render(parts, case: float, T_cam_switch: np.ndarray, K: np.ndarray, background: np.ndarray,
           depth: np.ndarray | None, light_cam: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray | None]:
    """The switch drawn over background (and depth, mm), painter's order, SUPER x supersampled, two-sided Lambert."""
    tris, shades = [], []
    R, t = T_cam_switch[:3, :3], T_cam_switch[:3, 3]
    for name, triangles, normals in parts:
        cam = triangles @ R.T + t
        n = normals @ R.T
        shade = albedo(name, case) * (0.25 + 0.75 * np.abs(n @ light_cam))
        tris.append(cam)
        shades.append(shade)
    cam = np.concatenate(tris)
    shade = np.concatenate(shades)
    uv = cam[..., :2] / cam[..., 2:3] * K[[0, 1], [0, 1]] + K[:2, 2]
    lo = np.floor(uv.reshape(-1, 2).min(0)).astype(int) - 4
    hi = np.ceil(uv.reshape(-1, 2).max(0)).astype(int) + 4
    h_img, w_img = background.shape[:2]
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [w_img, h_img])
    crop = background[lo[1]:hi[1], lo[0]:hi[0]]
    big = cv2.resize(crop, None, fx=SUPER, fy=SUPER, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    order = np.argsort(-cam[..., 2].mean(1))          # far first
    pts = np.round((uv - lo) * SUPER * 16).astype(np.int32)
    for k in order:
        cv2.fillConvexPoly(big, pts[k], (float(shade[k]),) * 3, lineType=cv2.LINE_8, shift=4)
    small = cv2.resize(big, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_AREA)
    out = background.astype(np.float32).copy()
    out[lo[1]:hi[1], lo[0]:hi[0]] = small
    out = cv2.GaussianBlur(out, (0, 0), 0.8) + rng.normal(0.0, 2.0, out.shape)
    color = np.clip(out, 0, 255).astype(np.uint8)
    if depth is None:
        return color, None
    zbuf = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.float32)
    pts1 = np.round((uv - lo) * 16).astype(np.int32)
    for k in order:
        cv2.fillConvexPoly(zbuf, pts1[k], float(cam[k, :, 2].mean() * 1000.0), lineType=cv2.LINE_8, shift=4)
    d = depth.copy()
    region = d[lo[1]:hi[1], lo[0]:hi[0]]
    hit = zbuf > 0
    region[hit] = np.round(zbuf[hit] + rng.normal(0.0, 1.5, hit.sum())).astype(d.dtype)
    return color, d


def table_background(K, T_cam_table, shape, sheet: bool, rng) -> np.ndarray:
    """A dark wooden table (the lab's): plane z = 0 of T_cam_table, value noise, a few scratches; a white A4 sheet."""
    h, w = shape
    step = 2                                                  # the texture at half resolution
    u, v = np.meshgrid(np.arange(0, w, step, dtype=np.float64), np.arange(0, h, step, dtype=np.float64))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    R, t = T_cam_table[:3, :3], T_cam_table[:3, 3]
    n = R[:, 2]
    s = (n @ t) / (rays @ n)
    xy = (rays * s[..., None] - t) @ R[:, :2]
    grain = 55 + 6 * np.sin(xy[..., 0] * 900 + 3 * np.sin(xy[..., 1] * 40))
    grain = cv2.resize(grain.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    grain += rng.normal(0, 3, (h, w)).astype(np.float32)
    img = np.repeat(grain[..., None], 3, -1)
    for _ in range(12):
        a, b = rng.uniform(-0.25, 0.25, 2), rng.uniform(-0.25, 0.25, 2)
        pa = K @ (R @ np.r_[a, 0.0] + t)
        pb = K @ (R @ np.r_[b, 0.0] + t)
        cv2.line(img, tuple(int(x) for x in pa[:2] / pa[2]), tuple(int(x) for x in pb[:2] / pb[2]),
                 (80, 80, 80), 2, cv2.LINE_AA)
    if sheet:
        img = draw_sheet(img, K, T_cam_table, (0.0, 0.0))
    return img.astype(np.uint8)


def draw_sheet(img, K, T_cam_table, centre_xy, z=0.0):
    corners = [[-0.1485, -0.105], [0.1485, -0.105], [0.1485, 0.105], [-0.1485, 0.105]]
    pts = []
    for x, y in corners:
        q = T_cam_table @ np.array([centre_xy[0] + x, centre_xy[1] + y, z, 1.0])
        pts.append((K @ q[:3])[:2] / q[2])
    out = img.copy()
    cv2.fillConvexPoly(out, np.round(np.array(pts) * 16).astype(np.int32), (225, 225, 225), cv2.LINE_AA, shift=4)
    return out


def errors(T_fit: np.ndarray, T_true: np.ndarray) -> tuple[float, float, float]:
    """(in-plane mm, along the normal mm, yaw deg) of the fitted jack axis point."""
    d = (T_fit @ JACK - T_true @ JACK)[:3]
    n = T_true[:3, 2]
    along = float(d @ n)
    inplane = float(np.linalg.norm(d - along * n))
    x_fit = T_fit[:3, 0] - n * (T_fit[:3, 0] @ n)
    yaw = math.degrees(math.atan2(np.cross(T_true[:3, 0], x_fit) @ n, T_true[:3, 0] @ x_fit))
    return inplane * 1e3, along * 1e3, yaw


def write_view(out: Path, color, depth, K, joints: Path | None):
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cv2.imwrite(str(out / "color.png"), color)
    if depth is not None:
        cv2.imwrite(str(out / "depth.png"), depth)
    if joints is not None:
        shutil.copyfile(joints, out / "joints.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--session", type=Path, required=True, help="a session with locate/2_seed_fit/view")
    parser.add_argument("--glb", type=Path, default=DEMO / "cad" / "tl-sg1005p.glb")
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--views", type=int, default=6, help="oblique refinement views")
    parser.add_argument("--case", type=float, default=150.0, help="the panel's grey level")
    parser.add_argument("--sheet", action="store_true", help="a white A4 sheet under the switch")
    parser.add_argument("--stand-mm", type=float, default=0.0,
                        help="the switch's front face this far above the NIST board's top (where it stands)")
    parser.add_argument("--no-half-turn", action="store_true", help="the seed fit without rimfit.half_turn")
    parser.add_argument("--no-placement", action="store_true",
                        help="rimfit.half_turn without the placement (eye_in_hand.board_x_base): openings only")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("/tmp/switch_vision_check"))
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = Config.template()
    rimfit.load(cfg)
    print(f"board model: {rimfit.board_model.__file__}")
    cal = json.loads((args.session / "calibration.json").read_text())
    intr_cal = np.array([float(cal["intrinsics"][k]) for k in rimfit.INTRINSIC_NAMES])
    K = rimfit.k_matrix(intr_cal)
    intr = np.r_[intr_cal[:4], np.zeros(8)]                  # the synthetic views are undistorted
    view = args.session / "locate" / "2_seed_fit" / "view"
    raw = cv2.imread(str(view / "color.png"))
    background = cv2.undistort(raw, K, intr_cal[4:], newCameraMatrix=K)
    depth_raw = cv2.imread(str(view / "depth.png"), cv2.IMREAD_UNCHANGED)
    map1, map2 = cv2.initUndistortRectifyMap(K, intr_cal[4:], None, K, (raw.shape[1], raw.shape[0]), cv2.CV_32FC1)
    depth_bg = cv2.remap(depth_raw, map1, map2, cv2.INTER_NEAREST)
    T_cam_nist = np.asarray(json.loads((view / "board_fit.json").read_text())["T_cam_board"])
    parts = load_switch(args.glb)
    # the switch on its front face on the NIST board's top: the panel 100 mm above it (the case is 100 mm deep)
    base_z = 0.025 + args.stand_mm / 1000.0 + 0.100 - 0.025
    light = np.array([0.25, -0.35, -1.0])
    light /= np.linalg.norm(light)
    results = {"seed": [], "view": []}

    print(f"\n== seed: the look view of {args.session.name}, case grey {args.case:g}"
          f"{', white sheet' if args.sheet else ''} ==")
    for trial in range(args.trials):
        x, y = rng.uniform(-0.04, 0.04, 2)
        yaw = rng.uniform(-math.pi, math.pi)
        T_nist_switch = np.eye(4)
        T_nist_switch[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0]
        T_nist_switch[:3, 3] = [x, y, base_z]
        T_true = T_cam_nist @ T_nist_switch
        bg = draw_sheet(background, K, T_cam_nist, (x, y), z=0.025) if args.sheet else background
        color, depth = render(parts, args.case, T_true, K, bg, depth_bg, light, rng)
        out = args.out / f"seed_{trial}"
        write_view(out, color, depth, K, view / "joints.json")
        rimfit.write_camera_info(out, intr, color.shape[1], color.shape[0], "rgb_camera_link")
        (out / "truth.json").write_text(json.dumps({"T_cam_board": T_true.tolist()}, indent=2))
        started = time.time()
        fit = rimfit.fit_depth_seeded(out, intr)
        if fit is not None and not args.no_half_turn:   # seed_fit's eye_in_hand.half_turn_check
            # the operator's placement (eye_in_hand.board_x_base): the board's x within 90 deg of the truth's
            agrees = None if args.no_placement else \
                (lambda cam_board: float(np.asarray(cam_board)[:3, 0] @ T_true[:3, 0]) > 0.0)
            fit, report = rimfit.half_turn(out, intr, fit, agrees=agrees)
            print(f"    {report}")
        took = time.time() - started
        if fit is None:
            print(f"  trial {trial}: yaw {math.degrees(yaw):+6.1f} deg  NO FIT ({took:.0f} s)")
            results["seed"].append(None)
            continue
        e_in, e_n, e_yaw = errors(np.asarray(fit["T_cam_board"]), T_true)
        results["seed"].append((e_in, e_n, e_yaw, fit["mad_px"]))
        print(f"  trial {trial}: yaw {math.degrees(yaw):+6.1f} deg  jack {e_in:5.2f} mm in plane, {e_n:+5.2f} mm "
              f"along the normal, yaw {e_yaw:+7.2f} deg, rim mad {fit['mad_px']:.2f} px ({took:.0f} s)")
        rimfit.overlay(out, intr, fit["T_cam_board"], out / "overlay.jpg")

    print(f"\n== views: oblique, refined from 3 mm / 2 deg off ==")
    T_table = np.eye(4)                                     # a table frame: the switch's base at its origin
    for k in range(args.views):
        dist = rng.uniform(0.40, 0.62)
        tilt = math.radians(rng.uniform(0.0, 35.0))
        az = rng.uniform(-math.pi, math.pi)
        yaw = rng.uniform(-math.pi, math.pi)
        T_table_switch = np.eye(4)
        T_table_switch[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0]
        T_table_switch[:3, 3] = [0.0, 0.0, 0.075]
        target = np.array([0.0, 0.0, 0.100])
        eye = target + dist * np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)])
        z = (target - eye) / np.linalg.norm(target - eye)
        xa = np.cross(z, [0.0, 0.0, 1.0]) if abs(z[2]) < 0.99 else np.array([1.0, 0, 0])
        xa /= np.linalg.norm(xa)
        roll = rng.uniform(-math.pi, math.pi)
        xa = math.cos(roll) * xa + math.sin(roll) * np.cross(z, xa)
        T_table_cam = np.eye(4)
        T_table_cam[:3, :3] = np.c_[xa, np.cross(z, xa), z]
        T_table_cam[:3, 3] = eye
        T_cam_table = np.linalg.inv(T_table_cam)
        T_true = T_cam_table @ T_table_switch
        bg = table_background(K, T_cam_table, background.shape[:2], args.sheet, rng)
        color, _ = render(parts, args.case, T_true, K, bg, None, T_cam_table[:3, :3] @ np.array([0.2, 0.3, 1.0]) /
                          np.linalg.norm([0.2, 0.3, 1.0]), rng)
        out = args.out / f"view_{k}"
        write_view(out, color, None, K, None)
        rimfit.write_camera_info(out, intr, color.shape[1], color.shape[0], "rgb_camera_link")
        off = np.eye(4)
        off[:3, :3] = cv2.Rodrigues(rng.normal(0.0, 1.0, 3) * math.radians(2.0) / math.sqrt(3))[0]
        off[:3, 3] = rng.normal(0.0, 1.0, 3) * 0.003 / math.sqrt(3)
        fit = rimfit.fit_from_pose(out, intr, T_true @ off)
        if fit is None:
            print(f"  view {k}: {dist:.2f} m, {math.degrees(tilt):4.1f} deg off the normal  NO FIT")
            results["view"].append(None)
            continue
        e_in, e_n, e_yaw = errors(np.asarray(fit["T_cam_board"]), T_true)
        results["view"].append((e_in, e_n, e_yaw, fit["mad_px"]))
        print(f"  view {k}: {dist:.2f} m, {math.degrees(tilt):4.1f} deg off the normal  jack {e_in:5.2f} mm in plane, "
              f"{e_n:+5.2f} mm along, yaw {e_yaw:+6.2f} deg, rim mad {fit['mad_px']:.2f} px")
        rimfit.overlay(out, intr, fit["T_cam_board"], out / "overlay.jpg")

    seeds = [r for r in results["seed"] if r is not None]
    good = [r for r in seeds if r[0] < 1.0 and abs(r[2]) < 2.0]
    views = [r for r in results["view"] if r is not None]
    print(f"\nseed: {len(good)}/{len(results['seed'])} within 1 mm and 2 deg"
          + (f"; views: jack in-plane error median {np.median([r[0] for r in views]):.2f} mm, "
             f"max {max(r[0] for r in views):.2f} mm over {len(views)}/{len(results['view'])} fits" if views else ""))
    print(f"overlays: {args.out}/*/overlay.jpg")
    return 0 if len(good) == len(results["seed"]) and len(views) == len(results["view"]) else 1


if __name__ == "__main__":
    sys.exit(main())
