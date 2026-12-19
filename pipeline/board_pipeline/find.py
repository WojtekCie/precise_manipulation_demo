"""`pipeline find` (the DC-jack demo, 2026-12-18): find the jack's hole with the held plug, flat, and stay there.

The search never plugs in: peg_search tilt-slide runs with --find-only (no straightening, no pressing in). Only with
args.press_in (`pipeline paper`, enabled on the evening of 2026-12-18) is the plug then pushed in (press_args), after
one more Enter or, with args.auto, at once. The hand is never commanded. Steps, all by libfranka (robot.launch stopped meanwhile):
  1. the tip to touch_height above the vision board;
  2. four light touches straight down, the plug's centre on the corners of the jack's black housing (holes_switch.yaml
     housing_corners_m): the housing's height and tilt. They must fit one plane, else it stops (a corner missed: the plug
     touched the metal). Vision's height is never used instead;
  3. the plug flat on that plane, from the housing's wide bottom strip over the barrel (board +y), parallel lines, each
     its own peg_search run: one that lands off the square only ends itself, the next goes on to the side (2026-12-18).
     args.touched (`pipeline paper`): an earlier run's plane, then step 2 is left out;
  4. found (the plug drops below the housing): it stays there, Enter lifts it straight up. Not found: straight up.
The values to tune are in the session's tuning.yaml, flat_search.
"""
from __future__ import annotations

import csv
import datetime
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import yaml

from board_pipeline import insert, tuning
from board_pipeline.config import PipelineError, load_yaml
from board_pipeline.insert import CONTAINER_RUN_DIR

REPORT = "search.csv"


def square_plane(points, at_xy, max_misfit_m: float, max_tilt_deg: float) -> dict:
    """The plane through the housing's corner touches (base frame): height at at_xy, slope (dz/dx, dz/dy), tilt, misfit.
    PipelineError when they cannot all lie on the housing. One of four rectangle corners e lower shows as a misfit of
    e / 4 at every point: 0.12 mm for the metal's 0.47 mm."""
    p = np.asarray(points, float)
    if p.shape != (4, 3) or not np.all(np.isfinite(p)):
        raise PipelineError(f"4 touches are needed, got {p.tolist()}")
    at = np.asarray(at_xy, float)[:2]
    a = np.column_stack([np.ones(4), p[:, :2] - at])
    fit, *_ = np.linalg.lstsq(a, p[:, 2], rcond=None)
    misfit = float(np.abs(p[:, 2] - a @ fit).max())
    tilt = math.degrees(math.atan(math.hypot(fit[1], fit[2])))
    plane = {"point": [float(at[0]), float(at[1]), float(fit[0])], "slope": [float(fit[1]), float(fit[2])],
             "tilt_deg": tilt, "misfit_m": misfit}
    why = []
    if misfit > max_misfit_m:
        why.append(f"they miss one plane by {misfit * 1e3:.2f} mm (at most {max_misfit_m * 1e3:.2f})")
    if tilt > max_tilt_deg:
        why.append(f"the plane is {tilt:.1f} deg off level (at most {max_tilt_deg:g})")
    plane["rejected"] = " and ".join(why) or None
    return plane


def search_args(f: dict, plane: dict, hole_xy, slide_rad: float) -> list[str]:
    """peg_search tilt-slide's options of the flat search (after the session's peg_search_options: the last one wins)."""
    length = f["start_m"] + f["end_m"] + 0.003
    return [*map(str, [
        "--find-only", "--tilt-deg", 0, "--peg-radius", 0, "--pattern", "lines", "--probe-points", 0,
        "--located-radius", 0, "--hole-error", 0.0025, "--follow-max", 0.0005, "--board-ref-travel", 0.001,
        "--slide-dir-deg", f"{math.degrees(slide_rad):.3f}", "--lead-run-up", f"{f['start_m']:.6f}",
        "--lead-end-along", f"{f['end_m']:.6f}", "--slide-length", f"{length:.6f}", "--lines", f["lines"],
        "--line-spacing", f"{f['spacing_m']:.6f}", "--press", f["press_n"], "--slide-speed", f["speed_m_s"],
        "--stiffness", *f["stiffness"], "--damping-ratio", f["damping"], "--find-depth", f["depth_m"],
        "--find-max-depth", f["max_depth_m"], "--find-land-tol", f["land_tol_m"],
        "--probe-max-tilt-deg", f["max_tilt_deg"],
        "--force-limit-search", f["limit_side_n"], f["limit_down_n"],
        "--force-limit-hold", f["limit_side_n"], f["limit_down_n"],
        "--force-limit-air", 15, "--force-display", 0.5, "--insert-depth", 0.0045,
        "--hole-xy", f"{hole_xy[0]:.6f}", f"{hole_xy[1]:.6f}",
        "--board-z", f"{plane['point'][2]:.6f}", "--board-plane", *(f"{v:.6f}" for v in plane["point"]),
        *(f"{v:.6f}" for v in plane["slope"]), "--posture", "start", "--lift-at-end", "--yes"])]


def line_offsets(f: dict) -> list[float]:
    """The lines' places across the slide from the camera's hole [m], in their order: 0, +1, -1, +2 ... spacings."""
    return [0.0 if i == 0 else (1 if i % 2 else -1) * ((i + 1) // 2) * f["spacing_m"] for i in range(f["lines"])]


METAL_BELOW_SQUARE_M = 0.0006  # press.depth_mm counts from the metal, 0.47-0.75 mm below the black square


def height_at(plane: dict, xy) -> float:
    return plane["point"][2] + float(np.dot(plane["slope"], np.subtract(np.asarray(xy, float)[:2], plane["point"][:2])))


def push_n(tuned: dict) -> float:
    """press.force_N comes ON TOP of the flat search's press (2026-12-18): 12 + 6 = 18 N."""
    return float(tuned["press"]["force_N"]) + float(tuned["flat_search"]["press_force_N"])


def press_args(tuned: dict, plane: dict, tip, slide_rad: float) -> list[str]:
    """tilt-slide's options that push the plug straight down where the hole was found, with tuning.yaml's press:
    --plunge goes down to a contact, then the hold presses. --plunge's board is 0.5 mm above the square, so a contact on
    the square or in the hole is always 'in the hole' (pressed); the one line after it only exists for a contact in the air."""
    w, limits = tuned["press"], tuned["force_limits"]
    top = height_at(plane, tip)
    down = float(limits["press_down_N"]) + push_n(tuned) - float(w["force_N"])   # the same room above the push
    return [*tuning.options(tuned)[0], *map(str, [
        "--pattern", "lines", "--probe-points", 0, "--located-radius", 0, "--hole-error", 0.0025, "--lines", 1,
        "--line-spacing", 0.0005, "--hole-xy", f"{tip[0]:.6f}", f"{tip[1]:.6f}",
        "--slide-dir-deg", f"{math.degrees(slide_rad):.3f}", "--peg-radius", 0.00275, "--lead-across", 0,
        "--lead-run-up", 0.0005, "--slide-length", 0.002, "--lead-end-along", 0.0015,
        "--board-z", f"{top:.6f}", "--board-plane", *(f"{v:.6f}" for v in plane["point"]),
        *(f"{v:.6f}" for v in plane["slope"]), "--probe-max-tilt-deg", 4,
        "--plunge", f"{top + 0.0005:.6f}", "--plunge-in-depth", 0.0001,
        "--insert-depth", f"{w['depth_mm'] / 1e3 + METAL_BELOW_SQUARE_M:.6f}",
        "--seated-depth", f"{w['seated_from_mm'] / 1e3 + METAL_BELOW_SQUARE_M:.6f}",
        "--hold-force", f"{push_n(tuned):g}", "--force-limit-hold", f"{limits['press_side_N']:g}", f"{down:g}",
        "--tilt-deg", 1, "--posture", "start", "--lift-at-end", "--yes"])]


def sank_in(one: dict, plane: dict, depth_m: float) -> dict:
    """A line that peg_search stopped because the plug sank right at the slide's start: the hole, when the tip is more
    than depth_m below the square (placement 4 of 2026-12-18: 0.62 mm, 0.9 mm from the port touched by hand)."""
    tip = one.get("end_tip")
    if one.get("found") or not tip or "sank more than sink_depth" not in str(one.get("error")):
        return one
    drop = height_at(plane, tip) - tip[2]
    return one if drop < depth_m else {**one, "found": True, "found_tip": tip, "found_drop_m": drop, "outcomes": ["found"]}


def _result(path: Path, code: int) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"ok": False, "stage": "unknown", "error": f"peg_search exited {code} without a result"}


def _report(session_path: Path, row: dict) -> None:
    """One line per run in <session>/report/search.csv (semicolons, decimal commas, as the other reports)."""
    path = session_path / "report" / REPORT
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if new:
            w.writerow(row)
        w.writerow([f"{v:.3f}".replace(".", ",") if isinstance(v, float) else "" if v is None else v for v in row.values()])


def run(session, args, probe_target) -> None:
    cfg = session.cfg
    s = insert.settings(cfg)
    s = {**s, **((s.get("hole_overrides") or {}).get(args.hole) or {})}
    tuned = tuning.load(session.path)
    if not tuned:
        raise PipelineError(f"{tuning.path(session.path)} is needed (the flat search's values)")
    if getattr(args, "deeper_mm", 0.0):   # `pipeline paper --insert-again`: this run only, the file stays
        tuned = {**tuned, "press": {**tuned["press"], "depth_mm": tuned["press"]["depth_mm"] + args.deeper_mm}}
    f = tuning.flat_search(tuned)
    lean = tuning.lean_args(tuned)
    peck_tuned = tuning.options(tuned)[1]
    holes = load_yaml(cfg.path(cfg["holes"]))["holes"]
    if args.hole not in holes or not holes[args.hole].get("housing_corners_m"):
        raise PipelineError(f"{args.hole}: no housing_corners_m in {cfg['holes']}")
    hole = holes[args.hole]
    height_mm = f["touch_height_m"] * 1e3
    tool, tip_source, target, probe_argv = probe_target(session, holes, args.hole, None, height_mm, 0.0,
                                                        joint_correction=True)
    data = json.loads(Path(target).read_text())
    true_board = (data.get("source") or {}).get("T_base_board_true_frame")
    dq = insert._joint_offsets(session, True) if true_board is not None else None
    board = np.asarray(true_board if dq is not None else data["T_base_board"], float)
    z = float(data["board_surface_z_m"])
    to_base = lambda x, y: (board @ np.array([x, y, z, 1.0]))[:3]  # noqa: E731
    axis = to_base(float(tool.point[0]), float(tool.point[1]))
    corners = [to_base(float(x), float(y)) for x, y in hole["housing_corners_m"]]
    way = board[:3, :3] @ np.array([math.cos(math.radians(hole["flat_slide_dir_board_deg"])),
                                    math.sin(math.radians(hole["flat_slide_dir_board_deg"])), 0.0])
    slide = math.atan2(way[1], way[0])
    along = np.array([math.cos(slide), math.sin(slide)])
    across = np.array([-along[1], along[0]])
    start_xy = axis[:2] - f["start_m"] * along
    known = getattr(args, "touched", None)
    seed = insert.extract_ik_seed(probe_argv)
    if seed is None:
        raise PipelineError("no planned joint angles for the approach")
    tool_args = [*insert._tool_and_load_args(s, tool, dq), *lean]
    grip = ["--min-grasp-width", f"{max(0.0006, float(tool.grasp_width_mm) / 1000.0 - 0.003):.5f}"]
    peck = [s["robot_ip"], "peck", f"{CONTAINER_RUN_DIR}/touches.csv", *tool_args, *insert._free_speed_args(s), *grip,
            "--hole-xy", f"{axis[0]:.6f}", f"{axis[1]:.6f}", "--board-z", f"{axis[2]:.6f}", "--insert-depth", "0.0045",
            *map(str, s.get("peck_options", [])), *peck_tuned, "--peck-hover", f"{f['touch_height_m']:.4f}",
            "--peck-accept-above", f"{f['accept_above_m']:.4f}", "--peck-max-points", "0",
            *(v for c in corners for v in ("--peck-touch", f"{c[0]:.6f}", f"{c[1]:.6f}")),
            "--result", f"{CONTAINER_RUN_DIR}/touches.json", "--yes"]
    approach = f["search_height_m"] + 0.0015

    def search(plane: dict, log: str, offset: float = 0.0) -> list:
        return [s["robot_ip"], "tilt-slide", f"{CONTAINER_RUN_DIR}/{log}.csv", "--approach", f"{approach:.4f}",
                *map(str, s["peg_search_options"]), *tool_args, *grip,
                *search_args({**f, "lines": 1}, plane, axis[:2] + offset * across, slide),
                "--result", f"{CONTAINER_RUN_DIR}/{log}.json"]

    push = bool(getattr(args, "press_in", False))
    ask = print if getattr(args, "auto", False) else input   # `pipeline paper --auto`: no Enter before the moves

    def press(plane: dict, tip) -> list:
        return [s["robot_ip"], "tilt-slide", f"{CONTAINER_RUN_DIR}/insert.csv", "--approach", f"{approach:.4f}",
                *map(str, s["peg_search_options"]), *tool_args, *grip, *map(str, s.get("tilt_slide_args") or []),
                *press_args(tuned, plane, tip, slide), "--result", f"{CONTAINER_RUN_DIR}/insert.json"]

    def plug_in(plane: dict, tip) -> dict:
        """The found hole: straight up 4 mm over it, then down and in. {inserted, depth_mm, error, ...}"""
        over = height_at(plane, tip) + f["search_height_m"]
        if not insert.lift(cfg, s, out, 0.0, "over_hole", tool=tool, dq=dq, to_z=over, to_xy=tip[:2],
                           **({} if getattr(args, "at_hole", None) is None else   # no touches or search have levelled it
                              {"upright": True, "lean": lean})):
            return {"inserted": False, "error": "the lift over the hole failed"}
        one = _result(out / "insert.json", insert.peg_search(cfg, s, out, press(plane, tip)))
        end = one.get("end_tip")
        return {"inserted": bool(one.get("inserted")), "error": one.get("error"), "outcomes": one.get("outcomes"),
                "plunge": one.get("plunge"), "end_tip": end, "press_n": push_n(tuned),
                "depth_mm": None if not end else (height_at(plane, end) - float(end[2])) * 1e3}

    print(f"\nfind {args.hole}: {'then plugging in' if push else 'NO plugging in'}, the hand stays closed. Jack's axis (camera) at base "
          f"({axis[0] * 1e3:.2f}, {axis[1] * 1e3:.2f}) mm, height {axis[2] * 1e3:.2f} mm (only for the approach)")
    print(f"plug tip {np.round(np.asarray(tool.tip_offset) * 1e3, 2)} mm from the TCP ({tip_source}); lean {lean[1:]} deg")
    print("touches (plug's centre, base mm): " + ", ".join(f"({c[0] * 1e3:.1f}, {c[1] * 1e3:.1f})" for c in corners)
          + f", from {height_mm:g} mm above the camera's height")
    if not args.touch_only:
        print(f"search: flat, from ({start_xy[0] * 1e3:.1f}, {start_xy[1] * 1e3:.1f}) mm on the bottom strip, "
              f"{math.degrees(slide):+.1f} deg in base, {f['lines']} lines {f['spacing_m'] * 1e3:g} mm apart, press "
              f"{f['press_n']:g} N + spring, {f['speed_m_s'] * 1e3:g} mm/s; found = {f['depth_m'] * 1e3:g} mm down")
    travel = insert.travel_heights(s)[0]
    if travel is None:
        raise PipelineError("insert.peg_travel_mm is needed")
    up_z = float(axis[2]) + max(travel, f["touch_height_m"] + 0.02)
    move = dict(travel_z=up_z, target_z=float(axis[2]) + f["touch_height_m"], tool=tool, dq=dq)

    if args.dry_run:
        out = Path(tempfile.mkdtemp(prefix="find_dry_"))
        try:
            level = {"point": [float(v) for v in axis], "slope": [0.0, 0.0]}
            ok = insert.move_to_hole(cfg, s, out, seed, "dry_move", dry_run=True, **move)
            ok = ok and insert.peg_search(cfg, s, out, [*peck, "--dry-run"]) == 0
            if ok and not args.touch_only:
                ok = insert.peg_search(cfg, s, out, [*search(level, "dry_search"), "--dry-run"]) == 0
            if ok and push:
                ok = insert.peg_search(cfg, s, out, [*press({**level, "point": level["point"]}, axis), "--dry-run"]) == 0
        finally:
            shutil.rmtree(out, ignore_errors=True)
        if not ok:
            raise PipelineError("peg_search refused the options (above)")
        print("\ndry run OK; nothing moved")
        return

    try:
        ask("\nThe robot will move. Keep the e-stop at hand. Enter = start, Ctrl-C = cancel. "
              "(Later only the e-stop stops a motion, not Ctrl-C.) ")
    except EOFError:
        raise PipelineError("run it in a terminal: it waits for Enter before moving and before lifting") from None
    out = session.path / "find" / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    insert.robot_session_dir(cfg, s)
    summary: dict = {"hole": args.hole, "touch_only": bool(args.touch_only), "camera_axis_m": axis.tolist(),
                     "tip_tcp_mm": (np.asarray(tool.tip_offset) * 1e3).tolist(), "lean_args": lean, "values": f,
                     "slide_deg_base": math.degrees(slide), "result": "stopped"}
    heights, plane, last, stopped, interrupted = [], None, {}, None, False

    def up(name: str) -> None:
        if not insert.lift(cfg, s, out, float(s["lift_m"]), name, tool=tool, dq=dq, to_z=up_z):
            raise PipelineError(f"the lift failed; the robot stands where it is. Results in {out}")

    lifted = False
    try:
        if insert.launch_running(cfg, s):
            insert.stop_launch(cfg, s)
        print("\n== over the jack ==", flush=True)
        if not insert.move_to_hole(cfg, s, out, seed, "approach", holding=True, **move):
            lifted = True  # nothing touched; do not add another move to a failed one
            stopped = "the move over the jack failed (see the console log)"
            raise PipelineError(f"the move over the jack failed; the robot stands where it is. Results in {out}")
        touched = {}
        if known:
            plane, heights = known["plane"], list(known["heights_m"])
            summary.update(plane=plane, touches_reused=True)
            print(f"\n== the black square is known from this placement's earlier touches: height "
                  f"{plane['point'][2] * 1e3:.2f} mm, tilt {plane['tilt_deg']:.2f} deg; no new touches ==", flush=True)
        else:
            print("\n== 4 touches on the black square ==", flush=True)
            touched = _result(out / "touches.json", insert.peg_search(cfg, s, out, peck))
        if known:
            pass
        elif not touched.get("ok"):
            stopped = f"the touches failed ({touched.get('stage')}): {touched.get('error')}"
        else:
            points = touched["touch_points"]
            heights = [float(p[2]) for p in points]
            plane = square_plane(points, axis[:2], f["max_misfit_m"], f["max_tilt_deg"])
            summary["plane"] = plane
            print("\nblack square, plug's height at the corners [mm]: " + ", ".join(f"{h * 1e3:.2f}" for h in heights))
            print(f"height at the jack's axis {plane['point'][2] * 1e3:.2f} mm ({(plane['point'][2] - axis[2]) * 1e3:+.2f} "
                  f"from the camera's), tilt {plane['tilt_deg']:.2f} deg, misfit {plane['misfit_m'] * 1e3:.2f} mm")
            if plane["rejected"]:
                stopped = f"the touches do not fit the black square: {plane['rejected']}. A corner was probably missed"
        if stopped is None and args.touch_only:
            summary["result"] = "touched"
        elif stopped is None:
            offsets, outcomes, landings = line_offsets(f), [], []
            at_hole = getattr(args, "at_hole", None)   # the hole found earlier in this placement: no search
            if at_hole is not None:
                offsets, outcomes = [], ["known"]
                last = {"ok": True, "found": True, "found_tip": [float(v) for v in at_hole], "outcomes": outcomes,
                        "found_drop_m": height_at(plane, at_hole) - float(at_hole[2])}
                print("\n== the hole is known from this placement's search: no new search ==", flush=True)
            for n, offset in enumerate(offsets, 1):
                print(f"\n== line {n} of {len(offsets)}: {offset * 1e3:+.1f} mm to the side ==", flush=True)
                begin = start_xy + offset * across
                at_start = plane["point"][2] + float(np.dot(plane["slope"], begin - axis[:2])) + f["search_height_m"]
                if not insert.lift(cfg, s, out, 0.0, f"to_start_{n}", tool=tool, dq=dq, to_z=at_start, to_xy=begin):
                    stopped = "the move over the bottom strip failed"
                    break
                one = _result(out / f"search_{n}.json", insert.peg_search(cfg, s, out, search(plane, f"search_{n}", offset)))
                one = sank_in(one, plane, f["depth_m"])
                outcomes += (one.get("outcomes") or ["stopped"])[:1]
                landings += (one.get("landings_m") or [None])[:1]
                last = {**one, "outcomes": outcomes, "landings_m": landings}
                print(f"== line {n}: {outcomes[-1]} ==", flush=True)
                if one.get("found") or not one.get("ok"):
                    break
            summary["line_offsets_mm"] = [o * 1e3 for o in offsets[:len(outcomes)]]
            if stopped is None:
                if last.get("found"):
                    summary["result"] = "found"
                    tip = np.asarray(last["found_tip"], float)
                    off = tip[:2] - axis[:2]
                    summary["found_from_camera_mm"] = {"along": float(off @ along) * 1e3, "across": float(off @ across) * 1e3}
                    print(f"\n== FOUND: ({tip[0] * 1e3:.2f}, {tip[1] * 1e3:.2f}) mm, {last['found_drop_m'] * 1e3:.2f} mm "
                          f"below the square; from the camera's place {float(off @ along) * 1e3:+.2f} mm along the slide, "
                          f"{float(off @ across) * 1e3:+.2f} across ==")
                    if not last.get("ok"):
                        print(f"note: it then stopped with: {last.get('error')}")
                    try:
                        if push:
                            ask(f"The robot stays here. Enter = PLUG IN with {push_n(tuned):g} N (the hand "
                                  "stays closed; e-stop at hand), Ctrl-C = stop... ")
                            print("\n== plugging in ==", flush=True)
                            summary["insertion"] = got = plug_in(plane, tip)
                            if got["inserted"]:
                                lifted = True
                                print(f"\n== PLUGGED IN: {got['depth_mm']:.1f} mm below the black square; the hand stays "
                                      "closed, the robot stays here ==")
                            else:
                                print(f"\n== NOT plugged in: {got['error'] or got.get('outcomes')} ==")
                        else:
                            ask("The robot stays here. Enter = straight up... ")
                    except EOFError:
                        lifted = True
                        print("no terminal: the robot STAYS here, not lifted")
                elif last.get("ok"):
                    summary["result"] = "not found"
                    print(f"\n== not found; lines: {' '.join(last.get('outcomes') or [])} ==")
                else:
                    stopped = f"the search stopped ({last.get('stage')}): {last.get('error')}"
        if stopped:
            print(f"\n== stopped: {stopped} ==")
        if not lifted:
            print("\n== straight up ==", flush=True)
            lifted = True
            up("lift_end")
    except KeyboardInterrupt:
        # peg_search runs in the container and does not get the Ctrl-C: its motion goes on to its end.
        interrupted = True
        stopped = "Ctrl-C: not lifted, robot.launch not restarted"
        print(f"\n== {stopped}. A motion under way goes on to its end: use the e-stop to stop it now ==", flush=True)
    finally:
        summary.update(stopped=stopped, touch_heights_mm=[h * 1e3 for h in heights], search={
            k: last.get(k) for k in ("ok", "error", "outcomes", "found", "found_tip", "found_drop_m", "deepest_m",
                                     "landings_m", "end_tip")})
        (out / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
        tip = last.get("found_tip") or [None, None, None]
        mm = lambda v: None if v is None else float(v) * 1e3  # noqa: E731
        place = summary.get("found_from_camera_mm") or {}
        _report(session.path, {
            "run": out.name, "result": summary["result"], "stop_reason": stopped or "",
            **{f"corner{i + 1}_z_mm": (heights[i] * 1e3 if i < len(heights) else None) for i in range(4)},
            "square_z_mm": mm(plane["point"][2]) if plane else None, "square_tilt_deg": plane["tilt_deg"] if plane else None,
            "misfit_mm": mm(plane["misfit_m"]) if plane else None, "camera_z_mm": mm(axis[2]),
            "hole_x_mm": mm(tip[0]), "hole_y_mm": mm(tip[1]), "hole_z_mm": mm(tip[2]),
            "drop_mm": mm(last.get("found_drop_m")), "from_camera_along_mm": place.get("along"),
            "from_camera_across_mm": place.get("across"), "lines": " ".join(last.get("outcomes") or [])})
        if not interrupted:
            insert.start_launch(cfg, s)
    if stopped:
        raise PipelineError(f"{stopped}; results in {out}")
    print(f"\ndone: {summary['result']}; results in {out}")
