"""`pipeline paper` (2026-12-18): the data for the paper, the switch in 10 places, one run of the command per place.

Every placement is a session folder of its own (sessions/paper_<date>/trial_NN), so the working steps run unchanged:
  1. the arm waits at the photo pose while the operator moves and fixes the switch;
  2. `locate`: the switch and its DC port in the Franka base frame, and the RMS of the photos kept;
  3. the hand check: the robot stops above the port the camera found and lets go; the operator guides the held plug 2-3 mm
     into the jack, once;
  4. up to ATTEMPTS runs of `find` (4 touches on the black square, then the flat search over all its lines), each aimed
     at the camera's port, never corrected with the hand check.
trial.yaml is written after every step, so a stopped run goes on from there; the CSV files and SUMMARY.md are rebuilt from
the trial.yaml files. A failed localisation is kept (locate_failed_<k>). The hand is never commanded.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shlex
import shutil
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from board_pipeline import diagnose, eye_in_hand, find, panda, ros, tuning
from board_pipeline.config import PIPELINE_DIR, Config, PipelineError, deep_merge, load_yaml
from board_pipeline.session import BOARD_POSE, CALIBRATION, DONE, REUSED, Context, Session, run_stage

PLACEMENTS = 10
ATTEMPTS = 3
HOLE = "dc_jack"
ABOVE_PORT_M = 0.060
POSTURE_TOL_RAD = 0.35     # the hand check may leave the arm this far from its posture above the port
STATE = "trial.yaml"
SURFACE_Z = eye_in_hand.SURFACE_Z
# The trials' settings over the session's: no detour through READY (the arm is at the photo pose already), no automatic
# retry of a move that stopped on a force. plan.workers stays 1: the camera node died ("Failed to poll cameras") while 8
# processes planned (2026-12-18 16:38).
OVERRIDES = {"eye_in_hand": {"capture_args": ["--no-ready"]},
             "insert": {"free_air_trip_retries": 0}}
GUIDE = ("hand check: guide the plug 2-3 mm into the jack (the centre pin centres it), do not push further, "
         "let go of the buttons")
GUIDE_IN = ("hand check: the plug is IN the jack. Press the guiding buttons, let the plug settle by itself without pulling "
            "it out, let go of the buttons")
AUTO = False   # --auto: no Enter before the moves (the switch already stands in its new place)
PROTOCOL = "insert"   # new placements: the robot also plugs in, the hand check comes after it ("find": placements 1-6)
RELEASE = ("\nNow pull the plug out and raise it about 5 cm above the switch. Let go of the buttons and of the arm, "
           "then Enter > ")


# ================================================================= geometry
def _list(v) -> list:
    return [float(x) for x in np.ravel(v)]


def _point(T, xy) -> np.ndarray:
    """A point of the panel's outer face (board x, y) in the base frame, mm."""
    return (np.asarray(T) @ np.array([xy[0], xy[1], SURFACE_Z, 1.0]))[:3] * 1e3


def rpy_deg(T) -> np.ndarray:
    """roll, pitch, yaw about the base's fixed x, y, z axes: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    return Rotation.from_matrix(np.asarray(T)[:3, :3]).as_euler("xyz", degrees=True)


def port_xy(session: Session) -> np.ndarray:
    hole = load_yaml(session.cfg.path(session.cfg["holes"]))["holes"][HOLE]
    return np.array([float(hole["x_m"]), float(hole["y_m"])])


def _rms(v) -> float:
    return float(np.sqrt(np.mean(np.square(v))))


# ================================================================== reports
def vision_report(session: Session) -> dict:
    """The located switch, its port, and how well the kept photos agree, from a finished `locate`."""
    eye_in_hand.use_board_extent(session.cfg)
    cal = eye_in_hand.Calibration.load(session.require(CALIBRATION, "no camera calibration"))
    data = json.loads(session.require(BOARD_POSE, "run `pipeline locate` first").read_text())
    final, kept = np.asarray(data["T_base_board"]), set(data["quality"]["per_view_spread_mm"])
    port, limit = port_xy(session), float(session.cfg["eye_in_hand"]["max_mad_px"])
    photos, offsets, ports, angles = [], [], [], []
    for view in sorted(p for p in session.step_dir("locate", "fit").iterdir() if p.is_dir()):
        fit_file = view / "board_fit.json"
        if not fit_file.exists():
            photos.append({"photo": view.name, "status": "dropped: no fit"})
            continue
        fit = json.loads(fit_file.read_text())
        q = np.asarray(json.loads((view / "joints.json").read_text())["measured_joints"], float)
        T = cal.base_board(q, np.asarray(fit["T_cam_board"]))
        used = view.name in kept
        photos.append({
            "photo": view.name,
            "status": "kept" if used else "dropped: large pixel error" if fit["mad_px"] > limit
            else "dropped: disagrees with the others",
            "rms_px": float(fit["rms_px"]), "median_px": float(fit["mad_px"]), "edge_points": int(fit["n"]),
            "corner_distance_to_final_mm": eye_in_hand.corner_distance_mm(T, final),
            "port_mm": _list(_point(T, port)), "rpy_deg": _list(rpy_deg(T)),
            "camera_distance_mm": float(np.linalg.norm(np.asarray(fit["T_cam_board"])[:3, 3]) * 1e3)})
        if used:
            offsets.append(((T - final) @ eye_in_hand.POINTS)[:3].T * 1e3)
            ports.append(_point(T, port) - _point(final, port))
            relative = Rotation.from_matrix(T[:3, :3] @ final[:3, :3].T).as_rotvec(degrees=True)
            angles.append(relative)
    used = [p for p in photos if p["status"] == "kept"]
    points = np.array([p["edge_points"] for p in used], float)
    return {
        "switch_mm": _list(_point(final, (0.0, 0.0))), "switch_rpy_deg": _list(rpy_deg(final)),
        "port_mm": _list(_point(final, port)), "T_base_board": final.tolist(),
        "photos_taken": len(photos), "photos_kept": len(used),
        "rms_px": float(np.sqrt(np.sum(points * np.square([p["rms_px"] for p in used])) / points.sum())),
        "rms_mm": _rms(np.linalg.norm(np.concatenate(offsets), axis=1)),
        "max_mm": max(p["corner_distance_to_final_mm"] for p in used),
        "port_rms_mm": _rms(np.linalg.norm(ports, axis=1)),
        "rotation_rms_xyz_deg": [_rms(a) for a in np.array(angles).T], "photos": photos}


def hand_report(record: dict, lean_deg) -> dict:
    """The hand check from diagnose.touch_hole's record: camera minus real position of the port."""
    lean = np.sin(np.radians(np.asarray(lean_deg, float)))
    axis = np.asarray(record["R_base_tcp_true"]) @ np.r_[lean, math.sqrt(1.0 - float(lean @ lean))]
    base, panel = np.asarray(record["probe_error_base_m"]) * 1e3, np.asarray(record["probe_error_board_m"]) * 1e3
    nominal = np.asarray(record["probe_error_no_joint_offsets_base_m"]) * 1e3
    return {"port_mm": _list(np.asarray(record["tip_true_m"]) * 1e3),
            "camera_minus_hand_mm": _list(base), "camera_minus_hand_xy_mm": float(math.hypot(base[0], base[1])),
            "camera_minus_hand_panel_mm": _list(panel),
            "without_joint_offsets_camera_minus_hand_mm": _list(nominal),
            "plug_tilt_deg": math.degrees(math.acos(min(1.0, -float(axis[2])))), "record": record}


def attempt_report(folder: Path) -> dict:
    """One run of `find` from its summary.yaml."""
    s = yaml.safe_load((folder / "summary.yaml").read_text())
    search, plane, tip = s.get("search") or {}, s.get("plane"), (s.get("search") or {}).get("found_tip")
    lines = list(search.get("outcomes") or [])
    out = {"folder": folder.name, "result": s["result"], "reason": s.get("stopped"), "lines": lines,
           "corner_heights_mm": s.get("touch_heights_mm") or [], "touches_reused": bool(s.get("touches_reused")),
           "line_offsets_mm": s.get("line_offsets_mm") or [], "landings_mm": [
               None if v is None else float(v) * 1e3 for v in search.get("landings_m") or []]}
    if s.get("insertion"):
        out.update(inserted=bool(s["insertion"]["inserted"]), insertion=s["insertion"])
    if plane:
        out["plane"] = plane
        out["square"] = {"height_mm": plane["point"][2] * 1e3, "tilt_deg": plane["tilt_deg"],
                         "misfit_mm": plane["misfit_m"] * 1e3, "point_m": plane["point"], "slope": plane["slope"]}
    if s["result"] == "found" and tip:
        out.update(found_on_line=len(lines), hole_mm=_list(np.asarray(tip) * 1e3),
                   drop_mm=float(search["found_drop_m"]) * 1e3,
                   hole_minus_camera_mm=_list((np.asarray(tip) - np.asarray(s["camera_axis_m"]))[:2] * 1e3),
                   hole_minus_camera_slide_mm=[s["found_from_camera_mm"]["along"], s["found_from_camera_mm"]["across"]])
    return out


def hand_depth_mm(state: dict) -> float | None:
    """How far below the black square (touched with the same plug) the plug was in the hand check."""
    squares = [a["square"] for a in state.get("attempts") or [] if a.get("square")]
    if not squares or not state.get("hand_check"):
        return None
    hand = np.asarray(state["hand_check"]["port_mm"]) / 1e3
    p, slope = np.asarray(squares[-1]["point_m"]), np.asarray(squares[-1]["slope"])
    return float(p[2] + slope @ (hand[:2] - p[:2]) - hand[2]) * 1e3


def pivot_quality(path: Path, dq) -> dict:
    """The plug tip from a pivot_calibration file's joint angles, solved as the robot uses it (with the joint offsets dq)."""
    poses = [panda.fk(np.asarray(s["q"], float) + dq, "panda_hand_tcp") for s in load_yaml(path)["samples"]]
    a = np.vstack([np.c_[T[:3, :3], -np.eye(3)] for T in poses])
    b = -np.concatenate([T[:3, 3] for T in poses])
    x = np.linalg.lstsq(a, b, rcond=None)[0]
    r = np.linalg.norm((a @ x - b).reshape(-1, 3), axis=1) * 1e3
    cov = np.linalg.inv(a.T @ a) * float(np.sum((a @ x - b) ** 2)) / (len(b) - 6)
    return {"poses": len(poses), "tip_mm": _list(x[:3] * 1e3), "rms_mm": _rms(r), "max_mm": float(r.max()),
            "sd_mm": _list(np.sqrt(np.diag(cov))[:3] * 1e3)}


# =================================================================== motion
def _tip(session: Session) -> np.ndarray:
    tip = tuning.tip_tcp_m(tuning.load(session.path))
    if tip is None:
        raise PipelineError(f"{tuning.FILE_NAME} has no plug tip (plug_tip.from_flange_mm)")
    return np.r_[tip + [0.0, 0.0, 0.003], 1.0]   # the face is up to ~3 mm beyond the pivot's point


def tip_z(q, tip) -> float:
    return float((panda.fk(np.asarray(q, float), "panda_hand_tcp") @ tip)[2])


def lowest_tip(qa, qb, tip) -> float:
    """The plug's lowest height on the straight joint move qa -> qb."""
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    return min(tip_z(qa + s * (qb - qa), tip) for s in np.linspace(0.0, 1.0, 60))


def route(now, goal, tip, top_z: float) -> list | None:
    """The joint poses to drive through to goal, direct or over READY, the plug never much lower than where it starts
    or 40 mm above the switch; None when neither is clear."""
    floor = min(tip_z(now, tip), top_z + 0.040) - 0.005
    if lowest_tip(now, goal, tip) >= floor:
        return [np.asarray(goal, float)]
    if min(lowest_tip(now, panda.READY, tip), lowest_tip(panda.READY, goal, tip)) >= floor:
        return [panda.READY.copy(), np.asarray(goal, float)]
    return None


def _joints(cfg: Config) -> np.ndarray:
    q = ros.current_joints(cfg)
    if q is None:
        raise PipelineError("no joint angles from the robot (is robot.launch running?)")
    return np.asarray(q, float)


def drive(session: Session, goal, name: str, message: str, top_z: float) -> None:
    """A joint move by the ROS controller (the photo tool without photos), after Enter; nothing when already there."""
    cfg, e = session.cfg, session.cfg["eye_in_hand"]
    ros.check_robot_ready(cfg)
    now = _joints(cfg)
    if np.abs(now - goal).max() < 0.02:
        return
    poses = route(now, goal, _tip(session), top_z)
    if poses is None:
        raise PipelineError("no clear way there: the plug would pass too low over the switch. Raise the arm by hand first")
    if AUTO:
        print(f"\n{message}", flush=True)
    else:
        input(f"\n{message}\nKeep the e-stop at hand. Enter = go, Ctrl-C = stop... ")
    moves = session.path / "moves"
    moves.mkdir(exist_ok=True)
    path = moves / f"{len(list(moves.glob('*.yaml'))) + 1:02d}_{name}.yaml"
    path.write_text(yaml.safe_dump({"joint_names": panda.JOINT_NAMES,
                                    "poses": [{"joints": [round(float(v), 6) for v in q]} for q in poses]}))
    ros.rosrun(cfg, "panda_calibration", "run_calibration_capture", "--reuse", ros.container_path(cfg, path),
               "--cameras", ros.container_path(cfg, cfg.path(e["cameras_config"])),
               "--config", ros.container_path(cfg, cfg.path(cfg["robot"]["config"])),
               "--out", ros.container_path(cfg, moves), "--speed-scale", e["speed_scale"],
               "--timeout-scale", e.get("timeout_scale", 1.0), "--dry-run", "--no-ready", interactive=True)


def above_port(session: Session, tool, target: Path) -> np.ndarray:
    """The commanded joints with the plug ABOVE_PORT_M above the port the camera found, the elbow up as `find` has it."""
    source = json.loads(Path(target).read_text())["source"]
    dq = eye_in_hand.Calibration.load(session.path / CALIBRATION).dq
    goal = tool.tcp_pose(np.asarray(source["T_base_board_true_frame"]), SURFACE_Z)
    goal[2, 3] += ABOVE_PORT_M
    q, residual = panda.ik(goal, np.asarray(source["q_command_rad"]) + dq, arm_angle_rad=float(tool.arm_angle))
    margin = float(np.min(np.minimum(q - panda.LOWER, panda.UPPER - q)))
    if residual > 1e-3 or margin < 0.1:
        raise PipelineError(f"the robot cannot stand above the port here (joint margin {margin:.2f} rad): move the "
                            "switch nearer the middle of the table")
    return q - dq


# ==================================================================== trial
def _save(session: Session, state: dict) -> None:
    (session.path / STATE).write_text(yaml.safe_dump(state, sort_keys=False, default_flow_style=None, width=120))


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _top_z(state: dict, session: Session) -> float:
    """The panel's height (m): this trial's, else the last known one."""
    if state.get("vision"):
        return state["vision"]["switch_mm"][2] / 1e3
    return float(state.get("last_top_z", 0.0897))


def print_vision(v: dict) -> None:
    x, y, z = v["switch_mm"]
    r, p, w = v["switch_rpy_deg"]
    print(f"\n== SWITCH in the Franka base frame ==\n  panel centre  x {x:8.2f}   y {y:8.2f}   z {z:8.2f} mm"
          f"\n  orientation   roll {r:6.2f}   pitch {p:6.2f}   yaw {w:7.2f} deg"
          f"\n  DC PORT       x {v['port_mm'][0]:8.2f}   y {v['port_mm'][1]:8.2f}   z {v['port_mm'][2]:8.2f} mm"
          f"\n  photos kept {v['photos_kept']} of {v['photos_taken']}; RMS of the kept ones {v['rms_px']:.2f} px, "
          f"{v['rms_mm']:.2f} mm at the panel's corners, {v['port_rms_mm']:.2f} mm at the port", flush=True)


def photos(session: Session, state: dict) -> None:
    ctx = Context(session, session.cfg, SimpleNamespace(here=True, yes=AUTO))
    steps = eye_in_hand.make_steps("locate")
    look = np.asarray(load_yaml(session.cfg.path(session.cfg["eye_in_hand"]["look_pose"]))["poses"][0]["joints"], float)
    while True:
        drive(session, look, "photo_pose", "The arm goes up to the photo pose.", _top_z(state, session))
        if not AUTO and not (session.path / "locate" / "1_look" / DONE).exists():
            again = bool(state.get("vision_failures"))
            note = input("\nCorrect the switch or the light, then step back. Enter = photos... " if again else
                         "\nMOVE THE SWITCH to its new place and fix it, the jack up. Then step back.\n"
                         "Type a note if you want one. Enter = photos... ").strip()
            if note:
                state["note"] = note
            _save(session, state)
        try:
            run_stage(ctx, "locate", steps, False, None, on_rerun=lambda: session.invalidate(BOARD_POSE, "targets"))
            break
        except PipelineError as error:
            failed = next(s.name for i, s in enumerate(steps, 1)
                          if not (session.path / "locate" / f"{i}_{s.name}" / DONE).exists())
            if failed in ("look", "capture"):
                raise   # the camera or the robot, not the method: fix it, run again, it goes on there
            failures = state.setdefault("vision_failures", [])
            failures.append({"step": failed, "error": str(error), "time": _now()})
            (session.path / "locate").rename(session.path / f"locate_failed_{len(failures)}")
            _save(session, state)
            print(f"\n== the camera did not locate the switch ({failed}): {error} ==")
            if AUTO:
                raise PipelineError("stopped; correct the switch or the light and run the same command again") from error
            if input("Enter = photograph again, q = stop > ").strip().lower() == "q":
                raise PipelineError("stopped; run `pipeline paper` again to go on with this placement") from error
    state["vision"] = vision_report(session)
    _save(session, state)


def go_above(session: Session, state: dict, holes: dict, probe_target) -> None:
    tool, _, target, _ = probe_target(session, holes, HOLE, None, 0.0, 0.0, joint_correction=True)
    goal = above_port(session, tool, target)
    state["above_port_q"] = _list(goal)
    drive(session, goal, "above_port", f"The robot goes {ABOVE_PORT_M * 1e3:.0f} mm above the port the camera found.",
          _top_z(state, session))
    _save(session, state)


def hand_check(session: Session, state: dict, holes: dict, probe_target) -> None:
    inside = bool(state.get("inserted"))   # the robot has plugged in and stands there: no move, the plug stays in
    if not inside:
        go_above(session, state, holes, probe_target)
    out = session.path / "hand_check"
    out.mkdir(exist_ok=True)
    record = diagnose.touch_hole(session, holes, HOLE, None, out, "hand check", GUIDE_IN if inside else GUIDE,
                                 spec_extra={"release_prompt": RELEASE})
    if record is None:
        raise PipelineError("no hand check recorded; run `pipeline paper` again to repeat it")
    lean = tuning.load(session.path)["plug_tip"].get("lean_deg") or [0.0, 0.0]
    state["hand_check"] = h = {**hand_report(record, lean), "plugged_in": inside}
    _save(session, state)
    print(f"\n== camera minus real port: x {h['camera_minus_hand_mm'][0]:+.2f}, y {h['camera_minus_hand_mm'][1]:+.2f} mm "
          f"in base, {h['camera_minus_hand_xy_mm']:.2f} mm together ==", flush=True)


def _search_posture(session: Session, state: dict) -> None:
    """After hand guiding the arm may stand where a straight move is impossible (2026-12-18 15:32): back above the port."""
    ros.ensure_launch(session.cfg)
    now, goal = _joints(session.cfg), np.asarray(state["above_port_q"])
    off = float(np.abs(now - goal).max())
    if off <= POSTURE_TOL_RAD:
        return
    above = tip_z(now, _tip(session)) - _top_z(state, session)
    if above < 0.030:
        raise PipelineError(f"the arm is {math.degrees(off):.0f} deg from its search posture and the plug only "
                            f"{above * 1e3:.0f} mm above the switch: free the arm and raise it by hand first")
    drive(session, goal, "back_above_port", f"The hand check left the arm {math.degrees(off):.0f} deg from its search "
          "posture: it goes back above the port.", _top_z(state, session))


def _fault(done: list[dict]) -> bool:
    """The last attempt stopped on a force or another error (not just touches that miss a plane): Enter before the next."""
    last = done[-1] if done else {}
    why = last.get("reason") or (last.get("insertion") or {}).get("error")
    return bool(why) and "do not fit the black square" not in why


def search(session: Session, state: dict, probe_target) -> None:
    attempts, runs = state.setdefault("attempts", []), session.path / "find"
    push = state.get("protocol") == "insert"
    good = lambda a: a["result"] == "found" and (a.get("inserted") or not push)  # noqa: E731
    while True:
        done = [a for a in attempts if a["counted"]]
        if len(done) >= ATTEMPTS or (done and good(done[-1])):
            break
        _search_posture(session, state)
        number = len(done) + 1
        # The square is touched once: a search that went to its end without the hole leaves the plane good for the next.
        old = done[-1] if done and done[-1]["result"] in ("not found", "found") and done[-1].get("plane") else None
        touched = old and {"plane": old["plane"], "heights_m": [h / 1e3 for h in old["corner_heights_mm"]]}
        print(f"\n== attempt {number} of {ATTEMPTS} to find the hole ==", flush=True)
        before, error = set(runs.glob("*")), None
        try:
            find.run(session, SimpleNamespace(hole=HOLE, touch_only=False, dry_run=False, touched=touched, press_in=push,
                                              auto=AUTO and not _fault(done)), probe_target)
        except PipelineError as e:
            error = e
        new = sorted(p for p in set(runs.glob("*")) - before if (p / "summary.yaml").exists())
        if not new:
            raise error or PipelineError("the search left no result")
        row = attempt_report(new[-1])
        # An attempt is the touches and the search: one that never got to the touches, or that the operator stopped, is
        # kept but not counted.
        counted = bool((new[-1] / "touches.json").exists() or row["lines"]) and not str(row["reason"] or "").startswith("Ctrl-C")
        attempts.append({"attempt": number, "counted": counted, **row})
        _save(session, state)
        if not counted:
            raise error or PipelineError(f"not an attempt: {row['reason']}")
        if row["result"] == "found":
            print(f"\n== attempt {number}: hole FOUND on line {row['found_on_line']}"
                  + ("" if not push else ", PLUGGED IN" if row.get("inserted") else ", NOT plugged in") + " ==", flush=True)
        else:
            print(f"\n== attempt {number} of {ATTEMPTS} FAILED: {row['reason'] or 'no hole on any line'} ==", flush=True)
        if error is not None and row["result"] == "found":
            state["found_then"] = str(error)
    done = [a for a in attempts if a["counted"]]
    hit = next((a for a in done if a["result"] == "found"), None)
    state["result"], state["found_on_attempt"] = ("found", hit["attempt"]) if hit else ("FAILED", None)
    if push:
        state["inserted"] = bool(done[-1].get("inserted"))
        state["inserted_on_attempt"] = done[-1]["attempt"] if state["inserted"] else None
    state["finished"] = _now()
    _save(session, state)


def insert_again(session: Session, state: dict, probe_target, deeper_mm: float) -> None:
    """Only the push, once more, at the hole this placement's search found (--insert-again); kept apart from the attempts."""
    hit = next((a for a in reversed(state.get("attempts") or []) if a["result"] == "found" and a.get("plane")), None)
    if hit is None or not 0.0 <= deeper_mm <= 2.0:
        raise PipelineError("--insert-again needs a placement whose hole was found, and 0 to 2 mm deeper")
    ros.ensure_launch(session.cfg)
    above = tip_z(_joints(session.cfg), _tip(session)) - hit["square"]["height_mm"] / 1e3
    if above < 0.030:
        raise PipelineError(f"the plug is only {above * 1e3:.0f} mm above the switch: pull it out and raise it 5 cm by hand first")
    _search_posture(session, state)
    runs = session.path / "find"
    before = set(runs.glob("*"))
    try:
        find.run(session, SimpleNamespace(
            hole=HOLE, touch_only=False, dry_run=False, press_in=True, auto=AUTO, deeper_mm=deeper_mm,
            at_hole=[v / 1e3 for v in hit["hole_mm"]],
            touched={"plane": hit["plane"], "heights_m": [h / 1e3 for h in hit["corner_heights_mm"]]}), probe_target)
    finally:
        for run_dir in sorted(p for p in set(runs.glob("*")) - before if (p / "summary.yaml").exists()):
            state.setdefault("insert_again", []).append({"deeper_mm": deeper_mm, "time": _now(), **attempt_report(run_dir)})
            _save(session, state)


# =================================================================== tables
def _cell(v):
    return "" if v is None else f"{v:.3f}" if isinstance(v, float) else v


def _csv(path: Path, rows: list[dict]) -> None:
    names = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(names)
        w.writerows([_cell(row.get(n)) for n in names] for row in rows)


def _xyz(prefix: str, values, names=("x", "y", "z"), unit="mm") -> dict:
    return {f"{prefix}_{n}_{unit}": (None if values is None else float(values[i])) for i, n in enumerate(names)}


def trial_row(state: dict) -> dict:
    v, h = state.get("vision") or {}, state.get("hand_check") or {}
    done = [a for a in state.get("attempts") or [] if a["counted"]]
    squares, hit = [a["square"] for a in done if a.get("square")], next((a for a in done if a["result"] == "found"), {})
    hole, real = hit.get("hole_mm"), h.get("port_mm")
    square = squares[-1] if squares else {}
    return {
        "trial": state["trial"], "started": state.get("started"), "finished": state.get("finished"),
        "note": state.get("note"), "result": state.get("result") or "not finished",
        "found_on_attempt": state.get("found_on_attempt"), "attempts": len(done), "found_on_line": hit.get("found_on_line"),
        **_xyz("switch", v.get("switch_mm")), **_xyz("switch", v.get("switch_rpy_deg"), ("roll", "pitch", "yaw"), "deg"),
        **_xyz("port_camera", v.get("port_mm")),
        "photos_taken": v.get("photos_taken"), "photos_kept": v.get("photos_kept"), "rms_kept_px": v.get("rms_px"),
        "rms_kept_mm": v.get("rms_mm"), "max_kept_mm": v.get("max_mm"), "port_rms_kept_mm": v.get("port_rms_mm"),
        "failed_localisations": len(state.get("vision_failures") or []),
        **_xyz("port_hand", real), **_xyz("camera_minus_hand", h.get("camera_minus_hand_mm"), ("x", "y")),
        "camera_minus_hand_xy_mm": h.get("camera_minus_hand_xy_mm"),
        **_xyz("camera_minus_hand_panel", h.get("camera_minus_hand_panel_mm"), ("x", "y")),
        **_xyz("without_offsets_camera_minus_hand", h.get("without_joint_offsets_camera_minus_hand_mm"), ("x", "y")),
        "hand_plug_tilt_deg": h.get("plug_tilt_deg"), "hand_plug_depth_mm": None if h.get("plugged_in") else hand_depth_mm(state),
        "robot_plugs_in": "yes" if state.get("protocol") == "insert" else "no",
        "inserted": None if state.get("inserted") is None else "yes" if state["inserted"] else "no",
        "inserted_on_attempt": state.get("inserted_on_attempt"),
        "inserted_depth_mm": (done[-1].get("insertion") or {}).get("depth_mm") if state.get("inserted") else None,
        "square_height_mm": square.get("height_mm"), "square_tilt_deg": square.get("tilt_deg"),
        "square_misfit_mm": square.get("misfit_mm"),
        "square_minus_camera_height_mm": square["height_mm"] - v["port_mm"][2] if square and v else None,
        **_xyz("hole_found", hole), "hole_drop_mm": hit.get("drop_mm"),
        **_xyz("hole_minus_camera", hit.get("hole_minus_camera_mm"), ("x", "y")),
        **_xyz("hole_minus_hand", np.subtract(hole, real) if hole and real else None, ("x", "y"))}


def attempt_rows(state: dict) -> list[dict]:
    rows = []
    for a in state.get("attempts") or []:
        corners, square = [*a["corner_heights_mm"], *[None] * 4][:4], a.get("square") or {}
        along = a.get("hole_minus_camera_slide_mm") or [None, None]
        rows.append({"trial": state["trial"], "attempt": a["attempt"], "counted": "yes" if a["counted"] else "no",
                     "result": a["result"], "inserted": None if a.get("inserted") is None else "yes" if a["inserted"] else "no",
                     "reason": a.get("reason") or (a.get("insertion") or {}).get("error"), "found_on_line": a.get("found_on_line"),
                     "lines": " | ".join(map(str, a["lines"])),
                     "line_offsets_mm": " | ".join(f"{v:+.1f}" for v in a.get("line_offsets_mm") or []),
                     "touches": "reused" if a.get("touches_reused") else "new",
                     **{f"corner{i + 1}_height_mm": c for i, c in enumerate(corners)},
                     "square_height_mm": square.get("height_mm"), "square_tilt_deg": square.get("tilt_deg"),
                     "square_misfit_mm": square.get("misfit_mm"), **_xyz("hole", a.get("hole_mm")),
                     "hole_drop_mm": a.get("drop_mm"), "hole_minus_camera_along_slide_mm": along[0],
                     "hole_minus_camera_across_slide_mm": along[1], "folder": f"trial_{state['trial']:02d}/find/{a['folder']}"})
    return rows


def photo_rows(state: dict) -> list[dict]:
    return [{"trial": state["trial"], "photo": p["photo"], "status": p["status"], "rms_px": p.get("rms_px"),
             "median_px": p.get("median_px"), "edge_points": p.get("edge_points"),
             "corner_distance_to_final_mm": p.get("corner_distance_to_final_mm"),
             "camera_distance_mm": p.get("camera_distance_mm"), **_xyz("port", p.get("port_mm")),
             **_xyz("switch", p.get("rpy_deg"), ("roll", "pitch", "yaw"), "deg")}
            for p in (state.get("vision") or {}).get("photos", [])]


def unwrap_deg(values) -> np.ndarray:
    """Angles moved by whole turns so that they lie in the shortest arc holding them all."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return v
    a = np.sort(np.mod(v, 360.0))
    start = a[(int(np.argmax(np.diff(np.r_[a, a[0] + 360.0]))) + 1) % len(a)]
    out = start + np.mod(v - start, 360.0)
    return out - 360.0 * np.round(out.mean() / 360.0)


def _table(head: list[str], rows: list[list]) -> list[str]:
    text = lambda v: "-" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)  # noqa: E731
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(text(v) for v in row) + " |" for row in rows)]


def _stats(rows: list[dict], key: str, angle: bool = False) -> np.ndarray:
    v = np.array([r[key] for r in rows if r.get(key) is not None], float)
    return unwrap_deg(v) if angle else v


def summary_text(states: list[dict]) -> str:
    rows = [trial_row(s) for s in states]
    done = [r for r in rows if r["result"] in ("found", "FAILED")]
    sd = lambda v: float(v.std(ddof=1)) if len(v) > 1 else None  # noqa: E731
    lines = ["# Summary: locating the switch and finding its DC port", "",
             f"{len(done)} of {PLACEMENTS} placements finished. Written by `pipeline paper` on {_now()}. "
             "Methods and definitions: README.md. All positions are in the Franka base frame (panda_link0).", "",
             "## Placements", ""]
    lines += _table(["#", "x mm", "y mm", "z mm", "roll deg", "pitch deg", "yaw deg", "photos kept", "RMS px", "RMS mm",
                     "camera error x mm", "y mm", "total mm", "square tilt deg", "result"],
                    [[r["trial"], *(r[f"switch_{k}"] for k in ("x_mm", "y_mm", "z_mm", "roll_deg", "pitch_deg", "yaw_deg")),
                      f"{r['photos_kept']}/{r['photos_taken']}", r["rms_kept_px"], r["rms_kept_mm"],
                      r["camera_minus_hand_x_mm"], r["camera_minus_hand_y_mm"], r["camera_minus_hand_xy_mm"],
                      r["square_tilt_deg"],
                      (f"found, attempt {r['found_on_attempt']}" if r["result"] == "found" else r["result"])
                      + {"yes": "; plugged in", "no": "; NOT plugged in"}.get(r["inserted"], "")] for r in rows])
    lines += ["", "## Spread of the switch pose over the placements", ""]
    spread = []
    for key, name in (("x_mm", "x mm"), ("y_mm", "y mm"), ("z_mm", "z mm"), ("roll_deg", "roll deg"),
                      ("pitch_deg", "pitch deg"), ("yaw_deg", "yaw deg")):
        v = _stats(rows, f"switch_{key}", key.endswith("deg"))
        if len(v):
            spread.append([name, float(v.min()), float(v.max()), float(np.ptp(v)), float(v.mean()), sd(v)])
    lines += _table(["", "min", "max", "range", "mean", "SD"], spread)
    errors = [(name, _stats(rows, key)) for key, name in (
        ("camera_minus_hand_x_mm", "base x"), ("camera_minus_hand_y_mm", "base y"),
        ("camera_minus_hand_panel_x_mm", "along the panel (to the jack)"), ("camera_minus_hand_panel_y_mm", "across the panel"),
        ("camera_minus_hand_xy_mm", "total in the plane"))]
    lines += ["", "## Camera error: port from the camera minus port touched by hand, mm", "",
              *_table(["", "n", "mean", "SD", "RMS", "largest"],
                      [[n, len(v), float(v.mean()), sd(v), _rms(v), float(np.abs(v).max())] for n, v in errors if len(v)]),
              "", "The hand check contains the error of the tool tip and of the robot's kinematics.", "",
              "## Finding the hole", ""]
    found = [r for r in done if r["result"] == "found"]
    for k in range(1, ATTEMPTS + 1):
        lines.append(f"- found on attempt {k}: {sum(r['found_on_attempt'] == k for r in found)} of {len(done)}")
    lines += [f"- failed after {ATTEMPTS} attempts: {len(done) - len(found)} of {len(done)}", ""]
    pushed = [r for r in done if r["inserted"]]
    if pushed:
        lines[-1:] = [f"- plugged in by the robot: {sum(r['inserted'] == 'yes' for r in pushed)} of {len(pushed)} placements "
                      "in which it was asked to", ""]
    touch = [(name, _stats(rows, key)) for key, name in (
        ("hole_minus_hand_x_mm", "hole found minus hand, base x mm"), ("hole_minus_hand_y_mm", "hole found minus hand, base y mm"),
        ("square_tilt_deg", "black square's tilt deg"), ("square_misfit_mm", "4 touches from one plane mm"),
        ("square_minus_camera_height_mm", "square's height, touch minus camera mm"),
        ("hand_plug_depth_mm", "plug's depth in the hand check mm"),
        ("inserted_depth_mm", "plugged in: depth below the black square mm"))]
    lines += _table(["", "n", "mean", "SD", "min", "max"],
                    [[n, len(v), float(v.mean()), sd(v), float(v.min()), float(v.max())] for n, v in touch if len(v)])
    lines += ["", "The hole counts as found where the plug starts to drop, up to about 0.7 mm before the port's centre.", ""]
    return "\n".join(lines)


def states(root: Path) -> list[dict]:
    return [yaml.safe_load(p.read_text()) for p in sorted(root.glob(f"trial_[0-9][0-9]/{STATE}"))]


def write_tables(root: Path) -> None:
    located = [s for s in states(root) if s.get("vision")]
    _csv(root / "trials.csv", [trial_row(s) for s in located])
    _csv(root / "attempts.csv", [r for s in located for r in attempt_rows(s)])
    _csv(root / "photos.csv", [r for s in located for r in photo_rows(s)])
    (root / "SUMMARY.md").write_text(summary_text(located))


# =============================================================== experiment
def readme_text(setup: Session) -> str:
    tuned = tuning.load(setup.path)
    f, tip = tuning.flat_search(tuned), tuning.tip_tcp_m(tuned) * 1e3
    lean = tuned["plug_tip"]["lean_deg"]
    cal = json.loads((setup.path / CALIBRATION).read_text())
    dq = np.array([cal["joint_offsets_rad"][n] for n in panda.JOINT_NAMES])
    pivot = next(p for p in sorted((setup.path / "tips").glob("pivot_2*.yaml"), reverse=True))
    with_dq, nominal = pivot_quality(pivot, dq), pivot_quality(pivot, np.zeros(7))
    if np.abs(np.subtract(with_dq["tip_mm"], tip)).max() > 0.02:
        raise PipelineError(f"{pivot.name} gives the tip {with_dq['tip_mm']}, {tuning.FILE_NAME} uses {tip.tolist()}")
    vec = lambda v, d=2: "[" + ", ".join(f"{x:.{d}f}" for x in v) + "]"  # noqa: E731
    offsets = ", ".join(f"J{i + 1} {v * 1e3:+.2f}" for i, v in enumerate(dq) if v)
    k, reach = f["stiffness"], (f["lines"] - 1) / 2 * f["spacing_m"] * 1e3
    return f"""# Locating a switch with a wrist camera and finding its DC port by touch: data

Robot: Franka Emika Panda with the Franka Hand, 1 kHz control through libfranka. Camera: Azure Kinect on link 6 (colour
image 3840 x 2160). Object: TP-Link TL-SG1005P switch standing on its side in a printed holder, its DC jack facing up.
Tool: the DC plug (5.4 mm) of its power supply, held in the fingers for the whole experiment. The hand never opens.

The switch is moved by hand to {PLACEMENTS} places. The robot never pushes the plug in; a run ends when the hole is found.

## One placement

1. **Camera.** One photo from a fixed pose finds the switch, then about 8 photos are taken from planned directions. A model
   of the switch's panel is fitted to the edges in every photo. Photos that disagree are removed one by one until every
   kept photo's panel corners are within 2.5 mm of the mean. The mean of the kept photos is the result.
2. **Hand check.** The robot stops {ABOVE_PORT_M * 1e3:.0f} mm above the port found by the camera and is released. The operator guides the held
   plug 2-3 mm into the jack, where the jack's centre pin centres it. The robot's joints then give the port's real position. Once per placement.
3. **Black square.** Four light touches straight down, with the plug's centre 1.5 mm inside (in x and y) the corners of the black plastic around the
   jack, give its height and tilt.
4. **Search.** The plug, parallel to the square, lands on its wide edge and slides over the jack. The hole is found when the
   plug drops {f['depth_m'] * 1e3:g} mm below the square. After a line that misses, or that lands off the square, comes the next one {f['spacing_m'] * 1e3:g} mm to the side, up to {f['lines']} lines ({reach:.2f} mm to each side).

One **attempt** is all the lines of step 4. The square is touched once; attempts 2 and 3 use the same touches (it is touched again
only if the touches did not fit or the search stopped on a force). A placement gets at most {ATTEMPTS} attempts, then it counts as FAILED. Every
attempt starts from the camera's position. The hand check is never used to correct it.

## Calibrations

**Tool tip (TCP), measured on 2026-12-18 before the experiment.** Pivot calibration: a fixed cone in the plug's bore,
{with_dq['poses']} arm poses guided by hand. Tip from the hand's TCP: {vec(with_dq['tip_mm'])} mm, standard deviation {vec(with_dq['sd_mm'])} mm.
**RMS residual {with_dq['rms_mm']:.2f} mm, largest {with_dq['max_mm']:.2f} mm** (without the joint offsets below: RMS {nominal['rms_mm']:.2f} mm, largest {nominal['max_mm']:.2f} mm).
The plug leans {lean[0]:g} deg (hand x) and {lean[1]:g} deg (hand y) in the fingers, measured by laying its face on a flat surface in 3 poses (about 0.65 deg uncertain).

**Joint offsets, reused from the earlier project (repository `franka-ws`), not measured again here.** Calibrated on
2026-11-19 with photos of an AprilGrid and touches of its points (`pipeline/tools/joint_offsets`). True angle = reading +
offset, in mrad: {offsets}. According to that repository J6 is uncertain by 4 mrad, and J1 and J7 cannot be observed
(set to 0). The offsets are used everywhere: camera pose, hand check, touches and search. The hand check is also given without them
(`without_offsets_...`). The original calibration report is not on this computer, so its residual is not quoted.

**Camera, also reused from `franka-ws`.** Lens: 2026-11-19 (AprilGrid, 0.78 px RMS over 38 photos). Mount on link 6: 2026-12-01,
{cal['quality']['views']} photos, leave-one-out error at the board's corners {cal['quality']['loo_median_mm']:.2f} mm (median), {cal['quality']['loo_max_mm']:.2f} mm (largest).

## Search settings

Cartesian impedance control at the plug's tip: stiffness {k[0]:g} / {k[1]:g} / {k[2]:g} N/m (x, y, z) and {k[3]:g} / {k[4]:g} / {k[5]:g} Nm/rad (about x, y, z),
damping ratio {f['damping']:g}. Press {f['press_n']:g} N plus about 2 N from the spring, speed {f['speed_m_s'] * 1e3:g} mm/s. It stops above {f['limit_side_n']:g} N sideways or
{f['limit_down_n']:g} N down. Touches: 2 mm/s, contact at 2.5 N. A square tilted more than {f['max_tilt_deg']:g} deg, or touches more than
{f['max_misfit_m'] * 1e3:g} mm from one plane, end the attempt.

## Definitions

- **Base frame:** panda_link0, x forward, y to the robot's left, z up.
- **Switch pose:** the centre of the panel's outer face. Panel x runs along the panel toward the jack, z out of the panel. Roll,
  pitch and yaw are about the fixed base axes x, y, z (R = Rz(yaw) Ry(pitch) Rx(roll)).
- **RMS of the kept photos:** `rms_kept_px`: distance between the model's edges and the edges in the photos, over all edge points.
  `rms_kept_mm`: distance between each photo's and the final position of the panel's corners and centre. `port_rms_kept_mm`: the same at the port.
- **camera_minus_hand:** port from the camera minus port touched by hand. `..._panel_x/y`: along and across the panel.
- **hole_found:** the plug's position when it starts to drop, up to about 0.7 mm before the port's centre.

## Limits

- The hand check is the reference, but it contains the errors of the tool tip and of the robot's kinematics.
- One hand check per placement, so its own repeatability is not measured. The tool tip was not measured again at the end.
- The cone entered the plug's bore, so the tip's height is uncertain by about 3 mm (the same for every touch). Camera and
  touch are therefore compared in x and y; heights only between touches.

## Files

- `SUMMARY.md`: spread of the switch pose, camera error, attempts needed. `trials.csv`: one row per placement.
- `attempts.csv`: one row per attempt. `photos.csv`: one row per photo, kept or dropped.
- `trial_NN/`: `trial.yaml` (all numbers), `locate/` (photos, joints, fits), `hand_check/`, `find/` (forces and positions at
  1 kHz), `console.log`. `locate_failed_K/`: photos in which the switch was not located.
- `setup/`: the calibrations and settings every placement starts from (comments partly in Polish).
"""


def experiment(base: Session) -> Path:
    """The newest sessions/paper_*, else a new one with the base session's calibrations and settings."""
    sessions = base.cfg.sessions_dir
    existing = sorted(p.parents[1] for p in sessions.glob("paper_*/setup/config.yaml"))
    if existing:
        return existing[-1]
    root = sessions / f"paper_{datetime.now():%Y-%m-%d}"
    setup = root / "setup"
    setup.mkdir(parents=True)
    for name in (CALIBRATION, tuning.FILE_NAME, REUSED):
        shutil.copyfile(base.path / name, setup / name)
    shutil.copytree(base.path / "tips", setup / "tips")
    shutil.copyfile(base.cfg.path(base.cfg["holes"]), setup / "holes_switch.yaml")
    (setup / "config.yaml").write_text(f"# Settings of session {base.name} with `pipeline paper`'s changes (paper.OVERRIDES).\n"
                                       + yaml.safe_dump(deep_merge(base.cfg.data, OVERRIDES), sort_keys=False))
    (root / "README.md").write_text(readme_text(Session(setup)))
    print(f"new experiment {root}; calibrations and settings from session {base.name}")
    return root


def open_trial(root: Path, number: int) -> tuple[Session, dict]:
    path = root / f"trial_{number:02d}"
    if not (path / STATE).exists():
        path.mkdir(exist_ok=True)
        for name in ("config.yaml", CALIBRATION, tuning.FILE_NAME, REUSED):
            shutil.copyfile(root / "setup" / name, path / name)
        shutil.copytree(root / "setup" / "tips", path / "tips", dirs_exist_ok=True)
        heights = [s["vision"]["switch_mm"][2] / 1e3 for s in states(root) if s.get("vision")]
        _save(Session(path), {"trial": number, "protocol": PROTOCOL, "started": _now(), "last_top_z": heights[-1] if heights else 0.0897})
    return Session(path), yaml.safe_load((path / STATE).read_text())


def next_trial(root: Path) -> int | None:
    finished = {s["trial"] for s in states(root)
                if s.get("result") and (s.get("protocol") != "insert" or s.get("hand_check"))}
    return next((n for n in range(1, PLACEMENTS + 1) if n not in finished), None)


def _with_console_log(trial: Path) -> None:
    """The same command again under script(1), so the whole dialogue also goes to <trial>/console.log."""
    if os.environ.get("PIPELINE_PAPER_LOG") or not sys.stdin.isatty():
        return
    log = str(trial / "console.log")
    os.environ["PIPELINE_PAPER_LOG"] = log
    sys.stdout.flush()
    os.execvp("script", ["script", "-q", "-e", "-a", "-c", shlex.join([str(PIPELINE_DIR / "pipeline"), *sys.argv[1:]]), log])


def run(base: Session, args, probe_target) -> None:
    global AUTO
    AUTO = bool(getattr(args, "auto", False))
    root = experiment(base)
    if args.summary:
        write_tables(root)
        print(f"written: trials.csv, attempts.csv, photos.csv and SUMMARY.md in {root}")
        return
    again = getattr(args, "insert_again", None)
    number = next_trial(root) if again is None else max((s["trial"] for s in states(root) if s.get("result")), default=None)
    if again is not None and number is not None:
        session, state = open_trial(root, number)
        _with_console_log(session.path)
        print(f"\n######## PLACEMENT {number}: only the insertion again, {again:g} mm deeper ######## ({session.path})")
        insert_again(session, state, probe_target, again)
        return
    if number is None:
        print(f"all {PLACEMENTS} placements are done; results in {root}")
        return
    session, state = open_trial(root, number)
    _with_console_log(session.path)
    holes = load_yaml(session.cfg.path(session.cfg["holes"]))["holes"]
    print(f"\n######## PLACEMENT {number} of {PLACEMENTS} ######## ({session.path})")
    if state.get("vision"):
        print("going on with this placement: the switch must NOT have moved since its photos")
    else:
        photos(session, state)
    print_vision(state["vision"])
    write_tables(root)
    if state.get("protocol") == "insert":   # the hand check last, with the plug in the jack
        if not state.get("above_port_q"):
            go_above(session, state, holes, probe_target)
        search(session, state, probe_target)
        hand_check(session, state, holes, probe_target)
    else:
        if not state.get("hand_check"):
            hand_check(session, state, holes, probe_target)
        search(session, state, probe_target)
    write_tables(root)
    if state["result"] == "found":
        print(f"\n######## PLACEMENT {number}: hole FOUND on attempt {state['found_on_attempt']}"
              + {True: ", PLUGGED IN", False: ", NOT plugged in"}.get(state.get("inserted"), "") + " ########")
    else:
        print(f"\n######## PLACEMENT {number}: FAILED, the hole was not found in {ATTEMPTS} attempts ########")
    print(f"saved in {session.path}; summary: {root / 'SUMMARY.md'}")
    if state.get("found_then"):
        raise PipelineError(f"the hole was found, then: {state['found_then']}")
    if next_trial(root) is not None:
        print("next placement: ./pipeline/pipeline paper")
