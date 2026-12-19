"""The DC-jack demo (2026-12-11): `pipeline new --overlay`, the jack's search settings from config/dc_demo.yaml, its
tilt_leads.yaml entry, the switch panel's vision model and the half-turn check (rimfit.half_turn)."""

import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from board_pipeline import insert, rimfit
from board_pipeline.config import Config, deep_merge, load_yaml
from board_pipeline.session import Session

PIPELINE = Path(__file__).resolve().parents[1]
DATA = PIPELINE / "tests" / "data" / "dc_session"   # the calibrations and tuning of the robot runs
OVERLAY = PIPELINE / "config" / "dc_demo.yaml"


def dc_config() -> Config:
    return Config(deep_merge(Config.template().data, load_yaml(OVERLAY)))


def dc_settings() -> dict:
    s = insert.settings(dc_config())
    return {**s, **s["hole_overrides"]["dc_jack"]}


def test_deep_merge_merges_mappings_and_replaces_the_rest():
    base = {"a": {"x": 1, "y": {"p": 1, "q": 2}}, "b": [1, 2], "c": 3}
    out = deep_merge(base, {"a": {"y": {"q": 5}, "z": 0}, "b": [9], "d": 4})
    assert out == {"a": {"x": 1, "y": {"p": 1, "q": 5}, "z": 0}, "b": [9], "c": 3, "d": 4}
    assert base["a"]["y"]["q"] == 2  # not modified


def test_new_session_with_the_overlay(tmp_path):
    data = dict(Config.template().data)
    data["paths"] = {**data["paths"], "sessions": str(tmp_path)}
    cfg = Config(data)
    session = Session.create(cfg, "eye_in_hand", "dc", None, [OVERLAY])
    snapshot = load_yaml(session.path / "config.yaml")
    assert snapshot["holes"] == "pipeline/config/holes_switch.yaml"
    assert snapshot["grasps"] == "pipeline/config/grasps_dc.yaml"
    assert snapshot["setup"] == "eye_in_hand"
    assert snapshot["insert"]["corner_in"] == "off"           # quoted: YAML's bare off is False
    assert snapshot["insert"]["attempts"] == Config.template()["insert"]["attempts"]   # merged, not replaced
    assert snapshot["eye_in_hand"]["locate"]["views"] == 8 and snapshot["eye_in_hand"]["half_turn_check"] is True
    assert "# Overlay: " in (session.path / "config.yaml").read_text()


def test_the_jacks_search():
    cfg, s = dc_config(), dc_settings()
    holes = load_yaml(cfg.path(cfg["holes"]))["holes"]
    name, entry = insert.hole_leads(cfg, holes, "dc_jack")
    assert name == "dc_jack"
    error = insert.search_error(s, entry)
    lead = insert.sized_lead(insert.round_lead(entry, 90.0)[0], float(entry["error_m"]), error,
                             lag_margin_m=float(s["slide_lag_margin_m"]))
    plan = insert.line_plan(lead, s, error)
    assert plan["lines"] == 7 and plan["spacing_m"] == pytest.approx(0.00064)
    args = [str(a) for a in insert.search_args(lead, math.radians(90.0), s, "lines", error)]
    # the last occurrence wins in peg_search (tilt_slide_args come last and override the pipeline's)
    value = lambda key: float(args[len(args) - 1 - args[::-1].index(key) + 1])  # noqa: E731
    # dc_jack_test.cpp's dcConfig() simulates exactly these (2026-12-16: tilted back, run-up 15.1 mm for the trailing
    # lead, so the tip starts 12.35 mm before the hole as before)
    assert value("--lead-run-up") == pytest.approx(0.0151) and value("--slide-length") == pytest.approx(0.02185)
    assert value("--board-ref-travel") == pytest.approx(0.002) and value("--peg-radius") == pytest.approx(0.00275)
    expected = ["--step-lift", "0.001", "--step-max", "4", "--step-max-dip", "0.0004", "--step-end-after",
                          "0.012", "--press", "3", "--hold-force", "12", "--tilt-back", "--lead-run-up", "0.0151",
                          "--lead-end-along", "0.0015", "--slide-max-lead", "0.0008", "--slide-pin-time", "0.1", "--preload", "0.0005", "--tilt-deg", "6",
                          "--contact-force", "3", "--follow-max", "0.0005", "--force-limit-search", "5", "8",
                          "--force-limit-hold", "6", "16", "--force-limit-air", "15", "--force-display", "0.5"]
    assert args[-len(expected):] == expected
    assert "--start-in-hole" not in args
    assert insert.corner_in_plan(lead, s, 1.0, 0, shape="round")[0] is None
    assert float(holes["dc_jack"]["clearance_mm"]) <= float(s["no_plunge_max_clearance_mm"])  # touches, no plunge
    assert s["peck_insert_depth_m"] == pytest.approx(0.0045)


def test_touch_points_on_the_flat_panel():
    """The touches' plug face (2.75 mm) stays 3 mm from the jack's opening and the lock slot and 4 mm from the
    panel's edges (switch_panel.json, from the CAD)."""
    cfg = dc_config()
    holes = load_yaml(cfg.path(cfg["holes"]))["holes"]
    model = json.loads((cfg.pose_refinement / "boardpose" / "switch_panel.json").read_text())
    boxes = {}
    for loop in model["loops"]:
        p = np.asarray(loop["points_m"])
        boxes.setdefault(loop["kind"], []).append((p.min(0), p.max(0)))
    (lo, hi), = boxes["outline"]
    for x, y in holes["dc_jack"]["touch_points_m"]:
        assert lo[0] + 0.004 + 0.00275 <= x <= hi[0] - 0.004 - 0.00275
        assert lo[1] + 0.004 + 0.00275 <= y <= hi[1] - 0.004 - 0.00275
        for kind in ("dc_opening", "lock_slot", "window"):
            for a, b in boxes[kind]:
                gap = np.maximum(np.maximum(a - [x, y], [x, y] - b), 0.0)
                assert np.linalg.norm(gap) >= 0.00275 + 0.003, (x, y, kind)


def test_lead_table_entry_is_the_tools():
    done = subprocess.run([sys.executable, str(PIPELINE / "tools" / "dc_jack_leads.py"), "--check"],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def _board_model():
    rimfit.load(Config.template())
    return rimfit.board_model


def test_switch_panel_model():
    bm = _board_model()
    assert Path(bm.__file__).parent.parent.name == "pose-refinement"
    points, normals, loop = bm.build()
    kinds = bm.loop_kinds()
    assert sorted(kinds) == ["dc_opening", "far_outline", "lock_slot", "outline", "window", "window"]
    for index, kind in enumerate(kinds[:-1]):
        sel = loop == index
        outward = ((points[sel] - points[sel].mean(0)) * normals[sel]).sum(1)
        assert np.all(outward > 0) if kind == "outline" else np.all(outward < 0), kind  # out of the material
    assert np.allclose(bm.BOARD_HALF, [0.050, 0.0126])
    P3, N2, level, lp = bm.build_levels()
    assert np.allclose(P3[level == 0, 2], bm.Z_TOP) and np.allclose(P3[level == 1, 2], bm.Z_TOP - 0.100)
    assert (level == 1).sum() == (loop == kinds.index("outline")).sum() and np.all(lp[level == 1] == len(kinds) - 1)
    assert np.allclose(bm.biased_pts(P3, N2, level, np.eye(3), np.zeros(3), np.ones(8) * 1e-3), P3)
    kind = np.asarray(kinds)[lp]
    down = np.diag([1.0, -1.0, -1.0])           # camera <- board: the camera looking down at the panel

    def seen(camera):
        return bm.visible(P3, N2, level, lp, down, -down @ np.asarray(camera, float))
    above = seen([0.0, 0.0, 0.5])               # over the panel: its whole outline, no wall
    assert above[kind == "outline"].all() and not above[kind == "far_outline"].any()
    side = seen([0.0, 0.03, 0.5])               # outside the +y wall's plane: that wall's far edge instead
    far_y = P3[side & (kind == "far_outline"), 1]
    assert len(far_y) > 50 and np.allclose(far_y, 0.0126)
    assert not (side & (kind == "outline") & np.isclose(P3[:, 1], 0.0126) & (np.abs(P3[:, 0]) < 0.049)).any()
    assert side[np.isin(kind, ["dc_opening", "window", "lock_slot"])].all()


def _project(T, P, K):
    p = (T @ np.c_[P, np.ones(len(P))].T)[:3].T
    return (p[:, :2] / p[:, 2:3]) * K[[0, 1], [0, 1]] + K[:2, 2]


def _panel_view(tmp_path, T_cam_board, K, openings=True, name="view"):
    """A synthetic view: the switch's case (grey walls, the panel lighter, the openings black) on a dark table."""
    bm = _board_model()
    image = np.full((2160, 3840, 3), 55, np.uint8)
    corners = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.0126, 0.0126)
                        for z in (bm.Z_TOP, bm.Z_TOP - 0.100)])
    hull = cv2.convexHull(np.round(_project(T_cam_board, corners, K) * 16).astype(np.int32))
    cv2.fillPoly(image, [hull], (110,) * 3, cv2.LINE_AA, shift=4)
    for kind, polygon, _ in sorted(bm.loops(), key=lambda l: l[0] != "outline"):
        if kind != "outline" and not openings:
            continue
        uv = _project(T_cam_board, np.c_[polygon, np.full(len(polygon), bm.Z_TOP)], K)
        cv2.fillPoly(image, [np.round(uv * 16).astype(np.int32)], (150,) * 3 if kind == "outline" else (25,) * 3,
                     cv2.LINE_AA, shift=4)
    image = cv2.GaussianBlur(image, (0, 0), 0.8)
    view = tmp_path / name
    view.mkdir()
    cv2.imwrite(str(view / "color.png"), image)
    return view


def test_half_turn_picks_the_pose_with_its_openings(tmp_path):
    K = np.array([[1850.0, 0, 1920.0], [0, 1850.0, 1080.0], [0, 0, 1]])
    intr = np.r_[1850.0, 1850.0, 1920.0, 1080.0, np.zeros(8)]
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array([math.pi, 0.0, 0.0]))[0] @ cv2.Rodrigues(np.array([0, 0, 0.7]))[0]
    T[:3, 3] = [0.01, -0.02, 0.55]
    view = _panel_view(tmp_path, T, K)
    rimfit.write_camera_info(view, intr, 3840, 2160, "rgb_camera_link")
    a, b = rimfit.opening_support(view, intr, [T, T @ rimfit.HALF_TURN])
    assert a > 1.5 * b and b < 0.3
    # a seed fit that came out half turned is turned back, and board_fit.json says so
    fit, report = rimfit.half_turn(view, intr, {"T_cam_board": (T @ rimfit.HALF_TURN).tolist(), "mad_px": 0.2,
                                                "mode": "depth-seeded"})
    assert "turned half way round (edges at its openings)" in report
    jack = np.array([0.0231, 0.000392, 0.025, 1.0])
    off = (np.asarray(fit["T_cam_board"]) @ jack - T @ jack)[:3]
    # across the camera ray to 0.3 mm; along it (the scale, no depth image here) to 3 mm
    assert np.linalg.norm(off[:2]) < 3e-4 and abs(off[2]) < 3e-3, off
    assert json.loads((view / "board_fit.json").read_text())["T_cam_board"] == fit["T_cam_board"]
    # neither pose with edges at its openings (a black case): the placement decides, else the fit stays as found
    blank = _panel_view(tmp_path, T, K, openings=False, name="blank")
    rimfit.write_camera_info(blank, intr, 3840, 2160, "rgb_camera_link")
    turned_x = (T @ rimfit.HALF_TURN)[:3, 0]
    fit, report = rimfit.half_turn(blank, intr, {"T_cam_board": T.tolist(), "mad_px": 0.2, "mode": "depth-seeded"},
                                   agrees=lambda cam_board: float(np.asarray(cam_board)[:3, 0] @ turned_x) > 0)
    assert "the placement" in report and np.asarray(fit["T_cam_board"])[:3, 0] @ turned_x > 0.99
    fit, report = rimfit.half_turn(blank, intr, {"T_cam_board": T.tolist(), "mad_px": 0.2, "mode": "depth-seeded"})
    assert "no placement given: as found" in report and np.allclose(fit["T_cam_board"], T)


def test_the_slide_along_base_minus_y_is_not_warned():
    """2026-12-16: the switch either way round; its slide along base -y (the jack on the robot's right) tilts about base
    x as +y does: no vibration warning; along base x still warned."""
    note = lambda rad: insert.board_slide_note(None, None, None, {}, rad, {}, 0.002, 0.0)  # noqa: E731
    assert "WARNING" not in note(math.pi / 2) and "WARNING" not in note(-math.pi / 2)
    assert "WARNING" in note(0.0) and "WARNING" in note(math.pi)


def test_the_overlay_lets_the_openings_decide():
    assert dc_config()["eye_in_hand"]["board_x_base"] is None


def test_locate_adapts_to_either_way_round(tmp_path, capsys):
    """2026-12-16: eye_in_hand.board_x_base null: the switch with its jack on the robot's right is taken as it is
    (the openings decide, the side printed); with no edges at its openings locate stops instead of guessing."""
    from types import SimpleNamespace
    from board_pipeline import eye_in_hand
    from board_pipeline.config import PipelineError
    K = np.array([[1850.0, 0, 1920.0], [0, 1850.0, 1080.0], [0, 0, 1]])
    intr = np.r_[1850.0, 1850.0, 1920.0, 1080.0, np.zeros(8)]
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array([math.pi, 0.0, 0.0]))[0] @ cv2.Rodrigues(np.array([0, 0, 0.7]))[0]
    T[:3, 3] = [0.01, -0.02, 0.55]
    # the camera frame taken as the base turned so that the true board x points along base -y (the robot's right)
    x = T[:3, 0]
    yaw = math.atan2(-1.0, 0.0) - math.atan2(x[1], x[0])
    R = np.eye(4)
    R[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0]
    to_base = lambda cam_board: R @ np.asarray(cam_board)  # noqa: E731
    ctx = SimpleNamespace(cfg={"eye_in_hand": {"half_turn_check": True, "board_x_base": None}})
    view = _panel_view(tmp_path, T, K)
    rimfit.write_camera_info(view, intr, 3840, 2160, "rgb_camera_link")
    fit = {"T_cam_board": (T @ rimfit.HALF_TURN).tolist(), "mad_px": 0.2, "mode": "depth-seeded"}
    got, _ = eye_in_hand.half_turn_check(ctx, view, intr, None, np.asarray(fit["T_cam_board"]), fit, to_base)
    assert (to_base(got)[:3, 0] @ np.array([0.0, -1.0, 0.0])) > 0.99
    assert "the jack on the robot's right (base -y)" in capsys.readouterr().out
    blank = _panel_view(tmp_path, T, K, openings=False, name="blank")
    rimfit.write_camera_info(blank, intr, 3840, 2160, "rgb_camera_link")
    fit = {"T_cam_board": T.tolist(), "mad_px": 0.2, "mode": "depth-seeded"}
    with pytest.raises(PipelineError, match="cannot tell which way round"):
        eye_in_hand.half_turn_check(ctx, blank, intr, None, T, fit, to_base)


def test_tuning_file(tmp_path):
    """sessions/<session>/tuning.yaml (2026-12-16): the hand-tuned values appended last, the tilt also in
    peg_search_options, the tip from the flange in TCP axes; the session's own file parses."""
    import numpy as np
    from board_pipeline import insert, tuning
    session_file = DATA / "tuning.yaml"
    if session_file.exists():
        t = tuning.load(session_file.parent)
        tilt, peck = tuning.options(t)
        assert "--tilt-deg" in tilt and "--force-limit-search" in tilt and "--peck-contact-force" in peck
    (tmp_path / "tuning.yaml").write_text(
        "plug_tip: {from_flange_mm: [0.1, 13.0, 131.4]}\n"
        "search: {tilt_deg: 7, lift_when_target_ahead_mm: 0.9, press_force_N: null}\n"
        "step_over: {max_per_line: 3}\n"
        "force_limits: {search_side_N: 4, search_down_N: 7}\n"
        "panel_touches: {force_N: 2}\n")
    t = tuning.load(tmp_path)
    s = {"peg_search_options": ["--tilt-deg", "4", "--x", "1"], "tilt_slide_args": ["--tilt-deg", "6"],
         "peck_options": ["--peck-contact-force", "2.5"]}
    out, lines = tuning.apply(s, t)
    assert out["peg_search_options"] == ["--tilt-deg", "7", "--x", "1"]
    assert out["tilt_slide_args"] == ["--tilt-deg", "6", "--tilt-deg", "7", "--slide-max-lead", "0.0009",
                                      "--step-max", "3", "--force-limit-search", "4", "7", "--preload", "0.00045"]
    assert out["peck_options"][-2:] == ["--peck-contact-force", "2"]
    assert insert.search_tilt_deg(out) == 7.0 and len(lines) == 2
    assert np.allclose(tuning.tip_tcp_m(t), [0.0001, 0.013, 0.028])
    (tmp_path / "tuning.yaml").write_text("force_limits: {search_side_N: 4}\n")
    with pytest.raises(Exception):
        tuning.options(tuning.load(tmp_path))


def test_find_square_plane_accepts_the_housing_and_rejects_a_missed_corner():
    from board_pipeline import find
    xy = np.array([[0.0188, -0.00591], [0.0274, -0.00591], [0.0274, 0.00469], [0.0188, 0.00469]])
    z = 0.090 + xy @ [0.01, -0.012]
    plane = find.square_plane(np.column_stack([xy, z]), (0.0231, 0.000392), 1e-4, 2.0)
    assert plane["rejected"] is None and plane["slope"] == pytest.approx([0.01, -0.012])
    assert plane["point"][2] == pytest.approx(0.090 + 0.0231 * 0.01 - 0.000392 * 0.012)
    for missed in ([0], [1], [2], [3], [0, 3], [0, 1], [1, 2], [0, 2], [0, 1, 2]):  # on the metal, 0.47 mm lower
        low = np.full(4, 0.090)
        low[missed] -= 0.00047
        assert find.square_plane(np.column_stack([xy, low]), (0.0231, 0.0), 1e-4, 2.0)["rejected"], missed


def test_find_corners_and_start_are_on_the_housing():
    """The touches are 1.5 mm inside the corners, too far from the barrel to drop in; the start is on the bottom strip."""
    hole = load_yaml(dc_config().path(dc_config()["holes"]))["holes"]["dc_jack"]
    axis = np.array([hole["x_m"], hole["y_m"]])
    rel = np.asarray(hole["housing_corners_m"]) - axis
    assert np.linalg.norm(rel, axis=1).min() > 0.0039   # the plug drops in within 0.7 mm of the axis
    assert rel.min(0) == pytest.approx([-0.0028, -0.0048], abs=5e-5) and rel.max(0) == pytest.approx([0.0028, 0.0028], abs=5e-5)
    from board_pipeline import tuning
    f = tuning.flat_search(load_yaml(DATA / "tuning.yaml"))
    assert 0.0034 < f["start_m"] < 0.0063 and hole["flat_slide_dir_board_deg"] == 90.0


def test_find_args_never_plug_in():
    from board_pipeline import find, tuning
    t = load_yaml(DATA / "tuning.yaml")
    f = tuning.flat_search(t)
    args = find.search_args(f, {"point": [0.4, -0.05, 0.09], "slope": [0.0, 0.0]}, (0.4, -0.05), 0.0)
    value = lambda key, n=1: [float(v) for v in args[args.index(key) + 1: args.index(key) + 1 + n]]  # noqa: E731
    assert "--find-only" in args and not {"--plunge", "--step-lift", "--tilt-back", "--hold-force"} & set(args)
    assert value("--tilt-deg") == [0.0] and value("--stiffness", 6) == [3000, 3000, 2000, 200, 200, 30]
    assert value("--press") == [6.0] and value("--slide-speed") == [0.002] and value("--damping-ratio") == [1.0]
    assert value("--force-limit-search", 2) == [5.0, 15.0]
    assert value("--probe-max-tilt-deg") == [f["max_tilt_deg"]]  # else peg_search refuses a plane find.py accepts
    assert tuning.lean_args(t)[0] == "--peg-lean-deg"
    source = (PIPELINE / "board_pipeline" / "find.py").read_text()
    assert "open_hand" not in source and "insert.hand(" not in source
    t["flat_search"]["press_force_N"] = 12
    with pytest.raises(Exception, match="press_force_N"):
        tuning.flat_search(t)


@pytest.mark.parametrize("known", [False, True, "push", "again"])
def test_find_touches_once_and_goes_on_to_the_side(tmp_path, monkeypatch, known):
    """A line off the square or missed is followed by the next one 0.5 mm to the side; one set of touches, or none."""
    from types import SimpleNamespace as NS
    from board_pipeline import find, insert
    cfg, tuned = dc_config(), DATA / "tuning.yaml"
    (tmp_path / "tuning.yaml").write_text(tuned.read_text())
    target, board = tmp_path / "target.json", np.eye(4)
    board[:3, 3] = [0.45, -0.05, 0.065]
    target.write_text(json.dumps({"T_base_board": board.tolist(), "board_surface_z_m": 0.025}))
    tool = NS(point=np.array([0.0231, 0.000392, 0.0]), tip_offset=np.array([0.0, 0.012, 0.027]), grasp_width_mm=3.5)
    turns = []
    calls, starts, ends = [], [], ["off-square", "missed", "found"]

    def peg_search(cfg_, s_, out, argv):
        argv = [str(a) for a in argv]
        calls.append(argv)
        if argv[1] == "peck":
            xy = [argv[i + 1:i + 3] for i, a in enumerate(argv) if a == "--peck-touch"]
            result = {"ok": True, "touch_points": [[float(x), float(y), 0.0915] for x, y in xy]}
        elif "--plunge" in argv:
            result = {"ok": True, "inserted": True, "outcomes": ["inserted"], "plunge": "in the hole", "end_tip": [0.4725, -0.05, 0.0828]}
        else:
            how = ends[sum(c[1] == "tilt-slide" for c in calls) - 1]
            result = {"ok": True, "outcomes": [how], "landings_m": [0.0], "found": how == "found",
                      "found_tip": [0.472, -0.05, 0.091], "found_drop_m": 0.0005}
        (out / Path(argv[argv.index("--result") + 1]).name).write_text(json.dumps(result))
        return 0
    monkeypatch.setattr(insert, "peg_search", peg_search)
    monkeypatch.setattr(insert, "lift", lambda *a, to_xy=None, **k: (starts.append(to_xy), turns.append(k)) and True)
    monkeypatch.setattr(insert, "move_to_hole", lambda *a, **k: True)
    monkeypatch.setattr(insert, "extract_ik_seed", lambda argv: [0.0] * 7)
    monkeypatch.setattr(insert, "_tool_and_load_args", lambda *a: [])
    for name in ("robot_session_dir", "launch_running", "stop_launch", "start_launch"):
        monkeypatch.setattr(insert, name, lambda *a, **k: None)
    monkeypatch.setattr("builtins.input", lambda *a: "")
    plane = {"point": [0.4731, -0.049608, 0.0915], "slope": [0.0, 0.0], "tilt_deg": 0.0, "misfit_m": 0.0, "rejected": None}
    args = NS(hole="dc_jack", touch_only=False, dry_run=False,
              touched={"plane": plane, "heights_m": [0.0915] * 4} if known else None, press_in=known in ("push", "again"), auto=known in ("push", "again"),
              at_hole=[0.472, -0.05, 0.091] if known == "again" else None, deeper_mm=1.0 if known == "again" else 0.0)
    if known in ("push", "again"):
        monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("asked for Enter"))
    find.run(NS(cfg=cfg, path=tmp_path), args, lambda *a, **k: (tool, "test", str(target), []))
    summary = load_yaml(next((tmp_path / "find").glob("*/summary.yaml")))
    if known == "again":   # no touches, no search: over the known hole and in, 1 mm deeper
        assert [c[1] for c in calls] == ["tilt-slide"] and "--plunge" in calls[0] and len(starts) == 1
        assert turns[0]["upright"] and turns[0]["lean"] == ["--peg-lean-deg", "1.04", "2.26"]   # levelled first
        assert starts[0] == pytest.approx([0.472, -0.05]) and summary["insertion"]["inserted"]
        assert calls[0][len(calls[0]) - calls[0][::-1].index("--insert-depth")] == "0.009600"
        return
    assert summary["result"] == "found" and summary["search"]["outcomes"] == ["off-square", "missed", "found"]
    assert summary["line_offsets_mm"] == pytest.approx([0.0, 0.5, -0.5]) and len(summary["touch_heights_mm"]) == 4
    assert [c[1] for c in calls] == ([] if known else ["peck"]) + ["tilt-slide"] * (4 if known == "push" else 3)
    lines = [c for c in calls if c[1] == "tilt-slide"][:3]
    hole_x = [float(c[c.index("--hole-xy") + 1]) for c in lines]
    assert np.subtract(hole_x, hole_x[0]) == pytest.approx([0.0, -0.0005, 0.0005], abs=2e-6)  # the slide is base +y here
    assert [s[0] for s in starts[:3]] == pytest.approx(hole_x, abs=2e-6)
    if known == "push":   # 4 mm over the found place, then in with 12 N; it stays there, no lift
        last = lambda key: calls[-1][len(calls[-1]) - calls[-1][::-1].index(key)]  # noqa: E731
        assert starts[3].tolist() == [0.472, -0.05] and len(starts) == 4
        assert summary["insertion"]["inserted"] and summary["insertion"]["depth_mm"] == pytest.approx(8.7)
        assert (last("--hold-force"), last("--plunge"), last("--insert-depth"), last("--seated-depth")) == ("18", "0.092000", "0.008600", "0.005600")
        assert calls[-1][len(calls[-1]) - calls[-1][::-1].index("--force-limit-hold"):][:2] == ["6", "22"]
        assert "--find-only" not in calls[-1]
    else:
        assert starts[3] is None and "insertion" not in summary
    assert all(c[c.index("--lines") + 1] == "1" and "--find-only" in c for c in lines)


def test_find_counts_a_drop_at_the_slide_start_as_found():
    from board_pipeline import find
    plane = {"point": [0.5390034, -0.0088004, 0.0925156], "slope": [0.0174234, -0.0185494]}
    one = {"ok": False, "error": "tilt-slide: the tip sank more than sink_depth below the contact at the slide start",
           "outcomes": [], "found": False, "end_tip": [0.5359813, -0.0095030, 0.0918611]}   # placement 4
    got = find.sank_in(one, plane, 0.0002)
    assert got["found"] and got["outcomes"] == ["found"] and got["found_drop_m"] == pytest.approx(0.000615, abs=2e-6)
    assert not find.sank_in({**one, "end_tip": [0.5359813, -0.0095030, 0.0924]}, plane, 0.0002)["found"]
    assert not find.sank_in({**one, "error": "force guard"}, plane, 0.0002)["found"]
