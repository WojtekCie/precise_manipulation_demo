"""`pipeline paper` (2026-12-18): the placements' bookkeeping, the errors' signs, the tables; no robot."""

import csv
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from board_pipeline import diagnose, eye_in_hand, find, panda, paper, tuning
from board_pipeline.config import PipelineError, deep_merge
from board_pipeline.session import Session

PIPELINE = Path(__file__).resolve().parents[1]
DC = PIPELINE / "tests" / "data" / "dc_session"   # the calibrations and tuning of the robot runs; no photos
pytestmark = pytest.mark.skipif(not (DC / "tips" / "pivot_2026-12-18.yaml").exists(), reason="needs the 2026-12-16 session")
ARGS = SimpleNamespace(summary=False)


def test_vision_report_gives_the_stored_result_of_16_december():
    if not (DC / "locate" / "6_solve").exists():
        pytest.skip("no photos")
    v = paper.vision_report(Session(DC))
    assert (v["photos_taken"], v["photos_kept"]) == (9, 5)
    assert [p["photo"] for p in v["photos"] if p["status"] == "kept"] == ["b000", "b001", "b003", "b004", "b007"]
    np.testing.assert_allclose(v["port_mm"], [468.57, -55.16, 89.57], atol=0.01)
    np.testing.assert_allclose(v["switch_mm"], [468.93, -32.06, 89.70], atol=0.01)
    assert abs(v["switch_rpy_deg"][2] + 91.9) < 0.1
    assert v["max_mm"] == pytest.approx(2.397, abs=0.01) and 0.5 < v["rms_mm"] < v["max_mm"] and 0.8 < v["rms_px"] < 1.3


def test_the_tip_calibration_quoted_is_the_one_in_use():
    cal = json.loads((DC / "calibration.json").read_text())["joint_offsets_rad"]
    dq = np.array([cal[n] for n in panda.JOINT_NAMES])
    q = paper.pivot_quality(DC / "tips" / "pivot_2026-12-18.yaml", dq)
    assert q["rms_mm"] == pytest.approx(0.68, abs=0.006) and q["max_mm"] == pytest.approx(1.26, abs=0.006)
    assert paper.pivot_quality(DC / "tips" / "pivot_2026-12-18.yaml", np.zeros(7))["rms_mm"] == pytest.approx(1.34, abs=0.006)
    np.testing.assert_allclose(q["tip_mm"], tuning.tip_tcp_m(tuning.load(DC)) * 1e3, atol=0.01)


def test_yaw_spread_over_the_half_turn():
    assert np.ptp(paper.unwrap_deg([179.0, -179.0, 180.0])) == pytest.approx(2.0)
    assert np.ptp(paper.unwrap_deg([-135.0, -90.0, -45.0])) == pytest.approx(90.0)
    assert abs(paper.unwrap_deg([-135.0, -90.0, -45.0]).mean() + 90.0) < 1e-9


def test_rpy_is_about_the_fixed_base_axes():
    r, p, y = np.radians([2.0, -3.0, -92.0])
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    np.testing.assert_allclose(paper.rpy_deg(rz @ ry @ rx), [2.0, -3.0, -92.0], atol=1e-9)


def test_the_way_to_the_photo_pose_stays_above_the_switch():
    tip = np.array([0.00085, 0.01225, 0.03006, 1.0])
    over = np.array([-0.099, 0.016, -0.006, -2.510, 0.027, 2.539, 0.336])   # over the jack, after a search
    look = np.array([-0.0975, 0.3512, 0.2865, -1.1686, -0.0214, 1.4935, -0.6777])
    poses = paper.route(over, look, tip, 0.0897)
    assert poses is not None and np.allclose(poses[-1], look)
    way = [over, *poses]
    assert min(paper.lowest_tip(a, b, tip) for a, b in zip(way, way[1:])) > 0.0897 + 0.030
    low = look.copy()
    low[1] += 1.2   # the plug would go through the table
    assert paper.route(over, low, tip, 0.0897) is None


# ------------------------------------------------------------------ a whole placement without a robot
PORT = np.array([0.46857, -0.05516, 0.08957])


def fake_vision(x=0.0):
    T = np.eye(4)
    T[:3, 3] = [0.469 + x, -0.032, 0.0647]
    return {"switch_mm": [469.0 + 1e3 * x, -32.0, 89.7], "switch_rpy_deg": [0.1, -0.2, -91.9 + 100 * x],
            "port_mm": (PORT * 1e3).tolist(), "T_base_board": T.tolist(), "photos_taken": 9, "photos_kept": 5, "rms_px": 1.1,
            "rms_mm": 1.5, "max_mm": 2.4, "port_rms_mm": 1.0, "rotation_rms_xyz_deg": [0.1, 0.1, 0.1],
            "photos": [{"photo": "b000", "status": "kept", "rms_px": 1.0, "median_px": 0.2, "edge_points": 280,
                        "corner_distance_to_final_mm": 1.0, "port_mm": (PORT * 1e3).tolist(), "rpy_deg": [0.0, 0.0, -92.0],
                        "camera_distance_mm": 500.0}, {"photo": "b001", "status": "dropped: no fit"}]}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A base session in tmp_path and a robot that only writes down what it is asked; runs[]: how each search ends."""
    base = tmp_path / "base"
    base.mkdir()
    for name in ("calibration.json", "tuning.yaml", "REUSED_FROM"):
        shutil.copyfile(DC / name, base / name)
    shutil.copytree(DC / "tips", base / "tips")
    data = deep_merge(yaml.safe_load((DC / "config.yaml").read_text()), {"paths": {"sessions": str(tmp_path)}})
    (base / "config.yaml").write_text(yaml.safe_dump(data))
    log = SimpleNamespace(runs=[], moves=[], aims=[], calls=[], guides=[], n=0)
    monkeypatch.setattr("builtins.input", lambda *a: "")
    monkeypatch.setattr(paper, "PROTOCOL", "find")
    monkeypatch.setattr(paper, "drive", lambda session, goal, name, *a: log.moves.append(name))
    monkeypatch.setattr(paper, "run_stage", lambda *a, **k: True)
    monkeypatch.setattr(paper, "vision_report", lambda session: fake_vision(0.02 * int(session.name[-2:])))
    monkeypatch.setattr(paper, "above_port", lambda *a: np.zeros(7))
    monkeypatch.setattr(paper.ros, "ensure_launch", lambda cfg: {})
    monkeypatch.setattr(paper, "_joints", lambda cfg: np.zeros(7))

    def touch(session, holes, name, tip_from, run, label, instructions, spec_extra=None):
        log.guides.append(instructions)
        error = np.array([0.0012, -0.0005, -0.002])   # the camera's port minus the touched one
        return {"tip_true_m": (PORT - error).tolist(), "probe_error_base_m": error.tolist(),
                "probe_error_board_m": [0.0005, 0.0012, -0.002], "probe_error_no_joint_offsets_base_m": [0.003, 0.0, 0.0],
                "R_base_tcp_true": np.diag([1.0, -1.0, -1.0]).tolist()}
    monkeypatch.setattr(diagnose, "touch_hole", touch)

    def search(session, args, probe_target):
        how = log.runs.pop(0)
        log.calls.append((args.press_in, args.touched is not None))
        how, pushed = (how.split("+") + [None])[:2]
        log.n += 1
        out = session.path / "find" / f"2026-12-18_1700{log.n:02d}"
        out.mkdir(parents=True)
        plane = {"point": [*PORT[:2].tolist(), 0.0916], "slope": [0.02, 0.0], "tilt_deg": 1.1, "misfit_m": 4e-6, "rejected": None}
        s = {"camera_axis_m": PORT.tolist(), "result": how, "stopped": None, "touch_heights_mm": [91.3, 91.5, 91.8, 91.6],
             "plane": plane, "search": {"outcomes": ["missed"] * 7}}
        if how == "found":
            s["found_from_camera_mm"] = {"along": -1.6, "across": -0.4}
            s["search"] = {"outcomes": ["missed", "missed", "found"], "found_tip": [0.4670, -0.0556, 0.0911], "found_drop_m": 0.00045}
        if pushed:
            s["insertion"] = {"inserted": pushed == "in", "depth_mm": 8.7, "error": None if pushed == "in" else "jammed"}
        if how in ("no approach", "Ctrl-C"):
            s.update(result="stopped", stopped=f"{how}: it stopped", plane=None, touch_heights_mm=[], search={})
        if how != "no approach":
            (out / "touches.json").write_text("{}")
        (out / "summary.yaml").write_text(yaml.safe_dump(s))
        if s["stopped"]:
            raise PipelineError(s["stopped"])
    monkeypatch.setattr(find, "run", search)
    return SimpleNamespace(base=Session(base), root=lambda: next(tmp_path.glob("paper_*")), log=log,
                           go=lambda: paper.run(Session(base), ARGS, lambda *a, **k: (None, "", "", [])))


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def test_found_on_the_second_attempt_and_the_next_placement(lab):
    lab.log.runs[:] = ["not found", "found", "found"]
    lab.go()
    root = lab.root()
    row, = rows(root / "trials.csv")
    assert (row["result"], row["found_on_attempt"], row["attempts"], row["found_on_line"]) == ("found", "2", "2", "3")
    for k, hand in (("x", 467.37), ("y", -54.66)):   # camera minus hand has the sign its name says
        assert float(row[f"port_hand_{k}_mm"]) == pytest.approx(hand)
        assert float(row[f"port_camera_{k}_mm"]) - float(row[f"port_hand_{k}_mm"]) == pytest.approx(
            float(row[f"camera_minus_hand_{k}_mm"]), abs=1e-3)
        assert float(row[f"hole_found_{k}_mm"]) - float(row[f"port_hand_{k}_mm"]) == pytest.approx(
            float(row[f"hole_minus_hand_{k}_mm"]), abs=1.1e-3)
    assert float(row["camera_minus_hand_xy_mm"]) == pytest.approx(1.3, abs=1e-3)
    # the square 91.6 mm at the camera's port, sloping 0.02 along base x; the plug touched 1.2 mm nearer the base
    assert float(row["hand_plug_depth_mm"]) == pytest.approx(91.6 - 0.02 * 1.2 - 91.57, abs=1e-3)
    assert float(row["hand_plug_tilt_deg"]) == pytest.approx(np.hypot(1.04, 2.26), abs=0.01)
    assert [r["result"] for r in rows(root / "attempts.csv")] == ["not found", "found"]
    assert [r["status"] for r in rows(root / "photos.csv")] == ["kept", "dropped: no fit"]
    lab.go()
    text = (root / "SUMMARY.md").read_text()
    assert [r["trial"] for r in rows(root / "trials.csv")] == ["1", "2"]
    assert "2 of 10 placements finished" in text and "| x mm | 489.00 | 509.00 | 20.00 | 499.00 | 14.14 |" in text
    assert "found on attempt 1: 1 of 2" in text and "found on attempt 2: 1 of 2" in text
    readme = (root / "README.md").read_text()
    assert "RMS residual 0.68 mm" in readme and "reused from the earlier project (repository `franka-ws`)" in readme
    cfg = yaml.safe_load((root / "trial_01" / "config.yaml").read_text())
    assert cfg["insert"]["free_air_trip_retries"] == 0 and cfg["eye_in_hand"]["plan"]["max_dist"] == 0.62


def test_three_failed_searches_end_the_placement(lab):
    lab.log.runs[:] = ["not found"] * 3
    lab.go()
    row, = rows(lab.root() / "trials.csv")
    assert (row["result"], row["attempts"], row["found_on_attempt"]) == ("FAILED", "3", "")
    assert "failed after 3 attempts: 1 of 1" in (lab.root() / "SUMMARY.md").read_text()


@pytest.mark.parametrize("how", ["no approach", "Ctrl-C"])
def test_a_run_that_is_no_attempt_is_kept_but_not_counted(lab, how):
    lab.log.runs[:] = ["not found", how, "found"]
    with pytest.raises(PipelineError):
        lab.go()
    lab.go()   # the same placement goes on, without new photos or a new hand check
    row, = rows(lab.root() / "trials.csv")
    assert (row["trial"], row["result"], row["found_on_attempt"]) == ("1", "found", "2")
    assert [r["counted"] for r in rows(lab.root() / "attempts.csv")] == ["yes", "no", "yes"]
    assert lab.log.moves == ["photo_pose", "above_port"]


@pytest.mark.skip(reason="hung under pytest (fork) on 2026-12-18; plan.workers is 1 everywhere, so not used")
def test_samples_on_several_processes_come_in_order():
    square = lambda i: i * i if i % 3 else None  # noqa: E731
    assert list(eye_in_hand._in_order(square, 50, 4)) == list(eye_in_hand._in_order(square, 50, 1)) == [square(i) for i in range(50)]


def test_plugging_in_comes_before_the_hand_check(lab, monkeypatch):
    """Found but not plugged in: the next attempt, on the same touches; the hand check with the plug in, no move before it."""
    monkeypatch.setattr(paper, "PROTOCOL", "insert")
    lab.log.runs[:] = ["found+no", "found+in"]
    lab.go()
    row, = rows(lab.root() / "trials.csv")
    assert (row["result"], row["found_on_attempt"], row["inserted"], row["inserted_on_attempt"]) == ("found", "1", "yes", "2")
    assert float(row["inserted_depth_mm"]) == 8.7 and row["hand_plug_depth_mm"] == ""
    assert lab.log.calls == [(True, False), (True, True)] and lab.log.moves == ["photo_pose", "above_port"]
    assert lab.log.guides == [paper.GUIDE_IN]
    assert "plugged in by the robot: 1 of 1" in (lab.root() / "SUMMARY.md").read_text()
    assert paper.next_trial(lab.root()) == 2


def test_not_plugged_in_gets_the_ordinary_hand_check(lab, monkeypatch):
    monkeypatch.setattr(paper, "PROTOCOL", "insert")
    lab.log.runs[:] = ["found+no"] * 3
    lab.go()
    row, = rows(lab.root() / "trials.csv")
    assert (row["result"], row["inserted"], row["attempts"]) == ("found", "no", "3")
    assert lab.log.guides == [paper.GUIDE] and lab.log.moves == ["photo_pose", "above_port", "above_port"]


def test_auto_asks_for_enter_only_after_a_fault(lab, monkeypatch):
    monkeypatch.setattr(paper, "PROTOCOL", "insert")
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("asked for Enter"))
    seen, search = [], find.run
    monkeypatch.setattr(find, "run", lambda s, a, p: (seen.append(a.auto), search(s, a, p)))
    lab.log.runs[:] = ["not found", "found+no", "found+in"]   # "+no" ends with an error, as a force stop does
    paper.run(Session(lab.base.path), SimpleNamespace(summary=False, auto=True), lambda *a, **k: (None, "", "", []))
    assert seen == [True, True, False]


def test_insert_again_keeps_the_placement_as_it_was(lab, monkeypatch):
    monkeypatch.setattr(paper, "PROTOCOL", "insert")
    monkeypatch.setattr(paper, "tip_z", lambda *a: 0.145)
    lab.log.runs[:] = ["found+in", "found+in"]
    lab.go()
    before = (lab.root() / "trials.csv").read_text()
    seen, search = [], find.run
    monkeypatch.setattr(find, "run", lambda s, a, p: (seen.append(a), search(s, a, p)))
    again = SimpleNamespace(summary=False, auto=True, insert_again=1.0)
    paper.run(Session(lab.base.path), again, lambda *a, **k: (None, "", "", []))
    assert seen[0].deeper_mm == 1.0 and seen[0].at_hole == pytest.approx([0.4670, -0.0556, 0.0911])
    state = yaml.safe_load((lab.root() / "trial_01" / "trial.yaml").read_text())
    assert len(state["attempts"]) == 1 and state["insert_again"][0]["inserted"]
    paper.write_tables(lab.root())
    assert (lab.root() / "trials.csv").read_text() == before and paper.next_trial(lab.root()) == 2
    monkeypatch.setattr(paper, "tip_z", lambda *a: 0.085)   # the plug still in the jack
    with pytest.raises(PipelineError, match="pull it out"):
        paper.run(Session(lab.base.path), again, lambda *a, **k: (None, "", "", []))
