"""Offline tests of the kill test (2026-12-13): campaign start --test (blocks, arms, conditions), the plane tilt
injection and the no-touch option of insert. No robot."""

from __future__ import annotations

import collections
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from board_pipeline import campaign, extract, insert  # noqa: E402
from board_pipeline.config import Config, PipelineError, load_yaml  # noqa: E402

PIPELINE = Path(__file__).resolve().parents[1]
HOLES = load_yaml(PIPELINE / "config" / "holes.yaml")["holes"]
TEST_FILE = PIPELINE / "config" / "killtest_2026-12-13.yaml"
S = Config.template()["insert"]
TABLE = load_yaml(PIPELINE / "config" / "tilt_leads.yaml")["holes"]


def _state(clearances=("c1mm", "c0p2mm"), shapes=("round", "hexagon", "triangle", "rectangle", "l_shape")):
    c = {**Config.template()["campaign"], "clearances": list(clearances), "start_clearance": "c0p2mm",
         "park_clearance": "c3mm"}
    return campaign.new_state(HOLES, c, 1, list(shapes))


# ------------------------------------------------------------------------------------------------ the plane tilt
def test_tilted_plane_keeps_the_height_at_the_hole_and_adds_the_slope():
    plane = {"point": [0.43, -0.02, 0.0065], "slope": [0.0025, 0.0035]}
    hole = np.array([0.452, -0.0166, 0.0062])
    out = insert.tilted_plane(plane, hole, 1.5, 30.0)
    z_before = 0.0065 + 0.0025 * (0.452 - 0.43) + 0.0035 * (-0.0166 + 0.02)
    assert out["point"] == pytest.approx([0.452, -0.0166, z_before])
    t = math.tan(math.radians(1.5))
    assert out["slope"] == pytest.approx([0.0025 + t * math.cos(math.radians(30)), 0.0035 + t * math.sin(math.radians(30))])


def _fake_peg_search(seen, touched_plane=True):
    touched = {"ok": True, "stage": "done", "inserted": False, "board_measured": None,
               "plane": {"point": [0.452, -0.0166, 0.0065], "slope": [0.001, 0.0]} if touched_plane else None,
               "touch_points": [[0.43, -0.0166, 0.0065]], "first": {"xy": [0.452, -0.0166], "tip_z": None,
                                                                    "result": "none"}}
    attempt = {"ok": True, "stage": "done", "inserted": True, "outcomes": ["inserted"]}

    def fake(cfg, s, out, argv):
        argv = list(map(str, argv))
        seen.append(argv)
        name = "peck.json" if argv[1] == "peck" else Path(argv[argv.index("--result") + 1]).name
        (out / name).write_text(json.dumps(touched if argv[1] == "peck" else attempt))
        return 0
    return fake


@pytest.mark.parametrize("contact_mode", [False, True])
def test_bias_tilts_the_given_plane_only(tmp_path, monkeypatch, contact_mode):
    seen = []
    monkeypatch.setattr(insert, "peg_search", _fake_peg_search(seen))
    monkeypatch.setattr(insert, "robot_program", lambda *a, **k: 0)
    s = {**S, "test_plane_bias_deg": 1.0, "test_plane_bias_dir_deg": 90.0}
    summary = {"attempts": [], "inserted": False}
    drop = ["ip", "peck", "/insert/peck.csv", "--peck-max-points", "0", "--result", "/insert/peck.json"]
    hole = np.array([0.452, -0.0166, 0.0065])
    ok = insert._plunge_then_tilt(None, s, tmp_path, drop, ["--result-placeholder"], summary, 1, 6.0, hole,
                                  np.array([0.43, -0.0166, 0.0065]), TABLE["triangle_c0p2mm"]["leads"][0], 0.002,
                                  plunge=False, contact_mode=contact_mode)
    assert ok
    tilt = seen[1]
    i = tilt.index("--board-plane")
    given = [float(v) for v in tilt[i + 1:i + 6]]
    assert given[3] == pytest.approx(0.001, abs=1e-6)                       # dir 90 deg: y slope only
    assert given[4] == pytest.approx(math.tan(math.radians(1.0)), abs=1e-6)
    assert summary["plane"]["slope"] == [0.001, 0.0]                        # the release keeps the measured plane
    assert summary["test_plane"]["applied"] is True
    assert ("--probe-bias-deg" in tilt) == contact_mode                      # recorded in contact trials only


def test_no_touch_skips_the_drop_run_and_uses_the_model_plane(tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(insert, "peg_search", _fake_peg_search(seen))
    monkeypatch.setattr(insert, "robot_program", lambda *a, **k: 0)
    summary = {"attempts": [], "inserted": False}
    heights = {"slope": [0.002, 0.003], "z_hole": 0.0061, "z_touch": None, "record": lambda pts: None}
    hole = np.array([0.452, -0.0166, 0.0062])
    ok = insert._plunge_then_tilt(None, S, tmp_path, ["ip", "peck"], ["--result-placeholder"], summary, 1, 6.0, hole,
                                  np.array([0.43, -0.0166, 0.0065]), TABLE["triangle_c0p2mm"]["leads"][0], 0.002,
                                  heights=heights, plunge=False, touch=False)
    assert ok
    assert [a[1] for a in seen] == ["tilt-slide"]                            # no peck run
    i = seen[0].index("--board-plane")
    assert [float(v) for v in seen[0][i + 1:i + 6]] == pytest.approx([0.452, -0.0166, 0.0061, 0.002, 0.003])
    assert summary["attempts"][0]["method"] == "touch" and summary["attempts"][0]["stage"] == "skipped"
    assert campaign._attempts(summary) == 1 and campaign.tries(summary) == 1
    assert "no board touch" in capsys.readouterr().out


def _dry_run_argv(tmp_path, monkeypatch, override):
    """insert.run --dry-run on rectangle_c0p2mm with a board height model that knows the slope and the shape."""
    session_dir = tmp_path / "session"
    (session_dir / "targets").mkdir(parents=True, exist_ok=True)
    board = np.eye(4)
    board[:3, 3] = [0.45, -0.0166, -0.019]
    target = session_dir / "targets" / "rectangle_c0p2mm.json"
    target.write_text(json.dumps({"T_base_board": board.tolist(), "board_surface_z_m": 0.025,
                                  "source": {"board_pose_sha256": "sha-n"}}))

    def probe_target(session, holes, name, tip_from, height_mm, turn, joint_correction=True):
        tool = SimpleNamespace(point=np.array([0.0, 0.0]), tip_offset=np.array([0.0, -0.017, 0.039]))
        return tool, "CAD", target, ["--board-pose", "/franka_ws/x.json", "--offset", 0, 0, 0.006]

    seen = {}
    monkeypatch.setattr(insert, "peg_search", lambda cfg, s, out, argv: seen.update(argv=list(map(str, argv))) or 0)
    monkeypatch.setattr(insert.ros, "controller_states", lambda cfg: {})
    monkeypatch.setattr(insert.ros, "container_path", lambda cfg, p: f"/c/{Path(p).name}")
    bh = insert.boardheight
    monkeypatch.setattr(bh, "load", lambda path: [{"x": 1}])
    monkeypatch.setattr(bh, "fit", lambda heights, sha: {"slope": [0.0, 0.0], "touches": 50, "runs": 20,
                                                         "rms_m": 2e-4})
    monkeypatch.setattr(bh, "slope_known", lambda model, n, span: True)
    monkeypatch.setattr(bh, "predict", lambda model, xy, shape, z: (0.0061, True))
    monkeypatch.setattr(bh, "vision_slope", lambda board: np.zeros(2))
    session = SimpleNamespace(cfg=Config(dict(Config.template().data)), path=session_dir, name="t")
    args = SimpleNamespace(hole="rectangle_c0p2mm", attempts=None, height=None, tip_from=None, turn=0.0,
                           no_joint_correction=True, slide_dir=None, pattern=None, method="plunge", here=False,
                           dry_run=True, no_board_correction=True, no_centre=False, search=None, touches=None)
    insert.run(session, args, probe_target, settings_override=override)
    return seen["argv"]


def test_tight_hole_keeps_its_touch_without_the_test_flag(tmp_path, monkeypatch):
    argv = _dry_run_argv(tmp_path, monkeypatch, {"board_touches": 0})
    assert argv[1] == "peck" and argv.count("--peck-touch") == 1


def test_test_no_touch_drops_the_touch_on_a_tight_hole(tmp_path, monkeypatch):
    argv = _dry_run_argv(tmp_path, monkeypatch, {"board_touches": 0, "test_no_touch": True})
    assert argv[1] == "tilt-slide" and "--peck-touch" not in argv
    i = argv.index("--board-plane")
    assert float(argv[i + 3]) == pytest.approx(0.0061)                     # the model's height at the hole


# --------------------------------------------------------------------------------------- corner-in, required
def test_require_corner_in_keeps_a_corner_in_insert(tmp_path, monkeypatch):
    argv = _dry_run_argv(tmp_path, monkeypatch, {"require_corner_in": True, "corner_in": "auto"})
    assert argv[1] == "peck"                                                # planned corner-in: it goes ahead


def test_require_corner_in_refuses_a_slide_before_moving(tmp_path, monkeypatch):
    with pytest.raises(PipelineError, match="require_corner_in"):
        _dry_run_argv(tmp_path, monkeypatch, {"require_corner_in": True, "corner_in": "off"})


def test_require_corner_in_misses_when_the_board_plane_is_lost(tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(insert, "peg_search", _fake_peg_search(seen, touched_plane=False))
    monkeypatch.setattr(insert, "robot_program", lambda *a, **k: 0)
    summary = {"attempts": [], "inserted": False}
    hole = np.array([0.452, -0.0166, 0.0065])
    lead = TABLE["triangle_c0p2mm"]["leads"][0]
    ok = insert._plunge_then_tilt(None, {**S, "require_corner_in": True}, tmp_path, ["ip", "peck"],
                                  ["--result-placeholder"], summary, 3, 6.0, hole, np.array([0.43, -0.0166, 0.0065]),
                                  lead, 0.002, plunge=False, lead_candidates=[(lead, 0.0)], start_in_hole_m=0.003,
                                  common_prefix=["--x"], pattern="lines")
    assert not ok and summary["corner_in_refused"] == "no board plane"
    assert [a[1] for a in seen] == ["peck"]                                 # no tilt search from the board
    assert "require_corner_in" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------ the test's schedule
def test_the_test_file_validates_and_its_blocks_add_up():
    t = campaign.load_test(TEST_FILE, _state())
    assert [b["name"] for b in t["blocks"]] == ["N", "S"]                  # no plane-tilt blocks: board protection
    assert sum(b["rounds"] for b in t["blocks"]) == 12
    assert all(not b["plane_bias_deg"] for b in t["blocks"])
    assert t["arms"] == ["b0", "b3d", "rl"] and t["attempts"] == 3
    assert t["settings"] == {"require_corner_in": True, "contact_abort_force_n": 35}


def test_every_block_gives_every_shape_every_arm_equally():
    state = _state()
    state["test"] = campaign.load_test(TEST_FILE, state)
    r = 1
    for block in state["test"]["blocks"]:
        cells = collections.Counter()
        for rr in range(r, r + block["rounds"]):
            assert campaign.test_block(state, rr)["name"] == block["name"]
            for shape in state["shapes"]:
                ti = campaign.test_insert(state, rr, shape, f"{shape}_c0p2mm")
                cells[(shape, ti["arm"])] += 1
                transit = campaign.test_insert(state, rr, shape, f"{shape}_c1mm")
                assert transit["arm"] == "b0" and not transit["bias_deg"]
        assert len(set(cells.values())) == 1 and len(cells) == 15
        r += block["rounds"]
    assert campaign.test_block(state, r) is None


def test_conditions_per_block():
    state = _state()
    state["test"] = campaign.load_test(TEST_FILE, state)
    guard = {"require_corner_in": True, "contact_abort_force_n": 35}       # every test insert, every clearance
    n = campaign.test_insert(state, 1, "round", "round_c0p2mm")
    assert n["settings"] == guard and not n["bias_deg"]
    assert campaign.test_insert(state, 1, "round", "round_c1mm")["settings"] == guard
    s = campaign.test_insert(state, 4, "l_shape", "l_shape_c0p2mm")
    assert s["block"] == "S" and s["settings"]["test_no_touch"] and s["settings"]["board_touches"] == 0
    assert s["settings"]["require_corner_in"] is True
    assert campaign.test_insert(state, 4, "l_shape", "l_shape_c1mm")["settings"]["centre_after_insert"] is False
    assert campaign.test_insert(state, 12, "l_shape", "l_shape_c0p2mm")["block"] == "S"
    assert campaign.test_insert(state, 13, "l_shape", "l_shape_c0p2mm") is None


def test_plane_tilt_blocks_still_work_in_a_test_file(tmp_path):
    """The tilt injection stays available (a sacrificial board); the 2026-12-13 file has none."""
    f = tmp_path / "tilt.yaml"
    f.write_text(yaml.safe_dump({"name": "t", "seed": 13, "arms": ["b0", "b3d", "rl"], "arm_clearances": ["c0p2mm"],
                                 "blocks": [{"name": "N", "rounds": 9},
                                            {"name": "T1.0", "rounds": 6, "plane_bias_deg": 1.0},
                                            {"name": "T1.5", "rounds": 6, "plane_bias_deg": 1.5}]}))
    state = _state()
    state["test"] = campaign.load_test(f, state)
    t1 = campaign.test_insert(state, 10, "hexagon", "hexagon_c0p2mm")
    assert t1["block"] == "T1.0" and t1["bias_deg"] == 1.0
    assert t1["settings"]["test_plane_bias_dir_deg"] == t1["bias_dir_deg"]
    assert t1 == campaign.test_insert(state, 10, "hexagon", "hexagon_c0p2mm")   # the direction is reproducible
    t2 = campaign.test_insert(state, 16, "hexagon", "hexagon_c0p2mm")
    assert t2["block"] == "T1.5" and t2["bias_deg"] == 1.5
    assert not campaign.test_insert(state, 16, "hexagon", "hexagon_c1mm")["bias_deg"]


def test_bad_test_files_are_refused(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"arms": ["b0", "nope"], "arm_clearances": ["c0p2mm"],
                                   "blocks": [{"name": "N", "rounds": 3}]}))
    with pytest.raises(PipelineError):
        campaign.load_test(bad, _state())
    bad.write_text(yaml.safe_dump({"arms": ["b0"], "arm_clearances": ["c0p2mm"], "settings": {"corner_in": "off"},
                                   "blocks": [{"name": "N", "rounds": 3}]}))
    with pytest.raises(PipelineError):                                    # test-wide settings: the same allow-list
        campaign.load_test(bad, _state())
    bad.write_text(yaml.safe_dump({"arms": ["b0"], "arm_clearances": ["c0p2mm"],
                                   "blocks": [{"name": "T", "rounds": 3, "plane_bias_deg": 2.5}]}))
    with pytest.raises(PipelineError):
        campaign.load_test(bad, _state())
    bad.write_text(yaml.safe_dump({"arms": ["b0"], "arm_clearances": ["c0p2mm"],
                                   "blocks": [{"name": "S", "rounds": 3, "settings": {"attempts": 9}}]}))
    with pytest.raises(PipelineError):
        campaign.load_test(bad, _state())


# --------------------------------------------------------------------------------- campaign run with a test
class FakeRobot:
    def __init__(self, tmp: Path, fail=()):
        self.tmp, self.fail, self.n = tmp, set(fail), 0
        self.inserts, self.calls = [], []

    def _dir(self, kind):
        self.n += 1
        d = self.tmp / f"{kind}_{self.n}"
        d.mkdir()
        return d

    def insert(self, session, args, probe_target, restart_launch=True, raise_on_fail=True, settings_override=None):
        self.calls.append(("insert", args.hole))
        self.inserts.append((args.hole, args.contact_mode, args.attempts, dict(settings_override or {})))
        ok = args.hole not in self.fail
        self.fail.discard(args.hole)
        attempts = [{"attempt": 0, "method": "touch", "ok": True, "stage": "done"},
                    {"attempt": 1, "ok": True, "inserted": ok, "stage": "done",
                     "outcomes": ["inserted" if ok else "missed"]}]
        release = {"hole": args.hole, "tip_pose": [float(v) for v in np.eye(4).reshape(-1)], "board_z_m": 0.0,
                   "tip_offset_tcp_m": [0, 0, 0.039]} if ok else None
        return {"inserted": ok, "stopped": None, "out": self._dir("insert"),
                "summary": {"attempts": attempts, "release": release}}

    def extract(self, session, args, probe_target, record=None, here=False, restart_launch=True):
        self.calls.append(("extract", args.hole))
        return {"ok": True, "peg": "hand", "out": self._dir("extract"),
                "result": {"held": True, "contact_above_board": 0.03, "seated_shift_xy": [0.0, 0.0],
                           "seated_turn_deg": 0.0, "width_off": 0.0}, "error": None}


def test_campaign_run_applies_the_test_per_insert(tmp_path, monkeypatch, capsys):
    robot = FakeRobot(tmp_path, fail={"hexagon_c0p2mm"})
    monkeypatch.setattr(insert, "run", robot.insert)
    monkeypatch.setattr(extract, "run", robot.extract)
    monkeypatch.setattr(insert, "start_launch", lambda cfg, s: None)
    monkeypatch.setattr(insert, "stop_launch", lambda cfg, s: None)
    monkeypatch.setattr(insert, "launch_running", lambda cfg, s: False)
    monkeypatch.setattr(insert, "launch_kept_stopped", lambda cfg, s: __import__("contextlib").nullcontext())
    monkeypatch.setattr(campaign, "rehome_gripper", lambda session, state, finished_round: None)
    test_file = tmp_path / "t.yaml"
    test_file.write_text(yaml.safe_dump({
        "name": "t", "seed": 1, "arms": ["b0", "b3d", "rl"], "arm_clearances": ["c0p2mm"], "attempts": 3,
        "blocks": [{"name": "S", "rounds": 1, "settings": {"board_touches": 0, "test_no_touch": True}},
                   {"name": "T", "rounds": 1, "plane_bias_deg": 1.0}]}))
    cfg = Config(dict(Config.template().data))
    cfg.data["campaign"] = {**cfg.data["campaign"], "clearances": ["c1mm", "c0p2mm"], "start_clearance": "c0p2mm",
                            "park_clearance": "c3mm", "rotate_shapes": False}
    monkeypatch.setattr(cfg, "path", lambda p: PIPELINE / "config" / Path(p).name)
    session = SimpleNamespace(path=tmp_path / "session", cfg=cfg)
    (session.path / "insert").mkdir(parents=True)
    campaign.cmd_start(session, SimpleNamespace(fresh=False, clearances=None, seed_clearances=[], shapes=
                                                ["round", "hexagon", "triangle"], rounds=None, test=str(test_file)))
    state = campaign.load_state(session)
    assert state["rounds"] == 2 and state["test"]["name"] == "t"
    campaign.cmd_run(session, SimpleNamespace(dry_run=True, max_inserts=12, contact_mode=None), None)
    dry = capsys.readouterr().out
    assert "[S] b3d" in dry and "[T] rl, tilt 1 deg @" in dry
    campaign.cmd_run(session, SimpleNamespace(dry_run=False, max_inserts=None, contact_mode="rl"), None)
    by_hole = collections.defaultdict(list)
    for hole, mode, att, override in robot.inserts:
        by_hole[hole].append((mode, att, override))
    # round 1 (S): 1 mm b0 with the S settings; 0.2 mm arms b0 / b3d / rl by the shape's place
    assert by_hole["round_c1mm"][0] == ("b0", 3, {"board_touches": 0, "test_no_touch": True})
    assert [by_hole[f"{s}_c0p2mm"][0][0] for s in ("round", "hexagon", "triangle")] == ["b0", "b3d", "rl"]
    # the missed hexagon is parked with the pipeline's own script, no test settings
    assert by_hole["hexagon_c3mm"] == [("b0", None, {})]
    # round 2 (T): arms shifted by one; the tilt on 0.2 mm only
    assert [by_hole[f"{s}_c0p2mm"][1][0] for s in ("round", "hexagon", "triangle")] == ["b3d", "rl", "b0"]
    assert by_hole["round_c0p2mm"][1][2]["test_plane_bias_deg"] == 1.0
    assert by_hole["round_c1mm"][1][2] == {}
    rows = list(csv.DictReader((session.path / "campaign" / "results.csv").open()))
    ins = [r for r in rows if r["role"] == "insert"]
    assert len(ins) == 12 and all(r["arm"] and r["block"] for r in ins)
    assert {r["bias_deg"] for r in ins if r["block"] == "T" and r["hole"].endswith("c0p2mm")} == {"1"}
    att = list(csv.DictReader((session.path / "campaign" / "attempts.csv").open()))
    assert all(r["arm"] for r in att if r["role"] == "insert")
    campaign.cmd_status(session, SimpleNamespace())
    status = capsys.readouterr().out
    assert "kill test t" in status and "S       c0p2mm" in status


# ------------------------------------------------------------------------------------------------- the report
def _report_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("killtest_report", PIPELINE / "tools" / "killtest_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cells(spec):
    """spec[(block, arm)] = (first tries, n, stage of the misses)."""
    out = {}
    for key, (k, n, stage) in spec.items():
        out[key] = [{"first": i < k, "ok": True, "stage": "ok" if i < k else stage} for i in range(n)]
    return out


@pytest.mark.parametrize("spec,expect", [
    ({("S", "b0"): (10, 10, ""), ("S", "b3d"): (10, 10, "")}, "KILL-1"),
    ({("S", "b0"): (7, 10, "search"), ("S", "b3d"): (8, 10, "search")}, "HEADROOM-1"),
    ({("S", "b0"): (10, 10, ""), ("S", "b3d"): (10, 10, "")}, "K2 (plane tilt): not run on the robot"),
    ({("T1.0", "b0"): (10, 10, ""), ("T1.0", "b3d"): (9, 10, "post-dip"), ("T1.0", "rl"): (10, 10, "")}, "KILL-2a"),
    ({("T1.0", "b0"): (6, 10, "post-dip"), ("T1.0", "b3d"): (5, 10, "post-dip"), ("T1.0", "rl"): (9, 10, "post-dip")},
     "GO-2"),
    ({("T1.0", "b0"): (6, 10, "post-dip"), ("T1.0", "b3d"): (6, 10, "post-dip"), ("T1.0", "rl"): (7, 10, "post-dip")},
     "KILL-2b"),
])
def test_verdict_rules(spec, expect):
    rep = _report_module()
    blocks = sorted({b for b, _ in spec})
    assert any(expect in v for v in rep.verdicts(_cells(spec), blocks))


def test_fisher_and_wilson():
    rep = _report_module()
    assert rep.fisher_greater(9, 10, 5, 10) == pytest.approx(0.0704, abs=1e-3)
    lo, hi = rep.wilson(10, 10)
    assert hi == pytest.approx(1.0) and 0.70 < lo < 0.73


def test_report_on_a_synthetic_test_session(tmp_path, monkeypatch, capsys):
    test_campaign_run_applies_the_test_per_insert(tmp_path, monkeypatch, capsys)   # leaves a test session behind
    capsys.readouterr()
    session = tmp_path / "session"
    runs = [r["run"] for r in csv.DictReader((session / "campaign" / "results.csv").open())
            if r["role"] == "insert" and r.get("block")]
    for d in (tmp_path).glob("insert_*"):                               # every fake run: a plain corner-in miss
        runs.append(d.name) if d.name not in runs else None
    for i, name in enumerate(runs):
        run = session / "insert" / name
        run.mkdir(parents=True, exist_ok=True)
        (run / "summary.yaml").write_text(yaml.safe_dump(
            {"attempts": [{"attempt": 1, "inserted": False, "outcomes": ["missed"]}]}))
        (run / "plan.yaml").write_text(yaml.safe_dump({"corner_in_m": None if i == 0 else 0.003}))  # 1st: on the board
        if i in (1, 2):                                                  # contact trials: a load abort, a workspace one
            (run / "trial_1").mkdir(exist_ok=True)
            (run / "trial_1" / "result.json").write_text(json.dumps(
                {"outcome": "fault:torque" if i == 1 else "fault:workspace", "wrench_peak": 20.0}))
    rep = _report_module()
    monkeypatch.setattr(sys, "argv", ["killtest_report.py", str(session), "--no-phases"])
    assert rep.main() == 0
    text = (session / "campaign" / "killtest_report.md").read_text()
    assert "| S b0 |" in text and "| T rl |" in text and "## Verdicts" in text
    assert "## Board protection" in text
    alerts = [line for line in text.splitlines() if line.startswith("**ALERT:**")]
    assert len(alerts) == 2                                              # the workspace fault is not a load alert
    assert "started on the board, not corner-in" in alerts[0] and "contact abort fault:torque" in alerts[1]
