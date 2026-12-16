"""Offline tests for D3 contact-mode integration (`rl`, `b3d`, `b1_2stage`) and `check_rl_run.py`."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from board_pipeline import campaign, insert  # noqa: E402
from board_pipeline.config import Config, PipelineError  # noqa: E402

PIPELINE = Path(__file__).resolve().parents[1]
POLICY_REL = "policies/ft2_hd_520.txt"
POLICY_ABS = PIPELINE / "robot_session" / POLICY_REL


def _tool():
    return SimpleNamespace(point=np.array([0.0, 0.0]), tip_offset=np.array([0.0, -0.017, 0.039]),
                           grasp_width_mm=8.0)


def _setup_session(tmp_path: Path, hole: str):
    session_dir = tmp_path / "session"
    (session_dir / "targets").mkdir(parents=True, exist_ok=True)
    board = np.eye(4)
    board[:3, 3] = [0.45, -0.0166, -0.019]
    target = session_dir / "targets" / f"{hole}.json"
    target.write_text(json.dumps({"T_base_board": board.tolist(), "board_surface_z_m": 0.025,
                                  "source": {"board_pose_sha256": "sha-n"}}))

    def probe_target(session, holes, name, tip_from, height_mm, turn, joint_correction=True):
        return _tool(), "CAD", target, ["--board-pose", "/franka_ws/x.json", "--offset", 0, 0, 0.006]

    cfg = Config(dict(Config.template().data))
    session = SimpleNamespace(cfg=cfg, path=session_dir, name="test_session")
    return cfg, session, probe_target


def test_resolve_contact_modes_and_clearances():
    cfg = Config.template()
    s = dict(cfg["insert"])

    # Disabled for None / b0
    assert insert.resolve_contact(cfg, s, SimpleNamespace(contact_mode=None), "round", 0.2, "round_c0p2mm") is None
    assert insert.resolve_contact(cfg, s, SimpleNamespace(contact_mode="b0"), "round", 0.2, "round_c0p2mm") is None

    # Skipped at 3.0 mm (> contact_max_clearance_mm = 1.0)
    assert insert.resolve_contact(cfg, s, SimpleNamespace(contact_mode="rl"), "round", 3.0, "round_c3mm") is None

    # Enabled for rl / b3d / b1_2stage at <= 1.0 mm
    for mode in ("rl", "b3d", "b1_2stage"):
        for clr in (1.0, 0.2, 0.03):
            res = insert.resolve_contact(
                cfg, s, SimpleNamespace(contact_mode=mode, abort_torque=6.5), "l_shape", clr, f"l_shape_c{clr}"
            )
            assert res is not None
            assert res["mode"] == mode
            argv = res["args"]
            assert argv[argv.index("--contact-mode") + 1] == mode
            assert argv[argv.index("--contact-policy") + 1] == POLICY_REL
            assert argv[argv.index("--contact-shape") + 1] == "l_shape"
            assert argv[argv.index("--clearance-mm") + 1] == f"{clr:g}"
            assert argv[argv.index("--hold-clamp") + 1] == "1"
            assert argv[argv.index("--funnel-hold-across") + 1] == "1"
            assert argv[argv.index("--funnel-max-push") + 1] == "12"
            assert argv[argv.index("--funnel-force") + 1] == "0"
            assert argv[argv.index("--funnel-stall-fraction") + 1] == "0.2"
            assert argv[argv.index("--funnel-stall-s") + 1] == "0.25"
            assert argv[argv.index("--cmd-smooth-ms") + 1] == "15"
            assert argv[argv.index("--wrench-window-ms") + 1] == "50"
            assert argv[argv.index("--damping-ratio") + 1] == "0.7"
            assert argv[argv.index("--abort-torque") + 1] == "6.5"

    # Explicit null omits funnel overrides so C++ falls back to policy file values
    s_null = dict(s, contact_funnel_max_push_n=None, contact_funnel_force_n=None,
                  contact_funnel_stall_fraction=None, contact_funnel_stall_s=None,
                  contact_cmd_smooth_ms=None, contact_wrench_window_ms=None,
                  contact_damping_ratio=None)
    res_null = insert.resolve_contact(cfg, s_null, SimpleNamespace(contact_mode="b3d"), "round", 0.2, "round_c0p2mm")
    for flag in ("--funnel-max-push", "--funnel-force", "--funnel-speed", "--funnel-stall-fraction",
                 "--funnel-stall-s", "--cmd-smooth-ms", "--wrench-window-ms", "--damping-ratio"):
        assert flag not in res_null["args"]

    # Missing policy raises PipelineError
    with pytest.raises(PipelineError, match="contact policy not found"):
        insert.resolve_contact(
            cfg, s, SimpleNamespace(contact_mode="rl", contact_policy="policies/does_not_exist.txt"),
            "round", 0.2, "round_c0p2mm",
        )


def test_insert_run_contact_mode_and_no_release(tmp_path, monkeypatch):
    cfg, session, probe_target = _setup_session(tmp_path, "round_c0p2mm")
    calls = []
    hand_opened = []
    lifted = []

    def fake_peg_search(c, s, out, argv):
        argv = list(map(str, argv))
        calls.append(argv)
        if argv[1] == "peck":
            (out / "peck.json").write_text(json.dumps({
                "ok": True, "stage": "done", "inserted": False, "board_measured": 0.006,
                "plane": {"point": [0.45, -0.0166, 0.006], "slope": [0.0, 0.0]},
                "touch_points": [[0.43, -0.0166, 0.006]],
                "first": {"xy": [0.45, -0.0166], "tip_z": 0.006, "result": "board"},
            }))
        elif argv[1] == "tilt-slide":
            res_name = Path(argv[argv.index("--result") + 1]).name
            (out / res_name).write_text(json.dumps({
                "ok": True, "stage": "done", "inserted": True, "outcomes": ["inserted"],
            }))
        return 0

    monkeypatch.setattr(insert, "peg_search", fake_peg_search)
    monkeypatch.setattr(insert, "launch_running", lambda c, s: False)
    monkeypatch.setattr(insert, "open_hand", lambda c, s, out, w: hand_opened.append(w) or True)
    monkeypatch.setattr(insert, "lift", lambda *a, **k: lifted.append(a) or True)
    monkeypatch.setattr(insert.ros, "controller_states", lambda c: {})
    monkeypatch.setattr(insert.ros, "container_path", lambda c, p: f"/c/{Path(p).name}")
    monkeypatch.setattr(insert.ros, "check_robot_ready", lambda c: None)
    monkeypatch.setattr(insert.ros, "rosrun", lambda *a, **k: None)

    args = SimpleNamespace(
        hole="round_c0p2mm", attempts=None, height=None, tip_from=None, turn=0.0,
        no_joint_correction=True, slide_dir=None, pattern=None, method="tilt",
        here=True, dry_run=False, no_board_correction=True, no_centre=False,
        search=None, touches="1", corner_in=None,
        contact_mode="rl", contact_policy=None, abort_torque=None, no_release=True,
    )
    outcome = insert.run(session, args, probe_target, restart_launch=False)
    assert outcome["inserted"] is True
    assert outcome["summary"]["contact_mode"] == "rl"
    assert outcome["summary"]["contact_policy"] == POLICY_REL
    assert outcome["summary"]["released"] is False
    assert hand_opened == []
    assert lifted == []

    tilt_calls = [a for a in calls if a[1] == "tilt-slide"]
    assert len(tilt_calls) == 1
    argv = tilt_calls[0]
    assert argv[argv.index("--contact-mode") + 1] == "rl"
    assert argv[argv.index("--contact-policy") + 1] == POLICY_REL
    assert argv[argv.index("--contact-shape") + 1] == "round"
    assert argv[argv.index("--clearance-mm") + 1] == "0.2"
    assert argv[argv.index("--hold-clamp") + 1] == "1"
    assert argv[argv.index("--funnel-hold-across") + 1] == "1"
    assert argv[argv.index("--funnel-max-push") + 1] == "12"
    assert argv[argv.index("--funnel-force") + 1] == "0"
    assert argv[argv.index("--funnel-stall-fraction") + 1] == "0.2"
    assert argv[argv.index("--funnel-stall-s") + 1] == "0.25"
    assert argv[argv.index("--cmd-smooth-ms") + 1] == "15"
    assert argv[argv.index("--wrench-window-ms") + 1] == "50"
    assert argv[argv.index("--damping-ratio") + 1] == "0.7"
    assert argv[argv.index("--trial-dir") + 1] == f"{insert.CONTAINER_RUN_DIR}/trial_1"
    assert "--plunge" not in argv
    assert "--start-in-hole" not in argv
    assert "--release-width" not in argv


def test_insert_run_plunge_method_skips_plunge_in_contact_mode(tmp_path, monkeypatch):
    cfg, session, probe_target = _setup_session(tmp_path, "round_c1mm")
    calls = []

    def fake_peg_search(c, s, out, argv):
        argv = list(map(str, argv))
        calls.append(argv)
        if argv[1] == "peck":
            (out / "peck.json").write_text(json.dumps({
                "ok": True, "stage": "done", "inserted": False, "board_measured": 0.006,
                "plane": {"point": [0.45, -0.0166, 0.006], "slope": [0.0, 0.0]},
                "touch_points": [[0.43, -0.0166, 0.006]],
                "first": {"xy": [0.45, -0.0166], "tip_z": 0.006, "result": "board"},
            }))
        elif argv[1] == "tilt-slide":
            res_name = Path(argv[argv.index("--result") + 1]).name
            (out / res_name).write_text(json.dumps({
                "ok": True, "stage": "done", "inserted": True, "outcomes": ["inserted"],
            }))
        return 0

    monkeypatch.setattr(insert, "peg_search", fake_peg_search)
    monkeypatch.setattr(insert, "launch_running", lambda c, s: False)
    monkeypatch.setattr(insert, "open_hand", lambda c, s, out, w: True)
    monkeypatch.setattr(insert, "lift", lambda *a, **k: True)
    monkeypatch.setattr(insert, "_centre_and_record", lambda *a, **k: None)
    monkeypatch.setattr(insert.ros, "controller_states", lambda c: {})
    monkeypatch.setattr(insert.ros, "container_path", lambda c, p: f"/c/{Path(p).name}")

    args = SimpleNamespace(
        hole="round_c1mm", attempts=1, height=None, tip_from=None, turn=0.0,
        no_joint_correction=True, slide_dir=None, pattern=None, method="plunge",
        here=True, dry_run=False, no_board_correction=True, no_centre=True,
        search=None, touches="1", corner_in=None,
        contact_mode="rl", contact_policy=None, abort_torque=None, no_release=False,
    )
    outcome = insert.run(session, args, probe_target, restart_launch=False)
    assert outcome["inserted"] is True
    peck_calls = [a for a in calls if a[1] == "peck"]
    tilt_calls = [a for a in calls if a[1] == "tilt-slide"]
    assert len(peck_calls) == 1
    last_max_pts = len(peck_calls[0]) - 1 - peck_calls[0][::-1].index("--peck-max-points")
    assert peck_calls[0][last_max_pts + 1] == "0"
    assert len(tilt_calls) == 1
    assert "--plunge" not in tilt_calls[0]
    assert "--start-in-hole" in tilt_calls[0]
    assert tilt_calls[0][tilt_calls[0].index("--trial-dir") + 1] == f"{insert.CONTAINER_RUN_DIR}/trial_1"


def test_campaign_insert_args_forwards_contact_mode():
    cargs = SimpleNamespace(
        no_board_correction=False, corner_in="off",
        contact_mode="rl", contact_policy=POLICY_REL, abort_torque=7.0,
    )
    iargs = campaign._insert_args(cargs, "l_shape_c0p2mm", park=False)
    assert iargs.contact_mode == "rl"
    assert iargs.contact_policy == POLICY_REL
    assert iargs.abort_torque == 7.0
    assert iargs.no_release is False
    assert iargs.corner_in == "off"


def test_check_rl_run_loads_policy_normaliser():
    spec = importlib.util.spec_from_file_location("check_rl_run", PIPELINE / "tools" / "check_rl_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mean, std = mod.load_norm_from_policy(POLICY_ABS)
    assert mean.shape == (36,)
    assert std.shape == (36,)
    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(std))
    assert np.all(std > 0.0)
