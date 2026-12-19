#!/usr/bin/env python3
"""Preflight of the DC-jack demo: everything that can be checked without the robot (docs/running.md).

    pose-refinement/.venv/bin/python pipeline/tools/dc_preflight.py

Nothing here moves the arm or talks to the robot: docker images and containers are listed, peg_search runs with
--dry-run in its image with no network, the camera and ROS are not touched. Each check prints ok / WARN / FAIL;
the exit status is 1 when any check failed.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1]
WORKSPACE = PIPELINE.parent
PYTHON = WORKSPACE / "pose-refinement" / ".venv" / "bin" / "python"
CAD = WORKSPACE / "cad" / "tl-sg1005p.glb"
CALIBRATION = PIPELINE / "tests" / "data" / "dc_session"   # an example calibration, for the dry run only
ROBOT_IMAGE = "peg-search-libfranka-0.9.2"
failed = []


def report(ok: bool | None, what: str, detail: str = "") -> None:
    mark = "ok  " if ok else "WARN" if ok is None else "FAIL"
    print(f"[{mark}] {what}" + (f": {detail}" if detail else ""))
    if ok is False:
        failed.append(what)


def run(argv, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([str(a) for a in argv], capture_output=True, text=True, **kw)


def dry_insert() -> tuple[bool, str]:
    """`pipeline new --overlay config/dc_demo.yaml`, a board_pose.json written by hand (the switch where the NIST
    board was, its jack toward base +y), `pipeline insert --hole dc_jack --dry-run`: the plan, and peg_search's
    move, touches and tilt search with --dry-run. No ROS (the probe's IK is skipped), peg_search in its image with
    --network none. The scratch sessions are removed after, the current session link restored."""
    import json
    import shutil
    import numpy as np
    from board_pipeline import cli, insert, ros
    from board_pipeline.config import PipelineError

    def no_ros(cfg, argv, timeout=20.0):
        raise PipelineError("no ROS here (preflight)")

    calls = []

    def offline(cfg, s, run_dir, program, argv):
        calls.append([str(a) for a in argv])
        command = ["docker", "run", "--rm", "--network", "none", "-u", f"{os.getuid()}:{os.getgid()}",
                   "-e", "HOME=/tmp", "-v", f"{insert.robot_session_dir(cfg, s)}:/ws",
                   "-v", f"{run_dir}:{insert.CONTAINER_RUN_DIR}", "-w", "/ws", ROBOT_IMAGE, f"./build/{program}",
                   *map(str, argv)]
        return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True).returncode

    saved = ros.output, insert.robot_program
    ros.output, insert.robot_program = no_ros, offline
    sessions = WORKSPACE / "sessions"
    link = sessions / "current"
    before = os.readlink(link) if link.is_symlink() else None
    name, calib = f"preflight_{os.getpid()}", f"preflight_calib_{os.getpid()}"
    sessions.mkdir(exist_ok=True)
    (sessions / calib).mkdir()
    for part in ("calibration.json", "config.yaml"):
        shutil.copyfile(CALIBRATION / part, sessions / calib / part)
    try:
        if cli.main(["new", name, "--setup", "eye_in_hand", "--calib-from", calib,
                     "--overlay", "pipeline/config/dc_demo.yaml"]) != 0:
            return False, "pipeline new failed"
        # locate's seed view: the look pose's joints (insert's wrist-turn choice and IK seed start there)
        import yaml
        look = yaml.safe_load((PIPELINE / "config" / "azure_look_pose.yaml").read_text())
        seed = sessions / name / "locate" / "2_seed_fit"
        (seed / "view").mkdir(parents=True)
        (seed / "view" / "joints.json").write_text(json.dumps({"joint_names": look["joint_names"],
                                                                "measured_joints": look["poses"][0]["joints"]}))
        (seed / ".done").write_text("")
        T = np.eye(4)
        T[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]      # board x (toward the jack) along base +y
        T[:3, 3] = [0.515, 0.0, -0.0215 + 0.100 - 0.025]     # on the table where the NIST board stood
        (sessions / name / "board_pose.json").write_text(json.dumps({
            "schema_version": 1, "units": "m", "base_frame": "panda_link0", "board_frame": "board",
            "board_surface_z_m": 0.025, "T_base_board": T.tolist(), "frame_note": "preflight, by hand",
            "source": {"setup": "eye_in_hand", "stage": "locate"}}))
        code = cli.main(["insert", "--hole", "dc_jack", "--dry-run"])
        programs = [c[1] for c in calls]
        tilt = next((c for c in calls if c[1] == "tilt-slide"), [])
        wanted = ["--step-max-dip", "--step-end-after", "--slide-length", "--peck-touch"]
        missing = [w for w in wanted if w not in sum(calls, [])]
        return code == 0 and "tilt-slide" in programs and not missing, \
            f"exit {code}, peg_search {programs}" + (f", missing {missing}" if missing else "") + \
            (f", slide {tilt[tilt.index('--slide-length') + 1]} m" if "--slide-length" in tilt else "")
    finally:
        ros.output, insert.robot_program = saved
        for scratch in (name, calib):
            shutil.rmtree(sessions / scratch, ignore_errors=True)
        if link.is_symlink():
            link.unlink()
        if before is not None:
            os.symlink(before, link)


def main() -> int:
    sys.path.insert(0, str(PIPELINE))
    from board_pipeline import rimfit  # noqa: E402
    from board_pipeline.config import Config  # noqa: E402

    # 1. the pipeline and the vision module
    cfg = Config.template()
    report(cfg.pose_refinement.resolve() == (WORKSPACE / "pose-refinement").resolve(), "pose_refinement",
           str(cfg.pose_refinement))
    report(PYTHON.exists(), "pose-refinement venv", str(PYTHON))
    rimfit.load(cfg)
    model = Path(rimfit.board_model.__file__)
    report(model.parent.parent.name == "pose-refinement" and hasattr(rimfit.board_model, "loop_kinds"),
           "board model: the switch panel", str(model))
    report(cfg["docker"]["container"] == "franka_ros", "ROS container name", cfg["docker"]["container"])

    # 2. generated tables up to date
    done = run([sys.executable, PIPELINE / "tools" / "dc_jack_leads.py", "--check"])
    report(done.returncode == 0, "tilt_leads.yaml dc_jack entry", done.stdout.strip().splitlines()[-1:])
    if CAD.exists():
        done = run([sys.executable, "-I", PIPELINE / "tools" / "switch_model.py", CAD, "--check"])
        report(done.returncode == 0, "switch_panel.json from the CAD", (done.stdout + done.stderr).strip()[-120:])
    else:
        report(None, "switch_panel.json from the CAD", f"{CAD} missing, not compared")

    # 3. docker: images, containers
    images = run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"]).stdout.split()
    for image in ("franka_ros:noetic", f"{ROBOT_IMAGE}:latest"):
        report(image in images, f"docker image {image}")
    running = run(["docker", "ps", "--format", "{{.Names}}"]).stdout.split()
    report("franka_ros" in running or None, "container franka_ros running",
           "" if "franka_ros" in running else "start it: cd docker && docker compose up -d")

    # 4. peg_search: built with the step-over, its options accepted
    session = PIPELINE / "robot_session"
    binary = session / "build" / "peg_search"
    report(binary.exists(), "peg_search built", str(binary))
    if binary.exists():
        report(b"--step-max-dip" in binary.read_bytes(), "peg_search has the step-over (--step-max-dip)")
        ok, detail = dry_insert()
        report(ok, "insert --hole dc_jack --dry-run (a scratch session, the jack placed by hand; peg_search in its "
                   "image with no network)", detail)
        for test in ("tilt_slide_test", "dc_jack_test"):
            done = run(["docker", "run", "--rm", "--network", "none", "-u", f"{os.getuid()}:{os.getgid()}",
                        "-v", f"{session}:/ws", "-w", "/ws", ROBOT_IMAGE, f"./build/{test}"], timeout=600)
            report(done.returncode == 0 and "all passed" in done.stdout, f"{test} (simulation)",
                   done.stdout.strip().splitlines()[-1] if done.stdout else done.stderr.strip()[-120:])

    # 5. the demo's own tests
    done = run([sys.executable, "-m", "pytest", "-q", PIPELINE / "tests" / "test_dc_demo.py"], cwd=PIPELINE)
    if "No module named pytest" in done.stderr:
        done = run(["python3", "-m", "pytest", "-q", PIPELINE / "tests" / "test_dc_demo.py"], cwd=PIPELINE)
    report(done.returncode == 0, "tests/test_dc_demo.py", done.stdout.strip().splitlines()[-1] if done.stdout else "")

    print("\n" + ("all checks passed" if not failed else f"FAILED: {', '.join(failed)}"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
