"""A wall-clock timeline of what the pipeline did, for replaying a run (RViz) and syncing it with videos.

`pipeline locate` and `pipeline submission run` open one (locate/timeline.jsonl, submission/timeline.jsonl); while
it is open, every robot program (peg_search's moves, the gripper) and every robot.launch hand-over appends a line:

    {"unix_time": 1764756123.412, "event": "robot_program_end", "program": "peg_search", ...}

unix_time is time.time() on the host; the containers share the host clock, so it lines up with peg_search's
per-sample unix_time column and with ROS header stamps. Nothing is written while no timeline is open, so other
commands (and the tests) are unaffected.

joint_recorder() records the arm's and the hand's joint states from ROS (ros_nodes/record_joints.py) for motion that
goes through robot.launch instead of a libfranka program (locate's look and capture moves).
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import time
from pathlib import Path

_path: Path | None = None


def now() -> float:
    return time.time()


def current() -> Path | None:
    return _path


@contextlib.contextmanager
def opened(path: Path, **fields):
    """Append events to path (JSON lines) inside the block; restores the previous timeline afterwards."""
    global _path
    previous = _path
    path.parent.mkdir(parents=True, exist_ok=True)
    _path = path
    event("timeline_open", **fields)
    try:
        yield path
    except BaseException as error:
        event("timeline_close", error=f"{type(error).__name__}: {error}")
        raise
    else:
        event("timeline_close")
    finally:
        _path = previous


def event(name: str, **fields) -> None:
    """One line on the open timeline (no-op without one). Never raises: a timeline must not stop the robot work."""
    if _path is None:
        return
    record = {"unix_time": round(now(), 6), "event": name}
    record.update({k: _plain(v) for k, v in fields.items()})
    try:
        with _path.open("a") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as error:
        print(f"  (timeline: could not write {_path}: {error})", flush=True)


def _plain(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


@contextlib.contextmanager
def joint_recorder(cfg, out: Path):
    """Record ROS joint states into out/ (joints_arm.csv, joints_hand.csv) while the block runs.

    Best effort: a recorder that fails to start or stop only prints a note (the stage's own work goes on)."""
    from board_pipeline import ros

    out.mkdir(parents=True, exist_ok=True)
    stop = out / "stop"
    stop.unlink(missing_ok=True)
    workspace = cfg["docker"]["workspace"]
    node = ros.container_path(cfg, Path(__file__).resolve().parents[1] / "ros_nodes" / "record_joints.py")
    inner = f"{ros.ROS_SETUP.format(workspace=workspace)} && exec python3 {node} {ros.container_path(cfg, out)}"
    process = None
    try:
        process = subprocess.Popen(["docker", "exec", cfg["docker"]["container"], "bash", "-c", inner],
                                   stdin=subprocess.DEVNULL)
        event("joint_recorder_start", out=out)
    except OSError as error:
        print(f"  (joint recorder not started: {error})", flush=True)
    try:
        yield out
    finally:
        if process is not None:
            stop.touch()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                print("  (joint recorder did not stop in 10 s; killed)", flush=True)
            event("joint_recorder_stop", out=out, exit_code=process.returncode)
            ros.reclaim(cfg, out)
        stop.unlink(missing_ok=True)
