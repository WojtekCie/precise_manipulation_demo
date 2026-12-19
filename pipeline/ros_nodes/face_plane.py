#!/usr/bin/env python3
"""Lean of the held plug in the hand, from its flat front face set flush on one plane (DC demo, 2026-12-18).

The arm is guided by hand. In every pose i the face is flush on the same flat surface, so the plug's axis a (hand
axes, out of the tip) is the surface's inward normal n (base axes): R_i a = n. Both are unknown, the surface needs
no levelling; the poses must differ by a turn about the surface's normal. Never commands the arm or the hand.

    python3 face_plane.py --out FILE [--tip-from PIVOT_FILE]     (container, robot.launch running)
    python3 face_plane.py --resolve FILE [--drop 1,2]            (offline)
"""
import argparse
import os
import sys

import numpy as np
import yaml

MIN_TURN_DEG = 60.0


def unit(v):
    return v / np.linalg.norm(v)


def angle(a, b):
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))))


def solve(rotations):
    """(plug axis in hand axes, surface's inward normal in base axes), least squares."""
    n = len(rotations)
    a = np.hstack([np.reshape(rotations, (3 * n, 3)), np.tile(-np.eye(3), (n, 1))])
    v = np.linalg.svd(a)[2][-1]
    axis, normal = unit(v[:3]), unit(v[3:])
    return (axis, normal) if axis[2] > 0 else (-axis, -normal)


def turn_spread(rotations):
    """Largest rotation between two poses, deg."""
    return max(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))
               for a in rotations for b in rotations)


def leans(axis):
    """Lean of the axis from the hand's z towards the hand's +x and +y, deg."""
    return np.degrees(np.arctan2(axis[:2], axis[2]))


def report(poses, tip):
    rot = [p[:3, :3] for p in poses]
    if len(poses) < 3 or turn_spread(rot) < MIN_TURN_DEG:
        print(f"need at least 3 poses, with the hand turned at least {MIN_TURN_DEG:.0f} deg between some of them")
        return None
    axis, normal = solve(rot)
    errors = [angle(r @ axis, normal) for r in rot]
    out = {"plug_axis_in_hand": axis.tolist(), "lean_xy_deg": leans(axis).tolist(),
           "lean_total_deg": angle(axis, np.array([0, 0, 1.0])), "surface_normal_in_base": normal.tolist(),
           "surface_tilt_deg": angle(normal, np.array([0, 0, -1.0])), "turn_spread_deg": float(turn_spread(rot)),
           "pose_error_deg": errors}
    print(f"plug axis in the hand: leans {out['lean_total_deg']:.2f} deg "
          f"(towards hand +x {out['lean_xy_deg'][0]:+.2f}, +y {out['lean_xy_deg'][1]:+.2f})")
    print(f"surface: {out['surface_tilt_deg']:.2f} deg from the base's horizontal; turn between poses up to "
          f"{out['turn_spread_deg']:.0f} deg")
    print("error per pose [deg]: " + ", ".join(f"{e:.2f}" for e in errors))
    if len(poses) > 3:
        loo = [leans(solve(rot[:i] + rot[i + 1:])[0]) for i in range(len(rot))]
        out["lean_without_pose_i_deg"] = [v.tolist() for v in loo]
        print("lean x, y without pose i [deg]: " + "; ".join(f"{v[0]:+.2f}, {v[1]:+.2f}" for v in loo))
    if tip is not None:
        h = np.array([normal @ (p[:3, :3] @ tip + p[:3, 3]) for p in poses]) * 1e3
        out["tip_height_spread_mm"] = float(np.ptp(h))
        print(f"check: the pivot's tip along the surface's normal varies by {np.ptp(h):.2f} mm (0 = same plane)")
    return out


def record(topic):
    from panda_calibration import pivot_calibration as pivot
    print("\nSet the plug's face FLUSH on the surface, release the guiding buttons, keep still, then:\n"
          "  Enter  record    u + Enter  drop the last    q + Enter  finish\n"
          "Turn the hand about the vertical between poses (e.g. 0, 90, 180, -90 deg).\n")
    poses = []
    while True:
        command = input(f"[{len(poses)} poses] > ").strip().lower()
        if command == "q":
            return poses
        if command == "u":
            poses = poses[:-1]
        elif command:
            print("  Enter, u or q")
        else:
            try:
                _, r, t, moved = pivot.capture_pose(topic, pivot.SAMPLE_SECONDS)
            except RuntimeError as error:
                print(f"  {error}")
                continue
            if moved > pivot.STILL_RAD:
                print(f"  the arm moved {moved * 1000:.2f} mrad; hold it still and try again")
                continue
            poses.append(np.vstack([np.hstack([r, t[:, None]]), [0, 0, 0, 1]]))
            if len(poses) >= 3:
                report(poses, None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out")
    p.add_argument("--tip-from")
    p.add_argument("--resolve")
    p.add_argument("--drop", default="")
    args = p.parse_args()
    if not args.out and not args.resolve:
        p.error("--out or --resolve")
    tip = None
    if args.tip_from:
        with open(args.tip_from) as f:
            tip = np.array(yaml.safe_load(f)["tip_in_tcp_m"])
    if args.resolve:
        with open(args.resolve) as f:
            data = yaml.safe_load(f)
        drop = {int(v) for v in args.drop.split(",") if v.strip()}
        if tip is None and data.get("tip_in_tcp_m"):
            tip = np.array(data["tip_in_tcp_m"])
        report([np.array(v) for i, v in enumerate(data["O_T_EE"]) if i not in drop], tip)
        return 0

    import rospy
    from panda_calibration import pivot_calibration as pivot
    from panda_calibration.context import default_config_path, load_config
    topic = load_config(default_config_path("calibration_hardware.yaml"))["motion"]["measured_tcp_pose_topic"]
    rospy.init_node("face_plane", anonymous=True, disable_signals=True)
    running = pivot.controller_running(pivot.MOTION_CONTROLLER)
    if running is None:
        print("error: robot.launch is not running", file=sys.stderr)
        return 1
    if running:
        input("The position controller will be stopped so you can guide the arm. Enter to continue, Ctrl-C to abort... ")
        if not pivot.switch_controller(stop=[pivot.MOTION_CONTROLLER]):
            print("error: could not stop the position controller", file=sys.stderr)
            return 1
    poses = []
    try:
        poses = record(topic)
    finally:
        if running:
            input("Let go of the arm, then press Enter to restart the position controller... ")
            ok = pivot.switch_controller(start=[pivot.MOTION_CONTROLLER])
            print("position controller running again" if ok else "WARNING: the position controller did NOT restart")
    print()
    data = {"frame": "panda_hand_tcp", "tip_in_tcp_m": None if tip is None else tip.tolist(),
            "result": report(poses, tip), "O_T_EE": [v.tolist() for v in poses]}
    with open(args.out, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)
    owner = os.stat("/franka_ws")
    os.chown(args.out, owner.st_uid, owner.st_gid)
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
