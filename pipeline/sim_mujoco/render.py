#!/usr/bin/env python3
"""Renders a simulated run (2026-12-17): out/<name>/sim.qpos.csv through its scene.xml with MuJoCo's renderer (EGL on
the GPU), to an mp4 and/or PNG frames. Two views side by side: a close-up section across the slide at the jack (the
plug's face, the housing, the barrel and the pin), and the arm from the side; the phase and time in the corner.

  MUJOCO_GL=egl .venv/bin/python -I render.py out/<name> [--mp4 out/<name>/sim.mp4] [--speed 4]
      [--from 0 --to 1e9] [--png-at 12.5 --png-at 30]
"""
import argparse
import csv
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

PHASES = {10: "move", 11: "tilt", 12: "descend", 13: "press on", 14: "settle", 15: "preload",
          16: "slide (search)", 17: "straighten", 18: "press in", 19: "release", 20: "lift",
          21: "done", 22: "tare", 23: "spiral", 24: "retry", 25: "over the hole", 26: "plunge",
          27: "step over"}


def load_states(path: Path):
    t, ph, q = [], [], []
    with path.open() as f:
        for row in csv.reader(f):
            t.append(float(row[0]))
            ph.append(int(row[1]))
            q.append([float(v) for v in row[2:]])
    return np.array(t), np.array(ph), np.array(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--mp4", type=Path)
    ap.add_argument("--speed", type=float, default=4.0, help="sim seconds per video second")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--from", dest="t0", type=float, default=0.0)
    ap.add_argument("--to", dest="t1", type=float, default=1e9)
    ap.add_argument("--png-at", type=float, action="append", default=[])
    ap.add_argument("--size", type=int, default=480)
    a = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(str(a.run / "scene.xml"))
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.size)
    m.vis.global_.offheight = max(m.vis.global_.offheight, a.size)
    d = mujoco.MjData(m)
    t, ph, qs = load_states(a.run / "sim.qpos.csv")
    jack = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "jack_axis")
    mujoco.mj_forward(m, d)
    jx = d.site_xpos[jack].copy()
    jmat = d.site_xmat[jack].reshape(3, 3)
    xaxis = jmat[:, 0]  # the slide direction in the base
    slide_az = math.degrees(math.atan2(xaxis[1], xaxis[0]))
    r = mujoco.Renderer(m, a.size, a.size)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    close = mujoco.MjvCamera()
    close.type = mujoco.mjtCamera.mjCAMERA_FREE
    close.lookat[:] = jx + xaxis * -0.004 + np.array([0, 0, 0.003])
    close.distance = 0.032
    close.azimuth = slide_az + 90.0  # looking across the slide: the slide runs left to right
    close.elevation = -10.0
    wide = mujoco.MjvCamera()
    wide.type = mujoco.mjtCamera.mjCAMERA_FREE
    wide.lookat[:] = jx + np.array([0, 0, 0.25])
    wide.distance = 1.3
    wide.azimuth = slide_az + 90.0
    wide.elevation = -15.0

    def frame(i):
        d.qpos[:] = qs[i]
        mujoco.mj_forward(m, d)
        imgs = []
        for cam in (close, wide):
            r.update_scene(d, camera=cam, scene_option=opt)
            imgs.append(r.render())
        img = Image.fromarray(np.concatenate(imgs, axis=1))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 330, 22], fill=(255, 255, 255))
        draw.text((6, 5), f"t {t[i]:6.2f} s   {PHASES.get(int(ph[i]), str(ph[i]))}", fill=(0, 0, 0))
        return img

    for when in a.png_at:
        i = int(np.argmin(np.abs(t - when)))
        out = a.run / f"frame_{when:07.2f}.png"
        frame(i).save(out)
        print(out)
    if a.mp4:
        import imageio_ffmpeg
        sel = np.where((t >= a.t0) & (t <= a.t1))[0]
        times = np.arange(t[sel[0]], t[sel[-1]], a.speed / a.fps)
        idx = np.searchsorted(t, times).clip(0, len(t) - 1)
        w = imageio_ffmpeg.write_frames(str(a.mp4), (2 * a.size, a.size), fps=a.fps, quality=7, macro_block_size=8)
        w.send(None)
        for i in idx:
            w.send(np.asarray(frame(i)).tobytes())
        w.close()
        print(f"{a.mp4}: {len(idx)} frames")


if __name__ == "__main__":
    main()
