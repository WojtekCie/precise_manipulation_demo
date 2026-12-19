#!/usr/bin/env python3
"""The DC-jack demo's vision model: the TL-SG1005P's back panel edges from its CAD (2026-12-11).

Writes <pose-refinement>/boardpose/switch_panel.json, which board_model.py reads instead of the NIST
board's STL: the closed edge loops of the back panel's outer face, in the board frame of config/holes_switch.yaml:

  board x = -x_cad, y = z_cad - 12.6 mm, z = y_cad - 25 mm   (the panel's face at y_cad = 50 mm -> z = 25 mm)

i.e. looking at the panel with its printing upright: x to the right (toward the DC jack), y up (the case's top), z
out of the panel. The loops: the panel's outline (100 x 25.2 mm), the DC jack's opening (9.2 x 11.5 mm, the black
housing 0.3 mm inside it), the lock slot (3 x 7 mm) and the two slide-switch windows (5.2 x 2.9 mm). Each loop gets
the arc-length spacing the fit samples it at (`spacing_m`): the outline 1.5 mm, the openings 0.5 mm, so the openings
(the only features a 180 deg turn of the panel does not map onto themselves) carry about half the points.

    python3 pipeline/tools/switch_model.py <switch .glb or .step> [--out FILE] [--check]

Needs trimesh (and cascadio for a .step). The CAD (a third-party model of the switch, 'tp-link_4-port_PoE+_switch v1.step')
is not in this repository; switch_panel.json, the edges read from it, is. --check: compare with the existing file instead of writing it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "pose-refinement" / "boardpose" / "switch_panel.json"
PANEL_Y_CAD = 0.050       # the back face's plane, CAD y (m)
Y_OFFSET = 0.0126         # board y = z_cad - this (the panel's 25.2 mm centred)
SURFACE_Z = 0.025         # the panel face in the board frame (holes_switch.yaml surface_z_m)
SPACING = {"outline": 0.0015, "dc_opening": 0.0005, "lock_slot": 0.0005, "window": 0.0005}


def load_case(path: Path):
    import trimesh
    scene = trimesh.load(str(path))
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        if name == "COMPOUND":  # the case (sheet metal) in this CAD
            mesh = scene.geometry[name].copy()
            mesh.apply_transform(transform)
            return mesh
    raise SystemExit(f"{path}: no COMPOUND (case) body")


def panel_loops(mesh) -> list[np.ndarray]:
    """Closed outlines (board frame xy, m) of the faces lying in the back panel's plane, facing out."""
    centres, normals = mesh.triangles_center, mesh.face_normals
    faces = np.nonzero((normals[:, 1] > 0.99) & (np.abs(centres[:, 1] - PANEL_Y_CAD) < 1e-5))[0]
    path = mesh.outline(faces)
    loops = []
    for entity in path.entities:
        p = path.vertices[entity.points]
        xy = np.stack([-p[:, 0], p[:, 2] - Y_OFFSET], 1)
        if np.linalg.norm(xy[0] - xy[-1]) < 1e-9:
            xy = xy[:-1]
        loops.append(xy)
    return loops


def classify(loop: np.ndarray) -> str:
    lo, hi = loop.min(0), loop.max(0)
    size = hi - lo
    if size[0] > 0.09:
        return "outline"
    if 0.008 < size[0] < 0.011 and 0.010 < size[1] < 0.013:
        return "dc_opening"
    if size[0] < 0.004 and size[1] > 0.006:
        return "lock_slot"
    if 0.004 < size[0] < 0.006 and size[1] < 0.0035:
        return "window"
    raise SystemExit(f"unexpected loop x [{lo[0] * 1e3:.2f}, {hi[0] * 1e3:.2f}] y [{lo[1] * 1e3:.2f}, "
                     f"{hi[1] * 1e3:.2f}] mm")


def model(path: Path) -> dict:
    loops = panel_loops(load_case(path))
    out = []
    for loop in sorted(loops, key=lambda l: (-(l.max(0) - l.min(0))[0], l.mean(0)[0])):
        kind = classify(loop)
        out.append({"kind": kind, "spacing_m": SPACING[kind],
                    "points_m": [[round(float(x), 7), round(float(y), 7)] for x, y in loop]})
    kinds = [l["kind"] for l in out]
    if sorted(kinds) != sorted(["outline", "dc_opening", "lock_slot", "window", "window"]):
        raise SystemExit(f"expected the outline, the DC opening, the lock slot and two windows, got {kinds}")
    return {"source": f"{Path(path).name} (COMPOUND, faces at y_cad = 50 mm), pipeline/tools/switch_model.py",
            "frame": "board: x = -x_cad, y = z_cad - 12.6 mm, z = y_cad - 25 mm; the panel face at z = surface_z_m",
            "surface_z_m": SURFACE_Z, "half_extent_m": [0.050, 0.0126], "loops": out}


def summary(data: dict) -> str:
    lines = []
    for loop in data["loops"]:
        p = np.asarray(loop["points_m"])
        lo, hi = p.min(0) * 1e3, p.max(0) * 1e3
        lines.append(f"  {loop['kind']:10s} {len(p):4d} vertices  x [{lo[0]:7.2f}, {hi[0]:7.2f}]  "
                     f"y [{lo[1]:6.2f}, {hi[1]:6.2f}] mm, sampled every {loop['spacing_m'] * 1e3:.1f} mm")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cad", type=Path, help="the switch CAD (.glb, or .step with cascadio)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true", help="compare with --out instead of writing it")
    args = parser.parse_args()
    data = model(args.cad)
    print(summary(data))
    dc = next(np.asarray(l["points_m"]) for l in data["loops"] if l["kind"] == "dc_opening")
    centre = 0.5 * (dc.min(0) + dc.max(0))
    print(f"  DC opening centre ({centre[0] * 1e3:.2f}, {centre[1] * 1e3:.2f}) mm "
          f"(the jack's barrel axis, holes_switch.yaml: (23.10, 0.39) mm)")
    if not math.isclose(centre[0], 0.0231, abs_tol=2e-4):
        raise SystemExit("the DC opening is not where holes_switch.yaml has the jack")
    text = json.dumps(data, indent=1) + "\n"
    if args.check:
        same = args.out.exists() and json.loads(args.out.read_text()) == json.loads(text)
        print(f"{args.out}: {'up to date' if same else 'DIFFERS'}")
        return 0 if same else 1
    args.out.write_text(text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
