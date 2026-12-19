#!/usr/bin/env python3
"""
board_model.py - metrology features of the DC-jack demo's "board": the TP-Link TL-SG1005P's back panel
(2026-12-11). The NIST board's model is board_model_nist.py; this one has its interface, so fit_rims6, seed_board,
bundle_rims and franka-ws' board_pipeline use it unchanged.

The features are the panel's edges in its outer face (switch_panel.json, from the CAD by
franka-ws-dc/pipeline/tools/switch_model.py), all at z = Z_TOP:

  * the panel's outline, 100 x 25.2 mm (sampled every 1.5 mm);
  * the DC jack's opening, 9.2 x 11.5 mm (the black jack housing stands 0.3 mm inside it, 0.2-1 mm proud);
  * the lock slot, 3 x 7 mm, and the two slide-switch windows, 5.2 x 2.9 mm (every 0.5 mm).

The outline alone is symmetric under a half turn of the panel; the openings are not (franka-ws rimfit.half_turn
tells the two poses apart by the edges at them).

Two levels, as the NIST model's pocket floors: the case is a plain box, 100 x 25.2 mm and 100 mm deep (the CAD), and
level 1 is its far edge, the front face's outline on the table, BOX_DEPTH below the panel's. A wall the camera sees
(it stands outside the wall's plane) lies between the panel's edge and that far edge in the image: the silhouette
there is the far edge, and the panel's own edge is a fold between two faces of one colour (the real switch's case is
black steel: no contrast). visible() keeps, per side, the panel's edge where the wall is hidden and the far edge where
it is seen: the box's silhouette, whatever the case's colour. With the panel's outline alone, a black case's fit
grew to the silhouette, 31 mm too near the camera (pipeline/tools/switch_vision_check.py --case 40 --sheet).

No rim bias (the NIST chamfer's): rim_bias() is zero whatever the calibration carries. Tilt matters little to the
demo: the robot touches the panel for its height and plane before the search.

The seed (seed_board.py) finds the panel 70-130 mm above the table (the switch stands on its front face): ELEVATED
below, the depth pixels that high above the table's plane, gives the search its centre and height range.
"""
import json
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parent / "switch_panel.json"
Z_TOP = 0.025          # m, the panel's face (holes_switch.yaml surface_z_m)
BOX_DEPTH = 0.100      # m, the case from the panel's face to its front face (the CAD's COMPOUND, a plain box)
SPACING = 0.0010       # m, the default arc-length resampling (switch_panel.json gives each loop its own)
END_SPACING = 0.0004   # m, the outline's short ends (build)

RIM_BIAS_NAMES = ["b0_top", "b0_floor", "b1_top", "b1_floor",
                  "b2_top", "b2_floor", "b3_top", "b3_floor"]
NBIAS = len(RIM_BIAS_NAMES)
RIM_BIAS0 = np.zeros(NBIAS)

# The board's half extent in x, y (franka-ws eye_in_hand: view planning and the "corner" error metrics).
BOARD_HALF = np.array([0.050, 0.0126])

# seed_board.py: where to look for the board. The panel's face stands ~101 mm above the table (the switch on its
# front face, 102 mm deep in the CAD; more on a stand). Depth pixels min_m..max_m above the table's plane form the
# candidate blobs (min_m 70 mm: lower objects on the table are not the switch; the synthetic look views,
# pipeline/tools/switch_vision_check.py, had a black panel's fit go to one 51 mm high with min_m 35 mm), those of
# area_m2 within the factors of the panel's are searched (the largest max_blobs, nearest the image centre first),
# each over uv_span_m about its centroid and h_span_m about its height (minus the panel's own Z_TOP: the board frame's
# origin is that far below the face). Without a blob the whole plane is searched over h_range_m.
# fit_rims6.fit_view then keeps only fits whose face centre stands within face_tol_m of a blob's height (a blob's
# median height: mostly the panel's face seen from above; the camera's depth matched its colour to ~2 mm on the NIST
# board, 2026-12-01) and within centre_tol_m of its centroid in the plane (the median of its points: the panel's
# and the upper walls', within the box's 25.2 x 100 mm footprint; a seen end wall pulls it ~7 mm along).
ELEVATED = {"min_m": 0.070, "max_m": 0.40, "area_m2": 0.100 * 0.0252, "area_factors": (0.35, 3.0),
            "max_blobs": 3, "uv_span_m": 0.04, "h_span_m": (-0.024, 0.064), "face_tol_m": 0.020,
            "centre_tol_m": 0.020}
H_RANGE = np.arange(0.030, 0.1861, 0.008)
SEED_SILHOUETTE = True  # seed_board.search scores the edges visible() gives at each yaw (the case's silhouette)
MIN_PEAK_FRACTION = 0.2  # fit_rims6: an edge point under this fraction of the strong edges' gradient is not used

_CACHE = {}


def _signed_area(polygon):
    """Shoelace area; the SIGN carries the winding direction."""
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def _resample(polygon, spacing):
    """Uniform arc-length resampling of a closed polygon."""
    closed = np.vstack([polygon, polygon[:1]])
    segment_lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arc_length = np.concatenate([[0], np.cumsum(segment_lengths)])
    point_count = max(24, int(round(arc_length[-1] / spacing)))
    wanted = np.linspace(0, arc_length[-1], point_count, endpoint=False)
    return np.stack([np.interp(wanted, arc_length, closed[:, 0]),
                     np.interp(wanted, arc_length, closed[:, 1])], 1)


def _normals(polygon, out_of_loop):
    """Unit in-plane normals: out of the loop (the outline: away from the panel) or into it (an opening)."""
    tangents = np.roll(polygon, -1, 0) - np.roll(polygon, 1, 0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    right = np.stack([tangents[:, 1], -tangents[:, 0]], 1)   # outward for a counter-clockwise loop
    x, y = polygon[:, 0], polygon[:, 1]
    counter_clockwise = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0   # (_signed_area has the other sign)
    outward = right if counter_clockwise else -right
    return outward if out_of_loop else -outward


def loops():
    """[(kind, polygon Nx2 m, spacing m)] from switch_panel.json."""
    if "loops" not in _CACHE:
        data = json.loads(MODEL.read_text())
        _CACHE["loops"] = [(l["kind"], np.asarray(l["points_m"], float), float(l["spacing_m"]))
                           for l in data["loops"]]
    return _CACHE["loops"]


def loop_kinds():
    """Each loop id's kind: "outline", "dc_opening", "lock_slot", "window" or (level 1) "far_outline" (franka-ws
    rimfit.half_turn: the openings are what a half turn of the panel moves)."""
    return [kind for kind, _, _ in loops()] + ["far_outline"]


def build(z_level=None, min_area=None, max_area=None, max_absy=None):
    """(pts Nx2 m, normals Nx2, loop id N) of the panel's edges. The NIST model's arguments are accepted and ignored
    (there is one level)."""
    if "build" not in _CACHE:
        points, normals, ids = [], [], []
        for index, (kind, polygon, spacing) in enumerate(loops()):
            resampled = _resample(polygon, spacing)
            if kind == "outline":
                # The short ends as many points as a long side: they alone hold the panel along its length (a
                # black case shows no openings); at the outline's 1.5 mm they were a fifth of it, and a fit slid
                # 8-12 mm along (switch_vision_check --case 40 --sheet). Every END_SPACING there.
                ends = _resample(polygon, END_SPACING)
                ends = ends[np.abs(ends[:, 0]) > BOARD_HALF[0] - 1e-4]
                resampled = np.concatenate([resampled[np.abs(resampled[:, 0]) <= BOARD_HALF[0] - 1e-4], ends])
                resampled = resampled[np.argsort(np.arctan2(resampled[:, 1] / BOARD_HALF[1],
                                                            resampled[:, 0] / BOARD_HALF[0]))]
            points.append(resampled)
            normals.append(_normals(resampled, out_of_loop=kind == "outline"))
            ids.append(np.full(len(resampled), index))
        _CACHE["build"] = (np.concatenate(points), np.concatenate(normals), np.concatenate(ids))
    return tuple(a.copy() for a in _CACHE["build"])


def outline(z=Z_TOP):
    """The panel's outer rectangle at height z, as 4 corners in board metres (for drawing)."""
    (x0, y0), (x1, y1) = -BOARD_HALF, BOARD_HALF
    return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])


def pts3(pts2):
    return np.concatenate([pts2, np.full((len(pts2), 1), Z_TOP)], 1)


def build_levels(levels=None):
    """(pts3 m, nrm2, level, loop): the face's edges (level 0) and the case's far outline, BOX_DEPTH below the face
    (level 1, loop id len(loops())); see the module doc."""
    points, normals, loop = build()
    far = loop == loop_kinds().index("outline")
    far_points = np.concatenate([points[far], np.full((far.sum(), 1), Z_TOP - BOX_DEPTH)], 1)
    return (np.concatenate([pts3(points), far_points]), np.concatenate([normals, normals[far]]),
            np.r_[np.zeros(len(points), int), np.ones(far.sum(), int)],
            np.r_[loop, np.full(far.sum(), len(loops()))])


def pad_bias(b):
    """Accept a shorter bias vector (an older bundle) and zero-fill the rest."""
    b = np.asarray(b, float).ravel()
    if len(b) >= NBIAS:
        return b[:NBIAS]
    return np.concatenate([b, np.zeros(NBIAS - len(b))])


def rim_bias(pts3, nrm2, level, R, t, bias):
    """Zero: the NIST rim bias (its chamfered hole tops, its pocket floors) says nothing about the panel's edges."""
    return np.zeros(len(pts3))


def biased_pts(pts3, nrm2, level, R, t, bias):
    """pts3 unchanged (rim_bias is zero); a copy, as the NIST model returns."""
    return np.array(pts3, float, copy=True)


def visible(pts3, nrm2, level, loop, R, t, z_shoulder=None):
    """The edges a camera at (R, t) (camera <- board) sees against another surface: the openings (from in front of
    the face), and of each side of the case the panel's edge where its wall is hidden, the far edge where it is seen
    (the camera outside the wall's plane). See the module doc."""
    camera = -np.asarray(R, float).T @ np.asarray(t, float)
    sees_wall = ((camera[:2] - pts3[:, :2]) * nrm2).sum(1) > 0
    kind = np.asarray(loop_kinds())[loop]
    return np.where(kind == "far_outline", sees_wall,
                    np.where(kind == "outline", ~sees_wall, camera[2] > Z_TOP))


def _print_summary():
    points, _, loop = build()
    print(f"{int(loop.max()) + 1} loops, {len(points)} edge points")
    for index, (kind, polygon, spacing) in enumerate(loops()):
        sel = points[loop == index]
        lo, hi = sel.min(0) * 1e3, sel.max(0) * 1e3
        print(f"  {kind:10s} n={len(sel):4d}  x [{lo[0]:7.2f}, {hi[0]:7.2f}]  y [{lo[1]:6.2f}, {hi[1]:6.2f}] mm  "
              f"every {spacing * 1e3:.1f} mm")


if __name__ == "__main__":
    _print_summary()
