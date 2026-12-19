"""The DC-jack demo's hand-tuning file (2026-12-16): sessions/<session>/tuning.yaml.

One place for the values tuned by hand between runs: the plug tip from the flange, the search's tilt,
forces, step-over, the press, the panel touches and the force guard's limits. Read by `pipeline insert` (and, for
the tip, every command that resolves the tip) at each start; a value left null keeps what config.yaml /
tips/<shape>.yaml give. The values are appended to the hole's tilt_slide_args / peck_options (peg_search takes the
last occurrence of an option), the tilt also replaces --tilt-deg in peg_search_options (the reach check reads it).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from board_pipeline.config import PipelineError

FILE_NAME = "tuning.yaml"
TCP_FROM_FLANGE_MM = 103.4  # panda_hand_tcp along the flange z (Franka Hand)

# (section, key) -> (peg_search option, scale from the file's unit to peg_search's)
TILT_SLIDE = {
    ("search", "tilt_deg"): ("--tilt-deg", 1.0),
    ("search", "press_force_N"): ("--press", 1.0),
    ("search", "contact_force_N"): ("--contact-force", 1.0),
    ("search", "speed_mm_s"): ("--slide-speed", 1e-3),
    ("search", "lift_when_target_ahead_mm"): ("--slide-max-lead", 1e-3),
    ("search", "lift_after_stall_s"): ("--slide-pin-time", 1.0),
    ("hole_detection", "drop_mm"): ("--dip-depth", 1e-3),
    ("hole_detection", "relative_drop_mm"): ("--dip-drop", 1e-3),
    ("hole_detection", "within_s"): ("--dip-window", 1.0),
    ("hole_detection", "housing_step_mm"): ("--step-max-dip", 1e-3),
    ("step_over", "lift_mm"): ("--step-lift", 1e-3),
    ("step_over", "lift_increment_mm"): ("--step-lift-inc", 1e-3),
    ("step_over", "advance_over_obstacle_mm"): ("--step-advance", 1e-3),
    ("step_over", "max_per_line"): ("--step-max", 1.0),
    ("press", "force_N"): ("--hold-force", 1.0),
    ("press", "depth_mm"): ("--insert-depth", 1e-3),
    ("press", "seated_from_mm"): ("--seated-depth", 1e-3),
}
PECK = {
    ("panel_touches", "speed_mm_s"): ("--peck-speed", 1e-3),
    ("panel_touches", "force_N"): ("--peck-contact-force", 1.0),
}
PAIRS = {  # options taking two values
    "--force-limit-search": (("force_limits", "search_side_N"), ("force_limits", "search_down_N")),
    "--force-limit-hold": (("force_limits", "press_side_N"), ("force_limits", "press_down_N")),
}
SINGLES = {
    ("straighten", "stop_at_side_N"): ("--upright-max-lateral", 1.0),
    ("force_limits", "in_air_N"): ("--force-limit-air", 1.0),
    ("force_limits", "print_every_s"): ("--force-display", 1.0),
    ("force_limits", "max_rotation_rad_s"): ("--max-rot-speed", 1.0),  # 2026-12-17: 0.3 stopped the press at 4.7 mm
}


def path(session_path) -> Path:
    return Path(session_path) / FILE_NAME


def load(session_path) -> dict | None:
    """The session's tuning file, None when there is none."""
    if session_path is None:
        return None
    p = path(session_path)
    if not p.exists():
        return None
    data = yaml.safe_load(p.read_text()) or {}
    if not isinstance(data, dict):
        raise PipelineError(f"{p}: not a mapping")
    return data


def _get(t: dict, section: str, key: str):
    value = (t.get(section) or {}).get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise PipelineError(f"{FILE_NAME}: {section}.{key} = {value!r} is not a number") from None


def _fmt(value: float) -> str:
    return f"{value:.6g}"


def tip_tcp_m(t: dict | None) -> np.ndarray | None:
    """plug_tip.from_flange_mm [x, y, z] as the tip in TCP axes, m (None when unset)."""
    if not t:
        return None
    raw = (t.get("plug_tip") or {}).get("from_flange_mm")
    if raw is None:
        return None
    v = np.asarray(raw, float).reshape(-1)
    if v.size != 3 or not np.all(np.isfinite(v)):
        raise PipelineError(f"{FILE_NAME}: plug_tip.from_flange_mm must be [x, y, z] in mm")
    if not 80.0 < v[2] < 200.0 or np.hypot(v[0], v[1]) > 40.0:
        raise PipelineError(f"{FILE_NAME}: plug_tip.from_flange_mm {v.tolist()} is not near the hand "
                            f"(z 80-200 mm from the flange, at most 40 mm off its axis)")
    return np.array([v[0], v[1], v[2] - TCP_FROM_FLANGE_MM]) * 1e-3


def lean_args(t: dict | None) -> list[str]:
    """plug_tip.lean_deg [x, y]: the plug's lean in the hand (tips/face_plane_*.yaml) for peg_search."""
    raw = ((t or {}).get("plug_tip") or {}).get("lean_deg")
    if raw is None:
        return []
    v = np.asarray(raw, float).reshape(-1)
    if v.size != 2 or not np.all(np.isfinite(v)) or np.abs(v).max() > 6.0:
        raise PipelineError(f"{FILE_NAME}: plug_tip.lean_deg must be [x, y], at most 6 deg")
    return ["--peg-lean-deg", *(_fmt(x) for x in v)]


# flat_search (`pipeline find`): key -> (name, scale, lowest, highest) in the file's unit
FLAT = {
    "press_force_N": ("press_n", 1.0, 1.0, 8.0),
    "damping": ("damping", 1.0, 0.5, 1.5),
    "speed_mm_s": ("speed_m_s", 1e-3, 0.5, 4.0),
    "start_before_axis_mm": ("start_m", 1e-3, 3.5, 6.3),
    "end_past_axis_mm": ("end_m", 1e-3, 0.5, 3.0),
    "line_spacing_mm": ("spacing_m", 1e-3, 0.2, 1.0),
    "drop_mm": ("depth_m", 1e-3, 0.1, 1.0),
    "max_depth_mm": ("max_depth_m", 1e-3, 0.5, 2.5),
    "landing_tolerance_mm": ("land_tol_m", 1e-3, 0.1, 0.4),
    "touch_height_mm": ("touch_height_m", 1e-3, 8.0, 20.0),
    "search_height_mm": ("search_height_m", 1e-3, 3.0, 8.0),
    "contact_above_camera_mm": ("accept_above_m", 1e-3, 2.0, 8.0),
    "max_misfit_mm": ("max_misfit_m", 1e-3, 0.03, 0.3),
    "max_tilt_deg": ("max_tilt_deg", 1.0, 0.5, 4.0),
    "limit_side_N": ("limit_side_n", 1.0, 1.0, 10.0),
    "limit_down_N": ("limit_down_n", 1.0, 5.0, 20.0),
}


def flat_search(t: dict) -> dict:
    """flat_search as find.py's values (SI units), every key required and within its bounds."""
    out = {}
    for key, (name, scale, low, high) in FLAT.items():
        value = _get(t, "flat_search", key)
        if value is None or not low <= value <= high:
            raise PipelineError(f"{FILE_NAME}: flat_search.{key} = {value} must be within {low:g}..{high:g}")
        out[name] = round(value * scale, 9)
    section = t["flat_search"]
    lines, k = section.get("lines"), section.get("stiffness")
    if not isinstance(lines, int) or not 1 <= lines <= 11:
        raise PipelineError(f"{FILE_NAME}: flat_search.lines must be a whole number, 1..11")
    if not isinstance(k, list) or len(k) != 6 or not all(isinstance(v, (int, float)) and v > 0 for v in k):
        raise PipelineError(f"{FILE_NAME}: flat_search.stiffness must be 6 positive numbers")
    if out["max_depth_m"] <= out["depth_m"] or out["accept_above_m"] > out["touch_height_m"] - 0.004:
        raise PipelineError(f"{FILE_NAME}: flat_search: max_depth_mm above drop_mm, contact_above_camera_mm "
                            "at least 4 mm below touch_height_mm")
    return {**out, "lines": lines, "stiffness": [float(v) for v in k]}


def options(t: dict) -> tuple[list[str], list[str]]:
    """(tilt-slide options, peck options) from the file's set values."""
    tilt, peck = [], []
    for table, out in ((TILT_SLIDE, tilt), (PECK, peck), (SINGLES, tilt)):
        for (section, key), (opt, scale) in table.items():
            value = _get(t, section, key)
            if value is not None:
                out += [opt, str(int(value)) if opt == "--step-max" else _fmt(value * scale)]
    for opt, keys in PAIRS.items():
        values = [_get(t, *k) for k in keys]
        if all(v is not None for v in values):
            tilt += [opt, *(_fmt(v) for v in values)]
        elif any(v is not None for v in values):
            raise PipelineError(f"{FILE_NAME}: {opt}: set both {keys[0][1]} and {keys[1][1]}")
    k = (t.get("press") or {}).get("stiffness")
    if k is not None:
        try:
            k = [float(v) for v in k]
        except (TypeError, ValueError):
            k = []
        if len(k) != 6 or min(k) <= 0.0:
            raise PipelineError(f"{FILE_NAME}: press.stiffness must be 6 positive numbers [x, y, z, rx, ry, rz]")
        tilt += ["--hold-stiffness", *(_fmt(v) for v in k)]
    lead = _get(t, "search", "lift_when_target_ahead_mm")
    if lead is not None:
        # The preload (the target's lead at the line start) must stay under the cap: half of it, at most 1 mm.
        tilt += ["--preload", _fmt(min(1.0, 0.5 * lead) * 1e-3)]
    return tilt, peck


def apply(s: dict, t: dict | None) -> tuple[dict, list[str]]:
    """The insert settings with the file's values; and the lines to print."""
    if not t:
        return s, []
    tilt, peck = options(t)
    out = dict(s)
    if tilt:
        out["tilt_slide_args"] = [*map(str, s.get("tilt_slide_args") or []), *tilt]
    if peck:
        out["peck_options"] = [*map(str, s.get("peck_options") or []), *peck]
    width = _get(t, "release", "open_to_mm")
    if width is not None:
        # The hand opens to this after an insert (release_width_mm; the margin over the grasp width as large).
        out["release_width_mm"] = width
        out["release_margin_mm"] = width
    keep = _get(t, "release", "release_plug")
    if keep is not None:
        # False: after an insert the hand stays closed and the robot stays where it is (no open, no lift).
        out["release_hand"] = bool(keep)
    deg = _get(t, "search", "tilt_deg")
    if deg is not None:
        opts = [str(v) for v in s.get("peg_search_options") or []]
        if "--tilt-deg" in opts:
            opts[opts.index("--tilt-deg") + 1] = _fmt(deg)
        else:
            opts += ["--tilt-deg", _fmt(deg)]
        out["peg_search_options"] = opts
    lines = []
    if tilt:
        lines.append(f"{FILE_NAME}: tilt-slide {' '.join(tilt)}")
    if peck:
        lines.append(f"{FILE_NAME}: touches {' '.join(peck)}")
    if width is not None:
        lines.append(f"{FILE_NAME}: release, the hand opens to {width:g} mm")
    if keep is not None and not keep:
        lines.append(f"{FILE_NAME}: after an insert the hand stays closed (the plug is NOT let go, no lift)")
    return out, lines
