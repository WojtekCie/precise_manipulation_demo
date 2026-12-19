#!/usr/bin/env python3
"""Write the DC-jack demo's tilt search geometry (the `dc_jack` entry) into config/tilt_leads.yaml (2026-12-11).

The other entries come from rl_manip's simulation (tools/extract_tilt_leads.py); the switch's jack is not in it, so its
entry is derived here from the CAD (not in this repository) and the geometric plant of
robot_session/controller/dc_jack_test.cpp, in the table's conventions (hole frame of holes_switch.yaml, slide along d):

  free_m        the plug axis' free disc in the barrel: 3.246 mm barrel - 2.75 mm plug (5.5 mm sleeve) = 0.496 mm
  near_m        4.6 mm: the back panel's opening the jack's housing stands in (its edge 4.6 mm before the axis, the
                housing's side 4.3 mm): the run-up (error + near + 3 mm) starts the lead on the flat panel before it
  far_m         3.25 mm: the barrel
  band_m, along_m, dip_region_m
                `dc_jack_test --table`: where the lead of the 4 deg plug dips 0.1 mm below the housing top: on the
                centre line from 0.95 mm before the axis to the pin's dome (0.44 mm before it), lines up to 0.4 mm off
                the axis; past the pin (after the step-over onto it) from 1.47 mm to the far wall, lines up to 0.95 mm
                off; the polygon is their hull (the dome between them: the lead dips there once over it)
  eff_band_m    the offsets whose line runs at least 1 mm inside the region: 0.80 mm
  line_spacing  0.64 mm, from the insertion's capture, not the dip band (the plant: one line inserts up to 0.8 mm
                across the axis, the pin's dome centring the plug; the real capture taken as the barrel's play,
                +-0.45 mm, x 0.7)
  error_m       2 mm, the pipeline's insert.error_m (sized_lead then leaves the run-up and slide length as here)

Run from anywhere: python3 pipeline/tools/dc_jack_leads.py [--check]. It replaces an existing dc_jack entry, leaves the
rest of the file as it is, and checks the result loads.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import yaml

TABLE = Path(__file__).resolve().parents[1] / "config" / "tilt_leads.yaml"
NAME = "dc_jack"
NOTE = "# dc_jack: the DC-jack demo's switch (pipeline/tools/dc_jack_leads.py, from the CAD and dc_jack_test), not simulated.\n"

FREE_R = 0.003246 - 0.00275
ERROR = 0.002
NEAR, FAR = 0.0046, 0.00325
SPACING = 0.00064
# The dip region's outline (along, across), m: dc_jack_test --table, the upper half; mirrored across.
UPPER = [(-0.00095, 0.0), (-0.00085, 0.00010), (-0.00073, 0.00020), (-0.00060, 0.00030), (-0.00046, 0.00040),
         (0.00147, 0.00095), (0.00188, 0.00095), (0.00237, 0.00085), (0.00278, 0.00070), (0.00305, 0.00050),
         (0.00322, 0.00030), (0.00327, 0.0)]


def lines_for(error: float, spacing: float) -> int:
    return 1 + 2 * max(0, math.ceil((error - 0.5 * spacing) / spacing - 1e-9))


def entry_text() -> str:
    free = [(FREE_R * math.cos(2 * math.pi * k / 48), FREE_R * math.sin(2 * math.pi * k / 48)) for k in range(48)]
    region = UPPER + [(a, -c) for a, c in reversed(UPPER[1:-1])]
    run_up = ERROR + NEAR + 0.003
    slide = run_up + ERROR + FAR + 0.003
    pts = lambda ps: "[" + ", ".join(f"[{a:.6f}, {b:.6f}]" for a, b in ps) + "]"
    lead = (f"{{lead: flat0, kind: flat, group: 0, d_deg: 0.00, peg_radius_m: 0.00275, lead_across_m: 0.00000, "
            f"near_m: {NEAR:.5f}, far_m: {FAR:.5f}, band_m: [-0.00095, 0.00095], along_m: [-0.00095, 0.00327], "
            f"eff_band_m: [-0.00080, 0.00080], lead_run_up_m: {run_up:.5f}, slide_length_m: {slide:.5f}, "
            f"line_spacing_m: {SPACING:.5f}, line_spacing_sim_m: {SPACING:.5f}, lines: {lines_for(ERROR, SPACING)}, "
            f"spiral_pitch_m: {SPACING:.5f}, spiral_radius_m: {run_up:.5f}, dip_region_m: {pts(region)}}}")
    return (f"  {NAME}:\n    pattern: lines\n    error_m: {ERROR:.4f}\n    free_m: {pts(free)}\n    leads:\n"
            f"      - {lead}\n")


def write(text: str) -> str:
    lines = text.splitlines(keepends=True)
    start = next((i for i, l in enumerate(lines) if l == f"  {NAME}:\n"), None)
    if start is not None:
        end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("  ") and not lines[i].startswith("   ")
                    and lines[i].strip().endswith(":")), len(lines))
        lines[start:end] = [entry_text()]
    else:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines.append(entry_text())
    out = "".join(lines)
    if NOTE not in out:
        head = out.index("holes:\n")
        out = out[:head] + NOTE + out[head:]
    return out


def check(text: str) -> None:
    table = yaml.safe_load(text)["holes"]
    entry = table[NAME]
    lead = entry["leads"][0]
    assert entry["pattern"] == "lines" and abs(entry["error_m"] - ERROR) < 1e-9
    assert len(entry["free_m"]) == 48 and all(abs(math.hypot(*p) - FREE_R) < 2e-6 for p in entry["free_m"])
    for key in ("near_m", "far_m", "band_m", "along_m", "eff_band_m", "lead_run_up_m", "slide_length_m",
                "line_spacing_m", "lines", "dip_region_m", "spiral_pitch_m", "spiral_radius_m"):
        assert key in lead, key
    assert lead["lines"] == 7 and abs(lead["lead_run_up_m"] - 0.0096) < 1e-9
    others = {k for k in table if k != NAME}
    assert others, "the simulation's entries are gone"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="only check the file's entry is this tool's")
    args = parser.parse_args()
    text = TABLE.read_text()
    if args.check:
        ok = write(text) == text
        print(f"{TABLE}: {NAME} " + ("up to date" if ok else "differs from tools/dc_jack_leads.py (run it)"))
        return 0 if ok else 1
    out = write(text)
    check(out)
    TABLE.write_text(out)
    print(f"{TABLE}: {NAME} written ({lines_for(ERROR, SPACING)} lines {SPACING * 1e3:.2f} mm apart, run-up "
          f"{(ERROR + NEAR + 0.003) * 1e3:.1f} mm)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
