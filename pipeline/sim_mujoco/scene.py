#!/usr/bin/env python3
"""The DC-jack demo scene for MuJoCo (2026-12-17): the Panda (mujoco_menagerie, torque-controlled), the DC plug held
in the hand by a compliant grasp, and the switch's back panel with the jack, placed where the robot found it.

  .venv/bin/python -I scene.py out.xml [params.json]

Geometry (mm), the jack's frame J: origin on the hole's axis at the panel's top, x along the slide (the panel's +x),
z up (the panel's normal). Sizes from controller/dc_jack_test.cpp's Jack (CAD) and grasps_dc.yaml (caliper):
  - panel top z = 0, 1 mm thick; its opening around the housing x [-4.6, 4.6], y [-6.49, 5.01], 2 mm deep to a floor;
  - housing x [-4.3, 4.3], y [-6.3, 4.3], top at housing_h; the barrel 6.492 mm wide (r 3.246), 10.5 mm deep;
  - centre pin r 1.0 with a dome, its top flush with the housing's;
  - contact spring 4.7 mm down (a ring that gives way above spring_n);
  - plug: sleeve r 2.71 (5.42) around a bore r 1.095 (2.19), 9.32 long; body r 4.5 behind it, to 34.5 mm.
The plug hangs from the hand at the tip (peg_axis_x/y, peg_tip_z in the hand frame, as peg_search's flangeToTip)
through 3 slide + 3 hinge joints with springs: the plug's play in the V-block fingers.
Every value can be overridden by params.json (keys of DEFAULTS).
"""
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANDA = HERE / "models" / "menagerie_panda" / "panda.xml"

DEFAULTS = {
    # Where the jack is (base frame, m): the 18:47 insert's seated tip, and the plane its touches fitted.
    "hole_xy": [0.4670057894, -0.05841941999],
    "plane_point": [0.468571, -0.055160, 0.087598],
    "plane_slope": [0.010051, -0.001666],
    "slide_dir_deg": -91.863,
    "housing_h": 0.0006,
    # m: the housing's edges are not sharp (robot 2026-12-16: the plug crept up the edge with a growing push). A ramp
    # from the panel up to the housing's top over this width outside each edge (0: a sharp step).
    "edge_ramp_w": 0.0,
    # m: the housing's outer top edges rounded with this radius (capsules; 2026-12-17: box-on-box edge contacts gave
    # sideways normals there, a wall the robot never met: it slid onto the housing after one step-over). 0: sharp.
    "edge_round_r": 0.0003,
    "jack_yaw_deg": 0.0,  # the jack's x off the slide (vision's yaw error)
    # Contact.
    "mu": 0.3,  # robot 2026-12-16 18:47: ~1.5 N along the slide at ~5 N down
    "solref": [0.002, 1.0],
    "solimp": [0.95, 0.99, 0.0005],
    "spring_n": 8.0,  # the contact spring's preload
    # The arm: the residual Coulomb (frictionloss, Nm) and viscous (damping, Nm s/rad) friction per joint the robot's
    # joint torque loop leaves (robot 2026-12-16: the measured wrench is the commanded one within ~0.5 N, so its
    # torque sensors' loop compensates most of it), the rotor inertia.
    "joint_frictionloss": [0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05],
    "joint_damping": [0.05, 0.05, 0.05, 0.05, 0.02, 0.02, 0.02],
    "armature": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
    # The grasp: the tip in the hand frame (m; the controller's --peg-axis-x/y --peg-tip-z: the true plug may differ).
    # The V-block holds the plug's body grip_from_tip behind its face: the plug turns and slides about that point,
    # against springs (N/m along, Nm/rad about the hand axes) and dry friction (N, Nm: it slips beyond them).
    "tip_in_hand": [0.00015, 0.01322, 0.13144],
    "grip_from_tip": 0.022,
    "grasp_k_lin": [20000.0, 20000.0, 20000.0],
    "grasp_k_rot": [1.0, 1.0, 1.0],
    "grasp_fric_lin": 0.0,
    "grasp_fric_rot": 0.0,
    "grasp_d_lin": 20.0,
    "grasp_d_rot": 0.005,
    # The switch's mount (taped in a printed holder): roll and pitch springs about its foot (Nm/rad), 0: rigid.
    "mount_k_rot": 0.0,
    "mount_height": 0.1,  # m, the panel above the holder's foot
    "timestep": 0.0005,
    "n_ring": 32,
}

PLUG_R_OUT, PLUG_R_IN, SLEEVE_LEN = 0.00271, 0.001095, 0.00932
BODY_R, PLUG_LEN = 0.0045, 0.0345
BORE_R, BORE_DEPTH, PIN_R, SPRING_DEPTH = 0.003246, 0.0105, 0.001, 0.0047
HX0, HX1, HY0, HY1 = -0.0043, 0.0043, -0.0063, 0.0043
OX0, OX1, OY0, OY1 = -0.0046, 0.0046, -0.00649, 0.00501
GAP = 0.002
PANEL = (-0.0731, 0.0269, -0.012992, 0.012208)  # the panel's x0 x1 y0 y1 about the jack (100 x 25.2 mm)


def fmt(*v):
    return " ".join(f"{x:.9g}" for x in v)


def box(parent, name, x0, x1, y0, y1, z0, z1, cls, rgba=None):
    """An axis-aligned box from its extents in the parent's frame."""
    g = ET.SubElement(parent, "geom", name=name, type="box", **{"class": cls},
                      pos=fmt((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
                      size=fmt((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2))
    if rgba:
        g.set("rgba", rgba)
    return g


def ring(parent, name, r0, r1, z0, z1, n, cls, rgba=None):
    """A tube r0..r1 (z0..z1) of n boxes; each spans its sector's chord so the inner face is a polygon inscribed... out
    to r1 (overlaps between neighbours are harmless: one body)."""
    half = math.pi / n
    w = r1 * math.tan(half) * 1.05  # half tangential width at the outer radius, with a little overlap
    t = (r1 - r0) / 2
    rc = r0 / math.cos(half) * 0 + (r0 + r1) / 2  # the box centre's radius: inner face at r0
    for k in range(n):
        a = 2 * math.pi * k / n
        g = ET.SubElement(parent, "geom", name=f"{name}{k}", type="box", **{"class": cls},
                          pos=fmt(rc * math.cos(a), rc * math.sin(a), (z0 + z1) / 2),
                          euler=fmt(0, 0, a), size=fmt(t, w, (z1 - z0) / 2))
        if rgba:
            g.set("rgba", rgba)


def build(p: dict) -> ET.ElementTree:
    tree = ET.parse(PANDA)
    root = tree.getroot()
    root.set("model", "panda_dc_jack")
    comp = root.find("compiler")
    comp.set("meshdir", str((PANDA.parent / "assets").resolve()))
    opt = root.find("option")
    opt.set("timestep", fmt(p["timestep"]))
    opt.set("integrator", "implicitfast")
    opt.set("cone", "elliptic")
    opt.set("impratio", "1")
    ET.SubElement(root, "size", memory="64M")
    # Collision classes: the plug (contype 1) touches the switch (conaffinity 1, contype 2) only.
    default = root.find("default")
    d_plug = ET.SubElement(default, "default", **{"class": "plug"})
    ET.SubElement(d_plug, "geom", contype="1", conaffinity="2", condim="3", friction=fmt(p["mu"], 0.005, 0.0001),
                  solref=fmt(*p["solref"]), solimp=fmt(*p["solimp"]), margin="0", density="1100",
                  rgba="0.15 0.15 0.15 1", group="1")
    d_sw = ET.SubElement(default, "default", **{"class": "switch"})
    ET.SubElement(d_sw, "geom", contype="2", conaffinity="1", condim="3", friction=fmt(p["mu"], 0.005, 0.0001),
                  solref=fmt(*p["solref"]), solimp=fmt(*p["solimp"]), margin="0", rgba="0.62 0.63 0.65 1", group="1")

    # The arm: no collisions (only the plug touches anything), gravity compensated like the robot's own,
    # per-joint friction, torque motors (libfranka's torque limits).
    for g in root.iter("geom"):
        if g.get("class") in ("collision",) or (g.get("class") or "").startswith("fingertip"):
            g.set("contype", "0")
            g.set("conaffinity", "0")
    for b in root.iter("body"):
        if b.get("name") not in (None, "link0"):
            b.set("gravcomp", "1")
    for i in range(7):
        j = next(j for j in root.iter("joint") if j.get("name") == f"joint{i + 1}")
        j.set("frictionloss", fmt(p["joint_frictionloss"][i]))
        j.set("damping", fmt(p["joint_damping"][i]))
        j.set("armature", fmt(p["armature"][i]))
    # The menagerie fingers out (the demo's v3 V-block fingers are not modelled: no contact), their tendon,
    # equality and position actuators with them.
    hand = next(b for b in root.iter("body") if b.get("name") == "hand")
    for b in list(hand):
        if b.tag == "body" and b.get("name") in ("left_finger", "right_finger"):
            hand.remove(b)
    for tag in ("tendon", "equality", "actuator", "keyframe", "contact"):
        for e in root.findall(tag):
            root.remove(e)
    act = ET.SubElement(root, "actuator")
    for i in range(7):
        lim = 87 if i < 4 else 12
        ET.SubElement(act, "motor", name=f"tau{i + 1}", joint=f"joint{i + 1}", ctrlrange=fmt(-lim, lim),
                      ctrllimited="true")
    # V-block fingers (visual only): two blocks either side of the plug's grip.
    tip = p["tip_in_hand"]
    for s in (-1, 1):
        ET.SubElement(hand, "geom", type="box", contype="0", conaffinity="0", group="2", rgba="0.3 0.3 0.32 1",
                      pos=fmt(tip[0] + s * 0.009, tip[1], tip[2] - 0.034), size=fmt(0.004, 0.01, 0.012), mass="0")
    # The tip site (the controller's TCP as the true plug's tip) and the plug on its grasp joints.
    ET.SubElement(hand, "site", name="hand_tip", pos=fmt(*tip), size="0.0005", rgba="1 0 0 1", group="3")
    g = p["grip_from_tip"]
    mount = ET.SubElement(hand, "body", name="plug", pos=fmt(tip[0], tip[1], tip[2] - g), gravcomp="1")
    for k, axis in enumerate(("1 0 0", "0 1 0", "0 0 1")):
        ET.SubElement(mount, "joint", name=f"grasp_t{k}", type="slide", axis=axis, stiffness=fmt(p["grasp_k_lin"][k]),
                      damping=fmt(p["grasp_d_lin"]), frictionloss=fmt(p["grasp_fric_lin"]), range="-0.003 0.003",
                      limited="true")
    for k, axis in enumerate(("1 0 0", "0 1 0", "0 0 1")):
        ET.SubElement(mount, "joint", name=f"grasp_r{k}", type="hinge", axis=axis, stiffness=fmt(p["grasp_k_rot"][k]),
                      damping=fmt(p["grasp_d_rot"]), frictionloss=fmt(p["grasp_fric_rot"]), range="-0.3 0.3",
                      limited="true")
    ET.SubElement(mount, "inertial", pos=fmt(0, 0, g - 0.015), mass="0.006", diaginertia="4e-7 4e-7 6e-8")
    # The plug's axis is the hand's z; the tip (the sleeve's face) at z = g in the body, the plug behind it.
    ring(mount, "sleeve", PLUG_R_IN, PLUG_R_OUT, g - SLEEVE_LEN, g, p["n_ring"], "plug")
    ET.SubElement(mount, "geom", name="plug_body", type="cylinder", **{"class": "plug"},
                  pos=fmt(0, 0, g - (SLEEVE_LEN + PLUG_LEN) / 2), size=fmt(BODY_R, (PLUG_LEN - SLEEVE_LEN) / 2))
    ET.SubElement(mount, "site", name="plug_tip", pos=fmt(0, 0, g), size="0.0004", rgba="0 1 0 1", group="3")

    # The switch: the jack's frame J in the base, from the plane (its normal) and the slide direction.
    wb = root.find("worldbody")
    hx, hy = p["hole_xy"]
    sx, sy = p["plane_slope"]
    px, py, pz = p["plane_point"]
    hz = pz + sx * (hx - px) + sy * (hy - py)
    n = [-sx, -sy, 1.0]
    nn = math.sqrt(sum(v * v for v in n))
    n = [v / nn for v in n]
    a = math.radians(p["slide_dir_deg"] + p["jack_yaw_deg"])
    d = [math.cos(a), math.sin(a), 0.0]
    dn = sum(d[i] * n[i] for i in range(3))
    x = [d[i] - dn * n[i] for i in range(3)]
    xn = math.sqrt(sum(v * v for v in x))
    x = [v / xn for v in x]
    y = [n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0]]
    foot = [hx - p["mount_height"] * n[0], hy - p["mount_height"] * n[1], hz - p["mount_height"] * n[2]]
    holder = ET.SubElement(wb, "body", name="switch_mount", pos=fmt(*foot), xyaxes=fmt(*x, *y))
    sw = holder
    if p["mount_k_rot"] > 0:
        for k, axis in enumerate(("1 0 0", "0 1 0")):
            ET.SubElement(holder, "joint", name=f"mount_r{k}", type="hinge", axis=axis,
                          stiffness=fmt(p["mount_k_rot"]), damping=fmt(0.05 * p["mount_k_rot"]),
                          range="-0.2 0.2", limited="true")
        ET.SubElement(holder, "inertial", pos=fmt(0, 0, 0.05), mass="0.5", diaginertia="0.002 0.002 0.001")
    jack = ET.SubElement(sw, "body", name="jack", pos=fmt(0, 0, p["mount_height"]))
    ET.SubElement(jack, "site", name="jack_axis", pos="0 0 0", size="0.0005", rgba="0 0 1 1", group="3")
    h = p["housing_h"]
    x0, x1, y0, y1 = PANEL
    T = 0.001
    # The panel around the opening.
    box(jack, "panel_w", x0, OX0, y0, y1, -T, 0, "switch")
    box(jack, "panel_e", OX1, x1, y0, y1, -T, 0, "switch")
    box(jack, "panel_s", OX0, OX1, y0, OY0, -T, 0, "switch")
    box(jack, "panel_n", OX0, OX1, OY1, y1, -T, 0, "switch")
    # The gap's floor between the opening and the housing only (until 2026-12-17 one box under the whole opening: it
    # closed the bore 2 mm down, the plug could not go deeper than ~2.6 mm).
    gf = "0.2 0.2 0.2 1"
    box(jack, "gap_floor_w", OX0, HX0, OY0, OY1, -GAP - T, -GAP, "switch", gf)
    box(jack, "gap_floor_e", HX1, OX1, OY0, OY1, -GAP - T, -GAP, "switch", gf)
    box(jack, "gap_floor_n", HX0, HX1, HY1, OY1, -GAP - T, -GAP, "switch", gf)
    box(jack, "gap_floor_s", HX0, HX1, OY0, HY0, -GAP - T, -GAP, "switch", gf)
    # The housing: the barrel's wall ring, the corners and the -y block, down to the bore's bottom.
    zb = h - BORE_DEPTH
    rw = "0.12 0.12 0.13 1"
    # The outline inset by the edge radius rr on top; a skirt below the rounding and capsules along the edges.
    rr = min(p["edge_round_r"], h * 0.95)
    # The bore's wall: a ring of boxes (a smooth polygon) out to 4.0 mm; the block around it from 0.2 mm strips in y,
    # each from the inset outline in to 0.4 mm inside the ring's outer radius at its y nearest the axis (the strips'
    # staircase hidden inside the ring; until 2026-12-17 corners and a -y block left notches beside the ring).
    r_ring = min(0.004, HX1 - rr)
    ring(jack, "barrel", BORE_R, r_ring, zb, h, p["n_ring"] + 8, "switch", rw)
    r_in = r_ring - 0.0004
    ys = HY0 + rr
    k = 0
    while ys < HY1 - rr - 1e-9:
        ye = min(ys + 0.0002, HY1 - rr)
        ymin = min(abs(ys), abs(ye)) if ys * ye > 0 else 0.0
        if ymin >= r_in:
            box(jack, f"block{k}", HX0 + rr, HX1 - rr, ys, ye, zb, h, "switch", rw)
        else:
            xc = math.sqrt(r_in * r_in - ymin * ymin)  # the strip reaches the 3.6 mm circle at its nearest y
            box(jack, f"block{k}w", HX0 + rr, -xc, ys, ye, zb, h, "switch", rw)
            box(jack, f"block{k}e", xc, HX1 - rr, ys, ye, zb, h, "switch", rw)
        ys = ye
        k += 1
    if rr > 0:
        box(jack, "skirt_w", HX0, HX0 + rr, HY0, HY1, zb, h - rr, "switch", rw)
        box(jack, "skirt_e", HX1 - rr, HX1, HY0, HY1, zb, h - rr, "switch", rw)
        box(jack, "skirt_n", HX0, HX1, HY1 - rr, HY1, zb, h - rr, "switch", rw)
        box(jack, "skirt_s", HX0, HX1, HY0, HY0 + rr, zb, h - rr, "switch", rw)
        z = h - rr
        for name, a0, a1 in (("edge_w", (HX0 + rr, HY0 + rr), (HX0 + rr, HY1 - rr)),
                             ("edge_e", (HX1 - rr, HY0 + rr), (HX1 - rr, HY1 - rr)),
                             ("edge_n", (HX0 + rr, HY1 - rr), (HX1 - rr, HY1 - rr)),
                             ("edge_s", (HX0 + rr, HY0 + rr), (HX1 - rr, HY0 + rr))):
            ET.SubElement(jack, "geom", name=name, type="capsule", **{"class": "switch"}, rgba=rw, size=fmt(rr),
                          fromto=fmt(a0[0], a0[1], z, a1[0], a1[1], z))
    box(jack, "bore_bottom", -BORE_R, BORE_R, -BORE_R, BORE_R, zb - 0.001, zb, "switch", rw)
    # Ramps up to the housing's top at its -x (approach), +y and -y edges (the panel's opening gap under them).
    w = p["edge_ramp_w"]
    if w > 0:
        ang = math.atan2(h, w)
        L = math.hypot(h, w)
        th = 0.0004  # the ramp's thickness, below its top face
        for name, cx, cy, half_len, yaw in (("ramp_w", HX0 - w / 2, (HY0 + HY1) / 2, (HY1 - HY0) / 2, 0.0),
                                            ("ramp_n", 0.0, HY1 + w / 2, (HX1 - HX0) / 2, 90.0),
                                            ("ramp_s", 0.0, HY0 - w / 2, (HX1 - HX0) / 2, -90.0)):
            # A box whose top face runs from the panel (outside) to the housing's top edge (inside): pitched by ang
            # about the edge's direction, its centre below the slope's middle by half its thickness.
            ux, uy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))  # towards the housing (inwards)
            if name == "ramp_w":
                ux, uy = 1.0, 0.0
            elif name == "ramp_n":
                ux, uy = 0.0, -1.0
            else:
                ux, uy = 0.0, 1.0
            nz = math.cos(ang)
            nh = -math.sin(ang)  # the top face's normal: up and outwards
            pos = (cx - th / 2 * nh * ux, cy - th / 2 * nh * uy, h / 2 - th / 2 * nz)
            # Box frame: x along the slope (inwards and up), y along the edge, z its normal.
            xa = (ux * math.cos(ang), uy * math.cos(ang), math.sin(ang))
            ya = (-uy, ux, 0.0)
            ET.SubElement(jack, "geom", name=name, type="box", **{"class": "switch"}, rgba="0.12 0.12 0.13 1",
                          pos=fmt(*pos), xyaxes=fmt(*xa, *ya), size=fmt(L / 2, half_len, th / 2))
    # The centre pin: a capsule whose dome's top is flush with the housing's top.
    ET.SubElement(jack, "geom", name="pin", type="capsule", **{"class": "switch"}, rgba="0.8 0.7 0.3 1",
                  size=fmt(PIN_R), fromto=fmt(0, 0, zb, 0, 0, h - PIN_R))
    # The sleeve's contact spring: a ring between the pin and the barrel 4.7 mm down, held up at its limit with
    # spring_n of preload (stiffness 2000 N/m: the plug pushes it down once over the preload).
    k = 2000.0
    spring = ET.SubElement(jack, "body", name="contact_spring", pos=fmt(0, 0, h - SPRING_DEPTH))
    ET.SubElement(spring, "joint", name="spring", type="slide", axis="0 0 1", stiffness=fmt(k),
                  springref=fmt(p["spring_n"] / k), damping="5", range=fmt(-(BORE_DEPTH - SPRING_DEPTH - 0.0005), 0),
                  limited="true")
    ET.SubElement(spring, "inertial", pos="0 0 0", mass="0.001", diaginertia="1e-8 1e-8 1e-8")
    ring(spring, "spring_ring", 0.0013, BORE_R - 0.0001, -0.0005, 0.0, 16, "switch", "0.7 0.5 0.2 1")
    # Light and floor (rendering).
    ET.SubElement(wb, "light", pos="0.5 0 1.5", dir="0 0 -1", directional="true")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="1 1 0.01", pos="0 0 -0.001", rgba="0.9 0.9 0.9 1",
                  contype="0", conaffinity="0")
    return tree


def main():
    out = Path(sys.argv[1])
    p = dict(DEFAULTS)
    if len(sys.argv) > 2:
        p.update(json.loads(Path(sys.argv[2]).read_text()))
    unknown = set(p) - set(DEFAULTS)
    if unknown:
        sys.exit(f"unknown scene parameters: {sorted(unknown)}")
    tree = build(p)
    ET.indent(tree)
    tree.write(out)
    print(f"{out}: scene written")


if __name__ == "__main__":
    main()
