#!/usr/bin/env python3
"""Figures of the README, from the CSV files in this folder: docs/media/<name>_{light,dark}.svg.

    python3 results/plot_results.py        # needs numpy and matplotlib
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "docs" / "media"
SMALL, TEXT, TITLE = 11.5, 12.5, 13.5          # pt
CLEARANCE_MM = (6.50 - 5.42) / 2         # jack bore minus plug sleeve, per side
PANEL_MM, JACK_MM = (100.0, 25.2), (23.1, 0.392)
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", mute="#666666", grid="#e6e6e6", blue="#257de0", orange="#f47230",
                  wash="#eef4fc", panel="#dfe3e8"),
    "dark": dict(bg="#0d1117", ink="#efefef", mute="#9c9c9c", grid="#262c36", blue="#338ced", orange="#e76624",
                 wash="#14233a", panel="#2b3340"),
}


def rows(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def trace(name):
    r = rows(f"traces/{name}.csv")[1:]
    return {k: np.array([float(x[k]) for x in r]) for k in r[0]}


def axes(ax, c):
    ax.set_facecolor(c["bg"])
    ax.grid(color=c["grid"], lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=c["mute"], length=0, labelsize=SMALL)
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, name, mode, c):
    fig.savefig(OUT / f"{name}_{mode}.svg", facecolor=c["bg"], metadata={"Date": None})
    plt.close(fig)


def camera_error(mode, c):
    """Where the camera put the jack, against the jack touched by hand: the horizontal error, turned by the switch's yaw.
    (The CSV's camera_minus_hand_panel_* are in the fitted panel's axes, so a wrong roll from the camera shortens them.)"""
    fig, ax = plt.subplots(figsize=(5.2, 4.9), layout="constrained", facecolor=c["bg"])
    axes(ax, c)
    ax.add_patch(Circle((0, 0), CLEARANCE_MM, fc=c["orange"], ec="none", alpha=0.9, zorder=3))
    ax.annotate(f"the plug's clearance\nin the jack: ±{CLEARANCE_MM:.2f} mm", (0.35, -0.3), (0.5, -0.82), color=c["ink"], fontsize=TEXT,
                va="center", arrowprops=dict(arrowstyle="-", color=c["mute"], lw=1))
    side = {1: (0, 10, "center"), 2: (11, 2, "left"), 5: (10, -5, "left"), 7: (0, 10, "center"), 6: (-11, -4, "right")}
    for t in rows("trials.csv"):
        dx, dy, a = (float(t[k]) for k in ("camera_minus_hand_x_mm", "camera_minus_hand_y_mm", "switch_yaw_deg"))
        c_a, s_a = np.cos(np.radians(a)), np.sin(np.radians(a))
        x, y = dx * c_a + dy * s_a, dy * c_a - dx * s_a
        n, found = int(t["trial"]), t["result"] == "found"
        ax.plot(x, y, "o" if found else "X", ms=11 if found else 12, color=c["blue"], mec=c["bg"], mew=2, zorder=4)
        dx, dy, ha = side.get(n, (9, 4, "left"))
        ax.annotate(f"{n}" if found else f"{n}, hole not found", (x, y), (dx, dy), textcoords="offset points", color=c["ink"],
                    fontsize=TEXT, ha=ha)
    mean = np.mean([float(t["camera_minus_hand_xy_mm"]) for t in rows("trials.csv")])
    ax.set_title(f"Camera error: {mean:.1f} mm on average", color=c["ink"], fontsize=TITLE, loc="left")
    ax.set(xlim=(-2.9, 2.4), ylim=(-1.2, 3.5), aspect="equal")
    ax.set_xlabel("along the panel [mm]", color=c["mute"], fontsize=SMALL)
    ax.set_ylabel("across the panel [mm]", color=c["mute"], fontsize=SMALL)
    save(fig, "camera_error", mode, c)


def placements(mode, c):
    """The seven switch poses the camera measured, seen from above in the robot's base frame."""
    fig, ax = plt.subplots(figsize=(5.2, 4.9), layout="constrained", facecolor=c["bg"])
    axes(ax, c)
    for t in rows("trials.csv"):
        n, x, y = int(t["trial"]), float(t["switch_x_mm"]), float(t["switch_y_mm"])
        a = np.radians(float(t["switch_yaw_deg"]))
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        half = np.array(PANEL_MM) / 2
        corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * half @ R.T + [x, y]
        jack = R @ np.array(JACK_MM) + [x, y]
        # the plot looks along the robot's reach: base y (its left) to the left, base x up
        ax.add_patch(Polygon(np.c_[-corners[:, 1], corners[:, 0]], closed=True, fc=c["panel"], ec=c["mute"], lw=1, alpha=0.55))
        ax.plot(-jack[1], jack[0], "o" if t["result"] == "found" else "X", ms=9, color=c["blue"], mec=c["bg"], mew=1.5, zorder=4)
        end = R @ np.array([-58.0, 0.0]) + [x, y]
        if n != 3:   # 2 and 3 stood 1.4 mm apart
            ax.text(-end[1], end[0], "2, 3" if n == 2 else str(n), color=c["ink"], fontsize=TEXT, ha="center", va="center")
    ax.set_title("Seven placements, seen from above", color=c["ink"], fontsize=TITLE, loc="left")
    ax.set(aspect="equal", xlim=(-85, 185), ylim=(415, 654))
    ax.set_xlabel("to the robot's right [mm]", color=c["mute"], fontsize=SMALL)
    ax.set_ylabel("away from the robot [mm]", color=c["mute"], fontsize=SMALL)
    save(fig, "placements", mode, c)


def insertion(mode, c):
    """Placement 7, first press: plug height from the black square and the force down, 50 Hz."""
    s, p = trace("placement7_search"), trace("placement7_press_1827")
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 5), layout="constrained", facecolor=c["bg"], sharex="col", sharey="row",
                           height_ratios=(1.25, 1), width_ratios=(1, 1.15))
    for col, (d, phases, title) in enumerate(((s, {16: "slide"}, "1  Search: slide until it drops"),
                                              (p, {18: "press"}, "2  Insert: press with 18 N"))):
        m = d["board_z_mm"] > 1
        t, h = d["t"][m], (d["tip_z_mm"] - d["board_z_mm"])[m]
        ph = d["phase"][m]
        for a in ax[:, col]:
            axes(a, c)
            a.margins(x=0.01)
            for k, name in phases.items():
                q = t[ph == k]
                if len(q):
                    a.axvspan(q[0], q[-1], color=c["wash"], lw=0, zorder=0)
                    if a is ax[0, col]:
                        a.text((q[0] + q[-1]) / 2, 1.0, name, transform=a.get_xaxis_transform(), color=c["mute"],
                               fontsize=SMALL, ha="center", va="bottom")
        ax[0, col].plot(t, h, color=c["blue"], lw=2, solid_capstyle="round")
        ax[0, col].axhline(0, color=c["mute"], lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax[1, col].plot(t, d["down_n"][m], color=c["orange"], lw=2, solid_capstyle="round")
        ax[0, col].set_title(title, color=c["ink"], fontsize=TITLE, loc="left", pad=20)
        ax[1, col].set_xlabel("time [s]", color=c["mute"], fontsize=SMALL)
        if col:
            i = int(np.argmin(h))
            ax[0, 1].annotate(f"{-h[i]:.1f} mm deep", (t[i], h[i]), (-34, 2), textcoords="offset points", color=c["ink"],
                              fontsize=TEXT, ha="right")
    ax[0, 0].text(0.1, 0.25, "black square around the jack", color=c["mute"], fontsize=SMALL)
    ax[0, 0].set_yticks([4, 0, -4, -8])
    ax[0, 0].set_ylabel("plug height [mm]", color=c["mute"], fontsize=SMALL)
    ax[1, 0].set_ylabel("force down [N]", color=c["mute"], fontsize=SMALL)
    save(fig, "insertion_trace", mode, c)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Noto Sans", "DejaVu Sans"],
                         "axes.unicode_minus": False, "svg.hashsalt": "franka", "text.color": "#191919"})
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, colours in THEMES.items():
        camera_error(mode, colours)
        placements(mode, colours)
        insertion(mode, colours)
