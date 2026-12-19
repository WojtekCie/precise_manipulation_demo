# Method

## 1. Locating the switch

The camera is an Azure Kinect on the robot's wrist, with a 3840 × 2160 colour image. The switch stands on its front face, its back
panel with the DC jack facing up.

- **First look.** One photo from a fixed pose. The depth image gives the table and the objects standing at least 70 mm above it. Around
  those, a search over position, height and yaw matches the panel's outline to the image edges.
- **Edge fit.** The pose is refined to all six degrees of freedom on the image gradient. The model holds the panel's outline, the jack's
  opening, the lock slot and two switch windows, all read from CAD ([`switch_panel.json`](../pose-refinement/boardpose/switch_panel.json)).
- **Which way round?** The outline looks the same after half a turn. The openings do not, so they decide. If they are not visible, the
  program stops instead of guessing.
- **More views.** The arm moves to up to 8 planned views, 0.40–0.62 m away and tilted up to 35°. Each gets its own fit. The worst photo is
  dropped until every remaining one has the panel's corners within 2.5 mm of the mean.

The panel and the walls of the case have the same colour, so the top edge can be hard to see. The model therefore also
contains the lower outline of the case, 100 mm further down, and uses whichever edge the camera sees on each side.

## 2. Calibration

| what | how | result |
|---|---|---|
| Plug tip in the hand | pivoting on a fixed cone, 7 poses | 0.68 mm RMS (1.34 mm without joint offsets) |
| Plug's lean in the fingers | its face laid on a flat surface, 3 poses | 1.04° and 2.26°, ±0.65° |
| Joint offsets J2–J6 | photos of an AprilGrid and touches of its points, base system | 2.4 to 8.3 mrad |
| Camera lens | AprilGrid, 38 photos, base system | 0.78 px RMS |
| Camera on the wrist | leave-one-out on the ManipulationNet board, base system | 0.89 mm median, 2.86 mm worst |

The hand stays closed for the whole experiment, so the plug keeps its place in the fingers.

## 3. Touching the square

The jack sits in a black plastic housing, about 0.5–0.75 mm above the metal panel. Four touches near its corners (2 mm/s, contact at
2.5 N) give its height and tilt. They must lie within 0.1 mm of one plane: a corner that missed the plastic and hit the metal shows up as a
larger misfit, and the attempt stops.

## 4. Searching for the hole

The plug is held parallel to the square, lands on its wide edge and slides across the jack. The controller is a Cartesian impedance law at
the plug's tip, running at 1 kHz through libfranka:

$$F = K\,(x_d - x) - D\,\dot{x} + F_{press}, \qquad D = 2\,\zeta\sqrt{K\,\Lambda}$$

where $\Lambda$ is the arm's inertia seen at the tip.

| | search | press |
|---|---|---|
| stiffness x, y / z | 3000 / 2000 N/m | 300 / 3000 N/m |
| stiffness tilt / turn | 200 / 30 Nm/rad | 15 / 5 Nm/rad |
| damping ratio ζ | 1 | 1 |
| push | 6 N, plus about 2 N from the spring | 18 N |
| force limit side / down | 5 / 15 N | off / 22 N |

The hole is found when the plug drops 0.2 mm below the touched plane. A line that misses is followed by the next one, 0.5 mm to
the side, up to 9 lines that cover ±2 mm.

## 5. Pressing in

The plug is lifted 4 mm, goes straight down over the found spot and is pressed with 18 N. The sideways and rotational stiffness drop by about
ten times, so the plug can align itself. It counts as inserted when it reaches the target depth, or stops moving deeper than 5.6 mm
below the square.

## Safety

- A force guard stops the motion and lifts the plug when a limit is exceeded for 30 ms.
- **There is no side-force limit during the press**, only the 22 N downward one. The low side stiffness keeps the force down;
  12.7–14.6 N was measured in the successful presses.
- Touches that do not fit a plane, or a tilt above 4°, end the attempt.
- The search can never go deeper than 1.5 mm; only the separate press step can.
- `--dry-run` checks every option without connecting to the robot.

## Where it is in the code

| step | file |
|---|---|
| first look, views, solving | [`eye_in_hand.py`](../pipeline/board_pipeline/eye_in_hand.py), [`rimfit.py`](../pipeline/board_pipeline/rimfit.py), [`seed_board.py`](../pose-refinement/boardpose/seed_board.py) |
| touches, search and press, planning | [`find.py`](../pipeline/board_pipeline/find.py) |
| controller | [`peg_search.cpp`](../pipeline/robot_session/controller/peg_search.cpp), [`tilt_slide.h`](../pipeline/robot_session/controller/tilt_slide.h) |
| values | [`tuning_dc.yaml`](../pipeline/config/tuning_dc.yaml) |
| the experiment | [`paper.py`](../pipeline/board_pipeline/paper.py) |
