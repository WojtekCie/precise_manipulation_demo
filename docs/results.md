# Results

Runs of 18 December 2026. The tables are in [`results/`](../results); `python3 results/plot_results.py` draws the figures.

## Seven placements

The switch was moved and fixed by hand before each placement. Positions are in the robot's base frame, in mm. The camera error
is the jack's position from the camera minus the position found by guiding the plug into the jack by hand.

| # | x | y | yaw | photos used | camera error | square's tilt | hole |
|--:|--:|--:|--:|:--:|--:|--:|---|
| 1 | 469.2 | −32.2 | −91.8° | 4 of 9 | 2.53 mm | 2.1° | found |
| 2 | 472.9 | −68.4 | −66.4° | 2 of 7 | 3.37 mm | 0.9° | **not found** |
| 3 | 473.1 | −69.7 | −66.6° | 3 of 9 | 2.71 mm | 1.8° | found |
| 4 | 536.8 | 14.2 | −85.6° | 3 of 9 | 2.22 mm | 1.5° | found |
| 5 | 557.9 | −115.4 | −108.2° | 2 of 6 | 2.02 mm | 1.9° | found |
| 6 | 591.3 | −43.8 | −82.7° | 2 of 8 | 3.00 mm | 2.3° | found |
| 7 | 543.4 | −50.6 | −91.7° | 3 of 8 | 2.34 mm | 1.8° | found, then plugged in |

- **Hole found in 6 of 7 placements**, each time in the first attempt and on the first search line.
- **Spread of the placements:** 122 mm in x, 130 mm in y, 42° in yaw.
- **Camera error in the plane:** 2.60 mm on average, 2.63 mm RMS, 3.37 mm at most. Most of it is a constant offset: after
  subtracting the mean, 0.77 mm RMS remains.
- **Joint offsets matter:** without the calibrated offsets the camera error would be 4.51 mm RMS.

**Placement 2.** The robot tried three times. In the first two attempts the touches did not fit one plane (0.10 and 0.11 mm), most
likely because one of them missed the black square. In the third the touches were good, but the first line landed 0.304 mm
below the square, just over the 0.30 mm limit, and the program stopped. The camera was 3.1 mm off along the slide, so the line
started much closer to the hole than planned. After this placement the touches and the search
were made more tolerant.

## Six presses

All in placement 7. The first was part of a complete run; the others repeated only the insertion at the same spot. Depth is
measured from the black square, after the push is released.

| time | target | depth | peak force down | result |
|---|--:|--:|--:|---|
| 18:27 | 8.6 mm | 8.28 mm | 17.2 N | inserted |
| 18:36 | 9.6 mm | 9.26 mm | 17.7 N | inserted |
| 18:42 | 9.6 mm | 9.22 mm | 18.2 N | inserted |
| 18:43 | 9.6 mm | 9.29 mm | 18.4 N | inserted |
| 18:45 | 9.6 mm | – | 18.3 N | **jammed at the mouth**, cause unknown |
| 18:46 | 9.6 mm | 9.22 mm | 18.1 N | inserted |

Three more repetitions ended before the push and are not counted: the plug leaned 3.8° with a limit of 2° (it is now levelled
first), the plug started too low, and the stop button was pressed.

## What to keep in mind

- **The method changed during the series**, so 6 of 7 is not the score of one frozen version. From the last attempt of
  placement 2 the touches are 1.5 mm closer to the centre. From placement 3 a badly landed line no longer ends the search, and the
  lines are 0.5 mm apart instead of 0.64 mm. Insertion was enabled for placement 7.
- **Placement 4 was corrected by hand** from "error" to "found". The plug dropped into the hole at the very start of the slide, which the
  program took for a fault. It stood 0.62 mm below the square, and the operator saw it in the hole. The program now
  recognises this case.
- **The hand-guided reference has its own error**: the tool tip (0.68 mm RMS) and the robot's kinematics. It was taken once per
  placement, and in placement 7 after the insertion.
- **The camera's roll is unreliable**: −26° to +13°, while the touches show a total tilt of at most 2.3°. Only x, y and yaw are used.
- **"Inserted" means depth.** The electrical connection was not checked.
- Seven of ten planned placements were completed.

## Simulation

The controller's state machine runs against a geometric model of the jack, with no robot.

| test | result |
|---|---|
| flat search, the version used above: `flat_find_test --mc 40 1` | 39 of 40 random cases good |
| tilted search of `pipeline insert`, the first version: `dc_jack_test --mc 40 1` | 27 of 40 inserted |

The random cases vary the housing height, friction, tilt and camera error. The tilted search is kept for comparison. Its
current settings (6° lean, 0.8 mm target lead) were chosen on the robot and do worse in simulation than the gentler ones
before them (4°, 1.6 mm: 160 of 160).

## Files

| file | contents |
|---|---|
| `trials.csv` | one row per placement: poses, camera error, touches, hole |
| `attempts.csv` | one row per search attempt |
| `photos.csv` | one row per photo, with the reason when it was dropped |
| `insertions.csv` | the six presses; forces are the peaks during the press, from the 1 kHz logs |
| `traces/` | height and force at 50 Hz for placement 7 |
