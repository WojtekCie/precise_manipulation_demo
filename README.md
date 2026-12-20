<div align="center">

# Plugging in a DC connector with a Franka Panda

**A wrist camera finds the switch. Touch finds the hole.**

![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![ROS Noetic](https://img.shields.io/badge/ROS-Noetic-22314E?logo=ros&logoColor=white)
![libfranka 0.9.2](https://img.shields.io/badge/libfranka-0.9.2_·_1_kHz-555)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-555)](LICENSE)

<img src="docs/media/hero.webp" width="100%" alt="The robot photographs the switch, touches the black square around its DC jack four times, finds the hole and presses the plug in, next to live data from its logs">

<sub>A run on the robot, sped up until the hole is found, then a close-up of a later press in real time. The numbers and curves come from the robot's logs.</sub>

<!-- TODO(video): add before Results: [Full video](https://youtu.be/...) · -->
[Results](docs/results.md) · [Method](docs/method.md) · [Run it](docs/running.md)

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/numbers_dark.svg">
  <img src="docs/media/numbers_light.svg" width="100%" alt="20/20: base system on the ManipulationNet benchmark. 6 of 7: switch placements where touch found the hole. 2.6 mm: average camera error that the search absorbs. 5 of 6: presses that seated the plug, in one placement.">
</picture>
</p>

</div>

Our peg-in-hole system scored **20/20** on the [ManipulationNet benchmark](https://manipulation-net.org/leaderboards/peg_in_hole.html),
fully autonomously. This repository takes it off the benchmark board and onto a real product: the robot locates a TP-Link TL-SG1005P network switch, finds its DC power jack and
plugs the connector in.

The camera alone is not accurate enough. It places the jack **2.6 mm** off on average, while the plug has only
**0.54 mm** of clearance on each side. The robot closes that gap by touch.

## How it works

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/pipeline_dark.svg">
  <img src="docs/media/pipeline_light.svg" width="100%" alt="Look, fit, touch, slide, press">
</picture>
</p>

1. **Look.** One RGB-D photo from a fixed pose finds the switch anywhere in the camera's view.
2. **Fit.** The arm photographs it from up to 8 more directions. A model of the panel's edges is fitted to every photo, and
   photos that disagree are dropped.
3. **Touch.** Four touches at 2.5 N measure the height and tilt of the black plastic square around the jack.
4. **Slide.** The plug is pressed on the square with 6 N and slides toward the hole under Cartesian impedance control. A
   0.2 mm drop means the hole is found. A missed line is repeated 0.5 mm to the side.
5. **Press.** The controller turns soft sideways and stiff downwards, and pushes with 18 N, so the jack itself guides the plug.

<div align="center">
<img src="docs/media/vision_fits.webp" width="100%" alt="The fitted panel model drawn over six photos of the switch">
<br><sub>The fitted panel model (green) in six of the seven placements. No markers on the switch.</sub>
</div>

## Results

On 18 December 2026 the switch was placed by hand in seven positions, up to 130 mm and 42° apart. Touch found the hole in six of
them, each time on the first line of the first attempt.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/camera_error_dark.svg">
  <img src="docs/media/camera_error_light.svg" width="49%" alt="Camera error in each placement against the plug's clearance">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/placements_dark.svg">
  <img src="docs/media/placements_light.svg" width="49%" alt="The seven placements of the switch seen from above">
</picture>
</p>

One complete run, from the first contact to the seated plug (placement 7):

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/insertion_trace_dark.svg">
  <img src="docs/media/insertion_trace_light.svg" width="100%" alt="Plug height and downward force during the search and the insertion">
</picture>
</p>

**Limits.** Placement 2 failed after three attempts; it also had the largest camera error, 3.4 mm. The robot was asked to
plug in only in placement 7, and one of its six presses there jammed at the mouth of the jack. The method was still being
improved during the series, and the electrical connection was not checked. [docs/results.md](docs/results.md) has every
number and how it was measured.

## From the benchmark to a real product

The base system is team **PUT LRM** (Poznan University of Technology) on the
[ManipulationNet peg-in-hole leaderboard](https://manipulation-net.org/leaderboards/peg_in_hole.html): 20/20 points in 17 min 56 s,
listed with the date 4 December 2026 ([video](https://youtu.be/WX-CYBd0FgQ),
[log](https://manipulation-net.org/submission_logs/PUT_LRM/KGSN5CIK.log)). On 20 December 2026 it was 6th overall and the faster of
the two fully autonomous entries; the five above it were teleoperated.

| Kept from the ManipulationNet system | Changed for the DC jack |
|---|---|
| Multi-view localisation with a wrist camera | Edge model of the switch's back panel instead of the board |
| Camera, joint-offset and tool-tip calibration | Plug tip and lean measured in the fingers |
| 1 kHz impedance controller and its search stiffness | Flat slide on the black square instead of a tilted peg |
| Finding a hole by the drop of the peg | 4 touches for height and tilt; line search across the jack |
| Pipeline, sessions, logging | Soft sideways, 18 N press, because the jack's contact spring needs it |

## Try it without a robot

The tests and the contact simulations run on any Linux PC with Python 3.12 and Docker.

```bash
git clone https://github.com/WojtekCie/precise_manipulation_demo.git
cd precise_manipulation_demo

# Python: vision, planning, search logic
python3.12 -m venv pose-refinement/.venv
pose-refinement/.venv/bin/pip install -r pose-refinement/requirements.txt pytest
(cd pipeline && ../pose-refinement/.venv/bin/python -m pytest tests)

# C++: the controller against a simulated jack
cd pipeline/robot_session
docker compose build
docker compose run --rm robot bash -c \
  "cmake -S controller -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4 && ./build/flat_find_test"
```

One Python test is expected to fail: `test_beliefgrid.py … [hexagon_c1mm]`, a search mode of the base system that the DC demo does
not use.

To run it on a Franka Panda, follow [docs/running.md](docs/running.md).

> [!WARNING]
> The robot commands move a real arm and press with up to 18 N. Use `--dry-run` first and keep the emergency stop in your hand.

## Repository

```
pipeline/
  board_pipeline/        localisation, planning and the search (find.py, paper.py, tuning.py)
  robot_session/         1 kHz controller in C++ (peg_search.cpp, tilt_slide.h) and its simulations
  config/                geometry, grasps and tuning of the DC jack (dc_demo.yaml, tuning_dc.yaml)
  sim_mujoco/            MuJoCo model used to compare the controller with robot logs
  tools/  tests/
pose-refinement/         edge-based pose estimation from photos
src/panda_calibration/   ROS package: motion, capture, calibration
results/                 data of the runs and the script that draws the figures
docs/
```

**Hardware:** Franka Emika Panda with the Franka Hand and 3D-printed fingers, Azure Kinect on the wrist, a PC with a real-time
Linux kernel.

## Authors

<!-- TODO(authors): full names, university / lab, supervisor, links; confirm the split of work -->
- **Wojtek** ([@WojtekCie](https://github.com/WojtekCie)): this DC jack demo; in the base system, camera and joint calibration,
  tool-tip calibration and accuracy diagnostics.
- **Bartłomiej Hryniewski** ([@taliyuh](https://github.com/taliyuh)): the base system this is forked from,
  [franka-ws](https://github.com/taliyuh/franka-ws) and [pose-refinement](https://github.com/taliyuh/pose-refinement).

The git history of both base repositories is kept here.

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE): MIT-style terms for everyone except Anthropic, PBC. It is source-available, not an
OSI open-source licence.

The exception is [`impedance_control.cpp`](pipeline/robot_session/controller/impedance_control.cpp), which comes from Franka
Robotics' libfranka examples under [Apache-2.0](pipeline/robot_session/controller/LICENSE-APACHE-2.0).
