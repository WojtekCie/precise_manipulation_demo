# MuJoCo comparison

Runs the robot's own controller code (`peg_search.cpp`, `tilt_slide.h`) against a MuJoCo model of the arm, the plug and the jack,
and overlays the result on a robot log. It covers the first, tilted search. It is **not fully matched to the robot**: the phase
that turns the plug upright behaves differently, so use it to compare ideas, not to predict forces.

The Panda model is not included. Get it from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(Apache-2.0), commit `c78175e`:

```bash
cd pipeline/sim_mujoco
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock
git clone https://github.com/google-deepmind/mujoco_menagerie /tmp/menagerie
git -C /tmp/menagerie checkout c78175e
mkdir -p models && cp -r /tmp/menagerie/franka_emika_panda models/menagerie_panda
./build.sh                                # needs the peg-search-libfranka-0.9.2 image
.venv/bin/python -I scene.py out.xml      # the scene alone
```

`replay.py` repeats a logged robot attempt and `compare.py` draws both. They need a session's logs, which are not published here.
