# Running it on the robot

You need a Franka Emika Panda (system 4.2.x) with FCI, an Azure Kinect on the wrist, and a PC with a real-time Linux kernel and
Docker. Keep the emergency stop in your hand whenever the arm moves.

The calibration in `pipeline/tests/data` belongs to our robot. **Do not use it on another one**: calibrate yours first.

## 1. Set up once

```bash
python3.12 -m venv pose-refinement/.venv
pose-refinement/.venv/bin/pip install -r pose-refinement/requirements.txt pytest

docker compose -f docker/compose.yaml build                       # ROS Noetic, camera driver
docker compose -f docker/compose.yaml up -d
docker exec -it franka_ros bash -ic "cd /franka_ws && colcon build"

cd pipeline/robot_session                                          # the 1 kHz controller
docker compose build
docker compose run --rm robot bash -c \
  "cmake -S controller -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4"
cd ../..

pose-refinement/.venv/bin/python pipeline/tools/dc_preflight.py    # checks all of it, moves nothing
```

## 2. After every reboot

```bash
uname -r                                                # must end in -realtime
sudo IFACE=<network card> docker/robot_rt_tune.sh       # the card cabled to the robot's control box
docker exec -it franka_ros bash -ic "roslaunch panda_calibration azure_4k.launch"
```

In Franka Desk, unlock the joints, activate FCI and select the Franka Hand as the end effector.

## 3. Calibrate the camera

This uses the ManipulationNet board and its own edge model. See [`pipeline/README.md`](../pipeline/README.md) and run it in the
[base repository](https://github.com/taliyuh/franka-ws), where that model is active. Copy the resulting session into `sessions/` here.

## 4. Place the switch

- Stand it on its front face, the DC jack facing up, and **fix it firmly**: a sideways push of a few newtons tips it over.
- The jack may point to the robot's left or right.
- Keep other objects taller than 70 mm out of the camera's view.
- Leave slack in the plug's cable along the arm.

## 5. Run

```bash
./pipeline/pipeline new dc_demo --setup eye_in_hand --calib-from <calibration session> \
    --overlay pipeline/config/dc_demo.yaml
cp pipeline/config/tuning_dc.yaml sessions/dc_demo/tuning.yaml

./pipeline/pipeline locate                          # check sessions/dc_demo/locate/2_seed_fit/overlay.jpg
./pipeline/pipeline grasp --hole dc_jack            # close the hand on the plug
docker exec -it franka_ros bash -ic "rosrun panda_calibration pivot_calibration"   # measure the plug's tip

./pipeline/pipeline find --hole dc_jack --dry-run   # no motion
./pipeline/pipeline find --hole dc_jack             # touches and search; stops in the hole, does not press
```

Write the measured tip and lean into `sessions/dc_demo/tuning.yaml` under `plug_tip` before `find`.

`pipeline paper` runs the whole experiment, one placement per call: locate, search, press and the hand-guided check. It also writes the
tables in [`results/`](../results). With `--auto` it does not ask before moving.

## When something goes wrong

| message | what to do |
|---|---|
| `seed fit failed` | the switch is out of view; move it or the arm, then `locate --here` |
| `cannot tell which way round` | the panel's openings are not visible; improve the light, look at the overlay |
| `the touches do not fit the black square` | the camera is too far off; run `locate` again |
| `off-square` | the plug landed beside the square; the next line is tried |
| `communication_constraints_violation` | run the real-time tuning again |
