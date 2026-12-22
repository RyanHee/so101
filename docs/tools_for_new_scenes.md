# Building tools for a new scene

This guide explains how to build camera observation, alignment, grasping, and placement tools for a new task, object, or action, and expose them to Claude.

The approach combines a **recognition model, human-designed action sequences, and measured parameters**. Motions are not learned from demonstrations. Each new object or action needs a newly designed grasp and workflow. In return, individual steps are understandable and failures can be diagnosed.

The code references below distinguish:

- **Reuse:** change only input files or command-line arguments.
- **Tune:** retain code structure but adjust constants or settings.
- **Rewrite:** adapt functions to the new object or action.
- **Missing:** implement new code because the project has no reusable script.

The running example is placing a green tube in a cup (`src/pick_tube.py`).

## Overview

| Step | Work | Code | Reuse status |
|---|---|---|---|
| 0 | Record demonstrations and prepare data | LeRobot recording, outside this project | Reuse |
| 1 | Calibrate motors, cameras, joint offsets | `calibrate_servo.py`; camera fitting | Motors reusable; camera solver missing |
| 2 | Build simulation | `build`, `View` in `real2sim_replay.py` | Reuse View; rewrite build |
| 3 | Validate by replay | `replay` in `real2sim_replay.py` | Mostly reusable |
| 4 | Train recognition | `make_wrist_dataset.py`, `make_dataset.py`, `train_yolo.py` | Reuse training; rewrite annotation |
| 5 | Design grasp and establish reach | `ik`, `free_spot` in `pick_tube.py` | Rewrite |
| 6 | Teach and visually servo | `feature`, `teach`, `servo` | Reuse servo; rewrite feature |
| 7 | Implement tools and fixed workflow | `find` through `task` in `pick_tube.py` | Rewrite |
| 8 | Measure and tune parameters | `--trials`, `--noise`, `--no-servo` | Reuse |
| 9 | Expose tools to Claude | `claude_brain.py`, `TubeTools`, `PROMPT` | Reuse claude_brain.py; tune others |

Reuse `src/paths.py` for all paths. Put models in `models/`, calibration in `config/`, and data in `data/`.

## 0. Record demonstrations and prepare data

Record several dozen LeRobot teleoperation demonstrations with both overhead and wrist cameras. Place recordings under `data/real2sim/`; `paths.recording()` locates them automatically. Capture a desk photo with no objects and the arm moved away, saving it as `data/real2sim/background.png` for simulation backgrounds.

Recordings support motor/camera calibration, recognition training, and study of human grasp strategies for step 5.

- Distribute object positions broadly, including image edges. All four overhead detection misses occurred at the far left.
- Include object-free recordings, preferably with confusing distractors such as green plants, to reduce false positives.
- Do not move cameras afterward; moving them requires repeating step 1.

## 1. Calibrate

| Calibration | Code / output | Reuse status |
|---|---|---|
| Motor stiffness, damping, friction, delay | `calibrate_servo.py` → `config/servo_real.json` | Reuse for SO-101 LeRobot data |
| Overhead pose and focal length | None | Missing |
| Real/sim joint zero offsets | None | Missing |
| Wrist-camera mounting pose | None | Missing |

`calibrate_servo.py` replays recorded commands and tunes simulated joint responses to match hardware. It considers only the arm, so changing tasks requires no changes. Run `python src/calibrate_servo.py --check` to validate existing results.

The other results are stored in `config/real_camera.json`, but their original fitting scripts were temporary and are not in this project:

- **Overhead camera and joint offsets:** identify arm feature points such as screws in recordings, compute simulated positions from joint readings, and fit camera pose, focal length, and joint offsets to match image projections.
- **Wrist camera:** while the arm is still and has not touched the object, compute object position relative to the gripper from joint readings, then fit camera pose and focal length against image projections.

A previous overhead fit omitted gripper points, leaving two wrist offsets unconstrained by about 30 degrees. The simulated gripper pointed downward and knocked over the tube during replay. Include feature points **downstream of every joint whose offset is being fitted**.

Recompute `real_camera.json` after moving cameras or recalibrating hardware. A reusable solver is the largest missing script and should be added when developing the next scene.

## 2. Build the simulation scene

In `real2sim_replay.py`:

| Component | Purpose | Reuse status |
|---|---|---|
| `View` | Render from real-camera viewpoint, using a photo for table/background and overlaying arm/objects | Reuse |
| `pixel`, `ground` | Convert world coordinates and overhead pixels | Reuse |
| `build` | Load arm, replace wrist camera with real mounting, add objects, configure motors | Rewrite object portions; retain motor/camera setup |
| `H_TUBE`, `R_MUG`, etc. | Object dimensions | Tune |

Compose objects from MuJoCo primitives such as cylinders and boxes; 3D modeling is unnecessary. Construct hollow cups from a ring of thin plates. Label estimated masses and friction coefficients as assumptions in comments.

## 3. Validate the scene by replay

`replay` sends recorded commands with their original timing and compares physical outcomes with real recordings. Establish scene credibility before building tools within it.

| Component | Reuse status |
|---|---|
| `replay`, including timing and joint-error logging | Reuse |
| `find_tube`, `find_mug`, `background` | Rewrite appearance-dependent initial-position extraction |
| `in_mug` | Rewrite task success condition |

Run `python src/real2sim_replay.py --all` for success statistics and `--episodes` for comparison videos. Inspect arm/object alignment frame by frame. The tube task currently achieves 49/50.

Inspect each failed episode individually. This is how the wrist-offset error above was discovered.

## 4. Train recognition models

Each camera needs a model that recognizes its objects. **Train separately for the two views:** overhead models usually perform poorly on wrist images.

| Code | Purpose | Reuse status |
|---|---|---|
| `make_wrist_dataset.py` | Seed object location by color, prompt SAM for contours, reject unreliable frames, split by recording, add simulation images | Rewrite `seed` for object localization and `real` for frame sampling; tune annotation quality thresholds. Reuse `save`, `sim`, and overall flow |
| `make_dataset.py`, `make_nut_dataset.py` | Simulation-only images with random textures, photo backgrounds, and camera artifacts | Rewrite scene/object parts; useful without recordings |
| `train_yolo.py` | Train YOLO-seg and save under `models/` | Reuse |
| `eval_real.py` | Evaluate on manually labeled real images | Tune test images and annotations |

Evaluate not only detection rate but also the **features needed by visual servoing**, such as tube-center and width errors in pixels.

Lessons:

- Color-only annotations missed reflective white caps and sometimes included the cup behind the tube. SAM contours substantially improved this.
- Split training and test sets **by recording**, not frame. Adjacent frames are nearly identical and would inflate scores if shared across splits.
- Accuracy largely saturated by epoch 3. Start with 15 epochs and inspect curves rather than immediately running 40.

## 5. Design the grasp and establish reachable range

Humans choose approach direction, grasp height, gripper pose, and placement strategy. Study teleoperation recordings first: the demonstrated grasp often already avoids reach and collision issues.

| Code | Purpose | Reuse status |
|---|---|---|
| `pick_tube.py:ik` | Side grasp pose [azimuth, distance from axis, height, upward tilt], horizontal fingers | Reuse for side grasps; otherwise rewrite |
| `pick_cube.py:ik` | Downward grasp pose [x,y,z,yaw], fingers downward | Reuse for downward grasps |
| `pick_tube.py:run` | Compensate gravity sag from joint readings every 20 ms | Reuse |
| `TCP`, `GRAB_Z`, `LIFT_Z`, `PLACE_TILT`, `HOME` | Grasp point, grasp/lift heights, placement and retracted poses | Tune |
| `free_spot` | Randomized object placement region | Tune for reach and empty table space |

**Map reachability before choosing placement ranges.** Test IK over distance/height grids. This revealed that the straight arm could not reach the cup center; tilting the gripper up 20 degrees solved it, matching teleoperation.

An initial 65 mm alignment standoff failed three times for nearby tubes because the arm could not retract far enough. Changing it to 55 mm and keeping tubes at least 28 cm from the axis eliminated these failures.

## 6. Teaching and visual servoing

As in `pick_cube.py` and the README:

1. **Teach:** put the object in the correct relative position and record expected image features.
2. **Probe:** move slightly along each axis and measure the image Jacobian.
3. **Servo:** every few tens of milliseconds, convert differences from the taught appearance into small motions until matched.

| Component | Reuse status |
|---|---|
| `servo`: closed loop, multi-frame averaging, missed-frame waiting, step limits | Reuse |
| `teach`: reference and Jacobian measurement | Reuse flow; tune object location and probing directions |
| `feature`: image to features | Rewrite. Tube uses horizontal center and width for lateral/distance motion; cube uses center, size, angle |
| `STANDOFF`: alignment distances | Tune |
| `Detector`: YOLO segmentation/detection, None if invisible | Reuse |

Choose features that primarily correspond to one motion direction and are robust to recognition errors. Tube width uses only the upper contour to avoid finger occlusion or bottom-image clipping.

## 7. Tools and fixed workflow

Divide the task into tools, sharing **the same implementation between fixed workflows and Claude**. Tests of the fixed workflow then validate the code Claude invokes.

| Component | Reuse status |
|---|---|
| `find`, `align`, `pick`, `place_in_cup`, `place`, `look` | Rewrite for new task steps |
| `task` | Rewrite the fixed sequence of tool calls |
| `screw_nut.py:NutTools` | Reference for multi-step stateful tasks; `need` checks holding/on-stud/released states |
| `robot_tools.py:traced` | Reuse argument/result/timing logging |

Each tool should:

- Return `(success, explanation)` with actionable failure reasons, such as unreachable, alignment failed, or empty grasp after knocking over the tube. Claude needs these to decide what follows.
- Check prerequisites: no find while holding; no align before find.
- Use only cameras and joint readings. **Do not read simulation ground truth for control.** Ground truth may be logged for comparison, as in `self.log`, preserving the same interface for real hardware.

## 8. Tune through measurement

Choose parameters using batch experiments:

```
python src/pick_tube.py --trials 50 --no-video                 # Success rate
python src/pick_tube.py --trials 50 --no-video --noise 30      # Larger localization error
python src/pick_tube.py --trials 50 --no-video --no-servo      # Control without visual servoing
```

- Include a control group. Tube picking achieved 50/50 with servoing and 36/50 without it, demonstrating its benefit.
- Inject errors. Perfect simulated calibration makes even no-servo picking achieve 50/50 without noise; use `--noise` to represent real errors.
- Inspect each failure log to identify where errors grew and which step failed.

The holding threshold was initially guessed as 0.1, while actual held readings were about 0.075, causing every grasp to be reported empty. Measure both empty and occupied closure before choosing the threshold.

## 9. Expose tools to Claude

| Component | Reuse status |
|---|---|
| `claude_brain.py:Claude`, `parse`, `run_task` | Reuse `claude -p` integration without an API key; supply custom tools and prompt |
| `TubeTools` | Tune `NAMES` to list new tool names |
| `PROMPT` | Tune scene, coordinates, arguments, restrictions, verification before success, and honest failure reporting |
| Final `--task` handling | Reuse ground-truth reporting to check Claude's verdict |

State restrictions explicitly, such as no find while holding and the 0.26–0.38 m reachable distance. Require find or look before finishing, and require considering the failure reason after ok=false before choosing another step.

Claude's retry behavior after tool failures, such as a knocked-over tube, has not yet been tested. Test these cases specifically in new scenes.

## Moving objects

The above assumes stationary objects: find captures once, servoing requires full image alignment, and the final roughly two-second approach does not inspect images. Moving objects therefore cause failures.

For predictable motion such as a conveyor, use **conveyor tracking**: measure belt displacement with an encoder, observe with the camera, compute subsequent positions, and move with the object while grasping. See [Conveyor picking](conveyor_picking.md).

| Original step | Conveyor adaptation |
|---|---|
| 1 Calibration | Add encoder-count/distance mapping and belt direction |
| 4 Recognition | Only upstream camera model needed |
| 6 Teaching and servoing | Replace servoing with tracking-lag measurement |
| 7 Tools | `choose` for dispatch timing and `follow` for tracking |

Fast unpredictable motion, such as a human handing over an object, is difficult for handwritten sequences and better suited to trained policies.

## Other considerations

- Simulation success does not guarantee hardware success. Begin slowly on hardware, testing alignment before actual gripping.
- Comparing NumPy arrays directly with MuJoCo enum values can be very slow. Convert to int, e.g. `int(mujoco.mjtObj.mjOBJ_GEOM)`. This once added about 0.5 s per frame.
- Do not guess unseen quantities without marking them as assumptions. Label unmeasured cup height, object mass, etc. in comments and replace them after measurement.
