# SO-101 simulated grasping: coarse localization, approach, wrist-camera refinement, grasp

Working in MuJoCo

## how to run
```
git clone https://github.com/hezhengting/so101_sim.git
cd so101_sim
py -3.12 -m venv .venv
.venv\Scripts\pip install mujoco opencv-python
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # YOLO; training requires an NVIDIA GPU
.venv\Scripts\pip install ultralytics

.venv\Scripts\activate
python src/pick_cube.py --view --slow 3            # View refinement at 3x slowdown
python src/pick_cube.py --view --slow 3 --no-servo # View direct descent without refinement at 3x slowdown
python src/pick_cube.py --trials 100               # Report success rate
python src/pick_cube.py --trials 100 --no-servo    # Control: disable wrist-camera refinement
python src/conveyor_pick.py --view                 # Pick continuously from the belt; see docs/conveyor_picking.md
```


## Directory structure

```
src/                 All code. Run from the project root: python src/xxx.py
  paths.py           Defines file locations independently of the working directory
models/              YOLO / SAM models. --yolo and similar arguments accept filenames from this directory
config/              Real-robot calibration: real_camera.json (cameras, joint offsets), servo_real.json (motors)
docs/                fastening.md, real2sim.md, tools_for_new_scenes.md, conveyor_picking.md, and images/
robotstudio_so101/   Third-party MuJoCo robot models and scenes, used as supplied
data/                Data; only real_test/ is committed to Git
  real_test/         36 manually labeled frames from public SO-101 recordings, for testing only
  assets/            Textures, photos, and cutouts downloaded by get_assets.py
  datasets/          Generated datasets: cube/, nut/, wrist_tube/
  real2sim/          Local LeRobot recordings and desk photo background.png
output/              Screenshots, videos, training logs, previews; safe to delete
```

## How visual refinement works

1. Teach once: position the gripper correctly above a cube and record wrist-image center u/v, size, and angle.
2. Make small x/y/z/yaw movements to measure image change versus gripper motion (the image Jacobian).
3. Every 50 ms, convert differences from the taught image into small gripper movements until the images match.
   - Center controls lateral/forward motion, size controls height, and angle controls yaw.
   - Align first at 6 cm, then again at 3.5 cm.
4. Descend the final 2.5 cm in a straight line, close, and lift.


Robot model: MuJoCo Menagerie version with gripper collision geometry suitable for grasping.

Wrist camera: included in the Menagerie model as wrist_cam.

Table, global camera, and cubes need only a few lines in robotstudio_so101/scene_cubes.xml, without 3D modeling:
```
<geom name="table" type="box" size="0.40 0.40 0.02" pos="0.20 0 -0.02"/>
<camera name="global_cam" pos="0.25 0 0.70" xyaxes="0 -1 0 1 0 0" fovy="45"/>
<body name="cube_red" pos="0.22 0 0.01"><freejoint/>
  <geom type="box" size="0.01 0.01 0.01" mass="0.008"/></body>   <!-- size is half-side length in meters -->
```

## Train YOLO segmentation for visual refinement

Earlier generated images were idealized; later versions are closer to real images.

The repository includes cube_seg.pt, so steps 1 and 2 can be skipped. Generate your own untracked images under data/datasets/cube/images/train and data/datasets/cube/images/val.

```
python src/make_dataset.py --n 3000 --mode plain --out output/preview_plain   # 1. Generate idealized images
python src/train_yolo.py --epochs 12 --data output/preview_plain --out cube_seg_plain.pt   # 2. Train cube_seg_plain.pt on these images
python src/pick_cube.py --view --slow 3 --yolo                         # 3. Grasp using YOLO (default cube_seg.pt)
python src/pick_cube.py --view --slow 3 --yolo --rough 4 --yaw-err 40 # Rough mask edges and +/-40 degree angular error
python src/pick_cube.py --yolo --yaw-err 40 --trials 100               # Batch success-rate evaluation

python src/make_dataset.py --n 6000 --mode real --out output/preview_real     # More realistic images
```

## Stack cubes with tool planning

Task: put the red cube on the blue cube, then the green cube on the red cube.
```
python src/task_stack.py --view --seed 3 --yolo cube_seg_plain.pt      # Model trained on idealized images in step 2
python src/task_stack.py --view --seed 3 --yolo cube_seg.pt            # Model trained on realistic images
python src/task_stack.py --view --seed 3 --task "Stack cubes: green on red, then blue on green" # Custom order planned by Claude
```

--model: sonnet (default), opus, haiku

Install Claude Code and log in before using --task.

## Tools

Tools in robot_tools.py:

| Tool | Purpose |
| --- | --- |
| find("red cube") | Find cubes with YOLO, optionally filtered by color |
| measure(obj) | Compute position, heading, size, and reachability |
| align(obj) | Wrist-camera alignment within 1 mm |
| pick(obj) / place(x, y, z) | Pick up / place |
| goto / gripper / home | Move / open-close gripper / retract |
| look / state | Capture photo / inspect holding status |


### Tool-call trace

python src/task_stack.py --view --seed 3 --task "Stack cubes: green on red, then blue on green"

```
(.venv) PS so101_sim> python src/task_stack.py --view --seed 3 --task "Stack cubes: green on red, then blue on green"
      look(claude_look)
         => so101_sim\output\claude_look.png  [0.0s]

    >> Sending image 1 to Claude: claude_look.png

[1] Claude: The photo shows green, red, and blue cubes. First use find to get precise positions and IDs.
    Calling find {}
      home()
         => None  [1.5s]
      find( cube)
         => [red@(368, 313), blue@(416, 284), green@(298, 249)]  [0.0s]
      measure(red@(368, 313))
         => {'x': 0.1652, 'y': -0.0556, 'z': 0.01, 'yaw': 51.3, 'size': 0.022, 'reachable': True}  [0.0s]
      measure(blue@(416, 284))
         => {'x': 0.1992, 'y': -0.112, 'z': 0.01, 'yaw': 71.6, 'size': 0.0223, 'reachable': True}  [0.0s]
      measure(green@(298, 249))
         => {'x': 0.2389, 'y': 0.0258, 'z': 0.01, 'yaw': 0.0, 'size': 0.0194, 'reachable': True}  [0.0s]
    Returning to Claude: [{"id": "b1", "color": "red", "x": 0.1652, "y": -0.0556, "z": 0.01, "yaw": 51.3, "size": 0.022, "reachable": true}, {"id": "b2", "color": "blue", "x": 0.1992, "y": -0.112, "z": 0.01, "yaw": 71.6, "size": 0.0223, "reachable": true}, {"id": "b3", "color": "green", "x": 0.2389, "y": 0.0258, "z": 0.01, "yaw": 0.0, "size": 0.0194, "reachable": true}]

[2] Claude: All three are reachable. Align the red cube first to determine the precise stacking location.
    Calling align {"id": "b1"}
      state()
         => {'xyz': [0.0171, -0.1637, 0.0506], 'gripper': 0.6, 'holding': False}  [0.0s]
      align(red@(368, 313))
         measure(red@(368, 313))
            => {'x': 0.1652, 'y': -0.0556, 'z': 0.01, 'yaw': 51.3, 'size': 0.022, 'reachable': True}  [0.0s]
         gripper(True)
            => None  [0.7s]
         goto(0.1652, -0.0556, 0.06, 51.3, 1.5)
            => True  [2.0s]
         Visual alignment at height  60mm: wrist camera + YOLO processed 43 frames, correction x-0.5 y-0.3 mm, rotation -0.5 degrees, aligned
         Visual alignment at height  35mm: wrist camera + YOLO processed 43 frames, correction x-0.2 y-0.0 mm, rotation +0.3 degrees, aligned
         => {'x': 0.1646, 'y': -0.056, 'yaw': -39.0}  [8.6s]
    Returning to Claude: {"x": 0.1646, "y": -0.056, "yaw": -39.0}

[3] Claude: The red location is confirmed. Pick up the green cube next.
    Calling pick {"id": "b3"}
      state()
         => {'xyz': [0.1644, -0.0562, 0.0349], 'gripper': 0.6, 'holding': False}  [0.0s]
      pick(green@(298, 249))
         align(green@(298, 249))
            measure(green@(298, 249))
               => {'x': 0.2389, 'y': 0.0258, 'z': 0.01, 'yaw': 0.0, 'size': 0.0194, 'reachable': True}  [0.0s]
            gripper(True)
               => None  [0.7s]
            goto(0.2389, 0.0258, 0.06, 0, 1.5)
               => True  [2.0s]
            Visual alignment at height  60mm: wrist camera + YOLO processed 46 frames, correction x+0.2 y+0.7 mm, rotation -3.1 degrees, aligned
            Visual alignment at height  35mm: wrist camera + YOLO processed 43 frames, correction x+0.1 y-0.0 mm, rotation -0.0 degrees, aligned
            => {'x': 0.2392, 'y': 0.0264, 'yaw': -3.1}  [8.9s]
         Descend to z=0.010
         gripper(False)
            => None  [0.7s]
         Lift to z=0.08
         state()
            => {'xyz': [0.2392, 0.0264, 0.0799], 'gripper': 0.03, 'holding': True}  [0.0s]
         => (True, 'Grasped')  [12.2s]
    Returning to Claude: {"ok": true, "msg": "Grasped"}

[4] Claude: Green is held. Place it on the red cube using the precise red pose (z=0.02).
    Calling place {"x": 0.1646, "y": -0.056, "z": 0.02, "yaw": -39.0}
      place(0.1646, -0.056, 0.02, -39)
         state()
            => {'xyz': [0.2392, 0.0264, 0.0799], 'gripper': 0.03, 'holding': True}  [0.0s]
         goto(0.1675, -0.05833, 0.08, -39, 3)
            => True  [3.6s]
         goto(0.1675, -0.05833, 0.031, -39, 1.5)
            => True  [2.0s]
         gripper(True)
            => None  [0.7s]
         goto(0.1675, -0.05833, 0.08, -39, 0.8)
            => True  [1.1s]
         => (True, 'Placed')  [7.4s]
    Returning to Claude: {"ok": true, "msg": "Placed"}

[5] Claude: Before placing blue, confirm green is stably stacked on red.
    Calling find {}
      home()
         => None  [1.6s]
      find( cube)
         => [green@(368, 314), blue@(416, 284)]  [0.0s]
      measure(green@(368, 314))
         => {'x': 0.1641, 'y': -0.0556, 'z': 0.01, 'yaw': 50.7, 'size': 0.0228, 'reachable': True}  [0.0s]
      measure(blue@(416, 284))
         => {'x': 0.1992, 'y': -0.112, 'z': 0.01, 'yaw': 71.6, 'size': 0.0223, 'reachable': True}  [0.0s]
    Returning to Claude: [{"id": "b4", "color": "green", "x": 0.1641, "y": -0.0556, "z": 0.01, "yaw": 50.7, "size": 0.0228, "reachable": true}, {"id": "b5", "color": "blue", "x": 0.1992, "y": -0.112, "z": 0.01, "yaw": 71.6, "size": 0.0223, "reachable": true}]

[6] Claude: Green is directly above red, hiding it. Its larger apparent size indicates elevation. Pick blue next.
    Calling pick {"id": "b5"}
      state()
         => {'xyz': [0.0171, -0.1637, 0.0506], 'gripper': 0.6, 'holding': False}  [0.0s]
      pick(blue@(416, 284))
         align(blue@(416, 284))
            measure(blue@(416, 284))
               => {'x': 0.1992, 'y': -0.112, 'z': 0.01, 'yaw': 71.6, 'size': 0.0223, 'reachable': True}  [0.0s]
            gripper(True)
               => None  [0.7s]
            goto(0.1992, -0.112, 0.06, 71.6, 1.5)
               => True  [1.9s]
            Visual alignment at height  60mm: wrist camera + YOLO processed 52 frames, correction x-0.5 y-1.2 mm, rotation -0.9 degrees, aligned
            Visual alignment at height  35mm: wrist camera + YOLO processed 43 frames, correction x-0.0 y-0.1 mm, rotation -0.0 degrees, aligned
            => {'x': 0.1986, 'y': -0.1133, 'yaw': -19.3}  [9.0s]
         Descend to z=0.010
         gripper(False)
            => None  [0.7s]
         Lift to z=0.08
         state()
            => {'xyz': [0.1986, -0.1132, 0.0799], 'gripper': 0.03, 'holding': True}  [0.0s]
         => (True, 'Grasped')  [12.2s]
    Returning to Claude: {"ok": true, "msg": "Grasped"}

[7] Claude: Blue is held. Place it on green, two cubes high (z=0.04).
    Calling place {"x": 0.1646, "y": -0.056, "z": 0.04, "yaw": -39.0}
      place(0.1646, -0.056, 0.04, -39)
         state()
            => {'xyz': [0.1986, -0.1132, 0.0799], 'gripper': 0.03, 'holding': True}  [0.0s]
         goto(0.1675, -0.05833, 0.1, -39, 3)
            => False  [0.2s]
         goto(0.1675, -0.05833, 0.085, -39, 3)
            => True  [3.7s]
         goto(0.1675, -0.05833, 0.051, -39, 1.5)
            => True  [1.9s]
         gripper(True)
            => None  [0.7s]
         goto(0.1675, -0.05833, 0.085, -39, 0.8)
            => True  [1.1s]
         => (True, 'Placed')  [7.5s]
    Returning to Claude: {"ok": true, "msg": "Placed"}

[8] Claude: All three should now be stacked. Inspect overhead and find cubes to confirm.
    Calling find {}
      home()
         => None  [1.6s]
      find( cube)
         => [blue@(370, 318)]  [0.0s]
      measure(blue@(370, 318))
         => {'x': 0.1599, 'y': -0.0572, 'z': 0.01, 'yaw': 45.0, 'size': 0.0245, 'reachable': True}  [0.0s]
    Returning to Claude: [{"id": "b6", "color": "blue", "x": 0.1599, "y": -0.0572, "z": 0.01, "yaw": 45.0, "size": 0.0245, "reachable": true}]

[9] Claude: Only blue is visible; red and green are covered. Take another photo to check for fallen cubes.
    Calling look {"cam": "global_cam"}
      home()
         => None  [1.7s]
      look(claude_look, global_cam)
         => so101_sim\output\claude_look.png  [0.0s]
    Returning to Claude: "See attached image"

    >> Sending image 2 to Claude: claude_look.png

[10] Claude: The photo shows a stack with blue on top, green edges below, and no loose cubes on the table. Task complete.
    Calling done {"success": true, "summary": "Stacked: red at bottom (about x=0.165, y=-0.056), green in middle, blue on top. Overhead image confirms alignment with no fallen cubes."}

Estimated Claude usage at API rates: $0.024 (subscribers use their plan allowance)
Claude verdict: Success. Red at bottom (about x=0.165, y=-0.056), green in middle, blue on top. Overhead image confirms alignment with no fallen cubes.
      home()
         => None  [1.5s]
      look(stacked)
         => so101_sim\output\stacked.png  [0.0s]
```

### How often does Claude receive images?

There is no fixed interval. Images are sent in these cases:

1. At task start: automatically send one overhead photo.
2. When Claude calls look, usually to verify the final result.
3. During arm motion, local YOLO processes images about every 50 ms; these are not sent to Claude.


## Generate realistic image data

The data is synthetic and automatically labeled because the scene is generated.

Evaluate on the 36 real frames under data/real_test/images:
```
python src/eval_real.py cube_seg.pt
```

Generate different data with arguments such as --seed 5:
```
# 1. Download real textures, photos, and cutouts once (about 600 MB)
.venv\Scripts\python src/get_assets.py

# 2. Preview 24 images under output/preview/images
.venv\Scripts\python src/make_dataset.py --n 24 --out output/preview

# 3. Generate 6000 images under data/datasets/cube/
.venv\Scripts\python src/make_dataset.py --n 6000

# 4. Train a separate model and compare with the current model
.venv\Scripts\python src/train_yolo.py --epochs 12 --out cube_seg_new.pt
.venv\Scripts\python src/eval_real.py cube_seg.pt cube_seg_new.pt
```

## Adjust gripper pose from YOLO detections

1. Teach once and record the reference appearance

Place the gripper correctly and record three values:

- Nut-center image coordinates u and v
- Hexagon heading in degrees

The reference need not be the image center. With an angled camera, the nut position at correct alignment is the reference.

2. Measure image changes caused by gripper motion

A 20-pixel error alone does not tell you how far or in which direction to move. During teaching, move forward/backward 3 mm, laterally 3 mm, and rotate 6 degrees, recording the three feature changes.

This gives a 3x3 Jacobian J. Its inverse converts image errors into gripper adjustments.

3. Repeat corrections every 50 ms

Capture image -> YOLO contour -> center and heading
     -> error = current - reference
     -> convert to gripper motion and apply only 30%
     -> inverse kinematics (IK) -> joint angles -> small arm movement
     -> capture again...
Alignment succeeds when the average error over 8 consecutive observations is sufficiently small.

Use 30% steps because the Jacobian is approximate and detections jitter. Repeated observations correct errors even with an imperfect mapping.

Properties of this method:

- No object 3D coordinates are required. Comparing with the taught appearance reduces sensitivity to mounting and robot errors.
- Alignment height should match teaching height, because the expected image changes with height.
- This handles alignment only; descent and gripping then follow fixed motions without image feedback.
- Reteach after moving the camera relative to the gripper.

YOLO locates the nut in the image; the Jacobian and IK determine movement. See screw_nut.py:157 (teaching), :135 (features), and :181 (servo loop).
