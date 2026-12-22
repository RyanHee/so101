# Conveyor picking: pick continuously without stopping the belt

Code: `src/conveyor_pick.py`.

Cubes arrive on a moving belt at irregular intervals. The fixed arm points its gripper down, picks passing cubes, and puts them into a bin. This uses industrial **conveyor tracking**, a standard feature in ABB, FANUC, KUKA, and other robot controllers.

## Principle

The camera observes each cube; subsequent positions come from encoder displacement:

```
current cube position = capture-time position + belt displacement since capture
```

A cube moves with the belt. The encoder directly measures belt travel, so the camera need not estimate its motion.

## Scene layout

Top view; coordinates in meters, robot base at the origin:

```
      y=+0.46 ┐
              │  Upstream camera field of view: y=0.14 to 0.46
      y=+0.14 ┘
              ↓  Belt travels from +y to -y (robot left to right)
      y=+0.12 ─────  Upper edge of reachable range
              │      Idle gripper waits above y=0.07
              │
      y=-0.12 ─────  Lower edge; stop pursuing cubes beyond it
                     Bin beside belt at (0.10, -0.165)
```

The belt center is x=0.20 and its width is 8 cm. Cubes have 2 cm sides, lateral offsets within ±1.5 cm, and random angles and colors. Spacing varies from 60% to 140% of the mean, which defaults to 12 cm.

## Cameras

Only **one camera is used by the algorithm**: the upstream `belt_cam`.

| Camera | Position | Purpose |
|---|---|---|
| `belt_cam` | 0.3 m above the belt at y=0.30, looking straight down | The only localization camera. Its y=0.14–0.46 view lies outside arm reach, preventing arm occlusion |
| `global_cam` | 0.7 m above the table | Video for people only; its images are not used for control |
| `wrist_cam` | On the gripper | Unused |

Unlike the cube and tube tasks, there is no wrist-camera visual servoing. Computed positions are sufficiently accurate.

## Encoder readings and capture synchronization

The **control program**, rather than the camera, reads the encoder on the belt roller. It can read cumulative belt travel at any time. Simulation reads the belt joint position in `enc()`.

1. Monitor the encoder and trigger a camera capture every 3 cm of travel (`SNAP_EVERY` in `camera()`).
2. At the instant of capture, latch the encoder reading and store it with the image.
3. Detection takes time. Its position describes the capture instant, so pair it with the latched reading, not the reading at detection completion.

Real hardware can use either:

- **Hardware triggering:** send an electrical trigger when the encoder reaches a count and latch that count. Industrial cameras provide trigger inputs; this gives the best synchronization.
- **Software timestamps:** timestamp both camera frames and encoder readings and align them using synchronized clocks.

With 150 ms detection latency, tests produced:

| Encoder latch time | 3 cm/s | 6 cm/s |
|---|---|---|
| At capture | 20/20 | Same as zero-latency performance |
| After detection | 19/20 | Only 1 of 20 placed |

Without latching, position error is belt speed × detection latency. At 6 cm/s × 0.15 s, the 9 mm error exceeds gripper tolerance.

## Repeated observations of one cube

The camera sees 32 cm of belt and captures every 3 cm, observing each cube about ten times. `detect_all()`:

1. Separates saturated cube colors from the gray belt and table, retaining only fully visible cubes.
2. Fits a minimum-area rectangle to each contour and projects its four corners to the cube-top plane to obtain center and heading.
3. Projects stored cubes to this image's capture instant using encoder displacement. A detection within 2 cm updates the same cube; otherwise it creates a new pending cube.

Each record stores position `p`, capture-time encoder reading `enc`, and heading `yaw`.

## Position prediction and velocity

Current position uses measured displacement rather than estimated speed:

```
position = p + (current_encoder - enc) * belt_direction
```

This is `where(o)`. Acceleration, deceleration, or stopping does not affect the calculation because it uses actual travel.

Velocity is needed only to look ahead:

```
position_after_ahead = p + (current_encoder + speed * ahead - enc) * belt_direction
```

This is `where(o, ahead)`, used for:

| Purpose | Look-ahead |
|---|---|
| Meet the cube after the arm's 0.7 s approach | 0.7 s + lead |
| Compensate tracking lag | lead, about 13 ms |

Simulation reads belt joint velocity. On hardware, estimate it from encoder differences, such as travel over the latest 0.1 s divided by 0.1 s, then smooth it. Small speed errors affect approach prediction only briefly: encoder-based tracking corrects position each tick.

Camera-based velocity estimation requires several noisy frames and introduces latency. Encoders are accurate, inexpensive, and avoid that delay, which is why industrial systems use them.

## Choosing a cube and departure time

The program ticks every 20 ms. While idle, `choose()` considers cubes from downstream to upstream:

1. Compute `y_hit`, the position after the 0.7 s approach.
2. Depart immediately if `y_hit ≤ 0.12`.
3. Otherwise wait and reconsider next tick.
4. If the cube would pass y=-0.12 before another 1.2 s of tracking finishes, mark it missed and consider the next cube.

### Pixel coordinates to physical positions: `to_plane()`

The upstream camera pose is known and it points down. Cube tops lie on the belt surface plus 2 cm. Each pixel therefore maps to one point on that plane:

1. Form camera ray `[(u - 319.5) / f, -(v - 239.5) / f, -1]`, with focal length f in pixels and image center (319.5, 239.5).
2. Rotate the ray into world coordinates using camera orientation.
3. Intersect it with the cube-top plane.

Project all four rectangle corners; their average is the center and an adjacent-edge direction gives heading. Real hardware requires calibrated focal length, image center, and camera pose.

### Meeting the cube

The idle gripper waits above y=0.07. Every 20 ms, the program sorts pending cubes by their current positions and predicts the most downstream cube's position 0.7 s ahead.

Once dispatched, the gripper takes exactly 0.7 s to reach a point 5 cm above `y_hit`, arriving simultaneously with the cube. The target is fixed at departure and is not updated during approach; subsequent tracking corrects any error.

### Reachable range

`WINDOW` is y=-0.12 to +0.12, established by testing downward-grasp IK along the belt. Only y is checked because the belt x coordinate is fixed and cube lateral offsets are small.

- Depart if `y_hit ≤ 0.12`.
- Skip if `y_hit - speed * 1.2 < -0.12`.
- Otherwise wait for the next tick.

### Position tracking: `follow()`

The servos accept position commands, not velocity commands. Every 20 ms:

1. Read the encoder, compute current cube position, and look ahead by lead seconds to compensate lag.
2. Add the required height and solve IK for five joint angles.
3. Send these angles as position commands.

Successive targets move by belt speed × 20 ms: 0.6 mm at 3 cm/s. Thus the gripper follows belt speed naturally because its target moves. Changes in belt speed update target positions automatically. Industrial controllers also track positions and commonly add velocity feedforward.

One improvement is to end the approach trajectory at belt speed. Current smooth interpolation reaches the meeting point at zero velocity, so initial tracking ticks accelerate from rest. This matters little at 3 cm/s but more at higher speeds.

## Timeline for one cube

At 3 cm/s, `pick()` follows this sequence:

| Stage | Duration | Gripper action | Approximate cube y |
|---|---|---|---|
| Depart | — | Still at waiting point | 0.141 |
| Approach `go` | 0.7 s | Move 5 cm above the predicted meeting point while matching wrist heading | 0.141 → 0.120 |
| Descend `follow` | 0.5 s | Track cube while smoothly descending from 5 cm above to grasp height | 0.120 → 0.105 |
| Close `follow` | 0.4 s | Continue tracking at constant height while closing | 0.105 → 0.093 |
| Lift `follow` | 0.3 s | Continue tracking while lifting 5 cm off the belt | 0.093 → 0.084 |
| Carry to bin | 1.0 s | Stop belt tracking; retain grasp heading to avoid throwing cube | — |
| Release and return | 0.3 + 0.7 s | Open gripper and return to waiting point | — |

Tracking begins on arrival above the cube and lasts 1.2 s (0.5 + 0.4 + 0.3). The gripper and cube are approximately stationary relative to one another during this period.

`follow()` recomputes encoder-based position with lead compensation, adds height, solves IK, and commands the joints every 20 ms. Approach stops 5 cm above the cube because its prediction can have error; tracking before descent prevents side collisions.

A full cycle takes about **3.9 s**: 0.7 + 1.2 + 1.0 + 0.3 + 0.7. With 12 cm mean spacing, arrivals average 4 s apart at 3 cm/s, but only 3 s apart at 4 cm/s, so some cubes are missed.

## Teaching tracking lag

Position-controlled servos lag a moving target. Before starting, `teach_lead()`:

1. Tracks a virtual point moving at belt speed for 1.5 s.
2. Measures steady-state lag in the latter half.
3. Computes `lead = lag_distance / belt_speed` and aims that far ahead during tracking.

Simulation lag is 0.4 mm at 3 cm/s (about 13 ms lead) and 1.2 mm at 8 cm/s. Simulated servos respond quickly; real servos have much greater delay, so repeat teaching on hardware.

## Test results

Twenty cubes per group, without injected errors:

| Belt speed | Placed in bin | Empty grasps | Missed timing |
|---|---|---|---|
| 1 / 2 / 3 cm/s | 20 / 20 / 20 | 0 | 0 |
| 4 cm/s | 16 | 0 | 4 |
| 6 cm/s | 10 | 0 | 10 |
| 8 cm/s | 8 | 0 | 12 |

No empty grasps occurred at any tested speed. All losses were timing misses caused by cycle duration. Improve throughput by moving the bin closer, accelerating motions, or adding arms; industrial lines commonly distribute cubes among several robots.

With camera localization error, results were 20/20 at 5 mm and 14/20 at 8 mm. Because grasping relies entirely on computed positions, keep upstream calibration error within about 5 mm.

## Run

```
python src/conveyor_pick.py --view                   # Open viewer
python src/conveyor_pick.py --speed 3 --cubes 20     # 3 cm/s, 20 cubes
python src/conveyor_pick.py --sweep                  # Test 1, 2, 3, 4, 6, 8 cm/s
python src/conveyor_pick.py --video                  # output/conveyor_pick.mp4
python src/conveyor_pick.py --noise 5                # Camera error in mm
python src/conveyor_pick.py --latency 150 --no-latch # Control: 150 ms detection without latching
```

`--gap` sets mean spacing in cm; `--seed` sets the random seed.

Video: left is overhead overview for people; circles are predicted cube positions (yellow waiting, purple active). Circles aligned with cubes indicate correct predictions. White lines bound the reachable range. The upper-right panel shows the upstream camera.

## Transfer to hardware

| Item | Simulation | Real hardware |
|---|---|---|
| Encoder | Belt joint position | Stepper step counts or a roller encoder |
| Capture-time latching | Instantaneous rendering is aligned | Hardware trigger or timestamps on frames and encoder readings |
| Upstream calibration | Exact | Target about 5 mm accuracy. Observe a belt marker, move it to the robot, and touch it with the gripper to align frames |
| Belt direction and distance per count | Known | Measure actual belt travel with a ruler and compare with counts |
| Lead teaching | 13 ms | Repeat; real lag is substantially greater |
| Grasp height | Known | Measure belt-surface height |

## Code map

| Functionality | Code |
|---|---|
| Belt, cubes, bin, camera | `build()` |
| Encoder and position prediction | `enc()`, `where()` |
| Capture scheduling, latching, detection | `camera()`, `detect_all()` |
| Cube choice and departure timing | `choose()` |
| Approach, tracking, placement | `pick()`, `go()`, `follow()` |
| Lead teaching | `teach_lead()` |
| Timing constants | `T_APPROACH`, `T_DOWN`, `T_CLOSE`, `T_LIFT` at file start |
