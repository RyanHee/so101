"""Conveyor cube picking: a moving belt delivers cubes at irregular intervals. A fixed downward-facing arm picks them into a bin.

Use industrial conveyor tracking:
  1. Measure belt displacement with an encoder (read the belt joint in simulation).
  2. Upstream camera: capture every 3 cm of belt motion and latch the encoder reading.
  3. Current cube position = capture-time position + subsequent belt displacement; no further camera observations are needed.
  4. Meet the cube ahead, track at belt speed, then descend, grip, and lift.
  5. Measure position-servo tracking lag before starting and compensate by leading the target in time.

python src/conveyor_pick.py --view # Open the viewer
python src/conveyor_pick.py --speed 3 --cubes 20 # 3 cm/s belt, 20 cubes, report results
python src/conveyor_pick.py --sweep # Test multiple belt speeds
python src/conveyor_pick.py --latency 150 --no-latch # Control: 150 ms detection delay without encoder latching
"""
import argparse, colorsys, time
import cv2, mujoco, mujoco.viewer, numpy as np
import paths
from pick_cube import Sim, OPEN, CLOSE

BELT_X, BELT_W, BELT_TOP = .20, .08, .012       # Belt center x, width, and top-surface height
GRAB_Z = BELT_TOP + .01                         # Grasp-point height (cube center)
HOVER = .05                                     # Hover height above the cube before descent
DIR = np.array([0, -1.0])                       # Belt direction: robot left (+y) to right
WINDOW = (-.12, .12)                            # Reachable y range
WAIT = np.array([BELT_X, .07, GRAB_Z + .06])    # Idle waiting position
BIN = np.array([.10, -.165])                     # Bin center
SNAP_EVERY = .03                                # Capture every 3 cm of belt motion
TICK = .02                                      # 20 ms control period
T_APPROACH, T_DOWN, T_CLOSE, T_LIFT = .7, .5, .4, .3


def build(n, gap, rng):
    spec = mujoco.MjSpec.from_file(str(paths.ROBOT / "scene_cubes.xml"))
    for c in ("red", "green", "blue"): spec.delete(spec.body(f"cube_{c}"))
    w, box = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX
    # Belt: a long plate sliding along y, driven by a velocity actuator. Collides only with cubes, not the table
    L = 8.0; belt = w.add_body(name="belt", pos=[BELT_X, L / 2 - 1.5, BELT_TOP - .004])
    belt.add_joint(name="belt", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -1, 0])
    belt.add_geom(type=box, size=[BELT_W / 2, L / 2, .004], rgba=[.15, .15, .16, 1], mass=20, contype=2, conaffinity=2, friction=[1, .005, .0001])
    spec.add_actuator(name="belt", target="belt", trntype=mujoco.mjtTrn.mjTRN_JOINT).set_to_velocity(kv=500)
    w.add_geom(type=box, size=[.4, .4, .02], pos=[.2, .8, -.02], rgba=[.7, .7, .68, 1])   # Extend the original table beyond y=0.4 toward the upstream camera
    # Bin: four thin walls
    for dx, dy, sx, sy in ((.048, 0, .003, .051), (-.048, 0, .003, .051), (0, .048, .051, .003), (0, -.048, .051, .003)):
        w.add_geom(type=box, size=[sx, sy, .02], pos=[BIN[0] + dx, BIN[1] + dy, .02], rgba=[.55, .4, .25, 1])
    # Upstream camera 0.3 m above the belt, looking down; image horizontal axis follows belt travel
    R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]); q = np.zeros(4); mujoco.mju_mat2Quat(q, R.flatten())
    w.add_camera(name="belt_cam", pos=[BELT_X, .30, .30], quat=q, fovy=45)
    # Cubes: spacing randomized to 60-140% of gap, lateral offsets within 1.5 cm, random angles
    y = .47
    for i in range(n):
        yaw = rng.uniform(-np.pi, np.pi); b = w.add_body(name=f"cube{i}", pos=[BELT_X + rng.uniform(-.015, .015), y, BELT_TOP + .0101],
                                                       quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        b.add_freejoint()
        b.add_geom(type=box, size=[.01] * 3, mass=.008, condim=4, friction=[1, .005, .0001], contype=1, conaffinity=3,
                   rgba=[*colorsys.hsv_to_rgb(rng.uniform(.55, 1.15) % 1, .85, .9), 1])   # Avoid yellow because the robot is yellow
        y += gap * rng.uniform(.6, 1.4)
    return spec.compile()


class Conveyor(Sim):
    def __init__(self, model, n, speed, noise=0, latency=0, latch=True, rng=None):
        super().__init__(model)
        m = self.m; self.n, self.v, self.noise, self.latency, self.latch = n, speed, noise, latency, latch
        self.rng = rng or np.random.default_rng(0)
        self.b_q, self.b_v = m.joint("belt").qposadr[0], m.joint("belt").dofadr[0]
        self.cubes = [m.body(f"cube{i}").id for i in range(n)]
        self.objs, self.pending, self.next_snap, self.lead, self.placed = [], [], 0.0, 0.0, 0
        self.video, self.view_t, self.stage, self.active = None, 0.0, "", None
        self.d.ctrl[m.actuator("belt").id] = speed; self.d.ctrl[5] = OPEN

    # Encoder and upstream camera
    def enc(self): return self.d.qpos[self.b_q]          # Belt displacement in meters

    def where(self, o, ahead=0.0):
        """Cube position now (or ahead seconds later) = capture-time position + subsequent belt displacement"""
        return o["p"] + (self.enc() + self.d.qvel[self.b_v] * ahead - o["enc"]) * DIR

    def camera(self):
        if self.enc() >= self.next_snap:                # Encoder-triggered capture with latched encoder reading
            self.next_snap += SNAP_EVERY; self.pending.append((self.d.time + self.latency, self.enc(), self.image("belt_cam")))
        while self.pending and self.pending[0][0] <= self.d.time + 1e-9:     # Detection takes time, so results become available later
            _, e, img = self.pending.pop(0); self.detect_all(img, e if self.latch else self.enc())

    def to_plane(self, uv, z):
        c = self.m.camera("belt_cam").id; f = 240 / np.tan(np.deg2rad(self.m.cam_fovy[c]) / 2)
        v = self.d.cam_xmat[c].reshape(3, 3) @ [(uv[0] - 319.5) / f, -(uv[1] - 239.5) / f, -1]; t = self.d.cam_xpos[c]
        return (t + (z - t[2]) / v[2] * v)[:2]

    def detect_all(self, img, e):
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV); mask = cv2.inRange(hsv, (0, 120, 60), (180, 255, 255))
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if not 600 < cv2.contourArea(c) < 4000 or x < 3 or y < 3 or x + w > 637 or y + h > 477: continue   # Keep only complete cubes
            box = np.array([self.to_plane(p, BELT_TOP + .02) for p in cv2.boxPoints(cv2.minAreaRect(c))])
            a = self.rng.uniform(0, 2 * np.pi); p = box.mean(0) + self.noise * np.array([np.cos(a), np.sin(a)])
            yaw = np.arctan2(*(box[1] - box[0])[::-1])
            for o in self.objs:                         # Compare against recorded cubes, projected to capture time; nearby detections represent the same cube
                if np.linalg.norm(o["p"] + (e - o["enc"]) * DIR - p) < .02:
                    if o["state"] == "wait": o.update(p=p, enc=e, yaw=yaw)
                    break
            else: self.objs.append(dict(id=len(self.objs), p=p, enc=e, yaw=yaw, state="wait"))

    # Advance every 20 ms; also capture and refresh display
    def run(self, sec):
        for _ in range(max(1, round(sec / TICK))):
            t0 = time.perf_counter()
            for _ in range(round(TICK / self.m.opt.timestep)): mujoco.mj_step(self.m, self.d)
            self.camera()
            if (self.viewer or self.video) and self.d.time - self.view_t >= .04 - 1e-9:
                self.view_t = self.d.time; self.show()
                if self.viewer: self.viewer.sync(); time.sleep(max(0, .04 - (time.perf_counter() - t0)))

    def proj(self, cam, p):
        c = self.m.camera(cam).id; q = self.d.cam_xmat[c].reshape(3, 3).T @ (np.asarray(p) - self.d.cam_xpos[c])
        f = 240 / np.tan(np.deg2rad(self.m.cam_fovy[c]) / 2); return int(319.5 + f * q[0] / -q[2]), int(239.5 - f * q[1] / -q[2])

    def show(self):
        """Left: overhead view, predicted cube circles (yellow waiting, purple active), reachable-range lines. Right: upstream camera"""
        g, b = self.image("global_cam"), self.image("belt_cam")
        for y in WINDOW: cv2.line(g, self.proj("global_cam", [BELT_X - .06, y, BELT_TOP]), self.proj("global_cam", [BELT_X + .06, y, BELT_TOP]), (255, 255, 255), 1)
        for o in self.objs:
            if o["state"] in ("wait", "picking"):
                cv2.circle(g, self.proj("global_cam", [*self.where(o), BELT_TOP + .02]), 14, (255, 0, 255) if o["state"] == "picking" else (255, 255, 0), 2)
        b = cv2.resize(b, (320, 240)); g[:240, 320:] = b; cv2.rectangle(g, (320, 0), (639, 239), (255, 255, 255), 1)
        t = f"{self.d.time:5.1f}s  belt {self.v * 100:.1f} cm/s  {self.stage}"
        for im in (g,):
            cv2.putText(im, t, (10, 470), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4); cv2.putText(im, t, (10, 470), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 0), 2)
        frame = g[..., ::-1]
        if self.video: self.video.write(frame)
        if self.viewer: cv2.imshow("conveyor", frame); cv2.waitKey(1)

    # Robot arm
    def glide(self, q, sec):
        """Smooth joint-space move; finish immediately on arrival because the belt does not wait"""
        q0 = self.d.ctrl[:5].copy(); n = max(1, round(sec / TICK))
        for i in range(1, n + 1): s = i / n; self.d.ctrl[:5] = q0 + s * s * (3 - 2 * s) * (q - q0); self.run(TICK)

    def go(self, xyz, yaw, sec):
        q = self.ik(np.asarray(xyz), yaw, self.d.ctrl[:5].copy())
        if q is None: q = self.ik(np.asarray(xyz), yaw, self.seed(xyz))
        if q is None: return False
        self.glide(q, sec); return True

    def follow(self, o, yaw, z0, z1, sec):
        """Track the cube using encoder predictions each tick, leading by lead seconds; smoothly change height from z0 to z1"""
        n = max(1, round(sec / TICK))
        for i in range(1, n + 1):
            s = i / n; q = self.ik(np.r_[self.where(o, self.lead), z0 + s * s * (3 - 2 * s) * (z1 - z0)], yaw, self.d.ctrl[:5].copy())
            if q is not None: self.d.ctrl[:5] = q
            self.run(TICK)

    def tcp(self): R = self.d.xmat[self.grip].reshape(3, 3); return self.d.xpos[self.grip] + R @ [0.006, 0, -0.097]

    def teach_lead(self):
        """Teaching: track a point moving at belt speed, measure steady-state lag, and convert it to lead time"""
        self.stage = "teach lead"; o = dict(p=np.array([BELT_X, .10]), enc=self.enc()); self.go([*self.where(o), GRAB_Z + .03], 0, .6)
        lags = []; n = round(1.5 / TICK)
        for i in range(n):
            q = self.ik(np.r_[self.where(o), GRAB_Z + .03], 0, self.d.ctrl[:5].copy()); self.d.ctrl[:5] = q if q is not None else self.d.ctrl[:5]; self.run(TICK)
            if i > n // 2: lags.append((self.tcp()[:2] - self.where(o)) @ -DIR)
        self.lead = float(np.mean(lags)) / self.v if self.v > 0 else 0.0
        self.go(WAIT, 0, .6); return float(np.mean(lags))

    def yaw_for(self, o, xy):
        base = np.arctan2(xy[1], xy[0] - .0388)        # Cube orientations repeat every 90 degrees; minimize wrist rotation
        return min((o["yaw"] + k * np.pi / 2 for k in range(-4, 5)), key=lambda y: abs(y - base))

    def choose(self):
        """Choose the furthest downstream cube still reachable in time; mark the rest missed"""
        for o in sorted((o for o in self.objs if o["state"] == "wait"), key=lambda o: self.where(o)[1]):
            y_hit = self.where(o, T_APPROACH + self.lead)[1]              # Predicted position when the arm meets the cube
            if y_hit + DIR[1] * self.v * (T_DOWN + T_CLOSE + T_LIFT) < WINDOW[0]: o["state"] = "missed"; continue
            return o if y_hit <= WINDOW[1] else None
        return None

    def pick(self, o):
        o["state"] = "picking"; self.active = o
        xy = self.where(o, T_APPROACH + self.lead); yaw = self.yaw_for(o, xy)
        self.stage = f"cube {o['id']}: approach"
        if not self.go([*xy, GRAB_Z + HOVER], yaw, T_APPROACH): o["state"] = "unreachable"; self.go(WAIT, 0, .6); return "Unreachable"
        self.stage = f"cube {o['id']}: track + descend"; self.follow(o, yaw, GRAB_Z + HOVER, GRAB_Z, T_DOWN)
        self.stage = f"cube {o['id']}: close"; self.d.ctrl[5] = CLOSE; self.follow(o, yaw, GRAB_Z, GRAB_Z, T_CLOSE)
        self.stage = f"cube {o['id']}: lift"; self.follow(o, yaw, GRAB_Z, GRAB_Z + HOVER, T_LIFT); o["state"] = "carrying"
        p = self.tcp(); held = [i for i in self.cubes if self.d.xpos[i][2] > GRAB_Z + .03 and np.linalg.norm(self.d.xpos[i][:2] - p[:2]) < .03]   # Count only cubes held in the gripper
        if not held: self.d.ctrl[5] = OPEN; self.go(WAIT, 0, .6); o["state"] = "failed"; self.stage = ""; return "Empty grasp"
        self.stage = f"cube {o['id']}: to bin"      # Keep the grasp heading during transport; rapid wrist rotation can throw the cube
        k = self.placed % 9; self.placed += 1; spot = BIN + .028 * np.array([k % 3 - 1, k // 3 - 1])   # Cycle through a 3x3 placement grid to avoid piling everything together
        assert self.go([*spot, .08], self.yaw_for(o, spot), 1.0) or self.go([*spot, .08], 0, 1.0), "Bin is unreachable"
        self.d.ctrl[5] = OPEN; self.run(.3); self.go(WAIT, 0, .7); self.stage = ""
        inside = np.abs(self.d.xpos[held[0]][:2] - BIN).max() < .045
        o["state"] = "done" if inside else "dropped"; return "Placed in bin" if inside else "Grasped but missed the bin"

    def finished(self):
        return all(self.d.xpos[i][1] < WINDOW[0] - .03 or self.d.xpos[i][2] > GRAB_Z + .03 or np.abs(self.d.xpos[i][:2] - BIN).max() < .05
                   for i in self.cubes) and not any(o["state"] == "picking" for o in self.objs)

    def episode(self, log=True):
        q = self.ik(WAIT, 0, self.seed(WAIT)); self.d.qpos[self.qadr] = self.d.ctrl[:5] = q; mujoco.mj_forward(self.m, self.d)
        lag = self.teach_lead()
        if log: print(f"  Teaching: belt {self.v * 100:.1f} cm/s, gripper lag {lag * 1000:.1f} mm, tracking lead {self.lead * 1000:.0f} ms", flush=True)
        t_end = (max(self.d.xpos[i][1] for i in self.cubes) - WINDOW[0] + .1) / max(self.v, 1e-3) + 10
        while self.d.time < t_end and not self.finished():
            o = self.choose()
            if o is None: self.run(TICK); continue
            res = self.pick(o)
            if log: print(f"  {self.d.time:6.1f}s Cube {o['id']:2d} {res}", flush=True)
        self.choose()                                   # Mark remaining unreachable-in-time cubes as missed
        in_bin = sum(np.abs(self.d.xpos[i][:2] - BIN).max() < .045 and self.d.xpos[i][2] < .06 for i in self.cubes)
        st = [o["state"] for o in self.objs]
        return dict(n=self.n, seen=len(self.objs), in_bin=int(in_bin), failed=st.count("failed"), dropped=st.count("dropped"), missed=st.count("missed") + st.count("wait"),
                    unreachable=st.count("unreachable"), lag=lag)


def run_once(a, speed, log=True):
    rng = np.random.default_rng(a.seed)
    sim = Conveyor(build(a.cubes, a.gap / 100, rng), a.cubes, speed / 100, a.noise / 1000, a.latency / 1000, not a.no_latch, rng)
    if a.view: sim.viewer = mujoco.viewer.launch_passive(sim.m, sim.d)
    if a.video: sim.video = cv2.VideoWriter(str(paths.out(a.out)), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
    r = sim.episode(log)
    if sim.video: sim.video.release(); print(f"  Video:{paths.out(a.out)}")
    if sim.viewer: sim.viewer.close(); cv2.destroyAllWindows()
    return r


def report(speed, r):
    print(f"Belt {speed:4.1f} cm/s: {r['n']} cubes, detected {r['seen']}, Placed in bin {r['in_bin']}, Empty grasp {r['failed']}, grasped but dropped {r['dropped']}, "
          f"missed timing {r['missed']}, Unreachable {r['unreachable']}(gripper lag {r['lag'] * 1000:.1f} mm)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=3, help="Belt speed in cm/s")
    ap.add_argument("--cubes", type=int, default=12); ap.add_argument("--gap", type=float, default=12, help="Mean cube spacing in cm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0, help="Camera localization error in mm (random per detection)")
    ap.add_argument("--latency", type=float, default=0, help="Detection latency in ms")
    ap.add_argument("--no-latch", action="store_true", help="Control: latch encoder after detection instead of at capture time")
    ap.add_argument("--sweep", action="store_true", help="Test belt speeds 1, 2, 3, 4, 6, and 8 cm/s")
    ap.add_argument("--view", action="store_true"); ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default="conveyor_pick.mp4")
    a = ap.parse_args()
    if a.sweep:
        for s in (1, 2, 3, 4, 6, 8): report(s, run_once(a, s, log=False))
    else:
        report(a.speed, run_once(a, a.speed))
