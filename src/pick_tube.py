"""Pick the green tube in the real2sim scene and place it in the cup. Like pick_cube.py: overhead localization, wrist-camera servoing, then grasp.
Table, camera, cup, and motor parameters come from real hardware (see real2sim_replay.py). Randomly place the tube within reach.

    python src/pick_tube.py --trials 3                       # Write video to output/pick_tube.mp4
    python src/pick_tube.py --trials 3 --view                # Also show the viewer
    python src/pick_tube.py --trials 30 --no-video           # Report success rate only
    python src/pick_tube.py --trials 30 --no-video --no-servo    # Control: grasp without wrist-camera feedback
    --yolo fullview_tube_best.pt    Use YOLO for overhead tube localization (and cup localization if the model supports cup); segmentation or detection models work
    --wrist-yolo model.pt            Use YOLO for the wrist camera. Train with images from each camera separately because their views differ substantially
    Otherwise use green-color segmentation
    --task "Put the green tube in the cup"    Let Claude inspect results and choose tools (find / align / pick / place_in_cup / place / look) instead of a fixed sequence
"""
import argparse, os, time
import cv2, mujoco, mujoco.viewer, numpy as np
import calibrate_servo as CS, real2sim_replay as R, paths

BASE = np.array([.0388, 0])                     # Base rotation axis
TCP = np.array([.0045, 0, -.085])               # Tube center in gripper coordinates when held
HOME = np.array([0, -1.82, 1.56, -1.89, -1.77]); READY = np.array([1.02, .01, -1.47, -1.73])
OPEN, CLOSE = 70, 0                             # Gripper opening, 0-100, matching real-robot data
GRAB_Z, LIFT_Z, SIDE = .095, .205, .006         # Grasp and lift heights; SIDE: extra tube clearance from the fixed finger during approach
STANDOFF = (.055, .035)                         # Align at each of these two distances in front of the tube
PLACE_TILT, TICK = np.deg2rad(20), .02          # Tilt the gripper up 20 degrees for placement to reach the cup center with the tube bottom


class Detector:
    """BGR image -> tube pixels (x,y), or None if invisible"""
    def __init__(self, path=None, conf=.4, cls=None):
        self.yolo, self.conf, self.cls, self.boxes = None, conf, cls, {}
        if path:
            from ultralytics import YOLO
            self.yolo = YOLO(paths.model(path)); names = list(self.yolo.names.values()); print("YOLO classes:", names, ", task:", self.yolo.task)
            if cls is None: self.cls = "green_cylinder" if "green_cylinder" in names else names[0]
            elif cls not in names: raise SystemExit(f"Model has no class {cls}")

    def __call__(self, img):
        if self.yolo is None:
            h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); n, l, s, _ = cv2.connectedComponentsWithStats(cv2.inRange(h, (35, 90, 40), (80, 255, 255)))
            if n < 2 or s[1:, 4].max() < 80: return None
            y, x = np.where(l == 1 + np.argmax(s[1:, 4])); return np.c_[x, y]
        r = self.yolo.predict(img, imgsz=640, conf=self.conf, retina_masks=True, verbose=False)[0]
        self.boxes = {}                         # Highest-confidence box per class
        for i in np.argsort(r.boxes.conf.cpu().numpy()): self.boxes[r.names[int(r.boxes.cls[i])]] = int(i), r.boxes.xyxy[i].cpu().numpy()
        if self.cls not in self.boxes: return None
        i, b = self.boxes[self.cls]
        if r.masks is not None: y, x = np.where(r.masks.data[i].cpu().numpy() > .5); return np.c_[x, y] if len(x) else None
        x0, y0, x1, y1 = b.astype(int); y, x = np.mgrid[y0:y1, x0:x1]; return np.c_[x.ravel(), y.ravel()]

    def locate(self, img, clean):
        """Overhead image -> horizontal tube and cup positions (first is None if the tube is invisible)"""
        p = self(img); mug = R.ground(self.boxes["cup"][1].reshape(2, 2).mean(0), R.H_MUG) if "cup" in self.boxes else R.find_mug(img, clean)
        if p is None: return None, mug
        if self.yolo is None or self.yolo.task == "segment": return R.find_tube(None, p), mug
        b = self.boxes[self.cls][1]; far = b.reshape(2, 2).mean(0) > R.pixel([*R.C[:2], 0])      # Box only: the cap lies at the corner farthest from the camera
        return R.ground(np.where(far, b[2:] - 15.6, b[:2] + 15.6), R.H_TUBE), mug


class TubeSim:
    def __init__(self, detect, view=False, video=None, eye=None):
        self.clean = cv2.imread(str(paths.REAL2SIM / "background.png")); self.mug0 = R.find_mug(self.clean, self.clean)
        self.m = m = R.build([.33, -.1], self.mug0); self.d, self.ikd = mujoco.MjData(m), mujoco.MjData(m); self.detect, self.eye = detect, eye or Detector()      # Separate detectors for overhead and wrist cameras
        self.qa = np.array([m.joint(n).qposadr[0] for n in CS.NAMES]); self.da = np.array([m.joint(n).dofadr[0] for n in CS.NAMES]); self.rng = np.array([m.joint(n).range for n in CS.NAMES])
        self.g = m.body("gripper").id; self.over = R.View(m); self.wr = mujoco.Renderer(m, 480, 640); self.body = m.geom("tube").id
        self.stage, self.t, self.frames, self.px, self.wall = "", 0, 0, None, 0
        self.viewer = mujoco.viewer.launch_passive(m, self.d) if view else None
        self.out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 15, (1280, 480)) if video else None

    # ---------------- Scene
    def free_spot(self, rng):
        """Choose a reachable empty table position allowing a horizontal grasp without hitting the cup"""
        gray = cv2.cvtColor(self.clean, cv2.COLOR_BGR2GRAY)
        while True:
            r, a = rng.uniform(.28, .37), rng.uniform(-.75, .75); p = BASE + r * np.array([np.cos(a), np.sin(a)]); foot, top = R.pixel([*p, 0]), R.pixel([*p, R.H_TUBE])
            if not all(25 < q[0] < 615 and 25 < q[1] < 455 for q in (foot, top)): continue
            x, y = foot.astype(int); area = gray[y - 22:y + 22, x - 22:x + 22]
            if area.min() > 110 and np.linalg.norm(p - self.mug0) > .10: return p

    def reset(self, tube):
        self.tube, self.mug, self.aligned = None, self.mug0, False; m, d = self.m, self.d; mujoco.mj_resetData(m, d); d.qpos[self.qa] = HOME; self.q, self.corr = HOME.copy(), np.zeros(5); self.grip(OPEN, 0)
        d.qpos[m.joint("gripper").qposadr[0]] = d.ctrl[5]; self.put(tube); self.pose = None; self.run(.5)

    def put(self, tube):
        a = self.m.body("tube").jntadr[0]; a, v = self.m.jnt_qposadr[a], self.m.jnt_dofadr[a]; self.d.qpos[a:a + 7] = [*tube, R.H_TUBE / 2 + .0005, 1, 0, 0, 0]; self.d.qvel[v:v + 6] = 0

    # ---------------- Two cameras
    def overhead(self): return self.over.draw(self.d, self.clean.astype(float))

    def wrist(self):
        c = self.m.geom_rgba[self.body].copy(); self.m.geom_rgba[self.body] = [.25, .52, .08, 1]      # The tube looks gray from overhead glare and bright green from the side
        self.wr.update_scene(self.d, "real_wrist"); im = self.wr.render()[..., ::-1].copy(); self.m.geom_rgba[self.body] = c; return im

    def record(self):
        if not (self.out or self.viewer): return
        a, b = self.overhead(), self.wrist()
        if self.px is not None and self.stage.startswith("2"):
            k = np.zeros((480, 640), np.uint8); k[self.px[:, 1], self.px[:, 0]] = 1; cv2.drawContours(b, cv2.findContours(k, 0, 2)[0], -1, (0, 0, 255), 2)
        for im, t in ((a, "overhead"), (b, "wrist  " + self.stage)): cv2.putText(im, t, (10, 470), 0, .8, (0, 0, 0), 4); cv2.putText(im, t, (10, 470), 0, .8, (0, 255, 255), 2)
        im = np.hstack([a, b])
        if self.out: self.out.write(im)
        if self.viewer:
            self.viewer.sync(); cv2.imshow("cameras", im); cv2.waitKey(1)
            time.sleep(max(0, self.wall + 1 / 15 - time.time())); self.wall = time.time()      # Play in real time without fast-forwarding

    # ---------------- Motion
    def run(self, sec, hold=True):
        for _ in range(max(1, round(sec / TICK))):
            self.d.ctrl[:5] = self.q + self.corr
            for _ in range(round(TICK / R.DT)): mujoco.mj_step(self.m, self.d)
            if hold: self.corr = np.clip(self.corr + .08 * (self.q - self.d.qpos[self.qa]), -.15, .15)     # Compensate gravity sag using joint readings
            self.t += TICK
            if self.t * 15 >= self.frames: self.frames = int(self.t * 15) + 1; self.record()

    def grip(self, pct, sec=.7):
        lo, hi = self.m.jnt_range[5]; a, b = self.d.ctrl[5], lo + (hi - lo) * pct / 100; n = max(1, round(sec / TICK))
        for i in range(n):
            self.d.ctrl[5] = a + (b - a) * min(1, 1.5 * (i + 1) / n)
            if sec: self.run(TICK)

    def ik(self, pose, q):
        """pose = [azimuth, distance from base axis, height, gripper upward tilt]. Five joints satisfy position (3), tilt (1), and horizontal fingers (1)"""
        m, d = self.m, self.ikd; a, r, z, al = pose; p = np.r_[BASE + r * np.array([np.cos(a), np.sin(a)]), z]; q = q.copy()
        for _ in range(250):
            d.qpos[self.qa] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); A = d.xmat[self.g].reshape(3, 3); c = d.xpos[self.g] + A @ TCP; f, x = -A[:, 2], A[:, 0]
            e = np.r_[p - c, .1 * (np.sin(al) - f[2]), -.1 * x[2]]
            if np.linalg.norm(e) < 2e-4 and A[2, 1] > 0: return q
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, jr, c, self.g); J = np.vstack([jp, .1 * (jr[0] * f[1] - jr[1] * f[0]), .1 * (jr[0] * x[1] - jr[1] * x[0])])[:, self.da]
            q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(5), e), -.2, .2), self.rng[:, 0], self.rng[:, 1])
        return None

    def solve(self, pose):
        for q in (self.q, np.r_[-pose[0], READY], np.r_[-pose[0], .23, 1.0, -1.22, -1.52]):
            q = self.ik(pose, q)
            if q is not None: return q

    def goto(self, pose, sec):
        """Move linearly in polar coordinates to pose; use joint interpolation from the retracted pose"""
        pose = np.array(pose, float); n = max(1, round(sec / TICK)); ease = lambda s: s * s * (3 - 2 * s)
        if self.solve(pose) is None: return False
        if self.pose is None:
            q0, q1 = self.q.copy(), self.solve(pose)
            for i in range(n): self.q = q0 + ease((i + 1) / n) * (q1 - q0); self.run(TICK, False)
        else:
            p0 = self.pose.copy()
            for i in range(n):
                q = self.ik(p0 + ease((i + 1) / n) * (pose - p0), self.q)
                if q is not None: self.q = q
                self.run(TICK, False)
        self.pose = pose; return True

    def home(self):
        q0 = self.q.copy(); n = 75; self.pose = None
        for i in range(n): s = (i + 1) / n; self.q = q0 + s * s * (3 - 2 * s) * (HOME - q0); self.run(TICK, False)

    # ---------------- Visual servoing
    def front(self, tube, dist, side):
        """Gripper pose at distance dist in front of the tube; side: tube offset from finger midpoint"""
        x, y = tube - BASE; r = np.hypot(x, y); return np.array([np.arctan2(y, x) + self.sign * side / (r - dist), r - dist, GRAB_Z, 0])

    def feature(self):
        """Wrist image -> [tube center x, tube width], corresponding to lateral and distance adjustments"""
        self.px = p = self.eye(self.wrist())
        if p is None or len(p) < 500: return None
        y0, y1 = p[:, 1].min(), p[:, 1].max(); p = p[(p[:, 1] > y0 + .2 * (y1 - y0)) & (p[:, 1] < y0 + .6 * (y1 - y0))]; lo, hi = np.full(480, 9999), np.full(480, -1); np.minimum.at(lo, p[:, 1], p[:, 0]); np.maximum.at(hi, p[:, 1], p[:, 0])
        k = hi >= 0; lo, hi = np.median(lo[k]), np.median(hi[k]); return np.array([(lo + hi) / 2, hi - lo])

    def teach(self, spot=(.36, -.03)):
        """Teaching: place the tube correctly, record its expected appearance, then measure image change versus small gripper movements"""
        spot = np.array(spot); out, view, self.out, self.viewer = self.out, self.viewer, None, None; self.refs = []; self.sign = 1; self.reset(spot); self.goto(self.front(spot, STANDOFF[0], 0), 1)
        x = self.d.xmat[self.g].reshape(3, 3)[:, 0]; a = self.pose[0]; self.sign = -np.sign(x @ [-np.sin(a), np.cos(a), 0])
        def see(p): self.goto(p, .3); self.run(.8); return self.feature()
        for s in STANDOFF:
            p = self.front(spot, s, SIDE); ref = see(p); J = np.zeros((2, 2))
            for i, e in enumerate((.005 / p[1], .005)): v = np.eye(4)[i] * e; J[:, i] = (see(p + v) - see(p - v)) / .01
            self.refs.append((s, ref, np.linalg.inv(J)))
        self.out, self.viewer, self.t, self.frames, self.px = out, view, 0, 0, None

    def servo(self, ref, Jinv, gain=.25, timeout=6):
        """Every 60 ms, compare the image with the taught reference and adjust laterally and forward/backward until matched"""
        errs, lost = [], 0
        for _ in range(int(timeout / .06)):
            f = self.feature()
            if f is None:
                lost += 1
                if lost > 10: return False
                self.run(.06); continue
            lost = 0; errs.append(f - ref)
            if len(errs) >= 8 and np.all(np.abs(np.mean(errs[-8:], 0)) < 2.5): return True
            d = np.clip(-gain * Jinv @ errs[-1], -.006, .006); new = self.pose + [d[0] / self.pose[1], d[1], 0, 0]; q = self.ik(new, self.q)
            if q is not None: self.q, self.pose = q, new
            self.run(.06)
        return False

    # ---------------- Complete workflow
    def holding(self): return self.d.ctrl[5] < .0 and self.d.qpos[self.m.joint("gripper").qposadr[0]] > -.05    # Incomplete closure means holding an object (about 0.07 when held, -0.17 when empty)

    # ---------------- Tools shared by the fixed task and Claude --task; all return (success, explanation or data)
    def at(self, a, r): return BASE + r * np.array([np.cos(a), np.sin(a)])

    def find(self):
        """Locate tube and cup overhead. Retract the empty arm to clear the view; unavailable while holding the tube"""
        if self.holding(): return False, "Cannot find while holding the tube; place it first"
        if self.pose is not None: self.stage = "home"; self.home()
        self.stage = "1 find"; tube, mug = self.detect.locate(self.overhead(), self.clean); self.mug, self.aligned = mug, False; out = {"cup": {"x": round(float(mug[0]), 4), "y": round(float(mug[1]), 4)}}
        if tube is None: self.tube = None; out["cylinder"] = None; return True, out
        self.log = [np.linalg.norm(tube - self.d.body("tube").xpos[:2]) * 1000]          # For logging only; not sent to Claude
        b = self.dice.uniform(0, 2 * np.pi); self.tube = tube + self.noise * np.array([np.cos(b), np.sin(b)]); r = np.hypot(*(tube - BASE)); in_cup = np.linalg.norm(tube - mug) < R.R_MUG
        out["cylinder"] = {"x": round(float(tube[0]), 4), "y": round(float(tube[1]), 4), "in_cup": bool(in_cup), "reachable": bool(not in_cup and .26 < r < .38 and self.solve(self.front(tube, STANDOFF[0], SIDE)) is not None)}
        return True, out

    def align(self):
        """Move in front of the tube and align with wrist-camera feedback. Return the precise tube position"""
        if self.holding(): return False, "Gripper already holds an object"
        if self.tube is None: return False, "Run find to locate the tube first"
        a, r = self.front(self.tube, STANDOFF[0], SIDE)[:2]; r = max(r, .205)      # Moving closer would prevent arm retraction
        if self.pose is None and not self.goto([a, .24, .18, 0], 1.6): return False, "Unreachable"
        if not self.goto([a, r, GRAB_Z, 0], 1.2): return False, "Unreachable"
        for s, ref, Jinv in self.refs:
            if s != STANDOFF[0]: self.goto(self.pose + [0, STANDOFF[0] - s, 0, 0], .5)
            if self.use_servo:
                self.stage = f"2 servo {s * 1000:.0f}mm"; self.run(.3)
                if not self.servo(ref, Jinv): return False, "Wrist-camera alignment failed (tube invisible or servo did not converge)"
        A = self.d.xmat[self.g].reshape(3, 3); e = A.T @ (np.r_[self.d.body("tube").xpos[:2], GRAB_Z] - self.d.xpos[self.g]) - TCP; self.log.append(np.hypot(e[0] - SIDE, -e[2] - STANDOFF[1]) * 1000)
        a, r = self.pose[:2]; r += STANDOFF[1]; self.tube = self.at(a - self.sign * SIDE / r, r); self.aligned = True
        return True, {"x": round(float(self.tube[0]), 4), "y": round(float(self.tube[1]), 4)}

    def pick(self):
        """Grasp and lift the tube; run align first if needed"""
        if self.holding(): return False, "Gripper already holds an object"
        if not self.aligned:
            ok, msg = self.align()
            if not ok: return False, msg
        self.stage = "3 grasp"; p = self.pose.copy(); p[1] += STANDOFF[1]; self.goto(p, .8); p[0] -= self.sign * (SIDE - .001) / p[1]; self.goto(p, .4); self.grip(CLOSE); self.run(.3); self.aligned = False
        if not self.holding(): self.grip(OPEN); self.goto(p - [0, .06, 0, 0], .6); self.tube = None; return False, "Empty grasp; the tube may have been knocked over or displaced. Run find again"
        self.goto([p[0], p[1], LIFT_Z, 0], 1.2); return True, "Grasped and lifted"

    def carry(self, a, r, z, tilt):
        """Carry the tube by retracting, turning toward the target, then extending to avoid the cup"""
        return self.goto([self.pose[0], .29, LIFT_Z, tilt], 1) and self.goto([a, .29, LIFT_Z, tilt], 1.2) and self.goto([a, r, LIFT_Z, tilt], 1.2) and self.goto([a, r, z, tilt], 1)

    def release(self, back):
        self.run(.3); self.grip(OPEN); p = self.pose.copy(); self.goto(p - [0, back, 0, 0], .8); self.goto([p[0], p[1] - back, LIFT_Z, p[3]], .6); self.stage = "home"; self.home(); self.run(.5); self.tube = None

    def place_in_cup(self):
        """Place the held tube in the cup using the most recent find position"""
        if not self.holding(): return False, "Gripper is empty"
        self.stage = "4 place"; x, y = self.mug - BASE; a, r = np.arctan2(y, x), np.hypot(x, y) - GRAB_Z * np.sin(PLACE_TILT) + .004
        if self.solve([a, r, LIFT_Z, PLACE_TILT]) is None: return False, "Cup is unreachable"
        if not self.carry(a, r, LIFT_Z, PLACE_TILT): return False, "Cup is unreachable"
        self.run(.4)
        if not self.holding(): self.tube = None; return False, "Dropped during transport"
        self.goto([a, r, LIFT_Z - .07, PLACE_TILT], 1); self.release(.07); return True, "Released inside the cup opening and retracted; verify with find or look"

    def place(self, x, y):
        """Place the held tube upright on the table at (x,y)"""
        if not self.holding(): return False, "Gripper is empty"
        p = np.array([x, y], float); a, r = np.arctan2(*(p - BASE)[::-1]), np.hypot(*(p - BASE))
        if not .26 < r < .38: return False, "Invalid distance: (x,y) must be 0.26-0.38 m from (0.0388,0)"
        if np.linalg.norm(p - self.mug) < .1: return False, "Too close to cup; keep at least 0.1 m away"
        self.stage = "4 place"; a -= self.sign * (SIDE - .001) / r
        if not self.carry(a, r, GRAB_Z + .004, 0): return False, "Unreachable"
        self.release(.06); return True, "Placed and retracted"

    def look(self, cam="overhead"):
        """Capture a photo to output/claude_look.png"""
        if cam not in ("overhead", "wrist"): raise ValueError("cam must be overhead or wrist")
        if cam == "overhead" and not self.holding() and self.pose is not None: self.home()
        im = self.overhead() if cam == "overhead" else self.wrist(); f = paths.out("claude_look.png"); cv2.imwrite(str(f), im); return True, str(f)

    def task(self):
        """Fixed workflow: find -> align -> pick -> place_in_cup"""
        ok, out = self.find()
        if out["cylinder"] is None: return "Tube not visible to overhead camera"
        for step in (self.align, self.pick, self.place_in_cup):
            ok, msg = step()
            if not ok: return msg
        return "Success" if R.in_mug(self.m, self.d) else "Not placed in the cup"


PROMPT = """Control a desktop SO-101 arm to complete the user task. The table has an upright green tube (height 0.148 m, diameter 0.027 m) and a cup (height about 0.095 m).
Units are meters. Origin at the robot base, x forward, y left, table z=0. The rotation axis is at (0.0388,0).

Reply with exactly one JSON object and nothing else:
{"say": "One English sentence explaining what you see and why you chose this step", "tool": "tool name", "args": {parameters}}
After execution, the program returns the actual result; then choose the next step. Do not guess results.

Tools:
- find {}: Retract the arm, locate tube and cup overhead, and return positions. cylinder=null means invisible; in_cup indicates the tube is in the cup; reachable indicates a possible side grasp.
  Unavailable while holding the tube. Each find invalidates previous alignment.
- align {}: Move in front of the tube and align using wrist-camera feedback; return the precise position. Run find first.
- pick {}: Grasp and lift the tube, automatically aligning first if needed.
- place_in_cup {}: Place the held tube in the cup.
- place {"x": 0.33, "y": 0.05}: Place the tube upright on the table, 0.26-0.38 from the rotation axis and at least 0.1 from the cup.
- look {"cam": "overhead"}: Capture a photo. overhead is the overhead camera; wrist is the wrist camera.
- done {"success": true, "summary": "Result summary"}: Finish. Verify the result with find or look before declaring success.
  If the task is impossible or repeatedly fails, set success=false and explain why. Do not claim success.

When a tool returns ok=false, read msg before choosing to find again, try another approach, or stop."""


class TubeTools:
    """Expose TubeSim tools to Claude"""
    NAMES = "find", "align", "pick", "place_in_cup", "place", "look"

    def __init__(self, sim): self.s = sim

    def call(self, tool, args):
        if tool not in self.NAMES: raise ValueError(f"Unknown tool {tool}")
        ok, out = getattr(self.s, tool)(**args)
        if tool == "look": return "See attached image", out
        return ({"ok": True, **out} if isinstance(out, dict) else {"ok": ok, "msg": out}), None

    def look(self): return self.call("look", {})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--yolo", help="Overhead-camera YOLO model file"); ap.add_argument("--wrist-yolo", help="Wrist-camera YOLO model file"); ap.add_argument("--cls", help="Tube class name; default green_cylinder"); ap.add_argument("--conf", type=float, default=.4)
    ap.add_argument("--noise", type=float, default=15, help="Injected coarse localization error in mm"); ap.add_argument("--no-servo", action="store_true")
    ap.add_argument("--task", help="Describe a task for Claude to plan; run once"); ap.add_argument("--model", default="sonnet", help="Claude model for --task: sonnet / opus / haiku")
    ap.add_argument("--view", action="store_true"); ap.add_argument("--no-video", action="store_true"); ap.add_argument("--out", default=str(paths.OUT / "pick_tube.mp4")); o = ap.parse_args()
    paths.OUT.mkdir(exist_ok=True); sim = TubeSim(Detector(o.yolo, o.conf, o.cls), o.view, None if o.no_video else o.out, Detector(o.wrist_yolo, o.conf, o.cls)); sim.teach(); sim.dice = rng = np.random.default_rng(o.seed); sim.noise, sim.use_servo = o.noise / 1000, not o.no_servo; wins = 0
    if o.task:
        from claude_brain import run_task
        tube = sim.free_spot(rng); sim.reset(tube); sim.log = []; ok, msg = run_task(None, o.task, o.model, tools=TubeTools(sim), prompt=PROMPT)
        b = sim.d.body("tube"); up = np.rad2deg(np.arccos(np.clip(b.xmat[8], -1, 1)))
        print(f"Claude verdict:{'Success' if ok else 'Failure'}  {msg}\nSimulation ground truth: tube at ({b.xpos[0]:.4f}, {b.xpos[1]:.4f}), {'upright' if up < 10 else f'tilted {up:.0f} degrees'}, {'inside' if R.in_mug(sim.m, sim.d) else 'outside'}the cup"); o.trials = 0
    for i in range(o.trials):
        tube = sim.free_spot(rng); sim.reset(tube); sim.log = []; res = sim.task(); wins += res == "Success"
        print(f"{i:3d} Tube at ({tube[0] * 1000:.0f}, {tube[1] * 1000:.0f}) mm: {res}   Error in mm: overhead localization / before grasp = {' / '.join(f'{v:.1f}' for v in sim.log)}", flush=True)
    if sim.out: sim.out.release(); print("Video:", o.out)
    if sim.viewer: sim.viewer.close()
    if o.trials: print(f"Success rate {wins}/{o.trials}")
