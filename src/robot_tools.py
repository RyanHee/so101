"""Robot tools for language models, modeled on Fast-RUA look / find / measure / goto.

    from robot_tools import Robot
    robot = Robot(view=True)              # resume=True continues the saved scene
    red = robot.find("red cube")[0]
    print(robot.measure(red)); print(robot.pick(red)); print(robot.place(0.2, 0.05))

Tools use only cameras and joint readings, without simulation ground truth, so the interface can also serve real hardware.
Units: meters and degrees. Origin at the base, x forward, y left, z up, table z=0.
"""
from pathlib import Path
import functools, time
import cv2, mujoco, mujoco.viewer, numpy as np
import pick_cube as P, paths

REACH = (0.11, 0.24)                            # Reachable distance from the base axis with the gripper pointing down
COLORS = ((10, "red"), (22, "orange"), (35, "yellow"), (85, "green"), (130, "blue"), (165, "purple"), (181, "red"))


def traced(fn):
    """Robot(trace=True) logs tool arguments, internal steps, results, and duration"""
    @functools.wraps(fn)
    def wrap(self, *args, **kw):
        if not self.trace: return fn(self, *args, **kw)
        show = lambda v: f"{v['color']}@{v['pixel']}" if isinstance(v, dict) and "contour" in v else \
            "[" + ", ".join(map(show, v)) + "]" if isinstance(v, list) else f"{v:.4g}" if isinstance(v, float) else str(v)
        call = ", ".join([show(a) for a in args] + [f"{k}={show(v)}" for k, v in kw.items()])
        self._log(f"{fn.__name__}({call})"); self._depth += 1; t = time.time()
        try: out = fn(self, *args, **kw); self._log(f"=> {show(out)}  [{time.time() - t:.1f}s]"); return out
        finally: self._depth -= 1
    return wrap


class Robot:
    def _log(self, text):
        if self.trace: print("      " + "   " * self._depth + text, flush=True)

    def __init__(self, view=False, slow=1.0, seed=0, resume=False, trace=False, yolo="cube_seg.pt"):
        self.trace, self._depth = trace, 0
        from ultralytics import YOLO
        self._s = s = P.Sim(); s.yolo = YOLO(P.weights(yolo)); s.teach([0.06, 0.035])
        s.color = s.target = s.e = None
        self._frames, detect = 0, s.detect      # Count frames processed by YOLO
        def counted(img): self._frames += 1; return detect(img)
        s.detect = counted
        s.reset(np.random.default_rng(seed))    # Randomly place red, green, and blue cubes
        for n, c in zip(P.CUBES, ([.9, .1, .1, 1], [.1, .75, .1, 1], [.1, .2, .9, 1])):
            s.m.geom_rgba[s.m.body(f"cube_{n}").geomadr[0]] = c
        if resume:
            z = np.load(paths.OUT / "scene_state.npz")
            s.d.qpos[:], s.d.qvel[:], s.d.ctrl[:] = z["qpos"], z["qvel"], z["ctrl"]
            mujoco.mj_forward(s.m, s.d)
        if view: s.viewer, s.slow = mujoco.viewer.launch_passive(s.m, s.d), slow

    def save(self):
        """Save the scene for the next Robot(resume=True) session"""
        d = self._s.d; np.savez(paths.out("scene_state.npz"), qpos=d.qpos, qvel=d.qvel, ctrl=d.ctrl)

    def close(self):
        if self._s.viewer: self._s.viewer.close()

    # ---------------- Perception
    @traced
    def look(self, name="look", cam="global_cam"):
        """Save a photo under output/ and return its path. cam: global_cam (overhead) or wrist_cam (gripper)"""
        f = paths.out(f"{name}.png")
        f.write_bytes(cv2.imencode(".png", self._s.image(cam)[..., ::-1])[1])
        return str(f)

    @traced
    def find(self, desc="cube"):
        """Find cubes using the global camera and YOLO-seg. desc may include a color such as "red cube". Return a list sorted by confidence.
        Call home() first to move the arm out of view."""
        img = self._s.image("global_cam"); hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV); out = []
        for c in self._s.detect(img):
            m = np.zeros(hsv.shape[:2], np.uint8); cv2.drawContours(m, [c], -1, 1, -1)
            h, sat, v = np.median(hsv[m > 0], 0)
            name = "black" if v < 50 else "white" if sat < 50 else next(n for lim, n in COLORS if h < lim)
            x, y, w, hh = cv2.boundingRect(c)
            out.append({"color": name, "pixel": (int(x + w / 2), int(y + hh / 2)), "contour": c})
        want = ({n for _, n in COLORS} | {"black", "white"}) & set(desc.lower().split())
        return [o for o in out if not want or o["color"] in want]

    @traced
    def measure(self, obj, top_z=0.02):
        """Convert find() results to center, orientation, and side length. RGB only, so specify top height:
        top_z=0.02 for a cube on the table, top_z=0.04 for one stacked on another cube"""
        w = np.array([self._s.pixel_to_plane(p, top_z) for p in cv2.boxPoints(cv2.minAreaRect(obj["contour"]))])
        x, y = w.mean(0); e, e2 = w[1] - w[0], w[2] - w[1]; r = np.hypot(x - 0.0388, y)
        return {"x": round(float(x), 4), "y": round(float(y), 4), "z": round(top_z - 0.01, 4),
                "yaw": round(float(np.rad2deg(np.arctan2(e[1], e[0])) % 90), 1),
                "size": round(float((np.linalg.norm(e) + np.linalg.norm(e2)) / 2), 4),
                "reachable": bool(REACH[0] <= r <= REACH[1])}

    @traced
    def state(self):
        """Grasp-point position and holding status (inferred from incomplete gripper closure)"""
        s = self._s; R = s.d.xmat[s.grip].reshape(3, 3); p = s.d.xpos[s.grip] + R @ P.TCP
        g = float(s.d.qpos[s.m.joint("gripper").qposadr[0]])
        return {"xyz": [round(float(v), 4) for v in p], "gripper": round(g, 2),
                "holding": bool(s.d.ctrl[5] < 0 and g > -0.1)}

    # ---------------- Actions
    @traced
    def home(self):
        """Retract to the side to clear the global camera view"""
        self._s.stage, self._s.target = "home", None; self._s.move(P.HOME, 1.2)

    def _yaw(self, x, y, yaw):                  # Cubes are equivalent every 90 degrees; minimize wrist rotation
        base = np.arctan2(y, x - 0.0388)
        return min((np.deg2rad(yaw) + k * np.pi / 2 for k in range(-4, 5)), key=lambda a: abs(a - base))

    @traced
    def goto(self, x, y, z, yaw=0.0, sec=1.0):
        """Move the grasp point to (x,y,z), fingers downward. Return False without moving if unreachable"""
        self._s.stage = "goto"; self._pose = np.array([x, y, z, self._yaw(x, y, yaw)])
        return self._s.goto(self._pose, sec)

    @traced
    def gripper(self, open):
        """True opens, False closes"""
        self._s.d.ctrl[5] = P.OPEN if open else P.CLOSE
        for _ in range(30): self._s.run(0.02)

    @traced
    def align(self, obj):
        """Move above a cube on the table and align using the wrist camera. Return precise {x, y, yaw} (more accurate than measure), or None on failure.
        The gripper must be empty. Align the lower cube before stacking to determine placement."""
        s = self._s; m = self.measure(obj); h0 = s.refs[0][0]; s.target = s.e = None
        self.gripper(True)
        if not self.goto(m["x"], m["y"], h0, m["yaw"], 1.5): return None
        pose = self._pose; s.color = "cube"
        try:
            for h, ref, Jinv, ref_c in s.refs:
                if h != h0: pose[2] += h - h0; s.goto(pose, 0.5)
                s.near, s.target, s.stage = ref[:2], ref_c, f"2 servo @{h * 1000:.0f}mm"
                n, p0 = self._frames, pose.copy(); pose, ok = s.servo("cube", pose, ref, Jinv); d = pose - p0
                self._log(f"Visual alignment at height {h * 1000:.0f}mm: wrist camera + YOLO processed {self._frames - n} frames,"
                          f"correction x{d[0] * 1000:+.1f} y{d[1] * 1000:+.1f} mm, rotate {np.rad2deg(d[3]):+.1f} degrees,{'aligned' if ok else 'not aligned'}")
                if not ok: return None
        finally: s.color = s.target = None
        self._pose = pose
        return {"x": round(float(pose[0]), 4), "y": round(float(pose[1]), 4), "yaw": round(float(np.rad2deg(pose[3])), 1)}

    @traced
    def pick(self, obj):
        """Pick a cube on the table: align, descend and grip, then lift. Return (success, explanation)"""
        if self.align(obj) is None: return False, "Unreachable or wrist-camera alignment failed"
        s = self._s; pose = self._pose; s.stage = "3 grasp"; pose[2] = 0.01
        self._log("Descend to z=0.010"); s.goto(pose, 0.8); self.gripper(False)
        for h in (0.08, 0.065, 0.05):           # Reduce lift height for distant targets
            pose[2] = h
            if s.goto(pose, 1.0): self._log(f"Lift to z={h}"); break
        return (True, "Grasped") if self.state()["holding"] else (False, "Empty grasp")

    @traced
    def place(self, x, y, z=0.0, yaw=0.0):
        """Place the held cube at (x,y). z is support height: table 0, one cube 0.02. Return (success, explanation)"""
        if not self.state()["holding"]: return False, "The gripper is empty"
        a = self._yaw(x, y, yaw); off = 0.0037    # Compensate the measured 3.7 mm net offset caused by fixed-finger contact and release motion
        tx, ty, yd = x + off * np.cos(a), y + off * np.sin(a), np.rad2deg(a)
        up = next((h for h in (z + 0.06, z + 0.045, z + 0.035) if self.goto(tx, ty, h, yd, 3.0)), None)  # Limited lift height at long reach
        if up is None or not self.goto(tx, ty, z + 0.011, yd, 1.5): return False, "Unreachable"
        self.gripper(True); self.goto(tx, ty, up, yd, 0.8)
        return True, "Placed"
