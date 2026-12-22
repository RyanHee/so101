"""SO-101 simulated cube picking: global-camera localization, move above target, wrist-camera visual servoing, then grasp.
python src/pick_cube.py --view               # Show the 3D window and both camera views
python src/pick_cube.py --view --slow 3      # Slow down by 3x to inspect fine alignment
python src/pick_cube.py --trials 30          # Run headless and report success rate
python src/pick_cube.py --trials 30 --no-servo   # Control: grasp directly without fine alignment
Add --yolo to use YOLO-seg (run make_dataset.py and train_yolo.py first), with random cube colors
"""
import argparse, time
from pathlib import Path
import cv2, mujoco, mujoco.viewer, numpy as np
import paths

XML = paths.ROBOT / "scene_cubes.xml"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
CUBES = ["red", "green", "blue"]
HUE = {"red": [(0, 8), (172, 180)], "green": [(50, 70)], "blue": [(105, 130)]}
HOME = np.array([1.7, -1.6, 1.5, 0.9, 0.0])     # Retract to the side to clear the global camera
OPEN, CLOSE = 0.6, -0.17
CUBE = 0.02
TCP = np.array([0.006, 0.0, -0.097])            # Grasp point in gripper coordinates, between the fingers near their tips


weights = paths.model                           # Find model at the given path, then under models/


class Sim:
    ik_tol = 5e-4, 0.02                         # IK tolerances: position (meters), orientation (radians)
    def __init__(self, model=None):
        self.m = model or mujoco.MjModel.from_xml_path(str(XML))
        self.m.actuator_forcerange[self.m.actuator("gripper").id] = [-1, 1]   # Full force is unnecessary for an 8 g cube
        self.d = mujoco.MjData(self.m)
        self.ik_d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, 480, 640)
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in ARM])
        self.dadr = np.array([self.m.joint(j).dofadr[0] for j in ARM])
        self.range = np.array([self.m.joint(j).range for j in ARM])
        self.grip = self.m.body("gripper").id
        self.viewer, self.slow = None, 1.0
        self.yolo, self.near, self.global_c = None, None, None    # near: previous-frame cube center, used to track one target among multiple cubes
        self.yaw_err, self.e = 20.0, None       # yaw_err: random initial angular error range in degrees; e: current image error for display
        self.rough, self.rough_rng = 0.0, np.random.default_rng(5)
        self.tol = np.array([1.5, 1.5, 1.5, 2.0])                 # Convergence thresholds: pixels, pixels, pixels, angle (rad*100)
        self.stage, self.color, self.target = "", None, None      # Used only for display annotations

    def reset(self, rng):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = HOME
        self.d.ctrl[:5], self.d.ctrl[5] = HOME, OPEN
        pts = []
        while len(pts) < len(CUBES):            # Random positions at least 6 cm apart
            r, a = rng.uniform(0.13, 0.22), rng.uniform(-0.8, 0.8)   # Reachable range for vertical grasping
            p = np.array([0.0388 + r * np.cos(a), r * np.sin(a)])
            if all(np.linalg.norm(p - q) > 0.06 for q in pts):
                pts.append(p)
        for name, p in zip(CUBES, pts):
            yaw = rng.uniform(-np.pi, np.pi)
            adr = self.m.joint(self.m.body(f"cube_{name}").jntadr[0]).qposadr[0]
            self.d.qpos[adr:adr + 7] = [*p, 0.011, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            if self.yolo:                       # YOLO mode: random colors demonstrate color independence
                self.m.geom_rgba[self.m.body(f"cube_{name}").geomadr[0]] = [*rng.uniform(0.05, 1, 3), 1]
        self.run(0.5)

    def run(self, sec):
        n = round(sec / self.m.opt.timestep)
        if not self.viewer:
            for _ in range(n): mujoco.mj_step(self.m, self.d)
            return
        while n > 0:                            # Window mode: play in real time (with optional slowdown) and refresh camera views
            k = min(n, round(0.04 / self.m.opt.timestep)); n -= k; t0 = time.perf_counter()
            for _ in range(k): mujoco.mj_step(self.m, self.d)
            self.viewer.sync(); self.show_cameras()
            time.sleep(max(0, k * self.m.opt.timestep * self.slow - (time.perf_counter() - t0)))

    def show_cameras(self):
        """Left: global camera; right: wrist camera. Green = raw contour, purple = cleaned contour, white = taught target appearance."""
        g, w = self.image("global_cam"), self.image("wrist_cam")
        if self.color:
            for im, c in ((g, self.global_c), (w, self.find(w, self.color, self.near))):
                if c is not None:
                    cv2.drawContours(im, [c], -1, (0, 255, 0), 2)
                    if im is w: cv2.drawContours(im, [self.clean(c)], -1, (255, 0, 255), 2)
        if self.target is not None: cv2.drawContours(w, [self.target], -1, (255, 255, 255), 2)
        for im, t in ((g, "global_cam"), (w, f"wrist_cam  {self.stage}")):
            cv2.putText(im, t, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(im, t, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        if self.e is not None and self.stage.startswith("2"):
            t = f"angle error {np.rad2deg(self.e[3] / 100):+.1f} deg   wrist_roll {np.rad2deg(self.d.qpos[self.qadr[4]]):+.0f} deg"
            cv2.putText(w, t, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(w, t, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        self.frame = np.hstack([g, w])[..., ::-1]
        cv2.imshow("cameras", self.frame); cv2.waitKey(1)

    def image(self, cam):
        self.r.update_scene(self.d, camera=cam)
        return self.r.render().copy()

    # ---- find: return target cube contour using YOLO-seg or color segmentation; subsequent steps are identical
    def detect(self, rgb):
        """YOLO-seg -> all cube contours in descending confidence order"""
        r = self.yolo.predict(rgb[..., ::-1], imgsz=640, conf=0.5, retina_masks=True, verbose=False)[0]
        if r.masks is None: return []
        out = []
        for k in r.masks.data.cpu().numpy().astype(np.uint8):
            cs, _ = cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cs: out.append(max(cs, key=cv2.contourArea))
        return out

    def roughen(self, c):
        """Experiment: simulate poor masks with edge variation of about self.rough pixels and a missing section in 30% of frames"""
        r = self.rough_rng; m = np.zeros((480, 640), np.uint8); cv2.drawContours(m, [c], -1, 1, -1)
        sd = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
        n = cv2.GaussianBlur(r.normal(size=m.shape).astype(np.float32), (0, 0), 6)
        m = (sd + self.rough * n / n.std() > 0).astype(np.uint8)
        if r.random() < 0.3:
            p = c[r.integers(len(c))][0]
            cv2.circle(m, (int(p[0]), int(p[1])), int(0.18 * np.sqrt(cv2.contourArea(c))), 0, -1)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return max(cs, key=cv2.contourArea) if cs else None

    def find(self, rgb, color, near=None):
        c = self.find_raw(rgb, color, near)
        return self.roughen(c) if self.rough and c is not None and cv2.contourArea(c) > 2000 else c

    def find_raw(self, rgb, color, near=None):
        if self.yolo:
            cs = self.detect(rgb)
            if not cs: return None
            if near is None: return max(cs, key=cv2.contourArea)
            return min(cs, key=lambda c: np.linalg.norm(c.reshape(-1, 2).mean(0) - near))
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in HUE[color]:
            mask |= cv2.inRange(hsv, (lo, 120, 50), (hi, 255, 255))
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return max(cs, key=cv2.contourArea) if cs else None

    # ---- measure: intersect pixel rays with the cube top at z=CUBE (RGB only)
    def pixel_to_plane(self, uv, z, cam="global_cam"):
        c = self.m.camera(cam).id
        h, w = 480, 640
        f = h / 2 / np.tan(np.deg2rad(self.m.cam_fovy[c]) / 2)
        ray = np.array([(uv[0] - (w - 1) / 2) / f, -(uv[1] - (h - 1) / 2) / f, -1.0])   # MuJoCo cameras look along -z with y up
        R, t = self.d.cam_xmat[c].reshape(3, 3), self.d.cam_xpos[c]
        v = R @ ray
        return (t + (z - t[2]) / v[2] * v)[:2]

    def measure(self, contour):
        box = cv2.boxPoints(cv2.minAreaRect(contour))
        w = np.array([self.pixel_to_plane(p, CUBE) for p in box])
        e = w[1] - w[0]
        return w.mean(0), np.arctan2(e[1], e[0])

    # ---- IK: damped least squares with position (3) and downward fingers aligned to yaw (3)
    def ik(self, pos, yaw, q0):
        m, d = self.m, self.ik_d
        d.qpos[:] = self.d.qpos
        close = np.array([np.cos(yaw), np.sin(yaw), 0]); up = np.array([0, 0, 1.0])
        R_t = np.stack([close, np.cross(up, close), up], 1)
        q = q0.copy()
        for _ in range(300):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            R = d.xmat[self.grip].reshape(3, 3); p = d.xpos[self.grip] + R @ TCP
            ep = pos - p
            er = 0.5 * sum(np.cross(R[:, i], R_t[:, i]) for i in range(3))
            if np.linalg.norm(ep) < self.ik_tol[0] and np.linalg.norm(er) < self.ik_tol[1]:
                return q
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, jr, p, self.grip)
            J = np.vstack([jp, 0.1 * jr])[:, self.dadr]; e = np.r_[ep, 0.1 * er]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.range[:, 0], self.range[:, 1])
        return None

    def move(self, q, sec=1.0):                 # Smooth joint-space interpolation
        q0 = self.d.ctrl[:5].copy(); n = int(sec / 0.02)
        for i in range(1, n + 1):
            s = i / n; s = s * s * (3 - 2 * s)
            self.d.ctrl[:5] = q0 + s * (q - q0); self.run(0.02)
        for _ in range(10): self.run(0.02)

    # ======== Stage 2: wrist-camera image-based visual servoing (IBVS) ========
    def seed(self, xy):
        return np.array([-np.arctan2(xy[1], xy[0] - 0.0388), 0.0, 0.3, 1.2, 0.0])

    @staticmethod
    def clean(c):
        """Clean rough masks with opening, fill small gaps with closing, then take the convex hull (cubes are convex)."""
        x, y, w, h = cv2.boundingRect(c); pad = 30
        m = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
        cv2.drawContours(m, [c - [x - pad, y - pad]], -1, 1, -1)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.2 * min(w, h))),) * 2)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs: return c
        return cv2.convexHull(max(cs, key=cv2.contourArea)) + [x - pad, y - pad]

    def feature(self, color):
        """Wrist image -> [center u, center v, size, angle], primarily corresponding to lateral/forward/height/yaw motion."""
        c = self.find(self.image("wrist_cam"), color, self.near)
        if c is None or cv2.contourArea(c) < 100: return None
        c = self.clean(c); M = cv2.moments(c)
        self.near = np.array([M["m10"], M["m01"]]) / M["m00"]
        # Rectify the oblique camera view to overhead using the fixed pitch before measuring angle
        p = c.reshape(-1, 2).astype(float); f = 240 / np.tan(np.deg2rad(61) / 2)
        ray = np.c_[(p[:, 0] - 319.5) / f, -(p[:, 1] - 239.5) / f, -np.ones(len(p))] @ self.R_tilt.T
        flat = (ray[:, :2] / -ray[:, 2:]).astype(np.float32)
        ang = np.deg2rad(cv2.minAreaRect(flat * 1000)[2])
        return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"], np.sqrt(M["m00"]), ang * 100])

    @staticmethod
    def feat_err(f, ref):
        e = f - ref
        e[3] = (e[3] / 100 + np.pi / 4) % (np.pi / 2) * 100 - np.pi / 4 * 100   # Cube orientations are equivalent every 90 degrees
        return e

    def feature_avg(self, color, n=10):
        """Hold still during teaching and average several frames"""
        fs = []
        for _ in range(n): fs.append(self.feature(color)); self.run(0.02)
        return fs[0] + np.mean([self.feat_err(f, fs[0]) for f in fs], 0)

    def goto(self, pose, sec):
        """pose = [x, y, z, yaw], target grasp pose with fingers always pointing down"""
        q = self.ik(pose[:3], pose[3], self.d.ctrl[:5].copy())
        if q is None: q = self.ik(pose[:3], pose[3], self.seed(pose))
        if q is None: return False
        if sec: self.move(q, sec)
        else: self.d.ctrl[:5] = q
        return True

    def teach(self, heights):
        """Teaching: place the cube at the correct relative position and record the expected wrist-camera appearance,
        then move the gripper slightly to measure image change versus gripper motion (image Jacobian). The same procedure applies to real hardware."""
        self.R_tilt = self.m.cam_mat0[self.m.camera("wrist_cam").id].reshape(3, 3)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = HOME; self.d.ctrl[:5], self.d.ctrl[5] = HOME, OPEN
        for name, p in zip(CUBES, [(0.24, 0), (0.1, 0.3), (0.1, -0.3)]):
            adr = self.m.joint(self.m.body(f"cube_{name}").jntadr[0]).qposadr[0]
            self.d.qpos[adr:adr + 3] = [*p, 0.01]
        self.run(0.3); self.refs = []; self.near = None
        # Determine the fixed camera orientation relative to the downward gripper
        self.goto([0.24, 0, heights[0], 0], 1.5)
        self.R_tilt = self.d.cam_xmat[self.m.camera("wrist_cam").id].reshape(3, 3).copy()
        for h in heights:
            base = np.array([0.24, 0, h, 0.0]); self.goto(base, 0.5); ref = self.feature_avg("red")
            ref_c = self.clean(self.find_raw(self.image("wrist_cam"), "red", self.near)); J = np.zeros((4, 4))
            for i, step in enumerate([0.004, 0.004, 0.004, np.deg2rad(6)]):
                fs = []
                for s in (1, -1):
                    p = base.copy(); p[i] += s * step; self.goto(p, 0.3); fs.append(self.feature_avg("red"))
                J[:, i] = self.feat_err(fs[0], fs[1]) / (2 * step)
            self.refs.append((h, ref, np.linalg.inv(J), ref_c))

    def servo(self, color, pose, ref, Jinv, gain=0.25, timeout=4.0):
        """Every 50 ms, measure image error and make a small gripper-frame correction until the taught appearance is matched."""
        N = 10; errs, poses, lost = [], [], 0
        for _ in range(int(timeout / 0.05)):
            f = self.feature(color)
            if f is None:                       # Wait on an occasional missed detection; give up after 10 consecutive misses
                lost += 1
                if lost > 10: return pose, False
                self.run(0.05); continue
            lost = 0; e = self.feat_err(f, ref); self.e = e; errs.append(e); poses.append(pose.copy())
            # Average errors over the latest N frames to reduce jitter; also average their poses when stopping
            if len(errs) >= N and np.all(np.abs(np.mean(errs[-N:], 0)) < self.tol):
                pose = np.mean(poses[-N:], 0); self.goto(pose, 0.1); return pose, True
            d = -gain * Jinv @ e
            d[:3] = np.clip(d[:3], -0.004, 0.004); d[3] = np.clip(d[3], -0.1, 0.1)
            c, s = np.cos(pose[3]), np.sin(pose[3])
            new = pose + [c * d[0] - s * d[1], s * d[0] + c * d[1], d[2], d[3]]
            new[2] = max(new[2], 0.02)
            if self.goto(new, 0): pose = new
            self.run(0.05)
        return pose, False

    def tcp_err(self, color):
        R = self.d.xmat[self.grip].reshape(3, 3); b = self.d.body(f"cube_{color}")
        e = np.linalg.norm((self.d.xpos[self.grip] + R @ TCP - b.xpos)[:2]) * 1000
        Rb = b.xmat.reshape(3, 3)
        a = np.arctan2(R[1, 0], R[0, 0]) - np.arctan2(Rb[1, 0], Rb[0, 0])
        return e, abs(np.rad2deg((a + np.pi / 4) % (np.pi / 2) - np.pi / 4))

    def pick(self, color, rng, noise, use_servo):
        # ---- Stage 1: coarse global-camera localization
        self.color, self.target, self.stage, self.e = color, None, "1 coarse move", None
        img = self.image("global_cam"); self.near = None
        if self.yolo:                           # Pick the highest-confidence target; color is used only for later ground-truth checks
            cs = self.detect(img); c = cs[0] if cs else None
        else: c = self.find(img, color)
        if c is None: return "Target not visible to global camera", None, None
        self.global_c = c; xy, yaw = self.measure(c)
        if self.yolo: color = min(CUBES, key=lambda n: np.linalg.norm(self.d.body(f"cube_{n}").xpos[:2] - xy))
        a = rng.uniform(0, 2 * np.pi)           # Add error to simulate calibration inaccuracies or detection offsets
        xy = xy + noise * np.array([np.cos(a), np.sin(a)]); dyaw = rng.uniform(-1, 1) * np.deg2rad(self.yaw_err)
        base = -self.seed(xy)[0]                # Cube orientations repeat every 90 degrees; minimize wrist rotation
        yaw = min((yaw + k * np.pi / 2 for k in range(-4, 5)), key=lambda y: abs(y - base))
        yaw += dyaw
        h0 = self.refs[0][0]
        pose = np.array([*xy, h0, yaw])
        if not self.goto(pose, 1.5): return "No IK solution", None, None
        self.near = self.refs[0][1][:2]         # Choose the cube closest to the expected taught position
        before = self.tcp_err(color); self.log_img = [self.image("wrist_cam")]
        # ---- Stage 2: wrist-camera closed-loop refinement at high and low positions
        if use_servo:
            for h, ref, Jinv, ref_c in self.refs:
                if h != h0:
                    pose[2] += h - h0; self.goto(pose, 0.5); self.near = ref[:2]
                self.target, self.stage = ref_c, f"2 servo @{h * 1000:.0f}mm"
                pose, ok = self.servo(color, pose, ref, Jinv)
                if not ok: return "Servo did not converge", before, self.tcp_err(color)
        after = self.tcp_err(color); self.log_img.append(self.image("wrist_cam"))
        # ---- Stage 3: final straight descent, close, and lift
        self.target, self.stage = None, "3 descend + grasp"
        pose[2] = 0.01; self.goto(pose, 0.8)
        self.d.ctrl[5] = CLOSE
        for _ in range(30): self.run(0.02)
        pose[2] = 0.08; self.goto(pose, 1.0); self.run(0.5)
        return ("Success" if self.d.body(f"cube_{color}").xpos[2] > 0.04 else "Failed to lift"), before, after


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=15, help="Coarse localization error in mm")
    ap.add_argument("--no-servo", action="store_true"); ap.add_argument("--view", action="store_true")
    ap.add_argument("--yolo", nargs="?", const="cube_seg.pt", help="Use YOLO-seg instead of color segmentation; optional model file (default cube_seg.pt)")
    ap.add_argument("--yaw-err", type=float, default=20, help="Random initial angular error within plus/minus this many degrees; recommended maximum 40")
    ap.add_argument("--rough", type=float, default=0, help="Add wrist-camera mask roughness in pixels, e.g. 4")
    ap.add_argument("--slow", type=float, default=1, help="Viewer slowdown factor")
    ap.add_argument("--save", action="store_true", help="Save first-trial camera images")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed); sim = Sim(); wins = 0; sim.rough, sim.yaw_err = a.rough, a.yaw_err
    if a.yolo:
        from ultralytics import YOLO
        sim.yolo = YOLO(weights(a.yolo))
    sim.teach([0.06, 0.035])                    # Two alignment heights: 6 cm, then 3.5 cm
    if a.view: sim.viewer, sim.slow = mujoco.viewer.launch_passive(sim.m, sim.d), a.slow
    for i in range(a.trials):
        sim.reset(rng); color = CUBES[i % 3]; g = sim.image("global_cam")
        res, b, f = sim.pick(color, rng, a.noise / 1000, not a.no_servo); wins += res == "Success"
        if a.save and i == 0:
            cv2.imwrite(str(paths.out("views.png")), np.hstack([g, *sim.log_img])[..., ::-1])
        fmt = lambda e: "-" if e is None else f"{e[0]:5.1f}mm {e[1]:4.1f}°"
        print(f"{i:3d} {color:6s} {res}   Error after approach {fmt(b)}  ->  Error before grasp {fmt(f)}", flush=True)
    print(f"Success rate {wins}/{a.trials}")
    if sim.viewer: sim.viewer.close()
