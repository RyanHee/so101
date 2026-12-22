"""SO-101 nut fastening: grasp a hex nut on the table and tighten it onto a stud for 3 turns, using YOLO-seg for detection and alignment.
python src/screw_nut.py --view               # Show the 3D window and both camera views
python src/screw_nut.py --view --task "Tighten the nut onto the stud for 3 turns" # Let Claude plan and call tools
python src/screw_nut.py --trials 20          # Run headless and report success rate
python src/screw_nut.py --trials 20 --disturb 5 # Inject up to 5 mm and 15 degrees of error after each return stroke
python src/screw_nut.py --trials 20 --disturb 5 --no-align # Control: no realignment during fastening
Generate nut_seg.pt with make_nut_dataset.py and train_yolo.py.

Workflow: overhead localization, wrist-camera stud alignment and position storage, nut position/hex-heading alignment, grasp, and place on stud
     Then turn clockwise, release/lift/return, realign with YOLO, regrip, and continue until 3 turns
Each step is a logged tool call; see NutTools.
Tools never read simulation ground truth. Logs marked "ground truth" are for humans only and are not sent to Claude.
Simplified threads engage only when aligned and turning clockwise; each turn advances one pitch with friction. Gripping and slipping use real contacts.
"""
import argparse
from pathlib import Path
import cv2, mujoco, mujoco.viewer, numpy as np
import pick_cube as P, screw_bolt as S
from robot_tools import Robot, traced
import paths

PITCH, MAX_TURNS = 0.0015, 5                    # M10 coarse pitch 1.5 mm; maximum turns (training images cover only this depth)
AF, NUT_H = 0.017, 0.0084                       # Nut width across flats and thickness
BASE_H, TOP, LEAD = 0.008, 0.040, 0.0015        # Base thickness, stud top height, and lead-in chamfer length before thread contact
GRAB = 0.0076                                   # Grasp height above nut underside. Below 7 mm the nut tilts about 2 degrees
G = mujoco.mjtGeom


def thread_mesh(length, n=48, per=12):
    """Visual right-hand external thread, no collisions; origin at base with a chamfered top"""
    k = int(length / PITCH * per); v, f = [], []
    for j in range(k + 1):
        h = j / k * length
        for i in range(n):
            t = 2 * np.pi * i / n; u = (j / per - i / n) % 1
            r = min(0.0042 + 0.0008 * (1 - abs(2 * u - 1)), 0.0040 + 0.7 * (length - h)); v.append([r * np.cos(t), r * np.sin(t), h])
    for j in range(k):
        for i in range(n): a, b = j * n + i, j * n + (i + 1) % n; f += [[a, b, a + n], [b, b + n, a + n]]
    c = len(v); v += [[0, 0, 0], [0, 0, length]]
    for i in range(n): f += [[c, (i + 1) % n, i], [c + 1, k * n + i, k * n + (i + 1) % n]]
    return np.array(v).ravel(), np.array(f, np.int32).ravel()


def build():
    s = mujoco.MjSpec.from_file(str(P.XML)); w = s.worldbody
    for n in P.CUBES: s.delete(s.body(f"cube_{n}"))
    s.option.iterations, s.option.timestep = 30, 0.002
    s.option.cone, s.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10; s.option.noslip_iterations = 5      # Reduce slow slipping after gripping in simulation
    s.camera("global_cam").fovy = 28            # Zoom the global camera because nuts are smaller than cubes
    low = dict(friction=[0.2, 0.005, 0.0001])
    # Stud fixed on the base. entry is an invisible thread-entry stop that blocks the nut until engagement
    b = w.add_body(name="stud", mocap=True)
    b.add_geom(name="base", type=G.mjGEOM_BOX, size=[0.02, 0.02, BASE_H / 2], pos=[0, 0, BASE_H / 2], rgba=[0.22, 0.27, 0.36, 1])
    tv, tf = thread_mesh(TOP - BASE_H); s.add_mesh(name="thread", uservert=tv, userface=tf)
    b.add_geom(name="rod", type=G.mjGEOM_MESH, meshname="thread", pos=[0, 0, BASE_H], contype=0, conaffinity=0, rgba=[0.85, 0.62, 0.2, 1])
    for n, r, z0, z1 in (("core", 0.0049, BASE_H, TOP - LEAD), ("pilot", 0.0042, TOP - LEAD, TOP), ("entry", 0.0065, TOP - LEAD - 0.001, TOP - LEAD)):
        b.add_geom(name=n, type=G.mjGEOM_CYLINDER, size=[r, (z1 - z0) / 2, 0], pos=[0, 0, (z0 + z1) / 2], group=3, rgba=[0, 1, 0, 0.3], **low)
    # Thread carriage couples angle and height by pitch and holds the nut after engagement
    c = w.add_body(name="carriage", gravcomp=1)
    c.add_joint(name="thread_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=2)
    c.add_joint(name="thread_r", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=0.001, frictionloss=0.03, armature=1e-5)
    c.mass, c.inertia, c.ipos, c.explicitinertial = 0.01, [1e-6] * 3, [0, 0, 0], True
    # Nut origin at bottom center. Six trapezoidal collision prisms leave a central hole
    o = w.add_body(name="nut", pos=[0.2, 0.1, 0]); o.add_freejoint()
    R, ri = AF / 2 / np.cos(np.pi / 6), 0.0053 / np.cos(np.pi / 6)
    for i in range(6):
        a = np.deg2rad([60 * i - 30, 60 * i + 30])
        v = [[r * np.cos(t), r * np.sin(t), z] for z in (0, NUT_H) for r in (ri, R) for t in a]
        s.add_mesh(name=f"nut{i}", uservert=np.array(v).ravel())
        o.add_geom(name=f"nut{i}", type=G.mjGEOM_MESH, meshname=f"nut{i}", mass=0.011 / 6, condim=6, friction=[1, 0.005, 0.0005], rgba=[0.75, 0.77, 0.8, 1])
    o.add_geom(name="mark", type=G.mjGEOM_BOX, size=[0.0012, 0.0008, 0.0002], pos=[0.0072, 0, NUT_H], mass=0, contype=0, conaffinity=0, rgba=[0.9, 0.1, 0.1, 1])
    for k, t, n1, n2, ot in (("lead", mujoco.mjtEq.mjEQ_JOINT, "thread_z", "thread_r", mujoco.mjtObj.mjOBJ_JOINT),
                             ("hold", mujoco.mjtEq.mjEQ_WELD, "nut", "carriage", mujoco.mjtObj.mjOBJ_BODY)):
        e = s.add_equality(name=k, type=t, name1=n1, name2=n2, objtype=ot); e.active = k == "lead"; e.solref = [0.004, 1]
    m = s.compile()
    m.dof_invweight0[m.joint("thread_r").dofadr[0]] = 1; m.eq_solimp[:] = [0.98, 0.999, 0.0005, 0.5, 2]
    m.geom_solref[:, 0] = np.where(m.geom_bodyid == m.body("stud").id, 0.004, m.geom_solref[:, 0])      # Stiffen the stud to prevent the nut from penetrating it
    m.eq_data[m.equality("hold").id, :11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    m.eq_data[m.equality("lead").id, :5] = [0, PITCH / (2 * np.pi), 0, 0, 0]
    return m


class NutSim(S.ScrewSim):
    ik_tol = 5e-5, 0.002                        # Ten times stricter than cube-grasp tolerances
    LOOK = 0.025                                # Gripper lift above grasp height during alignment

    def __init__(self, yolo=None):
        P.Sim.__init__(self, build()); m = self.m
        m.actuator_forcerange[m.actuator("gripper").id] = [-1, 1]; m.geom_solref[m.geom_priority == 1, 0] = 0.004
        self.nut = m.body("nut").id; self.qn = m.jnt_qposadr[m.body("nut").jntadr[0]]
        self.qz, self.qr = (m.joint(n).qposadr[0] for n in ("thread_z", "thread_r"))
        self.entry, self.carriage = m.geom("entry").id, m.body("carriage").id
        self.grasp, self.tol = self.HOLD, np.array([0.6, 0.6, 1.0])      # Convergence thresholds: pixels, pixels, degrees
        if yolo:
            from ultralytics import YOLO
            self.yolo = YOLO(str(P.weights(yolo)))

    def place(self, nut, yaw, stud):
        """Reposition nut and stud, and return the arm home"""
        m, d = self.m, self.d; mujoco.mj_resetData(m, d); m.geom_contype[self.entry] = m.geom_conaffinity[self.entry] = 1
        self.engaged, self.r0, self.last, self.STUD, self.target, self.color, self.global_c = False, 0.0, None, np.array(stud), None, None, None
        d.mocap_pos[0] = [*stud, 0]; m.body_pos[self.carriage] = [*stud, 0]
        d.qpos[self.qadr] = P.HOME; d.ctrl[:5], d.ctrl[5] = P.HOME, S.GRIP_OPEN
        d.qpos[self.qn:self.qn + 7] = [*nut, 0.0002, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def reset(self, rng, settle=True):
        a = rng.uniform(-0.25, 0.25); b = a + rng.choice([-1, 1]) * rng.uniform(0.4, 0.6); r = rng.uniform(0.150, 0.172, 2)
        pt = lambda r, a: np.array([0.0388 + r * np.cos(a), r * np.sin(a)])
        self.place(pt(r[0], b), rng.uniform(-np.pi, np.pi), pt(r[1], a))
        if settle: self.run(0.5)

    # Thread mechanics internal to simulation
    def pose(self):
        """Ground-truth nut bottom center, heading, and tilt in degrees"""
        R = self.d.xmat[self.nut].reshape(3, 3); return self.d.xpos[self.nut].copy(), np.arctan2(R[1, 0], R[0, 0]), np.rad2deg(np.arccos(np.clip(R[2, 2], -1, 1)))

    def thread(self, dt):
        p, yaw, tilt = self.pose(); last, self.last = self.last, yaw
        if self.engaged or last is None: return
        speed = ((yaw - last + np.pi) % (2 * np.pi) - np.pi) / dt
        if p[2] < TOP - LEAD + 0.0004 and np.linalg.norm(p[:2] - self.STUD) < 0.0006 and tilt < 3 and speed < -0.2:
            m, d = self.m, self.d; self.engaged, self.r0, self.z0 = True, yaw, p[2]
            d.qpos[self.qr], d.qpos[self.qz] = yaw, p[2]; m.eq_data[m.equality("lead").id, 0] = p[2] - PITCH * yaw / (2 * np.pi)
            m.geom_contype[self.entry] = m.geom_conaffinity[self.entry] = 0; d.eq_active[m.equality("hold").id] = 1

    # Vision
    def find_raw(self, rgb, color, near=None):
        """YOLO-seg: highest-confidence contour in the requested nut/stud class"""
        r = self.yolo.predict(rgb[..., ::-1], imgsz=640, conf=0.5, retina_masks=True, verbose=False)[0]
        for i, b in enumerate(r.boxes):         # Already sorted by descending confidence
            if r.names[int(b.cls)] == color and r.masks is not None:
                cs, _ = cv2.findContours(r.masks.data[i].cpu().numpy().astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if cs: return max(cs, key=cv2.contourArea)
        return None

    def feature(self, kind):
        """Wrist image -> [center u, center v, hex heading in degrees]"""
        c = self.find(self.image("wrist_cam"), kind)
        if c is None or cv2.contourArea(c) < 300: return None
        c = self.clean(c); M = cv2.moments(c); ang = 0.0; self.size = np.sqrt(M["m00"])
        if kind == "nut":                       # Rectify the oblique image to overhead, then infer orientation from six edges (repeats every 60 degrees)
            p = c.reshape(-1, 2).astype(float); f = 240 / np.tan(np.deg2rad(61) / 2)
            ray = np.c_[(p[:, 0] - 319.5) / f, -(p[:, 1] - 239.5) / f, -np.ones(len(p))] @ self.R_tilt.T
            flat = ray[:, :2] / -ray[:, 2:]; e = np.roll(flat, -1, 0) - flat
            ang = np.rad2deg(np.angle(np.sum(np.hypot(*e.T) * np.exp(6j * np.arctan2(e[:, 1], e[:, 0])))) / 6)
        return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"], ang])

    @staticmethod
    def diff(f, ref): e = f - ref; e[2] = (e[2] + 30) % 60 - 30; return e

    def look(self, kind, n=8):
        """Hold still and average several frames"""
        fs = []
        for _ in range(n): fs.append(self.feature(kind)); self.run(0.02)
        fs = [f for f in fs if f is not None]
        return fs[0] + np.mean([self.diff(f, fs[0]) for f in fs], 0) if fs else None

    def teach(self):
        """Teaching: place the target at a known position, record its aligned appearance, then measure image change versus small gripper motions.
        Finally test a grasp and measure the nut position and height between the fingers. The real-hardware procedure is the same."""
        pn, ps = np.array([0.19, 0.08]), np.array([0.19, -0.05]); self.place(pn, 0.08 / 0.15, ps); self.run(0.5); self.refs = {}
        for kind, xy, bottom in (("stud", ps, TOP - NUT_H), ("nut", pn, 0.0)):
            yaw = 0.08 / 0.15; z = bottom + GRAB + self.LOOK; self.over(xy, z, yaw)
            self.R_tilt = self.d.cam_xmat[self.m.camera("wrist_cam").id].reshape(3, 3).copy()
            c, s = np.cos(yaw), np.sin(yaw); self.R_tilt = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ self.R_tilt     # Camera orientation relative to gripper
            ref = self.look(kind); cont = self.clean(self.find_raw(self.image("wrist_cam"), kind)); J = np.zeros((3, 3))
            for i, step in enumerate((0.003, 0.003, np.deg2rad(6))):
                f = []
                for g in (1, -1):
                    v = np.zeros(3); v[i] = g * step
                    self.to(xy + [c * v[0] - s * v[1], s * v[0] + c * v[1]], z, yaw + v[2], self.FREE, 0.2); f.append(self.look(kind))
                J[:, i] = self.diff(f[0], f[1]) / (2 * step)
            if kind == "nut":                   # Move gripper vertically by 4 mm and measure image-size change to estimate nut height later
                h = []
                for g in (0, 1, -1): self.to(xy, z + g * 0.004, yaw, self.FREE, 0.2); h.append(np.mean([(self.look(kind, 1), self.size)[1] for _ in range(8)]))
                self.size0, self.mm_per_size = h[0], 8 / (h[2] - h[1])
            if kind == "stud": J[2] = [0, 0, 1]; J[:2, 2] = 0                             # The stud is round, so ignore heading
            self.refs[kind] = ref, np.linalg.inv(J), cont; self.to(xy, z, yaw, self.FREE, 0.3)
        z = self.LOOK + GRAB; self.to(pn, GRAB, yaw, self.FREE, 0.6); self.to(pn, GRAB, yaw, self.HOLD, 0.3); self.squeeze(True, 0.6); self.to(pn, z, yaw, self.HOLD, 0.6)
        p = self.pose()[0]; self.grasp = self.HOLD - (p[:2] - pn) @ [np.cos(yaw), np.sin(yaw)]; self.drop = self.LOOK - p[2]     # drop: how much lower the grasped nut sits than predicted

    def servo(self, kind, timeout=5.0):
        """Every 50 ms, use YOLO image errors for small corrections until the taught appearance is matched. Return alignment success"""
        ref, Jinv, self.target = self.refs[kind]; self.color = kind; errs, ats, sizes, N, name = [], [], [], 8, self.stage
        for _ in range(int(timeout / 0.05)):
            f = self.feature(kind)
            if f is not None:
                e = self.diff(f, ref); errs.append(e); sizes.append(self.size); ats.append(self.actual()); self.stage = f"{name}  err {np.hypot(*e[:2]):.1f}px" + (f" {e[2]:+.1f}deg" if kind == "nut" else "")
                if len(errs) >= N and np.all(np.abs(np.mean(errs[-N:], 0)) < self.tol):
                    a = np.mean(ats[-N:], 0); self.to(a[:2], a[2], a[3], a[4], 0.1); self.err = np.mean(errs[-N:], 0); self.high_mm = (np.mean(sizes[-N:]) - self.size0) * self.mm_per_size; break
                v = -0.3 * Jinv @ e; v[:2] = np.clip(v[:2], -0.003, 0.003); v[2] = np.clip(v[2], -0.08, 0.08); c, s = np.cos(self.at[3]), np.sin(self.at[3])
                new = self.at + [c * v[0] - s * v[1], s * v[0] + c * v[1], 0, v[2], 0]
                q = self.ik(self.tcp(new[:2], new[2], new[3], new[4]), new[3], self.d.ctrl[:5].copy())
                if q is not None: self.at, self.d.ctrl[:5] = new, q
            self.run(0.05)
        else: self.target = None; return False
        self.target = None; self.stage = name; return True

    # Actions
    def to(self, xy, z, yaw, shift, sec):
        """Read joint angles after arrival and compensate friction offsets (otherwise about 0.3 mm)"""
        super().to(np.asarray(xy), z, yaw, shift, sec); q = self.d.ctrl[:5].copy()
        for _ in range(3): self.d.ctrl[:5] += np.clip(q - self.d.qpos[self.qadr], -0.01, 0.01); self.run(0.06)

    def actual(self):
        """Actual gripper pose computed from joint readings, same format as self.at"""
        R = self.d.xmat[self.grip].reshape(3, 3); p = self.d.xpos[self.grip] + R @ P.TCP; a = np.arctan2(R[1, 0], R[0, 0]); sh = self.at[4]
        yaw = self.at[3] + (a - self.at[3] + np.pi) % (2 * np.pi) - np.pi; return np.array([p[0] - sh * np.cos(a), p[1] - sh * np.sin(a), self.at[2], yaw, sh])

    def over(self, xy, z, yaw, sec=2.0):
        y0 = np.arctan2(xy[1], xy[0] - 0.0388); q = self.ik(self.tcp(xy, z, y0, self.FREE), y0, self.seed(xy))
        if q is None: raise RuntimeError("Unreachable")
        self.move(self.spin_q(xy, z, q, y0, yaw, self.FREE), sec); self.at = np.array([*xy, z, yaw, self.FREE])

    def grab(self, bottom):
        """After alignment: descend, touch nut with fixed finger, then grip"""
        xy, yaw = self.at[:2].copy(), self.at[3]; z = bottom + GRAB
        self.to(xy, z, yaw, self.FREE, 0.5); self.to(xy, z, yaw, self.grasp, 0.3); self.squeeze(True, 0.5)

    def release(self):
        """Release, recenter, then lift"""
        xy, z, yaw = self.at[:2].copy(), self.at[2], self.at[3]
        self.squeeze(False, 0.3); self.to(xy, z, yaw, self.FREE, 0.3); self.to(xy, z + self.LOOK, yaw, self.FREE, 0.4)

    def miss(self):
        """Logging only: gripper-center distance from true nut center in mm, heading error in degrees"""
        p, y, _ = self.pose(); return np.linalg.norm(p[:2] - self.at[:2]) * 1000, (np.rad2deg(self.at[3] - y) + 30) % 60 - 30

    def home(self):
        a = self.at; self.to(a[:2], max(a[2], 0.075), a[3], a[4], 0.6); self.move(P.HOME, 1.5); self.at = None


PROMPT = """Control a desktop robot arm to tighten a hex nut onto a vertical M10 stud with 1.5 mm pitch.
Coordinates are meters, with origin at the base, x forward and y left. Angles are degrees.

Reply with exactly one JSON object and nothing else:
{"say": "One English sentence explaining what you see and why you chose this step", "tool": "tool name", "args": {parameters}}
After execution, the program returns the actual result; then choose the next step. Do not guess results.

Tools:
- find {"kind": "nut"}: overhead coarse localization. kind is nut or stud. The gripper must be empty. Run find before align.
- align {"kind": "stud"}: wrist-camera alignment with an empty gripper. For stud, store its precise position; for nut, stop above it.
    The stud is invisible while holding the nut. First align stud, then align nut, then immediately pick_nut.
- pick_nut {}: pick up the just-aligned nut.
- place_on_stud {}: place the held nut over the stud top without tightening or releasing it.
- turn {"degrees": 300}: turn clockwise. Wrist limits allow about 300 degrees per stroke. turned_deg is actual rotation; can_turn_deg is remaining travel.
- regrip {}: release, return, realign, and grip again. slip_deg is the previous nut/gripper rotation difference, already deducted from total_turns.
- release {}: release and lift, then inspect the nut and return final total_turns. If more turns are needed, regrip and continue.
- look {"cam": "global_cam"}: Capture an image. global_cam is the overhead view; wrist_cam is the gripper view.
- done {"success": true, "summary": "Result summary"}: finish. Release and verify turn count before declaring success.
  If the task is impossible or repeatedly fails, set success=false and explain why. Do not claim success.

high_mm: estimated nut height above expected position (about 0.5 mm error). Above 1 after turning suggests no downward advance and likely no engagement.
A turn-count error within 0.03 is acceptable. Maximum 5 turns; tightening only, no unscrewing."""


class NutTools:
    """All nut-fastening tools, shared by fixed job and Claude --task workflows"""
    _log = Robot._log
    NAMES = "find", "align", "pick_nut", "place_on_stud", "turn", "regrip", "release", "look"

    def __init__(self, sim, trace=True, realign=True, disturb=0, rng=None):
        self.s, self.trace, self._depth, self.realign, self.disturb, self.rng = sim, trace, 0, realign, disturb, rng
        self.state, self.pos, self.stud, self.ready, self.total = "empty", {}, None, False, 0.0      # state: empty / holding / on (held on stud) / open (released on stud)
        sim.at = None

    def call(self, tool, args):
        """For Claude: return (result, image or None)"""
        if tool not in self.NAMES: raise ValueError(f"Unknown tool {tool}")
        try: out = getattr(self, tool)(**args)
        except RuntimeError as e: out = {"ok": False, "msg": str(e)}
        return out if tool == "look" else (out, None)

    def need(self, *states):
        if self.state not in states: raise ValueError({"empty": "Gripper is empty", "holding": "Gripper holds the nut; not yet on the stud", "on": "Nut is on the stud and held by the gripper", "open": "Nut is on the stud and the gripper is open"}[self.state] + "; this tool is unavailable in the current state")

    @staticmethod
    def ang(p): return np.arctan2(p[1], p[0] - 0.0388)

    def above(self, xy, z, yaw, sec=1.5):
        """Move to safe height first, then descend to z"""
        s = self.s; high = TOP - NUT_H + GRAB + s.LOOK
        if s.at is None: s.over(xy, high, yaw)
        else: s.to(s.at[:2], max(high, s.at[2]), s.at[3], s.at[4], 0.3); s.to(xy, high, yaw, s.FREE, sec)
        s.to(xy, z, yaw, s.FREE, 0.6)

    def status(self, **kw): return {"ok": True, **kw, "total_turns": round(float(self.total), 3)}

    @traced
    def find(self, kind):
        if kind not in ("nut", "stud"): raise ValueError("kind must be nut or stud")
        self.need("empty", "open"); s = self.s; s.stage = f"find {kind}"; self.ready = False
        if s.at is not None: s.home()
        c = s.find_raw(s.image("global_cam"), kind)
        if c is None: return {"ok": False, "msg": f"Global camera did not detect {kind}"}
        s.global_c = c; M = cv2.moments(c); h = TOP - 0.008 if kind == "stud" or self.state == "open" else NUT_H / 2
        p = s.pixel_to_plane([M["m10"] / M["m00"], M["m01"] / M["m00"]], h); self.pos[kind] = p
        self._log(f"Ground truth: coarse localization error {np.linalg.norm(p - (s.STUD if kind == 'stud' else s.pose()[0][:2])) * 1000:.1f} mm")
        return {"ok": True, "x": round(float(p[0]), 4), "y": round(float(p[1]), 4)}

    @traced
    def align(self, kind):
        self.need("empty"); s = self.s; self.ready = False
        if kind not in self.pos: raise ValueError(f"Run find first for {kind}")
        s.stage = f"align {kind}"; p = self.pos[kind]; self.above(p, (TOP - NUT_H if kind == "stud" else 0) + GRAB + s.LOOK, self.ang(p))
        if not s.servo(kind): return {"ok": False, "msg": "Alignment failed or target invisible"}
        if kind == "stud": self.stud = s.at[:2].copy(); e = np.linalg.norm(self.stud - s.STUD) * 1000
        else: self.ready = True; e = s.miss()[0]
        self._log(f"Ground truth: alignment error {e:.2f} mm" + (f", heading difference {s.miss()[1]:+.1f} degrees" if kind == "nut" else ""))
        return {"ok": True, "err_px": round(float(np.hypot(*s.err[:2])), 1), "x": round(float(s.at[0]), 4), "y": round(float(s.at[1]), 4)}

    def holding(self): return bool(self.s.d.qpos[self.s.m.joint("gripper").qposadr[0]] > -0.06)      # An empty gripper closes fully to -0.17

    @traced
    def pick_nut(self):
        self.need("empty"); s = self.s
        if not self.ready: raise ValueError("Run align nut first")
        s.stage = "pick nut"; self.ready = False; s.grab(0.0); s.to(s.at[:2], TOP + 0.005 + GRAB, s.at[3], s.grasp, 0.8)
        if not self.holding(): s.squeeze(False, 0.3); return {"ok": False, "msg": "Grasp failed; gripper closed fully"}
        self.state = "holding"; return {"ok": True}

    @traced
    def place_on_stud(self):
        self.need("holding"); s = self.s
        if self.stud is None: raise ValueError("Run align stud first to determine the precise stud position")
        s.stage = "put on stud"; self.lo, hi, _ = s.limits(self.stud, TOP - NUT_H + GRAB + s.LOOK); self.top = hi - np.deg2rad(5)     # Start at the wrist travel limit to maximize clockwise stroke
        s.to(self.stud, s.at[2], self.top, s.grasp, 2.5); p, _, tilt = s.pose(); self._log(f"Ground truth: offset before placement {np.linalg.norm(p[:2] - s.STUD) * 1000:.2f} mm, tilt {tilt:.1f} degrees")
        self.bottom, self.drop = TOP - LEAD, s.drop; s.to(self.stud, self.bottom + GRAB + self.drop, self.top, s.grasp, 0.8)
        if not self.holding(): return {"ok": False, "msg": "Nut dropped"}
        self.state = "on"; return self.status(can_turn_deg=self.room())

    def room(self): return int(np.rad2deg(self.s.at[3] - self.lo))

    @traced
    def turn(self, degrees):
        self.need("on"); s = self.s; degrees = float(degrees)
        if not 0 < degrees <= 360 * MAX_TURNS: raise ValueError("degrees must be positive; clockwise tightening only")
        if self.total + min(degrees, self.room()) / 360 > MAX_TURNS + 0.05: raise ValueError(f"Maximum {MAX_TURNS} turns")
        a0 = s.at[3]; a1 = max(self.lo, a0 - np.deg2rad(degrees)); deg = np.rad2deg(a0 - a1)
        if deg < 1: raise ValueError("Wrist travel exhausted; run regrip first")
        s.stage = f"turn {self.total:.2f} + {deg / 360:.2f}"; self.bottom -= PITCH * deg / 360; self.total += deg / 360
        s.to(self.stud, self.bottom + GRAB + self.drop, a1, s.grasp, max(0.6, deg / 140)); self._log(f"Ground truth: cumulative {s.turns():.2f} turns" + ("" if s.engaged else ", Threads not engaged"))
        return self.status(turned_deg=round(float(deg), 1), can_turn_deg=self.room())

    def loosen(self, back):
        """Release/lift, return by a multiple of 60 degrees, then realign with YOLO to measure lost nut rotation"""
        s = self.s; s.stage = f"re-align {self.total:.2f}"
        if self.state == "on": s.release(); self.yaw, self.state, self.drop = s.at[3], "open", 0.0
        yaw = self.yaw + (np.deg2rad(60 * int(np.rad2deg(self.top - self.yaw) // 60)) if back else 0); self.yaw = yaw; z = self.bottom + GRAB + s.LOOK
        if s.at is None: self.above(self.stud, z, yaw)
        else: s.to(self.stud, z, yaw, s.FREE, max(0.3, abs(yaw - s.at[3]) * 0.3))
        if self.disturb and back: o = self.disturb * self.rng.uniform(-1, 1, 3); s.to(self.stud + o[:2] * 1e-3, z, min(yaw + np.deg2rad(3 * o[2]), self.top + 0.07), s.FREE, 0.3)
        if not self.realign: self.yaw = s.at[3]; return 0.0, 0.0
        if not s.servo("nut"): return None
        slip = np.rad2deg(s.at[3] - yaw); self.yaw = s.at[3]; self.total -= slip / 360; e = s.miss()      # Extra return angle slip indicates how much less the nut rotated than the gripper
        self._log(f"YOLO realignment: heading correction {slip:+.1f} degrees. Ground truth: error {e[0]:.2f} mm / {e[1]:+.1f} degrees")
        return slip, s.high_mm

    @traced
    def regrip(self):
        self.need("on", "open"); r = self.loosen(back=True)
        if r is None: return {"ok": False, "msg": "Nut alignment failed; gripper released. Try regrip again"}
        self.s.grab(self.bottom)
        if not self.holding(): self.s.release(); return {"ok": False, "msg": "Nut grasp failed"}
        self.state = "on"; return self.status(slip_deg=round(float(r[0]), 1), high_mm=round(float(r[1]), 1), can_turn_deg=self.room())

    @traced
    def release(self):
        self.need("on"); r = self.loosen(back=False)
        if r is None: return {"ok": False, "msg": "Gripper released, but nut not detected"}
        return self.status(slip_deg=round(float(r[0]), 1), high_mm=round(float(r[1]), 1))

    def look(self, cam="global_cam"):
        if cam not in ("global_cam", "wrist_cam"): raise ValueError("cam must be global_cam or wrist_cam")
        if cam == "global_cam" and self.s.at is not None and self.state in ("empty", "open"): self.s.home(); self.ready = False     # Move clear to avoid blocking the camera
        f = paths.out("claude_look.png"); ok, buf = cv2.imencode(".png", self.s.image(cam)[..., ::-1]); f.write_bytes(buf.tobytes())
        return "See attached image", str(f)

    def job(self, turns):
        """Fixed workflow: call tools in order without Claude"""
        for f, *a in ((self.find, "nut"), (self.find, "stud"), (self.align, "stud"), (self.align, "nut"), (self.pick_nut,), (self.place_on_stud,)):
            r = f(*a)
            if not r["ok"]: return False, r["msg"]
        for _ in range(2 * int(np.ceil(turns)) + 3):
            left = (turns - self.total) * 360
            if left < 10.8: return True, ""     # Within 0.03 turns counts as done: release often unwinds the nut a few degrees even after extra tightening
            if self.state == "open":
                r = self.regrip()
                if not r["ok"]: return False, r["msg"]
                continue
            self.turn(left); r = self.regrip() if (turns - self.total) * 360 > 10.8 else self.release()
            if not r["ok"]: return False, r["msg"]
            if r["high_mm"] > 1 + 0.5 * self.total: return False, "Nut did not descend; threads not engaged"
        return False, "Persistent slipping; cannot tighten"

    def truth(self): s = self.s; return f"Actual turns: {s.turns():.2f} turns, descent {(s.z0 - s.pose()[0][2]) * 1000:.2f} mm" if s.engaged else "Threads not engaged"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true"); ap.add_argument("--slow", type=float, default=1)
    ap.add_argument("--trials", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--turns", type=float, default=3, help=f"Fixed-workflow turns; maximum {MAX_TURNS}")
    ap.add_argument("--task", help="Describe the task in one sentence for Claude to plan")
    ap.add_argument("--model", default="sonnet", help="Claude model for --task: sonnet / opus / haiku")
    ap.add_argument("--quiet", action="store_true", help="Hide tool-call logs")
    ap.add_argument("--yolo", default="nut_seg.pt", help="YOLO model file")
    ap.add_argument("--disturb", type=float, default=0, help="Maximum injected gripper offset in mm during tightening (3 degrees per mm)")
    ap.add_argument("--no-align", action="store_true", help="Control: no YOLO realignment during tightening")
    a = ap.parse_args()
    if not 0 < a.turns <= MAX_TURNS: ap.error(f"--turns must be between 0 and {MAX_TURNS}")
    s = NutSim(a.yolo); print("Teaching...", flush=True); s.teach(); ok = 0
    if a.view: s.viewer, s.slow = mujoco.viewer.launch_passive(s.m, s.d), a.slow
    for t in range(1 if a.task else a.trials):
        s.reset(np.random.default_rng(a.seed + t)); tools = NutTools(s, a.trials == 1 and not a.quiet, not a.no_align, a.disturb, np.random.default_rng(a.seed + t))
        if a.task:
            from claude_brain import run_task
            r, msg = run_task(None, a.task, a.model, tools=tools, prompt=PROMPT); print(f"Claude verdict:{'Success' if r else 'Failure'}  {msg}\nSimulation ground truth:{tools.truth()}"); break
        try: r, msg = tools.job(a.turns)
        except RuntimeError as e: r, msg = False, str(e)
        r = r and abs(s.turns() - a.turns) < 0.05; ok += r; print(f"{t:>3} {'Success' if r else 'Failure'}  {tools.truth()}  {msg}", flush=True)
    else: print(f"Success rate {ok}/{a.trials}")
    if s.viewer: s.run(3); s.viewer.close()
