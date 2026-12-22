"""SO-101 bolt fastening: grasp an M10 hex bolt, align with an internally threaded stud, and tighten 10 turns.
python src/screw_bolt.py --view # Open the viewer
python src/screw_bolt.py --trials 20 # Run headless and report success rate
python src/screw_bolt.py --trials 20 --err 1 # Inject 1 mm alignment error to test insertion

The wrist spans only 320 degrees, so tighten in strokes: grip, turn clockwise, release, return by a multiple of 60 degrees, and grip again.
Simplified threads engage only when the bolt reaches the opening, aligns, and turns clockwise; each turn then advances one pitch with friction.
Gripping, insertion, and rotation use physical contact; the bolt can fall, tilt, or slip.
Positioning currently uses simulation ground truth as a first step; camera detection is not yet implemented.
"""
import argparse
import mujoco, mujoco.viewer, numpy as np
import pick_cube as P

PITCH, TURNS = 0.0015, 10                       # M10 coarse thread pitch: 1.5 mm
AF, HEAD, LEN = 0.017, 0.0064, 0.025            # Hex-head width across flats, head height, and shank length
STUD_H, LEAD = 0.030, 0.002                     # Stud height; opening chamfer depth before thread contact
STUD = np.array([0.0388 + 0.160, 0.0])          # Fixed stud position on the table
GRIP_OPEN, PAD = 0.3, -0.0074                   # Open gripper angle; fixed-finger inner-face x in gripper coordinates
G = mujoco.mjtGeom; HULL = 12


def ring(body, name, inner, outer, z0, z1, rgba, **kw):
    """Build a ring with a hole from 12 boxes (a single MuJoCo convex body cannot contain a hole)"""
    for i in range(HULL):
        a = 2 * np.pi * i / HULL; r = (inner + outer) / 2
        body.add_geom(name=f"{name}{i}", type=G.mjGEOM_BOX, pos=[r * np.cos(a), r * np.sin(a), (z0 + z1) / 2], quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)],
                      size=[(outer - inner) / 2, outer * np.tan(np.pi / HULL), (z1 - z0) / 2], rgba=rgba, **kw)


def thread_mesh(n=48, per=12):
    """Visual right-hand external thread, excluded from collisions"""
    k = int(LEN / PITCH * per); v, f = [], []
    for j in range(k + 1):
        for i in range(n):
            t = 2 * np.pi * i / n; u = (j / per - i / n) % 1
            r = 0.0042 + 0.0008 * (1 - abs(2 * u - 1)); r = min(r, 0.0038 + 0.6 * (j / k * LEN))
            v.append([r * np.cos(t), r * np.sin(t), -LEN + j / k * LEN])
    for j in range(k):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n; f += [[a, b, a + n], [b, b + n, a + n]]
    c = len(v); v += [[0, 0, -LEN], [0, 0, 0]]
    for i in range(n): f += [[c, (i + 1) % n, i], [c + 1, k * n + i, k * n + (i + 1) % n]]
    return np.array(v).ravel(), np.array(f).ravel()


def build():
    s = mujoco.MjSpec.from_file(str(P.XML)); w = s.worldbody
    for n in P.CUBES: s.delete(s.body(f"cube_{n}"))
    s.option.iterations, s.option.timestep = 30, 0.002
    steel, dark = [0.75, 0.77, 0.8, 1], [0.25, 0.3, 0.4, 1]
    # Small bolt support
    h = w.add_body(name="holder", mocap=True); ring(h, "holder", 0.0054, 0.013, 0, 0.014, dark)
    # Stud: hex exterior and bore slightly larger than the shank; an entry stop clears only after thread engagement
    b = w.add_body(name="stud", pos=[*STUD, 0]); brass = [0.85, 0.65, 0.25, 1]
    ring(b, "stud", 0.0053, 0.0085, 0, STUD_H - LEAD, brass, friction=[0.2, 0.005, 0.0001])
    ring(b, "lip", 0.0066, 0.0085, STUD_H - LEAD, STUD_H, brass, friction=[0.2, 0.005, 0.0001])
    b.add_geom(name="entry", type=G.mjGEOM_CYLINDER, size=[0.005, 0.001, 0], pos=[0, 0, STUD_H - LEAD - 0.001], rgba=[0, 0, 0, 0], friction=[0.1, 0.005, 0.0001])
    # Thread carriage: couple angle and height by pitch, attaching the bolt after engagement
    c = w.add_body(name="carriage", pos=[*STUD, 0], gravcomp=1)
    c.add_joint(name="thread_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=2)
    c.add_joint(name="thread_r", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=0.001, frictionloss=0.03, armature=1e-5)
    c.mass, c.inertia, c.ipos, c.explicitinertial = 0.01, [1e-6] * 3, [0, 0, 0], True
    # Bolt: origin at the underside center of the hex head, shank downward
    o = w.add_body(name="bolt", pos=[0.2, 0.1, 0.025]); o.add_freejoint()
    R = AF / 2 / np.cos(np.pi / 6); hexv = [[R * np.cos(a), R * np.sin(a), z] for z in (0, HEAD) for a in np.deg2rad(np.arange(30, 390, 60))]
    s.add_mesh(name="hex", uservert=np.array(hexv).ravel())
    tv, tf = thread_mesh(); s.add_mesh(name="thread", uservert=tv, userface=tf.astype(np.int32))
    o.add_geom(name="head", type=G.mjGEOM_MESH, meshname="hex", mass=0.013, condim=6, friction=[1, 0.005, 0.0005], rgba=steel)
    o.add_geom(name="shaft", type=G.mjGEOM_CYLINDER, size=[0.0049, (LEN - 0.003) / 2, 0], pos=[0, 0, -(LEN - 0.003) / 2], mass=0.012, friction=[0.2, 0.005, 0.0001], group=3)
    o.add_geom(name="tip", type=G.mjGEOM_SPHERE, size=[0.0042, 0, 0], pos=[0, 0, -LEN + 0.0042], mass=0.001, friction=[0.2, 0.005, 0.0001], group=3)
    o.add_geom(name="thread", type=G.mjGEOM_MESH, meshname="thread", mass=0, contype=0, conaffinity=0, rgba=[0.6, 0.62, 0.66, 1])
    o.add_geom(name="mark", type=G.mjGEOM_BOX, size=[0.003, 0.0008, 0.0002], pos=[0.0045, 0, HEAD], mass=0, contype=0, conaffinity=0, rgba=[0.9, 0.1, 0.1, 1])
    for k, (t, a, bb, ot) in {"lead": (mujoco.mjtEq.mjEQ_JOINT, "thread_z", "thread_r", mujoco.mjtObj.mjOBJ_JOINT),
                              "hold": (mujoco.mjtEq.mjEQ_WELD, "bolt", "carriage", mujoco.mjtObj.mjOBJ_BODY)}.items():
        e = s.add_equality(name=k, type=t, name1=a, name2=bb, objtype=ot); e.active = k == "lead"; e.solref = [0.004, 1]
    m = s.compile()
    m.eq_data[m.equality("hold").id, :11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]      # Anchor, relative position, relative orientation, and torque weight
    m.dof_invweight0[m.joint("thread_r").dofadr[0]] = 1     # The carriage has tiny rotational inertia; the default constraint would be too soft and let the bolt slide down
    m.eq_solimp[:] = [0.98, 0.999, 0.0005, 0.5, 2]
    m.eq_data[m.equality("lead").id, :5] = [0, PITCH / (2 * np.pi), 0, 0, 0]  # Height = c0 + pitch * turns
    return m


class ScrewSim(P.Sim):
    def __init__(self):
        super().__init__(build()); m = self.m
        m.actuator_forcerange[m.actuator("gripper").id] = [-1, 1]              # Excess force tilts the bolt head (4-7 degrees at full force)
        m.geom_solref[m.geom_priority == 1, 0] = 0.004                         # Stiffen fingertip contacts to prevent penetration into the bolt head
        self.bolt = m.body("bolt").id; self.qb = m.jnt_qposadr[m.body("bolt").jntadr[0]]
        self.qz, self.qr = (m.joint(n).qposadr[0] for n in ("thread_z", "thread_r"))
        self.entry, self.tab = m.geom("entry").id, m.geom("table").id

    def reset(self, rng):
        m, d = self.m, self.d; mujoco.mj_resetData(m, d); m.geom_contype[self.entry] = m.geom_conaffinity[self.entry] = 1
        self.engaged, self.r0, self.last = False, 0.0, None
        d.qpos[self.qadr] = P.HOME; d.ctrl[:5], d.ctrl[5] = P.HOME, GRIP_OPEN
        r, a, yaw = rng.uniform(0.15, 0.175), rng.choice([-1, 1]) * rng.uniform(0.35, 0.7), rng.uniform(-np.pi, np.pi)
        p = np.array([0.0388 + r * np.cos(a), r * np.sin(a)]); d.mocap_pos[0] = [*p, 0]
        d.qpos[self.qb:self.qb + 7] = [*p, LEN + 0.0005, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]; self.run(0.5)

    # Thread mechanics
    def pose(self):
        """Bolt position, heading, tilt (degrees), and shank-tip center"""
        R = self.d.xmat[self.bolt].reshape(3, 3); p = self.d.xpos[self.bolt]
        return p.copy(), np.arctan2(R[1, 0], R[0, 0]), np.rad2deg(np.arccos(np.clip(R[2, 2], -1, 1))), p - LEN * R[:, 2]

    def turns(self): return (self.r0 - self.d.qpos[self.qr]) / (2 * np.pi) if self.engaged else 0.0

    def thread(self, dt):
        p, yaw, tilt, tip = self.pose(); last, self.last = self.last, yaw
        if self.engaged or last is None: return
        speed = ((yaw - last + np.pi) % (2 * np.pi) - np.pi) / dt
        if tip[2] < STUD_H - LEAD + 0.0004 and np.linalg.norm(tip[:2] - STUD) < 0.0006 and tilt < 3 and speed < -0.2:
            m, d = self.m, self.d; self.engaged, self.r0 = True, yaw
            d.qpos[self.qr], d.qpos[self.qz] = yaw, p[2]; m.eq_data[m.equality("lead").id, 0] = p[2] - PITCH * yaw / (2 * np.pi)
            m.geom_contype[self.entry] = m.geom_conaffinity[self.entry] = 0; d.eq_active[m.equality("hold").id] = 1

    def run(self, sec):
        while sec > 1e-9: k = min(sec, 0.04 if self.viewer else 0.01); super().run(k); self.thread(k); sec -= k

    # Motion. yaw is the finger opening direction; shift is the grasp-point offset from the bolt axis along that direction
    HOLD = P.TCP[0] - (PAD + AF / 2)            # Fixed finger flush against a hex face
    FREE = P.TCP[0] - 0.008                     # Keep the released bolt centered so return rotation clears its corners

    def tcp(self, xy, z, yaw, shift): return np.array([xy[0] + shift * np.cos(yaw), xy[1] + shift * np.sin(yaw), z + 0.0025])

    def to(self, xy, z, yaw, shift, sec):
        """Move and rotate along a straight line, solving IK every few degrees to keep the axis aligned"""
        a, b = self.at, np.array([*xy, z, yaw, shift]); self.at = b
        n = max(2, int(abs(b[3] - a[3]) / np.deg2rad(3)), int(np.linalg.norm(b[:3] - a[:3]) / 0.004)); q, path = self.d.ctrl[:5].copy(), [self.d.ctrl[:5].copy()]
        for t in np.linspace(0, 1, n + 1)[1:]:
            t = t * t * (3 - 2 * t); c = a + t * (b - a); q = self.ik(self.tcp(c[:2], c[2], c[3], c[4]), c[3], q)
            if q is None: raise RuntimeError(f"Unreachable xy={np.round(c[:2], 3)} z={c[2]:.3f} angle={np.rad2deg(c[3]):.0f}")
            path.append(q)
        k = int(sec / 0.02); path = np.array(path)
        for i in range(1, k + 1):
            u = i / k * n; j = min(int(u), n - 1); self.d.ctrl[:5] = path[j] + (u - j) * (path[j + 1] - path[j]); self.run(0.02)
        self.run(0.1)

    def squeeze(self, close, sec=0.5): self.d.ctrl[5] = P.CLOSE if close else GRIP_OPEN; self.run(sec)

    def limits(self, xy, z):
        """Available gripper heading range at this position, limited by wrist travel"""
        q = self.ik(self.tcp(xy, z, np.arctan2(xy[1], xy[0] - 0.0388), 0), np.arctan2(xy[1], xy[0] - 0.0388), self.seed(xy)); y0 = np.arctan2(xy[1], xy[0] - 0.0388)
        if q is None: raise RuntimeError("Unreachable")
        e = 1e-2; q2 = self.ik(self.tcp(xy, z, y0 + 0.3, 0), y0 + 0.3, q); s = np.sign(q2[4] - q[4])      # Determine whether heading increases or decreases with positive wrist rotation
        lo, hi = self.range[4] + 0.05; hi -= 0.10; ends = y0 + (np.array([lo, hi]) - q[4]) * s; return min(ends), max(ends), q

    def flat(self, yaw_bolt, lo, hi, want):
        """Hex faces repeat every 60 degrees; choose the in-range heading closest to want"""
        c = [a for a in (yaw_bolt + np.deg2rad(60) * k for k in range(-12, 13)) if lo <= a <= hi]; return min(c, key=lambda a: abs(a - want))

    def spin_q(self, xy, z, q, y0, yaw, shift):
        """Continuously rotate the solution q from heading y0 to yaw; return joint angles"""
        for a in np.linspace(y0, yaw, max(2, int(abs(yaw - y0) / 0.1)))[1:]:
            q = self.ik(self.tcp(xy, z, a, shift), a, q)
            if q is None: raise RuntimeError("Unreachable")
        return q

    def job(self, err=0.0, rng=None, log=print):
        """Complete workflow. Return (success, explanation)"""
        mid = HEAD / 2
        # 1. Grasp bolt
        self.stage = "1 pick bolt"; p, yb, _, _ = self.pose(); xy = p[:2]; z = p[2] + mid; y0 = np.arctan2(xy[1], xy[0] - 0.0388)
        lo, hi, q = self.limits(xy, z + 0.025)
        # After carrying the bolt above the stud, put the wrist at the end allowing the largest clockwise stroke
        slo, shi, sq = self.limits(STUD, STUD_H + LEN + mid); yaw = self.flat(yb, lo, hi, y0)
        q = self.spin_q(xy, z + 0.025, q, y0, yaw, self.FREE); self.move(q, 2.0); self.at = np.array([*xy, z + 0.025, yaw, self.FREE])
        self.to(xy, z, yaw, self.FREE, 1.0); self.to(xy, z, yaw, self.HOLD, 0.5); self.squeeze(True, 0.8)
        # 2. Move above stud
        self.stage = "2 align"; up = LEN + STUD_H + mid + 0.006
        self.to(xy, up if up < 0.075 else 0.075, yaw, self.HOLD, 1.2)
        if self.pose()[0][2] < 0.04: return False, "Failed to lift"
        off = np.zeros(2) if not err else err * 1e-3 * np.array([np.cos(a := rng.uniform(0, 2 * np.pi)), np.sin(a)])
        top = shi - np.deg2rad(3); self.to(STUD, self.at[2], top, self.HOLD, 3.0)
        c = self.pose(); fix = STUD - c[3][:2] + off; goal = STUD + fix                           # Measure and correct tip offset
        self.to(goal, self.at[2], top, self.HOLD, 0.5); c = self.pose()
        log(f"Alignment: tip error {np.linalg.norm(c[3][:2] - STUD) * 1000:.2f} mm, tilt {c[2]:.1f} degrees")
        # 3. Insert until reaching thread entry
        self.stage = "3 insert"; self.to(goal, STUD_H - LEAD + LEN + mid + 0.0002, top, self.HOLD, 1.2)
        # 4. Tighten repeatedly
        stroke = 0
        while self.turns() < TURNS - 0.01:
            stroke += 1; a0 = self.at[3]; rem = (TURNS - self.turns()) * 2 * np.pi
            a1 = max(slo, a0 - rem); self.stage = f"4 turn {self.turns():.1f}/{TURNS}"; before = self.turns()
            dz = PITCH * (a0 - a1) / (2 * np.pi); self.to(goal, self.at[2] - dz, a1, self.HOLD, max(0.6, (a0 - a1) / 2.5))
            got = self.turns() - before; p, yb, tilt, tip = self.pose()
            log(f"Stroke {stroke:>2}: rotated {got * 360:>4.0f} degrees, cumulative {self.turns():5.2f} turns, bolt height {p[2] * 1000:.1f} mm")
            if not self.engaged: return False, f"Not engaged: tip error {np.linalg.norm(tip[:2] - STUD) * 1000:.1f} mm, tilt {tilt:.1f} degrees"
            if got < 0.03: return False, "Slipping; cannot tighten"
            goal = STUD.copy(); z = p[2] + mid; self.squeeze(False, 0.3)
            if self.turns() >= TURNS - 0.01: break
            self.to(goal, z, a1, self.FREE, 0.4); p, yb, _, _ = self.pose()
            y = self.flat(yb, slo, shi, shi); self.to(goal, z, y, self.FREE, max(0.5, (y - a1) / 3.5))     # Rotate back
            self.to(goal, z, y, self.HOLD, 0.4); self.squeeze(True, 0.4)
        self.stage = "5 done"; self.to(self.at[:2], self.at[2], self.at[3], self.FREE, 0.4); self.to(self.at[:2], self.at[2] + 0.03, self.at[3], self.FREE, 0.8)
        n = self.turns(); fall = (STUD_H - LEAD + LEN - self.pose()[0][2]) * 1000
        return abs(n - TURNS) < 0.05, f"Tightened {n:.2f} turns in {stroke} strokes, descended {fall:.1f} mm (expected {TURNS * PITCH * 1000:.1f})"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true"); ap.add_argument("--slow", type=float, default=1)
    ap.add_argument("--trials", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--err", type=float, default=0, help="Injected stud alignment error in millimeters")
    a = ap.parse_args(); s = ScrewSim(); ok = 0
    if a.view: s.viewer, s.slow = mujoco.viewer.launch_passive(s.m, s.d), a.slow
    for t in range(a.trials):
        rng = np.random.default_rng(a.seed + t); s.reset(rng)
        try: r, msg = s.job(a.err, rng, print if a.trials == 1 else lambda *_: None)
        except RuntimeError as e: r, msg = False, str(e)
        ok += r; print(f"{t:>3} {'Success' if r else 'Failure'}  {msg}", flush=True)
    print(f"Success rate {ok}/{a.trials}")
    if s.viewer: s.run(2); s.viewer.close()
