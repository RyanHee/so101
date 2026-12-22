"""Full-size shelf picking with Franka Panda: dock for an order such as A-2-1, inspect the cell with the wrist camera, and pick one item into a tote.

Assume SLAM navigation is solved; dock in front of the target column with default +/-3 cm longitudinal/lateral and +/-3 degrees yaw error.
Workflow using only cameras and joint readings, without simulation ground truth:
  1. Order to cell: A-level-column; dimensions from SKUS.
  2. Inspect: move RGB-D wrist camera above and in front of cell.
  3. Localize cell using label-strip ArUco markers and PnP, correcting depth with the depth image.
  4. Segment cell depth points at discontinuities without product recognition.
  5. Choose frontmost feasible item; check finger channels and side clearance. Rear-row grasps must also fit the 21 cm palm without hitting dividers or neighbors.
  6. Reinspect at pregrasp, insert horizontally, close, lift, withdraw, and pass through safe point to tote.
  7. Verify holding and the item's former position is empty. Retry empty grasps or drops during withdrawal when nothing was removed.
  Replace the tote after 8 items; a real conveyor would remove the full tote.

python src/franka_shelf.py --view                    # Open the viewer
python src/franka_shelf.py --orders 12               # 12 random orders; save video to output/franka_shelf.mp4 by default
python src/franka_shelf.py --orders 12 --cam-err 3   # 3 mm wrist-camera mounting calibration error
"""
import argparse, time
import cv2, mujoco, mujoco.viewer, numpy as np
from scipy.optimize import least_squares
import paths

TICK = .02
HAND_HALF, HAND_FRONT = .11, .032   # Franka palm: half-width 10.3 cm plus 7 mm margin; front edge 3.2 cm behind grasp point
GRIP_F, KP_JAW, GAIN_JAW = 50, 1000, .015686 * 100 # Gripper preload N, stiffness N/m, and control gain
FLOOR = -.45                                     # Arm base mounted on chassis pillar 0.45 m above floor
TCP = np.array([0, 0, .1034])                    # Midpoint between finger pads in hand coordinates
HOME = np.array([0, -.6, 0, -2.4, 0, 1.8, .785])
UP = np.array([0, 0, 1.])

# Shelf frame: origin at front-bottom center on floor, x inward, y left, z up
CELL_W, WALL, DEPTH, BOARD, LIP = .40, .015, .32, .02, .015
LEVELS, TOP = (.99, 1.27), 1.55                  # Shelf and top heights above floor, chosen for Franka reach; see documentation
MARK = .045                                      # ArUco marker side length on label strip
XF = .40                                         # Nominal shelf front 0.40 m from arm base
def col_y(c): return (2 - c) * (CELL_W + WALL)   # Column 1 is left (+y)
def cell_name(lv, c): return f"A-{lv}-{c}"
def mark_id(lv, c): return 10 * lv + c
def mark_pos(lv, c): return np.array([-.001, col_y(c), LEVELS[lv - 1] - .033])   # Label-strip center visible between the fingers

# Product catalog: shape, lateral width, depth, height, mass, and color; real product dimensions
SKUS = {"cola": ("cyl", .066, .066, .122, .35, (.8, .1, .1)), "mineral water": ("cyl", .065, .065, .20, .4, (.5, .75, .95)),
        "yogurt": ("box", .06, .06, .11, .2, (.92, .92, .95)), "biscuits": ("box", .05, .14, .16, .25, (.95, .55, .1)),
        "chewing gum": ("cyl", .05, .05, .09, .1, (.2, .7, .3)), "chips": ("cyl", .07, .07, .20, .18, (.95, .8, .2))}
TOTE = np.array([0., -.55]); TOTE_Z = FLOOR + .45   # Tote on a side platform away from shelf; tote-bottom height
SAFE = (np.array([.12, 0, .65]), 15)              # Safe point near robot body keeps long held items clear of shelf; pass through it between shelf and tote
TURN = (np.array([.10, -.2, .6]), 40)             # Intermediate turn point toward tote, hand facing -y


def rot_z(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def quat(R): q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten()); return q


def hand_R(u, pitch=0.0):
    """Hand orientation: fingers along horizontal u, pitched downward by pitch; horizontal opening; camera above"""
    u = np.r_[u[:2], 0] / np.linalg.norm(u[:2]); z = np.cos(pitch) * u - np.sin(pitch) * UP; y = np.cross(u, UP)
    return np.c_[np.cross(y, z), y, z]


def build(rng, rows=3):
    spec = mujoco.MjSpec.from_file(str(paths.FRANKA / "panda.xml"))
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; spec.option.impratio = 10   # Elliptic friction cone and high impratio prevent slow slipping during grasp simulation
    w, BOX, CYL = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    for b in ("link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger"):
        spec.body(b).gravcomp = 1                # Real Franka controllers include gravity compensation
    a = spec.actuator("actuator8"); a.gainprm[0] *= 100; a.biasprm[1] *= 10; a.biasprm[2] *= 10; a.biasprm[0] = -GRIP_F
    # Position plus constant preload: closed-gripper force is about GRIP_F + stiffness * opening (real Franka sustained force: 70 N).
    # Pure position control gives only stiffness * opening, too little force for small products, which slip out
    spec.add_exclude(bodyname1="left_finger", bodyname2="right_finger")   # Exclude finger-finger contacts to prevent preload from interpenetrating and jamming empty fingers
    spec.visual.headlight.ambient = [.35, .35, .35]; spec.visual.headlight.diffuse = [.5, .5, .5]
    w.add_light(pos=[0, 0, 2], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[.4, .4, .4])
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, .1], pos=[0, 0, FLOOR], rgba=[.6, .6, .58, 1])
    w.add_geom(type=BOX, size=[.25, .2, -FLOOR / 2 - .001], pos=[-.1, 0, FLOOR / 2], rgba=[.3, .3, .32, 1])   # Chassis and pillar
    # RGB-D wrist camera above gripper looking toward fingertips
    hand = spec.body("hand"); R_cam = np.c_[[0, 1, 0], [1, 0, 0], [0, 0, -1]]
    hand.add_camera(name="wrist_cam", pos=[.065, 0, .02], quat=quat(R_cam @ np.array([[1, 0, 0], [0, np.cos(-.35), -np.sin(-.35)], [0, np.sin(-.35), np.cos(-.35)]])), fovy=65)
    hand.add_geom(type=BOX, size=[.012, .045, .012], pos=[.065, 0, .0], rgba=[.15, .15, .15, 1], contype=0, conaffinity=0, mass=0)
    f = np.array([.5, 0, .45]) - [-.6, -1.1, 1.1]; f /= np.linalg.norm(f); x = np.cross(f, UP); x /= np.linalg.norm(x)
    w.add_camera(name="view", pos=[-.6, -1.1, 1.1], quat=quat(np.c_[x, np.cross(-f, x), -f]), fovy=60)
    # Shelf
    sh = w.add_body(name="shelf", pos=[XF, 0, FLOOR]); grey = [.8, .8, .82, 1]; half = 1.5 * CELL_W + 2 * WALL
    def plate(size, pos, rgba=grey): sh.add_geom(type=BOX, size=size, pos=pos, rgba=rgba)
    for k in range(4): plate([DEPTH / 2, WALL / 2, TOP / 2], [DEPTH / 2, half - WALL / 2 - k * (CELL_W + WALL), TOP / 2])
    for z in (*LEVELS, TOP): plate([DEPTH / 2, half, BOARD / 2], [DEPTH / 2, 0, z - BOARD / 2])
    plate([.005, half, TOP / 2], [DEPTH + .005, 0, TOP / 2])
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); cell = MARK / 6
    for lv in (1, 2):
        z = LEVELS[lv - 1]
        plate([.002, half, LIP / 2], [.002, 0, z + LIP / 2], [.88, .88, .9, 1])                       # Front lip
        plate([.002, half, .031], [-.002, 0, z - .033], [1, 1, 1, 1])                                 # White label strip
        for c in (1, 2, 3):
            img, p = cv2.aruco.generateImageMarker(dic, mark_id(lv, c), 6), mark_pos(lv, c)
            for i in range(6):
                for j in range(6):
                    if img[i, j] < 128: sh.add_geom(type=BOX, size=[.0005, cell / 2, cell / 2], rgba=[0, 0, 0, 1],
                                                    pos=[p[0] - .004, p[1] + MARK / 2 - (j + .5) * cell, p[2] + MARK / 2 - (i + .5) * cell])
    for dx, dy, sx, sy in ((.14, 0, .004, .2), (-.14, 0, .004, .2), (0, .2, .14, .004), (0, -.2, .14, .004)):   # 28x40 cm tote, 15 cm deep, plus platform
        w.add_geom(type=BOX, size=[sx, sy, .075], pos=[TOTE[0] + dx, TOTE[1] + dy, TOTE_Z + .075], rgba=[.2, .4, .8, 1])
    w.add_geom(type=BOX, size=[.16, .22, (TOTE_Z - FLOOR) / 2], pos=[*TOTE, (TOTE_Z + FLOOR) / 2], rgba=[.35, .35, .37, 1])
    # One SKU per cell, two outward-facing files with rows items each; random gaps, positions, and angles
    cells, names = {}, list(SKUS); rng.shuffle(names); k = 0
    for lv in (1, 2):
        for c in (1, 2, 3):
            sku = names[k]; k += 1; shape, wd, dp, h, mass, col = SKUS[sku]; ids = []
            for f_y in (.08, -.08):
                x = .004
                for n in range(rows):
                    x += rng.uniform(.003, .01) if n == 0 else rng.uniform(.01, .03)
                    if x + dp > DEPTH - .01: break
                    name = f"item_{lv}{c}_{len(ids)}"
                    b = w.add_body(name=name, pos=[XF + x + dp / 2, col_y(c) + f_y + rng.uniform(-.012, .012), FLOOR + LEVELS[lv - 1] + h / 2 + 1e-4],
                                   quat=quat(rot_z(rng.uniform(-.15, .15)))); b.add_freejoint()
                    kw = dict(rgba=[*col, 1], mass=mass, condim=4, friction=[1, .03, .0001])   # Torsional friction 0.03 represents finite-area rubber finger pads resisting product rotation
                    if shape == "box": b.add_geom(type=BOX, size=[dp / 2, wd / 2, h / 2], **kw)
                    else: b.add_geom(type=CYL, size=[wd / 2, h / 2], **kw)
                    ids.append(name); x += dp
            cells[cell_name(lv, c)] = (sku, ids)
    return spec.compile(), cells


class FrankaShelf:
    def __init__(self, model, cells, rng, dock_err=(.03, .03, 3), cam_err=0.0):
        m = self.m = model; self.d = mujoco.MjData(m); self.ikd = mujoco.MjData(m); self.rng = rng
        self.cells = {k: (s, [m.body(i).id for i in ids]) for k, (s, ids) in cells.items()}
        self.qa = np.array([m.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]); self.da = np.array([m.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        self.lim = np.array([m.joint(f"joint{i}").range for i in range(1, 8)]); self.mid = self.lim.mean(1); self.rand = np.random.default_rng(1); self.hand = m.body("hand").id; self.sid = m.body("shelf").id
        self.gone = set()                                                    # Products already removed with full totes
        self.fing = m.joint("finger_joint1").qposadr[0]; self.cam = m.camera("wrist_cam").id
        self.r = mujoco.Renderer(m, 480, 640); self.rd = mujoco.Renderer(m, 480, 640); self.rd.enable_depth_rendering()
        self.f = 240 / np.tan(np.deg2rad(m.cam_fovy[self.cam]) / 2); self.K = np.array([[self.f, 0, 319.5], [0, self.f, 239.5], [0, 0, 1]])
        e = rng.normal(size=3); self.cam_off = cam_err * e / np.linalg.norm(e) if cam_err else np.zeros(3)   # Fixed wrist-camera mounting calibration error
        self.dock_err, self.viewer, self.video, self.view_t, self.stage, self.overlay = dock_err, None, None, 0.0, "", {}
        self.q = HOME.copy(); self.d.qpos[self.qa] = HOME; self.d.ctrl[:7] = HOME; self.d.ctrl[7] = 255; mujoco.mj_forward(m, self.d)

    # Simulation stepping and display
    def run(self, sec):
        for _ in range(max(1, round(sec / TICK))):
            t0 = time.perf_counter()
            for _ in range(round(TICK / self.m.opt.timestep)): mujoco.mj_step(self.m, self.d)
            if (self.viewer or self.video) and self.d.time - self.view_t >= .04 - 1e-9:
                self.view_t = self.d.time; self.show()
                if self.viewer: self.viewer.sync(); time.sleep(max(0, .04 - (time.perf_counter() - t0)))

    def image(self, cam): self.r.update_scene(self.d, camera=cam); return self.r.render().copy()

    def show(self):
        """Left: external view. Right: wrist camera with markers (green), cell (yellow), items (purple target, blue others), grasp point (red)"""
        v, wr = self.image("view"), self.image("wrist_cam"); o = self.overlay
        if o.get("mask") is not None:
            for k, mk in enumerate(o["mask"]):
                col = np.array((255, 0, 255) if k == o.get("pick", -1) else (0, 160, 255)); wr[mk] = (.5 * wr[mk] + .5 * col).astype(np.uint8)
        if "corners" in o: cv2.polylines(wr, [c.astype(int) for c in o["corners"]], True, (0, 255, 0), 2)
        if "box" in o: cv2.polylines(wr, [o["box"]], True, (255, 255, 0), 2)
        if "grasp" in o: cv2.circle(wr, o["grasp"], 6, (255, 0, 0), -1)
        for im, t in ((v, self.stage), (wr, "wrist_cam (RGB-D)")):
            cv2.putText(im, t, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4); cv2.putText(im, t, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 0), 2)
        frame = np.hstack([v, wr])[..., ::-1]
        if self.video: self.video.write(frame)
        if self.viewer: cv2.imshow("franka shelf", frame); cv2.waitKey(1)

    # Docking: move shelf and products to simulate navigation error
    def dock(self, cell):
        c = int(cell.split("-")[2]); ex, ey, ea = self.dock_err; R = rot_z(np.deg2rad(self.rng.uniform(-ea, ea)))
        org = np.array([XF + self.rng.uniform(-ex, ex), self.rng.uniform(-ey, ey), FLOOR]) - R @ [0, col_y(c), 0]
        R0, t0 = self.d.xmat[self.sid].reshape(3, 3).copy(), self.d.xpos[self.sid].copy()
        for _, ids in self.cells.values():
            for b in ids:
                j = self.m.body_jntadr[b]; a, v = self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]
                if b in self.gone or np.all(np.abs(self.d.xpos[b][:2] - TOTE) < [.14, .2]): continue        # Do not move products already in tote
                Rb = np.zeros(9); mujoco.mju_quat2Mat(Rb, self.d.qpos[a + 3:a + 7])
                self.d.qpos[a:a + 3] = R @ R0.T @ (self.d.qpos[a:a + 3] - t0) + org; self.d.qpos[a + 3:a + 7] = quat(R @ R0.T @ Rb.reshape(3, 3)); self.d.qvel[v:v + 6] = 0
        self.m.body_pos[self.sid], self.m.body_quat[self.sid] = org, quat(R); mujoco.mj_forward(self.m, self.d); self.run(.3)

    # Motion
    def fk(self, q):
        d = self.ikd; d.qpos[self.qa] = q; mujoco.mj_kinematics(self.m, d); mujoco.mj_comPos(self.m, d)
        R = d.xmat[self.hand].reshape(3, 3); return d.xpos[self.hand] + R @ TCP, R

    def ik(self, p, Rt, q0, ref=None):
        """Seven joints satisfy position (3) and orientation (3), with joint limits as least-squares bounds; lightly bias the redundant degree of freedom toward ref"""
        ref = self.q if ref is None else ref; w = .003
        def res(q):
            c, R = self.fk(q); er = .5 * sum(np.cross(R[:, i], Rt[:, i]) for i in range(3))
            return np.r_[p - c, er, w * (q - ref)]
        def jac(q):
            c, _ = self.fk(q); jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv)); mujoco.mj_jac(self.m, self.ikd, jp, jr, c, self.hand)
            return np.vstack([-jp[:, self.da], -jr[:, self.da], w * np.eye(7)])
        q = least_squares(res, np.clip(q0, self.lim[:, 0] + 1e-6, self.lim[:, 1] - 1e-6), jac, bounds=(self.lim[:, 0], self.lim[:, 1]), xtol=1e-10, ftol=1e-10, max_nfev=200).x
        r = res(q); return q if np.linalg.norm(r[:3]) < 5e-4 and np.linalg.norm(r[3:6]) < 5e-3 else None

    def solve(self, p, R, tries=8):
        """Solve from current pose, then alternate seeds; redundant arm configurations can otherwise get stuck at joint limits"""
        a = np.arctan2(p[1], p[0]); seeds = [self.q, np.r_[a, .3, 0, -1.8, 0, 3.4, .785], np.r_[a, .5, 0, -1.5, 0, 3.4, .785], np.r_[a, 0, 0, -2.2, 0, 3.2, .785]]
        for k in range(tries):
            q0 = seeds[k] if k < len(seeds) else self.rand.uniform(self.lim[:, 0], self.lim[:, 1])
            q = self.ik(p, R, q0)
            if q is not None: return q

    def joint_to(self, q1, sec):
        q0 = self.q.copy(); vmax = .8 if self.holding() else 2.0          # Slow joints to about 0.8 rad/s peak while holding products to avoid throwing them
        sec = max(sec, 1.5 * np.abs(q1 - q0).max() / vmax); n = max(1, round(sec / TICK))
        for i in range(n): s = (i + 1) / n; self.q = q0 + s * s * (3 - 2 * s) * (q1 - q0); self.d.ctrl[:7] = self.q; self.run(TICK)

    def move(self, p, R, sec):
        q = self.solve(p, R)
        if q is None: return False
        self.joint_to(q, sec); return True

    def line_to(self, p1, R, sec):
        """Move grasp point linearly to p1 with fixed orientation for cell entry/exit"""
        p0 = self.fk(self.q)[0]; n = max(1, round(sec / TICK))
        for i in range(n):
            s = (i + 1) / n; q = self.ik(p0 + s * s * (3 - 2 * s) * (p1 - p0), R, self.q)
            if q is None: return False
            self.q = q; self.d.ctrl[:7] = q; self.run(TICK)
        return True

    def jaw(self, width, sec=.4):
        """Finger opening in meters: 0 to 0.08"""
        a0, a1, n = self.d.ctrl[7], np.clip((KP_JAW * width / 2 + GRIP_F) / GAIN_JAW, 0, 255) if width > 0 else 0, max(1, round(sec / TICK))
        for i in range(n): self.d.ctrl[7] = a0 + (a1 - a0) * (i + 1) / n; self.run(TICK)

    def holding(self): return self.d.qpos[self.fing] > .004          # Incomplete closure (opening greater than 8 mm) indicates holding

    # Wrist-camera perception
    LOOKS = ((.22, .24, 38), (.20, .20, 30), (.15, .14, 20), (.12, .10, 10))      # Candidate views: distance from shelf front, height above shelf, downward pitch

    def look(self, shelf, cell):
        """Try candidate views in order, skipping unreachable poses or occluded markers"""
        lv, c = map(int, cell.split("-")[1:]); Rs, ts = shelf; why = "All cell inspection poses are unreachable"
        for back, up, pitch in self.LOOKS:
            p, R = Rs @ [-back, col_y(c), LEVELS[lv - 1] + up] + ts, hand_R(Rs[:, 0], np.deg2rad(pitch))
            if not self.move(p, R, 1.5): continue
            self.run(.3); ok, sc = self.scan(cell)
            if ok: return True, sc
            why = sc
        return False, why

    def camera(self):
        """RGB and per-pixel world coordinates; camera pose is joint-derived gripper pose plus mounting transform, including error"""
        rgb = self.image("wrist_cam"); self.rd.update_scene(self.d, camera="wrist_cam"); z = self.rd.render()
        Rc, tc = self.d.cam_xmat[self.cam].reshape(3, 3), self.d.cam_xpos[self.cam] + self.cam_off
        u, v = np.meshgrid(np.arange(640), np.arange(480))
        pc = np.stack([(u - 319.5) / self.f * z, -(v - 239.5) / self.f * z, -z], -1)
        return rgb, pc @ Rc.T + tc, z, Rc, tc

    def scan(self, cell):
        """Inspect once: localize cell from marker and segment its products"""
        lv, c = map(int, cell.split("-")[1:]); rgb, P, z, Rc, tc = self.camera()
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if ids is None or mark_id(lv, c) not in ids.flatten(): return False, "Cell marker not visible"
        cs = corners[list(ids.flatten()).index(mark_id(lv, c))][0]; p, s = mark_pos(lv, c) - [.004, 0, 0], MARK / 2
        obj = np.array([[p[0], p[1] + s, p[2] + s], [p[0], p[1] - s, p[2] + s], [p[0], p[1] - s, p[2] - s], [p[0], p[1] + s, p[2] - s]])
        ok, rv, tv = cv2.solvePnP(obj, cs.astype(float), self.K, None, flags=cv2.SOLVEPNP_IPPE)
        D = np.diag([1, -1, -1.]); Rs = Rc @ D @ cv2.Rodrigues(rv)[0]; ts = Rc @ D @ tv.flatten() + tc
        mk = np.zeros((480, 640), np.uint8); cv2.fillPoly(mk, [cs.astype(int)], 1)                 # Correct PnP depth using marker-surface depth
        ts = ts + Rs[:, 0] * float(np.median(((P[mk > 0] - ts) @ Rs)[:, 0]) - p[0])
        S = (P - ts) @ Rs; y0, zb = col_y(c), LEVELS[lv - 1]
        inside = (np.abs(S[..., 1] - y0) < CELL_W / 2 - .012) & (S[..., 2] > zb + LIP + .008) & (S[..., 2] < zb + .21) & (S[..., 0] > -.02) & (S[..., 0] < DEPTH - .012)   # Margins exclude shelf boards, lip, and dividers despite millimeter pose errors; extend front bound to -2 cm to preserve near-edge product faces
        inside &= ~((S[..., 0] < .01) & (S[..., 2] < zb + LIP + .003))
        edge = np.zeros_like(inside); edge[:, 1:] |= np.abs(np.diff(z, axis=1)) > .006; edge[1:, :] |= np.abs(np.diff(z, axis=0)) > .006
        n, lab = cv2.connectedComponents((inside & ~edge).astype(np.uint8), connectivity=4)
        items = []
        for k in range(1, n):
            m = lab == k
            if m.sum() < 150: continue
            pts = S[m]; items.append(dict(mask=m, pts=pts, front=float(np.percentile(pts[:, 0], 2)), top=float(np.percentile(pts[:, 2], 98))))
        items = [it for it in merge(items) if it["top"] > zb + .04]                      # Very low components are not products
        for it in items:                                                                # Use only a narrow front-face strip for lateral position, avoiding side spillover
            it["y"] = face_y(it["pts"], it["front"], SKUS[self.cells[cell][0]][2])
        items.sort(key=lambda it: it["front"])
        box = np.array([[0, y0 + CELL_W / 2, zb], [0, y0 - CELL_W / 2, zb], [0, y0 - CELL_W / 2, zb + .3], [0, y0 + CELL_W / 2, zb + .3]]) @ Rs.T + ts
        self.overlay = dict(corners=[cs], box=np.array([self.pix(q) for q in box]), mask=[it["mask"] for it in items])
        return True, dict(shelf=(Rs, ts), items=items)

    def pix(self, p):
        q = self.d.cam_xmat[self.cam].reshape(3, 3).T @ (p - self.d.cam_xpos[self.cam]); return int(319.5 + self.f * q[0] / -q[2]), int(239.5 - self.f * q[1] / -q[2])

    # Planning
    def plan(self, cell, sc):
        """Choose frontmost feasible item using visual position and catalog size; both finger channels and sides must be clear"""
        lv, c = map(int, cell.split("-")[1:]); _, wd, dp, h, _, _ = SKUS[self.cells[cell][0]]; Rs, ts = sc["shelf"]; zb = LEVELS[lv - 1]
        if (.08 - wd) / 2 < .006: return None, f"Product width {wd * 1000:.0f} mm exceeds safe clearance for the 80 mm gripper; use suction"
        zg = zb + float(np.clip(h / 2, .035, .10)); others = sc["items"]; why = "No graspable item in cell"
        for k, it in enumerate(others):
            y, x0 = it["y"], it["front"]; xg = x0 + min(dp / 2, .04) + .01   # Grasp 1 cm past product center to avoid squeezing cylinders outward
            near = np.vstack([o["pts"] for j, o in enumerate(others) if j != k]) if len(others) > 1 else np.zeros((0, 3))
            band = (near[:, 2] > zg - .03) & (near[:, 2] < zg + .03)
            side = band & (near[:, 0] < x0 + dp) & (np.abs(near[:, 1] - y) < wd / 2 + .03)               # Regions the fingers must enter
            if side.sum() > 30: why = "Insufficient finger clearance beside product"; continue
            if abs(y - col_y(c)) + wd / 2 + .03 > CELL_W / 2: why = "Product too close to divider for fingers"; continue
            if xg > HAND_FRONT:                                                       # Deep grasps also insert the palm into the cell
                if abs(y - col_y(c)) + HAND_HALF > CELL_W / 2: why = "Rear-row palm insertion would hit divider"; continue
                if any(abs(o["y"] - y) < HAND_HALF + wd / 2 and o["front"] < xg - HAND_FRONT for j, o in enumerate(others) if j != k):
                    why = "Rear-row palm insertion would hit neighboring products"; continue
            tgt = Rs @ [xg, y, zg] + ts; pre = Rs @ [-.07, y, zg] + ts; R = hand_R(Rs[:, 0])
            if self.solve(tgt, R) is None or self.solve(pre, R) is None: why = "Unreachable"; continue
            self.overlay.update(pick=k, grasp=self.pix(tgt)); return dict(pre=pre, tgt=tgt, R=R, open=min(wd + .025, .08), y=y, front=x0, zg=zg), None
        return None, why

    # One order
    RETRY = ("Empty grasp", "Gripper empty after withdrawal")          # These two failures guarantee no item reached the tote; retrying other failures could pick extra items

    def order(self, cell, tries=2):
        """Retry a failed order only when nothing was removed, up to tries attempts"""
        for k in range(tries):
            res, msg = self.attempt(cell, docked=k > 0)
            if res == "Success" or msg not in self.RETRY: break
        return res, msg + (f" (attempt {k + 1})" if k else "")

    def attempt(self, cell, docked=False):
        self.overlay = {}; self.stage = f"{cell}: dock"
        if not docked: self.dock(cell)
        guess = (rot_z(0), np.array([XF, 0, FLOOR]) - [0, col_y(int(cell.split("-")[2])), 0])       # Approximate shelf pose after docking, before observing
        self.stage = f"{cell}: look"; ok, sc = self.look(guess, cell)
        if not ok: return "Failure", sc
        n0 = len(sc["items"])
        if n0 == 0: return "Out of stock", "Cell is empty"
        g, why = self.plan(cell, sc); self.run(.4)
        if g is None: return "Failure", why
        self.stage = f"{cell}: approach"; self.jaw(g["open"], .3)
        if not self.move(g["pre"], g["R"], 1.2): return "Failure", "Pregrasp point unreachable"
        self.stage = f"{cell}: look again"; self.run(.2); g, why = self.refine(cell, sc, g)                     # Reinspect nearby to correct lateral position
        if g is None: self.safe(); return "Failure", why
        self.stage = f"{cell}: insert"; self.overlay = {}
        if not self.line_to(g["tgt"], g["R"], 1.0): return "Failure", "Insertion path unreachable"
        self.stage = f"{cell}: close"; self.jaw(0, .5); self.run(.3)
        if not self.holding():
            self.jaw(g["open"], .3); self.line_to(g["pre"], g["R"], .8); self.safe(); return "Failure", "Empty grasp"
        self.stage = f"{cell}: lift + retract"; self.line_to(g["tgt"] + [0, 0, .035], g["R"], .4); self.line_to(g["pre"] + [0, 0, .035], g["R"], 1.0)
        self.line_to(g["pre"] + [0, 0, .035] - g["R"][:, 2] * .15, g["R"], .7)                    # Withdraw another 15 cm before turning clear of shelf
        held = self.holding()
        self.stage = f"{cell}: to tote"; self.safe(); self.turn()
        if not self.move(np.r_[TOTE, TOTE_Z + .25], hand_R(np.r_[TOTE, 0], np.deg2rad(60)), 1.5): return "Failure", "Tote unreachable"
        self.jaw(.08, .3); self.run(.4)
        Rt = hand_R(np.r_[TOTE, 0], np.deg2rad(60)); self.line_to(np.r_[TOTE, TOTE_Z + .45], Rt, .8)   # Lift vertically 20 cm before turning to avoid tall stacks in the tote
        self.turn(); self.safe()
        self.stage = f"{cell}: verify"; ok, sc2 = self.look(sc["shelf"], cell); self.run(.3)
        if not ok: return "Verification mismatch", "Marker not recognized on reinspection"
        gone = not any(abs(it["front"] - g["front"]) < .02 and abs(it["y"] - g["y"]) < .025 for it in sc2["items"])
        if held and gone: return "Success", f"Items in cell: {len(sc['items'])} items -> {len(sc2['items'])} items"
        return "Verification mismatch", ("Gripper empty after withdrawal" if not held else "Product still at original position")

    def turn(self): self.move(TURN[0], hand_R(np.array([0, -1, 0]), np.deg2rad(TURN[1])), .8)

    def safe(self):
        """Return to safe point near the robot body; always pass here between shelf and tote to avoid sweeping the shelf"""
        self.move(SAFE[0], hand_R(np.array([1, 0, 0]), np.deg2rad(SAFE[1])), 1.0)

    def refine(self, cell, sc, g):
        """At pregrasp, camera is only tens of centimeters away; remeasure only the target's lateral position and front face"""
        lv, c = map(int, cell.split("-")[1:]); _, wd, dp, h, _, _ = SKUS[self.cells[cell][0]]; zb = LEVELS[lv - 1]
        Rs, ts = sc["shelf"]; _, P, z, _, _ = self.camera(); S = (P - ts) @ Rs
        near = (np.abs(S[..., 1] - g["y"]) < wd * .75) & (S[..., 0] > g["front"] - .02) & (S[..., 0] < g["front"] + .03) & (S[..., 2] > zb + LIP + .008) & (S[..., 2] < zb + h - .005)   # Stay above front lip to avoid mistaking it for product front
        pts = S[near]
        if len(pts) < 200: return g, None                                             # Keep original estimate if unclear
        front = float(np.percentile(pts[:, 0], 3)); y = face_y(pts, front, dp)
        if abs(y - g["y"]) > .03 or abs(front - g["front"]) > .03: return None, "Close and distant estimates differ too much; aborting"
        xg = front + min(dp / 2, .04) + .01; zg = g["zg"]
        g = dict(g, y=y, front=front, tgt=Rs @ [xg, y, zg] + ts, pre=Rs @ [-.07, y, zg] + ts)
        if not self.move(g["pre"], g["R"], .4): return None, "Pregrasp point unreachable"
        return g, None

    def swap_tote(self):
        """Replace tote by removing its contents; a real conveyor removes the full tote and supplies an empty one"""
        out = self.in_tote(); self.gone |= out
        for k, b in enumerate(sorted(out)):
            adr = self.m.jnt_qposadr[self.m.body_jntadr[b]]; self.d.qpos[adr:adr + 7] = [-2 - .2 * (k % 10), 2 + .2 * (k // 10), FLOOR + .05, 1, 0, 0, 0]
            self.d.qvel[self.m.jnt_dofadr[self.m.body_jntadr[b]]:][:6] = 0
        mujoco.mj_forward(self.m, self.d)

    def in_tote(self):
        """Simulation ground truth for statistics only"""
        return {b for _, ids in self.cells.values() for b in ids if np.all(np.abs(self.d.xpos[b][:2] - TOTE) < [.14, .2]) and self.d.xpos[b][2] < TOTE_Z + .4}   # Tote bounds; piled products may extend above walls when nearly full


def face_y(pts, front, dp):
    """Estimate lateral center by fitting a line to the narrow front strip, allowing a slightly angled product.
    Move the front midpoint inward along its normal by half the depth; using only the midpoint offsets an 8-degree tilted box by 4-5 mm"""
    st = pts[pts[:, 0] < front + .015]
    if len(st) < 30: return float(np.median(pts[:, 1]))
    lo, hi = np.percentile(st[:, 1], [3, 97]); st = st[(st[:, 1] > lo) & (st[:, 1] < hi)]
    b = np.polyfit(st[:, 1], st[:, 0], 1)[0] if hi - lo > .02 else 0.                # Front face: x = a + b*y
    b = float(np.clip(b, -.3, .3)); return float((lo + hi) / 2 - dp / 2 * b / np.hypot(1, b))


def merge(items):
    """Merge upper/lower fragments caused by depth discontinuities when they overlap laterally and are close in depth"""
    out = []
    for it in sorted(items, key=lambda it: it["front"]):
        for o in out:
            lo, hi = np.percentile(it["pts"][:, 1], [5, 95]); olo, ohi = np.percentile(o["pts"][:, 1], [5, 95])
            if min(hi, ohi) - max(lo, olo) > .6 * min(hi - lo, ohi - olo) and abs(it["front"] - o["front"]) < .02:
                o["mask"] = o["mask"] | it["mask"]; o["pts"] = np.vstack([o["pts"], it["pts"]]); o["top"] = max(o["top"], it["top"]); break
        else: out.append(it)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cam-err", type=float, default=0, help="Wrist-camera mounting calibration error in mm")
    ap.add_argument("--dock-err", type=float, nargs=3, default=[3, 3, 3], help="Docking error: longitudinal cm, lateral cm, yaw degrees")
    ap.add_argument("--view", action="store_true"); ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--out", default="franka_shelf.mp4")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    model, cells = build(rng)
    sim = FrankaShelf(model, cells, rng, (a.dock_err[0] / 100, a.dock_err[1] / 100, a.dock_err[2]), a.cam_err / 1000)
    if a.view: sim.viewer = mujoco.viewer.launch_passive(sim.m, sim.d)
    if not a.no_video: sim.video = cv2.VideoWriter(str(paths.out(a.out)), cv2.VideoWriter_fourcc(*"mp4v"), 25, (1280, 480))
    sim.run(.5); wins = right = 0
    for i in range(a.orders):
        if len(sim.in_tote()) >= 8: sim.swap_tote(); print("    (Tote has 8 items; replacing with an empty one)")
        before = sim.in_tote(); left = [k for k, (_, ids) in sim.cells.items() if any(b not in before and b not in sim.gone for b in ids)]
        cell = left[rng.integers(len(left))]; res, msg = sim.order(cell)
        new = sim.in_tote() - before; ok = len(new) == 1 and all(b in sim.cells[cell][1] for b in new)
        wins += res == "Success"; right += ok
        print(f"{i:3d} {cell} {sim.cells[cell][0]:4s} {res}: {msg}    Ground truth: new tote items {len(new)} items{', from correct cell' if ok else ''}", flush=True)
    print(f"Reported success {wins}/{a.orders}, ground-truth correct (exactly one item from requested cell): {right}/{a.orders}")
    if sim.video: sim.video.release(); print(f"Video:{paths.out(a.out)}")
    if sim.viewer: sim.viewer.close(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
