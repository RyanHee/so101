"""Shelf picking (scaled-down fulfillment warehouse): for an order such as A-2-1, dock at the shelf, localize the cell by markers, segment items, and pick the frontmost one into a tote.

Assume SLAM navigation is solved. Dock in front of the requested column with errors of +/-2 cm lateral, +/-1.5 cm longitudinal, and +/-3 degrees yaw by default.
Workflow using only camera and joint readings, without simulation ground truth:
  1. Order to cell: address A-level-column; look up dimensions in SKUS.
  2. Localize shelf: head camera detects top ArUco markers; PnP gives shelf pose relative to the arm.
  3. Segment items: use depth points inside the cell and split at depth discontinuities; no product recognition required.
  4. Plan the frontmost grasp using visual position and catalog dimensions; check finger clearance on both sides.
  5. Insert the horizontal gripper, close, lift over the lip, withdraw, and place in tote.
  6. Verify holding and confirm exactly one fewer item in the cell.

python src/shelf_pick.py --view                      # Open the viewer
python src/shelf_pick.py --orders 12                 # 12 random orders, report results and save video by default
python src/shelf_pick.py --orders 12 --cam-err 5     # Head-camera extrinsic calibration error of 5 mm
"""
import argparse, time
import cv2, mujoco, mujoco.viewer, numpy as np
import paths
from pick_cube import Sim

BASE = np.array([.0388, 0])                     # Base rotation axis
P_FIX = np.array([-.008, 0, -.09])              # Point on the fixed finger inner face, 1 cm from tip, in gripper coordinates; used for positioning
HOME = np.array([1.7, -1.6, 1.5, .9, 0.])       # Retract sideways to clear the head camera
TICK = .02
# Measured relation between fingertip opening (meters) and joint angle
GAP_MM, GAP_RAD = [4.3, 16.3, 32.1, 47.6, 62.8], [-.17, 0, .2, .4, .6]
def opening(w): return float(np.interp(w * 1000, GAP_MM, GAP_RAD))

# Shelf frame: origin at front-bottom center, x inward, y left, z up
CELL_W, WALL, DEPTH = .10, .004, .12            # Cell inner width, divider thickness, and depth
LEVELS, TOP, BOARD, LIP = (.07, .18), .29, .006, .012   # Two shelf surface heights, top height, board thickness, and front lip height
MARK, MARK_Z = .04, TOP + .0325                 # ArUco side length and center height, one on the top fascia per column
XF = .29                                        # Nominal shelf-front distance from base after docking
GRAB_DZ = .032                                  # Grasp 3.2 cm above shelf to clear the lip
def col_y(c): return (2 - c) * (CELL_W + WALL)  # Column 1 left (+y), column 3 right
def cell_name(lv, c): return f"A-{lv}-{c}"

# Product catalog: shape, width (lateral), depth, height, color
SKUS = {"yogurt": ("box", .026, .026, .055, (.9, .9, .95)), "cola": ("cyl", .026, .026, .05, (.8, .1, .1)),
        "biscuits": ("box", .032, .018, .05, (.95, .55, .1)), "mineral water": ("cyl", .022, .022, .065, (.4, .7, .95)),
        "chewing gum": ("box", .022, .022, .04, (.2, .7, .3)), "chips": ("cyl", .028, .028, .06, (.95, .85, .2))}
TOTE = np.array([.13, -.24])                    # Tote


def yaw_R(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def quat(R): q = np.zeros(4); mujoco.mju_mat2Quat(q, R.flatten()); return q


def build(rng, per_cell=3):
    spec = mujoco.MjSpec.from_file(str(paths.ROBOT / "scene_cubes.xml"))
    for c in ("red", "green", "blue"): spec.delete(spec.body(f"cube_{c}"))
    w, BOX, CYL = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    sh = w.add_body(name="shelf", pos=[XF, 0, 0]); grey, white = [.75, .75, .78, 1], [1, 1, 1, 1]
    half = 1.5 * (CELL_W + WALL)
    def plate(size, pos, rgba=grey): sh.add_geom(type=BOX, size=size, pos=pos, rgba=rgba)
    for k in range(4): plate([DEPTH / 2, WALL / 2, TOP / 2], [DEPTH / 2, half - k * (CELL_W + WALL), TOP / 2])          # Side walls and dividers
    for z in (*LEVELS, TOP): plate([DEPTH / 2, half, BOARD / 2], [DEPTH / 2, 0, z - BOARD / 2])                   # Shelves and top board
    plate([.002, half, TOP / 2], [DEPTH + .002, 0, TOP / 2])                                                         # Back panel
    for z in LEVELS: plate([.0015, half, LIP / 2], [.0015, 0, z + LIP / 2], [.85, .85, .88, 1])                       # Front lip
    plate([.002, half, .0275], [.002, 0, TOP + .0325], white)                                                       # Top fascia with white background
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); cell = MARK / 6
    for c in (1, 2, 3):                                                                                             # ArUco markers assembled from small black squares
        img = cv2.aruco.generateImageMarker(dic, c, 6)
        for i in range(6):
            for j in range(6):
                if img[i, j] < 128: sh.add_geom(type=BOX, size=[.0005, cell / 2, cell / 2], rgba=[0, 0, 0, 1],
                                                pos=[-.0005, col_y(c) + MARK / 2 - (j + .5) * cell, MARK_Z + MARK / 2 - (i + .5) * cell])
    for dx, dy, sx, sy in ((.05, 0, .003, .053), (-.05, 0, .003, .053), (0, .05, .053, .003), (0, -.05, .053, .003)):   # Tote
        w.add_geom(type=BOX, size=[sx, sy, .025], pos=[TOTE[0] + dx, TOTE[1] + dy, .025], rgba=[.2, .4, .8, 1])
    f = np.array([.31, 0, .14]) - [-.06, 0, .42]; f /= np.linalg.norm(f); x = np.cross(f, [0, 0, 1]); x /= np.linalg.norm(x)
    w.add_camera(name="head_cam", pos=[-.06, 0, .42], quat=quat(np.c_[x, np.cross(-f, x), -f]), fovy=58)            # Head camera mounted on robot
    # One SKU per cell, single file with randomized gaps, lateral positions, and angles
    cells, names = {}, list(SKUS); rng.shuffle(names); k = 0
    for lv in (1, 2):
        for c in (1, 2, 3):
            sku = names[k]; k += 1; shape, wd, dp, h, col = SKUS[sku]; x = .003; ids = []
            for n in range(per_cell):
                x += rng.uniform(.002, .006) if n == 0 else rng.uniform(.008, .018)
                b = w.add_body(name=f"item_{lv}{c}{n}", pos=[XF + x + dp / 2, col_y(c) + rng.uniform(-.006, .006), LEVELS[lv - 1] + h / 2 + 1e-4],
                                quat=quat(yaw_R(rng.uniform(-.17, .17)))); b.add_freejoint()
                if shape == "box": b.add_geom(type=BOX, size=[dp / 2, wd / 2, h / 2], rgba=[*col, 1], mass=.03, condim=4, friction=[1, .005, .0001])
                else: b.add_geom(type=CYL, size=[wd / 2, h / 2], rgba=[*col, 1], mass=.03, condim=4, friction=[1, .005, .0001])
                ids.append(f"item_{lv}{c}{n}"); x += dp
            cells[cell_name(lv, c)] = (sku, ids)
    return spec.compile(), cells


class ShelfSim(Sim):
    def __init__(self, model, cells, rng, dock_err=(.02, .015, 3), cam_err=0.0):
        super().__init__(model); m = self.m
        self.cells = {k: (s, [m.body(i).id for i in ids]) for k, (s, ids) in cells.items()}
        self.rng, self.dock_err, self.sid = rng, dock_err, m.body("shelf").id
        self.rd = mujoco.Renderer(m, 480, 640); self.rd.enable_depth_rendering()
        c = m.camera("head_cam").id; self.cam = c; self.f = 240 / np.tan(np.deg2rad(m.cam_fovy[c]) / 2)
        self.K = np.array([[self.f, 0, 319.5], [0, self.f, 239.5], [0, 0, 1]])
        e = rng.normal(size=3); self.cam_off = cam_err * e / np.linalg.norm(e) if cam_err else np.zeros(3)   # Fixed head-camera extrinsic calibration error
        self.viewer = self.video = None; self.view_t = 0.0; self.stage = ""; self.overlay = {}
        self.qa, self.da = self.qadr, self.dadr; self.q = HOME.copy()
        self.d.qpos[self.qa] = self.d.ctrl[:5] = HOME; self.d.ctrl[5] = 0; mujoco.mj_forward(m, self.d)

    # Simulation stepping and display
    def run(self, sec):
        for _ in range(max(1, round(sec / TICK))):
            t0 = time.perf_counter()
            for _ in range(round(TICK / self.m.opt.timestep)): mujoco.mj_step(self.m, self.d)
            if (self.viewer or self.video) and self.d.time - self.view_t >= .04 - 1e-9:
                self.view_t = self.d.time; self.show()
                if self.viewer: self.viewer.sync(); time.sleep(max(0, .04 - (time.perf_counter() - t0)))

    def show(self):
        """Left: head camera with detected markers (green), target cell (yellow), segmented items (colors), and grasp point (red). Right: wrist camera"""
        h, wr = self.image("head_cam"), self.image("wrist_cam"); o = self.overlay
        if "mask" in o:
            for k, mk in enumerate(o["mask"]):
                col = np.array((255, 0, 255) if k == 0 else (0, 200, 255)); h[mk] = (.5 * h[mk] + .5 * col).astype(np.uint8)
        if "corners" in o: cv2.polylines(h, [c.astype(int) for c in o["corners"]], True, (0, 255, 0), 2)
        if "box" in o: cv2.polylines(h, [o["box"]], True, (255, 255, 0), 1)
        if "grasp" in o: cv2.circle(h, o["grasp"], 5, (255, 0, 0), -1)
        for im, t in ((h, f"head_cam  {self.stage}"), (wr, "wrist_cam")):
            cv2.putText(im, t, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 4); cv2.putText(im, t, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 0), 2)
        frame = np.hstack([h, wr])[..., ::-1]
        if self.video: self.video.write(frame)
        if self.viewer: cv2.imshow("shelf", frame); cv2.waitKey(1)

    # Docking: simulate navigation error by moving the shelf and its products together
    def dock(self, cell):
        c = int(cell.split("-")[2]); ex, ez, ea = self.dock_err
        yaw = np.deg2rad(self.rng.uniform(-ea, ea)); R = yaw_R(yaw)
        org = np.array([XF + self.rng.uniform(-ez, ez), self.rng.uniform(-ex, ex), 0]) - R @ [0, col_y(c), 0]
        R0, t0 = self.d.xmat[self.sid].reshape(3, 3).copy(), self.d.xpos[self.sid].copy()
        for _, ids in self.cells.values():
            for b in ids:
                a = self.m.jnt_qposadr[self.m.body_jntadr[b]]; p = self.d.qpos[a:a + 3]; Rb = np.zeros(9); mujoco.mju_quat2Mat(Rb, self.d.qpos[a + 3:a + 7])
                self.d.qpos[a:a + 3] = R @ R0.T @ (p - t0) + org; self.d.qpos[a + 3:a + 7] = quat(R @ R0.T @ Rb.reshape(3, 3))
                self.d.qvel[self.m.jnt_dofadr[self.m.body_jntadr[b]]:][:6] = 0
        self.m.body_pos[self.sid], self.m.body_quat[self.sid] = org, quat(R); mujoco.mj_forward(self.m, self.d); self.run(.3)

    # Head-camera perception
    def head(self):
        """Return RGB and per-pixel world coordinates using calibrated extrinsics, including calibration error"""
        rgb = self.image("head_cam"); self.rd.update_scene(self.d, camera="head_cam"); z = self.rd.render()
        Rc, tc = self.d.cam_xmat[self.cam].reshape(3, 3), self.d.cam_xpos[self.cam] + self.cam_off
        u, v = np.meshgrid(np.arange(640), np.arange(480))
        pc = np.stack([(u - 319.5) / self.f * z, -(v - 239.5) / self.f * z, -z], -1)
        return rgb, pc @ Rc.T + tc, z, Rc, tc

    def locate_shelf(self, rgb, Rc, tc):
        """ArUco markers -> PnP -> shelf pose in robot coordinates"""
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if ids is None: return None
        obj, img = [], []
        for cs, i in zip(corners, ids.flatten()):
            if i not in (1, 2, 3): continue
            y, z, s = col_y(i), MARK_Z, MARK / 2
            obj += [[-.001, y + s, z + s], [-.001, y - s, z + s], [-.001, y - s, z - s], [-.001, y + s, z - s]]; img += list(cs[0])
        if len(obj) < 4: return None
        ok, rv, tv = cv2.solvePnP(np.array(obj, float), np.array(img, float), self.K, None)
        D = np.diag([1, -1, -1.]); Rcv = cv2.Rodrigues(rv)[0]
        self.overlay["corners"] = [c[0] for c in corners]
        return Rc @ D @ Rcv, Rc @ D @ tv.flatten() + tc, len(obj) // 4, corners

    def scan(self, cell):
        """Capture, localize shelf, and segment target-cell items. Return (success, explanation or data)"""
        lv, c = map(int, cell.split("-")[1:]); rgb, P, z, Rc, tc = self.head()
        pose = self.locate_shelf(rgb, Rc, tc)
        if pose is None: return False, "Shelf markers not visible"
        Rs, ts, nm, corners = pose
        mk = np.zeros((480, 640), np.uint8); cv2.fillPoly(mk, [c[0].astype(int) for c in corners], 1)   # Correct PnP depth using measured marker-surface depth
        ts = ts + Rs[:, 0] * float(np.median(((P[mk > 0] - ts) @ Rs)[:, 0]) + .0008)
        S = (P - ts) @ Rs                                        # Per-pixel positions in shelf coordinates
        y0, zb = col_y(c), LEVELS[lv - 1]
        inside = (np.abs(S[..., 1] - y0) < CELL_W / 2 - .003) & (S[..., 2] > zb + .003) & (S[..., 2] < zb + .1) & (S[..., 0] > .002) & (S[..., 0] < DEPTH - .004)
        inside &= ~((S[..., 0] < .006) & (S[..., 2] < zb + LIP + .002))                 # Remove front lip
        edge = np.zeros_like(inside); dz = .005                                         # Split individual items at depth discontinuities
        edge[:, 1:] |= np.abs(np.diff(z, axis=1)) > dz; edge[1:, :] |= np.abs(np.diff(z, axis=0)) > dz
        n, lab = cv2.connectedComponents((inside & ~edge).astype(np.uint8), connectivity=4)
        items = []
        for k in range(1, n):
            mk = lab == k
            if mk.sum() < 60: continue
            s = S[mk]; items.append(dict(mask=mk, front=float(np.percentile(s[:, 0], 3)), y=float((np.percentile(s[:, 1], 3) + np.percentile(s[:, 1], 97)) / 2),
                                         top=float(np.percentile(s[:, 2], 97))))
        items.sort(key=lambda it: it["front"])
        box = np.array([[0, y0 + CELL_W / 2, zb], [0, y0 - CELL_W / 2, zb], [0, y0 - CELL_W / 2, zb + .1], [0, y0 + CELL_W / 2, zb + .1]]) @ Rs.T + ts
        self.overlay.update(box=np.array([self.pix(p) for p in box]), mask=[it["mask"] for it in items])
        return True, dict(shelf=(Rs, ts), markers=nm, items=items)

    def pix(self, p):
        q = self.d.cam_xmat[self.cam].reshape(3, 3).T @ (p - self.d.cam_xpos[self.cam]); return int(319.5 + self.f * q[0] / -q[2]), int(239.5 - self.f * q[1] / -q[2])

    # Motion
    def ik(self, p, q):
        """Move fixed-finger point to p, fingers forward and opening horizontally. Five joints satisfy five constraints"""
        m, d = self.m, self.ik_d; q = q.copy()
        for _ in range(250):
            d.qpos[self.qa] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); A = d.xmat[self.grip].reshape(3, 3); c = d.xpos[self.grip] + A @ P_FIX; f, x = -A[:, 2], A[:, 0]
            e = np.r_[p - c, -.1 * f[2], -.1 * x[2]]
            if np.linalg.norm(e) < 2e-4 and A[2, 1] > 0: return q
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, jr, c, self.grip)
            J = np.vstack([jp, .1 * (jr[0] * f[1] - jr[1] * f[0]), .1 * (jr[0] * x[1] - jr[1] * x[0])])[:, self.da]
            q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(5), e), -.2, .2), self.range[:, 0], self.range[:, 1])
        return None

    def solve(self, p):
        a = np.arctan2(p[1], p[0] - BASE[0])
        for q in (self.q, np.array([a, .0, -1.4, -1.7, 0]), np.array([a, .23, 1.0, -1.22, -1.52]), np.array([a, -.5, .5, 0, 1.57]),
                  np.array([a, .01, -1.47, -1.73, 1.57]), np.array([a, -1, 1, 0, -1.57])):
            r = self.ik(p, q)
            if r is not None: return r

    def joint_to(self, q1, sec):
        q0 = self.q.copy(); n = max(1, round(sec / TICK))
        for i in range(n): s = (i + 1) / n; self.q = q0 + s * s * (3 - 2 * s) * (q1 - q0); self.d.ctrl[:5] = self.q; self.run(TICK)

    def line_to(self, p0, p1, sec):
        """Move gripper linearly from p0 to p1 to enter or leave the cell"""
        n = max(1, round(sec / TICK))
        for i in range(n):
            s = (i + 1) / n; q = self.ik(p0 + s * s * (3 - 2 * s) * (p1 - p0), self.q)
            if q is None: return False
            self.q = q; self.d.ctrl[:5] = q; self.run(TICK)
        return True

    def jaw(self, a, sec=.5):
        a0, n = self.d.ctrl[5], max(1, round(sec / TICK))
        for i in range(n): self.d.ctrl[5] = a0 + (a - a0) * (i + 1) / n; self.run(TICK)

    def ready(self, p):
        """Ready point: 0.20 m from axis, height 0.16 m, along target bearing and a few cm outside shelf; enter and leave linearly"""
        a = np.arctan2(p[1], p[0] - BASE[0]); return np.r_[BASE + .20 * np.array([np.cos(a), np.sin(a)]), .16]

    def holding(self): return self.d.qpos[self.m.joint("gripper").qposadr[0]] > opening(.012)

    # One order
    def plan(self, cell, scan):
        """Plan frontmost item using visual position and catalog size. Return (pregrasp, grasp, opening angle) or failure reason"""
        lv, c = map(int, cell.split("-")[1:]); sku = self.cells[cell][0]; _, wd, dp, h, _ = SKUS[sku]
        Rs, ts = scan["shelf"]; it = scan["items"][0]
        cs = np.array([it["front"] + dp / 2, it["y"], LEVELS[lv - 1] + min(GRAB_DZ, h - .008)])          # Product center in shelf coordinates
        cw = Rs @ cs + ts; q = self.solve(cw)
        if q is None: return None, "Unreachable"
        self.ik_d.qpos[self.qa] = q; mujoco.mj_kinematics(self.m, self.ik_d); xg = self.ik_d.xmat[self.grip].reshape(3, 3)[:, 0]   # Finger opening axis; moving finger is on +xg side
        xg = np.r_[xg[:2], 0]; xg /= np.linalg.norm(xg)
        side = float((Rs.T @ xg)[1])                       # Moving-finger side relative to shelf (+1 left, -1 right)
        gap_fixed = CELL_W / 2 - (-side) * (it["y"] - col_y(c)) - wd / 2     # Product-to-divider clearance on fixed-finger side
        gap_move = CELL_W / 2 - side * (it["y"] - col_y(c)) - wd / 2        # Moving-finger-side clearance
        if gap_fixed < .009: return None, f"Only {gap_fixed * 1000:.0f} mm fixed-finger clearance; insufficient space"
        w_open = min(wd + .018, wd + gap_move - .002)
        if w_open < wd + .008: return None, f"Only {gap_move * 1000:.0f} mm moving-finger clearance; cannot open"
        tgt = cw - xg * (wd / 2 + .004)
        u = np.r_[tgt[:2] - BASE, 0]; u /= np.linalg.norm(u)                 # Insertion direction from base axis toward target, required by the five-axis arm
        front_w = Rs @ [0, it["y"], cs[2]] + ts; depth = (tgt - front_w) @ u     # Target depth behind shelf front
        pre = tgt - u * (depth + .016)                                         # Pregrasp: fingertips about 6 mm outside shelf
        self.overlay["grasp"] = self.pix(cw)
        return (pre, tgt, opening(w_open), wd), None

    def order(self, cell):
        """Process order: dock, capture, plan, grasp, tote placement, verification. Return (result, explanation)"""
        self.overlay = {}; self.stage = f"{cell}: dock"; self.dock(cell)
        self.stage = f"{cell}: scan"; ok, sc = self.scan(cell); self.run(.3)
        if not ok: return "Failure", sc
        if not sc["items"]: return "Out of stock", "Cell is empty"
        n0 = len(sc["items"]); plan, why = self.plan(cell, sc)
        if plan is None: return "Failure", why
        pre, tgt, a_open, wd = plan
        ready = self.ready(pre); q = self.solve(ready)
        if q is None or self.solve(pre) is None: return "Failure", "Pregrasp point unreachable"
        self.stage = f"{cell}: approach"; self.joint_to(q, 1.3); self.d.ctrl[5] = a_open           # First move to the ready point in front of shelf
        if not self.line_to(ready, pre, .8): return "Failure", "Pregrasp point unreachable"                         # Then move linearly to cell opening
        self.stage = f"{cell}: insert"
        if not self.line_to(pre, tgt, 1.0): return "Failure", "Insertion path unreachable"
        self.stage = f"{cell}: close"; self.jaw(-.17, .5); self.run(.3)
        if not self.holding():
            self.jaw(a_open, .3); self.line_to(tgt, pre, .8); self.line_to(pre, ready, .6); self.joint_to(HOME, 1.2); return "Failure", "Empty grasp"
        self.stage = f"{cell}: lift + retract"; up = tgt + [0, 0, .018]; self.line_to(tgt, up, .4); self.line_to(up, pre + [0, 0, .018], 1.0); self.line_to(pre + [0, 0, .018], ready, .6)
        self.stage = f"{cell}: to tote"; q = self.solve(np.r_[TOTE, .13])
        self.joint_to(q, 1.3); self.jaw(.4, .3); self.run(.4)
        self.stage = f"{cell}: verify"; self.joint_to(HOME, 1.3); self.overlay = {}
        ok, sc2 = self.scan(cell); n1 = len(sc2["items"]) if ok else -1; self.run(.3)
        return ("Success" if n1 == n0 - 1 else "Verification mismatch"), f"Items in cell: {n0} items -> {n1} items"

    def truth(self, cell, before):
        """Ground truth for statistics only: products newly added to tote"""
        now = {b for _, ids in self.cells.values() for b in ids if np.abs(self.d.xpos[b][:2] - TOTE).max() < .05 and self.d.xpos[b][2] < .06}
        new = now - before; right = new and all(b in self.cells[cell][1] for b in new)
        return now, len(new), bool(right)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cam-err", type=float, default=0, help="Head-camera extrinsic calibration error in mm")
    ap.add_argument("--dock-err", type=float, nargs=3, default=[2, 1.5, 3], help="Docking error: lateral cm, longitudinal cm, yaw degrees")
    ap.add_argument("--view", action="store_true"); ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--out", default="shelf_pick.mp4")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    model, cells = build(rng)
    sim = ShelfSim(model, cells, rng, (a.dock_err[0] / 100, a.dock_err[1] / 100, a.dock_err[2]), a.cam_err / 1000)
    if a.view: sim.viewer = mujoco.viewer.launch_passive(sim.m, sim.d)
    if not a.no_video: sim.video = cv2.VideoWriter(str(paths.out(a.out)), cv2.VideoWriter_fourcc(*"mp4v"), 25, (1280, 480))
    sim.run(.5); in_tote, wins, right = set(), 0, 0
    for i in range(a.orders):
        left = [k for k, (_, ids) in sim.cells.items() if any(b not in in_tote for b in ids)]
        cell = left[rng.integers(len(left))]
        res, msg = sim.order(cell); in_tote2, n_new, ok = sim.truth(cell, in_tote); in_tote = in_tote2
        wins += res == "Success"; right += n_new == 1 and ok
        print(f"{i:3d} {cell} {sim.cells[cell][0]:4s} {res}: {msg}    Ground truth: new tote items {n_new} items{', from correct cell' if ok else ''}", flush=True)
    print(f"Reported success {wins}/{a.orders}, ground-truth correct (exactly one item from requested cell): {right}/{a.orders}")
    if sim.video: sim.video.release(); print(f"Video:{paths.out(a.out)}")
    if sim.viewer: sim.viewer.close(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
