"""Generate YOLO-seg training data in simulation (images and segmentation labels without manual annotation).
python src/get_assets.py            # Download real textures, photos, and object cutouts first (once only)
python src/make_dataset.py --n 6000
python src/make_dataset.py --n 24 --out output/preview                  # Preview a few images
python src/make_dataset.py --n 24 --out output/preview --mode plain     # Use a single mode: plain / real / photo
Each run first clears the --out directory (default: data/datasets/cube).

Half global-camera views and half wrist-camera views; the only class is cube. With default --mode mix, randomly choose a method for each image:
  real  45%  Apply scanned table textures and add real object cutouts, tape outlines, pens, and other clutter
  photo 40%  Composite rendered robot, cubes, and shadows over real photo backgrounds
  plain 15%  Solid-color table, matching the simulation in pick_cube.py
Finally add camera artifacts: lens distortion, color casts, exposure, vignetting, blur, noise, and JPEG compression.
"""
import argparse, shutil
from pathlib import Path
import cv2, mujoco, numpy as np
import pick_cube as P, paths

A = paths.DATA / "assets"
N_CUBE, N_OTHER, W, H, TEX = 8, 8, 640, 480, 2048
G = mujoco.mjtGeom


def build(tmp):
    """Add cubes, distractors, replaceable table textures, and two extra lights to the original scene"""
    s = mujoco.MjSpec.from_file(str(P.XML))
    for n in P.CUBES: s.delete(s.body(f"cube_{n}"))
    cv2.imwrite(str(tmp / "t.png"), np.full((TEX, TEX, 3), 255, np.uint8))
    s.add_texture(name="table", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str((tmp / "t.png").resolve()))
    s.add_material(name="table").textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "table"
    for i in range(2): s.worldbody.add_light(name=f"extra{i}", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, 0, 1.5], dir=[0, 0, -1])
    s.add_material(name="cube"); s.visual.quality.shadowsize = 8192     # Finer shadow edges
    def add(name, typ, size, **kw):
        b = s.worldbody.add_body(name=name, pos=[0, 0, -1]); b.mocap = True     # mocap: set positions directly without physics
        b.add_geom(name=name, type=typ, size=size, contype=0, conaffinity=0, **kw)
    for i in range(N_CUBE): add(f"cube{i}", G.mjGEOM_BOX, [0.01] * 3, material="cube")
    for i in range(N_OTHER):                    # Spheres, cylinders, bars, and pens
        add(f"other{i}", *[(G.mjGEOM_SPHERE, [0.011, 0, 0]), (G.mjGEOM_CYLINDER, [0.010, 0.010, 0]),
                           (G.mjGEOM_BOX, [0.035, 0.008, 0.005]), (G.mjGEOM_BOX, [0.07, 0.004, 0.004])][i % 4])
    return s.compile()


def color(rng, neutral=0.25):
    u = rng.random()                            # White, gray, black / random colors
    hsv = [rng.integers(0, 180), rng.integers(0, 40), rng.choice([rng.integers(15, 60), rng.integers(60, 200), rng.integers(200, 256)])] \
        if u < neutral else [rng.integers(0, 180), rng.integers(110, 256), rng.integers(60, 256)]
    return (cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2RGB)[0, 0] / 255.0).tolist()


class Assets:
    def __init__(self, rng):
        self.rng = rng
        self.tex, self.photo, self.cut = (sorted((A / d).glob(p)) for d, p in (("textures", "*.jpg"), ("photos", "*.jpg"), ("cutouts", "*.png")))
        if not (self.tex and self.photo and self.cut): raise SystemExit("Missing assets; run python src/get_assets.py first")

    def read(self, files, flag=cv2.IMREAD_COLOR):
        im = cv2.imread(str(files[self.rng.integers(len(files))]), flag)
        return cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA if im.shape[2] == 4 else cv2.COLOR_BGR2RGB)

    def texture(self, size):
        """Random texture, randomly scaled and tiled to size x size with slight color variation"""
        t = self.read(self.tex); k = int(size / self.rng.uniform(1, 3)); t = cv2.resize(t, (k, k), interpolation=cv2.INTER_AREA)
        t = np.rot90(t, self.rng.integers(4)); n = -(-size // k); t = np.tile(t, (n, n, 1))[:size, :size]
        return np.clip(t * self.rng.uniform(0.7, 1.5) * self.rng.uniform(0.9, 1.1, 3), 0, 255).astype(np.uint8)

    def background(self, wrist):
        """Random photo crop (smaller for the closer wrist camera) or a texture"""
        if self.rng.random() < 0.3: return cv2.resize(self.texture(W), (W, H))
        im = self.read(self.photo); h, w = im.shape[:2]
        k = self.rng.uniform(0.25, 0.7) if wrist else self.rng.uniform(0.5, 1); cw = int(min(w, h * W / H) * k); ch = int(cw * H / W)
        x, y = self.rng.integers(0, w - cw + 1), self.rng.integers(0, h - ch + 1)
        im = cv2.resize(im[y:y + ch, x:x + cw], (W, H), interpolation=cv2.INTER_CUBIC)
        return im[:, ::-1].copy() if self.rng.random() < 0.5 else im

    def clutter(self, im, unit):
        """Draw non-cube objects. unit is the approximate pixel size of 2 cm. Avoid filled squares that could resemble cube tops"""
        rng = self.rng; h, w = im.shape[:2]; im = np.ascontiguousarray(im)
        for _ in range(rng.integers(0, 7)):
            c = [int(255 * v) for v in color(rng)]; x, y = int(rng.integers(w)), int(rng.integers(h)); a = rng.uniform(0, 180)
            th = max(2, int(unit * rng.uniform(0.1, 0.5))); s = unit * rng.uniform(1.5, 8); kind = rng.integers(5)
            box = lambda r: cv2.boxPoints(((x, y), (s, s * r), a)).astype(int)
            if kind == 0: cv2.polylines(im, [box(rng.uniform(0.5, 1))], True, c, th, cv2.LINE_AA)            # Tape outlines
            elif kind == 1: cv2.fillPoly(im, [box(rng.uniform(0.05, 0.45))], c, cv2.LINE_AA)                  # Bars, tape, and paper
            elif kind == 2: cv2.circle(im, (x, y), int(s / 2), c, -1 if rng.random() < 0.7 else th, cv2.LINE_AA)   # Plates and rings
            elif kind == 3: cv2.polylines(im, [(np.cumsum(rng.normal(0, s / 3, (12, 2)), 0) + (x, y)).astype(int)], False, c, max(2, th // 2), cv2.LINE_AA)  # Wires
            else: cv2.putText(im, "".join(chr(v) for v in rng.integers(65, 91, 6)), (x, y), 0, unit / 25, c, max(1, th // 3), cv2.LINE_AA)
        for _ in range(rng.integers(0, 5)):     # Real object cutouts
            o = self.read(self.cut, cv2.IMREAD_UNCHANGED); s = unit * rng.uniform(2, 7) / max(o.shape[:2])
            o = cv2.resize(o, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR); oh, ow = o.shape[:2]
            d = int(np.hypot(oh, ow)) + 2; M = cv2.getRotationMatrix2D((ow / 2, oh / 2), rng.uniform(0, 360), 1); M[:, 2] += (d - ow) / 2, (d - oh) / 2
            o = cv2.warpAffine(o, M, (d, d)); x, y = int(rng.integers(-d // 2, w - d // 2)), int(rng.integers(-d // 2, h - d // 2))
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + d, w), min(y + d, h)
            if x1 <= x0 or y1 <= y0: continue
            o = o[y0 - y:y1 - y, x0 - x:x1 - x]; al = o[..., 3:] / 255.0
            im[y0:y1, x0:x1] = (im[y0:y1, x0:x1] * (1 - al) + o[..., :3] * al).astype(np.uint8)
        return im


def distort(img, ids, rng):
    """Lens distortion: transform images and labels together to keep them aligned"""
    k = rng.uniform(-0.25, 0.08); f = W / 2
    y, x = np.mgrid[0:H, 0:W].astype(np.float32); x = (x - W / 2) / f; y = (y - H / 2) / f; r2 = x * x + y * y
    s = (1 - k * r2) / max(1.0, 1 - k * 1.0)    # Normalize to prevent black borders
    mx, my = (x * s * f + W / 2).astype(np.float32), (y * s * f + H / 2).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), \
        cv2.remap(ids.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE).astype(int)


def camera_effects(img, rng):
    img = img.astype(np.float32)                                                                             # Auto exposure and color casts
    img *= np.clip(rng.uniform(70, 175) / max(img.mean(), 1), 0.5, 3.5) * rng.uniform(0.85, 1.15, 3)
    if rng.random() < 0.3:                                                                                   # Local glare
        g = np.zeros((H // 8, W // 8), np.float32); cv2.circle(g, (int(rng.integers(W // 8)), int(rng.integers(H // 8))), int(rng.integers(4, 20)), 1, -1)
        img += cv2.resize(cv2.GaussianBlur(g, (0, 0), 8), (W, H))[..., None] * rng.uniform(40, 200)
    if rng.random() < 0.4:                                                                                   # Vignetting
        y, x = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]; img *= (1 - rng.uniform(0.1, 0.5) * (x * x + y * y) / 2)[..., None]
    if rng.random() < 0.25:                                                                                  # Motion blur
        n = int(rng.integers(3, 13)); k = np.zeros((n, n), np.float32); a = rng.uniform(0, np.pi); v = np.array([np.cos(a), np.sin(a)]) * n / 2
        cv2.line(k, tuple(int(q) for q in n / 2 - v), tuple(int(q) for q in n / 2 + v), 1, 1); img = cv2.filter2D(img, -1, k / max(k.sum(), 1))
    elif rng.random() < 0.6: img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.6))                     # Defocus
    if rng.random() < 0.3: img += rng.uniform(0.3, 1.2) * (img - cv2.GaussianBlur(img, (0, 0), 1.5))         # In-camera sharpening
    img = 255 * (np.clip(img, 0, 255) / 255) ** rng.uniform(0.75, 1.3)
    img += rng.normal(0, 1, img.shape) * (rng.uniform(0, 5) + np.sqrt(np.maximum(img, 0)) * rng.uniform(0, 0.5))
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [1, int(rng.integers(35, 96))])[1], 1)


def full_area(m, d, g, c):
    """Expected unoccluded cube size in pixels, used to estimate occlusion"""
    s = np.array([[a, b, e] for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)]) * m.geom_size[g]
    p = (s @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - d.cam_xpos[c]) @ d.cam_xmat[c].reshape(3, 3)
    if (p[:, 2] > -0.005).any(): return 1e9
    f = H / 2 / np.tan(np.deg2rad(m.cam_fovy[c]) / 2); uv = np.stack([W / 2 - f * p[:, 0] / p[:, 2], H / 2 + f * p[:, 1] / p[:, 2]], 1)
    box = np.float32([[0, 0], [W, 0], [W, H], [0, H]]); return max(cv2.intersectConvexConvex(cv2.convexHull(np.float32(uv)), box)[0], 1.0)


def lookat(pos, target, roll):
    z = pos - target; z /= np.linalg.norm(z); up = np.array([np.cos(roll), np.sin(roll), 0.2]); x = np.cross(up, z); x /= np.linalg.norm(x)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.stack([x, np.cross(z, x), z], 1).ravel()); return q


def main(n, seed, out, only="mix"):
    root = paths.at_root(out)
    if root.exists(): shutil.rmtree(root)
    for sp in ("train", "val"): (root / "images" / sp).mkdir(parents=True); (root / "labels" / sp).mkdir(parents=True)
    rng = np.random.default_rng(seed); ast = None if only == "plain" else Assets(rng)    # Ideal images do not need real assets
    m = build(root); d = mujoco.MjData(m); sim = P.Sim(m); sim.d = d
    seg = mujoco.Renderer(m, H, W); seg.enable_segmentation_rendering()
    table, tmat, tid, cmat = m.geom("table").id, m.material("table").id, m.texture("table").id, m.material("cube").id
    cubes = [m.geom(f"cube{i}").id for i in range(N_CUBE)]
    arm_mats = [i for i in range(m.nmat) if i not in (tmat, cmat)]; motor = {i for i in arm_mats if "sts3215" in m.material(i).name}
    mat0 = m.mat_rgba.copy(); grip_q = m.joint("gripper").qposadr[0]
    cam0 = {c: (m.cam_pos[m.camera(c).id].copy(), m.cam_quat[m.camera(c).id].copy(), float(m.cam_fovy[m.camera(c).id])) for c in ("global_cam", "wrist_cam")}
    done = 0
    while done < n:
        cam = ("global_cam", "wrist_cam")[done % 2]; wrist = cam == "wrist_cam"; c = m.camera(cam).id
        mode = rng.choice(["real", "photo", "plain"], p=[0.45, 0.40, 0.15])
        if only != "mix": mode = only
        # ---- Lighting: one to three lights with random direction and intensity; some cast shadows
        for i in range(m.nlight):
            m.light_active[i] = i == 0 or rng.random() < 0.5
            v = np.array([rng.normal(0, 0.6), rng.normal(0, 0.6), -1]); m.light_dir[i] = v / np.linalg.norm(v)
            m.light_pos[i] = np.array([0.2, 0, 0]) - 1.5 * m.light_dir[i]
            m.light_diffuse[i] = rng.uniform(0.15, 0.6) * rng.uniform(0.85, 1, 3); m.light_castshadow[i] = rng.random() < 0.8
            m.light_specular[i] = rng.uniform(0, 0.8)
        m.vis.headlight.diffuse[:] = rng.uniform(0.05, 0.4); m.vis.headlight.ambient[:] = rng.uniform(0.15, 0.5)
        m.mat_specular[cmat], m.mat_shininess[cmat] = rng.uniform(0, 0.9), rng.uniform(0.05, 0.9)
        # ---- Randomize robot colors to represent different 3D-printed parts
        m.mat_rgba[:] = mat0
        if mode != "plain" or rng.random() < 0.3:
            ac = color(rng, 0.6)
            for i in arm_mats:
                if i not in motor: m.mat_rgba[i, :3] = ac
        # ---- Camera
        p0, q0, f0 = cam0[cam]; free = not wrist and mode != "plain" and rng.random() < 0.45
        if free:                                # View the table from arbitrary angles
            el, az, r = np.deg2rad(rng.uniform(25, 88)), rng.uniform(-np.pi, np.pi), rng.uniform(0.35, 0.85)
            tg = np.array([rng.uniform(0.12, 0.26), rng.uniform(-0.1, 0.1), 0.0])
            m.cam_pos[c] = tg + r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            m.cam_quat[c] = lookat(m.cam_pos[c], tg, az + np.pi + rng.normal(0, 0.15)); m.cam_fovy[c] = rng.uniform(35, 65)
        else:
            k = 1 if mode == "plain" else 2.5
            m.cam_pos[c] = p0 + k * rng.normal(0, 0.002 if wrist else 0.02, 3); dq, q = np.zeros(4), np.zeros(4); ax = rng.normal(size=3)
            mujoco.mju_axisAngle2Quat(dq, ax / np.linalg.norm(ax), np.deg2rad(k * rng.normal(0, 2)))
            mujoco.mju_mulQuat(q, q0, dq); m.cam_quat[c] = q; m.cam_fovy[c] = f0 + k * rng.uniform(-3, 3)
        # ---- Place cubes and distractors; hide unused objects below the table
        d.mocap_pos[:] = [0, 0, -1]; pts, stacked = [], []
        nc = 0 if rng.random() < 0.15 else rng.integers(1, N_CUBE + 1); no = rng.integers(0, N_OTHER + 1)
        hs = 0.01 if mode == "plain" or rng.random() < 0.6 else rng.uniform(0.008, 0.02)     # Cube half-size; most cubes have 2 cm sides
        for nm in [f"cube{i}" for i in range(nc)] + [f"other{i}" for i in rng.permutation(N_OTHER)[:no]]:
            b = m.body(nm); g = b.geomadr[0]; cube = nm[0] == "c"; yaw = rng.uniform(0, 2 * np.pi)
            if cube: m.geom_size[g] = hs; m.geom_rbound[g] = hs * 1.8
            z = hs if cube else {G.mjGEOM_SPHERE: 0.011, G.mjGEOM_CYLINDER: 0.010}.get(m.geom_type[g], m.geom_size[g][2])
            m.geom_rgba[g] = [*color(rng), 1]; gap = hs * 2.1 if cube else 0.045
            if cube and pts and rng.random() < 0.12 and len(stacked) < len(pts):             # Stack on the previous cube
                p = pts[-1][0] + rng.normal(0, 0.002, 2); z = hs * 3; stacked.append(nm)
                if len(pts) != int(nm[4:]): continue
            else:
                for _ in range(50):
                    r, a = rng.uniform(0.11, 0.27), rng.uniform(-1.0, 1.0); p = np.array([0.0388 + r * np.cos(a), r * np.sin(a)])
                    if all(np.linalg.norm(p - o) > max(gap, k) for o, k in pts): break
                else: continue
            pts.append((p, gap)); i = b.mocapid[0]; d.mocap_pos[i] = [*p, z]; d.mocap_quat[i] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        # ---- Robot pose
        d.qpos[grip_q] = rng.uniform(-0.15, 0.9)
        if not wrist: d.qpos[sim.qadr] = P.HOME if rng.random() < 0.5 else rng.uniform(sim.range[:, 0], sim.range[:, 1]) * 0.7
        else:                                   # Gripper above a cube with random offsets and occasional tilt
            t = (pts[0][0] if pts and rng.random() < 0.9 else np.array([0.2, 0.0])) + rng.normal(0, 0.015, 2)
            q = sim.ik(np.r_[t, rng.uniform(0.015, 0.09)], rng.uniform(-1.6, 1.6), sim.seed(t))
            if q is None: continue
            q = q + rng.normal(0, 0.03, 5)
            if mode != "plain" and rng.random() < 0.5: q = q + rng.normal(0, 0.2, 5) * [1, 1, 1, 2, 2]
            d.qpos[sim.qadr] = q
        if nc and rng.random() < (0.35 if wrist else 0.2):                                   # Cube held by the gripper
            d.qpos[grip_q] = 0.03 + (2 * hs - 0.02) / 0.075; mujoco.mj_kinematics(m, d); R = d.xmat[sim.grip].reshape(3, 3)
            i = m.body("cube0").mocapid[0]; off = P.TCP + [hs - 0.01, rng.normal(0, 0.003), rng.uniform(-0.003, 0.012)]
            d.mocap_pos[i] = d.xpos[sim.grip] + R @ off; mujoco.mju_mat2Quat(d.mocap_quat[i], R.ravel())
        mujoco.mj_forward(m, d)
        if d.cam_xpos[c][2] < 0.02 or (d.xpos[sim.grip] + d.xmat[sim.grip].reshape(3, 3) @ P.TCP)[2] < -0.005: continue
        # ---- Table texture
        m.geom_matid[table] = -1 if mode == "plain" else tmat; m.geom_rgba[table] = [*(rng.uniform(0.25, 1) * rng.uniform(0.8, 1, 3)), 1]
        if mode != "plain":
            rep = 4.0 if wrist else 1.0; m.mat_texrepeat[tmat] = rep     # The table is 0.8 m wide; use finer textures for close wrist-camera views
            im = ast.clutter(ast.texture(TEX), TEX * rep * 0.02 / 0.8) if mode == "real" else np.full((TEX, TEX, 3), 255, np.uint8)
            m.geom_rgba[table] = 1; a = m.tex_adr[tid]; m.tex_data[a:a + im.size] = im.ravel()
            sim.r._gl_context.make_current(); mujoco.mjr_uploadTexture(m, sim.r._mjr_context, tid)
        # ---- Render RGB and segmentation images
        img = sim.image(cam); seg.update_scene(d, camera=cam); ids = seg.render()[..., 0].copy()
        seen = {g: (ids == g).sum() / full_area(m, d, g, c) for g in cubes if (ids == g).any()}
        if mode != "plain":
            bg = ast.background(wrist); sky, tab = ids < 0, ids == table
            if mode == "photo":                 # Multiply the photo by the white-table shading to composite shadows
                bg = ast.clutter(bg, W * (0.3 if wrist else 0.035)).astype(np.float32); sh = img.mean(2).astype(np.float32)
                ref = np.percentile(sh[tab], 90) if tab.any() else 255; sh = np.where(tab, np.minimum(sh / max(ref, 1), 1), 1).astype(np.float32)
                sh = 1 - rng.uniform(0.5, 1) * (1 - cv2.GaussianBlur(sh, (0, 0), rng.uniform(0.5, 6)))
                al = cv2.GaussianBlur((sky | tab).astype(np.float32), (0, 0), 0.6)[..., None]     # Slightly feather edges to avoid a pasted-on appearance
                img = img * (1 - al) + bg * sh[..., None] * al
            else: img[sky] = cv2.GaussianBlur(bg, (0, 0), rng.uniform(1, 5))[sky]
            for g in cubes:                     # Cube surfaces: spots, stains, and print texture
                k = ids == g
                if k.any() and rng.random() < 0.6:
                    s = int(rng.choice([2, 4, 30, 80])); nz = cv2.resize(rng.normal(0, 1, (H // s + 1, W // s + 1)).astype(np.float32), (W, H))
                    img[k] = np.clip(img[k] * (1 + rng.uniform(0.02, 0.15) * nz[k])[:, None], 0, 255)
            if rng.random() < 0.5: img, ids = distort(np.asarray(img, np.float32), ids, rng)
        lines = []
        for g in cubes:
            mask = (ids == g).astype(np.uint8)
            if mask.sum() < (60 if not wrist else 250) or seen.get(g, 0) < 0.25: continue     # Do not label almost fully occluded cubes
            k = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea).reshape(-1, 2)
            if len(k) >= 6: lines.append("0 " + " ".join(f"{(x + .5) / W:.5f} {(y + .5) / H:.5f}" for x, y in k))
        if mode == "plain":
            img = img.astype(np.float32)
            if rng.random() < 0.5: img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))
            img = np.clip(img * rng.uniform(0.7, 1.3) + rng.normal(0, rng.uniform(0, 8), img.shape), 0, 255).astype(np.uint8)
        else: img = camera_effects(img, rng)
        sp = "val" if done % 20 >= 18 else "train"
        cv2.imwrite(str(root / "images" / sp / f"{done:05d}.jpg"), img[..., ::-1])
        (root / "labels" / sp / f"{done:05d}.txt").write_text("\n".join(lines)); done += 1
        if done % 500 == 0: print(f"{done}/{n}", flush=True)
    (root / "t.png").unlink()
    (root / "data.yaml").write_text(f"path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: cube\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/datasets/cube", help="Output directory relative to the project root; cleared first")
    ap.add_argument("--mode", default="mix", choices=["mix", "plain", "real", "photo"])
    a = ap.parse_args(); main(a.n, a.seed, a.out, a.mode)
