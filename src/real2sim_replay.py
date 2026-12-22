"""Replay real-robot recordings in simulation using the real overhead camera view; output real-left/simulation-right comparison video.

The background is a real photo; MuJoCo simulates and renders the arm and tube. Only real commands and the initial tube position are provided;
subsequent tube motion is entirely physical. Requires config/servo_real.json (motors) and config/real_camera.json (camera and joint offsets).

    python src/real2sim_replay.py --episodes 5 17 40     #     python src/real2sim_replay.py --episodes 5 17 40     # Write output/real2sim.mp4
    python src/real2sim_replay.py --all                  #     python src/real2sim_replay.py --all                  # Replay all 50 episodes and report success rate only
"""
import argparse, glob, json, os
import cv2, mujoco, numpy as np
import calibrate_servo as CS, paths

H_TUBE, R_TUBE, R_CAP, H_MUG, R_MUG = 0.148, 0.0135, 0.0165, 0.095, 0.0405      # Meters. Estimated from images; mug height is assumed
CAM = json.load(open(paths.CONFIG / "real_camera.json", encoding="utf-8")); C, R, F = np.array(CAM["pos"]), np.array(CAM["R"]), CAM["f"]
SERVO = json.load(open(paths.CONFIG / "servo_real.json", encoding="utf-8")); DT = 0.0025


def ground(u, z):
    """Image points -> horizontal positions at height z"""
    r = R @ np.array([(u[0] - 319.5) / F, -(u[1] - 239.5) / F, -1.0]); return (C + r * (z - C[2]) / r[2])[:2]


def pixel(p): q = (np.asarray(p) - C) @ R; return np.array([319.5 + F * q[0] / -q[2], 239.5 - F * q[1] / -q[2]])


def find_tube(img, P=None):
    """The tube end farthest from the camera is the cap; derive the tube horizontal position. P: tube pixels (x,y), e.g. a YOLO mask; default to green segmentation"""
    if P is None: P = green(img)
    P = np.asarray(P, float); nadir = pixel([*C[:2], 0]); v = P.mean(0) - nadir; v /= np.linalg.norm(v)
    a = P @ v; end = np.percentile(a, 99.7); w = np.array([-v[1], v[0]]); return ground(v * (end - 15.6) + w * np.mean(P[a > end - 16] @ w), H_TUBE)


def green(img):
    """Pixels (x,y) of the largest green region"""
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); g = cv2.inRange(h, (35, 110, 70), (80, 255, 255)); _, l, s, _ = cv2.connectedComponentsWithStats(g)
    y, x = np.where(l == 1 + np.argmax(s[1:, 4])); return np.c_[x, y]


def build(tube, mug):
    s = mujoco.MjSpec.from_file(str(paths.ROBOT / "scene.xml")); s.option.timestep = DT; s.visual.global_.offwidth, s.visual.global_.offheight = 640, 480
    for m in s.materials:
        if m.name != "groundplane": m.rgba = [.10, .10, .11, 1] if "sts3215" in m.name else [.70, .70, .73, 1]
    # The real wrist camera is vertical and mounted farther back; the original simulation mount would knock over the tube
    for g in list(s.body("camera_mount").geoms): s.delete(g)
    s.body("camera_mount").add_geom(name="real_cam_board", type=mujoco.mjtGeom.mjGEOM_BOX, size=[.019, .019, .0015], pos=[-.012, .055, -.003], mass=.012, rgba=[.75, .75, .78, 1])
    k = CAM["wrist"]; s.body("gripper").add_camera(name="real_wrist", pos=k["pos"], quat=k["quat"], fovy=float(np.rad2deg(2 * np.arctan(240 / k["f"]))))
    w = s.worldbody; b = w.add_body(name="tube", pos=[*tube, H_TUBE / 2 + .0005]); b.add_freejoint(); G = mujoco.mjtGeom; cyl = G.mjGEOM_CYLINDER
    b.add_geom(name="tube", type=cyl, size=[R_TUBE, H_TUBE / 2, 0], mass=.05, friction=[.8, .01, .001], condim=6, rgba=[.36, .50, .30, 1])
    for r, lo, hi, col in ((R_CAP, H_TUBE - .012, H_TUBE + .0005, [.22, .48, .07, 1]), (R_TUBE + .0002, 0, .03, [.68, .27, .32, 1])):
        b.add_geom(type=cyl, size=[r, (hi - lo) / 2, 0], pos=[0, 0, (hi + lo) / 2 - H_TUBE / 2], mass=0, contype=0, conaffinity=0, rgba=col)
    # The mug can be pushed as on real hardware; 350 g is an assumed mass
    c = w.add_body(name="mug", pos=[*mug, .0005]); c.add_freejoint(); n = 24; k = dict(mass=.35 / (n + 1), friction=[.5, .005, .0001])
    c.add_geom(name="mug_bottom", type=cyl, size=[R_MUG, .003, 0], pos=[0, 0, .003], **k)
    for i in range(n):
        a = 2 * np.pi * i / n; r = R_MUG - .002
        c.add_geom(name=f"mug{i}", type=G.mjGEOM_BOX, size=[.002, r * np.tan(np.pi / n) + .0005, H_MUG / 2], pos=[r * np.cos(a), r * np.sin(a), H_MUG / 2], quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)], **k)
    m = s.compile(); m.geom("floor").rgba[:] = 1; m.geom_matid[m.geom("floor").id] = -1
    for i in range(5):
        m.actuator_gainprm[i, 0], m.actuator_biasprm[i, 1:3] = SERVO["kp"][i], [-SERVO["kp"][i], -SERVO["kv"][i]]; m.dof_frictionloss[i] = SERVO["fric"][i]; m.actuator_forcerange[i] = [-SERVO["force"], SERVO["force"]]
    m.actuator_gainprm[5, 0], m.actuator_biasprm[5, 1:3] = 15, [-15, -.8]; m.actuator_forcerange[5] = [-1, 1]      # Gripper is uncalibrated; use softer parameters
    return m


class View:
    """Real-camera view. Use the photo for table and mug (the photo mug does not move if the simulated mug moves); overlay only arm, tube, and shadows"""
    def __init__(self, m):
        self.m, self.c, self.s = m, mujoco.Renderer(m, 480, 640), mujoco.Renderer(m, 480, 640); self.s.enable_segmentation_rendering(); self.o = mujoco.MjvOption()
        self.photo = np.array([m.geom(i).name.startswith(("mug", "floor")) for i in range(m.ngeom)] + [True])

    def shot(self, r, d):
        r.update_scene(d, mujoco.MjvCamera(), self.o)
        for g in r.scene.camera:
            g.pos[:], g.forward[:], g.up[:] = C, -R[:, 2], R[:, 1]; n = g.frustum_near; g.frustum_top, g.frustum_bottom, g.frustum_center, g.frustum_width = n * 240 / F, -n * 240 / F, 0, n * 320 / F
        return r.render()

    def draw(self, d, bg):
        rgb = self.shot(self.c, d)[..., ::-1].astype(np.float32); s = self.shot(self.s, d); g = np.where(s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), s[..., 0], -1); fl = (g == self.m.geom("floor").id).astype(np.uint8)
        lum = cv2.transform(rgb, np.full((1, 3), 1 / 3, np.float32)); k = lum[::4, ::4][fl[::4, ::4] > 0]; top = max(np.percentile(k, 90), 1) if len(k) else 1                       # Table shadows: brightness reduction relative to lit regions
        sh = np.where(fl, np.minimum(lum / np.float32(top), 1), np.float32(1)); sh = cv2.resize(cv2.GaussianBlur(cv2.resize(sh, (320, 240), interpolation=cv2.INTER_AREA), (0, 0), 2.5), (640, 480)); sh = np.where(fl, .65 + .35 * sh, 1).astype(np.float32)
        a = cv2.GaussianBlur((~self.photo[g]).astype(np.float32), (0, 0), .7); w = lambda im, k: cv2.multiply(im, cv2.merge([k] * 3))
        return cv2.convertScaleAbs(cv2.add(w(cv2.GaussianBlur(rgb, (0, 0), .7), a * np.float32(.93)), w(np.asarray(bg, np.float32), (1 - a) * sh)))


def background(first, clean):
    """First frame of this recording with the tube and arm removed"""
    g = np.median(first[150:290, 330:450].astype(float), (0, 1)) / np.median(clean[150:290, 330:450].astype(float), (0, 1)); c = np.clip(clean * g, 0, 255); t = find_tube(first); k = np.zeros((480, 640), np.uint8)
    cv2.line(k, *[tuple(int(v) for v in pixel([*t, z])) for z in (0, H_TUBE + .003)], 255, 44); k[330:, :200] = 255; a = cv2.GaussianBlur(k, (0, 0), 3)[..., None] / 255
    return (first * (1 - a) + c * a), t


def find_mug(first, clean):
    """Mug rim-center displacement relative to reference background"""
    t = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)[72:152, 124:204]; G = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)[42:182, 94:234]; l = cv2.minMaxLoc(cv2.matchTemplate(G, t, cv2.TM_CCOEFF_NORMED))[3]
    return ground((163.5 + l[0] - 30, 112.5 + l[1] - 30), H_MUG)


def in_mug(m, d):
    b, c = m.body("tube").id, m.body("mug").id; p = d.xmat[c].reshape(3, 3).T @ (d.xpos[b] - d.xmat[b].reshape(3, 3)[:, 2] * H_TUBE / 2 - d.xpos[c])      # Tube-bottom position in mug coordinates
    return bool(np.linalg.norm(p[:2]) < R_MUG and -.005 < p[2] < H_MUG and d.xmat[c][8] > .9)


def replay(a, q, first, clean, draw=True):
    bg, tube = background(first, clean); mug = find_mug(first, clean); m = build(tube, mug); d = mujoco.MjData(m); off = np.deg2rad(np.r_[CAM["joint_offset_deg"], 0]); u, x = CS.to_rad(a, m) + off, CS.to_rad(q, m) + off
    adr = [m.joint(n).qposadr[0] for n in (*CS.NAMES, "gripper")]; d.qpos[adr] = x[0]; d.ctrl[:] = u[0]; v = View(m) if draw else None; out, Q, step, top = [], [], 0, 0; b = m.body("tube").id; mujoco.mj_forward(m, d)
    for i in range(len(a)):
        if draw: out.append(v.draw(d, bg))
        Q.append(d.qpos[adr].copy()); top = max(top, d.xpos[b][2])
        while step * DT < (i + 1) / 15: j = int(max(step * DT - SERVO["delay"], 0) * 15); d.ctrl[:] = u[j]; mujoco.mj_step(m, d); step += 1
    for _ in range(int(.5 / DT)): mujoco.mj_step(m, d)
    return out, {"lift_mm": round((top - H_TUBE / 2) * 1000), "in_mug": in_mug(m, d), "mug_mm": round(np.linalg.norm(d.body("mug").xpos[:2] - mug) * 1000), "joint_err": np.abs(np.rad2deg(np.array(Q)[:, :5] - x[:, :5]))[q[:, 1] > -95].mean()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=None, help="LeRobot dataset directory; defaults to the one under data/real2sim/"); ap.add_argument("--episodes", type=int, nargs="+", default=[0]); ap.add_argument("--all", action="store_true"); ap.add_argument("--out", default=str(paths.OUT / "real2sim.mp4")); o = ap.parse_args()
    o.data = str(o.data or paths.recording()).rstrip("/\\"); eps = CS.load(o.data); start = np.r_[0, np.cumsum([len(a) for a, _ in eps])]; vid = cv2.VideoCapture(glob.glob(o.data + "/videos/observation.images.camera2/*/*.mp4")[0]); clean = cv2.imread(str(paths.REAL2SIM / "background.png")); paths.OUT.mkdir(exist_ok=True)
    w = None if o.all else cv2.VideoWriter(o.out, cv2.VideoWriter_fourcc(*"mp4v"), 15, (1280, 480)); good = 0; ks = range(len(eps)) if o.all else o.episodes
    for k in ks:
        a, q = eps[k]; vid.set(cv2.CAP_PROP_POS_FRAMES, int(start[k])); first = vid.read()[1]; sim, res = replay(a, q, first, clean, not o.all); good += res["in_mug"]; print(f"Episode {k}: lift {res['lift_mm']} mm, {'Placed in cup' if res['in_mug'] else 'Not placed in cup'}, Mug displacement {res['mug_mm']} mm, Joint error {res['joint_err']:.2f} degrees", flush=True)
        vid.set(cv2.CAP_PROP_POS_FRAMES, int(start[k]))
        for f in sim:
            im = np.hstack([vid.read()[1], f])
            for t, x in (("REAL", 560), ("SIM", 1215)): cv2.putText(im, t, (x, 470), cv2.FONT_HERSHEY_SIMPLEX, .8, (40, 40, 220), 2)
            w.write(im)
    if w: w.release(); print("Video:", o.out)
    print(f"Placed in cup in simulation: {good}/{len(ks)}")
