"""Generate YOLO-seg training images of nuts/studs (ideal images rendered in simulation with automatic annotations)
python src/make_nut_dataset.py --n 1600
python src/train_yolo.py --data data/datasets/nut --out nut_seg.pt --epochs 15
"""
import argparse, shutil
from pathlib import Path
import cv2, mujoco, numpy as np
import pick_cube as P, screw_nut as N, paths

NAMES = ["nut", "stud"]; W, H = 640, 480


def main(n, seed, out):
    root = paths.at_root(out)
    if root.exists(): shutil.rmtree(root)
    for sp in ("train", "val"): (root / "images" / sp).mkdir(parents=True); (root / "labels" / sp).mkdir(parents=True)
    rng = np.random.default_rng(seed); s = N.NutSim(); m, d = s.m, s.d
    seg = mujoco.Renderer(m, H, W); seg.enable_segmentation_rendering()
    geoms = [[m.geom(f"nut{i}").id for i in range(6)] + [m.geom("mark").id], [m.geom("rod").id]]
    light = m.light_pos.copy(), m.light_diffuse.copy(); jaw = m.joint("gripper").qposadr[0]; done = 0
    while done < n:
        s.reset(rng, settle=False); cam = "global_cam" if rng.random() < 0.3 else "wrist_cam"
        nut, stud = d.qpos[s.qn:s.qn + 3].copy(), d.mocap_pos[0].copy(); on = rng.random() < 0.5; a = rng.uniform(-np.pi, np.pi)
        if on: nut = np.array([*stud[:2], N.TOP - N.LEAD - rng.uniform(0, 0.008)])       # The nut is already on the stud in half of the images
        hide = rng.random()
        if hide < 0.15 and not on: nut = np.array([1.0, 1.0, 0])                           # A few images contain only one of the objects
        if 0.15 < hide < 0.25 and not on: d.mocap_pos[0] = [1, -1, 0]
        q = P.HOME + rng.uniform(-0.15, 0.15, 5); d.qpos[jaw] = rng.uniform(0.1, 0.5)
        if cam == "wrist_cam":                  # Gripper above the target with randomized position, height, and angle
            t = nut if (on or rng.random() < 0.5) and nut[0] < 0.5 else np.array([*stud[:2], N.TOP - N.NUT_H])
            xy = t[:2] + rng.normal(0, 0.007, 2); z = t[2] + N.GRAB + rng.uniform(0.0, 0.045); yaw = rng.uniform(-2.0, 2.0); r = np.arctan2(xy[1], xy[0] - 0.0388)
            q = s.ik(s.tcp(xy, z, r, s.FREE), r, s.seed(xy))
            if q is None: continue
            try: q = s.spin_q(xy, z, q, r, yaw + r, s.FREE)
            except RuntimeError: continue
            if rng.random() < 0.15:             # Nut held by the gripper
                R = s.ik_d.xmat[s.grip].reshape(3, 3); nut = s.ik_d.xpos[s.grip] + R @ np.array([0.001, 0, -0.103]); a = np.arctan2(R[1, 0], R[0, 0]); d.qpos[jaw] = 0.02
        d.qpos[s.qadr] = q; d.qpos[s.qn:s.qn + 7] = [*nut, np.cos(a / 2), 0, 0, np.sin(a / 2)]
        m.light_pos[:] = light[0] + rng.uniform(-0.4, 0.4, light[0].shape); m.light_diffuse[:] = np.clip(light[1] * rng.uniform(0.7, 1.2), 0, 1); mujoco.mj_forward(m, d)
        img = s.image(cam); seg.update_scene(d, camera=cam); im = seg.render(); ids = np.where(im[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, im[..., 0], -1); lines = []
        for k, g in enumerate(geoms):
            cs, _ = cv2.findContours(np.isin(ids, g).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cs: continue
            c = max(cs, key=cv2.contourArea).reshape(-1, 2)                                # Use only the outer contour, including the central hole
            if cv2.contourArea(c) < (60 if cam == "global_cam" else 300): continue
            lines.append(f"{k} " + " ".join(f"{(x + .5) / W:.5f} {(y + .5) / H:.5f}" for x, y in c))
        img = np.clip(img * rng.uniform(0.85, 1.15) + rng.normal(0, rng.uniform(0, 5), img.shape), 0, 255).astype(np.uint8)
        sp = "val" if done % 20 >= 18 else "train"
        cv2.imwrite(str(root / "images" / sp / f"{done:05d}.jpg"), img[..., ::-1]); (root / "labels" / sp / f"{done:05d}.txt").write_text("\n".join(lines)); done += 1
        if done % 400 == 0: print(f"{done}/{n}", flush=True)
    (root / "data.yaml").write_text(f"path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {t}\n" for i, t in enumerate(NAMES)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1600); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="data/datasets/nut")
    a = ap.parse_args(); main(a.n, a.seed, a.out)
