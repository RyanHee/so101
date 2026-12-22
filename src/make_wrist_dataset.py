"""Automatically annotate tubes in real-robot wrist-camera recordings to create the YOLO-seg dataset data/datasets/wrist_tube (not tracked by Git).

Locate the tube by its green color, select prompt points for SAM 2.1, and use SAM to outline the whole tube. Discard frames with unreliable contours.
Hold out one recording in five for testing. Add a small number of simulated images so the same model also works in simulation.

    python src/make_wrist_dataset.py
    python src/train_yolo.py --data data/datasets/wrist_tube --out wrist_tube_seg.pt --epochs 15
"""
import argparse, glob, shutil
from pathlib import Path
import cv2, numpy as np
import paths

OUT = paths.DATASETS / "wrist_tube"; NAME = "green_cylinder"; E = cv2.MORPH_ELLIPSE


def seed(im):
    """Find the largest bright-green region and expand into connected dark green. Return (region, bounding box, total green pixels)."""
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); g = cv2.morphologyEx(cv2.inRange(h, (33, 90, 40), (62, 255, 255)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); total = cv2.countNonZero(g)
    n, l, s, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    if n < 2: return None, None, total
    k = 1 + s[1:, 4].argmax(); x, y, w, hh, area = s[k]
    if area < 600: return None, None, total
    dark = cv2.inRange(h, (33, 80, 15), (75, 255, 255)); dark[:, :max(x - 8, 0)] = 0; dark[:, x + w + 8:] = 0; dark[:y] = 0; dark[l == k] = 255      # The tube body is darker than the cap; search only directly below the cap
    n, l2, s, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    j = np.bincount(l2[l == k], minlength=n); j[0] = 0; j = j.argmax(); return (l2 == j).astype(np.uint8), s[j][:4], total


def annotate(sam, im):
    """Return (contour, reason). A None contour with reason "absent" means there is no tube in the image"""
    m, box, total = seed(im)
    if m is None: return None, "absent" if total == 0 else "unclear"
    x, y, w, h = box; D = cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]; P = []
    for q in range(4):                          # Split into four vertical sections and choose the most interior point in each
        s = slice(y + h * q // 4, max(y + h * (q + 1) // 4, y + h * q // 4 + 1)); d = D[s]; i = np.unravel_index(d.argmax(), d.shape)
        if d[i] > 3: P.append([int(i[1]), int(i[0] + s.start)])
    r = sam.predict(im, points=[P], labels=[[1] * len(P)], verbose=False)[0] if P else None
    if r is None or r.masks is None: return None, "unclear"
    M = cv2.copyMakeBorder(r.masks.data[0].cpu().numpy().astype(np.uint8), 60, 60, 60, 60, cv2.BORDER_REPLICATE); k = lambda f: cv2.getStructuringElement(E, (max(3, int(f * w)) | 1,) * 2)
    M = cv2.morphologyEx(cv2.morphologyEx(M, cv2.MORPH_CLOSE, k(.15)), cv2.MORPH_OPEN, k(.3))[60:-60, 60:-60].copy(); cs = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not cs: return None, "unclear"
    c = max(cs, key=cv2.contourArea); M[:] = 0; cv2.drawContours(M, [c], -1, 1, -1); a = M.sum()
    ok = (M & m).sum() > .9 * m.sum() and a < 3.2 * m.sum() and a > .86 * cv2.contourArea(cv2.convexHull(c)); return (cv2.approxPolyDP(c, 1, True), "") if ok else (None, "unreliable")


def save(split, name, im, c):
    cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
    (OUT / "labels" / split / f"{name}.txt").write_text("" if c is None else "0 " + " ".join(f"{v:.5f}" for v in (c.reshape(-1, 2) / [640, 480]).ravel()))


def real(step):
    import calibrate_servo as CS
    from ultralytics import SAM
    sam = SAM(str(paths.MODELS / "sam2.1_s.pt")); d = str(paths.recording()); v = cv2.VideoCapture(glob.glob(d + "/videos/observation.images.camera0/*/*.mp4")[0]); count = {}
    for e, (_, q) in enumerate(CS.load(d)):
        g = q[:, 5]; near = np.zeros(len(g), bool); split = "val" if e % 5 == 0 else "train"
        for i in np.where(np.diff(g) < -1)[0]: near[max(i - 12, 0):i + 8] = True         # Sample more frames within roughly one second of gripper closure
        for i in range(len(g)):
            im = v.read()[1]
            if i % (step // 2 if near[i] else step): continue
            c, why = annotate(sam, im)
            if why == "absent" and i % (step * 2): continue                                  # Sample fewer frames without a tube
            count[why or "tube present"] = count.get(why or "tube present", 0) + 1
            if why in ("", "absent"): save(split, f"e{e:02d}_{i:03d}", im, c)
        print(e, count, flush=True)


def sim(n):
    import pick_tube as P
    s = P.TubeSim(P.Detector()); s.teach(); rg = np.random.default_rng(7); tube = [i for i in range(s.m.ngeom) if s.m.geom_bodyid[i] == s.m.body("tube").id]; k = 0
    while k < n:
        t = s.free_spot(rg); s.reset(t); p = s.front(t + rg.uniform(-.025, .025, 2), rg.uniform(.0, .07), .006); p[1] = max(p[1], .205)
        if not s.goto(p, .3): continue
        s.run(.3); im = s.wrist(); s.wr.enable_segmentation_rendering(); s.wr.update_scene(s.d, "real_wrist"); m = np.isin(s.wr.render()[..., 0], tube).astype(np.uint8); s.wr.disable_segmentation_rendering()
        cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        if cs and cv2.contourArea(max(cs, key=cv2.contourArea)) > 400: save("train", f"sim_{k:03d}", im, cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1, True)); k += 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--step", type=int, default=6, help="Sample one image every N frames"); ap.add_argument("--sim", type=int, default=150, help="Number of simulated images"); o = ap.parse_args()
    shutil.rmtree(OUT, ignore_errors=True)
    for a in ("images", "labels"):
        for b in ("train", "val"): (OUT / a / b).mkdir(parents=True)
    sim(o.sim); real(o.step); (OUT / "data.yaml").write_text(f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames: [{NAME}]\n", encoding="utf-8")
    for b in ("train", "val"): print(b, len(list((OUT / "images" / b).iterdir())), "images")
