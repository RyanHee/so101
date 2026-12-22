"""Evaluate models on real photos:python src/eval_real.py cube_seg.pt [more_models.pt]
data/real_test/ contains 36 manually annotated frames from public SO-101 recordings, reserved exclusively for testing.
Recall measures how many real cubes are found; precision measures how many detections are real cubes. A match requires box IoU >= 0.5.
Save visualizations to output/real_<model_name>.jpg: green = ground truth, gray = ignored, red = predictions.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO
import paths

TEST = paths.DATA / "real_test"; LAB = json.loads((TEST / "labels.json").read_text())


def iou(a, b, over=None):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    s = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (s(a) if over else s(a) + s(b) - w * h)


def evaluate(path, conf=0.5, draw=True):
    model = YOLO(path); stat, tiles = {}, []
    for name, lab in LAB.items():
        img = cv2.imread(str(TEST / f"images/{name}.png"))
        r = model.predict(img, imgsz=640, conf=conf, retina_masks=True, verbose=False)[0]
        left, tp, fp = list(lab["cube"]), 0, 0
        for b in r.boxes.xyxy.cpu().numpy():    # Already sorted by confidence
            hit = max(left, key=lambda g: iou(b, g), default=None)
            if hit and iou(b, hit) >= 0.5: left.remove(hit); tp += 1
            elif not any(iou(b, g, True) > 0.5 or iou(b, g) > 0.3 for g in lab["ignore"]): fp += 1
        for k in (name[:-2], "Total"):
            s = stat.setdefault(k, [0, 0, 0]); s[0] += tp; s[1] += fp; s[2] += len(lab["cube"])
        if draw:
            if r.masks is not None:
                cv2.drawContours(img, [c.astype(int) for c in r.masks.xy if len(c)], -1, (0, 0, 255), 3)
            for k, c in (("ignore", (150, 150, 150)), ("cube", (0, 230, 0))):
                for g in lab[k]: cv2.rectangle(img, g[:2], g[2:], c, 1)
            tiles.append(cv2.resize(img, (320, 240)))
    if draw: cv2.imwrite(str(paths.out(f"real_{Path(path).stem}.jpg")), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, 36, 6)]))
    return stat


if __name__ == "__main__":
    for p in [str(paths.model(m)) for m in sys.argv[1:] or ["cube_seg.pt"]]:
        print(f"\n{p}\n{'Scene':<14}Found/Expected   False positives")
        for k, (tp, fp, n) in evaluate(p).items(): print(f"{k:<16}{tp:>2}/{n:<6}{fp:>4}")
        tp, fp, n = evaluate(p, draw=False)["Total"]; print(f"Recall {tp / n:.0%}  Precision {tp / max(tp + fp, 1):.0%}")
