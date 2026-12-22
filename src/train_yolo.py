"""Train YOLO-seg:python src/train_yolo.py --epochs 30
Reduce --batch if CUDA runs out of memory. Copy trained weights to models/cube_seg.pt.
"""
import argparse, shutil
from pathlib import Path
from ultralytics import YOLO
import paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--base", default=str(paths.MODELS / "yolo11n-seg.pt"), help="Pretrained model; downloaded automatically on first run")
    ap.add_argument("--data", default="data/datasets/cube", help="Training dataset directory, relative to the project root"); ap.add_argument("--out", default="cube_seg.pt", help="Save the trained model under models/ with this filename")
    a = ap.parse_args()
    r = YOLO(a.base).train(
        data=str(paths.at_root(a.data) / "data.yaml"), epochs=a.epochs, batch=a.batch, imgsz=640, workers=4,
        project=str(paths.OUT / "runs"), name=Path(a.out).stem, exist_ok=True,
        degrees=0, mosaic=0.5, close_mosaic=3, scale=0.3, overlap_mask=False, mask_ratio=2)   # mask_ratio=2: finer mask boundaries
    best = Path(r.save_dir) / "weights" / "best.pt"
    paths.MODELS.mkdir(exist_ok=True); shutil.copy(best, paths.MODELS / a.out)
    print("Saved", paths.MODELS / a.out)
