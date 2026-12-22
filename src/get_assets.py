"""Download real assets for generating training images to data/assets/ (about 400 MB, not tracked by Git).python src/get_assets.py
data/assets/textures  Poly Haven scanned textures (wood, fabric, metal, leather, tiles, concrete, etc.), CC0
data/assets/photos    Real COCO val2017 photos with tables, keyboards, books, etc., used as backgrounds
data/assets/cutouts   Annotated objects cut out of COCO photos (cups, scissors, phones, etc.), used as distractors
COCO photos belong to their original authors (Flickr, with individual licenses). Use for local training only; do not redistribute.
"""
import io, json, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
import paths

A = paths.DATA / "assets"
SCENE = {"dining table", "laptop", "keyboard", "mouse", "book", "scissors", "cell phone", "remote", "cup", "bowl"}
OBJ = {"cup", "scissors", "cell phone", "remote", "mouse", "spoon", "fork", "knife", "banana", "apple", "orange", "bottle",
       "toothbrush", "bowl", "clock", "sports ball", "tie", "donut", "carrot", "wine glass", "keyboard", "teddy bear"}


def get(url):
    for k in range(3):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "texture-fetch/1.0"}), timeout=120).read()
        except OSError:
            if k == 2: return None


def textures():
    out = A / "textures"; out.mkdir(parents=True, exist_ok=True)
    ok = {"wood", "fabric", "metal", "leather", "tiles", "plaster-concrete", "concrete", "plaster", "denim", "cotton", "wool"}
    bad = {"outdoor", "terrain", "bark", "roofing", "brick", "rock"}
    items = json.loads(get("https://api.polyhaven.com/assets?type=textures"))
    ids = [k for k, v in items.items() if ok & set(v["categories"]) and (not bad & set(v["categories"]) or "table" in k)]
    def one(k):
        f = out / f"{k}.jpg"
        if f.exists(): return
        b = get(f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/{k}/{k}_diff_1k.jpg")
        if b: f.write_bytes(b)
    with ThreadPoolExecutor(6) as ex: list(ex.map(one, ids))
    print("Textures", len(list(out.glob("*.jpg"))), "/", len(ids))


def coco(n=900):
    ph, cu = A / "photos", A / "cutouts"; ph.mkdir(parents=True, exist_ok=True); cu.mkdir(exist_ok=True)
    z = A / "coco_ann.zip"
    if not z.exists(): z.write_bytes(get("http://images.cocodataset.org/annotations/annotations_trainval2017.zip"))
    d = json.loads(zipfile.ZipFile(z).read("annotations/instances_val2017.json"))
    cat = {c["id"]: c["name"] for c in d["categories"]}; anns = {}
    for a in d["annotations"]: anns.setdefault(a["image_id"], []).append(a)
    score = {i: len({cat[a["category_id"]] for a in v} & SCENE) for i, v in anns.items()}
    ids = sorted((i for i in score if score[i]), key=lambda i: (-score[i], i))[:n]
    name = {i["id"]: i["file_name"] for i in d["images"]}
    def one(i):
        f = ph / name[i]
        if not f.exists():
            b = get("http://images.cocodataset.org/val2017/" + name[i])
            if b is None: return
            f.write_bytes(b)
        img = cv2.imread(str(f))
        for a in anns[i]:
            if cat[a["category_id"]] not in OBJ or a["iscrowd"] or not 2500 < a["area"] < 90000: continue
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.array(s).reshape(-1, 2).round().astype(int) for s in a["segmentation"]], 255)
            x, y, w, h = map(int, a["bbox"])
            c = np.dstack([img, cv2.GaussianBlur(m, (3, 3), 0)])[y:y + h + 1, x:x + w + 1]
            cv2.imwrite(str(cu / f"{cat[a['category_id']].replace(' ', '_')}_{a['id']}.png"), c)
    with ThreadPoolExecutor(12) as ex: list(ex.map(one, ids))
    print("Photos", len(list(ph.glob("*.jpg"))), " Cutouts", len(list(cu.glob("*.png"))))


if __name__ == "__main__": textures(); coco()
