"""Acquire, curate and split the road-damage dataset.

Sources (downloaded automatically):
  * crack   : Ultralytics Crack-Seg (Roboflow origin), YOLO polygon format
              https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip
  * pothole : Roboflow "pothole segmentation" exported to Hugging Face (manot/pothole-segmentation),
              COCO polygon format; or any YOLO-seg / COCO pothole folder via --pothole-dir

Steps: download -> unify labels (0 pothole, 1 crack) -> perceptual-hash de-duplication ->
near-duplicate grouping -> leakage-safe grouped 70/15/15 split -> YOLO dataset + data.yaml ->
severity thresholds -> 16x16 patches for the Java fundamentals module -> simulated GPS/route
metadata and segment condition histories -> dataset statistics.

usage: python training/prepare_data.py [--max-crack 1500] [--pothole-dir DIR] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import common as C

CRACK_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip"
HF_POTHOLE = "https://huggingface.co/datasets/manot/pothole-segmentation/resolve/main/data/{}.zip"
RAW = C.DATA / "raw"


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:  # network blocked etc.
        print(f"  ! could not download {url}: {e}")
        return False


def extract(zip_path: Path, dest: Path) -> Path:
    if not dest.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(dest)
    return dest


# --------------------------------------------------------------------------- readers

def read_yolo_tree(root: Path, cls_map: dict[int, int], source: str):
    """Any folder containing images/** and labels/** (YOLO polygon or box rows)."""
    items = []
    for img in sorted(root.rglob("*")):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png") or "images" not in img.parts:
            continue
        parts = list(img.parts)
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        lab = Path(*parts).with_suffix(".txt")
        polys = [(cls_map.get(c, None), p) for c, p in C.read_yolo_label(lab)]
        polys = [(c, p) for c, p in polys if c is not None and len(p) >= 3]
        items.append({"image": img, "polys": polys, "source": source})
    return items


def read_coco_tree(root: Path, cls: int, source: str):
    """Every COCO json under root; every category is mapped to `cls` (single-class datasets)."""
    items = []
    for js in sorted(root.rglob("*.json")):
        try:
            d = json.loads(js.read_text())
        except Exception:
            continue
        if not isinstance(d, dict) or "annotations" not in d or "images" not in d:
            continue
        anns = defaultdict(list)
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
        for im in d["images"]:
            p = js.parent / im["file_name"]
            if not p.exists():
                cand = list(root.rglob(Path(im["file_name"]).name))
                if not cand:
                    continue
                p = cand[0]
            w, h = im["width"], im["height"]
            polys = []
            for a in anns.get(im["id"], []):
                segs = a.get("segmentation") or []
                if isinstance(segs, list) and segs and isinstance(segs[0], list) and len(segs[0]) >= 6:
                    for s in segs:
                        polys.append((cls, np.clip(np.array(s, dtype=np.float64).reshape(-1, 2) / [w, h], 0, 1)))
                elif "bbox" in a:
                    x, y, bw, bh = a["bbox"]
                    polys.append((cls, np.clip(np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]]) / [w, h], 0, 1)))
            items.append({"image": p, "polys": polys, "source": source})
    return items


# --------------------------------------------------------------------------- de-duplication & grouping

def phash_all(items):
    import imagehash
    hs = []
    for it in items:
        with Image.open(it["image"]) as im:
            hs.append(int(str(imagehash.phash(im.convert("L"), hash_size=8)), 16))
    return np.array(hs, dtype=np.uint64)


def hamming_matrix(h: np.ndarray) -> np.ndarray:
    x = h[:, None] ^ h[None, :]
    return np.unpackbits(x.view(np.uint8).reshape(len(h), len(h), 8), axis=2).sum(axis=2)


def group_items(items, dup_thr: int, group_thr: int):
    h = phash_all(items)
    D = hamming_matrix(h)
    n = len(items)
    keep = np.ones(n, dtype=bool)
    for i in range(n):  # drop exact / near-exact duplicates (keep first occurrence)
        if keep[i]:
            dup = np.where((D[i] <= dup_thr) & (np.arange(n) > i))[0]
            keep[dup] = False
    idx = np.where(keep)[0]
    parent = {i: i for i in idx}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a_i, a in enumerate(idx):  # union near-duplicates (same scene, augmented copies)
        close = idx[a_i + 1:][D[a, idx[a_i + 1:]] <= group_thr]
        for b in close:
            parent[find(b)] = find(a)
    kept = [items[i] | {"hash": int(h[i]), "group": f"g{find(i)}"} for i in idx]
    return kept, int(n - len(idx)), D


def grouped_split(items, rng, fracs=(0.7, 0.15, 0.15)):
    by_src = defaultdict(lambda: defaultdict(list))
    for it in items:
        by_src[it["source"]][it["group"]].append(it)
    for src, groups in by_src.items():
        keys = sorted(groups)
        rng.shuffle(keys)
        total = sum(len(groups[k]) for k in keys)
        acc = 0
        for k in keys:
            split = "train" if acc < fracs[0] * total else "val" if acc < (fracs[0] + fracs[1]) * total else "test"
            for it in groups[k]:
                it["split"] = split
            acc += len(groups[k])


# --------------------------------------------------------------------------- outputs

def write_yolo(items):
    if C.YOLO_DIR.exists():
        shutil.rmtree(C.YOLO_DIR)
    for it in items:
        name = f"{it['source']}_{it['image'].stem}"[:120] + ".jpg"
        it["name"] = name
        dst = C.YOLO_DIR / "images" / it["split"] / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.open(it["image"]).convert("RGB").save(dst, quality=95)
        lab = C.YOLO_DIR / "labels" / it["split"] / (Path(name).stem + ".txt")
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text("".join(f"{c} " + " ".join(f"{v:.6f}" for v in p.reshape(-1)) + "\n" for c, p in it["polys"]))
    (C.YOLO_DIR / "data.yaml").write_text(
        f"path: {C.YOLO_DIR.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: pothole\n  1: crack\n")


def severity_thresholds(items):
    out, props = {}, []
    for c in (0, 1):
        areas = [C.polygon_area(p) for it in items if it["split"] == "train" for cc, p in it["polys"] if cc == c]
        fills = []
        for it in items:
            if it["split"] != "train":
                continue
            for cc, p in it["polys"]:
                if cc == c:
                    x1, y1, x2, y2 = C.poly_box(p)
                    if (x2 - x1) * (y2 - y1) > 0:
                        fills.append(C.polygon_area(p) / ((x2 - x1) * (y2 - y1)))
        if not areas:
            areas, fills = [0.01, 0.04], [0.5]
        t1, t2 = np.quantile(areas, [1 / 3, 2 / 3])
        out[C.CLASS_NAMES[c]] = {"t1": float(t1), "t2": float(t2), "box_fill": float(np.median(fills)), "n": len(areas)}
        props += [f"class{c}.t1={t1:.6f}", f"class{c}.t2={t2:.6f}", f"class{c}.box_fill={np.median(fills):.4f}"]
    (C.PROCESSED / "severity_thresholds.properties").write_text(
        "# severity = damaged-area fraction of the image; bands = tertiles on the training split\n" + "\n".join(props) + "\n")
    C.save_json(C.PROCESSED / "severity_thresholds.json", out)
    return out


def rasterize(polys, w, h):
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for _, p in polys:
        d.polygon([(x * w, y * h) for x, y in p], fill=1)
    return np.array(m, dtype=bool)


def export_patches(items, rng, side=16):
    """Gray 16x16 patches for the Java MLP / Hebbian / RBM experiments."""
    for split in ("train", "val", "test"):
        rows = []
        for it in [i for i in items if i["split"] == split]:
            img = Image.open(C.YOLO_DIR / "images" / split / it["name"]).convert("L")
            w, h = img.size
            for c, p in it["polys"][:2]:
                x1, y1, x2, y2 = C.poly_box(p)
                if (x2 - x1) * w < 8 or (y2 - y1) * h < 8:
                    continue
                pad = 0.1
                box = (max(0, (x1 - pad * (x2 - x1)) * w), max(0, (y1 - pad * (y2 - y1)) * h),
                       min(w, (x2 + pad * (x2 - x1)) * w), min(h, (y2 + pad * (y2 - y1)) * h))
                rows.append((c + 1, it["group"], img.crop(box)))
            mask = rasterize(it["polys"], 64, 64)
            for _ in range(10):  # an intact patch that does not overlap any defect
                s = rng.uniform(0.15, 0.3)
                x0, y0 = rng.uniform(0, 1 - s), rng.uniform(0, 1 - s)
                if not mask[int(y0 * 64):int((y0 + s) * 64) + 1, int(x0 * 64):int((x0 + s) * 64) + 1].any():
                    rows.append((0, it["group"], img.crop((x0 * w, y0 * h, (x0 + s) * w, (y0 + s) * h))))
                    break
        with open(C.PROCESSED / f"patches_{split}.csv", "w") as f:
            f.write("label,split_group," + ",".join(f"p{i}" for i in range(side * side)) + "\n")
            for lab, g, crop in rows:
                v = np.asarray(crop.resize((side, side), Image.BILINEAR), dtype=np.float32) / 255.0
                f.write(f"{lab},{g}," + ",".join(f"{x:.3f}" for x in v.reshape(-1)) + "\n")
        print(f"patches_{split}.csv: {len(rows)} patches {Counter(r[0] for r in rows)}")


def simulate_routes(items, rng):
    """Simulated dash-cam route in Dehradun for test images: true pose + noisy consumer GPS tag,
    road segments (3-5 frames each) and 24-month condition histories per segment."""
    test = [i for i in items if i["split"] == "test"]
    lat0, lon0 = 30.3243, 78.0418  # Clock Tower, Dehradun
    meta, hist = [], []
    k, seg = 0, 0
    lat, lon = lat0, lon0
    while k < len(test):
        road = rng.choice(["arterial", "collector", "local"], p=[0.3, 0.4, 0.3])
        heading = float(rng.uniform(0, 360))
        n = int(rng.integers(3, 6))
        sid = f"S{seg:03d}"
        start_month = int(rng.integers(0, 12))
        feats, _ = C.simulate_segment(rng, 24, road, start_month)
        for t, f in enumerate(feats):
            hist.append((sid, t, *[float(x) for x in f]))
        for j in range(n):
            if k >= len(test):
                break
            tl, tn = offset(lat, lon, heading, 15 * j)
            sigma = 3.0 if rng.random() > 0.05 else 12.0  # 5 % urban-canyon outliers
            gl, gn = offset(tl, tn, rng.uniform(0, 360), abs(rng.normal(0, sigma)))
            meta.append((test[k]["name"], sid, road, tl, tn, gl, gn, heading))
            k += 1
        lat, lon = offset(lat, lon, float(rng.uniform(0, 360)), float(rng.uniform(150, 600)))
        seg += 1
    with open(C.PROCESSED / "test_meta.csv", "w") as f:
        f.write("image,segment_id,road_class,true_lat,true_lon,gps_lat,gps_lon,heading\n")
        for r in meta:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.7f},{r[4]:.7f},{r[5]:.7f},{r[6]:.7f},{r[7]:.2f}\n")
    with open(C.PROCESSED / "segment_history.csv", "w") as f:
        f.write("segment_id,month,condition,rainfall,traffic,month_sin,month_cos\n")
        for r in hist:
            f.write(f"{r[0]},{r[1]}," + ",".join(f"{x:.5f}" for x in r[2:]) + "\n")
    return seg


def offset(lat, lon, heading_deg, dist_m):
    R = 6371008.8
    h = np.radians(heading_deg)
    dlat = dist_m * np.cos(h) / R
    dlon = dist_m * np.sin(h) / (R * np.cos(np.radians(lat)))
    return lat + np.degrees(dlat), lon + np.degrees(dlon)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-crack", type=int, default=1500, help="cap crack images for class balance / speed (0 = all)")
    ap.add_argument("--max-pothole", type=int, default=0)
    ap.add_argument("--pothole-dir", type=Path, default=None, help="local pothole dataset (YOLO-seg or COCO)")
    ap.add_argument("--crack-dir", type=Path, default=None, help="local crack dataset (YOLO-seg)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dup-thr", type=int, default=2, help="pHash Hamming distance treated as duplicate")
    ap.add_argument("--group-thr", type=int, default=8, help="pHash distance treated as same scene (kept in one split)")
    a = ap.parse_args()
    C.ensure_dirs()
    rng = np.random.default_rng(a.seed)

    # ---- acquire
    crack_root = a.crack_dir
    if crack_root is None and download(CRACK_URL, RAW / "crack-seg.zip"):
        crack_root = extract(RAW / "crack-seg.zip", RAW / "crack-seg")
    pothole_root = a.pothole_dir
    if pothole_root is None:
        ok = all(download(HF_POTHOLE.format(s), RAW / f"pothole_{s}.zip") for s in ("train", "valid", "test"))
        if ok:
            pothole_root = RAW / "pothole-seg"
            for s in ("train", "valid", "test"):
                extract(RAW / f"pothole_{s}.zip", pothole_root / s)
    if crack_root is None or pothole_root is None:
        raise SystemExit("dataset download failed; pass --crack-dir / --pothole-dir with local copies")

    cracks = read_yolo_tree(crack_root, {0: 1}, "crack")
    potholes = read_coco_tree(pothole_root, 0, "pothole") or read_yolo_tree(pothole_root, {0: 0}, "pothole")
    print(f"raw: {len(potholes)} pothole images, {len(cracks)} crack images")
    if a.max_crack and len(cracks) > a.max_crack:
        cracks = [cracks[i] for i in sorted(rng.choice(len(cracks), a.max_crack, replace=False))]
    if a.max_pothole and len(potholes) > a.max_pothole:
        potholes = [potholes[i] for i in sorted(rng.choice(len(potholes), a.max_pothole, replace=False))]
    items = [it for it in potholes + cracks if it["polys"]]
    no_label = len(potholes) + len(cracks) - len(items)

    # ---- curate
    items, n_dup, D = group_items(items, a.dup_thr, a.group_thr)
    grouped_split(items, rng)
    idx = {id(it): i for i, it in enumerate(items)}
    hashes = np.array([it["hash"] for it in items], dtype=np.uint64)
    split_arr = np.array([it["split"] for it in items])
    Dk = hamming_matrix(hashes)
    cross = Dk[split_arr[:, None] != split_arr[None, :]]
    min_cross = int(cross.min()) if cross.size else -1
    groups_cross = len({it["group"] for it in items if it["split"] == "train"} & {it["group"] for it in items if it["split"] == "test"})
    assert groups_cross == 0, "leakage: a near-duplicate group spans train and test"

    # ---- write
    write_yolo(items)
    thr = severity_thresholds(items)
    export_patches(items, rng)
    n_seg = simulate_routes(items, rng)

    # ---- stats / dataset card numbers
    stats = {"raw_pothole_images": len(potholes), "raw_crack_images_used": len(cracks), "dropped_unlabelled": no_label,
             "dropped_duplicates": n_dup, "near_duplicate_groups": len({it["group"] for it in items}),
             "min_cross_split_phash_distance": min_cross, "group_threshold": a.group_thr,
             "severity_thresholds": thr, "test_route_segments": n_seg, "seed": a.seed, "splits": {}}
    for s in ("train", "val", "test"):
        sub = [it for it in items if it["split"] == s]
        inst = Counter(C.CLASS_NAMES[c] for it in sub for c, _ in it["polys"])
        stats["splits"][s] = {"images": len(sub), "instances": dict(inst),
                              "by_source": dict(Counter(it["source"] for it in sub))}
    C.save_json(C.RESULTS / "dataset_stats.json", stats)
    md = ["# Dataset statistics", "", f"seed={a.seed}; duplicates removed (pHash<= {a.dup_thr}): {n_dup}; "
          f"near-duplicate groups: {stats['near_duplicate_groups']}; min pHash distance across splits: {min_cross} "
          f"(> group threshold {a.group_thr} => no near-duplicate leakage)", "",
          "| split | images | pothole inst. | crack inst. | sources |", "|---|---|---|---|---|"]
    for s, v in stats["splits"].items():
        md.append(f"| {s} | {v['images']} | {v['instances'].get('pothole', 0)} | {v['instances'].get('crack', 0)} | {v['by_source']} |")
    md += ["", "Severity tertiles (damaged-area fraction of image, train split):", ""]
    for k, v in thr.items():
        md.append(f"- {k}: low < {v['t1']:.4f} <= medium < {v['t2']:.4f} <= high (n={v['n']}, median mask/box fill {v['box_fill']:.2f})")
    C.write_md("01_dataset.md", "\n".join(md) + "\n")
    print("\n".join(md))
    mosaic(items)


def mosaic(items, n=12):
    tiles = []
    for it in items[:: max(1, len(items) // n)][:n]:
        im = Image.open(C.YOLO_DIR / "images" / it["split"] / it["name"]).convert("RGB").resize((200, 200))
        d = ImageDraw.Draw(im)
        for c, p in it["polys"]:
            d.polygon([(x * 200, y * 200) for x, y in p], outline=(255, 60, 0) if c == 0 else (0, 200, 255), width=2)
        tiles.append(im)
    m = Image.new("RGB", (200 * 6, 200 * ((len(tiles) + 5) // 6)), "white")
    for i, t in enumerate(tiles):
        m.paste(t, ((i % 6) * 200, (i // 6) * 200))
    m.save(C.FIGS / "dataset_samples.jpg", quality=90)


if __name__ == "__main__":
    main()
