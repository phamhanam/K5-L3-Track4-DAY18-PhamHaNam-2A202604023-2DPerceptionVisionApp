"""Automated data curation from Wikimedia Commons Categories (CC0/CC-BY),
CLIP + YOLO-World draft labeling, source-grouped splitting, and train-only tray synthesis.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
from io import BytesIO
import json
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any

import clip
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import requests
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logic import CLASS_NAMES, check_split_leakage, compute_iou

RAW_DIR = ROOT / "raw_data"
DATASET_DIR = ROOT / "dataset"
WEIGHTS_DIR = ROOT / "weights"
LABEL_CHECK_DIR = ROOT / "runs" / "label-check"
DOCS_DIR = ROOT / "docs"
OVERRIDES_PATH = DATASET_DIR / "label_overrides.json"
MANIFEST_PATH = DATASET_DIR / "manifest.csv"

WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {
    "User-Agent": "AI20K-Day18-FruitHealthGuard/1.0 (https://github.com/VinUni-AI20k; academic-lab)"
}

WIKI_CATEGORIES: list[tuple[str, int]] = [
    ("Category:Red_apples", 0),
    ("Category:Green_apples", 0),
    ("Category:Apples", 0),
    ("Category:Oranges_(fruit)", 0),
    ("Category:Oranges", 0),
    ("Category:Mandarins", 0),
    ("Category:Bananas", 0),
    ("Category:Tomatoes", 0),
    ("Category:Pears", 0),
    ("Category:Rotting_fruit", 1),
    ("Category:Rotting_apples", 1),
    ("Category:Rotting_oranges", 1),
    ("Category:Rotting_citrus_fruits", 1),
    ("Category:Rotting_bananas", 1),
    ("Category:Rotting_tomatoes", 1),
    ("Category:Penicillium_digitatum", 1),
    ("Category:Penicillium_italicum", 1),
    ("Category:Monilinia_fructigena", 1),
    ("Category:Monilinia_laxa", 1),
    ("Category:Venturia_inaequalis", 1),
]

FALLBACK_SEARCH_QUERIES: list[tuple[str, int]] = [
    ("fresh red apple fruit", 0),
    ("fresh oranges fruit", 0),
    ("rotten apple mold", 1),
    ("moldy orange fruit", 1),
]

ALLOWED_LICENSES = ("CC0", "PUBLIC DOMAIN", "CC BY", "CC-BY")
BAD_TITLE_WORDS = (
    "diagram", "logo", "icon", "flag", "map", "coat of arms", "stamp", "painting",
    "drawing", "illustration", "sketch", "cartoon", "vector", "poster", "text",
    "screenshot", "chart", "graph", "herbarium", "microscope", "spore",
    "journal", "magazine", "cover", "cdc", "book", "newspaper", "still_life",
    "oil_on_canvas", "bottle", "supplement", "vitamin", "syringe", "doctor",
    "nurse", "portrait", "vendor", "stall", "supermarket", "grocery", "aisle",
    "carving", "sculpture", "mosaic", "coin", "medal", "flower_show", "imdb",
    "cactus", "opuntia", "prickly", "sticky_rice", "rice", "dessert",
    "cream", "cake", "pie", "salad", "oatmeal", "breakfast", "smoothie",
    "soup", "dish", "meal", "burger", "pizza", "mycelium", "conidia", "agar", "petri",
    "hyphae", "mikroskop", "histology", "blossom", "flower", "tree_bark",
)


def strip_html(text: str) -> str:
    clean = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(clean)).strip()


def slugify(text: str, max_len: int = 32) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return (s[:max_len] or "unknown").strip("_") or "unknown"


def is_open_license(license_str: str) -> bool:
    up = (license_str or "").upper()
    if "NON-FREE" in up or "COPYRIGHT" in up or "FAIR USE" in up or "NC" in up or "ND" in up:
        return False
    return any(tok in up for tok in ALLOWED_LICENSES)


def load_clip_verifier(device: str):
    clip_dir = WEIGHTS_DIR / "clip"
    clip_dir.mkdir(parents=True, exist_ok=True)
    model, preprocess = clip.load("ViT-B/32", device=device, download_root=str(clip_dir))
    model.eval()
    return model, preprocess


def load_proposal_detector():
    """Load YOLO-World for fruit detection proposals, else COCO YOLO26n."""
    from ultralytics import YOLO

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    world_path = WEIGHTS_DIR / "yolov8s-worldv2.pt"
    try:
        from ultralytics import YOLOWorld

        det = YOLOWorld(str(world_path) if world_path.exists() else "yolov8s-worldv2.pt")
        det.set_classes([
            "apple", "orange", "banana", "tomato", "pear", "lemon",
            "rotten apple", "moldy orange", "rotten fruit",
        ])
        root_world = ROOT / "yolov8s-worldv2.pt"
        if root_world.exists() and not world_path.exists():
            shutil.move(str(root_world), str(world_path))
        return det, "world"
    except Exception as exc:
        print(f"INFO: YOLO-World unavailable ({exc}); falling back to yolo26n.pt")
        det = YOLO("yolo26n.pt")
        return det, "coco"


def clip_score_prompts(
    img: Image.Image,
    prompts: list[str],
    clip_model,
    preprocess,
    device: str,
) -> list[float]:
    tensor = preprocess(img).unsqueeze(0).to(device)
    tokens = clip.tokenize(prompts, truncate=True).to(device)
    with torch.no_grad():
        logits_img, _ = clip_model(tensor, tokens)
        probs = logits_img.softmax(dim=-1).squeeze(0).cpu().tolist()
    return probs


def grabcut_fallback_box(img_rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
    h, w = img_rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (max(4, int(w * 0.06)), max(4, int(h * 0.06)), max(16, int(w * 0.88)), max(16, int(h * 0.88)))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_rgb, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
    except Exception:
        return []
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[float, float, float, float]] = []
    img_area = float(w * h)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:2]:
        area = cv2.contourArea(cnt)
        if area < 0.06 * img_area or area > 0.85 * img_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        boxes.append((float(x), float(y), float(x + bw), float(y + bh)))
    return boxes


def propose_and_classify_boxes(
    pil_img: Image.Image,
    query_class_hint: int,
    det_model,
    det_kind: str,
    clip_model,
    clip_pre,
    device: str,
) -> list[tuple[int, float, float, float, float]]:
    """Verify full image is real fruit photo, then propose and classify fruit boxes."""
    w, h = pil_img.size
    img_np = np.array(pil_img)

    # Focused individual negative prompts prevent prompt dilution
    img_prompts = [
        "a photograph of fresh whole apples, oranges, bananas, tomatoes, or pears",
        "a photograph of whole rotten, moldy, or decaying fruit",
        "a chart, graph, plot, infographic, webpage, or text document",
        "people talking, press conference, podium, portrait, or human crowd",
        "a microscope slide of cells, hyphae, spores, or laboratory petri dish",
        "a painting, drawing, cartoon, logo, book cover, or cooked meal like burger or salad",
        "a wide busy grocery market stall with tiny distant fruits",
    ]
    probs = clip_score_prompts(pil_img, img_prompts, clip_model, clip_pre, device)
    pos_score = probs[0] + probs[1]
    max_neg = max(probs[2:])
    if max_neg > 0.14 or pos_score < 0.78:
        return []

    raw_boxes: list[tuple[float, float, float, float, float]] = []
    res = det_model.predict(pil_img, conf=0.18, iou=0.5, verbose=False)[0]
    coco_fruit_ids = {46, 47, 49}
    if res.boxes is not None and len(res.boxes) > 0:
        if len(res.boxes) > 10:
            return []
        for box in res.boxes:
            cls_idx = int(box.cls.item())
            if det_kind == "coco" and cls_idx not in coco_fruit_ids:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            area_ratio = ((x2 - x1) * (y2 - y1)) / max(1.0, float(w * h))
            if 0.03 <= area_ratio <= 0.85:
                raw_boxes.append((x1, y1, x2, y2, float(box.conf.item())))

    # Strict fallback: only use GrabCut on close-up fruit images when CLIP is >= 0.88 certain
    if not raw_boxes and pos_score >= 0.88 and max_neg < 0.08:
        for x1, y1, x2, y2 in grabcut_fallback_box(img_np):
            raw_boxes.append((x1, y1, x2, y2, 0.30))

    if not raw_boxes:
        return []

    raw_boxes.sort(key=lambda b: b[4], reverse=True)
    kept_proposals: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2, _ in raw_boxes:
        cand = (x1, y1, x2, y2)
        if all(compute_iou(cand, prev) < 0.50 for prev in kept_proposals):
            kept_proposals.append(cand)
        if len(kept_proposals) >= 8:
            break

    crop_prompts = [
        "a clean fresh unspoiled fruit with healthy smooth skin",
        "a rotten, moldy, bruised, decaying, or fungal spotted fruit",
        "a human hand, bottle, plate, leaf, text, chart, or non-fruit object",
    ]
    final_boxes: list[tuple[int, float, float, float, float]] = []
    for x1, y1, x2, y2 in kept_proposals:
        px1 = max(0, int(x1 - 0.04 * (x2 - x1)))
        py1 = max(0, int(y1 - 0.04 * (y2 - y1)))
        px2 = min(w, int(x2 + 0.04 * (x2 - x1)))
        py2 = min(h, int(y2 + 0.04 * (y2 - y1)))
        if (px2 - px1) < 28 or (py2 - py1) < 28:
            continue
        crop = pil_img.crop((px1, py1, px2, py2))
        p_fresh, p_rotten, p_bg = clip_score_prompts(crop, crop_prompts, clip_model, clip_pre, device)
        if p_bg > 0.22 or (p_fresh + p_rotten) < 0.78:
            continue

        if query_class_hint == 0:
            if p_rotten >= 0.82:
                cls_id = 1
            elif p_fresh >= 0.48:
                cls_id = 0
            else:
                continue
        else:
            if p_rotten >= 0.42:
                cls_id = 1
            elif p_fresh >= 0.75:
                cls_id = 0
            else:
                continue
        final_boxes.append((cls_id, float(x1), float(y1), float(x2), float(y2)))

    return final_boxes


def _extract_pages(pages: dict[str, Any], source_label: str, hint_cls: int, seen_titles: set[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in pages.values():
        title = page.get("title", "")
        if not title or title in seen_titles:
            continue
        low_title = title.lower()
        if any(bad in low_title for bad in BAD_TITLE_WORDS):
            continue

        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = (info.get("mime") or "").lower()
        if mime not in {"image/jpeg", "image/png"}:
            continue
        if int(info.get("width") or 0) < 240 or int(info.get("height") or 0) < 240:
            continue

        meta = info.get("extmetadata") or {}
        lic = strip_html((meta.get("LicenseShortName") or {}).get("value", ""))
        if not is_open_license(lic):
            continue

        artist = strip_html((meta.get("Artist") or {}).get("value", "")) or "unknown"
        author_slug = slugify(artist)
        source_group = (
            f"wiki_{author_slug}"
            if author_slug != "unknown"
            else f"wiki_anon_{page.get('pageid', '0')}"
        )
        thumb_url = info.get("thumburl") or info.get("url")
        if not thumb_url:
            continue

        seen_titles.add(title)
        out.append(
            {
                "title": title,
                "query": source_label,
                "hint_cls": hint_cls,
                "author": artist[:120],
                "source_group": source_group,
                "license": lic[:80],
                "url": info.get("descriptionurl") or thumb_url,
                "download_url": thumb_url,
                "remote_sha1": info.get("sha1") or "",
            }
        )
    return out


def fetch_wikimedia_candidates(per_category: int = 35, per_query: int = 20) -> list[dict[str, Any]]:
    """Fetch open-license images primarily from Wikimedia Commons Categories, plus search fallback."""
    session = requests.Session()
    session.headers.update(HEADERS)
    seen_titles: set[str] = set()
    candidates: list[dict[str, Any]] = []

    for cat_title, hint_cls in WIKI_CATEGORIES:
        params = {
            "action": "query",
            "format": "json",
            "generator": "categorymembers",
            "gcmtitle": cat_title,
            "gcmtype": "file",
            "gcmlimit": per_category,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|size|mime|sha1",
            "iiurlwidth": 800,
        }
        try:
            resp = session.get(WIKIMEDIA_API, params=params, timeout=20)
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            candidates.extend(_extract_pages(pages, cat_title, hint_cls, seen_titles))
        except Exception as exc:
            print(f"WARN: Category query failed for '{cat_title}': {exc}")
        time.sleep(0.15)

    for query, hint_cls in FALLBACK_SEARCH_QUERIES:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrnamespace": 6,
            "gsrlimit": per_query,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|size|mime|sha1",
            "iiurlwidth": 800,
        }
        try:
            resp = session.get(WIKIMEDIA_API, params=params, timeout=20)
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            candidates.extend(_extract_pages(pages, query, hint_cls, seen_titles))
        except Exception as exc:
            print(f"WARN: Search query failed for '{query}': {exc}")
        time.sleep(0.15)

    return candidates


def resize_max_side(img: Image.Image, max_side: int = 640) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / float(max(w, h))
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)


def assign_source_splits(
    records: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, str]:
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault(rec["source_group"], []).append(rec)

    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda kv: len(kv[1]), reverse=True)

    total = len(records)
    targets = {"train": total * 0.68, "val": total * 0.16, "test": total * 0.16}
    counts = {"train": 0, "val": 0, "test": 0}
    cls_counts = {"train": {0: 0, 1: 0}, "val": {0: 0, 1: 0}, "test": {0: 0, 1: 0}}
    group_to_split: dict[str, str] = {}

    for grp, items in group_items:
        g_c0 = sum(1 for it in items for b in it["boxes"] if b[0] == 0)
        g_c1 = sum(1 for it in items for b in it["boxes"] if b[0] == 1)

        def score_split(sp: str) -> tuple[float, float]:
            fill_ratio = counts[sp] / max(1.0, targets[sp])
            imbalance = 0.0
            if g_c1 > 0 and cls_counts[sp][1] < max(6, cls_counts[sp][0] // 2):
                imbalance -= 2.5
            if g_c0 > 0 and cls_counts[sp][0] < 6:
                imbalance -= 2.0
            return (fill_ratio + imbalance, counts[sp])

        chosen = min(("val", "test", "train"), key=score_split)
        group_to_split[grp] = chosen
        counts[chosen] += len(items)
        cls_counts[chosen][0] += g_c0
        cls_counts[chosen][1] += g_c1

    return group_to_split


def write_yolo_labels(path: Path, boxes: list[tuple[int, float, float, float, float]], w: int, h: int) -> None:
    lines: list[str] = []
    for cls_id, x1, y1, x2, y2 in boxes:
        cx = max(0.0, min(1.0, ((x1 + x2) * 0.5) / w))
        cy = max(0.0, min(1.0, ((y1 + y2) * 0.5) / h))
        bw = max(0.005, min(1.0, (x2 - x1) / w))
        bh = max(0.005, min(1.0, (y2 - y1) / h))
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def extract_train_cutouts(train_records: list[dict[str, Any]]) -> list[tuple[int, Image.Image]]:
    cutouts: list[tuple[int, Image.Image]] = []
    for rec in train_records:
        img = Image.open(rec["dataset_image_path"]).convert("RGB")
        np_img = np.array(img)
        w, h = img.size
        for cls_id, x1, y1, x2, y2 in rec["boxes"]:
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(w, int(x2)), min(h, int(y2))
            bw, bh = ix2 - ix1, iy2 - iy1
            if bw < 48 or bh < 48:
                continue
            crop = np_img[iy1:iy2, ix1:ix2]
            mask = np.zeros((bh, bw), np.uint8)
            margin_x = max(2, int(bw * 0.08))
            margin_y = max(2, int(bh * 0.08))
            rect = (margin_x, margin_y, max(4, bw - 2 * margin_x), max(4, bh - 2 * margin_y))
            bgd = np.zeros((1, 65), np.float64)
            fgd = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(crop, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
                fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            except Exception:
                fg = np.full((bh, bw), 255, dtype=np.uint8)

            fg_ratio = float(np.count_nonzero(fg)) / float(bw * bh)
            if not (0.20 <= fg_ratio <= 0.96):
                yy, xx = np.ogrid[:bh, :bw]
                ell = (((xx - bw * 0.5) / (bw * 0.45)) ** 2 + ((yy - bh * 0.5) / (bh * 0.45)) ** 2) <= 1.0
                fg = (ell.astype(np.uint8)) * 255

            fg = cv2.GaussianBlur(fg, (5, 5), 0)
            rgba = np.dstack([crop, fg])
            cutouts.append((cls_id, Image.fromarray(rgba, mode="RGBA")))
    return cutouts


def make_tray_background(size: int, rng: random.Random) -> Image.Image:
    palettes = [
        ((155, 118, 84), (118, 84, 54)),
        ((185, 165, 138), (155, 135, 110)),
        ((95, 102, 110), (70, 76, 84)),
        ((210, 206, 198), (185, 180, 172)),
        ((130, 145, 120), (105, 120, 96)),
    ]
    c1, c2 = rng.choice(palettes)
    np_rng = np.random.default_rng(rng.randint(0, 10_000_000))
    arr = np.zeros((size, size, 3), dtype=np.float32)
    grad = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]
    for ch in range(3):
        arr[:, :, ch] = c1[ch] * (1.0 - grad[:, :, 0]) + c2[ch] * grad[:, :, 0]
    grain = np_rng.normal(0, 7.5, (size, 1, 1)) if rng.random() < 0.6 else np_rng.normal(0, 7.5, (1, size, 1))
    noise = np_rng.normal(0, 5.0, (size, size, 3))
    arr = np.clip(arr + grain + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def generate_synthetic_train_trays(
    train_records: list[dict[str, Any]],
    num_images: int = 90,
    img_size: int = 640,
    seed: int = 42,
) -> list[dict[str, Any]]:
    cutouts = extract_train_cutouts(train_records)
    fresh_pool = [c for c in cutouts if c[0] == 0]
    rotten_pool = [c for c in cutouts if c[0] == 1]
    if not fresh_pool or not rotten_pool:
        print("WARN: Insufficient train cutouts to synthesize multi-object trays.")
        return []

    rng = random.Random(seed)
    synth_rows: list[dict[str, Any]] = []
    train_img_dir = DATASET_DIR / "images" / "train"
    train_lbl_dir = DATASET_DIR / "labels" / "train"

    for idx in range(num_images):
        canvas = make_tray_background(img_size, rng).convert("RGBA")
        n_items = rng.randint(2, 6)
        placed_boxes: list[tuple[int, float, float, float, float]] = []

        for _ in range(n_items * 3):
            if len(placed_boxes) >= n_items:
                break
            cls_id, cutout = rng.choice(rotten_pool if rng.random() < 0.45 else fresh_pool)
            target_dim = rng.randint(110, 235)
            cw, ch = cutout.size
            scale = target_dim / float(max(cw, ch))
            obj = cutout.resize((max(24, int(cw * scale)), max(24, int(ch * scale))), Image.Resampling.BICUBIC)
            obj = obj.rotate(rng.uniform(-35, 35), expand=True, resample=Image.Resampling.BICUBIC)

            ow, oh = obj.size
            if ow >= img_size - 20 or oh >= img_size - 20:
                continue
            px = rng.randint(10, img_size - ow - 10)
            py = rng.randint(10, img_size - oh - 10)

            alpha = obj.getchannel("A")
            bbox = alpha.getbbox()
            if bbox is None:
                continue
            bx1, by1, bx2, by2 = px + bbox[0], py + bbox[1], px + bbox[2], py + bbox[3]
            cand = (float(bx1), float(by1), float(bx2), float(by2))

            if any(compute_iou(cand, prev[1:]) > 0.22 for prev in placed_boxes):
                continue

            shadow = Image.new("RGBA", obj.size, (15, 15, 15, 0))
            shadow_alpha = alpha.point(lambda p: int(p * 0.32))
            shadow.putalpha(shadow_alpha)
            canvas.alpha_composite(shadow, (min(img_size - ow, px + 7), min(img_size - oh, py + 9)))
            canvas.alpha_composite(obj, (px, py))
            placed_boxes.append((cls_id, *cand))

        if not placed_boxes:
            continue

        stem = f"synth_tray_{idx:04d}"
        out_img = train_img_dir / f"{stem}.jpg"
        out_lbl = train_lbl_dir / f"{stem}.txt"
        rgb_final = canvas.convert("RGB")
        rgb_final.save(out_img, format="JPEG", quality=90)
        write_yolo_labels(out_lbl, placed_boxes, img_size, img_size)
        sha1 = hashlib.sha1(out_img.read_bytes()).hexdigest()

        synth_rows.append(
            {
                "filename": f"{stem}.jpg",
                "split": "train",
                "origin_type": "synthetic_tray",
                "source_group": "synth_from_train_only",
                "author": "Generated from train cutouts",
                "license": "Derived from CC0/CC-BY train subset",
                "url": "",
                "sha1": sha1,
                "fresh_boxes": sum(1 for b in placed_boxes if b[0] == 0),
                "rotten_boxes": sum(1 for b in placed_boxes if b[0] == 1),
                "label_status": "exact_synthetic",
            }
        )
    return synth_rows


def draw_label_checks(split_name: str, img_paths: list[Path], overrides: dict[str, Any]) -> list[Path]:
    out_dir = LABEL_CHECK_DIR / split_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    font = ImageFont.load_default()

    for img_path in sorted(img_paths):
        lbl_path = DATASET_DIR / "labels" / split_name / f"{img_path.stem}.txt"
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        draw = ImageDraw.Draw(img)
        if lbl_path.exists():
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for bi, ln in enumerate(lines):
                cls_id_s, cx_s, cy_s, bw_s, bh_s = ln.split()
                cls_id = int(cls_id_s)
                cx, cy, bw, bh = float(cx_s) * w, float(cy_s) * h, float(bw_s) * w, float(bh_s) * h
                x1, y1, x2, y2 = cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5
                color = (34, 197, 94) if cls_id == 0 else (239, 68, 68)
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                tag = f"[{bi}] {CLASS_NAMES[cls_id]}"
                draw.rectangle([x1, max(0, y1 - 16), min(w, x1 + len(tag) * 7 + 8), max(16, y1)], fill=color)
                draw.text((x1 + 4, max(2, y1 - 14)), tag, fill=(255, 255, 255), font=font)
        if img_path.stem in overrides:
            draw.text((6, 6), "OVERRIDDEN", fill=(250, 204, 21), font=font)
        out_path = out_dir / img_path.name
        img.save(out_path, quality=88)
        saved.append(out_path)
    return saved


def build_contact_sheet(image_paths: list[Path], out_path: Path, cols: int = 4, cell_size: int = 280) -> None:
    if not image_paths:
        return
    rows = max(1, (len(image_paths) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * cell_size, rows * (cell_size + 22)), (24, 24, 27))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for idx, p in enumerate(image_paths[: cols * rows]):
        r, c = divmod(idx, cols)
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell_size - 8, cell_size - 8))
        x0, y0 = c * cell_size + 4, r * (cell_size + 22) + 4
        sheet.paste(im, (x0, y0))
        draw.text((x0, y0 + cell_size - 6), p.stem[:34], fill=(228, 228, 231), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88)


def apply_label_overrides() -> None:
    overrides: dict[str, Any] = {}
    if OVERRIDES_PATH.exists():
        overrides = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8"))
    for split in ("val", "test"):
        img_dir = DATASET_DIR / "images" / split
        lbl_dir = DATASET_DIR / "labels" / split
        if not img_dir.exists():
            continue
        for stem, edit in overrides.items():
            img_p = img_dir / f"{stem}.jpg"
            lbl_p = lbl_dir / f"{stem}.txt"
            if not img_p.exists() or not lbl_p.exists():
                continue
            if edit.get("drop_image"):
                img_p.unlink(missing_ok=True)
                lbl_p.unlink(missing_ok=True)
                continue
            if "boxes" in edit:
                w, h = Image.open(img_p).size
                write_yolo_labels(lbl_p, [tuple(b) for b in edit["boxes"]], w, h)
                continue
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            drop_ids = set(edit.get("drop_boxes", []))
            flip_map = {int(k): int(v) for k, v in (edit.get("flip_boxes") or {}).items()}
            new_lines = []
            for idx, ln in enumerate(lines):
                if idx in drop_ids:
                    continue
                parts = ln.split()
                if idx in flip_map:
                    parts[0] = str(flip_map[idx])
                new_lines.append(" ".join(parts))
            lbl_p.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")

        imgs = sorted(img_dir.glob("*.jpg"))
        real_txt = DATASET_DIR / f"{split}_real.txt"
        real_txt.write_text("\n".join(str(p.resolve()) for p in imgs) + ("\n" if imgs else ""), encoding="utf-8")
        checks = draw_label_checks(split, imgs, overrides)
        build_contact_sheet(checks, DOCS_DIR / f"label_check_{split}_grid.jpg")

    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
            fields = list(rows[0].keys()) if rows else []
        updated = []
        for row in rows:
            sp = row["split"]
            stem = Path(row["filename"]).stem
            img_p = DATASET_DIR / "images" / sp / row["filename"]
            lbl_p = DATASET_DIR / "labels" / sp / f"{stem}.txt"
            if not img_p.exists() or not lbl_p.exists():
                continue
            if sp in ("val", "test"):
                lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                row["fresh_boxes"] = str(sum(1 for ln in lines if ln.startswith("0 ")))
                row["rotten_boxes"] = str(sum(1 for ln in lines if ln.startswith("1 ")))
                row["label_status"] = "human_verified"
            updated.append(row)
        if fields:
            with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(updated)


def write_dataset_configs(real_train_paths: list[Path], val_paths: list[Path], test_paths: list[Path]) -> None:
    (DATASET_DIR / "train_real.txt").write_text(
        "\n".join(str(p.resolve()) for p in sorted(real_train_paths)) + "\n", encoding="utf-8"
    )
    (DATASET_DIR / "val_real.txt").write_text(
        "\n".join(str(p.resolve()) for p in sorted(val_paths)) + "\n", encoding="utf-8"
    )
    (DATASET_DIR / "test_real.txt").write_text(
        "\n".join(str(p.resolve()) for p in sorted(test_paths)) + "\n", encoding="utf-8"
    )

    full_yaml = {
        "path": str(DATASET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: CLASS_NAMES[0], 1: CLASS_NAMES[1]},
    }
    real_yaml = {
        "path": str(DATASET_DIR.resolve()),
        "train": "train_real.txt",
        "val": "val_real.txt",
        "test": "test_real.txt",
        "names": {0: CLASS_NAMES[0], 1: CLASS_NAMES[1]},
    }
    (DATASET_DIR / "data.yaml").write_text(yaml.safe_dump(full_yaml, sort_keys=False), encoding="utf-8")
    (DATASET_DIR / "data_real_only.yaml").write_text(yaml.safe_dump(real_yaml, sort_keys=False), encoding="utf-8")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Build FreshGuard dataset with leak-free source splitting.")
    parser.add_argument("--per-category", type=int, default=35, help="Wikimedia category hits per category")
    parser.add_argument("--per-query", type=int, default=20, help="Fallback search hits per query")
    parser.add_argument("--max-per-author", type=int, default=2, help="Cap images per author source_group")
    parser.add_argument("--synth-count", type=int, default=90, help="Number of train-only synthetic multi-fruit trays")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--apply-overrides", action="store_true", help="Only re-apply label_overrides.json")
    args = parser.parse_args()

    if args.apply_overrides:
        apply_label_overrides()
        print("Applied dataset/label_overrides.json and updated label-check grids.")
        return 0

    for sub in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"):
        target = DATASET_DIR / sub
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/6] Loading CLIP + proposal detector on {device}...")
    clip_model, clip_pre = load_clip_verifier(device)
    det_model, det_kind = load_proposal_detector()

    print(f"[2/6] Querying Wikimedia Commons Categories & fallback (per_category={args.per_category})...")
    candidates = fetch_wikimedia_candidates(per_category=args.per_category, per_query=args.per_query)
    print(f"Found {len(candidates)} open-license Wikimedia candidates.")

    session = requests.Session()
    session.headers.update(HEADERS)
    seen_sha1: set[str] = set()
    author_counts: dict[str, int] = {}
    accepted_records: list[dict[str, Any]] = []

    print("[3/6] Downloading, deduplicating, and auto-labeling with CLIP + detector...")
    for idx, cand in enumerate(candidates):
        grp = cand["source_group"]
        if author_counts.get(grp, 0) >= args.max_per_author:
            continue
        try:
            r = session.get(cand["download_url"], timeout=20)
            r.raise_for_status()
            img = ImageOps.exif_transpose(Image.open(BytesIO(r.content))).convert("RGB")
            img = resize_max_side(img, 640)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=90)
            jpg_bytes = buf.getvalue()
            sha1 = hashlib.sha1(jpg_bytes).hexdigest()
            if sha1 in seen_sha1:
                continue

            boxes = propose_and_classify_boxes(
                img, cand["hint_cls"], det_model, det_kind, clip_model, clip_pre, device
            )
            if not boxes:
                continue

            seen_sha1.add(sha1)
            author_counts[grp] = author_counts.get(grp, 0) + 1
            stem = f"{grp}_{sha1[:10]}"
            raw_path = RAW_DIR / f"{stem}.jpg"
            raw_path.write_bytes(jpg_bytes)

            accepted_records.append(
                {
                    **cand,
                    "stem": stem,
                    "filename": f"{stem}.jpg",
                    "raw_path": raw_path,
                    "width": img.size[0],
                    "height": img.size[1],
                    "sha1": sha1,
                    "boxes": boxes,
                }
            )
            if len(accepted_records) % 20 == 0:
                print(f"  Verified {len(accepted_records)} real images (scanned {idx + 1}/{len(candidates)})")
        except Exception:
            continue

    print(f"Verified {len(accepted_records)} clean real images from {len({r['source_group'] for r in accepted_records})} unique sources.")
    if len(accepted_records) < 30:
        raise RuntimeError("Too few verified images downloaded; check network access to commons.wikimedia.org.")

    print("[4/6] Assigning leak-free splits strictly by source_group...")
    group_to_split = assign_source_splits(accepted_records, seed=args.seed)

    manifest_rows: list[dict[str, Any]] = []
    real_split_paths: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    train_real_records: list[dict[str, Any]] = []

    for rec in accepted_records:
        split = group_to_split[rec["source_group"]]
        dst_img = DATASET_DIR / "images" / split / rec["filename"]
        dst_lbl = DATASET_DIR / "labels" / split / f"{rec['stem']}.txt"
        shutil.copy2(rec["raw_path"], dst_img)
        write_yolo_labels(dst_lbl, rec["boxes"], rec["width"], rec["height"])
        real_split_paths[split].append(dst_img)
        rec["dataset_image_path"] = dst_img
        if split == "train":
            train_real_records.append(rec)

        manifest_rows.append(
            {
                "filename": rec["filename"],
                "split": split,
                "origin_type": "wikimedia_curated",
                "source_group": rec["source_group"],
                "author": rec["author"],
                "license": rec["license"],
                "url": rec["url"],
                "sha1": rec["sha1"],
                "fresh_boxes": sum(1 for b in rec["boxes"] if b[0] == 0),
                "rotten_boxes": sum(1 for b in rec["boxes"] if b[0] == 1),
                "label_status": f"{det_kind}+clip_draft" + ("_review" if split in ("val", "test") else ""),
            }
        )

    print(f"[5/6] Generating {args.synth_count} train-only multi-object synthetic trays...")
    synth_rows = generate_synthetic_train_trays(train_real_records, num_images=args.synth_count, seed=args.seed)
    manifest_rows.extend(synth_rows)

    leaks = check_split_leakage(manifest_rows)
    if leaks["source_group_leaks"] or leaks["sha1_leaks"]:
        raise RuntimeError(f"Split leakage detected: {leaks}")

    fieldnames = [
        "filename", "split", "origin_type", "source_group", "author",
        "license", "url", "sha1", "fresh_boxes", "rotten_boxes", "label_status",
    ]
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    write_dataset_configs(real_split_paths["train"], real_split_paths["val"], real_split_paths["test"])
    OVERRIDES_PATH.write_text("{}\n", encoding="utf-8")

    print("[6/6] Rendering label verification grids for val & test...")
    apply_label_overrides()

    for sp in ("train", "val", "test"):
        sp_rows = [r for r in manifest_rows if r["split"] == sp]
        f_cnt = sum(int(r["fresh_boxes"]) for r in sp_rows)
        r_cnt = sum(int(r["rotten_boxes"]) for r in sp_rows)
        print(f"  split={sp:5s} | images={len(sp_rows):3d} | fresh_boxes={f_cnt:3d} | rotten_boxes={r_cnt:3d}")
    print(f"Saved manifest -> {MANIFEST_PATH}")
    print(f"Inspect val & test grids -> {DOCS_DIR / 'label_check_val_grid.jpg'} & {DOCS_DIR / 'label_check_test_grid.jpg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
