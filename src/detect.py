"""Object detection with Qwen2.5-VL: the model answers with bounding boxes.

The classification experiments ask "is there asbestos?" and "which type?". This
module asks the model to *locate* every annotated object and name its class, and
scores the boxes against the annotations, with the same design: a micro model, a
macro (phone) model and the zero-shot base model, each tested on microscope and
macro test images, plus statistical comparisons.

Answer format (Qwen2.5-VL's native grounding format, absolute pixel coordinates in
the image as the model sees it after resizing)::

    [{"bbox_2d": [x1, y1, x2, y2], "label": "Chrysotile Pointy"}, ...]     or  []

Microscope images are cut into tiles, as for classification; boxes predicted on
tiles are mapped back to the full image and duplicates in overlapping tiles are
merged.

Sub-commands
------------
``predict``  run an adapter (or the zero-shot base model) on a split. Writes
             ``detections_<shard>.jsonl`` and ``gt_<shard>.jsonl``; with
             ``--num_shards`` several jobs can share one test set.
``metrics``  merge the shards and score them (CPU only, seconds to minutes):
             COCO-style AP at IoU 0.50 and 0.50:0.95, precision / recall / F1 at
             IoU 0.5, per class, plus image-level asbestos found / not found.
``compare``  bootstrap comparison of two scored runs (paired when they share images).
``report``   one summary table of every scored run.

Box confidence: generation gives no score per box, so each box is scored by the
geometric mean of the probabilities of the tokens that wrote it (including the
token that started it). It is only used to rank boxes for AP.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from src.boxes import Box, clip_box, crop_boxes, hflip_boxes, tile_grid, vflip_boxes
from src.labels import LabelSpace, normalise
from src.manifest import read_manifest, resolve_image

Image.MAX_IMAGE_PIXELS = None
log = logging.getLogger("detect")

IOU_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]
# Fibre-friendly matching (thin, often diagonal objects; boxes cut by tile edges):
LOOSE_IOU = [0.1, 0.25]          # extra, looser IoU thresholds (mAP10, mAP25)
HIT_THR = 0.5                    # "hit": >= half of the smaller box lies inside the other box ...
HIT_MAX_AREA_RATIO = 10.0        # ... and the boxes differ in area by at most this factor
STITCH_GAP = 8.0                 # px: tile pieces closer than this are joined (stitched scoring)
PATCH = 28  # Qwen2.5-VL: 14 px patches merged 2x2 -> images are resized to multiples of 28


# =========================================================================
# Geometry and answer text (no torch needed)
# =========================================================================
def smart_resize(height: int, width: int, min_pixels: int, max_pixels: int,
                 factor: int = PATCH) -> tuple[int, int]:
    """Size (height, width) the Qwen2.5-VL processor resizes an image to; the model's
    box coordinates refer to this size. Same rule as transformers' smart_resize."""
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def overlap_small(a, b) -> float:
    """Intersection over the smaller box (1.0 if one lies inside the other)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def detection_prompt(modality: str, names: list[str], tiled: bool, hint: bool = True) -> str:
    desc = {"microscopic": "microscope image of a material sample",
            "smartphone": "smartphone photograph of a building material"}[modality] if hint else "image"
    if tiled and hint:
        desc = "region cropped from a " + desc
    return (f"Locate every object of these classes in this {desc}: {', '.join(names)}. "
            'Output a JSON list with one entry per object: {"bbox_2d": [x1, y1, x2, y2], "label": "<class>"}. '
            "Use one of the listed class names as the label. Output [] if there are none.")


def format_answer(boxes: list[Box], scale_x: float, scale_y: float, space: LabelSpace,
                  max_boxes: int = 0) -> str:
    """Target answer: boxes (labels are class keys) scaled to the resized image,
    ordered top-to-bottom, left-to-right."""
    items = sorted(boxes, key=lambda b: (round(b.y_min), round(b.x_min)))
    if max_boxes:
        items = sorted(sorted(items, key=lambda b: -b.area)[:max_boxes],
                       key=lambda b: (round(b.y_min), round(b.x_min)))
    out = [{"bbox_2d": [round(b.x_min * scale_x), round(b.y_min * scale_y),
                        round(b.x_max * scale_x), round(b.y_max * scale_y)],
            "label": space.by_key(b.label).name} for b in items]
    return json.dumps(out, ensure_ascii=False)


_OBJ = re.compile(r"\{[^{}]*\}")
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def parse_detections(text: str) -> list[dict]:
    """Objects in a model answer: ``{"bbox": [x1, y1, x2, y2], "label": str, "span": (start, end)}``.

    Tolerates code fences, a missing closing bracket (cut-off answers) and
    ``bbox``/``bbox_2d`` keys; entries without four numbers are skipped."""
    out = []
    for m in _OBJ.finditer(text):
        chunk = m.group(0)
        try:
            obj = json.loads(chunk)
            coords = obj.get("bbox_2d", obj.get("bbox"))
            label = str(obj.get("label", ""))
        except (json.JSONDecodeError, AttributeError):
            bm = re.search(r'"bbox(?:_2d)?"\s*:\s*\[([^\]]*)\]', chunk)
            lm = re.search(r'"label"\s*:\s*"([^"]*)"', chunk)
            coords = [float(v) for v in _NUM.findall(bm.group(1))] if bm else None
            label = lm.group(1) if lm else ""
        if not isinstance(coords, (list, tuple)) or len(coords) != 4:
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in coords)
        except (TypeError, ValueError):
            continue
        out.append({"bbox": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                    "label": label.strip(), "span": (m.start(), m.end())})
    return out


def label_key(label: str, space: LabelSpace) -> str | None:
    """Class key of a label the model wrote (name, code or alias), or None."""
    n = normalise(label)
    for c in space.classes:
        if normalise(c.name) == n or c.key == n:
            return c.key
    try:
        return space.map(label)
    except ValueError:
        return None


def object_scores(spans: list[tuple[int, int]], token_ends: list[int], token_logprobs: list[float]) -> list[float]:
    """Confidence of each answer object: geometric mean of the probabilities of the
    tokens overlapping its text span, plus the token before it (the decision to write
    another object). ``token_ends[k]`` is the text length after token k."""
    scores = []
    starts = [0] + token_ends[:-1]
    for s, e in spans:
        ks = [k for k, (a, b) in enumerate(zip(starts, token_ends)) if b > s and a < e]
        if ks and ks[0] > 0:
            ks = [ks[0] - 1] + ks
        lp = [token_logprobs[k] for k in ks]
        scores.append(float(math.exp(sum(lp) / len(lp))) if lp else 0.0)
    return scores


def merge_boxes(dets: list[dict], iou_thr: float = 0.5, contain_thr: float = 0.8) -> list[dict]:
    """Greedy per-class suppression: drops a box that repeats a higher-scoring box of
    the same class (IoU >= iou_thr, or mostly inside / around it, as happens with a
    fibre cut by the edge of one of two overlapping tiles)."""
    kept: list[dict] = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(k["key"] != d["key"] or (iou(k["bbox"], d["bbox"]) < iou_thr and
                                         overlap_small(k["bbox"], d["bbox"]) < contain_thr) for k in kept):
            kept.append(d)
    return kept


def hit_score(a, b) -> float:
    """Overlap of the smaller box with the larger one (0 when their areas differ more than
    HIT_MAX_AREA_RATIO times, so a box around a whole tile is not a hit on a small fibre)."""
    aa, ab = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    if min(aa, ab) <= 0 or max(aa, ab) / min(aa, ab) > HIT_MAX_AREA_RATIO:
        return 0.0
    return overlap_small(a, b)


def _touches_crop_edge(bbox, crop, gap: float) -> bool:
    return bool(crop) and min(bbox[0] - crop[0], bbox[1] - crop[1], crop[2] - bbox[2], crop[3] - bbox[3]) <= gap


def stitch_boxes(dets: list[dict], gap: float = STITCH_GAP) -> list[dict]:
    """Joins pieces of one object that tiling cut apart: boxes of the same class, predicted on
    different tiles, each touching the edge of its own tile, and touching or overlapping each
    other (within ``gap`` px) become one box (their union, highest score). Boxes predicted on
    whole images (no ``crop``) are returned unchanged."""
    groups = [{**d, "_tiles": {d.get("tile")}, "_edge": _touches_crop_edge(d["bbox"], d.get("crop"), gap)}
              for d in dets]
    changed = True
    while changed:
        changed = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                a, b = groups[i], groups[j]
                if (a["key"] != b["key"] or not (a["_edge"] and b["_edge"]) or a["_tiles"] & b["_tiles"]
                        or min(a["bbox"][2], b["bbox"][2]) + gap < max(a["bbox"][0], b["bbox"][0])
                        or min(a["bbox"][3], b["bbox"][3]) + gap < max(a["bbox"][1], b["bbox"][1])):
                    continue
                box = [min(a["bbox"][0], b["bbox"][0]), min(a["bbox"][1], b["bbox"][1]),
                       max(a["bbox"][2], b["bbox"][2]), max(a["bbox"][3], b["bbox"][3])]
                top = a if a["score"] >= b["score"] else b
                groups[i] = {**top, "bbox": box, "_tiles": a["_tiles"] | b["_tiles"], "_edge": True,
                             "pieces": a.get("pieces", 1) + b.get("pieces", 1)}
                del groups[j]
                changed = True
                break
            if changed:
                break
    return [{k: v for k, v in g.items() if not k.startswith("_")} for g in groups]


# =========================================================================
# Dataset
# =========================================================================
@dataclass
class DetectConfig:
    modality: str = "unified"
    tile_size: int = 0
    tile_overlap: float = 0.0
    tile_modalities: tuple[str, ...] = ("microscopic",)
    max_tiles_per_image: int = 0          # training: tiles with boxes first
    empty_tiles_per_image: int = 1        # training: tiles without boxes, answer []
    min_box_visibility: float = 0.3
    max_boxes: int = 40                   # training answers keep the largest N boxes
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 1024 * 28 * 28
    modality_hint: bool = True
    online_aug: bool = False
    exclude_augmented: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tile_modalities"] = list(self.tile_modalities)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DetectConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "tile_modalities" in known:
            known["tile_modalities"] = tuple(known["tile_modalities"])
        return cls(**known)


@dataclass
class DetItem:
    rec_idx: int
    crop: tuple[int, int, int, int] | None
    tile_idx: int
    boxes: list[Box] = field(default_factory=list)   # in crop coordinates, labels = class keys


class DetectionDataset:
    """Image (or tile) + detection prompt + JSON box answer. Works as a PyTorch
    map-style dataset (``__len__``/``__getitem__``) without importing torch.

    Training tiles: tiles with boxes (up to ``max_tiles_per_image``, seeded), plus up
    to ``empty_tiles_per_image`` tiles without boxes whose answer is ``[]``. The
    annotations do not box every fibre, so empty tiles may hold unboxed fibres; keep
    their number small. Evaluation uses every tile."""

    def __init__(self, manifest, data_dir, space: LabelSpace, cfg: DetectConfig, split: str | None,
                 train: bool = False, seed: int = 42, truth_space: LabelSpace | None = None,
                 image_cache: int = 2, select_tiles: bool | None = None, answers: bool | None = None) -> None:
        """``train``: use augmented copies and random flips. ``select_tiles`` (default:
        ``train``): training tile selection instead of every tile. ``answers`` (default:
        ``train``): build target answers (needed for training and validation loss)."""
        self.data_dir = Path(data_dir)
        self.space, self.truth, self.cfg, self.train, self.seed = space, truth_space or space, cfg, train, seed
        self.select_tiles = train if select_tiles is None else select_tiles
        self.answers = train if answers is None else answers
        records = read_manifest(manifest) if not isinstance(manifest, list) else manifest
        self.records = [r for r in records if self._keep(r, split)]
        self.items: list[DetItem] = []
        self._cache: dict[int, Image.Image] = {}
        self._cache_order: list[int] = []
        self._cache_size = image_cache
        self._build()

    def _keep(self, r: dict, split: str | None) -> bool:
        if split is not None and r.get("split") != split:
            return False
        if self.cfg.modality != "unified" and r["modality"] != self.cfg.modality:
            return False
        if "augmented_from" in r and (self.cfg.exclude_augmented or not self.train):
            return False
        return self.truth.map(r["label"]) is not None

    def gt_boxes(self, r: dict) -> list[Box]:
        out = []
        for b in r.get("boxes", []) or []:
            key = self.truth.map(b.get("label", r["label"]))
            if key is not None:
                box = Box.from_dict({**b, "label": key}, key)
                if box.area > 0:
                    out.append(box)
        return out

    def _size(self, r: dict) -> tuple[int, int]:
        if "width" in r and "height" in r:
            return int(r["width"]), int(r["height"])
        with Image.open(resolve_image(r, self.data_dir)) as im:
            return im.size

    def _build(self) -> None:
        rng = random.Random(self.seed)
        for ri, r in enumerate(self.records):
            boxes = self.gt_boxes(r)
            if self.answers:  # targets only use classes the model answers with
                boxes = [b for b in boxes if b.label in self.space.keys]
            w, h = self._size(r)
            tiled = self.cfg.tile_size > 0 and r["modality"] in self.cfg.tile_modalities
            if not tiled:
                self.items.append(DetItem(ri, None, -1, boxes))
                continue
            tiles = [(ti, win, crop_boxes(boxes, win, self.cfg.min_box_visibility))
                     for ti, win in enumerate(tile_grid(w, h, self.cfg.tile_size, self.cfg.tile_overlap))]
            if self.select_tiles:
                full = [t for t in tiles if t[2]]
                empty = [t for t in tiles if not t[2]]
                rng.shuffle(full)
                rng.shuffle(empty)
                cap = self.cfg.max_tiles_per_image or len(full)
                tiles = sorted(full[:cap] + empty[:self.cfg.empty_tiles_per_image], key=lambda t: t[0])
            self.items += [DetItem(ri, win, ti, tb) for ti, win, tb in tiles]

    def __len__(self) -> int:
        return len(self.items)

    def _load(self, ri: int) -> Image.Image:
        if ri not in self._cache:
            with Image.open(resolve_image(self.records[ri], self.data_dir)) as im:
                self._cache[ri] = im.convert("RGB")
            self._cache_order.append(ri)
            if len(self._cache_order) > self._cache_size:
                self._cache.pop(self._cache_order.pop(0), None)
        return self._cache[ri]

    def geometry(self, idx: int) -> dict:
        """Crop offset and the scale from crop pixels to the model's resized pixels."""
        it = self.items[idx]
        r = self.records[it.rec_idx]
        if it.crop is None:
            w, h = self._size(r)
            left = top = 0
        else:
            left, top, right, bottom = it.crop
            w, h = right - left, bottom - top
        rh, rw = smart_resize(h, w, self.cfg.min_pixels, self.cfg.max_pixels)
        return {"left": left, "top": top, "width": w, "height": h, "sx": rw / w, "sy": rh / h,
                "resized": [rw, rh]}

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        rec = self.records[it.rec_idx]
        img = self._load(it.rec_idx)
        if it.crop is not None:
            img = img.crop(it.crop)
        boxes = list(it.boxes)
        if self.train and self.cfg.online_aug:
            if random.random() < 0.5:
                img, boxes = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT), hflip_boxes(boxes, img.width)
            if random.random() < 0.5:
                img, boxes = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM), vflip_boxes(boxes, img.height)
        boxes = [c for c in (clip_box(b, img.width, img.height) for b in boxes) if c is not None]
        g = self.geometry(idx)
        prompt = detection_prompt(rec["modality"], self.space.names, it.crop is not None, self.cfg.modality_hint)
        # Evaluation needs no answer (and cross-domain boxes have classes the model lacks).
        answer = format_answer(boxes, g["sx"], g["sy"], self.space, self.cfg.max_boxes) if self.answers else ""
        return {"image": img, "prompt": prompt, "answer": answer, "task": "detect", "target": 0, "index": idx}

    def summary(self) -> str:
        n_boxes = sum(len(it.boxes) for it in self.items)
        per_class = Counter(b.label for it in self.items for b in it.boxes)
        empty = sum(1 for it in self.items if not it.boxes)
        lines = [f"{len(self.records)} images -> {len(self.items)} examples ({empty} without boxes), "
                 f"{n_boxes} boxes"]
        lines += [f"  {k:<14} {n}" for k, n in sorted(per_class.items())]
        return "\n".join(lines)


def detect_config_from_args(args) -> DetectConfig:
    return DetectConfig(
        modality=args.modality, tile_size=args.tile_size, tile_overlap=args.tile_overlap,
        tile_modalities=("microscopic", "smartphone") if args.tile_all_modalities else ("microscopic",),
        max_tiles_per_image=args.max_tiles_per_image, empty_tiles_per_image=args.empty_tiles_per_image,
        max_boxes=args.max_boxes, min_pixels=args.min_pixels, max_pixels=args.max_pixels,
        modality_hint=not args.no_modality_hint, online_aug=args.online_aug,
        exclude_augmented=args.exclude_augmented)


# =========================================================================
# Prediction (GPU)
# =========================================================================
def sample_records(records: list[dict], truth: LabelSpace, n: int, seed: int) -> list[dict]:
    """Seeded subset of n images, stratified by image class (proportional, at least
    one image per class)."""
    if not n or n >= len(records):
        return records
    by: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(records, key=lambda r: r["id"]):
        by[truth.map(r["label"])].append(r)
    rng = random.Random(seed)
    out = []
    for key, rs in sorted(by.items()):
        rng.shuffle(rs)
        out += rs[:max(1, round(n * len(rs) / len(records)))]
    return out


def run_predict(args) -> None:
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from transformers import LogitsProcessor, LogitsProcessorList

    from src.dataset import VLMCollator
    from src.evaluate import _maps
    from src.labels import DEFAULT_CONFIGS
    from src.model import DEFAULT_MODEL, load_model_for_inference, load_processor

    adapter = None if str(args.adapter_dir).lower() in ("none", "") else Path(args.adapter_dir)
    train_cfg = {}
    if adapter and (adapter / "train_config.json").exists():
        train_cfg = json.loads((adapter / "train_config.json").read_text(encoding="utf-8"))
    targs = train_cfg.get("args", {})
    if adapter and targs.get("task") != "detect":
        log.warning("%s was trained on task '%s', not 'detect'", adapter, targs.get("task"))

    if args.class_config:
        space = LabelSpace.load(args.class_config)
    elif adapter and (adapter / "label_space.json").exists():
        space = LabelSpace.load(adapter / "label_space.json")
    else:
        raise SystemExit("--class_config is required when the adapter has no label_space.json")

    cfg_dict = dict(train_cfg.get("detect_config", {}))
    cfg_dict.update({"online_aug": False, "max_tiles_per_image": 0, "exclude_augmented": True})
    for k in ("modality", "tile_size", "tile_overlap", "min_pixels", "max_pixels"):
        if getattr(args, k) is not None:
            cfg_dict[k] = getattr(args, k)
    cfg = DetectConfig.from_dict(cfg_dict)
    log.info("Detect config: %s", cfg.to_dict())

    manifest = args.manifest or str(Path(args.data_dir) / "manifest.jsonl")
    records = read_manifest(manifest)
    truth = space
    unknown = sorted({r["label"] for r in records if r.get("split") == args.split and "augmented_from" not in r
                      and cfg.modality in ("unified", r["modality"]) and not _maps(space, r["label"])})
    if unknown:   # cross-domain: test classes the model does not know
        defaults = LabelSpace.load(DEFAULT_CONFIGS["unified"])
        try:
            truth = LabelSpace.union([space, defaults])
        except ValueError:
            truth = defaults
        log.warning("Test labels %s are not classes of this model: scored class-agnostic, as asbestos / "
                    "non-asbestos, and in the shared classes.", unknown)

    ds = DetectionDataset(records, args.data_dir, space, cfg, split=args.split, train=False, truth_space=truth)
    chosen = sample_records(ds.records, truth, args.max_images, args.seed)
    chosen_ids = sorted(r["id"] for r in chosen)
    mine = {rid for i, rid in enumerate(chosen_ids) if i % args.num_shards == args.shard}
    ds.items = [it for it in ds.items if ds.records[it.rec_idx]["id"] in mine]
    if args.limit:
        ds.items = ds.items[: args.limit]
    keep_recs = sorted({it.rec_idx for it in ds.items})
    log.info("Shard %d/%d: %d of %d test images, %d tiles/images to run", args.shard, args.num_shards,
             len(keep_recs), len(ds.records), len(ds.items))
    if not ds.items:
        raise SystemExit("No images to predict - check --split/--modality/--shard.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    space.to_json(out / "label_space.json")
    truth.to_json(out / "truth_space.json")
    tag = f"{args.shard:03d}of{args.num_shards:03d}"
    with open(out / f"gt_{tag}.jsonl", "w", encoding="utf-8") as fh:
        for ri in keep_recs:
            r = ds.records[ri]
            w, h = ds._size(r)
            fh.write(json.dumps({"record_id": r["id"], "sample_id": r.get("sample_id", r["id"]),
                                 "modality": r["modality"], "image_key": truth.map(r["label"]),
                                 "image": str(resolve_image(r, args.data_dir)), "width": w, "height": h,
                                 "boxes": [{"bbox": b.as_list(), "key": b.label} for b in ds.gt_boxes(r)]}) + "\n")

    model_name = args.base_model or targs.get("model_name", DEFAULT_MODEL)
    proc_src = str(adapter) if adapter and (adapter / "preprocessor_config.json").exists() else model_name
    processor = load_processor(proc_src, cfg.min_pixels, cfg.max_pixels)
    model = load_model_for_inference(model_name, adapter, args.quant or targs.get("quant", "4bit"),
                                     args.attn_implementation)
    device = next(model.parameters()).device
    tok = processor.tokenizer

    class ChosenLogprob(LogitsProcessor):
        """Records the log-probability of the greedy choice at every step."""
        def __init__(self):
            self.steps = []
        def __call__(self, input_ids, scores):
            self.steps.append(torch.log_softmax(scores.float(), dim=-1).max(dim=-1).values.cpu())
            return scores

    inner = VLMCollator(processor, "generate")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        collate_fn=lambda items: (inner(items), [it["index"] for it in items]))
    header = {"adapter": str(adapter) if adapter else None, "model": model_name, "split": args.split,
              "detect_config": cfg.to_dict(), "max_images": args.max_images, "seed": args.seed}
    (out / "predict_config.json").write_text(json.dumps(header, indent=2), encoding="utf-8")
    n_bad = 0
    final = out / f"detections_{tag}.jsonl"
    partial = final.with_suffix(".partial")   # renamed when complete, so a killed job is not mistaken for done
    with open(partial, "w", encoding="utf-8") as fh, torch.inference_mode():
        for batch, idxs in tqdm(loader, desc="detect"):
            batch = {k: v.to(device) for k, v in batch.items()}
            rec = ChosenLogprob()
            gen = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 logits_processor=LogitsProcessorList([rec]))
            new = gen[:, batch["input_ids"].shape[1]:].cpu()
            lps = torch.stack(rec.steps, dim=1) if rec.steps else torch.zeros(len(idxs), 0)
            for row, idx in enumerate(idxs):
                ids = [t for t in new[row].tolist() if t not in (tok.pad_token_id, tok.eos_token_id)]
                text = tok.decode(ids, skip_special_tokens=True)
                objs = parse_detections(text)
                ends = ([len(tok.decode(ids[:k + 1], skip_special_tokens=True)) for k in range(len(ids))]
                        if objs else [])
                scores = object_scores([o["span"] for o in objs], ends, lps[row, :len(ids)].tolist())
                g = ds.geometry(idx)
                it = ds.items[idx]
                rw, rh = g["resized"]
                dets = []
                for o, s in zip(objs, scores):
                    x0, y0, x1, y1 = o["bbox"]
                    x0, x1 = (min(max(v, 0.0), rw) / g["sx"] + g["left"] for v in (x0, x1))
                    y0, y1 = (min(max(v, 0.0), rh) / g["sy"] + g["top"] for v in (y0, y1))
                    if x1 - x0 < 1 or y1 - y0 < 1:
                        continue
                    dets.append({"bbox": [round(v, 1) for v in (x0, y0, x1, y1)], "label": o["label"],
                                 "key": label_key(o["label"], space), "score": round(s, 5)})
                if text.strip() and not objs and text.strip() not in ("[]", "```json\n[]\n```"):
                    n_bad += 1
                fh.write(json.dumps({"record_id": ds.records[it.rec_idx]["id"], "tile": it.tile_idx,
                                     "crop": it.crop, "raw": text.strip()[:2000], "detections": dets}) + "\n")
    partial.replace(final)
    log.info("Done; %d answers had text but no readable box. Wrote %s", n_bad, final)


# =========================================================================
# Metrics (CPU)
# =========================================================================
def load_run(run_dir: Path) -> tuple[dict, dict, LabelSpace, LabelSpace]:
    """gt (record_id -> record) and merged detections (record_id -> list) of all shards."""
    gt, dets, tiled = {}, defaultdict(list), set()
    for f in sorted(run_dir.glob("gt_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            gt[r["record_id"]] = r
    for f in sorted(run_dir.glob("detections_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            dets[r["record_id"]] += [dict(d, tile=r.get("tile"), crop=r.get("crop")) for d in r["detections"]]
            if r.get("crop"):
                tiled.add(r["record_id"])
    if not gt:
        raise SystemExit(f"No gt_*.jsonl in {run_dir}")
    space = LabelSpace.from_json(run_dir / "label_space.json")
    truth = LabelSpace.from_json(run_dir / "truth_space.json")
    merged = {rid: merge_boxes(dets.get(rid, [])) if rid in tiled else dets.get(rid, []) for rid in gt}
    missing = [rid for rid in gt if rid not in dets]
    if missing:
        log.warning("%d images have no detections record (unfinished shard?)", len(missing))
    return gt, merged, space, truth


def views(space: LabelSpace, truth: LabelSpace, gt: dict, mapping=None) -> dict:
    """Ways of scoring the boxes. Each view: classes, gt_class(key), pred_class(key),
    image filter. A class function returning None leaves the box out of that view."""
    out = {"any": {"classes": ["object"], "gt": lambda k: "object", "pred": lambda k: "object",
                   "images": lambda r: True,
                   "about": "class-agnostic: is there an annotated object here?"}}
    asb = lambda sp: (lambda k: None if k is None or k not in sp.keys
                      else ("asbestos" if sp.is_asbestos(k) else "non-asbestos"))
    out["binary"] = {"classes": ["asbestos", "non-asbestos"], "gt": asb(truth), "pred": asb(space),
                     "images": lambda r: True, "about": "box labels reduced to asbestos / non-asbestos"}
    gt_keys = {b["key"] for r in gt.values() for b in r["boxes"]}
    if gt_keys <= set(space.keys):
        out["type"] = {"classes": [c.key for c in space.classes],
                       "gt": lambda k: k, "pred": lambda k: k if k in space.keys else None,
                       "images": lambda r: True, "about": "original classes"}
    if mapping is not None:
        out["shared"] = {"classes": mapping.classes, "gt": lambda k: mapping(k),
                         "pred": lambda k: mapping(k) if k else None,
                         "images": lambda r: mapping(r["image_key"]) is not None,
                         "about": "shared classes (images whose class has no shared counterpart left out)"}
    return out


def _rules() -> dict:
    """Match columns: tp<IoU x 100> for every IoU threshold, and tphit (the hit rule)."""
    r = {f"tp{int(round(t * 100))}": (iou, t) for t in sorted(set(IOU_THRESHOLDS + LOOSE_IOU))}
    r["tphit"] = (hit_score, HIT_THR)
    return r


MATCH_RULES = _rules()


def match_view(gt: dict, dets: dict, view: dict) -> tuple[list[dict], list[dict]]:
    """Greedy one-to-one matching per image and class, for every rule in MATCH_RULES.

    Returns prediction rows (record_id, sample_id, class, score, tp<rule>..., onhit) and gt
    count rows (record_id, sample_id, class, n, covered). ``onhit``: the box hits *some*
    annotated box of its class (several boxes on one fibre all count); ``covered``: annotated
    boxes hit by at least one predicted box."""
    preds, counts = [], []
    for rid, r in gt.items():
        if not view["images"](r):
            continue
        g_by, p_by = defaultdict(list), defaultdict(list)
        for b in r["boxes"]:
            c = view["gt"](b["key"])
            if c is not None:
                g_by[c].append(b["bbox"])
        for d in dets.get(rid, []):
            c = view["pred"](d["key"])
            if c is not None:
                p_by[c].append(d)
        for c in view["classes"]:
            gs, ps = g_by.get(c, []), sorted(p_by.get(c, []), key=lambda d: -d["score"])
            used = {col: set() for col in MATCH_RULES}
            covered = set()
            for d in ps:
                row = {"record_id": rid, "sample_id": r["sample_id"], "class": c, "score": d["score"]}
                sims = {"iou": [iou(d["bbox"], g) for g in gs], "hit": [hit_score(d["bbox"], g) for g in gs]}
                for col, (fn, t) in MATCH_RULES.items():
                    vals = sims["hit" if fn is hit_score else "iou"]
                    best, bi = 0.0, -1
                    for gi, v in enumerate(vals):
                        if gi not in used[col] and v >= t and v > best:
                            best, bi = v, gi
                    if bi >= 0:
                        used[col].add(bi)
                    row[col] = int(bi >= 0)
                hits = {gi for gi, v in enumerate(sims["hit"]) if v >= HIT_THR}
                row["onhit"] = int(bool(hits))
                covered |= hits
                preds.append(row)
            counts.append({"record_id": rid, "sample_id": r["sample_id"], "class": c, "n": len(gs),
                           "covered": len(covered)})
    return preds, counts


def average_precision(scores: np.ndarray, tp: np.ndarray, n_gt: float, weights: np.ndarray | None = None) -> float:
    """COCO 101-point interpolated AP; ``weights`` repeat predictions (bootstrap)."""
    if n_gt <= 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    w = np.ones(len(scores)) if weights is None else weights
    order = np.argsort(-scores, kind="stable")
    tpw, fpw = np.cumsum(w[order] * tp[order]), np.cumsum(w[order] * (1 - tp[order]))
    recall = tpw / n_gt
    precision = tpw / np.maximum(tpw + fpw, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        i = np.searchsorted(recall, r, side="left")
        ap += precision[i] if i < len(precision) else 0.0
    return ap / 101


def view_metrics(preds, counts, classes: list[str], min_score: float = 0.0,
                 weights: dict | None = None) -> dict:
    """AP per class and IoU threshold; precision/recall/F1 at IoU 0.5 for boxes with
    score >= min_score. ``weights``: sample_id -> multiplicity (bootstrap)."""
    import pandas as pd
    P = pd.DataFrame(preds, columns=["record_id", "sample_id", "class", "score"] + list(MATCH_RULES) + ["onhit"])
    C = pd.DataFrame(counts, columns=["record_id", "sample_id", "class", "n", "covered"])
    if weights is not None:
        P = P.assign(w=P["sample_id"].map(weights).fillna(0.0))
        C = C.assign(w=C["sample_id"].map(weights).fillna(0.0))
    else:
        P, C = P.assign(w=1.0), C.assign(w=1.0)
    # (suffix, tp column of predictions, numerator of recall from the gt counts or None)
    prf_rules = [("50", "tp50", None), ("25", "tp25", None), ("_hit", "tphit", None), ("_onfibre", "onhit", "covered")]
    per_class, out = {}, {}
    for c in classes:
        p, cc = P[P["class"] == c], C[C["class"] == c]
        n_gt = float((cc["n"] * cc["w"]).sum())
        aps = {col: average_precision(p["score"].to_numpy(), p[col].to_numpy(), n_gt, p["w"].to_numpy())
               for col in MATCH_RULES}
        sel = p[p["score"] >= min_score]
        n_pred = float(sel["w"].sum())
        v = {"n_gt": n_gt, "n_pred": n_pred, "ap50": aps["tp50"], "ap75": aps["tp75"], "ap25": aps["tp25"],
             "ap10": aps["tp10"], "ap_hit": aps["tphit"],
             "ap50_95": float(np.mean([aps[f"tp{int(round(t * 100))}"] for t in IOU_THRESHOLDS]))
             if n_gt else float("nan")}
        for suf, col, rec_col in prf_rules:
            tp = float((sel[col] * sel["w"]).sum())
            found = float((cc[rec_col] * cc["w"]).sum()) if rec_col else tp
            v[f"tp{suf}"], v[f"found{suf}"] = tp, found
            prec = tp / n_pred if n_pred else float("nan")
            rec = found / n_gt if n_gt else float("nan")
            v[f"precision{suf}"], v[f"recall{suf}"] = prec, rec
            v[f"f1{'_' if not suf.startswith('_') else ''}{suf}"] = (
                2 * prec * rec / (prec + rec) if n_pred and n_gt and prec + rec > 0 else (0.0 if n_gt else float("nan")))
        per_class[c] = v
    scored = [v for v in per_class.values() if v["n_gt"] > 0]
    mean = lambda k: float(np.nanmean([v[k] for v in scored])) if scored else float("nan")
    np_all = sum(v["n_pred"] for v in per_class.values())
    ng_all = sum(v["n_gt"] for v in per_class.values())
    out.update({"map50": mean("ap50"), "map75": mean("ap75"), "map50_95": mean("ap50_95"),
                "map25": mean("ap25"), "map10": mean("ap10"), "map_hit": mean("ap_hit"),
                "n_gt": ng_all, "n_pred": np_all, "classes_scored": len(scored), "per_class": per_class})
    for suf, _, _ in prf_rules:
        tp_all = sum(v[f"tp{suf}"] for v in per_class.values())
        found_all = sum(v[f"found{suf}"] for v in per_class.values())
        pa = tp_all / np_all if np_all else float("nan")
        ra = found_all / ng_all if ng_all else float("nan")
        out[f"precision{suf}"], out[f"recall{suf}"] = pa, ra
        out[f"f1{'_' if not suf.startswith('_') else ''}{suf}"] = (
            2 * pa * ra / (pa + ra) if np_all and ng_all and pa + ra > 0 else 0.0)
    return out


def bootstrap_view(preds, counts, classes, n_boot: int, seed: int,
                   keys=("map50", "map50_95", "precision50", "recall50", "f1_50", "map25", "map_hit", "f1_hit",
                         "precision_onfibre", "recall_onfibre")) -> dict:
    """Cluster bootstrap over specimens (sample_id): 95% intervals."""
    sids = sorted({c["sample_id"] for c in counts})
    if n_boot <= 0 or not sids:
        return {}
    rng = np.random.default_rng(seed)
    stats = defaultdict(list)
    for _ in range(n_boot):
        w = Counter(rng.choice(len(sids), len(sids)))
        m = view_metrics(preds, counts, classes, weights={sids[i]: float(k) for i, k in w.items()})
        for k in keys:
            if not math.isnan(m[k]):
                stats[k].append(m[k])
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in stats.items() if v}


def image_level(gt: dict, dets: dict, space: LabelSpace, truth: LabelSpace, min_score: float):
    """Asbestos found (any asbestos box with score >= min_score) vs the image label, in the
    predictions.csv format of src.evaluate, so ``python -m src.evaluate compare`` works."""
    import pandas as pd
    neg, pos = space.answers("binary")
    rows = []
    for rid, r in gt.items():
        s = max([d["score"] for d in dets.get(rid, []) if d["key"] in space.keys and space.is_asbestos(d["key"])
                 and d["score"] >= min_score], default=0.0)
        y_true = int(truth.is_asbestos(r["image_key"]))
        y_pred = int(any(d["key"] in space.keys and space.is_asbestos(d["key"]) and d["score"] >= min_score
                         for d in dets.get(rid, [])))
        rows.append({"record_id": rid, "sample_id": r["sample_id"], "modality": r["modality"], "task": "binary",
                     "n_tiles": 0, "y_true": y_true, "y_pred": y_pred, "true_name": [neg, pos][y_true],
                     "pred_name": [neg, pos][y_pred], "true_key": r["image_key"], "pred_key": "",
                     "correct": y_true == y_pred, f"p::{neg}": 1 - s, f"p::{pos}": s})
    return pd.DataFrame(rows)


# ---- Do the box labels agree with the class labels? -------------------------
def _asbestos_classes(view_name: str, view: dict, space: LabelSpace, truth: LabelSpace) -> set:
    """Classes of a view that are asbestos (used to give asbestos boxes priority)."""
    if view_name == "binary":
        return {"asbestos"}
    out = set()
    for sp in (space, truth):
        for k in sp.keys:
            if sp.is_asbestos(k):
                for fn in (view["gt"], view["pred"]):
                    c = fn(k)
                    if c is not None:
                        out.add(c)
    return out


def box_label_agreement(gt: dict, dets: dict, view: dict, rule: str) -> tuple[list[dict], dict]:
    """Where the model put a box on an annotated object (class-agnostic one-to-one match by the
    IoU >= 0.5 rule or the hit rule), does its label agree with the annotation's label?

    Returns the matched pairs (record_id, sample_id, true, pred, score) and a summary
    (agreement = accuracy, balanced accuracy over annotated classes, confusion counts)."""
    fn, thr = (iou, 0.5) if rule == "iou50" else (hit_score, HIT_THR)
    rows = []
    for rid, r in gt.items():
        if not view["images"](r):
            continue
        gs = [(b["bbox"], view["gt"](b["key"])) for b in r["boxes"]]
        gs = [(b, c) for b, c in gs if c is not None]
        used = set()
        for d in sorted(dets.get(rid, []), key=lambda d: -d["score"]):
            best, bi = 0.0, -1
            for gi, (g, _) in enumerate(gs):
                v = fn(d["bbox"], g)
                if gi not in used and v >= thr and v > best:
                    best, bi = v, gi
            if bi < 0:
                continue
            used.add(bi)
            pred = view["pred"](d["key"]) if d["key"] is not None else None
            rows.append({"record_id": rid, "sample_id": r["sample_id"], "true": gs[bi][1],
                         "pred": pred if pred is not None else "(other)", "score": d["score"]})
    summary = {"rule": rule, "pairs": len(rows)}
    if rows:
        t = np.array([x["true"] for x in rows]); q = np.array([x["pred"] for x in rows])
        recalls = {c: float((q[t == c] == c).mean()) for c in sorted(set(t))}
        cm = defaultdict(Counter)
        for a, b in zip(t, q):
            cm[a][b] += 1
        summary.update({"agreement": float((t == q).mean()), "balanced_agreement": float(np.mean(list(recalls.values()))),
                        "agreement_per_class": recalls, "confusion": {a: dict(b) for a, b in cm.items()}})
    return rows, summary


def image_class_frame(gt: dict, dets: dict, view_name: str, view: dict, names: dict, asb: set,
                      from_gt_boxes: bool = False):
    """The image's class read off its boxes, against the image's class label, in the
    predictions.csv format of src.evaluate (task "type").

    Rule: the summed box confidence per class; if any asbestos box is present the asbestos
    class with the highest sum wins (an image with asbestos is an asbestos image), otherwise
    the class with the highest sum. No box: no answer (counted as wrong). ``names``: class ->
    display name, in column order. With ``from_gt_boxes`` the annotated boxes are used instead
    (score 1 each): how well the box labels agree with the image labels in the data itself."""
    import pandas as pd
    classes = list(names)
    rows = []
    for rid, r in gt.items():
        true = view["gt"](r["image_key"])
        if not view["images"](r) or true not in names:
            continue
        sums = Counter()
        boxes = ([{"key": b["key"], "score": 1.0} for b in r["boxes"]] if from_gt_boxes else dets.get(rid, []))
        for d in boxes:
            c = (view["gt"] if from_gt_boxes else view["pred"])(d["key"]) if d["key"] is not None else None
            if c in names:
                sums[c] += d["score"]
        pool = {c: v for c, v in sums.items() if c in asb} or dict(sums)
        pred = max(pool, key=pool.get) if pool else None
        tot = sum(pool.values())   # probabilities follow the rule, so argmax = the decision
        rows.append({"record_id": rid, "sample_id": r["sample_id"], "modality": r["modality"], "task": "type",
                     "n_tiles": 0, "y_true": classes.index(true), "y_pred": classes.index(pred) if pred else -1,
                     "true_name": names[true], "pred_name": names[pred] if pred else "(no box)",
                     "true_key": r["image_key"], "pred_key": pred or "", "correct": pred == true,
                     **{f"p::{names[c]}": (pool.get(c, 0.0) / tot if tot else 0.0) for c in classes}})
    return pd.DataFrame(rows)


def save_previews(gt: dict, dets: dict, out: Path, n: int, seed: int, min_score: float) -> None:
    from PIL import ImageDraw
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(gt)
    random.Random(seed).shuffle(ids)
    for rid in ids[:n]:
        r = gt[rid]
        try:
            im = Image.open(r["image"]).convert("RGB")
        except OSError as exc:
            log.warning("preview skipped (%s)", exc)
            continue
        d = ImageDraw.Draw(im)
        lw = max(2, im.width // 400)
        for b in r["boxes"]:
            d.rectangle(b["bbox"], outline=(0, 200, 0), width=lw)
        for p in dets.get(rid, []):
            if p["score"] >= min_score:
                d.rectangle(p["bbox"], outline=(255, 0, 0), width=lw)
                d.text((p["bbox"][0] + 3, p["bbox"][1] + 3), f"{p['label'][:18]} {p['score']:.2f}", fill=(255, 0, 0))
        im.thumbnail((1600, 1600))
        safe = re.sub(r"[^\w.-]+", "_", rid)[-120:]
        im.save(out / f"{safe}.jpg", quality=85)


def run_metrics(args) -> None:
    import pandas as pd

    from src.evaluate import _json_safe, classification_metrics
    from src.labels import ClassMapping

    run = Path(args.run_dir)
    gt, dets, space, truth = load_run(run)
    mapping = ClassMapping.from_yaml(args.class_mapping) if args.class_mapping else None
    result = {"run_dir": str(run), "images": len(gt), "min_score": args.min_score,
              "boxes_annotated": sum(len(r["boxes"]) for r in gt.values()),
              "boxes_predicted": sum(len(v) for v in dets.values()),
              "predicted_labels_not_a_class": sum(1 for v in dets.values() for d in v if d["key"] is None),
              "views": {}}
    cfg_file = run / "predict_config.json"
    if cfg_file.exists():
        result["predict_config"] = json.loads(cfg_file.read_text(encoding="utf-8"))
    (run / "scored").mkdir(exist_ok=True)
    vs = views(space, truth, gt, mapping)
    stitched = {rid: stitch_boxes(v) for rid, v in dets.items()}
    result["boxes_predicted_stitched"] = sum(len(v) for v in stitched.values())
    result["views_stitched"] = {}
    for d, sfx, key in ((dets, "", "views"), (stitched, "_stitched", "views_stitched")):
        for name, view in vs.items():
            preds, counts = match_view(gt, d, view)
            m = view_metrics(preds, counts, view["classes"], args.min_score)
            m["ci95"] = bootstrap_view(preds, counts, view["classes"], args.bootstrap, args.seed)
            m["about"] = view["about"] + (" (tile pieces stitched)" if sfx else "")
            m["images"] = len({c["record_id"] for c in counts})
            result[key][name] = m
            pd.DataFrame(preds).to_csv(run / "scored" / f"matches_{name}{sfx}.csv", index=False)
            pd.DataFrame(counts).to_csv(run / "scored" / f"gt_counts_{name}{sfx}.csv", index=False)
            pd.DataFrame(m["per_class"]).T.to_csv(run / f"per_class_{name}{sfx}.csv")
            log.info("[%s%s] images=%d gt=%d pred=%d mAP50=%.3f mAP25=%.3f mAPhit=%.3f P/R hit=%.3f/%.3f "
                     "on-fibre P=%.3f covered R=%.3f", name, sfx, m["images"], m["n_gt"], m["n_pred"], m["map50"],
                     m["map25"], m["map_hit"], m["precision_hit"], m["recall_hit"], m["precision_onfibre"],
                     m["recall_onfibre"])
    img = image_level(gt, dets, space, truth, args.min_score)
    names = space.answers("binary")
    cm = classification_metrics(img["y_true"].to_numpy(), img["y_pred"].to_numpy(),
                                img[[f"p::{n}" for n in names]].to_numpy(), names)
    keep = ("n", "invalid_predictions", "accuracy", "balanced_accuracy", "f1_macro", "sensitivity", "specificity",
            "cohen_kappa", "roc_auc", "confusion_matrix", "class_names")
    result["image_level_binary"] = {k: cm.get(k) for k in keep}

    # Do the box labels agree with the class labels?
    keep_boxes = {rid: [d for d in v if d["score"] >= args.min_score] for rid, v in dets.items()}
    result["box_label_agreement"], result["image_level_from_boxes"] = {}, {}
    frames = [img]
    for name, view in vs.items():
        if name == "any":
            continue
        for rule in ("iou50", "hit"):
            rows, summ = box_label_agreement(gt, keep_boxes, view, rule)
            result["box_label_agreement"][f"{name}_{rule}"] = summ
            pd.DataFrame(rows).to_csv(run / "scored" / f"box_labels_{name}_{rule}.csv", index=False)
        if name == "binary":
            cnames = {"non-asbestos": names[0], "asbestos": names[1]}
        elif name == "type":
            cnames = {k: space.by_key(k).name for k in space.keys}
        else:
            cnames = {c: c for c in view["classes"]}
        asb = _asbestos_classes(name, view, space, truth)
        entry = {}
        for src_name, from_gt in (("model_boxes", False), ("annotated_boxes", True)):
            df = image_class_frame(gt, keep_boxes, name, view, cnames, asb, from_gt_boxes=from_gt)
            if df.empty:
                continue
            cmx = classification_metrics(df["y_true"].to_numpy(), df["y_pred"].to_numpy(),
                                         df[[f"p::{n}" for n in cnames.values()]].to_numpy(), list(cnames.values()))
            entry[src_name] = {k: cmx.get(k) for k in keep}
            if not from_gt and name == "type":
                frames.append(df)
            if not from_gt and name == "shared":
                df.to_csv(run / "predictions_shared.csv", index=False)
            if from_gt:
                df.to_csv(run / "scored" / f"image_labels_from_annotations_{name}.csv", index=False)
        result["image_level_from_boxes"][name] = entry
        if "model_boxes" in entry:
            log.info("[%s] image class from boxes: acc=%.3f bal_acc=%s (annotated boxes: acc=%s); box labels "
                     "agree (hit) %s", name, entry["model_boxes"]["accuracy"], entry["model_boxes"]["balanced_accuracy"],
                     entry.get("annotated_boxes", {}).get("accuracy"),
                     result["box_label_agreement"][f"{name}_hit"].get("agreement"))
    pd.concat(frames, ignore_index=True).to_csv(run / "predictions.csv", index=False)
    (run / "metrics.json").write_text(json.dumps(_json_safe(result), indent=2), encoding="utf-8")
    if args.previews:
        save_previews(gt, dets, run / "previews", args.previews, args.seed, args.min_score)
        save_previews(gt, stitched, run / "previews_stitched", args.previews, args.seed, args.min_score)
    log.info("Wrote %s", run / "metrics.json")


def run_compare(args) -> None:
    """Bootstrap comparison of mAP50 (and P/R/F1 at IoU 0.5) between two scored runs.

    Paired when the runs share images: the shared images are resampled by specimen
    for both runs together. Otherwise each run is resampled on its own. The p-value
    is a two-sided bootstrap test (differences centred on the observed difference)."""
    import pandas as pd

    from src.evaluate import _json_safe, holm

    a, b = Path(args.a), Path(args.b)
    out = {"a": str(a), "b": str(b), "name_a": args.name_a, "name_b": args.name_b, "views": {}}
    pvals = {}
    for view in args.views:
        fa, fb = a / "scored" / f"matches_{view}.csv", b / "scored" / f"matches_{view}.csv"
        if not (fa.exists() and fb.exists()):
            out["views"][view] = {"skipped": "not scored in both runs"}
            continue
        load = lambda d, kind: pd.read_csv(d / "scored" / f"{kind}_{view}.csv").astype({"sample_id": str})
        pa, ca, pb, cb = load(a, "matches"), load(a, "gt_counts"), load(b, "matches"), load(b, "gt_counts")
        classes = sorted(set(ca["class"]) & set(cb["class"]))
        if not classes or set(ca["class"]) != set(cb["class"]):
            out["views"][view] = {"skipped": "the runs have different classes in this view"}
            continue
        common = set(ca["record_id"]) & set(cb["record_id"])
        paired = bool(common) and args.pair != "none"
        if paired:
            pa, pb = pa[pa["record_id"].isin(common)], pb[pb["record_id"].isin(common)]
            ca, cb = ca[ca["record_id"].isin(common)], cb[cb["record_id"].isin(common)]
        recs = lambda df: df.to_dict("records")
        A, B = (recs(pa), recs(ca)), (recs(pb), recs(cb))
        ma, mb = view_metrics(*A, classes), view_metrics(*B, classes)
        keys = ("map50", "precision50", "recall50", "f1_50", "map25", "map_hit", "f1_hit", "precision_onfibre",
                "recall_onfibre")
        obs = {k: mb[k] - ma[k] for k in keys}
        rng = np.random.default_rng(args.seed)
        sa, sb = sorted(set(ca["sample_id"])), sorted(set(cb["sample_id"]))
        diffs = defaultdict(list)
        for _ in range(args.bootstrap):
            wa = Counter(rng.choice(len(sa), len(sa)))
            wa = {sa[i]: float(k) for i, k in wa.items()}
            if paired:
                wb = wa
            else:
                wb = Counter(rng.choice(len(sb), len(sb)))
                wb = {sb[i]: float(k) for i, k in wb.items()}
            x, y = view_metrics(*A, classes, weights=wa), view_metrics(*B, classes, weights=wb)
            for k in keys:
                if not (math.isnan(x[k]) or math.isnan(y[k])):
                    diffs[k].append(y[k] - x[k])
        res = {"paired": paired, "images": len(common) if paired else [len(set(ca["record_id"])),
                                                                       len(set(cb["record_id"]))],
               "classes": classes, "a": {k: ma[k] for k in keys}, "b": {k: mb[k] for k in keys},
               "difference_b_minus_a": obs}
        for k, v in diffs.items():
            v = np.array(v)
            res.setdefault("ci95", {})[k] = [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
            res.setdefault("p_bootstrap", {})[k] = float(min(1.0, (np.sum(np.abs(v - v.mean()) >= abs(obs[k])) + 1)
                                                         / (len(v) + 1)))
        if "p_bootstrap" in res:
            pvals[view] = res["p_bootstrap"]["map50"]
        out["views"][view] = res
        log.info("[%s] %s mAP50 %.3f vs %s %.3f: diff %.3f, p=%s (%s)", view, args.name_a, ma["map50"],
                 args.name_b, mb["map50"], obs["map50"], res.get("p_bootstrap", {}).get("map50"),
                 "paired" if paired else "unpaired")
    if pvals:   # Holm within each family (raw boxes, stitched boxes)
        out["holm_map50"] = {**holm({k: v for k, v in pvals.items() if not k.endswith("_stitched")}),
                             **holm({k: v for k, v in pvals.items() if k.endswith("_stitched")})}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(_json_safe(out), indent=2), encoding="utf-8")


def run_report(args) -> None:
    import pandas as pd
    rows, lab = [], []
    for f in sorted(Path(args.results_dir).glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        if "views" not in m:
            continue
        for boxes, key in (("raw", "views"), ("stitched", "views_stitched")):
            for v, d in m.get(key, {}).items():
                ci = d.get("ci95", {})
                rows.append({"run": f.parent.name, "view": v, "boxes": boxes, "images": d.get("images"),
                             "gt_boxes": d.get("n_gt"), "pred_boxes": d.get("n_pred"),
                             "mAP50": d.get("map50"), "mAP50_ci95": ci.get("map50"), "mAP50_95": d.get("map50_95"),
                             "precision50": d.get("precision50"), "recall50": d.get("recall50"),
                             "f1_50": d.get("f1_50"), "mAP25": d.get("map25"), "mAP25_ci95": ci.get("map25"),
                             "mAP10": d.get("map10"), "mAP_hit": d.get("map_hit"), "mAP_hit_ci95": ci.get("map_hit"),
                             "precision_hit": d.get("precision_hit"), "recall_hit": d.get("recall_hit"),
                             "f1_hit": d.get("f1_hit"), "precision_onfibre": d.get("precision_onfibre"),
                             "recall_onfibre": d.get("recall_onfibre"),
                             "image_bal_acc": m.get("image_level_binary", {}).get("balanced_accuracy")})
        ib = m.get("image_level_binary", {})
        lab.append({"run": f.parent.name, "view": "binary (any asbestos box)", "images": ib.get("n"),
                    "image_acc": ib.get("accuracy"), "image_bal_acc": ib.get("balanced_accuracy"),
                    "image_f1_macro": ib.get("f1_macro")})
        for v, e in m.get("image_level_from_boxes", {}).items():
            mb, ab = e.get("model_boxes", {}), e.get("annotated_boxes", {})
            ag = {r: m.get("box_label_agreement", {}).get(f"{v}_{r}", {}) for r in ("iou50", "hit")}
            lab.append({"run": f.parent.name, "view": v, "images": mb.get("n"), "image_acc": mb.get("accuracy"),
                        "image_bal_acc": mb.get("balanced_accuracy"), "image_f1_macro": mb.get("f1_macro"),
                        "image_no_box": mb.get("invalid_predictions"),
                        "annotations_image_acc": ab.get("accuracy"), "annotations_image_bal_acc": ab.get("balanced_accuracy"),
                        "box_pairs_iou50": ag["iou50"].get("pairs"), "box_label_agree_iou50": ag["iou50"].get("agreement"),
                        "box_pairs_hit": ag["hit"].get("pairs"), "box_label_agree_hit": ag["hit"].get("agreement"),
                        "box_label_bal_agree_hit": ag["hit"].get("balanced_agreement")})
    if not rows:
        raise SystemExit(f"No scored runs in {args.results_dir}")
    df = pd.DataFrame(rows)
    df.to_csv(Path(args.results_dir) / "summary.csv", index=False)
    lf = pd.DataFrame(lab)
    lf.to_csv(Path(args.results_dir) / "summary_labels.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.drop(columns=[c for c in df.columns if c.endswith("ci95")]).round(3).to_string(index=False))
        print()
        print(lf.round(3).to_string(index=False))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="Predict boxes on a split (GPU).")
    p.add_argument("--adapter_dir", required=True, help="Detection training output_dir, or 'none' (zero-shot).")
    p.add_argument("--base_model", default=None)
    p.add_argument("--class_config", nargs="+", default=None, help="Needed for zero-shot.")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--manifest", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--modality", choices=["microscopic", "smartphone", "unified"], default=None)
    p.add_argument("--tile_size", type=int, default=None, help="Default: as in training.")
    p.add_argument("--tile_overlap", type=float, default=None)
    p.add_argument("--min_pixels", type=int, default=None)
    p.add_argument("--max_pixels", type=int, default=None)
    p.add_argument("--max_images", type=int, default=0,
                   help="Seeded subset of N test images, stratified by class (0 = all).")
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--quant", choices=["4bit", "8bit", "none"], default=None)
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--limit", type=int, default=0, help="Debug: first N tiles/images only.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_dir", required=True)

    m = sub.add_parser("metrics", help="Merge shards and score a run (CPU).")
    m.add_argument("--run_dir", required=True)
    m.add_argument("--class_mapping", default=None)
    m.add_argument("--min_score", type=float, default=0.0,
                   help="Boxes below this confidence are ignored for P/R/F1 and the image-level decision "
                        "(AP always uses every box).")
    m.add_argument("--bootstrap", type=int, default=500)
    m.add_argument("--previews", type=int, default=0, help="Save N images with boxes drawn.")
    m.add_argument("--seed", type=int, default=0)

    c = sub.add_parser("compare", help="Bootstrap comparison of two scored runs.")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--name_a", default="A")
    c.add_argument("--name_b", default="B")
    c.add_argument("--views", nargs="+", default=["any", "binary", "type", "shared", "any_stitched",
                                                     "binary_stitched", "type_stitched", "shared_stitched"])
    c.add_argument("--pair", choices=["auto", "none"], default="auto")
    c.add_argument("--bootstrap", type=int, default=500)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--output", required=True)

    r = sub.add_parser("report", help="Summary table of every scored run in a folder.")
    r.add_argument("--results_dir", required=True)

    args = ap.parse_args()
    {"predict": run_predict, "metrics": run_metrics, "compare": run_compare, "report": run_report}[args.cmd](args)


if __name__ == "__main__":
    main()
