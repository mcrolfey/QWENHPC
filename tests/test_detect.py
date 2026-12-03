import json
from argparse import Namespace

import numpy as np
import pytest
from PIL import Image

from conftest import MINERAL_CONFIG
from src.boxes import Box
from src.detect import (DetectConfig, DetectionDataset, average_precision, box_label_agreement, format_answer,
                        hit_score, label_key, match_view, merge_boxes, object_scores, parse_detections, run_compare,
                        run_metrics, run_report, sample_records, smart_resize, stitch_boxes, view_metrics, views)
from src.labels import LabelSpace


def test_smart_resize_matches_processor_rule():
    assert smart_resize(512, 512, 256 * 28 * 28, 512 * 512) == (504, 504)
    h, w = smart_resize(3000, 4000, 256 * 28 * 28, 1024 * 28 * 28)
    assert h % 28 == 0 and w % 28 == 0 and h * w <= 1024 * 28 * 28
    assert abs(w / h - 4000 / 3000) < 0.05


def test_answer_round_trip_and_tolerant_parsing():
    space = LabelSpace.load(MINERAL_CONFIG)
    boxes = [Box(100, 200, 300, 260, "amosite"), Box(10, 20, 50, 80, "chrysotile")]
    text = format_answer(boxes, 0.5, 0.5, space)
    objs = json.loads(text)
    assert objs[0] == {"bbox_2d": [5, 10, 25, 40], "label": "Chrysotile"}   # top-to-bottom order
    assert objs[1]["bbox_2d"] == [50, 100, 150, 130]
    fenced = '```json\n[\n  {"bbox_2d": [3, 4, 1, 2], "label": "Amosite"},\n  {"bbox_2d": [5, 6, 7'
    got = parse_detections(fenced)                      # cut-off second object is skipped
    assert len(got) == 1 and got[0]["bbox"] == [1, 2, 3, 4] and got[0]["label"] == "Amosite"
    assert parse_detections("[]") == []
    assert label_key("Amosite", space) == "amosite" and label_key("blue asbestos", space) == "crocidolite"
    assert label_key("Cement", space) is None


def test_object_scores_use_tokens_of_each_object():
    text = '[{"a":1}, {"b":2}]'
    spans = [(m["span"]) for m in [{"span": (1, 8)}, {"span": (10, 17)}]]
    ends = [1, 8, 10, 17, 18]                           # tokens: "[", obj1, ", ", obj2, "]"
    lps = [0.0, np.log(0.9), np.log(0.5), np.log(0.4), 0.0]
    s1, s2 = object_scores(spans, ends, lps)
    assert s1 == pytest.approx(np.sqrt(0.9))            # "[" and obj1
    assert s2 == pytest.approx(np.sqrt(0.5 * 0.4))      # separator and obj2
    assert len(text) == 18


def test_merge_boxes_removes_tile_duplicates_per_class():
    d = [{"bbox": [0, 0, 100, 10], "key": "a", "score": 0.9},
         {"bbox": [50, 0, 100, 10], "key": "a", "score": 0.6},   # inside the first (other tile)
         {"bbox": [50, 0, 100, 10], "key": "b", "score": 0.5},   # other class: kept
         {"bbox": [200, 0, 220, 10], "key": "a", "score": 0.4}]
    kept = merge_boxes(d)
    assert [k["score"] for k in kept] == [0.9, 0.5, 0.4]


def test_average_precision():
    assert average_precision(np.array([0.9, 0.8]), np.array([1, 1]), 2) == pytest.approx(1.0)
    assert average_precision(np.array([0.9, 0.8]), np.array([0, 1]), 1) == pytest.approx(0.5, abs=0.01)
    assert average_precision(np.array([]), np.array([]), 3) == 0.0
    assert np.isnan(average_precision(np.array([0.5]), np.array([0]), 0))


def _records(tmp_path):
    Image.fromarray(np.zeros((1024, 1024, 3), np.uint8)).save(tmp_path / "m.png")
    Image.fromarray(np.zeros((300, 400, 3), np.uint8)).save(tmp_path / "p.jpg")
    return [
        {"id": "m", "image": "m.png", "label": "chrysotile", "modality": "microscopic", "sample_id": "S1",
         "split": "train", "width": 1024, "height": 1024,
         "boxes": [{"bbox": [10, 10, 100, 30], "label": "white asbestos"}]},
        {"id": "p", "image": "p.jpg", "label": "NAD", "modality": "smartphone", "sample_id": "S2",
         "split": "train", "width": 400, "height": 300, "boxes": [{"bbox": [0, 0, 200, 150], "label": "NAD"}]},
    ]


def test_dataset_tiles_and_answers(tmp_path):
    space = LabelSpace.load(MINERAL_CONFIG)
    cfg = DetectConfig(modality="unified", tile_size=512, empty_tiles_per_image=1,
                       min_pixels=256 * 28 * 28, max_pixels=512 * 512)
    ds = DetectionDataset(_records(tmp_path), tmp_path, space, cfg, split="train", train=True)
    micro = [it for it in ds.items if it.crop is not None]
    assert len(micro) == 2 and sum(1 for it in micro if it.boxes) == 1    # fibre tile + 1 empty tile
    ex = ds[[i for i, it in enumerate(ds.items) if it.tile_idx == 0][0]]
    assert ex["image"].size == (512, 512) and "microscope" in ex["prompt"]
    box = json.loads(ex["answer"])
    assert len(box) == 1 and box[0]["label"] == "Chrysotile"
    assert max(box[0]["bbox_2d"]) <= 504                                   # resized tile coordinates
    empty = ds[[i for i, it in enumerate(ds.items) if it.crop and not it.boxes][0]]
    assert empty["answer"] == "[]"
    test = DetectionDataset(_records(tmp_path), tmp_path, space, cfg, split="train", train=False)
    assert sum(1 for it in test.items if it.crop is not None) == 4         # evaluation: every tile
    assert test[0]["answer"] == ""


def test_sample_records_stratified():
    space = LabelSpace.load(MINERAL_CONFIG)
    recs = [{"id": f"c{i}", "label": "chrysotile"} for i in range(80)] + \
           [{"id": f"n{i}", "label": "NAD"} for i in range(20)]
    got = sample_records(recs, space, 10, seed=1)
    assert sum(r["label"] == "chrysotile" for r in got) == 8 and len(got) == 10
    assert got == sample_records(recs, space, 10, seed=1)


def _write_run(path, space, dets):
    path.mkdir(parents=True)
    space.to_json(path / "label_space.json")
    space.to_json(path / "truth_space.json")
    gt = [{"record_id": "r1", "sample_id": "S1", "modality": "microscopic", "image_key": "chrysotile",
           "image": "x.png", "width": 100, "height": 100,
           "boxes": [{"bbox": [0, 0, 10, 10], "key": "chrysotile"}, {"bbox": [50, 50, 60, 60], "key": "amosite"}]},
          {"record_id": "r2", "sample_id": "S2", "modality": "microscopic", "image_key": "non_asbestos",
           "image": "y.png", "width": 100, "height": 100, "boxes": [{"bbox": [20, 20, 40, 40], "key": "non_asbestos"}]}]
    (path / "gt_000of001.jsonl").write_text("\n".join(json.dumps(g) for g in gt), encoding="utf-8")
    rows = [{"record_id": rid, "tile": -1, "crop": None, "raw": "", "detections": d} for rid, d in dets.items()]
    (path / "detections_000of001.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_metrics_and_compare(tmp_path):
    space = LabelSpace.load(MINERAL_CONFIG)
    good = {"r1": [{"bbox": [0, 0, 10, 10], "key": "chrysotile", "label": "Chrysotile", "score": 0.9},
                   {"bbox": [50, 50, 60, 60], "key": "crocidolite", "label": "Crocidolite", "score": 0.8}],
            "r2": [{"bbox": [20, 20, 40, 40], "key": "non_asbestos", "label": "Non-asbestos", "score": 0.7}]}
    bad = {"r1": [{"bbox": [70, 70, 90, 90], "key": "chrysotile", "label": "Chrysotile", "score": 0.9}], "r2": []}
    _write_run(tmp_path / "a", space, good)
    _write_run(tmp_path / "b", space, bad)
    for run in ("a", "b"):
        run_metrics(Namespace(run_dir=str(tmp_path / run), class_mapping=None, min_score=0.0, bootstrap=20,
                              previews=0, seed=0))
    m = json.loads((tmp_path / "a" / "metrics.json").read_text())
    assert m["views"]["any"]["map50"] == pytest.approx(1.0)
    assert m["views"]["binary"]["recall50"] == pytest.approx(1.0)          # crocidolite box is still asbestos
    t = m["views"]["type"]["per_class"]
    assert t["amosite"]["recall50"] == 0 and t["chrysotile"]["ap50"] == pytest.approx(1.0)
    assert m["image_level_binary"]["accuracy"] == 1.0
    # labels: the crocidolite box sits on the amosite fibre -> located, but wrongly named
    ag = m["box_label_agreement"]["type_iou50"]
    assert ag["pairs"] == 3 and ag["agreement"] == pytest.approx(2 / 3)
    assert m["box_label_agreement"]["binary_iou50"]["agreement"] == 1.0
    # image class from boxes: r1 is a chrysotile image; chrysotile 0.9 beats crocidolite 0.8
    tl = m["image_level_from_boxes"]["type"]
    assert tl["model_boxes"]["accuracy"] == 1.0 and tl["annotated_boxes"]["n"] == 2
    pred = __import__("pandas").read_csv(tmp_path / "a" / "predictions.csv")
    assert set(pred["task"]) == {"binary", "type"}
    run_report(Namespace(results_dir=str(tmp_path)))
    assert (tmp_path / "summary_labels.csv").exists()
    run_compare(Namespace(a=str(tmp_path / "a"), b=str(tmp_path / "b"), name_a="a", name_b="b",
                          views=["any", "type", "shared"], pair="auto", bootstrap=50, seed=0,
                          output=str(tmp_path / "cmp.json")))
    c = json.loads((tmp_path / "cmp.json").read_text())
    assert c["views"]["any"]["paired"] is True
    assert c["views"]["any"]["difference_b_minus_a"]["map50"] == pytest.approx(-1.0)
    assert "skipped" in c["views"]["shared"]


def test_views_skip_type_for_unknown_test_classes():
    space = LabelSpace.load(MINERAL_CONFIG)
    gt = {"r": {"record_id": "r", "sample_id": "s", "image_key": "x", "boxes": [{"bbox": [0, 0, 1, 1], "key": "a_cry"}]}}
    assert "type" not in views(space, space, gt)
    preds, counts = match_view(gt, {"r": []}, views(space, space, gt)["any"])
    assert view_metrics(preds, counts, ["object"])["recall50"] == 0.0


def test_hit_rule_counts_pieces_of_a_thin_fibre():
    fibre = [0, 0, 400, 400]                       # diagonal fibre: big, mostly empty box
    piece = [0, 0, 150, 150]                       # model boxed the first part only
    assert hit_score(piece, fibre) == 1.0          # IoU would be only 0.14
    assert hit_score([0, 0, 2000, 2000], [0, 0, 100, 100]) == 0.0   # far bigger box is not a hit
    space = LabelSpace.load(MINERAL_CONFIG)
    gt = {"r": {"record_id": "r", "sample_id": "s", "image_key": "chrysotile",
                "boxes": [{"bbox": fibre, "key": "chrysotile"}]}}
    dets = {"r": [{"bbox": piece, "key": "chrysotile", "score": 0.9},
                  {"bbox": [250, 250, 400, 400], "key": "chrysotile", "score": 0.8}]}
    v = views(space, space, gt)["any"]
    m = view_metrics(*match_view(gt, dets, v), v["classes"])
    assert m["recall50"] == 0 and m["recall_hit"] == 1.0 and m["precision_hit"] == 0.5
    assert m["precision_onfibre"] == 1.0 and m["recall_onfibre"] == 1.0   # both pieces lie on the fibre


def test_stitch_joins_tile_pieces_only():
    a = {"bbox": [400, 100, 512, 160], "key": "c", "score": 0.9, "tile": 0, "crop": [0, 0, 512, 512]}
    b = {"bbox": [460, 150, 600, 200], "key": "c", "score": 0.7, "tile": 1, "crop": [460, 0, 972, 512]}
    far = {"bbox": [800, 400, 850, 450], "key": "c", "score": 0.5, "tile": 1, "crop": [460, 0, 972, 512]}
    other = {"bbox": [470, 150, 600, 200], "key": "d", "score": 0.6, "tile": 1, "crop": [460, 0, 972, 512]}
    got = stitch_boxes([a, b, far, other])
    joined = [g for g in got if g.get("pieces") == 2]
    assert len(got) == 3 and joined[0]["bbox"] == [400, 100, 600, 200] and joined[0]["score"] == 0.9
    whole = [{"bbox": [0, 0, 10, 10], "key": "c", "score": 1.0, "tile": -1, "crop": None}] * 2
    assert len(stitch_boxes(whole)) == 2             # whole images are never stitched


def test_box_label_agreement_reports_wrong_names():
    space = LabelSpace.load(MINERAL_CONFIG)
    gt = {"r": {"record_id": "r", "sample_id": "s", "image_key": "amosite",
                "boxes": [{"bbox": [0, 0, 10, 10], "key": "amosite"}]}}
    dets = {"r": [{"bbox": [0, 0, 10, 10], "key": "chrysotile", "score": 0.9}]}
    rows, summ = box_label_agreement(gt, dets, views(space, space, gt)["type"], "iou50")
    assert summ["pairs"] == 1 and summ["agreement"] == 0.0
    assert summ["confusion"] == {"amosite": {"chrysotile": 1}}
