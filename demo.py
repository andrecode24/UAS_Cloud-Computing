"""Side-by-side demo: M0 (COCO yolo26s, no retraining) vs M2 (fine-tuned helmet detector).

Three modes, picked from --source:
  1. Test set with labels  -> python demo.py --source Dataset-Cloud/test_set_v4
     counts correct / missed / wrong detections per class against the ground truth.
  2. Demo folder of images  -> python demo.py --source path/to/demo_images
     no labels, so it writes manual_count.csv for you to fill in (the brief asks for a manual count).
  3. Video                  -> python demo.py --source path/to/demo.mp4
     writes a side-by-side video with the live FPS of each model.

Every run writes to demo_out/<name>/:
  side_by_side/   M0 left, M2 right, one image per input (or side_by_side.mp4)
  per_image.csv   detections, timing and (with labels) TP/FP/FN per image
  summary.md      conf threshold, avg time per image, FPS, TP/FP/FN, P/R/F1, mAP table
  summary.json    the same numbers, machine readable
"""
import argparse, csv, glob, json, os, platform, time
import cv2, numpy as np
from ultralytics import YOLO

CLASSES = {0: "Helmet", 1: "No-Helmet"}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VID_EXT = (".mp4", ".avi", ".mov", ".mkv")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="image folder, dataset folder (images/ + labels/), or video")
    p.add_argument("--labels", default=None, help="YOLO label folder (auto: <source>/labels if it exists)")
    p.add_argument("--m0", default="yolo26s.pt", help="M0: pretrained COCO weights, used as-is")
    p.add_argument("--m2", default="Dataset-Cloud/weights/E3_best.pt", help="M2: fine-tuned weights")
    p.add_argument("--conf", type=float, default=0.38,
                   help="confidence threshold (0.38 = peak of M2's F1 curve on the test set)")
    p.add_argument("--imgsz", type=int, default=960, help="M2 was trained at 960")
    p.add_argument("--iou-match", type=float, default=0.5, help="IoU needed to count a detection as correct")
    p.add_argument("--name", default=None, help="output folder name under demo_out/")
    p.add_argument("--max-frames", type=int, default=0, help="video only: stop after N frames (0 = all)")
    p.add_argument("--no-images", action="store_true", help="skip writing side-by-side images (faster)")
    p.add_argument("--test-results", default="Dataset-Cloud/eval_test_212/test_results.md",
                   help="mAP table from eval_test.py, copied into summary.md if present")
    return p.parse_args()


# ---------------------------------------------------------------- helpers
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_labels(path, w, h):
    """YOLO txt -> list of (cls, x1, y1, x2, y2) in pixels. Polygon lines are turned into boxes."""
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        v = line.split()
        if len(v) < 5:
            continue
        c, xy = int(float(v[0])), list(map(float, v[1:]))
        if len(xy) == 4:
            cx, cy, bw, bh = xy
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        else:
            xs, ys = xy[0::2], xy[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        out.append((c, x1 * w, y1 * h, x2 * w, y2 * h))
    return out


def match(gt, pred, thr):
    """Greedy matching by confidence. Returns per-class TP/FP/FN and the number of class swaps
    (a prediction that sits on a GT box of the other class)."""
    tp, fp, fn = {c: 0 for c in CLASSES}, {c: 0 for c in CLASSES}, {c: 0 for c in CLASSES}
    swaps = 0
    used = set()
    for pc, conf, *pb in sorted(pred, key=lambda p: -p[1]):
        best, bi = 0.0, None
        for i, (gc, *gb) in enumerate(gt):
            if i in used or gc != pc:
                continue
            o = iou(pb, gb)
            if o > best:
                best, bi = o, i
        if bi is not None and best >= thr:
            used.add(bi); tp[pc] += 1
        else:
            fp[pc] += 1
            if any(gc != pc and iou(pb, gb) >= thr for gc, *gb in gt):
                swaps += 1
    for i, (gc, *_) in enumerate(gt):
        if i not in used:
            fn[gc] += 1
    return tp, fp, fn, swaps


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


def header(img, text, color):
    bar = np.full((48, img.shape[1], 3), color, np.uint8)
    cv2.putText(bar, text, (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def side_by_side(a, b, h=720):
    a = cv2.resize(a, (round(a.shape[1] * h / a.shape[0]), h))
    b = cv2.resize(b, (round(b.shape[1] * h / b.shape[0]), h))
    return np.hstack([a, np.full((a.shape[0], 8, 3), 255, np.uint8), b])


def run(model, img, conf, imgsz):
    t = time.perf_counter()
    r = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
    wall = (time.perf_counter() - t) * 1000
    return r, wall


def preds_of(r):
    if r.boxes is None or len(r.boxes) == 0:
        return []
    xyxy, cls, cf = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()
    return [(int(c), float(s), *b) for b, c, s in zip(xyxy, cls, cf)]


# ---------------------------------------------------------------- main
def main():
    a = parse()
    src = a.source.rstrip("/\\")
    is_video = os.path.isfile(src) and src.lower().endswith(VID_EXT)
    img_dir = src
    if not is_video and os.path.isdir(os.path.join(src, "images")):
        img_dir = os.path.join(src, "images")
        sub = [d for d in glob.glob(os.path.join(img_dir, "*")) if os.path.isdir(d)]
        if sub and not glob.glob(os.path.join(img_dir, "*.*")):   # images/test/...
            img_dir = sub[0]
    lbl_dir = a.labels
    if lbl_dir is None and not is_video:
        guess = img_dir.replace(os.sep + "images", os.sep + "labels").replace("/images", "/labels")
        lbl_dir = guess if guess != img_dir and os.path.isdir(guess) else None
    name = a.name or os.path.splitext(os.path.basename(src))[0]
    out = os.path.join("demo_out", name)
    os.makedirs(os.path.join(out, "side_by_side"), exist_ok=True)

    m0, m2 = YOLO(a.m0), YOLO(a.m2)
    dummy = np.zeros((640, 640, 3), np.uint8)
    for _ in range(3):                                   # warm-up so the first image isn't counted slow
        m0.predict(dummy, imgsz=a.imgsz, verbose=False); m2.predict(dummy, imgsz=a.imgsz, verbose=False)
    import torch
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor() or "CPU"

    times = {"M0": [], "M2": []}
    speed = {"M0": [], "M2": []}
    tot = {m: {"tp": {c: 0 for c in CLASSES}, "fp": {c: 0 for c in CLASSES},
               "fn": {c: 0 for c in CLASSES}, "swaps": 0} for m in ("M0", "M2")}
    rows, gt_total = [], {c: 0 for c in CLASSES}
    m0_coco = {}

    def frames():
        if is_video:
            cap = cv2.VideoCapture(src)
            i = 0
            while True:
                ok, f = cap.read()
                if not ok or (a.max_frames and i >= a.max_frames):
                    break
                yield f"frame_{i:05d}", f
                i += 1
            cap.release()
        else:
            for p in sorted(glob.glob(os.path.join(img_dir, "*"))):
                if p.lower().endswith(IMG_EXT):
                    yield os.path.basename(p), cv2.imread(p)

    writer = None
    for fname, img in frames():
        if img is None:
            continue
        r0, w0 = run(m0, img, a.conf, a.imgsz)
        r2, w2 = run(m2, img, a.conf, a.imgsz)
        for k, r, w in (("M0", r0, w0), ("M2", r2, w2)):
            times[k].append(w); speed[k].append(r.speed)
        p0, p2 = preds_of(r0), preds_of(r2)
        for c, *_ in p0:
            n = r0.names[c]; m0_coco[n] = m0_coco.get(n, 0) + 1
        row = {"image": fname, "M0_detections": len(p0),
               "M0_classes": ";".join(sorted({r0.names[c] for c, *_ in p0})),
               "M2_Helmet": sum(c == 0 for c, *_ in p2), "M2_No-Helmet": sum(c == 1 for c, *_ in p2),
               "M0_ms": round(w0, 1), "M2_ms": round(w2, 1)}

        if lbl_dir:
            h, w = img.shape[:2]
            gt = read_labels(os.path.join(lbl_dir, os.path.splitext(fname)[0] + ".txt"), w, h)
            for c, *_ in gt:
                gt_total[c] += 1
            # M0 has no Helmet/No-Helmet class: every GT box is a miss, nothing it predicts is our class
            p0_ours = [p for p in p0 if r0.names[p[0]] in CLASSES.values()]
            for k, pr in (("M0", p0_ours), ("M2", p2)):
                tp, fp, fn, sw = match(gt, pr, a.iou_match)
                for c in CLASSES:
                    tot[k]["tp"][c] += tp[c]; tot[k]["fp"][c] += fp[c]; tot[k]["fn"][c] += fn[c]
                tot[k]["swaps"] += sw
                row.update({f"{k}_correct": sum(tp.values()), f"{k}_wrong": sum(fp.values()),
                            f"{k}_missed": sum(fn.values())})
            row["GT_boxes"] = len(gt)
        rows.append(row)

        if not a.no_images or is_video:
            v0 = header(r0.plot(), f"M0 (COCO, as-is) | {len(p0)} det | {w0:.0f} ms", (90, 90, 90))
            v2 = header(r2.plot(), f"M2 (fine-tuned) | H {row['M2_Helmet']}  NH {row['M2_No-Helmet']}"
                                   f" | {w2:.0f} ms", (40, 120, 40))
            sbs = side_by_side(v0, v2)
            if is_video:
                if writer is None:
                    fps = cv2.VideoCapture(src).get(cv2.CAP_PROP_FPS) or 25
                    writer = cv2.VideoWriter(os.path.join(out, "side_by_side.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (sbs.shape[1], sbs.shape[0]))
                writer.write(sbs)
            else:
                cv2.imwrite(os.path.join(out, "side_by_side", os.path.splitext(fname)[0] + ".jpg"), sbs,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{fname}: M0 {len(p0)} det | M2 H {row['M2_Helmet']} NH {row['M2_No-Helmet']}"
              + (f" | M2 correct {row['M2_correct']} wrong {row['M2_wrong']} missed {row['M2_missed']}"
                 if lbl_dir else ""))
    if writer:
        writer.release()
    if not rows:
        raise SystemExit(f"No images found in {img_dir}")

    # ------------------------------------------------------------ summary
    with open(os.path.join(out, "per_image.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)

    def timing(k):
        s = {x: round(float(np.mean([d[x] for d in speed[k]])), 2) for x in ("preprocess", "inference", "postprocess")}
        s["model_total_ms"] = round(sum(s.values()), 2)
        s["wall_ms_per_image"] = round(float(np.mean(times[k])), 2)
        s["fps"] = round(1000 / s["wall_ms_per_image"], 1)
        return s

    S = {"source": src, "images": len(rows), "device": device, "conf_threshold": a.conf,
         "conf_reason": "peak of M2's F1 curve on the test set (mean F1 0.816 at conf 0.38)" if a.conf == 0.38 else "user-set",
         "imgsz": a.imgsz, "iou_match": a.iou_match, "M0_weights": a.m0, "M2_weights": a.m2,
         "timing": {"M0": timing("M0"), "M2": timing("M2")}, "M0_coco_detections": m0_coco}
    if lbl_dir:
        S["ground_truth_boxes"] = {CLASSES[c]: n for c, n in gt_total.items()}
        for k in ("M0", "M2"):
            T = tot[k]; d = {}
            for c, n in CLASSES.items():
                p, r, f = prf(T["tp"][c], T["fp"][c], T["fn"][c])
                d[n] = {"correct": T["tp"][c], "wrong": T["fp"][c], "missed": T["fn"][c], "P": p, "R": r, "F1": f}
            tp, fp, fn = (sum(T[x].values()) for x in ("tp", "fp", "fn"))
            p, r, f = prf(tp, fp, fn)
            d["all"] = {"correct": tp, "wrong": fp, "missed": fn, "P": p, "R": r, "F1": f,
                        "helmet_nohelmet_swaps": T["swaps"]}
            S[k] = d
    json.dump(S, open(os.path.join(out, "summary.json"), "w"), indent=2)

    L = [f"# Demo summary: {name}", "",
         f"- Images / frames: **{len(rows)}**  |  device: **{device}**",
         f"- Confidence threshold: **{a.conf}** ({S['conf_reason']})",
         f"- Image size: {a.imgsz}  |  a detection counts as correct at IoU >= {a.iou_match} with the right class", "",
         "## Speed (average per image)", "",
         "| model | preprocess ms | inference ms | postprocess ms | model total ms | wall-clock ms | FPS |",
         "|---|---|---|---|---|---|---|"]
    for k in ("M0", "M2"):
        t = S["timing"][k]
        L.append(f"| {k} | {t['preprocess']} | {t['inference']} | {t['postprocess']} | {t['model_total_ms']} "
                 f"| {t['wall_ms_per_image']} | {t['fps']} |")
    if lbl_dir:
        L += ["", "## Correct, wrong and missed detections", "",
              f"Ground truth: {S['ground_truth_boxes']['Helmet']} Helmet + {S['ground_truth_boxes']['No-Helmet']} No-Helmet boxes.", "",
              "| model | class | correct (TP) | wrong (FP) | missed (FN) | precision | recall | F1 |",
              "|---|---|---|---|---|---|---|---|"]
        for k in ("M0", "M2"):
            for n in ("Helmet", "No-Helmet", "all"):
                d = S[k][n]
                L.append(f"| {k} | {n} | {d['correct']} | {d['wrong']} | {d['missed']} | {d['P']} | {d['R']} | {d['F1']} |")
        L += ["", f"M2 Helmet/No-Helmet swaps (box in the right place, wrong class): {S['M2']['all']['helmet_nohelmet_swaps']}",
              "M0 has no Helmet / No-Helmet class, so it misses every box by design."]
    else:
        with open(os.path.join(out, "manual_count.csv"), "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["image", "M0_correct", "M0_missed", "M0_wrong", "M2_correct", "M2_missed", "M2_wrong",
                         "M2_Helmet_predicted", "M2_No-Helmet_predicted", "notes"])
            for r in rows:
                wr.writerow([r["image"], 0, "", "", "", "", "", r["M2_Helmet"], r["M2_No-Helmet"], ""])
        L += ["", "No labels for this set: fill in demo_out/%s/manual_count.csv by looking at side_by_side/." % name]
    L += ["", "## What M0 detects instead (COCO classes)", "",
          ", ".join(f"{k} {v}" for k, v in sorted(m0_coco.items(), key=lambda x: -x[1])) or "nothing"]
    if os.path.exists(a.test_results):
        L += ["", "## Test-set metrics from eval_test.py (conf 0.001, standard mAP evaluation)", "",
              open(a.test_results, encoding="utf-8").read()]
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n" + "\n".join(L[:40]))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
