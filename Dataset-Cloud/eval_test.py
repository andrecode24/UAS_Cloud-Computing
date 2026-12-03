"""Final, one-shot test-set evaluation for M0 / M1 / M2 (+ M2 seed-1 repeat).

Run from the project root, AFTER all training is finished (it uses the GPU):
    .venv-train\\Scripts\\python.exe Dataset-Cloud\\eval_test.py

Options (for a dry run of the code only, never needed for the real run):
    --test-dir DIR   test set folder with images/ labels/ data_test.yaml (default Dataset-Cloud/test_set_v4)
    --out DIR        output folder (default Dataset-Cloud/eval_test)
    --device 0|cpu
"""
import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent  # Dataset-Cloud
ROOT = HERE.parent                      # project root
NAMES = {0: "Helmet", 1: "No-Helmet"}
EXCLUDE = "20261125_091003"             # old-session photo, not part of the test set


def exclude_old_session(test_dir: Path):
    ex = test_dir / "excluded"
    moved = []
    for sub, pat in (("images", "*.jpg"), ("labels", "*.txt")):
        for p in (test_dir / sub).glob(pat):
            if p.name.startswith(EXCLUDE):
                (ex / sub).mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), ex / sub / p.name)
                moved.append(f"{sub}/{p.name}")
    for c in test_dir.glob("*.cache"):
        c.unlink()
    (test_dir / "labels.cache").unlink(missing_ok=True)
    n = len(list((test_dir / "images").glob("*.jpg")))
    print(f"excluded: {moved or 'already done'}; test images now: {n}")
    return n


def evaluate(name, weights, imgsz, data_yaml, out, device):
    from ultralytics import YOLO
    m = YOLO(str(weights))
    r = m.val(data=str(data_yaml), split="test", imgsz=imgsz, batch=4, conf=0.001, iou=0.7,
              plots=True, device=device, project=str(out), name=name, exist_ok=True, verbose=True)
    b = r.box
    row = {"model": name, "weights": str(weights), "imgsz": imgsz}
    row.update({"all_P": b.mp, "all_R": b.mr, "all_mAP50": b.map50, "all_mAP50-95": b.map})
    idx = list(r.ap_class_index) if hasattr(r, "ap_class_index") else list(range(len(NAMES)))
    for c, cname in NAMES.items():
        if c in idx:
            i = idx.index(c)
            row.update({f"{cname}_P": b.p[i], f"{cname}_R": b.r[i],
                        f"{cname}_mAP50": b.ap50[i], f"{cname}_mAP50-95": b.ap[i]})
    sp = dict(r.speed)
    tot = sp["preprocess"] + sp["inference"] + sp["postprocess"]
    row.update({"ms_pre": sp["preprocess"], "ms_inf": sp["inference"], "ms_post": sp["postprocess"],
                "ms_total": tot, "FPS": 1000.0 / tot if tot else float("nan")})
    # conf that maximises mean F1 over classes
    try:
        f1 = np.asarray(b.f1_curve).mean(0)
        px = np.asarray(b.px)
        row["best_F1"], row["best_F1_conf"] = float(f1.max()), float(px[f1.argmax()])
    except Exception as e:  # noqa: BLE001
        print("F1 curve not available:", e)
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    for f in ("confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"):
        src = Path(r.save_dir) / f
        if src.exists():
            shutil.copy2(src, plots / f"{name}_{f}")
    return row


def m0_examples(test_dir, out, device, n=10):
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "yolo26s.pt"))
    ex = out / "M0_examples"
    ex.mkdir(parents=True, exist_ok=True)
    imgs = sorted((test_dir / "images").glob("*.jpg"))
    counts = Counter()
    for k, p in enumerate(imgs):
        res = m.predict(str(p), imgsz=960, conf=0.25, device=device, verbose=False)[0]
        counts.update(res.names[int(c)] for c in res.boxes.cls.tolist())
        if k < n:
            res.save(filename=str(ex / p.name))
    print("M0 (COCO yolo26s) detections over test set at conf 0.25:", dict(counts.most_common()))
    return counts


def read_gt(lbl, W, H):
    boxes = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            v = line.split()
            if len(v) == 5:
                c, x, y, w, h = int(v[0]), *map(float, v[1:])
                boxes.append((c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
    return boxes


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def size_bucket(box):
    a = (box[2] - box[0]) * (box[3] - box[1])
    return "small(<32^2)" if a < 32 ** 2 else "medium(<96^2)" if a < 96 ** 2 else "large"


def error_analysis(weights, conf, test_dir, out, device, top=20):
    from ultralytics import YOLO
    m = YOLO(str(weights))
    rows, summary = [], Counter()
    drawn = []
    for p in sorted((test_dir / "images").glob("*.jpg")):
        res = m.predict(str(p), imgsz=960, conf=conf, iou=0.7, device=device, verbose=False)[0]
        H, W = res.orig_shape
        gt = read_gt(test_dir / "labels" / f"{p.stem}.txt", W, H)
        pr = [(int(c), float(s), *bx) for c, s, bx in
              zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist())]
        pr.sort(key=lambda t: -t[1])
        gt_used = [False] * len(gt)
        tp, fps = 0, []
        for c, s, *bx in pr:  # greedy same-class matching at IoU>=0.5
            best, bi = 0.0, -1
            for j, g in enumerate(gt):
                if not gt_used[j] and g[0] == c:
                    v = iou(bx, g[1:])
                    if v > best:
                        best, bi = v, j
            if best >= 0.5:
                gt_used[bi] = True
                tp += 1
            else:
                fps.append((c, s, bx))
        fns = [g for j, g in enumerate(gt) if not gt_used[j]]
        # classify FPs
        fp_types = Counter()
        for c, s, bx in fps:
            ious_other = [iou(bx, g[1:]) for g in gt if g[0] != c]
            ious_same = [iou(bx, g[1:]) for g in gt if g[0] == c]
            if ious_other and max(ious_other) >= 0.5:
                t = f"FP_swap_pred_{NAMES[c]}"
            elif ious_same and max(ious_same) >= 0.5:
                t = "FP_duplicate"
            elif (ious_same and max(ious_same) >= 0.1) or (ious_other and max(ious_other) >= 0.1):
                t = "FP_localization"
            else:
                t = "FP_background"
            fp_types[t] += 1
        # classify FNs
        fn_types = Counter()
        for g in fns:
            other = [iou(bx, g[1:]) for c, s, bx in [(q[0], q[1], q[2:]) for q in pr] if c != g[0]]
            if other and max(other) >= 0.5:
                fn_types[f"FN_swap_gt_{NAMES[g[0]]}"] += 1
            else:
                fn_types[f"FN_missed_{NAMES[g[0]]}_{size_bucket(g[1:])}"] += 1
        summary.update(fp_types)
        summary.update(fn_types)
        summary["TP"] += tp
        rows.append({"image": p.name, "n_gt": len(gt), "n_pred": len(pr), "TP": tp, "FP": len(fps),
                     "FN": len(fns), "errors": len(fps) + len(fns),
                     "FP_types": json.dumps(dict(fp_types)), "FN_types": json.dumps(dict(fn_types))})
        drawn.append((len(fps) + len(fns), p, gt, fps, fns, pr))
    rows.sort(key=lambda r: -r["errors"])
    with open(out / "M2_errors.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ed = out / "M2_errors"
    ed.mkdir(parents=True, exist_ok=True)
    drawn.sort(key=lambda t: -t[0])
    for e, p, gt, fps, fns, pr in drawn[:top]:
        im = cv2.imread(str(p))
        th = max(2, im.shape[1] // 500)
        for c, *bx in gt:
            x0, y0, x1, y1 = map(int, bx)
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 200, 0), th)
            cv2.putText(im, NAMES[c], (x0, max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * th / 2, (0, 200, 0), th)
        for c, s, *bx in pr:
            x0, y0, x1, y1 = map(int, bx)
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 255), th)
            cv2.putText(im, f"{NAMES[c]} {s:.2f}", (x0, min(im.shape[0] - 5, y1 + 18 * th // 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6 * th / 2, (0, 0, 255), th)
        cv2.putText(im, f"FP={len(fps)} FN={len(fns)}  green=GT red=pred", (10, 30 * th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8 * th / 2, (255, 255, 255), th)
        cv2.imwrite(str(ed / f"{e:02d}err_{p.name}"), im)
    return summary


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", default=str(HERE / "test_set_v4"))
    ap.add_argument("--out", default=str(HERE / "eval_test"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--m2-seed1", default=str(ROOT / "runs_uas_local" / "E3_v2_s960_seed1" / "weights" / "best.pt"))
    a = ap.parse_args()
    test_dir, out = Path(a.test_dir), Path(a.out)
    device = int(a.device) if a.device.isdigit() else a.device
    out.mkdir(parents=True, exist_ok=True)
    data_yaml = test_dir / "data_test.yaml"

    n_test = exclude_old_session(test_dir)
    gpu = torch.cuda.get_device_name(0) if device != "cpu" and torch.cuda.is_available() else "cpu"

    models = [("M1", HERE / "weights" / "M1_best.pt", 640),
              ("M2", HERE / "weights" / "E3_best.pt", 960),
              ("M2_seed1", Path(a.m2_seed1), 960)]
    rows = [evaluate(n, w, s, data_yaml, out, device) for n, w, s in models]
    m0 = {"model": "M0", "weights": "yolo26s.pt (COCO, no helmet classes)", "imgsz": 960}
    for k in ("all", "Helmet", "No-Helmet"):
        m0.update({f"{k}_P": 0.0, f"{k}_R": 0.0, f"{k}_mAP50": 0.0, f"{k}_mAP50-95": 0.0})
    m0_counts = m0_examples(test_dir, out, device)
    rows.insert(0, m0)

    by = {r["model"]: r for r in rows}
    metric_keys = [f"{k}_{m}" for k in ("all", "Helmet", "No-Helmet") for m in ("P", "R", "mAP50", "mAP50-95")]
    diff = {"model": "M2-M1 (abs)"}
    pct = {"model": "M2-M1 (%)"}
    mean = {"model": "M2 mean±diff (seed0,seed1)"}
    for k in metric_keys:
        a2, a1, s1 = by["M2"].get(k), by["M1"].get(k), by["M2_seed1"].get(k)
        if None not in (a2, a1):
            diff[k] = a2 - a1
            pct[k] = 100 * (a2 - a1) / a1 if a1 else float("nan")
        if None not in (a2, s1):
            mean[k] = f"{(a2 + s1) / 2:.4f}±{abs(a2 - s1) / 2:.4f}"
    rows += [diff, pct, mean]

    best_conf = by["M2"].get("best_F1_conf", 0.25)
    summary = error_analysis(HERE / "weights" / "E3_best.pt", best_conf, test_dir, out, device)

    fields = ["model", "weights", "imgsz"] + metric_keys + ["ms_pre", "ms_inf", "ms_post", "ms_total", "FPS",
                                                            "best_F1", "best_F1_conf"]
    with open(out / "test_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in fields})

    md = [f"# Test-set evaluation ({n_test} images, {test_dir.name})", "",
          "conf=0.001, iou=0.7, batch=4. M0 = COCO yolo26s, has no Helmet/No-Helmet classes -> 0.", "",
          "| model | " + " | ".join(metric_keys) + " |", "|" + "---|" * (len(metric_keys) + 1)]
    for r in rows:
        md.append(f"| {r['model']} | " + " | ".join(fmt(r.get(k, "")) for k in metric_keys) + " |")
    md += ["", f"## Speed ({gpu}, ms per image)", "", "| model | imgsz | pre | inference | post | total | FPS |",
           "|---|---|---|---|---|---|---|"]
    for n in ("M1", "M2", "M2_seed1"):
        r = by[n]
        md.append(f"| {n} | {r['imgsz']} | {r['ms_pre']:.2f} | {r['ms_inf']:.2f} | {r['ms_post']:.2f} | "
                  f"{r['ms_total']:.2f} | {r['FPS']:.1f} |")
    md += ["", f"## M0 detections over the test set (conf 0.25)", "", str(dict(m0_counts.most_common())), "",
           f"## M2 error analysis (E3_best, conf={best_conf:.3f} = max mean F1 {by['M2'].get('best_F1', float('nan')):.3f}, IoU 0.5)",
           ""] + [f"- {k}: {v}" for k, v in sorted(summary.items())]
    (out / "test_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
