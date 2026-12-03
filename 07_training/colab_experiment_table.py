# ==================== Cell: experiment table for the report ====================
# Re-run after every training. Reads every run in runs_uas/, writes:
#   <ROOT>/report/experiment_table.csv  and  .md   (one row per run, for Bab 3 / Lampiran B)
#   <ROOT>/report/per_class_val.csv               (Helmet / No-Helmet on val, best.pt)
#   <ROOT>/report/plots/<run>_results.png etc.    (training curves for the report)
# Fill CHANGES / DECISION below as you go (one line per run).
import os, glob, shutil, yaml, pandas as pd, ultralytics
from ultralytics import YOLO

RUNS = f"{ROOT}/runs_uas"
OUT = f"{ROOT}/report"; os.makedirs(f"{OUT}/plots", exist_ok=True)
PER_CLASS = True          # False = skip the per-class re-validation (faster)

# what changed vs the previous step, and what you decided (edit these)
CHANGES = {
    "M1_s640_seed0":          "Baseline (M1): yolo26s, imgsz 640, labels v1",
    "M1_s640_seed1":          "M1 repeat, seed 1",
    "E2_labelfix_s640_seed0": "Data: corrected labels (v2), +141 boxes in friend's set",
    "E3_v2_s960_seed0":       "Config: imgsz 640 -> 960 (small/distant riders)",
}
DECISION = {
    "M1_s640_seed0": "baseline",
    "M1_s640_seed1": "seed variation ~0.01",
    "E2_labelfix_s640_seed0": "keep v2 labels (correct ground truth); val change within seed noise",
}

def base(name):  # "E2_labelfix_s640_seed0-4" -> "E2_labelfix_s640_seed0"
    return name.rsplit("-", 1)[0] if name.rsplit("-", 1)[-1].isdigit() else name

rows, pcs = [], []
for d in sorted(glob.glob(f"{RUNS}/*/")):
    name = os.path.basename(d.rstrip("/"))
    csv, argsf = f"{d}results.csv", f"{d}args.yaml"
    if not (os.path.exists(csv) and os.path.exists(argsf)):
        continue
    r = pd.read_csv(csv); r.columns = [c.strip() for c in r.columns]
    a = yaml.safe_load(open(argsf))
    b = r.loc[r["metrics/mAP50-95(B)"].idxmax()]
    # finished = all epochs done, or early stopping triggered (no improvement for `patience` epochs)
    finished = len(r) >= a.get("epochs", 0) or (len(r) - int(b["epoch"])) >= a.get("patience", 30)
    rows.append({
        "run": name, "change": CHANGES.get(base(name), ""),
        "model": os.path.basename(str(a.get("model"))), "data": os.path.basename(os.path.dirname(str(a.get("data")))),
        "imgsz": a.get("imgsz"), "batch": a.get("batch"), "epochs_set": a.get("epochs"),
        "epochs_run": len(r), "best_epoch": int(b["epoch"]), "seed": a.get("seed"),
        "aug": f"hsv_v={a.get('hsv_v')} deg={a.get('degrees')} scale={a.get('scale')} mosaic={a.get('mosaic')} mixup={a.get('mixup')}",
        "val_P": round(b["metrics/precision(B)"], 3), "val_R": round(b["metrics/recall(B)"], 3),
        "val_mAP50": round(b["metrics/mAP50(B)"], 3), "val_mAP50-95": round(b["metrics/mAP50-95(B)"], 3),
        "train_box_loss_end": round(r["train/box_loss"].iloc[-1], 3), "val_box_loss_end": round(r["val/box_loss"].iloc[-1], 3),
        "minutes": round(r["time"].iloc[-1] / 60, 1), "status": "finished" if finished else "INCOMPLETE",
        "decision": DECISION.get(base(name), ""), "ultralytics": ultralytics.__version__,
    })
    for f in ["results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"]:
        if os.path.exists(f"{d}{f}"):
            shutil.copy(f"{d}{f}", f"{OUT}/plots/{name}_{f}")
    if PER_CLASS and finished and os.path.exists(f"{d}weights/best.pt") and os.path.exists(str(a["data"])):
        m = YOLO(f"{d}weights/best.pt").val(data=a["data"], split="val", imgsz=a["imgsz"],
                                              plots=False, verbose=False, batch=8)
        for i, c in enumerate(m.box.ap_class_index):
            p, rr, ap50, ap = m.box.class_result(i)
            pcs.append({"run": name, "class": m.names[int(c)], "P": round(p, 3), "R": round(rr, 3),
                        "mAP50": round(ap50, 3), "mAP50-95": round(ap, 3)})

t = pd.DataFrame(rows)
t.to_csv(f"{OUT}/experiment_table.csv", index=False)
with open(f"{OUT}/experiment_table.md", "w") as fh:
    fh.write(t.to_markdown(index=False))
if pcs:
    pd.DataFrame(pcs).to_csv(f"{OUT}/per_class_val.csv", index=False)
    display(pd.DataFrame(pcs))
display(t[["run", "change", "imgsz", "seed", "epochs_run", "val_P", "val_R", "val_mAP50", "val_mAP50-95", "status", "decision"]])
print("Saved to", OUT)
