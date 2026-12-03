"""Simpan tabel perbandingan model untuk laporan (CSV + Markdown).

Hanya metrik yang valid:
  - Model sendiri (Helmet / No-Helmet): precision, recall, mAP50, mAP50-95 pada set test.
  - Model dasar (yolo26s.pt, COCO): N/A, karena COCO tidak punya kelas Helmet / No-Helmet.
    Perbandingan dengan model dasar dilakukan secara visual (gambar berdampingan).

Contoh (Colab, setelah sel setup):
    python 08_evaluasi/tabel_perbandingan.py --model /content/proj/runs/baseline_s_640-2/weights/best.pt \
        --data /content/datasetmodelloscelto/dataset10kadjusted/data.yaml --keluar /content/proj/comparison
"""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="path best.pt (model sendiri)")
ap.add_argument("--data", required=True, help="path data.yaml (split test = test_clean)")
ap.add_argument("--split", default="test")
ap.add_argument("--imgsz", type=int, default=640, help="samakan dengan saat training")
ap.add_argument("--keluar", default="comparison", help="folder keluaran")
ap.add_argument("--nama-dasar", default="yolo26s.pt", help="nama model dasar (hanya untuk label tabel)")
args = ap.parse_args()

model = YOLO(args.model)
m = model.val(data=args.data, split=args.split, imgsz=args.imgsz, plots=False)

NA = "N/A (COCO tidak punya kelas ini)"
kolom = ["Kelas", "Mine P", "Mine R", "Mine mAP50", "Mine mAP50-95", f"Base {args.nama_dasar}"]

baris = []
for i, c in enumerate(m.box.ap_class_index):
    p, r, ap50, ap_ = m.box.class_result(i)
    baris.append([model.names[int(c)], round(float(p), 3), round(float(r), 3),
                  round(float(ap50), 3), round(float(ap_), 3), NA])
baris.append(["Semua kelas", round(float(m.box.mp), 3), round(float(m.box.mr), 3),
              round(float(m.box.map50), 3), round(float(m.box.map), 3), NA])

out = Path(args.keluar)
out.mkdir(parents=True, exist_ok=True)

with open(out / "comparison_table.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(kolom)
    w.writerows(baris)

md = ["| " + " | ".join(kolom) + " |", "|" + "---|" * len(kolom)]
md += ["| " + " | ".join(str(x) for x in b) + " |" for b in baris]
md += ["", f"Set evaluasi: split '{args.split}' dari {args.data}.",
       "Model dasar N/A: COCO tidak punya kelas Helmet/No-Helmet. Dibandingkan secara visual."]
(out / "comparison_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

print("\n".join(md))
print(f"\nTersimpan di: {out / 'comparison_table.csv'} dan {out / 'comparison_table.md'}")
