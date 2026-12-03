# ==================== Colab cell: pick 300 online images (No-Helmet first) ====================
# Run in Colab AFTER Cell 1 of helmet-training.ipynb (needs ROOT and DS).
# Picks 300 images from the online dataset's TRAIN split:
#   - one image per original photo (skips Roboflow augmented copies of the same photo)
#   - images with the most No-Helmet boxes first
# Saves them to Drive: <ROOT>/online_300/images, /labels, and online_300_sources.csv
import os, csv, random, shutil, yaml

assert "DS" in globals() and "ROOT" in globals(), "Run Cell 1 first."
N = 300
SRC_SPLIT = "train"
OUT = f"{ROOT}/online_300"

names = yaml.safe_load(open(f"{DS}/data.yaml"))["names"]
names = names if isinstance(names, dict) else dict(enumerate(names))
NOHELM = [k for k, v in names.items() if str(v).lower().replace("_", "-") == "no-helmet"][0]
print("classes:", names, "| No-Helmet id:", NOHELM)

img_dir, lbl_dir = f"{DS}/{SRC_SPLIT}/images", f"{DS}/{SRC_SPLIT}/labels"
best = {}   # original photo -> (no_helmet_count, helmet_count, file)
rng = random.Random(0)
files = sorted(os.listdir(img_dir)); rng.shuffle(files)
for f in files:
    lbl = os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt")
    if not os.path.exists(lbl):
        continue
    cls = [int(float(l.split()[0])) for l in open(lbl) if l.strip()]
    nh, h = cls.count(NOHELM), len(cls) - cls.count(NOHELM)
    orig = f.split("_jpg.rf.")[0]
    if orig not in best or nh > best[orig][0]:
        best[orig] = (nh, h, f)

ranked = sorted(best.values(), key=lambda t: (-t[0], -t[1]))
pick = ranked[:N]
print(f"unique originals: {len(best)} | picked {len(pick)} | "
      f"No-Helmet boxes {sum(p[0] for p in pick)} | Helmet boxes {sum(p[1] for p in pick)} | "
      f"images with >=1 No-Helmet: {sum(1 for p in pick if p[0] > 0)}")

for sub in ("images", "labels"):
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)
with open(f"{ROOT}/online_300_sources.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["new_name", "source_file", "split", "No-Helmet", "Helmet", "source"])
    for i, (nh, h, f) in enumerate(pick, 1):
        stem = os.path.splitext(f)[0]
        new = f"online_{i:03d}"
        shutil.copy(f"{img_dir}/{f}", f"{OUT}/images/{new}{os.path.splitext(f)[1]}")
        shutil.copy(f"{lbl_dir}/{stem}.txt", f"{OUT}/labels/{new}.txt")
        w.writerow([new, f, SRC_SPLIT, nh, h,
                    "DeBoniz/helmet-detection-dataset (Hugging Face, CC BY 4.0)"])
print("Saved to", OUT, "and", f"{ROOT}/online_300_sources.csv")
