# ==================== Colab cell: build the UAS dataset (own 699 + online 300) ====================
# Before running:
#   1. Zip the folder  Dataset-Cloud\dataset_own  on your laptop (right-click > Compress to ZIP)
#      and upload dataset_own.zip to your Drive folder (the same folder as online_300/).
#   2. Run Cell 1 of helmet-training.ipynb (it sets ROOT).
# Result: /content/dataset_uas with data.yaml, ready for 07_training/train.py
#   train = own train (557) + 240 online   |   val = own val (142) + 60 online
#   test  = added later from the NEW shoot (own photos only, different session)
import os, random, shutil, subprocess, yaml

assert "ROOT" in globals(), "Run Cell 1 first."
ZIP = f"{ROOT}/dataset_own.zip"
ONLINE = f"{ROOT}/online_300"
DST = "/content/dataset_uas"
assert os.path.exists(ZIP), f"Upload dataset_own.zip to {ROOT} first"

if not os.path.isdir("/content/dataset_own"):
    subprocess.run(["unzip", "-q", ZIP, "-d", "/content/"], check=True)
SRC = "/content/dataset_own"

shutil.rmtree(DST, ignore_errors=True)
for s in ("train", "val"):
    for sub in ("images", "labels"):
        os.makedirs(f"{DST}/{sub}/{s}", exist_ok=True)
    for f in os.listdir(f"{SRC}/images/{s}"):
        shutil.copy(f"{SRC}/images/{s}/{f}", f"{DST}/images/{s}/{f}")
        shutil.copy(f"{SRC}/labels/{s}/{os.path.splitext(f)[0]}.txt", f"{DST}/labels/{s}/")

# online images: 80% train, 20% val (adds No-Helmet examples to val for fairer model selection)
online = sorted(os.listdir(f"{ONLINE}/images"))
random.Random(0).shuffle(online)
n_val = round(len(online) * 0.2)
for i, f in enumerate(online):
    s = "val" if i < n_val else "train"
    stem = os.path.splitext(f)[0]
    shutil.copy(f"{ONLINE}/images/{f}", f"{DST}/images/{s}/{f}")
    shutil.copy(f"{ONLINE}/labels/{stem}.txt", f"{DST}/labels/{s}/{stem}.txt")

yaml.safe_dump({"path": DST, "train": "images/train", "val": "images/val",
                "names": {0: "Helmet", 1: "No-Helmet"}},
               open(f"{DST}/data.yaml", "w"), sort_keys=False)
for s in ("train", "val"):
    print(s, len(os.listdir(f"{DST}/images/{s}")), "images")
get_ipython().system(f"python /content/cv-yolo-tutorial/06_dataset/periksa_dataset.py --root {DST}")
print("\nNext (M1 baseline):")
print(f"python /content/cv-yolo-tutorial/07_training/train.py --data {DST}/data.yaml "
      f"--name M1_s_640 --model yolo26s.pt --project {ROOT}/runs_uas")
