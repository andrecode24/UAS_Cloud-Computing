"""Convert the Roboflow COCO exports to one YOLO dataset and split train/val without leakage.

Re-runnable: images already written are skipped, so it can be run several times until done.
Usage: python3 build_own_dataset.py <Labelled-Data folder> <output folder>
"""
import collections, io, json, os, random, re, sys, time, zipfile
import cv2, numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
MAX_SIDE = 1600          # training runs at 640-1280, so 1600 keeps detail and shrinks the upload
VAL_FRAC = 0.2
SEED = 0
CLASSMAP = {"Helmet": 0, "No Helmet": 1, "No-Helmet": 1}
t0 = time.time()

def orig_name(fn):
    return re.split(r"_(?:jpg|jpeg|png|JPG|JPEG|PNG)\.rf\.", fn)[0]

# ---------- 1. read every export ----------
items = {}   # original -> dict(zip, member, boxes[(cls,cx,cy,w,h)], dropped, source)
log = []
for z in sorted(f for f in os.listdir(SRC) if f.endswith(".zip")):
    Z = zipfile.ZipFile(os.path.join(SRC, z))
    for j in [m for m in Z.namelist() if m.endswith("_annotations.coco.json")]:
        d = json.loads(Z.read(j)); sp = os.path.dirname(j)
        cats = {c["id"]: c["name"] for c in d["categories"]}
        anns = collections.defaultdict(list)
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
        for im in d["images"]:
            W, H = im["width"], im["height"]
            boxes, dropped = [], []
            for a in anns[im["id"]]:
                name = cats[a["category_id"]]
                x, y, w, h = a["bbox"]
                if name not in CLASSMAP or w <= 1 or h <= 1:
                    dropped.append(name); continue
                boxes.append((CLASSMAP[name], (x + w / 2) / W, (y + h / 2) / H, w / W, h / H))
            o = orig_name(im["file_name"])
            cand = dict(zip=z, member=f"{sp}/{im['file_name']}", boxes=boxes, dropped=dropped,
                        W=W, H=H)
            if o in items:
                keep = max(items[o], cand, key=lambda c: len(c["boxes"]))
                log.append(f"duplicate {o}: kept version from '{keep['zip']}' ({len(keep['boxes'])} boxes)")
                items[o] = keep
            else:
                items[o] = cand
            if dropped:
                log.append(f"{o}: dropped box(es) with class {dropped}")

# ---------- 2. group near-identical shots, then split ----------
def key(o):
    m = re.match(r"(\d{8})_(\d{2})(\d{2})(\d{2})", o)
    if m:
        return ("own", int(m[2]) * 3600 + int(m[3]) * 60 + int(m[4]))
    m = re.match(r"IMG_(\d+)", o)
    if m:
        return ("img", int(m[1]))
    return ("other_" + o.split(" at ")[0], 0)

GAP = {"own": 5, "img": 2}   # seconds between photos / IMG number gap that starts a new burst
groups, cur, last = [], None, None
for o in sorted(items, key=lambda o: (key(o)[0], key(o)[1], o)):
    k, v = key(o)
    if cur is None or k != last[0] or v - last[1] > GAP.get(k, 10**9) or len(cur) >= 12:
        cur = []; groups.append(cur)
    cur.append(o); last = (k, v)

rng = random.Random(SEED)
rng.shuffle(groups)
target, nval, split = VAL_FRAC * len(items), 0, {}
for g in groups:
    s = "val" if nval + len(g) <= target + 3 and nval < target else "train"
    nval += len(g) if s == "val" else 0
    for o in g:
        split[o] = s

# ---------- 3. write images (resized) + YOLO labels ----------
done = 0
zips = {}
for o in sorted(items):
    it, s = items[o], split[o]
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", o)
    ip = os.path.join(OUT, "images", s, stem + ".jpg")
    lp = os.path.join(OUT, "labels", s, stem + ".txt")
    os.makedirs(os.path.dirname(ip), exist_ok=True); os.makedirs(os.path.dirname(lp), exist_ok=True)
    if not os.path.exists(lp) or not os.path.exists(ip):
      with open(lp, "w") as fh:
        fh.writelines(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in it["boxes"])
    if not os.path.exists(ip):
        if time.time() - t0 > 38:
            print("PARTIAL - run again"); sys.exit(0)
        Z = zips.setdefault(it["zip"], zipfile.ZipFile(os.path.join(SRC, it["zip"])))
        img = cv2.imdecode(np.frombuffer(Z.read(it["member"]), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        if (w, h) != (it["W"], it["H"]):
            log.append(f"SIZE MISMATCH {o}: file {w}x{h} vs json {it['W']}x{it['H']}")
        sc = min(1.0, MAX_SIDE / max(h, w))
        if sc < 1:
            img = cv2.resize(img, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(ip, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    done += 1

# ---------- 4. report ----------
cnt = {s: collections.Counter() for s in ("train", "val")}
nimg = collections.Counter(split.values())
empty = collections.Counter()
for o, it in items.items():
    for b in it["boxes"]:
        cnt[split[o]][b[0]] += 1
    if not it["boxes"]:
        empty[split[o]] += 1
with open(os.path.join(OUT, "build_log.txt"), "w") as fh:
    fh.write("\n".join(log) + "\n")
    for s in ("train", "val"):
        fh.write(f"{s}: {nimg[s]} images, Helmet {cnt[s][0]}, No-Helmet {cnt[s][1]}, no boxes {empty[s]}\n")
    fh.write(f"groups: {len(groups)}\n")
print(open(os.path.join(OUT, "build_log.txt")).read())
print("DONE", done)
