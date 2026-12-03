# Sel Google Colab untuk training

Buka https://colab.research.google.com, lalu Runtime -> Change runtime type -> **T4 GPU**.
Salin tiap blok ke sel terpisah.

## Sel 1 - Pasang library dan cek GPU
```python
!pip install -q ultralytics
import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

## Sel 2 - Ambil dataset dari Drive (ekstrak ke disk lokal Colab agar cepat)
```python
from google.colab import drive
drive.mount("/content/drive")
!unzip -q /content/drive/MyDrive/dataset.zip -d /content/
```
Pastikan `path:` di `/content/dataset/data.yaml` bernilai `/content/dataset`.

## Sel 3 - Ambil skrip proyek ini
Unggah folder `cv-yolo-tutorial` ke Drive, lalu:
```python
!cp -r /content/drive/MyDrive/cv-yolo-tutorial /content/
%cd /content/cv-yolo-tutorial
```

## Sel 4 - Periksa dataset
```python
!python 06_dataset/periksa_dataset.py --root /content/dataset
```

## Sel 5 - Training baseline (simpan ke Drive agar aman bila sesi putus)
```python
!python 07_training/train.py --data /content/dataset/data.yaml --name baseline_s_640 \
    --project /content/drive/MyDrive/runs --device 0 --cache ram
```

## Sel 6 - Lihat hasil
```python
from IPython.display import Image, display
d = "/content/drive/MyDrive/runs/baseline_s_640"
for f in ["results.png", "confusion_matrix_normalized.png", "BoxF1_curve.png", "val_batch0_pred.jpg"]:
    try: display(Image(f"{d}/{f}", width=800))
    except FileNotFoundError: print("tidak ada:", f)
```

## Sel 7 - Bandingkan semua percobaan
```python
!python 07_training/ringkas_percobaan.py --runs /content/drive/MyDrive/runs
```

## Sel 8 - Evaluasi final + gate (jalankan SEKALI)
```python
!python 08_evaluasi/evaluasi_gate.py --run /content/drive/MyDrive/runs/s_960 \
    --data /content/dataset/data.yaml --imgsz 960 --nama detektor_v1 \
    --keluar /content/drive/MyDrive/model_final
```

## Sel 9 - Unduh model final ke komputer
```python
from google.colab import files
files.download("/content/drive/MyDrive/model_final/detektor_v1.pt")
files.download("/content/drive/MyDrive/model_final/detektor_v1.json")
```

## Melanjutkan training yang terputus
```python
!python 07_training/train.py --resume /content/drive/MyDrive/runs/baseline_s_640/weights/last.pt
```
