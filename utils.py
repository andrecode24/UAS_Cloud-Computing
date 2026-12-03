"""Fungsi bantu yang dipakai bersama oleh skrip tahap 1-3.

- muat_gambar(): membaca gambar; jika tidak ada, membuat gambar contoh otomatis
  sehingga skrip bisa langsung dijalankan tanpa menyiapkan foto.
- simpan_grid(): menyimpan beberapa gambar berdampingan ke folder hasil/
  (tidak butuh layar, jadi aman di server/Colab).
"""
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # tanpa jendela; hasil disimpan sebagai PNG
import matplotlib.pyplot as plt

HASIL = Path("hasil")
HASIL.mkdir(exist_ok=True)


def buat_gambar_contoh(path: str = "contoh.jpg") -> np.ndarray:
    """Buat gambar sintetis berisi bentuk berwarna untuk latihan."""
    rng = np.random.default_rng(0)
    img = np.full((480, 640, 3), 210, np.uint8)
    img = cv2.add(img, rng.integers(0, 20, img.shape, dtype=np.uint8))
    cv2.rectangle(img, (40, 60), (200, 200), (255, 0, 0), -1)      # biru (BGR)
    cv2.rectangle(img, (240, 80), (380, 180), (0, 160, 0), -1)     # hijau
    cv2.circle(img, (520, 130), 60, (0, 0, 220), -1)               # merah
    cv2.circle(img, (120, 340), 55, (0, 200, 220), -1)             # kuning
    cv2.circle(img, (300, 340), 40, (0, 0, 220), -1)               # merah
    pts = np.array([[480, 280], [600, 280], [540, 400]], np.int32)
    cv2.fillPoly(img, [pts], (150, 50, 150))                       # segitiga ungu
    cv2.putText(img, "Contoh CV", (200, 450), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (40, 40, 40), 3)
    cv2.imwrite(path, img)
    return img


def muat_gambar(path: str | None = None) -> np.ndarray:
    """Baca gambar BGR. Jika path kosong/tidak ada, pakai gambar contoh."""
    if path and Path(path).exists():
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"File ada tetapi bukan gambar valid: {path}")
        return img
    if path:
        print(f"[info] '{path}' tidak ditemukan, memakai gambar contoh (contoh.jpg).")
    return buat_gambar_contoh()


def simpan_grid(nama: str, *gambar, judul=None, ukuran=None) -> Path:
    """Simpan gambar BGR/grayscale berdampingan ke hasil/<nama>.png."""
    n = len(gambar)
    ukuran = ukuran or (4 * n, 4)
    plt.figure(figsize=ukuran)
    for i, g in enumerate(gambar):
        plt.subplot(1, n, i + 1)
        if g.ndim == 2:
            plt.imshow(g, cmap="gray")
        else:
            plt.imshow(cv2.cvtColor(g, cv2.COLOR_BGR2RGB))
        if judul:
            plt.title(judul[i], fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    out = HASIL / f"{nama}.png"
    plt.savefig(out, dpi=110)
    plt.close()
    print(f"[simpan] {out}")
    return out
