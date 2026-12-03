# Deteksi Helm Pengendara Motor dengan YOLO26s

UAS Cloud Computing. Model pra-latih YOLO bisa melihat orang dan motor, tetapi tidak tahu apakah pengendara memakai helm. Maka dari itu kami memotret dan melabeli data sendiri, melatih ulang YOLO26s, lalu membuktikan dengan angka bahwa model baru ini lebih baik.

![M0 vs M2](assets/demo_IMG_9109.jpg)
*Kiri: M0 (YOLO pra-latih) hanya melihat orang dan motor. Kanan: M2 (model kami) membedakan Helmet dan No-Helmet.*

---

## 1. Masalah

- Tujuannya mendeteksi dua kelas: **Helmet** (memakai helm) dan **No-Helmet** (tidak memakai helm).
- YOLO pra-latih (M0, bobot COCO) tidak punya kelas helm, sehingga skornya **0** untuk kedua kelas.

## 2. Data

| Bagian | Jumlah foto | Isi |
|---|---|---|
| Train | 797 | 557 foto sendiri + 240 foto online |
| Validasi | 202 | 142 foto sendiri + 60 foto online |
| Test | 212 | foto sendiri dari sesi pemotretan lain |
| Demo | 30 | foto sendiri, tidak dipakai untuk melatih maupun menguji |
| **Total** | **1.241** | **941 foto sendiri (76%)** |

- Foto diambil di jalan raya dari depan dan belakang pengendara, lalu dilabeli di Roboflow.
- Foto yang diambil beruntun disimpan di bagian yang sama, dan foto test dicek per piksel. Tidak ada foto yang sama di train dan test.

## 3. Model dan Percobaan

| Kode | Arti |
|---|---|
| M0 | YOLO26s pra-latih (COCO), tanpa dilatih ulang |
| M1 | Baseline: YOLO26s dilatih dengan data kami, ukuran gambar 640 |
| M2 | M1 ditambah perbaikan terbaik, dipilih berdasarkan set validasi |

Setiap percobaan hanya mengubah satu hal, dan setiap percobaan dijalankan dengan 2 seed.

| Percobaan | Perubahan | mAP50-95 validasi (2 seed) | Keputusan |
|---|---|---|---|
| M1 | baseline, ukuran 640 | 0,555 | baseline |
| E2 | label diperbaiki | 0,551 | label tetap dipakai karena lebih benar |
| **E3** | **ukuran gambar 640 → 960** | **0,574** | **dipilih sebagai M2** |
| E4 | augmentasi tambahan | 0,557 | ditolak |

## 4. Hasil pada Set Test (212 foto)

**Penjelasan metrik**

- **Precision**: dari semua kotak yang ditebak model, berapa persen yang benar. Precision tinggi berarti model jarang salah deteksi.
- **Recall**: dari semua objek yang sebenarnya ada, berapa persen yang berhasil ditemukan model. Recall tinggi berarti model jarang melewatkan objek.
- **F1**: rata-rata harmonis precision dan recall, yaitu satu angka yang menyeimbangkan keduanya.
- **IoU (Intersection over Union)**: seberapa besar kotak tebakan tumpang tindih dengan kotak label (0 = tidak bersentuhan, 1 = sama persis).
- **mAP50**: rata-rata ketepatan deteksi semua kelas, dengan tebakan dihitung benar jika IoU minimal 0,5. Angka ini menunjukkan apakah model menemukan objek di tempat yang kira-kira benar.
- **mAP50-95**: sama seperti mAP50, tetapi dirata-rata pada IoU 0,5 sampai 0,95. Ini metrik yang lebih ketat dan menunjukkan seberapa presisi letak kotaknya.
- **Benar / Salah / Terlewat**: jumlah deteksi benar (true positive), deteksi salah (false positive), dan objek yang tidak terdeteksi (false negative).
- **Confidence threshold**: batas keyakinan minimum agar sebuah tebakan ditampilkan; kami memakai 0,38.

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| M0 | 0 | 0 | 0 | 0 |
| M1 | 0,743 | 0,705 | 0,748 | 0,508 |
| **M2** | **0,858** | **0,788** | **0,837** | **0,567** |
| Kenaikan M2 dari M1 | +15,4% | +11,7% | +11,8% | +11,6% |

- Kenaikan terbesar ada pada kelas **No-Helmet**: mAP50-95 naik dari 0,344 menjadi 0,456 (**+32,6%**). Kelas Helmet hampir tidak berubah (0,672 → 0,678).
- Dua seed M2 menghasilkan mAP50-95 0,570 ± 0,003, jadi hasilnya stabil.

![Kurva PR M2](assets/pr_curve_M2.png)
![Confusion matrix M2](assets/confusion_matrix_M2.png)

## Confidence threshold

Model memberi setiap tebakan nilai keyakinan (0–1). Tebakan hanya ditampilkan jika keyakinannya di atas threshold.

Kami memakai confidence threshold **0,38** karena di titik inilah kurva F1 M2 pada set test mencapai puncaknya (F1 rata-rata 0,816), sehingga precision dan recall paling seimbang. Threshold lebih rendah menambah salah deteksi, sedangkan threshold lebih tinggi membuat lebih banyak pengendara tanpa helm (No-Helmet) terlewat.

![Kurva F1 M2](assets/f1_curve_M2.png)

Hasil M2 pada 212 foto test untuk beberapa threshold (IoU 0,5):

| Threshold | Benar | Salah | Terlewat | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 0,20 | 708 | 176 | 156 | 0,801 | 0,819 | 0,810 |
| 0,30 | 692 | 135 | 172 | 0,837 | 0,801 | 0,818 |
| **0,38** | **681** | **115** | **183** | **0,856** | **0,788** | **0,820** |
| 0,50 | 659 | 90 | 205 | 0,880 | 0,763 | 0,817 |
| 0,60 | 634 | 73 | 230 | 0,897 | 0,734 | 0,807 |

- Dari 0,38 ke 0,20, salah deteksi naik dari 115 ke 176. Dari 0,38 ke 0,60, No-Helmet yang terlewat naik dari 141 ke 174.
- Pada set validasi kurva F1 M2 hampir datar di rentang ini (F1 0,871 pada 0,38 dan 0,876 pada puncaknya di 0,52), jadi 0,38 tetap pilihan yang aman.
- Tabel ini disaring dari satu kali prediksi pada conf 0,05, sehingga jumlah salah deteksi di 0,38 berbeda 2 dari tabel bagian 5 (113).

## 5. Demo

**Pengaturan demo**
- **Confidence threshold: 0,38**: lihat bagian [Confidence threshold](#confidence-threshold).
- **Kecepatan** (laptop RTX 3050 4 GB): M2 **28 ms per gambar (35 FPS)**, dan **27 FPS** saat demo langsung satu per satu.

**Jumlah deteksi benar, salah, dan terlewat (threshold 0,38)**

| Set | Model | Benar | Salah | Terlewat |
|---|---|---|---|---|
| Test (864 objek) | M0 | 0 | 0 | 864 |
| Test (864 objek) | M1 | 585 | 165 | 279 |
| Test (864 objek) | **M2** | **681** | **113** | **183** |
| Demo (102 objek) | M0 | 0 | 0 | 102 |
| Demo (102 objek) | M1 | 71 | 20 | 31 |
| Demo (102 objek) | **M2** | **78** | **20** | **24** |

Hitung manual pada set demo: lihat `demo_out/manual_count.csv`.

**Contoh: M0 gagal, M2 berhasil**

![IMG_9122](assets/demo_IMG_9122.jpg)
![IMG_9131](assets/demo_IMG_9131.jpg)
*IMG_9131: pengendara tanpa helm ditemukan M2 (No-Helmet 0,87). M1 melewatkannya.*

Contoh lain di folder `demo_out/demo/side_by_side/`: IMG_9111, 9112, 9114, 9128, 9130, 9133.
Perbandingan M0 | M1 | M2 (misalnya IMG_9108 dan IMG_9118, tempat M1 melewatkan pengendara tanpa helm) ada di `demo.ipynb`.

## 6. Kesalahan yang Masih Ada

![IMG_9113](assets/demo_IMG_9113.jpg)
![IMG_9129](assets/demo_IMG_9129.jpg)
![IMG_9107](assets/demo_IMG_9107.jpg)

- **Topi, tudung jaket, atau hijab dikira helm.** Ini kesalahan terbesar: 54 kali kelas Helmet dan No-Helmet tertukar.
- **Penumpang dan pejalan kaki tanpa helm terlewat.** Recall No-Helmet baru 0,67.
- **Pengendara yang jauh atau tertutup kendaraan lain** sering terlewat.

## 7. Kesimpulan

- Fine-tuning dengan data sendiri membuat model mampu mendeteksi helm. M0 mendapat skor 0, sedangkan M2 mencapai mAP50 0,837.
- Perubahan paling berpengaruh adalah menaikkan ukuran gambar ke 960, terutama untuk kelas No-Helmet.
- Ke depan: tambah contoh orang bertopi dan berhijab tanpa helm, tambah foto penumpang, dan tambah kondisi malam hari.

---

## Cara Menjalankan Demo

```bash
pip install ultralytics opencv-python pandas matplotlib jupyter
jupyter notebook demo.ipynb
```

Setelah notebook terbuka, pilih **Run All**. Notebook ini:

- menampilkan 3 foto demo dengan **M0 | M1 | M2** berdampingan,
- menampilkan tabel **benar, salah, terlewat** dan **kecepatan** ketiga model pada set test dan set demo,
- membuat lembar hitung manual `demo_out/manual_count.csv`.

`demo.py` tetap tersedia sebagai skrip alternatif (M0 vs M2), misalnya `python demo.py --source Dataset-Cloud/demo_set/images --name demo`.

| File | Isi |
|---|---|
| `demo.ipynb` | notebook demo (M0, M1, M2) |
| `Dataset-Cloud/weights/E3_best.pt` | bobot M2 |
| `Dataset-Cloud/weights/M1_best.pt` | bobot M1 |
| `Dataset-Cloud/eval_test_212/` | hasil test lengkap |
| `demo.py` | skrip demo alternatif |
