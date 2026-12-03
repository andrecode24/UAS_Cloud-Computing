# Computer Vision: dari Pengolahan Citra hingga Training YOLO

Paket kode pendamping tutorial. Isinya skrip siap jalan per tahap: dasar OpenCV, klasifikasi CNN,
inference YOLO, persiapan dataset, training, evaluasi dengan gerbang lulus/tidak lulus, export,
dan aplikasi web Streamlit (upload gambar + kamera realtime).

Model yang dipakai: **YOLO26** dari paket `ultralytics` (contoh bobot `yolo26n.pt`, `yolo26s.pt`).
Jika Anda lebih suka versi sebelumnya, ganti nama bobot menjadi `yolo11n.pt` dan seterusnya;
kodenya tetap sama.

## Struktur folder

```text
cv-yolo-tutorial/
  README.md
  requirements.txt              # dependensi seluruh skrip
  colab_sel.md                  # sel-sel siap salin untuk training di Google Colab
  utils.py                      # fungsi bantu (muat gambar, simpan grid hasil)
  00_cek_instalasi.py           # Tahap 0: cek library dan GPU
  01_dasar_citra.py             # Tahap 1: piksel, color space, crop, resize, menggambar
  02_operasi_citra.py           # Tahap 2: threshold, histogram, filter, tepi, HSV
  03_morfologi_kontur_fitur.py  # Tahap 3: morfologi, kontur, template, ORB, Haar, webcam
  04_klasifikasi_cnn.py         # Tahap 4: klasifikasi CNN (transfer learning ResNet18)
  05_yolo_inference.py          # Tahap 5: YOLO untuk gambar/folder/video/webcam/tracking
  06_dataset/
    ekstrak_frame.py            # ambil frame dari video
    bagi_dataset.py             # bagi train/val/test (mode acak | berurutan | kelompok)
    periksa_dataset.py          # validasi label + sebaran kelas
    data.yaml.contoh            # templat data.yaml
  07_training/
    train.py                    # training baseline & percobaan perbaikan (argumen CLI)
    tune.py                     # hyperparameter tuning otomatis
    ringkas_percobaan.py        # tabel perbandingan semua percobaan
  08_evaluasi/
    evaluasi_gate.py            # evaluasi test + keputusan LULUS -> menghasilkan model final .pt
    uji_lapangan.py             # uji pada gambar baru
    uji_kecepatan.py            # ms per gambar / FPS
    export_model.py             # export ONNX / TensorRT / TFLite / OpenVINO
  app_streamlit/
    app.py                      # aplikasi web
    requirements.txt
```

## 1. Instalasi

Butuh Python 3.10 atau lebih baru.

```bash
python -m venv cv-env
# Windows : cv-env\Scripts\activate
# Linux/macOS : source cv-env/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python 00_cek_instalasi.py
```

Untuk GPU NVIDIA, pasang PyTorch terlebih dahulu sesuai perintah di https://pytorch.org/get-started/locally/
lalu jalankan `pip install -r requirements.txt`. Tanpa GPU, tahap 1-3 dan inference tetap berjalan;
**training YOLO sebaiknya di Google Colab** (lihat `colab_sel.md`).

## 2. Tahap 1-3: pengolahan citra (OpenCV)

Skrip menyimpan hasil ke folder `hasil/` (tanpa jendela, jadi aman di server). Tanpa argumen, skrip
membuat gambar contoh otomatis; berikan foto Anda sebagai argumen untuk hasil yang lebih menarik.

```bash
python 01_dasar_citra.py foto.jpg
python 02_operasi_citra.py foto.jpg
python 03_morfologi_kontur_fitur.py foto.jpg            # tambah --webcam untuk demo kamera
```

Setelah menjalankan, buka kode dan ubah parameternya (ambang threshold, ukuran kernel, rentang HSV),
lalu jalankan lagi. Itu cara belajar tercepat. Latihan ada di tutorial.

## 3. Tahap 4: klasifikasi dengan CNN

Susun data per folder kelas (`data_klasifikasi/train/<kelas>/`, `data_klasifikasi/val/<kelas>/`), lalu:

```bash
python 04_klasifikasi_cnn.py --data data_klasifikasi --epochs 10 --out resnet18_kelas.pt
python 04_klasifikasi_cnn.py --prediksi uji.jpg --out resnet18_kelas.pt
```

Akurasi train jauh di atas validasi berarti overfitting; keduanya rendah berarti underfitting.

## 4. Tahap 5: YOLO dengan model bawaan (COCO)

```bash
python 05_yolo_inference.py --sumber foto.jpg
python 05_yolo_inference.py --sumber video.mp4 --track
python 05_yolo_inference.py --sumber 0                      # webcam
python 05_yolo_inference.py --sumber jalan.jpg --kelas 0 2  # hanya orang dan mobil
```

Bobot diunduh otomatis saat pertama dipakai (butuh internet).

## 5. Alur tugas akhir: dari gambar baru sampai file `.pt` siap pakai

Ikuti urutan berikut. Rincian lengkap ada di bagian "Tugas akhir" pada tutorial.

1. **Tentukan kriteria lulus sebelum training** (mis. mAP50-95 test minimal 0,60; recall minimal 0,80;
   tidak ada kelas di bawah 0,40). Angka di skrip hanyalah contoh; sesuaikan dengan kebutuhan Anda.
2. **Kumpulkan gambar** dari kondisi pemakaian nyata (150-300 per kelas untuk awal), sertakan 5-10%
   gambar latar tanpa objek, dan **sisihkan 30-50 gambar uji lapangan** yang tidak dilabeli.
3. **Anotasi** dengan Roboflow, CVAT, atau Label Studio. Kotak rapat, semua objek dilabeli, aturan
   konsisten. Ekspor format **YOLO**.
4. **Susun dataset**:
   ```bash
   # opsional, bila bahan dari video
   python 06_dataset/ekstrak_frame.py --video rekaman.mp4 --setiap 15 --keluar mentah

   python 06_dataset/bagi_dataset.py --img anotasi/images --lbl anotasi/labels --tujuan dataset --mode kelompok
   cp 06_dataset/data.yaml.contoh dataset/data.yaml     # lalu edit path dan names
   python 06_dataset/periksa_dataset.py --root dataset
   ```
   Lanjut hanya jika pemeriksaan menyatakan lolos. Untuk frame dari video, pakai `--mode kelompok`
   (nama file `namavideo_00012.jpg`) atau `--mode berurutan` agar tidak terjadi kebocoran data.
5. **Training baseline** (di Colab, lihat `colab_sel.md`):
   ```bash
   python 07_training/train.py --data dataset/data.yaml --name baseline_s_640
   ```
6. **Diagnosis**: buka `results.png`, `confusion_matrix_normalized.png`, `BoxF1_curve.png`,
   dan `val_batch0_pred.jpg` vs `val_batch0_labels.jpg` di folder run.
7. **Iterasi perbaikan** (3-5 putaran, **satu perubahan per putaran**), lalu bandingkan:
   ```bash
   python 07_training/train.py --data dataset/data.yaml --name s_960 --imgsz 960 --batch 8
   python 07_training/train.py --data dataset/data.yaml --name s_aug --hsv-v 0.6 --degrees 10 --mixup 0.1
   python 07_training/ringkas_percobaan.py --runs runs/detect
   ```
   Prioritas: perbaiki label, tambah data kasus gagal, naikkan `imgsz`, atur augmentasi, ganti ukuran
   model, baru strategi training/tuning. Perbaikan data hampir selalu paling berdampak.
8. **Evaluasi final dan gerbang lulus** (jalankan **sekali** pada model terbaik):
   ```bash
   python 08_evaluasi/evaluasi_gate.py --run runs/detect/s_960 --data dataset/data.yaml --imgsz 960 \
       --nama detektor_v1 --precision 0.80 --recall 0.80 --map50 0.85 --map50-95 0.60
   ```
   Bila **LULUS**, `model_final/detektor_v1.pt` dan `detektor_v1.json` dibuat. Bila **BELUM LULUS**,
   skrip menampilkan metrik yang kurang; kembali ke langkah 6-7 dan jangan menyetel berdasarkan set test.
9. **Uji lapangan** pada gambar baru, lalu hitung manual benar / terlewat / salah deteksi:
   ```bash
   python 08_evaluasi/uji_lapangan.py --model model_final/detektor_v1.pt --sumber uji_lapangan --imgsz 960
   python 08_evaluasi/uji_kecepatan.py --model model_final/detektor_v1.pt --sumber dataset/images/test --imgsz 960
   ```
10. **Simpan dan (opsional) export**:
    ```bash
    python 08_evaluasi/export_model.py --model model_final/detektor_v1.pt --format onnx --imgsz 960
    ```
    Ulangi evaluasi pada model hasil export. Simpan salinan `detektor_v1.pt`, `.json`, `data.yaml`,
    dan versi `ultralytics` di dua tempat.
11. **Pakai di aplikasi** (bagian berikut).

## 6. Aplikasi web Streamlit

```bash
cd app_streamlit
pip install -r requirements.txt
cp ../model_final/detektor_v1.pt .       # model Anda; atau pakai yolo26n.pt bawaan
streamlit run app.py
```

Buka http://localhost:8501, isi **Path model** (`detektor_v1.pt`), lalu pakai tab:

- **Upload gambar**: bisa banyak file, ada tabel deteksi dan tombol unduh hasil.
- **Foto kamera**: ambil satu foto dari kamera browser.
- **Kamera realtime**: klik START dan izinkan kamera.

Catatan penting:

- Browser hanya mengizinkan kamera di `localhost` atau situs **HTTPS**.
- Mode realtime di CPU: pakai model kecil (n atau s) dan `imgsz` 320-480.
- Saat di-hosting atau di jaringan kantor, WebRTC kadang butuh server **TURN** selain STUN. Gejalanya
  video tidak muncul dan status tetap "connecting".
- Streamlit Community Cloud hanya CPU; mode upload dan foto lebih aman di sana.

## 7. Troubleshooting cepat

| Masalah | Solusi |
| --- | --- |
| `cv2.imread` mengembalikan `None` | Cek path; hindari karakter non-ASCII pada nama file |
| `CUDA out of memory` | Turunkan `--batch` (atau `-1`), turunkan `--imgsz`, pakai model lebih kecil |
| mAP 0 atau `No labels found` | Cek struktur `images/` dan `labels/`, `path:` di `data.yaml`, urutan `names`; jalankan `periksa_dataset.py` |
| Banyak false positive | Tambah gambar latar, naikkan confidence ke puncak kurva F1 |
| Sesi Colab putus | Simpan `--project` ke Drive, lanjutkan dengan `train.py --resume .../last.pt` |
| `cv2.imshow` error di server | Pakai `opencv-python-headless`; skrip tahap 1-3 sudah menyimpan ke file |

## 8. Catatan

- Nama argumen dan nilai bawaan Ultralytics dapat berubah antar versi. Rujuk dokumentasi untuk versi
  yang terpasang: https://docs.ultralytics.com/ (Train mode: https://docs.ultralytics.com/modes/train/).
- Angka pedoman (jumlah gambar per kelas, ambang kelulusan) adalah titik awal, bukan aturan baku.
- **Lisensi**: Ultralytics dirilis dengan lisensi AGPL-3.0 dan opsi lisensi Enterprise. Periksa
  ketentuannya sebelum memakai model atau aplikasi ini secara komersial atau mempublikasikannya.
