# PPE-Detection-Helm-dan-Rompi-Keselamatan-

Sistem Monitoring Keselamatan Kerja (K3) berbasis Kecerdasan Buatan (AI) untuk mendeteksi penggunaan Alat Pelindung Diri (APD) berupa **Helm Proyek** dan **Rompi Keselamatan (Safety Vest)** secara otomatis menggunakan model **YOLOv9** dan antarmuka **Streamlit Dashboard**.

---

## 🌟 Fitur Utama
*   **Deteksi APD Real-time**: Mendeteksi helm proyek, rompi keselamatan, dan mengidentifikasi pekerja yang patuh maupun melanggar aturan keselamatan K3.
*   **Audio-Visual Alert**: Memicu peringatan suara alarm (beeping warning) dan banner bahaya otomatis apabila terdeteksi pelanggaran K3.
*   **Tiga Mode Input Fleksibel**:
    1.  **🖼️ Deteksi Gambar**: Unggah foto pekerja (.jpg, .png, .jpeg), analisis deteksi, dan unduh hasil gambar teranotasi.
    2.  **🎥 Deteksi Video**: Unggah file video (.mp4, .avi) untuk deteksi per-frame yang dinamis disertai progress bar.
    3.  **📷 Kamera Live (Webcam)**: Ambil snapshot pekerja secara instan menggunakan kamera perangkat.
*   **KPI Metrics & Visualisasi**: Dashboard interaktif yang menampilkan statistik jumlah pekerja aktif, helm terdeteksi, safety vest terdeteksi, serta total pelanggaran APD.
*   **Detail Breakdown Table**: Menampilkan detail setiap objek terdeteksi beserta confidence score dan status kepatuhannya dalam format tabel terstruktur.

---

## 🛠️ Arsitektur & Teknologi
*   **Detektor Objek**: YOLOv9 (weights: `best.pt`)
*   **Antarmuka Pengguna**: Streamlit
*   **Pengolah Citra**: OpenCV, Pillow (PIL), NumPy
*   **Bahasa Pemrograman**: Python

---

## 📂 Struktur Direktori Proyek
```
deteksi ppe/
│
├── data/
│   └── runs/
│       └── detect/
│           └── train/
│               └── weights/
│                   └── best.pt          # Bobot terbaik hasil training model YOLOv9
│
├── app.py                               # Skrip utama aplikasi Streamlit
├── requirements.txt                     # Daftar dependencies Python
├── README.md                            # Dokumentasi utama proyek
└── Hanif_Final_CNN.ipynb                # Notebook training model
```

---

## 🚀 Panduan Instalasi & Menjalankan Aplikasi

### 1. Prasyarat (Prerequisites)
Pastikan Anda sudah menginstal **Python (versi 3.8 ke atas)** di komputer Anda.

### 2. Instalasi Dependencies
Buka terminal/PowerShell di direktori proyek ini, kemudian jalankan perintah berikut untuk menginstal semua library yang diperlukan:
```bash
pip install -r requirements.txt
```

### 3. Jalankan Dashboard Streamlit
Untuk memulai aplikasi dashboard, eksekusi perintah berikut di terminal/PowerShell:
```bash
python -m streamlit run app.py
```
Setelah server berjalan, aplikasi akan terbuka secara otomatis di browser Anda di alamat:
👉 **[http://localhost:8501](http://localhost:8501)**

---

## 🎨 Keterangan Warna Bounding Box Hasil Deteksi
Aplikasi menggunakan pengelompokan warna visual untuk mempermudah pemantauan:
*   🟢 **Hijau (Helmet)**: Helm proyek terdeteksi (Kepatuhan).
*   🔴 **Merah (No Helmet)**: Pekerja terdeteksi tidak memakai helm (Pelanggaran).
*   🔵 **Biru (Safety Vest)**: Rompi keselamatan terdeteksi (Kepatuhan).
*   🟠 **Oranye (No Vest)**: Pekerja terdeteksi tidak memakai rompi keselamatan (Pelanggaran).
*   🟣 **Ungu (Person/Worker)**: Personil/pekerja terdeteksi secara umum.
