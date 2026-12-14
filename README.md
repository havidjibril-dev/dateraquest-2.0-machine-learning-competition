# DATERAQUEST 2.0 Machine Learning Competition: Klasifikasi Citra Tanaman Kebun Raya ITERA

**Solusi Babak Penyisihan MLC DATERAQUEST 2.0 | Tim AKUN FOKUS SKRIPSI | Top 19% Private Leaderboard**

[![DATERAQUEST 2.0](https://img.shields.io/badge/DATERAQUEST-2.0-1b5e20)](https://www.kaggle.com/competitions/dateraquest-2-0-machine-learning-competition)
[![Machine Learning Competition](https://img.shields.io/badge/Machine%20Learning-Competition-00695c)](https://www.kaggle.com/competitions/dateraquest-2-0-machine-learning-competition)
[![Babak Penyisihan](https://img.shields.io/badge/Babak-Penyisihan-6a1b9a)](#hasil-babak-penyisihan)
[![Top 19% Private Leaderboard](https://img.shields.io/badge/Private%20Leaderboard-Top%2019%25-2e7d32)](#hasil-babak-penyisihan)
[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20beff?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/dateraquest-2-0-machine-learning-competition)
[![PyTorch](https://img.shields.io/badge/PyTorch-timm-ee4c2c?logo=pytorch&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

> [!IMPORTANT]
> Repo ini adalah solusi **babak penyisihan DATERAQUEST 2.0 Machine Learning Competition (MLC)**. Pada babak ini tim **AKUN FOKUS SKRIPSI (No. Tim DQ2600042)** menempati posisi **Top 19% pada Private Leaderboard** Kaggle.

Repo ini memuat notebook dan dokumentasi solusi kami untuk Machine Learning Competition DATERAQUEST 2.0, lomba klasifikasi citra di Kaggle yang diselenggarakan di Institut Teknologi Sumatera (ITERA). Tugasnya adalah mengklasifikasikan foto tanaman Kebun Raya ITERA ke dalam 30 spesies, dinilai dengan Macro F1-Score. Semua model dilatih dari nol sesuai aturan lomba, dan kekuatan utama solusi ini ada pada adaptasi domain ke foto uji lewat self-training iteratif.

*English summary is available [below](#english-summary).*

## Daftar isi

- [Hasil babak penyisihan](#hasil-babak-penyisihan)
- [Tim](#tim)
- [Tentang lomba](#tentang-lomba)
- [Ringkasan solusi](#ringkasan-solusi)
- [Temuan dari data](#temuan-dari-data)
- [Isi repo](#isi-repo)
- [Cara menjalankan](#cara-menjalankan)
- [English summary](#english-summary)
- [Lisensi dan sitasi](#lisensi-dan-sitasi)

## Hasil babak penyisihan

| | |
|---|---|
| Lomba | DATERAQUEST 2.0 Machine Learning Competition (MLC DATERAQUEST 2.0) |
| Penyelenggara | DATERAQUEST 2.0, Institut Teknologi Sumatera (ITERA) |
| Babak | Penyisihan, daring di Kaggle Competition |
| Periode | November 2026 |
| Tim | AKUN FOKUS SKRIPSI (No. Tim DQ2600042) |
| **Hasil** | **Top 19% Private Leaderboard** |

Peringkat akhir babak penyisihan memakai private leaderboard Kaggle, dan di sana tim kami berada di Top 19%.

## Tim

| Nama | Peran |
|---|---|
| Havid Jibril Pamenan | Ketua tim ([GitHub](https://github.com/havidjibril-dev), [LinkedIn](https://www.linkedin.com/in/havidjibril), [Kaggle](https://www.kaggle.com/havidjibril), [ORCID](https://orcid.org/0009-0004-3033-8368)) |
| Lu'lu'atul Khalifiyah | Anggota tim |

## Tentang lomba

**Tugas.** Klasifikasi citra tanaman Kebun Raya ITERA ke dalam 30 spesies. Setiap foto latih punya satu label spesies, dan prediksi untuk foto uji dikirim sebagai label kelas.

**Data.** 3.014 citra latih berlabel dan 2.010 citra uji, dengan berkas `train.csv`, `sample_submission.csv`, dan `class_mapping.csv` (nama spesies tiap label).

**Metrik.** Macro F1-Score, rata-rata F1 dari 30 kelas dengan bobot sama. Kelas minoritas sama pentingnya dengan kelas mayoritas.

**Tiga tantangan utama.** Pertama, semua model dilatih dari nol. Kedua, 3.014 citra latih untuk 30 kelas menuntut augmentasi yang dirancang cermat. Ketiga, foto uji diambil dalam kondisi kamera yang berbeda dari foto latih (domain shift).

**Aturan penting.** Model dilatih dari nol, data yang dipakai adalah data panitia, target citra uji dihasilkan model, pipeline ditulis manual, dan random seed dikunci. Solusi kami memenuhi semua ketentuan tersebut.

## Ringkasan solusi

```mermaid
flowchart TD
    A["3.014 citra latih + 2.010 citra uji"] --> B["Preprocessing<br/>EXIF, resize sisi pendek 384 px, center crop<br/>cache tensor uint8 di memori GPU"]
    B --> C["Augmentasi per batch di GPU<br/>affine, warna, white balance, gamma,<br/>blur, noise, MixUp/CutMix"]
    C --> D["Tahap 1: supervised dari nol<br/>ResNet-50D, SE-ResNeXt-26D, ResNet-26D<br/>x 5 fold, progressive resizing 224 ke 320 px"]
    D --> E["Inferensi Tahap 1<br/>ensemble 15 model + TTA + AdaBN<br/>+ prior balancing = anchor"]
    E --> F["Tahap 2: self-training pada citra uji<br/>FixMatch + Mean Teacher<br/>+ Distribution Alignment + ensemble anchor"]
    F --> G["Tahap 3: self-training iteratif<br/>anchor dari ensemble Tahap 2"]
    G --> H["Ensemble + TTA + prior balancing<br/>submission"]
```

### 1. Preprocessing dan pipeline GPU

Setiap citra diputar sesuai EXIF, diubah ke RGB, sisi pendeknya di-resize ke 384 px dengan rasio aspek terjaga, lalu dipotong tengah menjadi 384 x 384. Semua citra latih dan uji ditumpuk menjadi satu tensor `uint8` (sekitar 2 GB) dan disalin sekali ke memori setiap GPU. Seluruh augmentasi kemudian dihitung per batch langsung di GPU, sehingga training berjalan beberapa kali lebih cepat dan waktu yang dihemat dipakai untuk model yang lebih besar serta resolusi 320 px. Mean dan std normalisasi dihitung dari data latih kompetisi.

### 2. Augmentasi untuk kondisi kamera

Augmentasi dirancang meniru perbedaan kamera antara foto latih dan foto uji: RandomResizedCrop, rotasi, dan flip digabung dalam satu matriks affine; kecerahan, kontras, saturasi, dan hue yang dijaga sempit karena warna bunga adalah ciri spesies; white balance dan gamma; grayscale; downscale lalu upscale; Gaussian blur; noise sensor; random erasing; serta MixUp dan CutMix dengan label smoothing. Ada tiga jenis view: strong untuk training dan student, weak untuk teacher, dan eval untuk validasi dan inferensi.

### 3. Tahap 1: training supervised dari nol

Tiga arsitektur dari `timm`, semuanya `pretrained=False`, dilatih pada StratifiedKFold 5 fold, sehingga ada 15 model. Notebook membuktikan bahwa bobot awalnya acak dengan membandingkan dua model ber-seed berbeda.

| Arsitektur | Parameter | Peran dalam ensemble |
|---|---|---|
| ResNet-50D | sekitar 24 juta | kapasitas terbesar, memanfaatkan resolusi 320 px |
| SE-ResNeXt-26D 32x4d | sekitar 15 juta | konvolusi grup dan Squeeze-and-Excitation, menambah keragaman fitur |
| ResNet-26D | sekitar 14 juta | dangkal, cepat, dan stabil dilatih dari nol |

Resepnya: balanced sampling sebanding 1/√(jumlah kelas) demi Macro F1, progressive resizing (65% epoch awal di 224 px, 35% akhir di 320 px), AdamW dengan cosine LR dan warm-up, AMP, EMA bobot, dropout 0,3, dan stochastic depth 0,15. Checkpoint EMA terbaik dipilih berdasarkan Macro F1 validasi pada resolusi 320 px.

### 4. Inferensi dan anchor Tahap 1

Prediksi uji adalah ensemble 15 model dengan TTA 4 view (dua skala dan flip horizontal). AdaBN menghitung ulang statistik BatchNorm dari citra uji agar cocok dengan kondisi foto uji. Prior balancing kemudian menyesuaikan bobot kelas secara iteratif sampai rata-rata probabilitas prediksi sama dengan proporsi kelas data latih. Hasilnya menjadi anchor untuk Tahap 2.

### 5. Tahap 2 dan 3: self-training iteratif pada citra uji

Ini komponen yang memberi kenaikan performa terbesar. Di setiap langkah, batch berlabel dan batch citra uji masuk dalam satu forward pass, sehingga BatchNorm teradaptasi ke campuran domain latih dan uji. Untuk citra uji:

1. Teacher (EMA dari student) memprediksi view weak.
2. Distribution Alignment menyeimbangkan sebaran tebakan teacher agar mengikuti proporsi kelas.
3. Ensemble anchor memadukan prediksi teacher dengan konsensus 15 model tahap sebelumnya: `p = (1 - β) · p_teacher + β · p_ensemble`, dengan β = 0,5. Anchor ini juga membuat setiap arsitektur belajar dari arsitektur lain.
4. Citra dengan keyakinan di atas 0,80 dipakai sebagai target, dan student harus memprediksinya dari view strong.

Tahap 3 mengulang proses dengan anchor dari ensemble Tahap 2, memakai learning rate lebih kecil dan epoch lebih sedikit. Varian submisi final di konfigurasi adalah ensemble Tahap 3 dengan TTA dan prior balancing (`s3_bal`).

### 6. Reproduksibilitas dan manajemen waktu

Setiap job (arsitektur x fold x tahap) memiliki generator acak sendiri untuk NumPy, PyTorch CPU, dan PyTorch GPU dengan seed tetap, dan cuDNN diatur deterministik. Penjadwal job membagi kerja ke dua GPU, lalu pengatur waktu menyesuaikan jumlah epoch dan jadwal cosine setiap job agar seluruh notebook selesai dalam satu sesi Kaggle (sekitar 11,4 jam di GPU T4 x2).

## Temuan dari data

Beberapa karakteristik data dari EDA tim yang membentuk desain pipeline di atas:

1. **Foto uji jauh lebih buram.** Median ketajaman (variansi Laplacian) citra latih sekitar 1.315, sedangkan citra uji sekitar 244, kira-kira lima kali lebih rendah. Inilah alasan augmentasi blur, downscale, dan noise.
2. **Sekitar 10,5% foto uji berwarna grayscale**, sementara seluruh foto latih berwarna. Augmentasi grayscale dan AdaBN membantu model menghadapi pergeseran ini.
3. **Foto uji memuat variasi kondisi lain**: warna bergeser, citra terbalik, blok hitam, flare, serta foto yang berfokus pada kanopi, batang, atau dedaunan umum. Ragam kondisi ini membuat adaptasi domain lewat self-training menjadi kunci.
4. **Data latih bersih.** Semua citra terbaca utuh, setiap citra latih unik dengan label yang konsisten, dan median sisi panjang citra latih dan uji sama-sama 1.080 px.
5. **Ketidakseimbangan kelas moderat.** Rasio kelas terbanyak terhadap tersedikit sekitar 3,6. Karena Macro F1 memberi bobot sama ke setiap spesies, pipeline memakai balanced sampling dan prior balancing.

## Isi repo

```
dateraquest-2.0-machine-learning-competition/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md                          cara menaruh data kompetisi
└── notebooks/
    └── DQ2600042_AKUNFOKUSSKRIPSI.ipynb   notebook solusi yang dikumpulkan ke panitia
```

Data kompetisi adalah milik panitia dan bisa diunduh dari [halaman Kaggle kompetisi](https://www.kaggle.com/competitions/dateraquest-2-0-machine-learning-competition/data) setelah bergabung dengan kompetisi.

## Cara menjalankan

### Di Kaggle

1. Buka `notebooks/DQ2600042_AKUNFOKUSSKRIPSI.ipynb` di Kaggle (File, Import Notebook).
2. Tambahkan data kompetisi lewat Add Input (DATERAQUEST 2.0 Machine Learning Competition).
3. Pilih accelerator **GPU T4 x2**. Notebook otomatis memakai semua GPU yang tersedia.
4. Jalankan **Save Version** (Save & Run All) supaya sesi berjalan penuh di latar belakang. Notebook selesai dalam sekitar 11,4 jam, menyimpan bobot setiap model (`model_*.pt`), probabilitas uji (`probs_*.npy`), varian submisi di folder `submissions/`, dan `submission.csv`.

Untuk uji cepat, ubah `debug = True` di `CFG` pada sel pertama. Mode ini menjalankan versi ringkas pipeline (bisa di CPU) untuk memastikan semua sel berjalan lancar.

### Di komputer sendiri

```bash
git clone https://github.com/havidjibril-dev/dateraquest-2.0-machine-learning-competition.git
cd dateraquest-2.0-machine-learning-competition
pip install -r requirements.txt
```

Letakkan data kompetisi di folder `data/` sesuai petunjuk di [data/README.md](data/README.md). Notebook mencari `train.csv` secara otomatis di bawah folder kerja. Pipeline ini dirancang untuk GPU NVIDIA dengan memori besar, karena seluruh citra disimpan di memori GPU.

## English summary

This repository contains the **preliminary round** solution of team **AKUN FOKUS SKRIPSI** (team ID DQ2600042) for the **DATERAQUEST 2.0 Machine Learning Competition (MLC)**, a Kaggle image classification competition held at Institut Teknologi Sumatera (ITERA). **Our team finished in the Top 19% of the private leaderboard.**

The task is to classify photos of plants from Kebun Raya ITERA into 30 species, evaluated with Macro F1-Score. Pretrained weights are not allowed, so every model is trained from scratch, and the test photos come from a different camera domain (blurrier, partly grayscale, shifted colours).

Our pipeline keeps the whole dataset as a uint8 tensor in GPU memory and runs all augmentations per batch on the GPU, training on two T4 GPUs in parallel. Stage 1 trains ResNet-50D, SE-ResNeXt-26D and ResNet-26D from scratch with 5-fold CV, camera-style augmentation, MixUp/CutMix, progressive resizing and EMA. Test predictions use a 15-model ensemble with TTA, AdaBN and prior balancing, which becomes an "anchor". Stages 2 and 3 run iterative self-training on the unlabeled test images (FixMatch with a mean teacher, distribution alignment and an ensemble anchor that blends the teacher with the previous stage's consensus), which gave the largest gain in our experiments. The final submission is the Stage 3 ensemble with TTA and prior balancing.

## Lisensi dan sitasi

Kode dirilis dengan [Lisensi MIT](LICENSE). Data kompetisi adalah milik panitia DATERAQUEST 2.0.

Kalau repo ini membantu pekerjaanmu, kamu bisa mengutipnya lewat tombol "Cite this repository" di GitHub (berkas [CITATION.cff](CITATION.cff)).

---

**Kata kunci:** DATERAQUEST 2.0, Dateraquest 2.0, MLC DATERAQUEST 2.0, DATERAQUEST 2.0 Machine Learning Competition, ITERA, Institut Teknologi Sumatera, Kebun Raya ITERA, babak penyisihan, Kaggle, klasifikasi citra tanaman, plant species classification, image classification, training from scratch, domain adaptation, self-training, FixMatch, AdaBN, PyTorch, timm, ResNet, SE-ResNeXt.
