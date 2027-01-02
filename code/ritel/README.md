# Bagian 2 — Peramalan Penjualan Ritel

**Penanggung jawab:** Ilma Julianti (`101032330052`)  
**Branch kerja:** `codex/ritel` (fork `imaaa2805/ML-UAS` menuju `ReLyf47/ML-UAS:main`)

Modul ini mengimplementasikan pipeline regresi peramalan penjualan empat pekan sekaligus untuk 1.000 produk di 32 cabang (128.000 prediksi dari satu titik waktu) sesuai aturan integrasi kelompok (`code/README.md`) dan panduan pengajar (`RAW/Ritel_Mahasiswa/TUGAS.md`).

## Dataset dan Lokasi

- **Path lokal dataset:** `RAW/Ritel_Mahasiswa/` (diekstrak dari `Ritel_Mahasiswa.zip`, diabaikan oleh Git melalui `.gitignore`).
- **Berkas yang dipakai:** `train.csv` (4.736.000 baris, 148 pekan: 3 Jan 2022–28 Okt 2024), `validation.csv` (128.000 baris, 4 pekan: 4–25 Nov 2024), `test.csv` (128.000 baris, 4 pekan: 2–23 Des 2024), `sample_submission.csv` (128.000 ID), dan `stok.csv` (32.000 baris — hanya dibaca secara terpisah pada simulasi tantangan opsional restock setelah prediksi final dikunci).
- Tidak ada dataset eksternal maupun data simulasi tambahan.

## Lingkungan, Paket, Seed, Hardware, dan Runtime

Modul ini memakai **100% dependensi dari `code/requirements.txt`** tanpa paket tambahan:

| Komponen | Nilai / Versi |
| --- | --- |
| Python | CPython 3.12.13 |
| Dependensi utama | `pyarrow==27.0.0`, `numpy==2.6.0`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `lightgbm==4.7.0`, `reportlab==5.2.0`, `pypdf==7.4.2`, `pillow==13.0.0` |
| Seed utama | `2027` (`deterministic=True`, `force_col_wise=True`, `num_threads=4`) |
| Hardware uji | `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (16 thread CPU, 4 utas LightGBM), Windows |
| Total runtime (`run.py`) | `439,56` detik (~7,3 menit) untuk seluruh 5 eksperimen, analisis kesalahan, refit 152 pekan, penulisan & pemeriksaan CSV, dan simulasi restock |
| Peak RSS | `5.203,3 MiB` (~5,1 GiB — dapat dijalankan pada laptop RAM 8 GB) |

## Ringkasan Eksperimen (Validasi 4–25 November 2024, 128.000 Baris)

Metrik utama ditetapkan sebelum perbandingan: **WAPE** (`100 × sum(|aktual - prediksi|) / sum(aktual)`).

| Model | Fitur | Baris Latih | WAPE (%) | MAE | RMSE | Bias | Fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 4 Pekan | 1 | 128.000 | 38,04% | 18,14 | 41,57 | -5,81 | 0,00 |
| Ridge Regression (`log1p` target) | 47 | 3.072.000 | 25,51% | 12,16 | 25,35 | -3,45 | 50,14 |
| **LightGBM Poisson** | **48** | **3.072.000** | **25,29%** | **12,06** | **24,96** | **-1,57** | **106,32** |
| LightGBM Tweedie (`p=1,25`) | 48 | 3.072.000 | 25,33% | 12,08 | 25,05 | -1,56 | 88,62 |
| LightGBM Poisson (Tanpa Promo) | 35 | 3.072.000 | 34,06% | 16,24 | 36,49 | -1,52 | 77,78 |

- **Model terpilih:** `LightGBM Poisson` (unggul pada WAPE, MAE, dan RMSE secara konsisten; turun **12,74 poin persentase** terhadap Baseline).
- **Dampak ablasi fitur promosi:** penghapusan 13 fitur promosi & turunannya menaikkan WAPE sebesar **+8,76 poin persentase** (`25,29%` → `34,06%`).
- **Refit final:** seluruh 152 pekan (25 blok 4-pekan = 3.200.000 baris sampai 1 Desember 2024; `97,6` detik) → menghasilkan `prediksi_regresi.csv` (128.000 baris, total `6.559.164,72` unit, rentang `1,07`–`1.792,75` unit) yang lulus `code/check.py ritel`.

## Cara Menjalankan Ulang (Dari Akar Repository)

```bash
# 1. Uji otomatis anti-leakage (blok training & validasi November), metrik, dan ablasi
python code/ritel/test_ritel.py

# 2. Jalankan seluruh pipeline (audit, 5 eksperimen, analisis kesalahan, refit 152 pekan, CSV final, restock)
python code/ritel/run.py

# 3. Verifikasi berkas prediksi_regresi.csv dari disk terhadap sample_submission.csv
python code/check.py ritel

# 4. Bangun laporan PDF bagian 2 (code/ritel/bagian.pdf — tidak di-commit ke Git)
python code/ritel/report.py
```

Notebook `code/ritel/ritel.ipynb` menjalankan rangkaian perintah yang sama persis dari kernel bersih.

## Referensi yang Digunakan

1. Paket tugas pengajar `RAW/Ritel_Mahasiswa/TUGAS.md` dan `RAW/Ritel_Mahasiswa/mulai.ipynb`.
2. Struktur integrasi, tata letak laporan, dan validasi CSV kelompok: `code/README.md`, `code/check.py`, `code/layout.py`, `code/run.py`, dan `code/fraud/report.py`.
3. Dokumentasi resmi pustaka yang digunakan: LightGBM (`lightgbm==4.7.0`, Poisson & Tweedie regression), scikit-learn (`scikit-learn==1.10.0`, Ridge & preprocessing), Apache Arrow / PyArrow (`pyarrow==27.0.0`), NumPy (`numpy==2.6.0`), dan ReportLab (`reportlab==5.2.0`).
