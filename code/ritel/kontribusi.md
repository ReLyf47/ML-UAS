# Kontribusi Bagian 2 — Peramalan Ritel

- **Nama:** Ilma Julianti
- **NIM:** 101032330052
- **Bagian:** Tugas 2 — Regresi Peramalan Penjualan Ritel
- **Branch / Fork:** `codex/ritel` pada fork `imaaa2805/ML-UAS` (menuju `ReLyf47/ML-UAS:main`)

## Pekerjaan yang Benar-Benar Diselesaikan

1. **Audit data penuh** pada `train.csv` (4.736.000 baris, 148 pekan), `validation.csv` (128.000 baris, 4 pekan), dan `test.csv` (128.000 baris, 4 pekan): verifikasi skema, nol missing values, nol duplikat kunci, kelengkapan 32.000 pasangan cabang-produk per pekan, kontinuitas 156 hari Senin, serta analisis pergeseran distribusi train vs validasi.
2. **Rekayasa fitur & pencegahan data leakage** (`code/ritel/run.py`): panel 2D hemat memori `(156, 32000)`, pemanasan 52 pekan + 24 blok 4-pekan non-overlapping (`3.072.000` baris tanpa sampling, seed `2027`), 48 fitur penuh (35 fitur dasar + 13 fitur promosi & turunannya) dengan batas waktu ketat `< forecasting origin`.
3. **Pengujian otomatis anti-leakage & metrik** (`code/ritel/test_ritel.py`): 5 unit test termasuk mutasi nol, `NaN`, dan nilai ekstrem pada seluruh `unit` blok target untuk blok training (`origin=100`) dan blok validasi November (`origin=148`) guna memastikan matriks fitur tetap identik bit-per-bit.
4. **Eksperimen, studi ablasi, dan analisis kesalahan**: pelatihan dan evaluasi lokal pada 5 kandidat (`Baseline 4 Pekan`, `Ridge Regression`, `LightGBM Poisson`, `LightGBM Tweedie`, dan `LightGBM Poisson (Tanpa Promo)`), analisis kesalahan per segmen (*slow sellers*, produk lain, promo, nonpromo), horizon H1–H4, 6 kategori, serta bedah 1 kasus galat absolut terbesar (`C12 / P42140`, 25 Nov 2024).
5. **Refit final & prediksi akhir**: pelatihan ulang `LightGBM Poisson` pada seluruh 152 pekan (25 blok = `3.200.000` baris hingga 1 Desember 2024) dan ekspor `prediksi_regresi.csv` (128.000 baris untuk 2–23 Desember 2024) yang lolos `python code/check.py ritel`.
6. **Tantangan opsional restock**: simulasi terpisah membaca `stok.csv` setelah prediksi final dikunci, membandingkan kebijakan tanpa *safety stock* vs *Newsvendor Q80* (`+24,11%`) dengan pembulatan kelipatan karton penuh dan biaya sisa Rp1.000/unit vs kekurangan Rp4.000/unit.
7. **Laporan PDF, notebook, dan dokumentasi**: `code/ritel/report.py` (menghasilkan `code/ritel/bagian.pdf`, 4 halaman A4 sesuai `code/layout.py`, diperiksa visual seluruh halamannya), `code/ritel/ritel.ipynb`, `code/ritel/hasil.json`, dan `code/ritel/README.md`.

## Penggunaan AI

- **AI yang digunakan:** Antigravity (model Google Gemini) melalui lingkungan kerja lokal.
- **Peran AI:** Membantu menelaah kontrak repository dan `TUGAS.md`, menulis skrip pipeline (`code/ritel/run.py`), pengujian anti-leakage (`code/ritel/test_ritel.py`), generator laporan PDF (`code/ritel/report.py`), notebook (`code/ritel/ritel.ipynb`), dokumentasi (`README.md`, `kontribusi.md`), menjalankan seluruh eksperimen secara lokal pada dataset asli, serta memeriksa hasil render PDF dan validasi CSV.
- **Kejujuran data & skor:** Seluruh angka metrik, waktu pelatihan, penggunaan memori, analisis kesalahan, dan simulasi restock dalam `hasil.json`, laporan PDF, dan dokumentasi berasal langsung dari eksekusi Python nyata pada `RAW/Ritel_Mahasiswa/`, bukan perkiraan atau karangan AI.

## Cara Memverifikasi Hasil

1. Jalankan `python code/ritel/test_ritel.py` — memastikan seluruh 5 uji anti-leakage, ablasi, dan metrik lulus (`OK`).
2. Jalankan `python code/ritel/run.py` — mereproduksi `code/ritel/hasil.json` dan `prediksi_regresi.csv` dari data mentah secara deterministik (seed `2027`).
3. Jalankan `python code/check.py ritel` — memastikan `prediksi_regresi.csv` memuat tepat 128.000 ID sesuai `sample_submission.csv`, header `id,unit`, UTF-8, tanpa `NaN`/negatif/duplikat.
4. Jalankan `python code/ritel/report.py` — menghasilkan ulang `code/ritel/bagian.pdf` (4 halaman A4) dari `code/ritel/hasil.json` dan memeriksa setiap halaman secara visual.
5. Periksa `git status` dan `git ls-files -- RAW/` — memastikan `RAW/`, `.venv/`, `bagian.pdf`, dan `laporan.pdf` tidak ikut di-commit, serta `prediksi_regresi.csv` tercatat di Git LFS.
