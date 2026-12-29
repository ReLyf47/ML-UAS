# Panduan reproduksi UAS Machine Learning

[Ringkasan proyek](../.github/README.md) · [Paket Python](requirements.txt) · [Kode pemeriksaan CSV](check.py) · [Kontribusi](../kontribusi.md)

Gunakan perintah di bawah dari **akar repository**. Ketiga bagian memakai Python 3.12, metode klasik dan seed utama `2027`. Modul yang sudah tersedia di `main` dapat dijalankan tanpa mengunduh model terlatih.

## Data lokal

Ambil ZIP tugas dari Google Drive yang dibagikan pengajar di lembar UAS. Ekstrak ke folder `RAW/` di akar repo. Gunakan nama folder asli dan pastikan tidak ada satu tingkat folder tambahan. Siapkan hanya paket yang diperlukan jika bekerja pada satu bagian.

| Paket dari pengajar | Folder tujuan | Berkas yang harus langsung terlihat |
| --- | --- | --- |
| `Fraud_Mahasiswa.zip` | `RAW/Fraud_Mahasiswa/` | `fitur.csv`, `train/`, `validation/`, `test/` |
| `Ritel_Mahasiswa.zip` | `RAW/Ritel_Mahasiswa/` | `train.csv`, `validation.csv`, `test.csv`, `stok.csv` |
| `Segmentasi_Mahasiswa.zip` | `RAW/Segmentasi_Mahasiswa/` | `customers.parquet`, `transactions/`, `browsing_history/`, `customer_reviews.parquet` |

Pertahankan semua berkas pendamping, termasuk `sample_submission.csv` dari setiap paket. Untuk ritel, gunakan `train.csv` asli dari ZIP. Git mengabaikan folder `RAW/`. Jangan menambahkan dataset ke Git atau Git LFS.

Git LFS digunakan untuk PDF dan CSV hasil. Setelah clone, jalankan perintah berikut untuk mengambil berkas hasil yang sudah tersedia.

```bash
git lfs install --local
git lfs pull
```

## Reproduksi dengan satu perintah

Siapkan Linux, Git LFS, `uv`, Python 3.12, dan runtime OpenMP (`libgomp`). Pastikan data setiap modul yang aktif sudah diunduh.

```bash
uv run --isolated --python 3.12 --with-requirements code/requirements.txt python code/run.py
```

[Runner kelompok](run.py) memproses bagian secara berurutan sehingga memori dapat dilepas antartugas. Untuk setiap bagian yang memiliki `run.py`, runner melatih model, memeriksa CSV, membuat PDF bagian, lalu menyatukan semua bagian yang tersedia menjadi [laporan.pdf](../laporan.pdf). Pesan *bagian belum tersedia* berarti modul terkait belum diintegrasikan. Perintah ini menulis ulang keluaran.

| Komponen | Versi atau konfigurasi saat uji |
| --- | --- |
| Sistem dan komputasi | Linux, AMD Ryzen 7 4800H, CPU |
| Python dan data | CPython 3.12.13, NumPy 2.6.0, PyArrow 27.0.0 |
| Pemodelan | scikit-learn 1.10.0, LightGBM 4.7.0 |
| PDF | ReportLab 5.2.0, pypdf 7.4.2 |

Versi semua dependensi dikunci di [requirements.txt](requirements.txt). Untuk menjalankan perintah `python` berikut satu per satu, buat lingkungan lokal sekali.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r code/requirements.txt
```

## Eksperimen fraud

[Notebook](fraud/fraud.ipynb) · [Pipeline](fraud/run.py) · [Hasil lengkap](fraud/hasil.json)

Definisi fitur dan aturan evaluasi tersedia di `fitur.csv` dan `TUGAS.md` dalam paket fraud.

| Periode | Hari | Berkas Parquet | Baris | Penggunaan |
| --- | ---: | --- | ---: | --- |
| Latih | 1–160 | `train/part-001` sampai `016` | 4.000.000 | Transformasi, pemilihan fitur dan pelatihan |
| Validasi | 161–180 | `validation/part-017` dan `018` | 500.000 | Pemilihan model dan analisis kesalahan |
| Uji | 181–200 | `test/part-019` dan `020` | 500.000 | Prediksi akhir tanpa label |

1. **Baca per hari.** Setiap batch memuat 25.000 pembayaran. Kode memeriksa urutan hari dan detik, label serta 16 sinyal telemetri. Riwayat dari pengajar berhenti sebelum transaksi saat ini. ID tidak menjadi prediktor.
2. **Ambil sampel latih.** Semua 40.445 fraud dipertahankan. Setiap transaksi sah memiliki peluang 5% untuk disertakan melalui `default_rng(2027)`. Kelima kandidat memakai 237.846 baris yang sama. Validasi dan uji tetap utuh.
3. **Bandingkan model.** Regresi logistik dibandingkan dengan empat konfigurasi LightGBM. Versi Ringkas mengambil 80 fitur berdasarkan total gain model Luas di data latih. BLAS memakai satu utas dan LightGBM empat utas dalam mode deterministik.
4. **Koreksi probabilitas.** Jika skor pada sampel adalah `q`, probabilitas terkoreksi ialah `0.05 × q / (1 − q + 0.05 × q)`. Koreksi mengembalikan odds setelah pengurangan jumlah transaksi sah.
5. **Susun antrean.** Urutkan skor menurun setiap hari, lalu `event_id` menaik saat seri. Pilih 250 transaksi. Precision gabungan adalah jumlah fraud terpilih dibagi 5.000. Jika dua model seri, pilih average precision tertinggi pada seluruh validasi. Model terpilih langsung memprediksi hari uji tanpa refit.

Dua kali pelatihan di mesin pengujian menghasilkan skor dan CSV identik. Run terisolasi memerlukan 100,47 detik dengan RSS puncak 944,8 MiB. Waktu dan memori dapat berbeda antarperangkat.

| Keperluan | Perintah |
| --- | --- |
| Uji logika sebelum training | `python code/fraud/test_fraud.py` |
| Latih ulang fraud dan buat CSV | `python code/fraud/run.py` |
| Periksa CSV fraud dari disk | `python code/check.py fraud` |
| Susun ulang PDF dari hasil yang sudah ada | `python code/run.py --laporan` |
| Periksa seluruh CSV setelah integrasi | `python code/check.py` |

Notebook awal dosen `Mulai_Fraud.ipynb` menjadi acuan pembacaan batch, evaluasi serta format ekspor. Notebook kelompok menggunakan pipeline yang sama dengan perintah terminal. Pilih kernel Python dengan dependensi di atas dan jalankan sel dari awal.

## Menambahkan ritel atau segmentasi

| Bagian | Panduan data | Folder kode | CSV di akar | Validasi |
| --- | --- | --- | --- | --- |
| Ilma · Ritel | `TUGAS.md` | `code/ritel/` | `prediksi_regresi.csv` | `python code/check.py ritel` |
| Pricilia · Segmentasi | `TUGAS.md` · `KAMUS.md` | `code/segmentasi/` | `cluster.csv` | `python code/check.py segmentasi` |

1. Sinkronkan fork dengan `main` kelompok sebelum mulai. Buat branch `codex/ritel` atau `codex/segmentasi`.
2. Di folder bagianmu, sediakan `run.py` untuk melatih model dan menulis CSV serta `hasil.json`. Sediakan `report.py` untuk membuat `bagian.pdf` dari ringkasan. Gunakan [tata letak bersama](layout.py) dan [contoh laporan fraud](fraud/report.py).
3. Bila hanya satu paket data yang diunduh, jalankan modul tugasmu langsung. Contoh untuk ritel adalah `python code/ritel/run.py`, `python code/check.py ritel` dan `python code/ritel/report.py`.
4. Sertakan notebook, pengujian, dokumentasi, penggunaan AI dan bukti kontribusi. Commit hanya folder bagianmu dan CSV akhir. Periksa `git diff --cached --stat` serta `git lfs ls-files`. PDF bagian dihasilkan ulang dan tidak perlu di-commit.
5. Buka PR dari fork ke `ReLyf47/ML-UAS:main`. Setelah tinjauan dan merge, sinkronkan fork dan lengkapi [catatan kontribusi](../kontribusi.md).

## Sebelum pengumpulan

- [ ] Ketiga modul berhasil dijalankan di lingkungan bersih dan `python code/check.py` lulus untuk semua CSV.
- [ ] Laporan gabungan memuat ketiga tugas, identitas, perbandingan model dan keterbatasan evaluasi.
- [ ] Semua anggota sudah memeriksa kontribusi, PR dan akses pengajar ke berkas LFS.
- [ ] Periksa `git ls-files -- RAW/` sebelum melakukan push. Keluarannya harus kosong.
