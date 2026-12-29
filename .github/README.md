# UAS Machine Learning

**[Laporan PDF](../laporan.pdf) · [Panduan reproduksi](../code/README.md) · [Kontribusi kelompok](../kontribusi.md) · [Fork untuk anggota](https://github.com/ReLyf47/ML-UAS/fork)**

Tiga keputusan bisnis diuji dengan data sintetis dari pengajar. Tim pemeriksa harus memilih 250 pembayaran per hari, tim ritel harus memesan barang untuk empat pekan sekaligus, dan tim pemasaran harus memilih tindakan bagi 500.000 pelanggan.

| Bagian | Penanggung jawab | Hasil yang dikumpulkan | Status |
| --- | --- | --- | --- |
| 01 · Deteksi fraud | Alif Akbar Arraiyan | [500.000 probabilitas](../prediksi_klasifikasi.csv) | [Terverifikasi](../code/fraud/hasil.json) |
| 02 · Peramalan ritel | Ilma Julianti | `prediksi_regresi.csv` · 128.000 baris | Menunggu integrasi |
| 03 · Segmentasi pelanggan | Pricilia Apriana | `cluster.csv` · 500.000 baris | Menunggu integrasi |

## 01 · Pembayaran mana yang perlu ditinjau?

**1.568 fraud terdeteksi dalam 5.000 pemeriksaan.** LightGBM dengan 80 fitur menghasilkan precision **31,36%** dan recall **27,79%** pada 20 hari validasi. Dari 5.643 kasus fraud, 4.075 terlewat. Sebanyak 3.432 pembayaran sah ikut diperiksa.

| Kandidat | Fitur | Fraud terdeteksi | Precision@250 | Recall@250 | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regresi logistik | 74 | 1.495 | 29,90% | 26,49% | 0,1893 |
| LightGBM · Dasar | 83 | 1.548 | 30,96% | 27,43% | 0,2045 |
| LightGBM · Akun | 147 | 1.562 | 31,24% | 27,68% | **0,2063** |
| LightGBM · Luas | 187 | 1.558 | 31,16% | 27,61% | 0,2055 |
| **LightGBM · Ringkas** | **80** | **1.568** | **31,36%** | **27,79%** | 0,2050 |

Mengapa memilih Ringkas? Model Akun unggul dalam *average precision* (AP) di seluruh ambang. Pada kuota 250 per hari, Ringkas menemukan enam kasus tambahan. Selisih kecil ini belum menjamin keunggulan pada hari uji.

[Notebook](../code/fraud/fraud.ipynb) · [Kode pelatihan](../code/fraud/run.py) · [Hasil harian](../code/fraud/hasil.json) · [PR #1](https://github.com/ReLyf47/ML-UAS/pull/1)

## Mulai dari sini

**Membaca hasil.** Buka laporan PDF di atas. Halaman 2 membandingkan model, halaman 3 merinci antrean harian, dan halaman 4 membahas dua transaksi di peringkat 250 dan 251. Label uji dipegang pengajar.

**Menjalankan ulang.** Gunakan Linux, Python 3.12, `uv`, Git LFS dan OpenMP. Ekstrak ZIP dari pengajar ke [folder data lokal](../code/README.md#data-lokal), lalu jalankan perintah berikut dari akar repo.

```bash
uv run --isolated --python 3.12 --with-requirements code/requirements.txt python code/run.py
```

Perintah ini melatih modul yang sudah tersedia, memeriksa CSV terhadap template, lalu membuat ulang PDF. Berkas hasil yang ada akan diperbarui.

**Mengerjakan satu bagian.** Buat fork dari `main`, siapkan data tugasmu di `RAW/` dan ikuti [panduan integrasi](../code/README.md#menambahkan-ritel-atau-segmentasi). Buka PR dari fork anggota ke `ReLyf47/ML-UAS:main` setelah hasil bagianmu lolos pemeriksaan.

---

**Tenggat kelompok** · Sabtu, 9 Januari 2027 pukul 23.59 WIB
