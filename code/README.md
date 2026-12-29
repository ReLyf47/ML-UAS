# UAS Machine Learning

| Bagian | Penanggung jawab | Data lokal | Hasil di akar |
| --- | --- | --- | --- |
| 1. Deteksi fraud | Alif Akbar Arraiyan | `RAW/Fraud_Mahasiswa/` | `prediksi_klasifikasi.csv` |
| 2. Peramalan ritel | Ilma Julianti | `RAW/Ritel_Mahasiswa/` | `prediksi_regresi.csv` |
| 3. Segmentasi pelanggan | Pricilia Apriana | `RAW/Segmentasi_Mahasiswa/` | `cluster.csv` |

## Memulai dari fork

1. Buat fork dari branch `main` di [repo kelompok](https://github.com/ReLyf47/ML-UAS/fork). Clone fork ke komputer sendiri. Jalankan `git lfs install --local` di dalam clone.
2. Buat branch untuk bagianmu, misalnya `git switch -c codex/ritel` atau `git switch -c codex/segmentasi`. Ekstrak hanya data bagianmu ke lokasi pada tabel.
3. Gunakan seed 2027. Simpan skrip, notebook, `hasil.json`, dokumentasi dan catatan kontribusi di `code/ritel/` atau `code/segmentasi/`. Masing-masing direktori memerlukan `run.py` untuk eksperimen dan `report.py` untuk mencetak tabel serta analisis ke `bagian.pdf` menggunakan [layout.py](layout.py).
4. Jalankan modul dari akar repo dengan Python dan paket yang tercantum di bawah. Untuk ritel gunakan `python code/ritel/run.py`, `python code/check.py ritel` dan `python code/ritel/report.py`. Untuk segmentasi ganti `ritel` dengan `segmentasi`.
5. Commit direktori bagianmu dan CSV akhir di akar repo. Periksa `git lfs ls-files`, lalu buka PR dari fork ke `ReLyf47/ML-UAS:main`. Sertakan hasil validasi dan cara mengujinya. Koordinator menggabungkan laporan dan catatan kontribusi.

Kerangka bersama belum berisi model. Perintah reproduksi berikut memerlukan sedikitnya satu modul tugas yang sudah diimplementasikan.

## Reproduksi

Ekstrak setiap ZIP dosen ke direktori di tabel. Jalankan dari akar repo pada Linux dengan Python 3.12, OpenMP (`libgomp`) dan `uv`. Gunakan Git LFS untuk mengambil CSV dan PDF dari clone dengan `git lfs install --local` lalu `git lfs pull`. Data mentah tetap lokal. Perintah berikut menyiapkan lingkungan terisolasi, melatih ulang dari data dosen, memeriksa hasil dan membangun `laporan.pdf`.

```sh
uv run --isolated --python 3.12 --with-requirements code/requirements.txt python code/run.py
```

Versi uji adalah CPython 3.12.13, NumPy 2.6.0, PyArrow 27.0.0, scikit-learn 1.10.0, LightGBM 4.7.0, ReportLab 5.2.0 dan pypdf 7.4.2. Versi lengkap termasuk dependensi tercantum di [requirements.txt](requirements.txt). Pada virtual environment yang sudah dipasangi paket tersebut, perintahnya cukup `python code/run.py`. Skrip menjalankan setiap bagian dalam proses terpisah supaya penggunaan memori tidak menumpuk. Setiap modul `code/<bagian>/run.py` membuat CSV akhir dan ringkasan eksperimen. Modul `report.py` membuat `bagian.pdf` dari ringkasan. PDF bagian bersifat sementara.

Skrip melaporkan lalu melewati modul yang belum tersedia saat pengembangan di fork. Setelah integrasi, pastikan ketiga bagian dijalankan. Periksa **semua** CSV dengan `python code/check.py`. Perintah ini gagal bila salah satu CSV tidak ada. Gunakan `python code/run.py --laporan` hanya untuk menyusun ulang PDF dan mengecek CSV dari hasil yang sudah ada.

## Integrasi kelompok

Jangan memasukkan RAW, virtual environment, model sementara atau bagian PDF ke Git. `.gitattributes` membatasi LFS pada tiga CSV akhir dan PDF gabungan. Untuk pengumpulan, enam entri yang dibaca pengajar ialah `code/`, `kontribusi.md`, `laporan.pdf` dan tiga CSV di akar. Dua dotfile Git mengatur pengecualian data dan LFS.

Setiap anggota bekerja di fork sendiri. Setelah PR ditinjau dan digabungkan, sinkronkan semua fork, satukan catatan kontribusi berdasarkan pekerjaan nyata, lalu periksa tautan PR dan akses pengajar. Jalankan perintah reproduksi lengkap di lingkungan bersih pada hasil gabungan dan periksa isi `main` termasuk file LFS dari clone baru.
