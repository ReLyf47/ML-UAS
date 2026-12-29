# Kontribusi kelompok UAS Machine Learning

Catatan ini membedakan pekerjaan yang sudah masuk ke main dari pembagian tugas yang masih direncanakan. Semua anggota perlu meninjau catatan sebelum pengumpulan.

| Anggota | Bagian dan status | PR yang sudah digabung |
| --- | --- | --- |
| Alif Akbar Arraiyan (101032330121) | Menyiapkan data, lingkungan Python, pemeriksa CSV dan integrasi laporan. Menjalankan eksperimen fraud, analisis kesalahan serta verifikasi prediksi dengan bantuan AI. | [#1 · Deteksi fraud](https://github.com/ReLyf47/ML-UAS/pull/1) |
| Ilma Julianti (101032330052) | Rencana bagian 2, peramalan ritel. Pekerjaan aktual belum dikonfirmasi. | Belum ada |
| Pricilia Apriana (101032300056) | Rencana bagian 3, segmentasi pelanggan. Pekerjaan aktual belum dikonfirmasi. | Belum ada |

PR #1 berasal dari branch `codex/fraud` di repo kelompok dan masuk ke `main` melalui push langsung. GitHub mencatatnya sebagai merged. Tidak ada klaim tinjauan independen atau penggunaan fork untuk bagian ini.

## Bantuan AI dan verifikasi

OpenAI Codex membantu membaca instruksi dosen, menyiapkan pembagian pekerjaan, menulis kode dan notebook deteksi fraud, menjalankan pelatihan lokal, menyiapkan analisis kesalahan, menyusun laporan dan README, mengatur Git LFS, memeriksa CSV serta mengelola integrasi GitHub. Model memakai data sintetis dari pengajar. Angka kinerja berasal dari eksperimen Python, bukan perkiraan AI.

Verifikasi otomatis mencakup batas waktu dan urutan transaksi, cakupan seluruh baris validasi, uji penanganan sinyal kosong dan pemecahan seri, perbandingan hasil antar-run, serta pembacaan ulang CSV untuk mencocokkan ID dan rentang probabilitas. Hasil ini perlu ditinjau oleh anggota kelompok. Masing-masing anggota menambahkan penggunaan AI dan cara memeriksa hasil bagiannya sendiri.

## Tinjauan sebelum pengumpulan

- [ ] Alif Akbar Arraiyan telah meninjau isi dan bukti kontribusi.
- [ ] Ilma Julianti telah meninjau isi dan bukti kontribusi.
- [ ] Pricilia Apriana telah meninjau isi dan bukti kontribusi.
- [ ] Semua PR dari fork telah ditinjau, digabungkan dan ditautkan di tabel. Fork sudah disinkronkan.
- [ ] Uji ulang dari lingkungan bersih berhasil untuk ketiga bagian. Pengajar dapat mengakses main, PR, dan isi berkas LFS.
