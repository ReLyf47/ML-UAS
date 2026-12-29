"""Bangun bagian laporan dari hasil.json tanpa membaca data uji."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from layout import Report, LEFT, WIDTH, SOFT, TEAL, LIGHT, ORANGE, ALT

data = json.loads((HERE / "hasil.json").read_text(encoding="utf-8"))
train, val = (data["audit"][s] for s in ("train", "validation"))
models = data["models"]
best = data["best"]
win = models[best]
n = val["fraud"]
tp = win["tp"]
daily = win["daily"]
r = Report(HERE / "bagian.pdf", 1, "Deteksi fraud")
x = LEFT


def num(a):
    return f"{a:,}".replace(",", ".")


def dec(a, k):
    return f"{a:.{k}f}".replace(".", ",")


def pct(a, k=2):
    return dec(100 * a, k) + "%"


def intro():
    r.page("Pembayaran mana yang perlu ditinjau?",
           "Kapasitas 250 dari 25.000 pembayaran per hari   /   Validasi pada hari 161–180")
    team = (HERE.parent / "anggota.txt").read_text(encoding="utf-8").splitlines()
    for i, name in enumerate(team):
        r.text(x + [0, 181, 349][i], 118, name, 9, True)
    r.rect(x, 134, WIDTH, 66, LIGHT)
    for i, (key, value) in enumerate([("FRAUD TERTANGKAP", f"{num(tp)} / {num(n)}"),
                                       ("PRECISION @ 250", pct(win["precision"])),
                                       ("RECALL @ 250", pct(win["recall"]))]):
        r.text(x + 15 + i * 174, 156, key, 9, True, TEAL)
        r.text(x + 15 + i * 174, 185, value, 21, True)
    y = r.heading(230, "Keputusan di akhir hari")
    y = r.paragraph(y,
        f"Model {best} memberi skor saat transaksi terjadi. Setiap malam, urutkan probabilitas dari "
        "tertinggi ke terendah. Jika sama, dahulukan event_id yang lebih kecil. Ambil 250 per hari. "
        f"Dalam 20 hari, {num(5000 - tp)} pembayaran sah masuk antrean dan {num(n - tp)} fraud terlewat.")
    y = r.paragraph(y + 7,
        "Metrik utama yang ditetapkan sebelum pelatihan adalah precision@250 gabungan. Jumlahkan fraud "
        "terpilih (TP) dari semua hari lalu bagi dengan 20 × 250. Karena jumlah pemeriksaan tetap, "
        "memaksimalkan precision juga memaksimalkan jumlah fraud yang ditemukan. Recall membagi TP "
        "dengan seluruh fraud validasi. Kedua ukuran memberi urutan model yang sama.")
    y = r.heading(y + 18, "Pembagian waktu dan perubahan tingkat fraud")
    rates = [s["fraud"] / s["n"] for s in (train, val)]
    y = r.table(y - 4, ["Periode", "Hari", "Transaksi", "Fraud", "Proporsi", "Pemakaian"],
                [["Latih", "1–160", "4.000.000", num(train["fraud"]), pct(rates[0], 4), "Fit dan seleksi fitur"],
                 ["Validasi", "161–180", "500.000", num(n), pct(rates[1], 4), "Pemilihan model"],
                 ["Uji", "181–200", "500.000", "Dirahasiakan", "-", "Prediksi akhir"]],
                [78, 62, 82, 86, 78, 133], size=9.5)
    y = r.paragraph(y + 17,
        f"Proporsi fraud {'naik' if rates[1] > rates[0] else 'turun'} {dec(abs(rates[1]-rates[0])*100, 4)} "
        "poin persentase. Perbandingan memakai data asli sebelum sampling. Urutan hari dan detik, "
        "jumlah baris, kelengkapan kolom yang dibaca serta label biner diperiksa per batch.")
    y = r.heading(y + 18, "Telemetri yang tidak terekam")
    y = r.paragraph(y,
        "Semua 16 sinyal memiliki kode -1 untuk pembacaan kosong. Tabel menunjukkan persen pembacaan "
        "kosong per sinyal. Nilai nol sah. LightGBM menerima NaN dan mempelajari cabang untuk nilai "
        "kosong. Regresi logistik memakai titik tengah skala (50) dan indikator kosong per sinyal.")
    names = list(train["missing"])
    rows = []
    for j in range(4):
        row = []
        for name in names[j::4]:
            row.extend([name[-2:], pct(train["missing"][name] / train["n"]),
                        pct(val["missing"][name] / val["n"])])
        rows.append(row)
    y = r.table(y + 1, ["No.", "Latih", "Valid."] * 4, rows, [29, 50, 50.75] * 4,
                size=9, height=19)
    y = r.paragraph(y + 19,
        f"Sebagai pembanding, memilih 1% transaksi secara acak setiap hari diperkirakan menemukan "
        f"{dec(n / 100, 1)} fraud selama validasi. Model {best} menemukan {dec(tp / (n / 100), 1)} kali lipat "
        "jumlah itu. Angka tersebut mengukur ketepatan sasaran, bukan kerugian yang berhasil dicegah.")
    assert y < 796, y


def comparison():
    r.page("Apa manfaat riwayat pelanggan?",
           "Lima kandidat dinilai pada 500.000 transaksi yang sama, tanpa sampling validasi.")
    y = r.heading(129, "Fitur yang sudah diketahui saat pembayaran")
    y = r.paragraph(y,
        "Dasar memakai 80 fitur transaksi, profil, merchant, perangkat dan telemetri. Tiga fitur tambahan "
        "membagi nominal dengan acuan akun dan acuan keranjang merchant (penyebut minimal Rp1), "
        "serta menandai kanal yang berbeda dari preferensi. Model tidak memakai ID sebagai prediktor.")
    y = r.paragraph(y + 6,
        "Akun menambah 64 ringkasan akun. Semua 24 statistik dipakai untuk 7 dan 30 hari. Untuk "
        "1, 3, 14 dan 90 hari dipakai frekuensi, nilai, transaksi besar dan perangkat tamu. Luas "
        "menambah 40 ringkasan perangkat dan merchant pada 1, 7, 30 dan 90 hari, termasuk akun baru. "
        "Riwayat bawaan berhenti sebelum transaksi sekarang, melintasi batas berkas tanpa label fraud.")
    y = r.paragraph(y + 6,
        "Ringkas dilatih ulang dengan 80 fitur dengan total gain terbesar dari model Luas di data latih. "
        "Gain menjumlahkan perbaikan fungsi objektif pada pemisahan pohon. Jika seri, urutan kolom Luas "
        f"menentukan pilihan. Sebanyak {models['Luas']['positive_gain']} fitur Luas memiliki gain positif. "
        "Tiga teratas adalah "
        + ", ".join(models["Ringkas"]["features"][:3]) + ".")
    y = r.heading(y + 16, "Perbandingan pada kapasitas 250 per hari")
    rows = []
    for name, m in models.items():
        count = len(m["features"]) + (16 if name == "Logit" else 0)
        rows.append([name, count, num(m["tp"]), pct(m["precision"]), pct(m["recall"]),
                     dec(m["ap"], 4), dec(m["loss"], 5), dec(m["fit_s"], 2), dec(m["peak_mib"], 1)])
    y = r.table(y - 4, ["Model", "Fitur", "TP", "Precision", "Recall", "AP", "Log loss", "Fit (s)", "MiB"],
                rows, [69, 40, 46, 69, 60, 54, 62, 60, 59], list(models).index(best), height=21)
    y = r.paragraph(y + 16,
        f'{data["cpu"]}  /  {data["system"]}  /  Python {data["python"]}. Fit dalam detik. '
        f'RSS puncak kumulatif proses hingga tiap fit dalam MiB. Seluruh proses fraud {dec(data["seconds"], 1)} '
        f'detik, puncak {dec(data["peak_mib"], 1)} MiB. Waktu fit Ringkas di tabel belum termasuk fit Luas untuk seleksi.', 9, color=SOFT)
    y = r.paragraph(y + 9,
        f"Semua model memakai {num(data['sample_n'])} baris yang sama, meliputi semua fraud dan "
        f"sampel acak independen {pct(data['keep'], 0)} transaksi sah (seed {data['seed']}). Ini menghemat RAM. "
        "Untuk probabilitas sampel q dan peluang simpan negatif s, koreksi odds memberi p = s × q / "
        "(1 - q + s × q). Transformasi naik ini mempertahankan peringkat dan belum menjamin kalibrasi.")
    y = r.paragraph(y + 6,
        "Logit memakai fitur Dasar selain kode nominal, log(1+x), 16 indikator kosong, standardisasi "
        "dari sampel latih dan penalti L2 (alpha=1, 300 iterasi maksimum). Empat model lain memakai "
        "LightGBM biner dengan kategori nominal, 160 pohon, 24 daun, laju 0,06, minimal 120 baris "
        "per daun, 63 bin, L2=3, 85% fitur per pohon dan 4 utas.")
    delta = models["Akun"]["tp"] - models["Dasar"]["tp"]
    diff = models["Ringkas"]["tp"] - models["Luas"]["tp"]
    points = f"{delta / 50:+.2f}".replace(".", ",")
    y = r.paragraph(y + 6,
        f"Pada 5.000 pemeriksaan, penambahan riwayat akun mengubah TP sebesar {delta:+d} dibanding Dasar "
        f"({points} poin precision). Ringkas mencatat selisih {diff:+d} TP terhadap Luas. "
        f"{best} terpilih lewat precision tertinggi, dengan AP sebagai pemecah seri.")
    wins = sum(a["top250"] > b["top250"] for a, b in zip(daily, models["Akun"]["daily"]))
    ties = sum(a["top250"] == b["top250"] for a, b in zip(daily, models["Akun"]["daily"]))
    y = r.paragraph(y + 6, f"Dibanding Akun, {best} unggul pada {wins} hari, seri pada {ties} hari dan "
                    f"kalah pada {20-wins-ties} hari. Selisih total {tp-models['Akun']['tp']} kasus selama "
                    "20 hari terlalu kecil untuk memastikan keunggulan yang sama pada periode berikutnya.")
    assert y < 800, y


def queues():
    r.page("Hasil antrean harian", f"Model {best}   /   Setiap hari mendapat kuota sendiri, termasuk saat fraud meningkat.")
    y = r.heading(130, "Fraud terpilih dan terlewat per hari")
    r.rect(x, 145, 9, 9, TEAL)
    r.text(x + 14, 153, "Tertangkap", 9)
    r.rect(x + 85, 145, 9, 9, "#F2AA88")
    r.text(x + 99, 153, "Terlewat", 9)
    r.text(x + WIDTH, 153, "Label di atas batang = seluruh fraud hari itu", 9, color=SOFT, align="right")
    step = WIDTH / len(daily)
    scale = 80 / max(d["fraud"] for d in daily)
    for i, d in enumerate(daily):
        mid = x + (i + .5) * step
        total, hits = d["fraud"] * scale, d["top250"] * scale
        r.rect(mid - 8, 257 - total, 16, total, "#F2AA88")
        r.rect(mid - 8, 257 - hits, 16, hits, TEAL)
        r.text(mid, 252 - total, d["fraud"], 8, True, align="center")
        r.text(mid, 270, d["day"], 8, color=SOFT, align="center")
    rows = [[str(d["day"]), d["top250"], 250 - d["top250"], d["fraud"] - d["top250"],
             pct(d["top250"] / 250, 1), pct(d["top250"] / d["fraud"], 1),
             dec(d["cutoff"], 5)] for d in daily]
    rows.append(["Total", num(tp), num(5000 - tp), num(n - tp), pct(tp / 5000), pct(tp / n), "-"])
    y = r.table(284, ["Hari", "TP", "Sah ditinjau", "Fraud lolos", "Precision", "Recall", "Skor ke-250"],
                rows, [55, 54, 92, 87, 75, 70, 86], 20, height=15.5, size=9)
    y = r.heading(y + 27, "Berapa fraud tambahan jika kuota berubah?")
    less = sum(d["top100"] for d in daily)
    more = sum(d["top500"] for d in daily)
    y = r.paragraph(y,
        f"Bila hanya 100 slot per hari, tim menemukan {num(less)} fraud dan memeriksa "
        f"{num(2000-less)} pembayaran sah. Kapasitas aktual 250 slot menangkap {num(tp-less)} fraud "
        f"tambahan dengan {num(3000-tp+less)} pemeriksaan sah tambahan. Jika dinaikkan menjadi 500 "
        f"slot, dari 5.000 pemeriksaan ekstra hanya {num(more-tp)} yang menemukan fraud "
        f"({pct((more-tp)/5000)}). Ini simulasi sensitivitas memakai peringkat yang sama.")
    expected = sum(d["expected"] for d in daily)
    y = r.paragraph(y + 5, f"Jumlah probabilitas pada 5.000 slot teratas menyiratkan {dec(expected, 1)} kasus, "
                    f"dibanding {num(tp)} yang benar-benar terjadi. Perbedaan rata-rata prediksi dan aktual "
                    f"dalam antrean sebesar {dec(abs(expected-tp)/50, 2)} poin persentase.")
    assert y < 800, y


def errors():
    r.page("Dua transaksi di batas antrean",
           "Pembayaran sah mendapat slot terakhir. Fraud di peringkat berikutnya luput.")
    pair = data["cases"]
    day = pair[0]["day"]
    cutoff = next(d["cutoff"] for d in daily if d["day"] == day)
    r.paragraph(124, f"Hari {day} memiliki pasangan alarm palsu dan fraud terlewat dengan selisih peringkat "
                f"terkecil di sekitar batas harian. Skor peringkat 250 hari itu adalah {dec(cutoff, 6)}.")
    for i, case in enumerate(pair):
        y = 160 + 126 * i
        color = ORANGE if i else TEAL
        r.rect(x, y, WIDTH, 114, ALT)
        r.rect(x, y, 3, 114, color)
        r.text(x + 13, y + 21, ["ALARM PALSU", "FRAUD TERLEWAT"][i], 10, True, color)
        r.text(x + WIDTH - 13, y + 21, f'event_id  {case["event_id"]}', 10, True, SOFT, "right")
        r.text(x + 13, y + 46,
               f'Peringkat {case["rank"]}     /     p = {dec(case["probability"], 6)}     /     Rp{num(case["amount"])}',
               14, True)
        for j, driver in enumerate(case["drivers"]):
            value = driver["value"]
            display = "kosong" if value is None else f"{value:.5g}"
            sign = ["Pendorong", "Penahan"][j]
            r.text(x + 13, y + 70 + 19*j, f'{sign} terkuat     {driver["feature"]} = {display}', 10)
            r.text(x + WIDTH - 13, y + 70 + 19*j, f'{driver["impact"]:+.3f} log-odds'.replace(".", ","), 10, True,
                   color, "right")
    assert all(c["guest"] and not c["location_match"] for c in pair)
    session, signal = (c["drivers"][1] for c in pair)
    assert session["feature"] == "session_seconds" and signal["feature"] == "signal_09"
    y = r.paragraph(426,
        f"Selisih skor hanya {dec(pair[0]['probability']-pair[1]['probability'], 6)}. "
        "Keduanya memakai perangkat tamu di luar wilayah akun. Usia pemasangan perangkat yang "
        f"tercatat nol menaikkan kedua skor. Pada transaksi sah, sesi panjang {session['value']:g} detik menurunkan skor "
        f"terlalu sedikit. Pada fraud, pembacaan signal_09 sebesar {signal['value']:g} ikut menurunkan skor hingga "
        "berada di bawah batas. Kontribusi TreeSHAP mengukur perubahan log-odds dari nilai acuan "
        "model. Pengaruh ini menjelaskan keputusan model dan tidak membuktikan penyebab fraud.")
    y = r.heading(y + 17, "Hal yang luput dari precision@250")
    ap = max(models, key=lambda k: models[k]["ap"])
    loss = min(models, key=lambda k: models[k]["loss"])
    y = r.paragraph(y,
        f"Menukar kedua peringkat ini akan menaikkan precision gabungan 0,02 poin persentase, terlepas "
        f"dari nominal fraud Rp{num(pair[1]['amount'])}. Precision mengabaikan nilai transaksi, urutan "
        "di luar 250 dan selisih antara probabilitas dengan peluang sebenarnya. Nominal belum tentu "
        "sama dengan kerugian yang bisa dicegah.")
    y = r.paragraph(y + 7,
        f"Average precision (AP) merangkum precision berbobot kenaikan recall di seluruh ambang, "
        f"digabung lintas hari. AP tertinggi milik {ap} ({dec(models[ap]['ap'], 4)}), sehingga pilihan "
        f"{'tetap' if ap == best else 'berubah'}. Log loss menghukum probabilitas yang terlalu yakin "
        f"pada label salah. Nilai terendah milik {loss} ({dec(models[loss]['loss'], 5)}). Rata-rata p "
        f"model terpilih {pct(win['mean_p'], 3)} dibanding prevalensi {pct(n/val['n'], 3)}.")
    y = r.heading(y + 15, "Pengiriman dan sumber")
    y = r.paragraph(y,
        "Model terpilih dipertahankan tanpa refit untuk memprediksi 500.000 transaksi hari 181–200. "
        "CSV diperiksa terhadap template untuk keunikan dan cakupan ID serta rentang probabilitas. "
        "Hasil antrean di atas hanya mengukur validasi. Label uji dipegang pengajar.")
    y = r.paragraph(y + 6,
        "Sumber data, definisi dan aturan evaluasi dari paket Fraud_Mahasiswa milik pengajar, "
        "TUGAS.md, fitur.csv dan Mulai_Fraud.ipynb. Implementasi memakai PyArrow, NumPy, "
        "scikit-learn dan LightGBM. Versi dan perintah reproduksi tersedia di code/README.md.", 9, color=SOFT)
    assert y < 800, y


intro()
comparison()
queues()
errors()
r.save()
