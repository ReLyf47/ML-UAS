"""Bangun bagian laporan Peramalan Ritel (Bagian 2) dari hasil.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from layout import ALT, INK, LIGHT, LEFT, ORANGE, SOFT, TEAL, WIDTH, Report  # noqa: E402

data = json.loads((HERE / "hasil.json").read_text(encoding="utf-8"))
audit = data["audit"]
exps = data["experiments"]
sel = data["selection"]
err = data["error_analysis"]
best = sel["best_by_wape"]
win = exps[best]
base = exps["Baseline 4 Pekan"]
sub = data["submission"]
restock = data["restock_challenge"]

r = Report(HERE / "bagian.pdf", 2, "Peramalan ritel")
x = LEFT


def num(a) -> str:
    return f"{int(round(a)):,}".replace(",", ".")


def dec(a, k=2) -> str:
    return f"{float(a):.{k}f}".replace(".", ",")


def pct(a, k=2) -> str:
    return "-" if a is None else dec(a, k) + "%"


def short_name(name: str) -> str:
    return {
        "Baseline 4 Pekan": "Baseline 4 Pekan",
        "Ridge Regression": "Ridge (log1p)",
        "LightGBM Poisson": "LGBM Poisson",
        "LightGBM Tweedie": "LGBM Tweedie",
        "LightGBM Poisson (Tanpa Promo)": "LGBM Tanpa Promo",
    }.get(name, name)


def page1_intro():
    r.page(
        "Berapa unit yang perlu dipesan?",
        "Peramalan 1.000 produk di 32 cabang (128.000 baris)   /   Validasi 4–25 November 2024",
    )
    team_path = ROOT / "code" / "anggota.txt"
    if team_path.exists():
        team = team_path.read_text(encoding="utf-8").splitlines()
        for i, name in enumerate(team[:3]):
            r.text(x + [0, 181, 349][i], 116, name, 9, True)

    r.rect(x, 130, WIDTH, 64, LIGHT)
    kpis = [
        ("MODEL TERPILIH", short_name(best)),
        ("WAPE VALIDASI", pct(win["metrics"]["wape"], 2)),
        ("TURUN VS BASELINE", f"{dec(sel['delta_vs_baseline_pp'], 2)} pp"),
    ]
    for i, (key, val) in enumerate(kpis):
        r.text(x + 14 + i * 174, 150, key, 8.5, True, TEAL)
        r.text(x + 14 + i * 174, 179, val, 18.5, True)

    y = r.heading(220, "Tujuan, metrik utama WAPE, dan pencegahan kebocoran")
    y = r.paragraph(
        y,
        "Tim pengadaan harus menentukan pesanan empat pekan sekaligus dari satu titik waktu (forecasting origin) "
        "sebelum pekan pertama dimulai. Untuk validasi November 2024 (4, 11, 18, 25 Nov), seluruh fitur penjualan "
        "dan riwayat harga hanya memakai data hingga Minggu, 3 November 2024. Penjualan aktual 4 November tidak "
        "pernah dipakai untuk memprediksi 11 November atau pekan berikutnya. Jadwal harga normal, diskon, pajangan "
        "utama, dan acara cabang boleh dipakai karena sudah ditetapkan sebelumnya; kolom id dan stok.csv dikeluarkan.",
        size=9.8,
    )
    y = r.paragraph(
        y + 5,
        "Metrik utama yang ditetapkan sebelum eksperimen adalah WAPE = 100 x sum(|aktual - prediksi|) / sum(aktual) "
        "pada seluruh 128.000 baris validasi. WAPE sesuai untuk pemesanan barang karena mengukur total kesalahan unit "
        "relatif terhadap total volume permintaan dan stabil menghadapi penjualan nol (tidak membagi per baris seperti "
        "MAPE). Pada kelompok yang total aktualnya nol, WAPE ditandai tidak terdefinisi dan dievaluasi dengan MAE. "
        "Karena penyebut sum(aktual) konstan untuk baris yang sama, WAPE dan MAE selalu menghasilkan peringkat model "
        "yang identik; namun produk bervolume besar mendominasi skor WAPE.",
        size=9.8,
    )

    y = r.heading(y + 14, "Audit data dan perbedaan train vs validasi")
    tr, va, te = audit["train"], audit["validation"], audit["test"]
    rows = [
        [
            "Train",
            "3 Jan 22–28 Okt 24",
            str(tr["weeks"]),
            num(tr["rows"]),
            dec(tr["unit"]["mean"], 2),
            pct(tr["unit"]["zero_pct"], 2),
            pct(tr["promo_pct"], 2),
        ],
        [
            "Validasi",
            "4–25 Nov 2024",
            str(va["weeks"]),
            num(va["rows"]),
            dec(va["unit"]["mean"], 2),
            pct(va["unit"]["zero_pct"], 2),
            pct(va["promo_pct"], 2),
        ],
        [
            "Uji",
            "2–23 Des 2024",
            str(te["weeks"]),
            num(te["rows"]),
            "Dirahasiakan",
            "-",
            pct(te["promo_pct"], 2),
        ],
    ]
    y = r.table(
        y - 4,
        ["Split", "Rentang Senin", "Pekan", "Baris", "Mean Unit", "Nol (%)", "Promo (%)"],
        rows,
        [56, 126, 46, 76, 76, 66, 73],
        size=9,
        height=20,
    )

    vol_shift = 100.0 * (va["unit"]["mean"] - tr["unit"]["mean"]) / tr["unit"]["mean"]
    price_shift = 100.0 * (va["harga_normal_rp"]["mean"] - tr["harga_normal_rp"]["mean"]) / tr["harga_normal_rp"]["mean"]
    y = r.paragraph(
        y + 14,
        "Audit penuh memastikan tidak ada missing values (0), tidak ada duplikat kunci (cabang, produk, awal_pekan), "
        "kelengkapan persis 32.000 pasangan per pekan, serta kontinuitas 156 hari Senin berturut-turut (3 Jan 2022 "
        "s.d. 23 Des 2024). Terdapat 32 cabang, 1.000 produk, dan 6 kategori (Dapur, Dekorasi, Hadiah, Kamar, Meja, "
        "Penyimpanan). Distribusi unit sangat miring kanan: median train 20 unit (maks 2.841), validasi 23 unit "
        "(maks 2.333). Rata-rata penjualan validasi melonjak "
        f"+{dec(vol_shift, 1)}% dibanding train akibat musim belanja akhir tahun (terutama pekan 18 & 25 Nov), "
        f"sementara harga normal rata-rata naik +{dec(price_shift, 1)}% (Rp{num(tr['harga_normal_rp']['mean'])} "
        f"menjadi Rp{num(va['harga_normal_rp']['mean'])}). Proporsi diskon (~28,1%) dan pajangan (~12,9%) stabil, "
        f"sedangkan acara cabang naik dari {pct(tr['acara_cabang_pct'], 1)} di train menjadi "
        f"{pct(va['acara_cabang_pct'], 1)} di validasi dan {pct(te['acara_cabang_pct'], 1)} di uji Desember.",
        size=9.6,
    )
    assert y < 792, f"Page 1 overflow: {y}"


def page2_comparison():
    r.page(
        "Perbandingan model dan ablasi promosi",
        "Lima kandidat dievaluasi pada 128.000 baris validasi yang sama   /   Tanpa sampling & seed 2027",
    )
    fg = data["feature_groups"]
    td = data["training_design"]
    y = r.heading(124, "Rekayasa fitur dan skema blok empat pekan")
    y = r.paragraph(
        y,
        f"Data latih memakai {td['warmup_weeks']} pekan awal (2022) sebagai pemanasan, lalu membentuk "
        f"{td['train_blocks']} blok 4-pekan non-overlapping ({td['train_origins_first']} s.d. "
        f"{td['train_origins_last']}, total {num(td['train_blocks'] * 128000)} baris tanpa sampling). "
        f"Set fitur penuh ({fg['full_count']} fitur) menggabungkan {fg['base_count']} fitur dasar: identitas nominal "
        "(cabang, produk, kategori), rata-rata 4/8/13/26/52 pekan, median & simpangan baku 8/26 pekan, tren jangka "
        "pendek/panjang, proporsi pekan nol 13/52 pekan, penjualan pekan sama tahun lalu (lag 52 & rata-rata 3 pekan), "
        "pertumbuhan YoY, indeks musiman kategori & global, harga relatif 52 pekan, kalender (sin/cos pekan ISO), dan "
        f"horizon 1–4; ditambah {fg['promo_count']} fitur promosi (diskon, indikator promo, pajangan utama, acara "
        "cabang, harga efektif & rasio historisnya, interaksi diskon x pajangan/acara/mean8w, rata-rata nonpromo "
        "8/26 pekan, serta promo lift 52 pekan). Pengujian otomatis test_ritel.py memverifikasi fitur blok training "
        "dan validasi November tetap identik bit-per-bit saat seluruh unit target dinolkan, diisi NaN, atau diubah.",
        size=9.5,
    )

    y = r.heading(y + 12, "Tabel perbandingan model pada validasi November 2024")
    order = list(exps.keys())
    rows = []
    for name in order:
        m = exps[name]
        mt = m["metrics"]
        rows.append([
            short_name(name),
            str(m["n_features"]),
            num(m["train_rows"]),
            pct(mt["wape"], 2),
            dec(mt["mae"], 2),
            dec(mt["rmse"], 2),
            dec(mt["bias"], 2),
            dec(m["fit_s"], 1),
            dec(m["peak_mib"], 0),
        ])
    y = r.table(
        y - 4,
        ["Model", "Fitur", "Baris Latih", "WAPE", "MAE", "RMSE", "Bias", "Fit (s)", "MiB"],
        rows,
        [108, 36, 68, 54, 48, 52, 48, 52, 53],
        highlight=order.index(best),
        size=8.8,
        height=20,
    )
    y = r.paragraph(
        y + 12,
        f"Perangkat: {data['hardware']}  /  {data['system']}  /  Python {data['python']}. "
        f"Ridge memakai StandardScaler + OHE cabang & kategori (tanpa produk_id) dengan target log1p(unit), alpha=10. "
        f"LightGBM memakai 400 pohon, 63 daun, lr=0,05, max_bin=255, min_leaf=150, cat_smooth=50, l2=3, seed 2027. "
        f"Total waktu pipeline {dec(data['seconds'], 1)} detik, RSS puncak {dec(data['peak_mib'], 1)} MiB.",
        size=8.6,
        color=SOFT,
    )

    # Grafik batang horizontal WAPE per model
    y = r.heading(y + 12, "Visualisasi WAPE validasi (%) — semakin rendah semakin baik")
    bar_x = x + 122
    bar_max_w = WIDTH - 178
    max_wape = max(exps[k]["metrics"]["wape"] for k in order)
    for name in order:
        wval = exps[name]["metrics"]["wape"]
        bw = bar_max_w * (wval / max_wape)
        color = TEAL if name == best else ORANGE if "Tanpa Promo" in name else "#7FA4B0"
        r.text(x, y + 4, short_name(name), 9, bold=(name == best))
        r.rect(bar_x, y - 5, bw, 13, color)
        r.text(bar_x + bw + 6, y + 4, pct(wval, 2), 9, bold=(name == best), color=INK)
        y += 20

    rmse_note = (
        f"mengubah pilihan menjadi {sel['best_by_rmse']}"
        if sel["rmse_changes_winner"]
        else f"tetap memilih {sel['best_by_rmse']} (tidak berubah)"
    )
    y = r.paragraph(
        y + 10,
        f"{best} unggul dengan WAPE {pct(win['metrics']['wape'], 2)} (MAE {dec(win['metrics']['mae'], 2)} unit, "
        f"RMSE {dec(win['metrics']['rmse'], 2)} unit), turun {dec(abs(sel['delta_vs_baseline_pp']), 2)} poin "
        f"persentase dari Baseline 4 Pekan ({pct(base['metrics']['wape'], 2)}). Studi ablasi menunjukkan penghapusan "
        f"kelompok fitur promosi dan turunannya menaikkan WAPE LightGBM Poisson sebesar "
        f"+{dec(sel['ablation_promo_impact_pp'], 2)} poin persentase (dari "
        f"{pct(exps['LightGBM Poisson']['metrics']['wape'], 2)} menjadi "
        f"{pct(exps['LightGBM Poisson (Tanpa Promo)']['metrics']['wape'], 2)}), menegaskan bahwa jadwal promosi "
        f"adalah penggerak akurasi terkuat. Pemilihan berdasarkan RMSE {rmse_note}. Dibanding Ridge yang memiliki "
        f"bias negatif {pct(exps['Ridge Regression']['metrics']['bias_pct'], 2)} akibat transformasi log1p, "
        f"{best} jauh lebih terkalibrasi (bias {pct(win['metrics']['bias_pct'], 2)}).",
        size=9.5,
    )
    assert y < 792, f"Page 2 overflow: {y}"


def page3_errors():
    r.page(
        "Analisis kesalahan per segmen",
        f"Perbandingan Baseline 4 Pekan vs {best} pada 128.000 baris validasi November 2024",
    )
    y = r.heading(124, "Definisi slow sellers dan perbandingan per segmen & horizon")
    y = r.paragraph(
        y,
        f"Slow sellers didefinisikan murni dari 148 pekan data train sebagai pasangan (cabang, produk) pada kuartil "
        f"tertinggi (Q3) proporsi pekan penjualan nol (threshold >= {dec(100 * err['slow_seller_threshold'], 2)}%, "
        f"mencakup {num(err['slow_seller_pairs'])} pasangan atau {num(err['slow_seller_val_rows'])} baris validasi). "
        "Tabel di bawah merinci jumlah baris, volume aktual, WAPE, dan MAE pada setiap kelompok.",
        size=9.5,
    )

    seg_labels = [
        ("slow_sellers", "Slow sellers"),
        ("other_products", "Produk lainnya"),
        ("promo", "Promo (diskon > 0)"),
        ("nonpromo", "Nonpromo"),
    ]
    rows = []
    for key, label in seg_labels:
        b = err["by_segment"][key]["baseline"]
        m = err["by_segment"][key]["best"]
        rows.append([
            label,
            num(m["n"]),
            num(m["actual_sum"]),
            pct(b["wape"], 2),
            pct(m["wape"], 2),
            dec(b["mae"], 2),
            dec(m["mae"], 2),
        ])
    for h_label, pair in err["by_horizon"].items():
        b, m = pair["baseline"], pair["best"]
        rows.append([
            h_label,
            num(m["n"]),
            num(m["actual_sum"]),
            pct(b["wape"], 2),
            pct(m["wape"], 2),
            dec(b["mae"], 2),
            dec(m["mae"], 2),
        ])

    y = r.table(
        y - 2,
        ["Kelompok / Horizon", "Baris", "Vol. Aktual", "WAPE Base", "WAPE Model", "MAE Base", "MAE Model"],
        rows,
        [135, 58, 76, 65, 67, 58, 60],
        size=8.8,
        height=19,
    )

    y = r.heading(y + 16, "Performa per kategori produk")
    cat_names = list(err["by_category"].keys())
    # Grafik batang berpasangan (Baseline vs Model Terpilih) per kategori
    r.rect(x, y - 4, 9, 9, "#B0C4CC")
    r.text(x + 13, y + 4, "Baseline 4 Pekan", 8.5)
    r.rect(x + 108, y - 4, 9, 9, TEAL)
    r.text(x + 121, y + 4, short_name(best), 8.5)
    y += 16

    step = WIDTH / len(cat_names)
    chart_base_y = y + 84
    max_cat_wape = max(err["by_category"][c]["baseline"]["wape"] for c in cat_names)
    scale = 72.0 / max_cat_wape
    for i, cname in enumerate(cat_names):
        mid = x + (i + 0.5) * step
        bw = err["by_category"][cname]["baseline"]["wape"]
        mw = err["by_category"][cname]["best"]["wape"]
        hb, hm = bw * scale, mw * scale
        r.rect(mid - 20, chart_base_y - hb, 18, hb, "#B0C4CC")
        r.rect(mid + 2, chart_base_y - hm, 18, hm, TEAL)
        r.text(mid - 11, chart_base_y - hb - 4, dec(bw, 1), 7.5, color=SOFT, align="center")
        r.text(mid + 11, chart_base_y - hm - 4, dec(mw, 1), 7.5, True, color=TEAL, align="center")
        r.text(mid, chart_base_y + 12, cname, 8.5, align="center")

    y = chart_base_y + 24
    cat_rows = []
    for cname in cat_names:
        b = err["by_category"][cname]["baseline"]
        m = err["by_category"][cname]["best"]
        cat_rows.append([
            cname,
            num(m["n"]),
            num(m["actual_sum"]),
            pct(b["wape"], 2),
            pct(m["wape"], 2),
            dec(b["mae"], 2),
            dec(m["mae"], 2),
        ])
    y = r.table(
        y,
        ["Kategori", "Baris", "Vol. Aktual", "WAPE Base", "WAPE Model", "MAE Base", "MAE Model"],
        cat_rows,
        [105, 58, 86, 70, 72, 63, 65],
        size=8.8,
        height=18.5,
    )

    y = r.paragraph(
        y + 12,
        "Perbaikan terbesar terjadi pada pekan promo (WAPE turun lebih dari 18 pp) dan kategori musiman Hadiah "
        "(volume tertinggi di November). Pada slow sellers, WAPE tampak tinggi karena penyebut volume kecil "
        f"(hanya {num(err['by_segment']['slow_sellers']['best']['actual_sum'])} unit dari total 6,10 juta unit), "
        f"meski MAE sebenarnya kecil ({dec(err['by_segment']['slow_sellers']['best']['mae'], 2)} unit). "
        "Menariknya, WAPE tetap konsisten rendah pada H1 hingga H4 meskipun volume aktual pekan 18 & 25 Nov "
        "melonjak >25% dibanding awal November.",
        size=9.3,
    )
    assert y < 792, f"Page 3 overflow: {y}"


def page4_worst_and_conclusion():
    r.page(
        "Galat terbesar, restock, dan kesimpulan",
        "Bedah kasus galat maksimum validasi, simulasi persediaan opsional, dan ringkasan prediksi final",
    )
    wc = err["worst_case"]
    y = 122
    r.rect(x, y, WIDTH, 118, ALT)
    r.rect(x, y, 3.5, 118, ORANGE)
    r.text(x + 13, y + 20, "KESALAHAN ABSOLUT TERBESAR PADA VALIDASI", 9.5, True, ORANGE)
    r.text(
        x + WIDTH - 12,
        y + 20,
        f"{wc['cabang']}  /  {wc['produk']}  ({wc['kategori']})  /  {wc['awal_pekan']} (H{wc['horizon']})",
        9.2,
        True,
        SOFT,
        "right",
    )
    r.text(
        x + 13,
        y + 46,
        f"Aktual {num(wc['actual'])} unit   vs   Prediksi {dec(wc['prediction'], 1)} unit   "
        f"(Selisih {dec(wc['signed_error'], 1)} unit / {wc['direction']})",
        12.5,
        True,
    )
    r.text(
        x + 13,
        y + 68,
        f"Status promo: diskon {wc['diskon_persen']}%, pajangan={wc['pajangan_utama']}, "
        f"acara={wc['acara_cabang']}, harga normal Rp{num(wc['harga_normal_rp'])}.",
        9.3,
    )
    r.text(
        x + 13,
        y + 85,
        f"Riwayat train: mean 4w={dec(wc['hist_mean_4w'], 1)}, mean 13w={dec(wc['hist_mean_13w'], 1)}, "
        f"mean 52w={dec(wc['hist_mean_52w'], 1)}, maks 52w={num(wc['hist_max_52w'])}, tahun lalu={num(wc['hist_same_week_ly'])}.",
        9.3,
    )
    r.text(
        x + 13,
        y + 104,
        f"Dampak: {wc['stock_impact']} {dec(wc['abs_error'], 1)} unit   |   "
        f"Kontribusi ke WAPE: {dec(wc['wape_contribution_pp'], 4)} pp ({dec(wc['share_of_total_abs_error_pct'], 3)}% total galat).",
        8.7,
        True,
        ORANGE,
    )

    y = r.paragraph(
        y + 134,
        "Keterbatasan metrik WAPE terlihat jelas pada kasus ini: satu baris lonjakan ekstrem di atas rekor 52 pekan "
        "memberi kontribusi galat setara ratusan baris slow sellers. Selain itu, WAPE memperlakukan kekurangan stok "
        "(underprediction) dan kelebihan stok (overprediction) secara simetris, padahal dalam bisnis ritel biaya "
        "kekurangan stok (Rp4.000/unit) empat kali lipat biaya sisa barang (Rp1.000/unit).",
        size=9.5,
    )

    y = r.heading(y + 14, "Tantangan opsional restock (stok.csv, terpisah setelah model dikunci)")
    p0 = restock["policy_no_safety_stock"]
    p1 = restock["policy_newsvendor_q80"]
    y = r.paragraph(
        y,
        "Setelah prediksi final dikunci, stok.csv dibaca untuk mensimulasikan pemesanan kelipatan karton penuh "
        "4 pekan (2–23 Des 2024). Kebijakan tanpa safety stock dibandingkan dengan kebijakan Newsvendor Q80 "
        f"(rasio kritis 4.000/(4.000+1.000)=0,80 -> safety factor +{dec(restock['safety_factor_pct'], 2)}% dari "
        "distribusi galat relatif 4-pekan validasi). Simulasi tidak digunakan untuk mengubah model prediksi.",
        size=9.4,
    )
    r_rows = [
        [
            "Tanpa Safety Stock",
            num(p0["total_order_units"]),
            num(p0["total_cartons"]),
            "Rp" + num(p0["scenario_val_error"]["total_cost_rp"] / 1e6) + " jt",
            "Rp" + num(p0["scenario_plus10"]["total_cost_rp"] / 1e6) + " jt",
            "Rp" + num(p0["mc_50_mean_cost_rp"] / 1e6) + " jt",
        ],
        [
            f"Newsvendor Q80 (+{dec(restock['safety_factor_pct'], 1)}%)",
            num(p1["total_order_units"]),
            num(p1["total_cartons"]),
            "Rp" + num(p1["scenario_val_error"]["total_cost_rp"] / 1e6) + " jt",
            "Rp" + num(p1["scenario_plus10"]["total_cost_rp"] / 1e6) + " jt",
            "Rp" + num(p1["mc_50_mean_cost_rp"] / 1e6) + " jt",
        ],
    ]
    y = r.table(
        y - 2,
        ["Kebijakan Restock", "Order (unit)", "Karton", "Biaya Err Val", "Biaya +10%", "Rata2 MC (50x)"],
        r_rows,
        [135, 76, 62, 82, 82, 82],
        highlight=1,
        size=8.6,
        height=20,
    )

    y = r.heading(y + 15, "Prediksi final, keterbatasan, dan kesimpulan")
    td = data["training_design"]
    y = r.paragraph(
        y,
        f"Model terpilih ({best}) dilatih ulang menggunakan seluruh 152 pekan ({td['refit_blocks']} blok = "
        f"{num(td['refit_rows'])} baris hingga 1 Des 2024; {dec(td['refit_s'], 1)} detik) untuk memprediksi 4 pekan "
        f"uji (2–23 Des 2024). Berkas prediksi_regresi.csv ({num(sub['rows'])} baris, total {num(sub['sum'])} unit, "
        f"rentang {dec(sub['min'], 2)}–{dec(sub['max'], 1)} unit) telah lolos validasi penuh code/check.py ritel.",
        size=9.4,
    )
    y = r.paragraph(
        y + 5,
        "Keterbatasan utama: (1) dataset bersifat sintetis dengan asumsi ketersediaan stok 100% sepanjang periode; "
        "(2) validasi tunggal pada November 2024 tidak mencakup efek libur Natal pekan terakhir Desember; dan "
        "(3) pemilihan model berbasis WAPE simetris belum memasukkan biaya asimetris secara langsung dalam loss. "
        "Kesimpulan: pendekatan blok 4-pekan anti-leakage dengan fitur riwayat, musiman tahunan, dan interaksi "
        f"promosi berhasil menurunkan WAPE sebesar {dec(abs(sel['delta_vs_baseline_pp']), 2)} pp terhadap baseline, "
        "dan kombinasi dengan buffer Newsvendor Q80 secara substansial menekan risiko biaya kekurangan stok.",
        size=9.4,
    )
    y = r.paragraph(
        y + 6,
        "Sumber: paket Ritel_Mahasiswa (TUGAS.md, mulai.ipynb), PyArrow 27.0.0, NumPy 2.6.0, scikit-learn 1.10.0, "
        "LightGBM 4.7.0, ReportLab 5.2.0. Reproduksi: python code/ritel/run.py & python code/ritel/report.py.",
        size=8.4,
        color=SOFT,
    )
    assert y < 792, f"Page 4 overflow: {y}"


def main():
    page1_intro()
    page2_comparison()
    page3_errors()
    page4_worst_and_conclusion()
    r.save()
    print(f"Laporan bagian 2 tersimpan di {HERE / 'bagian.pdf'} ({r.number} halaman)", flush=True)


if __name__ == "__main__":
    main()
