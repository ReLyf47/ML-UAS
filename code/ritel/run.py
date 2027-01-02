"""Peramalan penjualan ritel empat pekan. Jalankan dari root: python code/ritel/run.py."""

from __future__ import annotations

import csv
import ctypes
import datetime as dt
import gc
import json
import math
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import lightgbm as lgb
import numpy as np
import pyarrow.csv as pv
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from check import check

DATA = ROOT / "RAW" / "Ritel_Mahasiswa"
SEED = 2027
N_STORES = 32
N_PRODUCTS = 1000
N_PAIRS = N_STORES * N_PRODUCTS
TRAIN_WEEKS = 148
VAL_WEEKS = 4
TEST_WEEKS = 4
TOTAL_WEEKS = TRAIN_WEEKS + VAL_WEEKS + TEST_WEEKS
WARMUP_WEEKS = 52
HORIZON = 4
NUM_THREADS = 4

BASE_FEATURES = [
    "cabang_id",
    "produk_id",
    "kategori_id",
    "horizon",
    "week_of_year",
    "month",
    "woy_sin",
    "woy_cos",
    "harga_normal_rp",
    "harga_rel_52w",
    "last_1w",
    "mean_4w",
    "mean_8w",
    "mean_13w",
    "mean_26w",
    "mean_52w",
    "median_8w",
    "median_26w",
    "std_8w",
    "std_26w",
    "max_13w",
    "trend_4_13",
    "trend_4_52",
    "trend_13_52",
    "diff_4_26",
    "zero_rate_13w",
    "zero_rate_52w",
    "same_week_ly",
    "same_week_ly_3w",
    "yoy_ratio",
    "seasonal_ly_ratio",
    "prod_mean_4w",
    "store_mean_4w",
    "cat_seasonal_ly",
    "global_seasonal_ly",
]

PROMO_FEATURES = [
    "diskon_persen",
    "is_promo",
    "pajangan_utama",
    "acara_cabang",
    "harga_efektif",
    "harga_efektif_rel_52w",
    "diskon_x_pajangan",
    "diskon_x_acara",
    "pajangan_x_acara",
    "nonpromo_mean_8w",
    "nonpromo_mean_26w",
    "promo_lift_52w",
    "diskon_x_mean8w",
]

FULL_FEATURES = BASE_FEATURES + PROMO_FEATURES
CATEGORICAL_FEATURES = ["cabang_id", "produk_id", "kategori_id"]
LGB_PARAMS = dict(
    num_leaves=63,
    learning_rate=0.05,
    max_bin=255,
    min_data_in_leaf=150,
    cat_smooth=50.0,
    lambda_l2=3.0,
    feature_fraction=0.85,
    bagging_fraction=0.85,
    bagging_freq=1,
    seed=SEED,
    num_threads=NUM_THREADS,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
)
NUM_BOOST_ROUND = 400


def peak_rss_mib() -> float:
    """Kembalikan peak RSS proses dalam MiB (lintas OS Linux/macOS/Windows)."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 1)
        return 0.0
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 1024), 1)


def cpu_name() -> str:
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _summarize_numeric(arr: np.ndarray) -> dict:
    q = np.percentile(arr, [0, 25, 50, 75, 95, 99, 100])
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "zero_pct": round(float(100.0 * np.mean(arr == 0)), 4),
        "min": float(q[0]),
        "p25": float(q[1]),
        "p50": float(q[2]),
        "p75": float(q[3]),
        "p95": float(q[4]),
        "p99": float(q[5]),
        "max": float(q[6]),
        "sum": float(arr.sum()),
    }


def load_and_audit_panel(data_dir: Path = DATA) -> tuple[dict, dict]:
    """Baca train, validation, test menjadi panel (T, 32000) terurut dan lakukan audit penuh."""
    expected_dates = [dt.date(2022, 1, 3) + dt.timedelta(days=7 * i) for i in range(TOTAL_WEEKS)]
    date_to_idx = {d: i for i, d in enumerate(expected_dates)}

    split_specs = [
        ("train", "train.csv", TRAIN_WEEKS, 0, True),
        ("validation", "validation.csv", VAL_WEEKS, TRAIN_WEEKS, True),
        ("test", "test.csv", TEST_WEEKS, TRAIN_WEEKS + VAL_WEEKS, False),
    ]

    unit = np.full((TRAIN_WEEKS + VAL_WEEKS, N_PAIRS), np.nan, dtype=np.float32)
    harga = np.empty((TOTAL_WEEKS, N_PAIRS), dtype=np.float32)
    diskon = np.empty((TOTAL_WEEKS, N_PAIRS), dtype=np.float32)
    pajangan = np.empty((TOTAL_WEEKS, N_PAIRS), dtype=np.uint8)
    acara = np.empty((TOTAL_WEEKS, N_PAIRS), dtype=np.uint8)

    cabang_list = None
    produk_list = None
    kategori_list = None
    cabang_map = None
    produk_map = None
    kategori_map = None
    pair_kategori = None

    audit = {}
    val_row_map = None
    test_row_map = None
    test_ids = None

    for split_name, filename, n_weeks, offset, has_target in split_specs:
        table = pv.read_csv(data_dir / filename)
        n_rows = table.num_rows
        assert n_rows == n_weeks * N_PAIRS, f"{filename}: baris {n_rows} != {n_weeks * N_PAIRS}"
        assert ("unit" in table.column_names) == has_target

        null_counts = {c: int(table.column(c).null_count) for c in table.column_names}
        assert all(v == 0 for v in null_counts.values()), f"{filename} memiliki missing values: {null_counts}"

        dates_py = table.column("awal_pekan").to_pylist()
        cabang_py = table.column("cabang").to_pylist()
        produk_py = table.column("produk").to_pylist()
        kategori_py = table.column("kategori").to_pylist()

        if cabang_list is None:
            cabang_list = sorted(set(cabang_py))
            produk_list = sorted(set(produk_py))
            kategori_list = sorted(set(kategori_py))
            assert len(cabang_list) == N_STORES
            assert len(produk_list) == N_PRODUCTS
            cabang_map = {v: i for i, v in enumerate(cabang_list)}
            produk_map = {v: i for i, v in enumerate(produk_list)}
            kategori_map = {v: i for i, v in enumerate(kategori_list)}

        t_idx = np.fromiter((date_to_idx[d] for d in dates_py), dtype=np.int32, count=n_rows)
        c_idx = np.fromiter((cabang_map[c] for c in cabang_py), dtype=np.int32, count=n_rows)
        p_idx = np.fromiter((produk_map[p] for p in produk_py), dtype=np.int32, count=n_rows)
        k_idx = np.fromiter((kategori_map[k] for k in kategori_py), dtype=np.int8, count=n_rows)
        pair_idx = c_idx * N_PRODUCTS + p_idx

        # Pastikan kontinuitas tanggal, kelengkapan 32.000 pasangan/pekan, dan tanpa duplikat kunci
        expected_range = np.arange(offset, offset + n_weeks, dtype=np.int32)
        unique_t, counts_t = np.unique(t_idx, return_counts=True)
        assert np.array_equal(unique_t, expected_range), f"Tanggal tidak kontinu pada {filename}"
        assert np.all(counts_t == N_PAIRS), f"Jumlah pasangan per pekan tidak 32.000 pada {filename}"

        flat_key = (t_idx - offset).astype(np.int64) * N_PAIRS + pair_idx.astype(np.int64)
        assert len(np.unique(flat_key)) == n_rows, f"Duplikat kunci ditemukan pada {filename}"

        harga_arr = table.column("harga_normal_rp").to_numpy().astype(np.float32)
        diskon_arr = table.column("diskon_persen").to_numpy().astype(np.float32)
        pajangan_arr = table.column("pajangan_utama").to_numpy().astype(np.uint8)
        acara_arr = table.column("acara_cabang").to_numpy().astype(np.uint8)

        harga[t_idx, pair_idx] = harga_arr
        diskon[t_idx, pair_idx] = diskon_arr
        pajangan[t_idx, pair_idx] = pajangan_arr
        acara[t_idx, pair_idx] = acara_arr

        if pair_kategori is None:
            pair_kategori = np.empty(N_PAIRS, dtype=np.int8)
            pair_kategori[pair_idx] = k_idx

        split_audit = {
            "rows": int(n_rows),
            "columns": int(table.num_columns),
            "dtypes": {f.name: str(f.type) for f in table.schema},
            "missing_total": int(sum(null_counts.values())),
            "duplicate_keys": 0,
            "weeks": int(n_weeks),
            "pairs_per_week": int(N_PAIRS),
            "start_date": str(expected_dates[offset]),
            "end_date": str(expected_dates[offset + n_weeks - 1]),
            "harga_normal_rp": _summarize_numeric(harga_arr),
            "diskon_persen": _summarize_numeric(diskon_arr),
            "promo_pct": round(float(100.0 * np.mean(diskon_arr > 0)), 4),
            "pajangan_utama_pct": round(float(100.0 * np.mean(pajangan_arr == 1)), 4),
            "acara_cabang_pct": round(float(100.0 * np.mean(acara_arr == 1)), 4),
        }

        if has_target:
            unit_arr = table.column("unit").to_numpy().astype(np.float32)
            assert np.all(unit_arr >= 0), f"Nilai unit negatif pada {filename}"
            unit[t_idx, pair_idx] = unit_arr
            split_audit["unit"] = _summarize_numeric(unit_arr)
            if split_name == "validation":
                val_row_map = (t_idx - offset, pair_idx)
        else:
            test_row_map = (t_idx - offset, pair_idx)
            test_ids = table.column("id").to_pylist()
            assert len(set(test_ids)) == n_rows

        audit[split_name] = split_audit

    assert not np.isnan(unit).any()
    cabang_id = np.repeat(np.arange(N_STORES, dtype=np.int16), N_PRODUCTS)
    produk_id = np.tile(np.arange(N_PRODUCTS, dtype=np.int16), N_STORES)

    panel = {
        "dates": expected_dates,
        "cabang_list": cabang_list,
        "produk_list": produk_list,
        "kategori_list": kategori_list,
        "cabang_id": cabang_id,
        "produk_id": produk_id,
        "kategori_id": pair_kategori,
        "unit": unit,
        "harga": harga,
        "diskon": diskon,
        "pajangan": pajangan,
        "acara": acara,
        "val_row_map": val_row_map,
        "test_row_map": test_row_map,
        "test_ids": test_ids,
    }
    return panel, audit


def build_block_features(
    panel: dict,
    origin: int,
    include_promo: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Bangun matriks fitur (4 * 32000, F) untuk blok [origin .. origin+3].

    Seluruh fitur penjualan & riwayat harga hanya memakai indeks < origin.
    """
    assert WARMUP_WEEKS <= origin <= TOTAL_WEEKS - HORIZON
    u_hist = panel["unit"][:origin]  # STRICT CUTOFF: hanya pekan < origin
    h_hist = panel["harga"][:origin]

    # Statistik penjualan historis per pasangan (cabang, produk)
    last_1w = u_hist[-1]
    mean_4w = u_hist[-4:].mean(axis=0)
    mean_8w = u_hist[-8:].mean(axis=0)
    mean_13w = u_hist[-13:].mean(axis=0)
    mean_26w = u_hist[-26:].mean(axis=0)
    mean_52w = u_hist[-52:].mean(axis=0)

    median_8w = np.median(u_hist[-8:], axis=0).astype(np.float32)
    median_26w = np.median(u_hist[-26:], axis=0).astype(np.float32)
    std_8w = u_hist[-8:].std(axis=0).astype(np.float32)
    std_26w = u_hist[-26:].std(axis=0).astype(np.float32)
    max_13w = u_hist[-13:].max(axis=0).astype(np.float32)

    trend_4_13 = (mean_4w / (mean_13w + 1.0)).astype(np.float32)
    trend_4_52 = (mean_4w / (mean_52w + 1.0)).astype(np.float32)
    trend_13_52 = (mean_13w / (mean_52w + 1.0)).astype(np.float32)
    diff_4_26 = (mean_4w - mean_26w).astype(np.float32)

    zero_rate_13w = (u_hist[-13:] == 0).mean(axis=0).astype(np.float32)
    zero_rate_52w = (u_hist[-52:] == 0).mean(axis=0).astype(np.float32)

    # YoY growth (13 pekan terakhir vs 13 pekan setahun sebelumnya)
    if origin >= 65:
        ly_13w = u_hist[origin - 65 : origin - 52].mean(axis=0)
    else:
        ly_13w = mean_52w
    yoy_ratio = (mean_13w / (ly_13w + 1.0)).astype(np.float32)

    # Agregasi produk & cabang 4 pekan terakhir
    mean_4w_grid = mean_4w.reshape(N_STORES, N_PRODUCTS)
    prod_mean_4w = np.tile(mean_4w_grid.mean(axis=0), N_STORES).astype(np.float32)
    store_mean_4w = np.repeat(mean_4w_grid.mean(axis=1), N_PRODUCTS).astype(np.float32)

    # Riwayat harga normal 52 pekan
    harga_mean_52w = h_hist[-52:].mean(axis=0).astype(np.float32)

    # Statistik kategori & global 52 pekan
    kat_id = panel["kategori_id"]
    n_kat = len(panel["kategori_list"])
    cat_mean_52w = np.array([mean_52w[kat_id == k].mean() for k in range(n_kat)], dtype=np.float32)
    global_mean_52w = float(mean_52w.mean())

    if include_promo:
        d_hist_8 = panel["diskon"][origin - 8 : origin]
        u_hist_8 = u_hist[-8:]
        nonpromo_mask_8 = d_hist_8 == 0
        nonpromo_cnt_8 = nonpromo_mask_8.sum(axis=0)
        nonpromo_sum_8 = np.where(nonpromo_mask_8, u_hist_8, 0.0).sum(axis=0)
        nonpromo_mean_8w = np.where(
            nonpromo_cnt_8 > 0, nonpromo_sum_8 / np.maximum(nonpromo_cnt_8, 1), mean_8w
        ).astype(np.float32)

        d_hist_26 = panel["diskon"][origin - 26 : origin]
        u_hist_26 = u_hist[-26:]
        nonpromo_mask_26 = d_hist_26 == 0
        nonpromo_cnt_26 = nonpromo_mask_26.sum(axis=0)
        nonpromo_sum_26 = np.where(nonpromo_mask_26, u_hist_26, 0.0).sum(axis=0)
        nonpromo_mean_26w = np.where(
            nonpromo_cnt_26 > 0, nonpromo_sum_26 / np.maximum(nonpromo_cnt_26, 1), mean_26w
        ).astype(np.float32)

        d_hist_52 = panel["diskon"][origin - 52 : origin]
        u_hist_52 = u_hist[-52:]
        promo_mask_52 = d_hist_52 > 0
        nonpromo_mask_52 = ~promo_mask_52
        promo_cnt_52 = promo_mask_52.sum(axis=0)
        nonpromo_cnt_52 = nonpromo_mask_52.sum(axis=0)
        promo_mean_52 = np.where(
            promo_cnt_52 > 0,
            np.where(promo_mask_52, u_hist_52, 0.0).sum(axis=0) / np.maximum(promo_cnt_52, 1),
            mean_52w,
        )
        nonpromo_mean_52 = np.where(
            nonpromo_cnt_52 > 0,
            np.where(nonpromo_mask_52, u_hist_52, 0.0).sum(axis=0) / np.maximum(nonpromo_cnt_52, 1),
            mean_52w,
        )
        promo_lift_52w = ((promo_mean_52 + 1.0) / (nonpromo_mean_52 + 1.0)).astype(np.float32)

    feature_names = FULL_FEATURES if include_promo else BASE_FEATURES
    n_feat = len(feature_names)
    X = np.empty((HORIZON * N_PAIRS, n_feat), dtype=np.float32)

    cabang_f = panel["cabang_id"].astype(np.float32)
    produk_f = panel["produk_id"].astype(np.float32)
    kat_f = kat_id.astype(np.float32)

    for h in range(HORIZON):
        t = origin + h
        row_slice = slice(h * N_PAIRS, (h + 1) * N_PAIRS)
        target_date = panel["dates"][t]
        iso_week = min(target_date.isocalendar().week, 52)
        month = target_date.month
        woy_sin = math.sin(2.0 * math.pi * iso_week / 52.0)
        woy_cos = math.cos(2.0 * math.pi * iso_week / 52.0)

        # Penjualan pekan yang sama tahun sebelumnya (t - 52 selalu < origin)
        ly_idx = t - 52
        same_week_ly = u_hist[ly_idx]
        lo = max(0, ly_idx - 1)
        hi = min(origin, ly_idx + 2)
        same_week_ly_3w = u_hist[lo:hi].mean(axis=0).astype(np.float32)
        seasonal_ly_ratio = (same_week_ly_3w / (mean_52w + 1.0)).astype(np.float32)

        cat_ly_week = np.array(
            [same_week_ly[kat_id == k].mean() / (cat_mean_52w[k] + 1.0) for k in range(n_kat)],
            dtype=np.float32,
        )
        cat_seasonal_ly = cat_ly_week[kat_id]
        global_seasonal_ly = np.full(
            N_PAIRS, float(same_week_ly.mean()) / (global_mean_52w + 1.0), dtype=np.float32
        )

        harga_t = panel["harga"][t]
        harga_rel_52w = (harga_t / (harga_mean_52w + 1.0)).astype(np.float32)

        cols = [
            cabang_f,
            produk_f,
            kat_f,
            np.full(N_PAIRS, h + 1, dtype=np.float32),
            np.full(N_PAIRS, iso_week, dtype=np.float32),
            np.full(N_PAIRS, month, dtype=np.float32),
            np.full(N_PAIRS, woy_sin, dtype=np.float32),
            np.full(N_PAIRS, woy_cos, dtype=np.float32),
            harga_t,
            harga_rel_52w,
            last_1w,
            mean_4w,
            mean_8w,
            mean_13w,
            mean_26w,
            mean_52w,
            median_8w,
            median_26w,
            std_8w,
            std_26w,
            max_13w,
            trend_4_13,
            trend_4_52,
            trend_13_52,
            diff_4_26,
            zero_rate_13w,
            zero_rate_52w,
            same_week_ly,
            same_week_ly_3w,
            yoy_ratio,
            seasonal_ly_ratio,
            prod_mean_4w,
            store_mean_4w,
            cat_seasonal_ly,
            global_seasonal_ly,
        ]

        if include_promo:
            diskon_t = panel["diskon"][t]
            is_promo_t = (diskon_t > 0).astype(np.float32)
            pajangan_t = panel["pajangan"][t].astype(np.float32)
            acara_t = panel["acara"][t].astype(np.float32)
            harga_efektif = (harga_t * (1.0 - diskon_t / 100.0)).astype(np.float32)
            harga_efektif_rel_52w = (harga_efektif / (harga_mean_52w + 1.0)).astype(np.float32)
            diskon_x_pajangan = (diskon_t * pajangan_t).astype(np.float32)
            diskon_x_acara = (diskon_t * acara_t).astype(np.float32)
            pajangan_x_acara = (pajangan_t * acara_t).astype(np.float32)
            diskon_x_mean8w = ((diskon_t / 100.0) * mean_8w).astype(np.float32)
            cols.extend(
                [
                    diskon_t,
                    is_promo_t,
                    pajangan_t,
                    acara_t,
                    harga_efektif,
                    harga_efektif_rel_52w,
                    diskon_x_pajangan,
                    diskon_x_acara,
                    pajangan_x_acara,
                    nonpromo_mean_8w,
                    nonpromo_mean_26w,
                    promo_lift_52w,
                    diskon_x_mean8w,
                ]
            )

        for j, col in enumerate(cols):
            X[row_slice, j] = col

    return X, feature_names


def build_training_dataset(
    panel: dict,
    origins: list[int],
    include_promo: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Bangun matriks training dari daftar origin blok 4-pekan secara efisien."""
    feature_names = FULL_FEATURES if include_promo else BASE_FEATURES
    n_blocks = len(origins)
    block_rows = HORIZON * N_PAIRS
    X = np.empty((n_blocks * block_rows, len(feature_names)), dtype=np.float32)
    y = np.empty(n_blocks * block_rows, dtype=np.float32)
    for i, origin in enumerate(origins):
        sl = slice(i * block_rows, (i + 1) * block_rows)
        X[sl], _ = build_block_features(panel, origin, include_promo=include_promo)
        y[sl] = panel["unit"][origin : origin + HORIZON].reshape(-1)
    return X, y, feature_names


def compute_metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    """Hitung WAPE (%), MAE, RMSE, dan bias prediksi."""
    a = np.asarray(actual, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    assert a.shape == p.shape and np.isfinite(p).all() and (p >= 0).all()
    err = p - a
    abs_err = np.abs(err)
    total_actual = float(a.sum())
    wape = None if total_actual == 0.0 else float(100.0 * abs_err.sum() / total_actual)
    return {
        "n": int(len(a)),
        "actual_sum": round(total_actual, 2),
        "pred_sum": round(float(p.sum()), 2),
        "wape": None if wape is None else round(wape, 4),
        "mae": round(float(abs_err.mean()), 4),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
        "bias": round(float(err.mean()), 4),
        "bias_pct": None if total_actual == 0.0 else round(float(100.0 * err.sum() / total_actual), 4),
    }


def _ridge_design_matrix(
    X: np.ndarray,
    feature_names: list[str],
    scaler: StandardScaler | None = None,
    ohe: OneHotEncoder | None = None,
):
    """Siapkan matriks float32 hemat memori untuk Ridge: numerik terstandardisasi + OHE cabang & kategori."""
    cat_cols = [feature_names.index("cabang_id"), feature_names.index("kategori_id")]
    drop_cols = set(cat_cols + [feature_names.index("produk_id")])
    num_cols = [i for i in range(len(feature_names)) if i not in drop_cols]

    X_num = np.array(X[:, num_cols], dtype=np.float32, copy=True)
    log_cols = {
        "harga_normal_rp",
        "harga_efektif",
        "last_1w",
        "mean_4w",
        "mean_8w",
        "mean_13w",
        "mean_26w",
        "mean_52w",
        "median_8w",
        "median_26w",
        "std_8w",
        "std_26w",
        "max_13w",
        "same_week_ly",
        "same_week_ly_3w",
        "prod_mean_4w",
        "store_mean_4w",
        "nonpromo_mean_8w",
        "nonpromo_mean_26w",
        "diskon_x_mean8w",
    }
    for idx_local, orig_idx in enumerate(num_cols):
        if feature_names[orig_idx] in log_cols:
            np.maximum(X_num[:, idx_local], 0.0, out=X_num[:, idx_local])
            np.log1p(X_num[:, idx_local], out=X_num[:, idx_local])

    if scaler is None:
        scaler = StandardScaler(copy=False)
        X_num = scaler.fit_transform(X_num)
    else:
        X_num = scaler.transform(X_num)

    X_cat_raw = X[:, cat_cols].astype(np.int32)
    if ohe is None:
        ohe = OneHotEncoder(sparse_output=False, dtype=np.float32, handle_unknown="ignore")
        X_cat = ohe.fit_transform(X_cat_raw)
    else:
        X_cat = ohe.transform(X_cat_raw)

    design = np.hstack([X_num, X_cat])
    del X_num, X_cat
    return design, scaler, ohe


def fit_ridge(X: np.ndarray, y: np.ndarray, feature_names: list[str], alpha: float = 10.0):
    design, scaler, ohe = _ridge_design_matrix(X, feature_names)
    model = Ridge(alpha=alpha, solver="cholesky", random_state=SEED)
    model.fit(design, np.log1p(y.astype(np.float32)))
    del design
    return (model, scaler, ohe, feature_names)


def predict_ridge(bundle, X: np.ndarray) -> np.ndarray:
    model, scaler, ohe, feature_names = bundle
    design, _, _ = _ridge_design_matrix(X, feature_names, scaler=scaler, ohe=ohe)
    log_pred = model.predict(design)
    del design
    pred = np.expm1(np.clip(log_pred, -1.0, 12.0))
    return np.maximum(pred, 0.0)


def fit_lgb(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    objective: str,
    extra_params: dict | None = None,
) -> lgb.Booster:
    params = dict(LGB_PARAMS, objective=objective)
    if extra_params:
        params.update(extra_params)
    cat_feats = [f for f in CATEGORICAL_FEATURES if f in feature_names]
    dtrain = lgb.Dataset(X, label=y, feature_name=feature_names, categorical_feature=cat_feats)
    return lgb.train(params, dtrain, num_boost_round=NUM_BOOST_ROUND)


def predict_lgb(model: lgb.Booster, X: np.ndarray) -> np.ndarray:
    pred = model.predict(X, num_threads=NUM_THREADS)
    return np.maximum(pred, 0.0)


def analyze_errors(
    panel: dict,
    y_val: np.ndarray,
    baseline_pred: np.ndarray,
    best_pred: np.ndarray,
) -> dict:
    """Analisis kesalahan rinci pada validation (slow sellers, promo, horizon, kategori, worst case)."""
    # Slow sellers didefinisikan HANYA dari 148 pekan train: kuartil tertinggi proporsi pekan nol
    train_zero_rate = (panel["unit"][:TRAIN_WEEKS] == 0).mean(axis=0)
    threshold = float(np.quantile(train_zero_rate, 0.75))
    slow_pair_mask = train_zero_rate >= threshold
    n_slow_pairs = int(slow_pair_mask.sum())

    # Mask untuk 128.000 baris validation (4 horizon x 32.000 pasangan)
    slow_val_mask = np.tile(slow_pair_mask, HORIZON)
    val_diskon = panel["diskon"][TRAIN_WEEKS : TRAIN_WEEKS + VAL_WEEKS].reshape(-1)
    promo_val_mask = val_diskon > 0
    val_horizon = np.repeat(np.arange(1, HORIZON + 1), N_PAIRS)
    val_kat = np.tile(panel["kategori_id"], HORIZON)

    def compare_slice(mask: np.ndarray) -> dict:
        return {
            "baseline": compute_metrics(y_val[mask], baseline_pred[mask]),
            "best": compute_metrics(y_val[mask], best_pred[mask]),
        }

    by_segment = {
        "slow_sellers": compare_slice(slow_val_mask),
        "other_products": compare_slice(~slow_val_mask),
        "promo": compare_slice(promo_val_mask),
        "nonpromo": compare_slice(~promo_val_mask),
    }

    by_horizon = {}
    for h in range(1, HORIZON + 1):
        d_str = str(panel["dates"][TRAIN_WEEKS + h - 1])
        by_horizon[f"H{h} ({d_str})"] = compare_slice(val_horizon == h)

    by_category = {}
    for k_idx, k_name in enumerate(panel["kategori_list"]):
        by_category[k_name] = compare_slice(val_kat == k_idx)

    # Satu kesalahan absolut terbesar pada validation
    abs_err = np.abs(y_val - best_pred)
    worst_idx = int(np.argmax(abs_err))
    w_h = worst_idx // N_PAIRS
    w_pair = worst_idx % N_PAIRS
    w_t = TRAIN_WEEKS + w_h
    w_store = panel["cabang_list"][panel["cabang_id"][w_pair]]
    w_prod = panel["produk_list"][panel["produk_id"][w_pair]]
    w_kat = panel["kategori_list"][panel["kategori_id"][w_pair]]
    w_actual = float(y_val[worst_idx])
    w_pred = float(best_pred[worst_idx])
    w_diff = w_pred - w_actual
    total_val_actual = float(y_val.sum())

    worst_case = {
        "cabang": w_store,
        "produk": w_prod,
        "kategori": w_kat,
        "awal_pekan": str(panel["dates"][w_t]),
        "horizon": int(w_h + 1),
        "harga_normal_rp": int(panel["harga"][w_t, w_pair]),
        "diskon_persen": int(panel["diskon"][w_t, w_pair]),
        "pajangan_utama": int(panel["pajangan"][w_t, w_pair]),
        "acara_cabang": int(panel["acara"][w_t, w_pair]),
        "hist_mean_4w": round(float(panel["unit"][TRAIN_WEEKS - 4 : TRAIN_WEEKS, w_pair].mean()), 2),
        "hist_mean_13w": round(float(panel["unit"][TRAIN_WEEKS - 13 : TRAIN_WEEKS, w_pair].mean()), 2),
        "hist_mean_52w": round(float(panel["unit"][TRAIN_WEEKS - 52 : TRAIN_WEEKS, w_pair].mean()), 2),
        "hist_max_52w": float(panel["unit"][TRAIN_WEEKS - 52 : TRAIN_WEEKS, w_pair].max()),
        "hist_same_week_ly": float(panel["unit"][w_t - 52, w_pair]),
        "actual": w_actual,
        "prediction": round(w_pred, 2),
        "abs_error": round(float(abs(w_diff)), 2),
        "signed_error": round(w_diff, 2),
        "direction": "underprediction" if w_diff < 0 else "overprediction",
        "stock_impact": "potensi kekurangan stok (stockout)" if w_diff < 0 else "potensi kelebihan stok (overstock)",
        "wape_contribution_pp": round(float(100.0 * abs(w_diff) / total_val_actual), 5),
        "share_of_total_abs_error_pct": round(float(100.0 * abs(w_diff) / abs_err.sum()), 4),
    }

    return {
        "slow_seller_definition": (
            "Pasangan (cabang, produk) dengan proporsi pekan penjualan nol >= kuartil ke-3 (Q3) "
            "selama 148 pekan data train."
        ),
        "slow_seller_threshold": round(threshold, 6),
        "slow_seller_pairs": n_slow_pairs,
        "slow_seller_val_rows": int(slow_val_mask.sum()),
        "by_segment": by_segment,
        "by_horizon": by_horizon,
        "by_category": by_category,
        "worst_case": worst_case,
    }


def write_submission(panel: dict, test_pred_grid: np.ndarray, out_path: Path) -> dict:
    """Tulis prediksi_regresi.csv sesuai urutan baris test.csv dan validasi penuh."""
    h_idx, pair_idx = panel["test_row_map"]
    pred_ordered = test_pred_grid.reshape(HORIZON, N_PAIRS)[h_idx, pair_idx]
    assert np.isfinite(pred_ordered).all() and (pred_ordered >= 0).all()

    temp = out_path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "unit"])
        for row_id, val in zip(panel["test_ids"], pred_ordered, strict=True):
            writer.writerow([row_id, f"{float(val):.6f}"])

    check("ritel", temp)
    temp.replace(out_path)

    return {
        "path": str(out_path.name),
        "rows": int(len(pred_ordered)),
        "min": round(float(pred_ordered.min()), 6),
        "mean": round(float(pred_ordered.mean()), 4),
        "p50": round(float(np.median(pred_ordered)), 4),
        "p95": round(float(np.percentile(pred_ordered, 95)), 4),
        "max": round(float(pred_ordered.max()), 4),
        "sum": round(float(pred_ordered.sum()), 2),
    }


def run_restock_challenge(
    panel: dict,
    y_val_grid: np.ndarray,
    val_pred_grid: np.ndarray,
    test_pred_grid: np.ndarray,
    data_dir: Path = DATA,
) -> dict:
    """Tantangan opsional restock (dijalankan terpisah SETELAH prediksi final dikunci).

    stok.csv baru dibaca di fungsi ini dan tidak memengaruhi model prediksi.
    """
    stok_table = pv.read_csv(data_dir / "stok.csv")
    assert stok_table.num_rows == N_PAIRS
    cabang_map = {v: i for i, v in enumerate(panel["cabang_list"])}
    produk_map = {v: i for i, v in enumerate(panel["produk_list"])}

    c_idx = np.fromiter((cabang_map[c] for c in stok_table.column("cabang").to_pylist()), dtype=np.int32, count=N_PAIRS)
    p_idx = np.fromiter((produk_map[p] for p in stok_table.column("produk").to_pylist()), dtype=np.int32, count=N_PAIRS)
    pair_idx = c_idx * N_PRODUCTS + p_idx

    stok_awal = np.empty(N_PAIRS, dtype=np.float64)
    isi_karton = np.empty(N_PAIRS, dtype=np.float64)
    stok_awal[pair_idx] = stok_table.column("stok_awal").to_numpy().astype(np.float64)
    isi_karton[pair_idx] = stok_table.column("isi_karton").to_numpy().astype(np.float64)

    # Kesalahan 4-pekan agregat pada validation (actual - pred)
    val_actual_4w = y_val_grid.reshape(HORIZON, N_PAIRS).sum(axis=0).astype(np.float64)
    val_pred_4w = val_pred_grid.reshape(HORIZON, N_PAIRS).sum(axis=0).astype(np.float64)
    val_ratio_err = (val_actual_4w - val_pred_4w) / np.maximum(val_pred_4w, 1.0)
    # Kuantil ke-80 (karena rasio biaya stockout/(stockout+overstock) = 4000/(4000+1000) = 0.80)
    newsvendor_q80_ratio = float(np.quantile(val_ratio_err, 0.80))
    safety_factor = max(0.0, newsvendor_q80_ratio)

    test_pred_4w = test_pred_grid.reshape(HORIZON, N_PAIRS).sum(axis=0).astype(np.float64)

    def order_units(forecast_4w: np.ndarray, buffer_pct: float) -> np.ndarray:
        target_stock = forecast_4w * (1.0 + buffer_pct)
        need = np.maximum(0.0, target_stock - stok_awal)
        cartons = np.ceil(need / isi_karton)
        return cartons * isi_karton

    # Evaluasi pada skenario permintaan berbasis kesalahan validasi:
    # 1. Realisasi aktual rasio error validation (per pasangan)
    # 2. Bootstrap 50 skenario acak rasio error validation (seed 2027)
    # 3. Skenario permintaan +10% (lonjakan musiman Desember)
    overstock_cost = 1000.0
    stockout_cost = 4000.0

    def eval_policy(orders: np.ndarray, demand: np.ndarray) -> dict:
        avail = stok_awal + orders
        leftover = np.maximum(0.0, avail - demand)
        shortage = np.maximum(0.0, demand - avail)
        cost_over = float(leftover.sum() * overstock_cost)
        cost_short = float(shortage.sum() * stockout_cost)
        return {
            "total_cost_rp": round(cost_over + cost_short, 0),
            "overstock_cost_rp": round(cost_over, 0),
            "stockout_cost_rp": round(cost_short, 0),
            "leftover_units": round(float(leftover.sum()), 1),
            "shortage_units": round(float(shortage.sum()), 1),
            "fill_rate_pct": round(float(100.0 * (1.0 - shortage.sum() / max(demand.sum(), 1.0))), 3),
        }

    orders_no_ss = order_units(test_pred_4w, 0.0)
    orders_with_ss = order_units(test_pred_4w, safety_factor)

    rng = np.random.default_rng(SEED)
    # Skenario 1: rasio error aktual validation diterapkan ke permintaan test
    demand_val_err = np.maximum(0.0, test_pred_4w * (1.0 + val_ratio_err))
    # Skenario 2: permintaan +10% di atas prediksi
    demand_plus10 = test_pred_4w * 1.10
    # Skenario 3: rata-rata 50 simulasi Monte Carlo dari distribusi rasio error validation
    mc_no_ss = []
    mc_with_ss = []
    for _ in range(50):
        sampled_err = rng.choice(val_ratio_err, size=N_PAIRS, replace=True)
        sim_demand = np.maximum(0.0, test_pred_4w * (1.0 + sampled_err))
        mc_no_ss.append(eval_policy(orders_no_ss, sim_demand)["total_cost_rp"])
        mc_with_ss.append(eval_policy(orders_with_ss, sim_demand)["total_cost_rp"])

    return {
        "newsvendor_critical_ratio": 0.80,
        "safety_factor_pct": round(100.0 * safety_factor, 2),
        "policy_no_safety_stock": {
            "total_order_units": round(float(orders_no_ss.sum()), 0),
            "total_cartons": int(np.round((orders_no_ss / isi_karton).sum())),
            "scenario_val_error": eval_policy(orders_no_ss, demand_val_err),
            "scenario_plus10": eval_policy(orders_no_ss, demand_plus10),
            "mc_50_mean_cost_rp": round(float(np.mean(mc_no_ss)), 0),
        },
        "policy_newsvendor_q80": {
            "total_order_units": round(float(orders_with_ss.sum()), 0),
            "total_cartons": int(np.round((orders_with_ss / isi_karton).sum())),
            "scenario_val_error": eval_policy(orders_with_ss, demand_val_err),
            "scenario_plus10": eval_policy(orders_with_ss, demand_plus10),
            "mc_50_mean_cost_rp": round(float(np.mean(mc_with_ss)), 0),
        },
    }


def main():
    t0 = perf_counter()
    print("1. Membaca dan mengaudit dataset Ritel_Mahasiswa...", flush=True)
    panel, audit = load_and_audit_panel(DATA)

    train_origins = list(range(WARMUP_WEEKS, TRAIN_WEEKS - HORIZON + 1, HORIZON))
    val_origin = TRAIN_WEEKS
    y_val = panel["unit"][val_origin : val_origin + HORIZON].reshape(-1)

    print(
        f"2. Membangun fitur untuk {len(train_origins)} blok training "
        f"({len(train_origins) * HORIZON * N_PAIRS:,} baris) dan blok validation (128.000 baris)...",
        flush=True,
    )
    X_train_full, y_train, full_names = build_training_dataset(panel, train_origins, include_promo=True)
    X_val_full, _ = build_block_features(panel, val_origin, include_promo=True)
    base_indices = [full_names.index(f) for f in BASE_FEATURES]

    hw_info = f"{cpu_name()} ({os.cpu_count()} thread, {NUM_THREADS} utas LightGBM)"
    experiments = {}
    val_preds = {}

    # 1. Baseline 4 pekan terakhir
    st = perf_counter()
    base_4w_pair = panel["unit"][val_origin - 4 : val_origin].mean(axis=0)
    pred_baseline = np.tile(base_4w_pair, HORIZON).astype(np.float64)
    fit_s = round(perf_counter() - st, 3)
    val_preds["Baseline 4 Pekan"] = pred_baseline
    experiments["Baseline 4 Pekan"] = {
        "feature_set": "Rata-rata 4 pekan terakhir per (cabang, produk)",
        "n_features": 1,
        "params": "mean(7, 14, 21, 28 Okt 2024)",
        "train_rows": int(4 * N_PAIRS),
        "metrics": compute_metrics(y_val, pred_baseline),
        "fit_s": fit_s,
        "peak_mib": peak_rss_mib(),
        "hardware": hw_info,
    }
    print(f"   Baseline 4 Pekan: WAPE={experiments['Baseline 4 Pekan']['metrics']['wape']:.4f}%", flush=True)

    # 2. Ridge Regression (Full)
    st = perf_counter()
    ridge_model = fit_ridge(X_train_full, y_train, full_names, alpha=10.0)
    pred_ridge = predict_ridge(ridge_model, X_val_full)
    fit_s = round(perf_counter() - st, 2)
    val_preds["Ridge Regression"] = pred_ridge
    experiments["Ridge Regression"] = {
        "feature_set": "Penuh (tanpa produk_id OHE; log1p target + OHE cabang & kategori)",
        "n_features": len(full_names) - 1,
        "params": "alpha=10.0, solver=cholesky, target=log1p(unit)",
        "train_rows": int(len(y_train)),
        "metrics": compute_metrics(y_val, pred_ridge),
        "fit_s": fit_s,
        "peak_mib": peak_rss_mib(),
        "hardware": hw_info,
    }
    print(f"   Ridge Regression: WAPE={experiments['Ridge Regression']['metrics']['wape']:.4f}% ({fit_s}s)", flush=True)
    del ridge_model
    gc.collect()

    # 3. LightGBM Poisson (Full)
    st = perf_counter()
    lgb_poisson = fit_lgb(X_train_full, y_train, full_names, objective="poisson")
    pred_lgb_poisson = predict_lgb(lgb_poisson, X_val_full)
    fit_s = round(perf_counter() - st, 2)
    val_preds["LightGBM Poisson"] = pred_lgb_poisson
    poisson_gains = lgb_poisson.feature_importance("gain")
    top_features_poisson = [
        {"feature": full_names[i], "gain": round(float(poisson_gains[i]), 1)}
        for i in np.argsort(-poisson_gains)[:12]
    ]
    experiments["LightGBM Poisson"] = {
        "feature_set": "Penuh (riwayat, kalender, harga, promosi)",
        "n_features": len(full_names),
        "params": "objective=poisson, leaves=63, lr=0.05, rounds=400, bin=255, min_leaf=150, cat_smooth=50",
        "train_rows": int(len(y_train)),
        "metrics": compute_metrics(y_val, pred_lgb_poisson),
        "fit_s": fit_s,
        "peak_mib": peak_rss_mib(),
        "hardware": hw_info,
        "top_features": top_features_poisson,
    }
    print(f"   LightGBM Poisson: WAPE={experiments['LightGBM Poisson']['metrics']['wape']:.4f}% ({fit_s}s)", flush=True)
    del lgb_poisson
    gc.collect()

    # 4. Kandidat tambahan: LightGBM Tweedie (Full)
    st = perf_counter()
    lgb_tweedie = fit_lgb(
        X_train_full,
        y_train,
        full_names,
        objective="tweedie",
        extra_params={"tweedie_variance_power": 1.25},
    )
    pred_lgb_tweedie = predict_lgb(lgb_tweedie, X_val_full)
    fit_s = round(perf_counter() - st, 2)
    val_preds["LightGBM Tweedie"] = pred_lgb_tweedie
    tweedie_gains = lgb_tweedie.feature_importance("gain")
    top_features_tweedie = [
        {"feature": full_names[i], "gain": round(float(tweedie_gains[i]), 1)}
        for i in np.argsort(-tweedie_gains)[:12]
    ]
    experiments["LightGBM Tweedie"] = {
        "feature_set": "Penuh (riwayat, kalender, harga, promosi)",
        "n_features": len(full_names),
        "params": "objective=tweedie(p=1.25), leaves=63, lr=0.05, rounds=400, bin=255, min_leaf=150, cat_smooth=50",
        "train_rows": int(len(y_train)),
        "metrics": compute_metrics(y_val, pred_lgb_tweedie),
        "fit_s": fit_s,
        "peak_mib": peak_rss_mib(),
        "hardware": hw_info,
        "top_features": top_features_tweedie,
    }
    print(f"   LightGBM Tweedie: WAPE={experiments['LightGBM Tweedie']['metrics']['wape']:.4f}% ({fit_s}s)", flush=True)
    del lgb_tweedie
    gc.collect()

    # 5. Ablation: LightGBM Poisson (Tanpa Promosi) - hemat RAM dengan melepas X_train_full dahulu
    X_train_base = np.ascontiguousarray(X_train_full[:, base_indices])
    X_val_base = np.ascontiguousarray(X_val_full[:, base_indices])
    del X_train_full, X_val_full
    gc.collect()

    st = perf_counter()
    lgb_nopromo = fit_lgb(X_train_base, y_train, BASE_FEATURES, objective="poisson")
    pred_lgb_nopromo = predict_lgb(lgb_nopromo, X_val_base)
    fit_s = round(perf_counter() - st, 2)
    val_preds["LightGBM Poisson (Tanpa Promo)"] = pred_lgb_nopromo
    experiments["LightGBM Poisson (Tanpa Promo)"] = {
        "feature_set": "Ablasi tanpa kelompok fitur promosi & turunannya",
        "n_features": len(BASE_FEATURES),
        "params": "objective=poisson, leaves=63, lr=0.05, rounds=400, bin=255, min_leaf=150, cat_smooth=50",
        "train_rows": int(len(y_train)),
        "metrics": compute_metrics(y_val, pred_lgb_nopromo),
        "fit_s": fit_s,
        "peak_mib": peak_rss_mib(),
        "hardware": hw_info,
    }
    print(
        f"   LightGBM Poisson (Tanpa Promo): "
        f"WAPE={experiments['LightGBM Poisson (Tanpa Promo)']['metrics']['wape']:.4f}% ({fit_s}s)",
        flush=True,
    )
    del lgb_nopromo, X_train_base, X_val_base, y_train
    gc.collect()

    # Pemilihan model berdasarkan WAPE validation terendah (tanpa melihat test)
    best_by_wape = min(experiments, key=lambda k: experiments[k]["metrics"]["wape"])
    best_by_mae = min(experiments, key=lambda k: experiments[k]["metrics"]["mae"])
    best_by_rmse = min(experiments, key=lambda k: experiments[k]["metrics"]["rmse"])

    base_wape = experiments["Baseline 4 Pekan"]["metrics"]["wape"]
    best_wape = experiments[best_by_wape]["metrics"]["wape"]
    ablation_impact_pp = round(
        experiments["LightGBM Poisson (Tanpa Promo)"]["metrics"]["wape"]
        - experiments["LightGBM Poisson"]["metrics"]["wape"],
        4,
    )
    delta_vs_baseline_pp = round(best_wape - base_wape, 4)

    print(
        f"3. Model terpilih (WAPE terendah): {best_by_wape} (WAPE={best_wape:.4f}%, "
        f"delta vs baseline={delta_vs_baseline_pp:+.4f} pp, dampak ablasi promo={ablation_impact_pp:+.4f} pp)",
        flush=True,
    )

    # Analisis kesalahan pada validation
    error_analysis = analyze_errors(
        panel,
        y_val,
        val_preds["Baseline 4 Pekan"],
        val_preds[best_by_wape],
    )

    # 4. Refit final dengan seluruh 152 pekan (train + validation sampai 1 Desember 2024)
    print("4. Refit model terpilih dengan seluruh 152 pekan (train + validation)...", flush=True)
    refit_origins = list(range(WARMUP_WEEKS, TRAIN_WEEKS + VAL_WEEKS - HORIZON + 1, HORIZON))
    use_promo = best_by_wape != "LightGBM Poisson (Tanpa Promo)"
    X_refit, y_refit, refit_names = build_training_dataset(panel, refit_origins, include_promo=use_promo)
    X_test, _ = build_block_features(panel, TRAIN_WEEKS + VAL_WEEKS, include_promo=use_promo)

    st = perf_counter()
    if best_by_wape == "LightGBM Poisson":
        final_model = fit_lgb(X_refit, y_refit, refit_names, objective="poisson")
        test_pred = predict_lgb(final_model, X_test)
    elif best_by_wape == "LightGBM Tweedie":
        final_model = fit_lgb(
            X_refit,
            y_refit,
            refit_names,
            objective="tweedie",
            extra_params={"tweedie_variance_power": 1.25},
        )
        test_pred = predict_lgb(final_model, X_test)
    elif best_by_wape == "LightGBM Poisson (Tanpa Promo)":
        final_model = fit_lgb(X_refit, y_refit, refit_names, objective="poisson")
        test_pred = predict_lgb(final_model, X_test)
    elif best_by_wape == "Ridge Regression":
        final_model = fit_ridge(X_refit, y_refit, refit_names, alpha=10.0)
        test_pred = predict_ridge(final_model, X_test)
    else:
        test_pred = np.tile(panel["unit"][TRAIN_WEEKS : TRAIN_WEEKS + VAL_WEEKS].mean(axis=0), HORIZON)
    refit_s = round(perf_counter() - st, 2)
    del X_refit, X_test
    gc.collect()
    print(f"   Refit selesai ({len(y_refit):,} baris, {refit_s}s).", flush=True)

    # Simpan dan validasi prediksi_regresi.csv di akar repo
    submission_stats = write_submission(panel, test_pred, ROOT / "prediksi_regresi.csv")
    print(f"5. prediksi_regresi.csv tersimpan dan lulus pemeriksaan check.py!", flush=True)

    # 5. Tantangan opsional restock (dijalankan terpisah SETELAH prediksi final dikunci)
    print("6. Menjalankan simulasi tantangan opsional restock (stok.csv)...", flush=True)
    restock = run_restock_challenge(panel, y_val, val_preds[best_by_wape], test_pred, DATA)

    summary = {
        "seed": SEED,
        "cpu": cpu_name(),
        "system": platform.system(),
        "python": platform.python_version(),
        "hardware": hw_info,
        "packages": {
            "numpy": np.__version__,
            "lightgbm": lgb.__version__,
        },
        "audit": audit,
        "feature_groups": {
            "base_count": len(BASE_FEATURES),
            "promo_count": len(PROMO_FEATURES),
            "full_count": len(FULL_FEATURES),
            "base_features": BASE_FEATURES,
            "promo_features": PROMO_FEATURES,
        },
        "training_design": {
            "warmup_weeks": WARMUP_WEEKS,
            "train_blocks": len(train_origins),
            "train_origins_first": str(panel["dates"][train_origins[0]]),
            "train_origins_last": str(panel["dates"][train_origins[-1]]),
            "refit_blocks": len(refit_origins),
            "refit_rows": int(len(y_refit)),
            "refit_s": refit_s,
            "sampling": "Tanpa sampling (seluruh 24 blok 4-pekan non-overlapping = 3.072.000 baris untuk validasi; 25 blok = 3.200.000 baris untuk refit final).",
        },
        "experiments": experiments,
        "selection": {
            "primary_metric": "WAPE",
            "best_by_wape": best_by_wape,
            "best_by_mae": best_by_mae,
            "best_by_rmse": best_by_rmse,
            "rmse_changes_winner": best_by_rmse != best_by_wape,
            "delta_vs_baseline_pp": delta_vs_baseline_pp,
            "ablation_promo_impact_pp": ablation_impact_pp,
        },
        "error_analysis": error_analysis,
        "submission": submission_stats,
        "restock_challenge": restock,
        "peak_mib": peak_rss_mib(),
        "seconds": round(perf_counter() - t0, 2),
    }

    (HERE / "hasil.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Selesai seluruh pipeline ritel dalam {summary['seconds']} detik (peak {summary['peak_mib']} MiB).", flush=True)


if __name__ == "__main__":
    main()
