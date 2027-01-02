"""Pengujian otomatis anti-leakage, metrik, dan ablasi untuk modul ritel."""

from __future__ import annotations

import datetime as dt
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "ritel"))
import run as ritel  # noqa: E402


def _make_synthetic_panel(seed: int = 2027) -> dict:
    """Bangun panel sintetis ukuran penuh (156 pekan x 32.000 pasangan) untuk uji cepat."""
    rng = np.random.default_rng(seed)
    dates = [dt.date(2022, 1, 3) + dt.timedelta(days=7 * i) for i in range(ritel.TOTAL_WEEKS)]
    unit = rng.integers(0, 80, size=(ritel.TRAIN_WEEKS + ritel.VAL_WEEKS, ritel.N_PAIRS)).astype(np.float32)
    harga = rng.integers(10000, 100000, size=(ritel.TOTAL_WEEKS, ritel.N_PAIRS)).astype(np.float32)
    diskon = rng.choice([0, 0, 0, 10, 20], size=(ritel.TOTAL_WEEKS, ritel.N_PAIRS)).astype(np.float32)
    pajangan = rng.integers(0, 2, size=(ritel.TOTAL_WEEKS, ritel.N_PAIRS)).astype(np.uint8)
    acara = rng.integers(0, 2, size=(ritel.TOTAL_WEEKS, ritel.N_PAIRS)).astype(np.uint8)
    cabang_id = np.repeat(np.arange(ritel.N_STORES, dtype=np.int16), ritel.N_PRODUCTS)
    produk_id = np.tile(np.arange(ritel.N_PRODUCTS, dtype=np.int16), ritel.N_STORES)
    kategori_id = (produk_id % 6).astype(np.int8)
    return {
        "dates": dates,
        "cabang_list": [f"C{i + 1:02d}" for i in range(ritel.N_STORES)],
        "produk_list": [f"P{i:05d}" for i in range(ritel.N_PRODUCTS)],
        "kategori_list": ["Dapur", "Dekorasi", "Hadiah", "Kamar", "Meja", "Penyimpanan"],
        "cabang_id": cabang_id,
        "produk_id": produk_id,
        "kategori_id": kategori_id,
        "unit": unit,
        "harga": harga,
        "diskon": diskon,
        "pajangan": pajangan,
        "acara": acara,
    }


class TestRitelAntiLeakageAndMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (ritel.DATA / "train.csv").exists():
            cls.panel, _ = ritel.load_and_audit_panel(ritel.DATA)
            cls.using_real_data = True
        else:
            cls.panel = _make_synthetic_panel()
            cls.using_real_data = False

    def _assert_block_no_leakage(self, origin: int):
        """Ubah dan hapus seluruh unit pada blok target [origin..origin+3]; fitur harus identik."""
        X_orig, names_orig = ritel.build_block_features(self.panel, origin, include_promo=True)
        X_base_orig, _ = ritel.build_block_features(self.panel, origin, include_promo=False)

        # Mutasi 1: nolkan seluruh target unit pada blok target dan sesudahnya
        mutated_zero = dict(self.panel)
        u_zero = self.panel["unit"].copy()
        u_zero[origin:] = 0.0
        mutated_zero["unit"] = u_zero

        X_zero, names_zero = ritel.build_block_features(mutated_zero, origin, include_promo=True)
        X_base_zero, _ = ritel.build_block_features(mutated_zero, origin, include_promo=False)
        self.assertEqual(names_orig, names_zero)
        np.testing.assert_array_equal(X_orig, X_zero)
        np.testing.assert_array_equal(X_base_orig, X_base_zero)

        # Mutasi 2: isi nilai ekstrem / NaN pada seluruh target unit blok target dan sesudahnya
        mutated_nan = dict(self.panel)
        u_nan = self.panel["unit"].copy()
        u_nan[origin:] = np.nan
        mutated_nan["unit"] = u_nan

        X_nan, _ = ritel.build_block_features(mutated_nan, origin, include_promo=True)
        np.testing.assert_array_equal(X_orig, X_nan)

        # Mutasi 3: acak nilai ekstrem pada blok target
        mutated_big = dict(self.panel)
        u_big = self.panel["unit"].copy()
        u_big[origin:] = 999_999.0
        mutated_big["unit"] = u_big

        X_big, _ = ritel.build_block_features(mutated_big, origin, include_promo=True)
        np.testing.assert_array_equal(X_orig, X_big)

    def test_no_leakage_training_block(self):
        """Blok training (origin=100) tidak boleh bocor dari target unit blok tersebut."""
        self._assert_block_no_leakage(origin=100)

    def test_no_leakage_validation_november_block(self):
        """Blok validation November (origin=148) tidak boleh bocor dari unit November."""
        self._assert_block_no_leakage(origin=ritel.TRAIN_WEEKS)

    def test_ablation_removes_all_promo_features(self):
        """Pastikan ablasi tanpa promosi tidak menyertakan fitur diskon, pajangan, acara, atau turunannya."""
        promo_keywords = ("diskon", "promo", "pajangan", "acara", "efektif")
        for feat in ritel.BASE_FEATURES:
            for kw in promo_keywords:
                self.assertNotIn(kw, feat.lower(), f"Fitur promosi bocor ke BASE_FEATURES: {feat}")
        self.assertNotIn("id", ritel.FULL_FEATURES)
        self.assertNotIn("stok_awal", ritel.FULL_FEATURES)
        self.assertNotIn("isi_karton", ritel.FULL_FEATURES)

    def test_metrics_wape_mae_rmse_and_zero_actual(self):
        actual = np.array([10.0, 20.0, 0.0, 70.0])
        pred = np.array([12.0, 15.0, 3.0, 70.0])
        m = ritel.compute_metrics(actual, pred)
        # abs errors: 2 + 5 + 3 + 0 = 10; actual sum = 100 -> WAPE = 10.0%, MAE = 2.5
        self.assertAlmostEqual(m["wape"], 10.0, places=4)
        self.assertAlmostEqual(m["mae"], 2.5, places=4)
        self.assertAlmostEqual(m["rmse"], np.sqrt((4 + 25 + 9 + 0) / 4), places=4)

        # Total penjualan aktual nol -> WAPE tidak terdefinisi (None), MAE tetap terhitung
        m_zero = ritel.compute_metrics(np.array([0.0, 0.0]), np.array([1.5, 0.5]))
        self.assertIsNone(m_zero["wape"])
        self.assertAlmostEqual(m_zero["mae"], 1.0, places=4)

    def test_metrics_rejects_negative_predictions(self):
        with self.assertRaises(AssertionError):
            ritel.compute_metrics(np.array([10.0, 5.0]), np.array([-0.1, 5.0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
