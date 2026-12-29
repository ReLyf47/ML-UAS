"""Uji ringkas tanpa fitting. Jalankan python code/fraud/test_fraud.py."""
import numpy as np

from run import DAYS, KEEP, SIGNALS, feature_sets, linear_input, matrix, predict, ranking

assert list(ranking(np.array([12, 3, 7]), np.array([.5, .5, .9]))) == [2, 1, 0]
assert DAYS == {"train": (1, 160), "validation": (161, 180), "test": (181, 200)}
base, account, wide = feature_sets()
assert len(set(wide)) == len(wide) == 187
assert len(base) == 83 and len(account) == 147
assert all(not k.startswith(("acct_", "dev_", "shop_")) for k in base)

data = {k: np.array([0, 0]) for k in base + ["day"]}
data["signal_01"] = np.array([-1, 0])
data["amount_rp"] = np.array([100, 100])
data["reference_amount_rp"] = np.array([50, 50])
values = matrix(data, ["amount_vs_account"] + SIGNALS)
assert np.isnan(values[0, 1]) and values[1, 1] == 0 and values[0, 0] == 2
assert linear_input(values)[:, -16].tolist() == [1, 0]


class Dummy:
    def predict_proba(self, x):
        return np.array([[1, 0], [.5, .5], [0, 1]])


np.testing.assert_allclose(predict(Dummy(), values), [0, KEEP / (1 + KEEP), 1])
print("OK: fitur, waktu, sinyal -1, koreksi probabilitas dan pemecahan seri")
