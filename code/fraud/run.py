"""Deteksi fraud. Jalankan dari root dengan python code/fraud/run.py."""

import csv
import json
import os
import platform
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check import ROOT, check

DATA = ROOT / "RAW" / "Fraud_Mahasiswa"
SEED = 2027
KEEP = 0.05
DAYS = {"train": (1, 160), "validation": (161, 180), "test": (181, 200)}
SIGNALS = [f"signal_{i:02}" for i in range(1, 17)]
NOMINAL = set("""weekday channel transaction_type funding_source currency checkout_mode
auth_method region origin_app home_region language preferred_channel account_group
membership merchant_category merchant_region merchant_segment merchant_group provider
os browser brand network_type network_zone entry_point""".split())


def feature_sets():
    with (DATA / "fitur.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = [r["feature"] for r in rows]
    assert len(set(names)) == len(names) == 512
    assert not set(names) & {"event_id", "is_fraud", "account_id", "device_id",
                              "merchant_id", "day", "second"}
    base = [r["feature"] for r in rows if not r["group"].startswith("Riwayat")]
    assert len(base) == 80 and NOMINAL.issubset(base)
    base += ["amount_vs_account", "amount_vs_basket", "channel_change"]
    account = [n for n in names if n.startswith(("acct_7d_", "acct_30d_"))]
    account += [f"acct_{d}d_{s}" for d in (1, 3, 14, 90)
                for s in ("txn", "value_k", "large", "new_device")]
    context = [f"{entity}_{d}d_{s}" for entity in ("dev", "shop")
               for d in (1, 7, 30, 90)
               for s in ("txn", "value_k", "large", "new_device", "new_account")]
    return base, base + account, base + account + context


def days(split, columns, audit):
    first, last = DAYS[split]
    labels = [] if split == "test" else ["is_fraud"]
    missing = np.zeros(len(SIGNALS), dtype=int)
    fraud = 0
    expected = first
    for part in range((first - 1) // 10 + 1, last // 10 + 1):
        with pq.ParquetFile(DATA / split / f"part-{part:03}.parquet") as pf:
            assert pf.metadata.num_rows == 250_000
            assert ("is_fraud" in pf.schema_arrow.names) == bool(labels)
            read = [n for n in columns if n in pf.schema_arrow.names]
            batches = pf.iter_batches(25_000, columns=read + ["event_id", "day", "second"] + labels,
                                      use_threads=False)
            for batch in batches:
                x = {n: batch.column(n).to_numpy() for n in batch.schema.names}
                assert batch.num_rows == 25_000 and np.all(x["day"] == expected)
                assert np.all(x["second"][1:] >= x["second"][:-1])
                assert all(c.null_count == 0 for c in batch.columns)
                if labels:
                    assert np.isin(x["is_fraud"], (0, 1)).all()
                    fraud += int(x["is_fraud"].sum())
                    for j, name in enumerate(SIGNALS):
                        v = x[name]
                        assert v.min() >= -1 and v.max() <= 100
                        missing[j] += np.count_nonzero(v == -1)
                yield expected, x
                expected += 1
    assert expected == last + 1
    if labels:
        audit[split] = dict(n=(last - first + 1) * 25_000, fraud=fraud,
                            missing=dict(zip(SIGNALS, missing.tolist())))


def matrix(x, names, mask=slice(None)):
    x["amount_vs_account"] = x["amount_rp"] / np.maximum(x["reference_amount_rp"], 1)
    x["amount_vs_basket"] = x["amount_rp"] / np.maximum(x["basket_ref_rp"], 1)
    x["channel_change"] = x["channel"] != x["preferred_channel"]
    a = np.empty((len(x["day"][mask]), len(names)), dtype=np.float32)
    for j, n in enumerate(names):
        a[:, j] = x[n][mask]
        if n in SIGNALS:
            a[a[:, j] == -1, j] = np.nan
    return a


def sample(folder, names, audit):
    rng = np.random.default_rng(SEED)
    target = []
    path = folder / "train.f32"
    with path.open("wb") as f:
        for day, x in days("train", names, audit):
            y = x["is_fraud"]
            keep = (y == 1) | (rng.random(len(y)) < KEEP)
            matrix(x, names, keep).tofile(f)
            target.append(y[keep])
            if day % 40 == 0:
                print("Selesai membaca hari", day, flush=True)
    y = np.concatenate(target)
    assert y.sum() == audit["train"]["fraud"]
    return np.memmap(path, mode="r", dtype="float32", shape=(len(y), len(names))), y


def linear_input(a):
    # Sinyal kosong memperoleh titik tengah skala, ditambah satu indikator per sinyal.
    blank = np.isnan(a)
    return np.column_stack((np.log1p(np.where(blank, 50, a)), blank[:, -len(SIGNALS):]))


def fit(x, y, names, linear):
    if linear:
        model = make_pipeline(StandardScaler(), LogisticRegression(alpha=1, max_iter=300))
        return model.fit(linear_input(x), y)
    params = dict(objective="binary", num_leaves=24, learning_rate=0.06, max_bin=63,
                  min_data_in_leaf=120, lambda_l2=3, feature_fraction=0.85,
                  seed=SEED, num_threads=4, deterministic=True, force_col_wise=True, verbosity=-1)
    train = lgb.Dataset(x, label=y, feature_name=names,
                        categorical_feature=[n for n in names if n in NOMINAL])
    return lgb.train(params, train, num_boost_round=160)


def predict(model, x):
    if isinstance(model, lgb.Booster):
        q = model.predict(x, num_threads=4)
    else:
        q = model.predict_proba(linear_input(x))[:, 1]
    # Pengambilan sampel hanya menipiskan kelas negatif. Kembalikan odds populasi.
    p = KEEP * q / (1 - q + KEEP * q)
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
    return p


def rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 1024), 1)


def train_candidates(a, y, base, account, wide, results):
    models = {}
    numeric = [n for n in base if n not in NOMINAL and n not in SIGNALS] + SIGNALS
    for key, names in [("Logit", numeric), ("Dasar", base), ("Akun", account),
                       ("Luas", wide), ("Ringkas", None)]:
        if names is None:
            gains = models["Luas"][0].feature_importance("gain")
            results["Luas"]["positive_gain"] = int(np.count_nonzero(gains > 0))
            names = [wide[i] for i in np.argsort(-gains, kind="stable")[:80]]
        indices = [wide.index(n) for n in names]
        start = perf_counter()
        x = a[:, :len(indices)] if names == wide[:len(indices)] else a[:, indices]
        model = fit(x, y, names, key == "Logit")
        elapsed = round(perf_counter() - start, 2)
        models[key] = model, indices
        results[key] = dict(features=names, fit_s=elapsed, peak_mib=rss())
        count = len(names) + (len(SIGNALS) if key == "Logit" else 0)
        print(key, count, "fitur, fit", elapsed, "detik", rss(), "MiB", flush=True)
    return models


def ranking(ids, p):
    return np.lexsort((ids, -p))


def validate(models, wide, audit, results):
    labels, scores = [], {k: [] for k in models}
    daily = {k: [] for k in models}
    examples = {}
    for day, x in days("validation", wide, audit):
        a = matrix(x, wide)
        y, ids = x["is_fraud"], x["event_id"]
        labels.append(y)
        for key, (model, idx) in models.items():
            p = predict(model, a[:, idx])
            scores[key].append(p)
            order = ranking(ids, p)
            hits = y[order].cumsum()
            daily[key].append(dict(day=day, fraud=int(hits[-1]), top100=int(hits[99]),
                                   top250=int(hits[249]), top500=int(hits[499]),
                                   expected=float(p[order[:250]].sum()), cutoff=float(p[order[249]])))
            # Dua sisi batas pada hari yang sama, dengan jarak peringkat terpendek.
            fp = np.flatnonzero(y[order[:250]] == 0)
            fn = np.flatnonzero(y[order[250:]] == 1) + 250
            if len(fp) and len(fn):
                gap = int(fn[0] - fp[-1])
                if key not in examples or gap < examples[key][0]:
                    pair = []
                    for pos in (fp[-1], fn[0]):
                        i = order[pos]
                        case = dict(day=day, rank=int(pos + 1), event_id=int(ids[i]),
                                    probability=float(p[i]), fraud=int(y[i]),
                                    amount=int(x["amount_rp"][i]), guest=int(x["guest_device"][i]),
                                    location_match=int(x["account_location_match"][i]))
                        pair.append((case, a[i, idx].copy()))
                    examples[key] = gap, pair
    y = np.concatenate(labels)
    for k in models:
        p = np.concatenate(scores[k])
        total = sum(r["top250"] for r in daily[k])
        results[k].update(tp=total, precision=total / 5000, recall=total / int(y.sum()),
                          ap=float(average_precision_score(y, p)), loss=float(log_loss(y, p)),
                          mean_p=float(p.mean()), daily=daily[k])
        print(k, "TP", total, "AP", results[k]["ap"], flush=True)
    best = max(models, key=lambda k: (results[k]["tp"], results[k]["ap"]))
    winner = models[best][0]
    cases = []
    for case, row in examples[best][1]:
        if isinstance(winner, lgb.Booster):
            impact = winner.predict(row[None, :], pred_contrib=True, num_threads=1)[0, :-1]
            names = results[best]["features"]
        else:
            impact = winner[0].transform(linear_input(row[None, :]))[0] * winner[1].coef_[0]
            names = results[best]["features"] + [s + "_NA" for s in SIGNALS]
            row = np.append(row, np.isnan(row[-len(SIGNALS):]))
        case["drivers"] = [
            dict(feature=names[j], value=None if np.isnan(row[j]) else float(row[j]),
                 impact=float(impact[j]))
            for j in (np.argmax(impact), np.argmin(impact))]
        cases.append(case)
    return best, cases


def submit(winner, wide):
    model, indices = winner
    path = ROOT / "prediksi_klasifikasi.csv"
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["event_id", "probability"])
        for _, x in days("test", wide, {}):
            p = predict(model, matrix(x, wide)[:, indices])
            writer.writerows(zip(x["event_id"], p))
    check("fraud", temp)
    temp.replace(path)


def main():
    start = perf_counter()
    base, account, wide = feature_sets()
    audit, results = {}, {}
    with TemporaryDirectory() as temp:
        a, y = sample(Path(temp), wide, audit)
        print("Sampel latih", a.shape, "fraud", int(y.sum()), flush=True)
        models = train_candidates(a, y, base, account, wide, results)
        del a
    best, cases = validate(models, wide, audit, results)
    print("Terpilih", best, flush=True)
    submit(models[best], wide)
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text()
                   .splitlines() if line.startswith("model name"))
    summary = dict(seed=SEED, keep=KEEP, sample_n=len(y), cpu=cpu, system=platform.system(),
                   python=platform.python_version(), audit=audit, models=results, best=best,
                   cases=cases, peak_mib=rss(), seconds=round(perf_counter() - start, 2))
    (HERE / "hasil.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
