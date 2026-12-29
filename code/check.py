"""Periksa berkas yang benar-benar ditulis, termasuk duplikat dan seluruh ID."""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "fraud": ("Fraud", "prediksi_klasifikasi.csv", ["event_id", "probability"], 500_000),
    "ritel": ("Ritel", "prediksi_regresi.csv", ["id", "unit"], 128_000),
    "segmentasi": ("Segmentasi", "cluster.csv", ["customer_id", "cluster"], 500_000),
}


def check(task, path=None):
    dataset, filename, header, count = TASKS[task]
    template = ROOT / "RAW" / f"{dataset}_Mahasiswa" / "sample_submission.csv"
    with template.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        if next(rows) != header:
            raise ValueError(f"Header template {dataset} berubah")
        ids = {key for key, _ in rows}
    if len(ids) != count or "" in ids:
        raise ValueError(f"ID template {dataset} tidak lengkap")
    labels = set()
    noise = 0
    with (path or ROOT / filename).open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        if next(rows) != header:
            raise ValueError(f"Header {filename} salah")
        for i, row in enumerate(rows, 2):
            if len(row) != 2 or row[0] not in ids or not row[1].strip():
                raise ValueError(f"{filename}:{i} format/ID salah atau berulang")
            ids.remove(row[0])
            if task == "segmentasi":
                label = int(row[1])
                if not -1 <= label <= 9999:
                    raise ValueError(f"Label di luar batas pada baris {i}")
                if label == -1:
                    noise += 1
                else:
                    labels.add(label)
            else:
                x = float(row[1])
                if not math.isfinite(x) or x < 0 or (task == "fraud" and x > 1):
                    raise ValueError(f"Prediksi di luar batas pada baris {i}")
    if ids:
        raise ValueError(f"{filename} kehilangan {len(ids)} ID")
    if task == "segmentasi" and (not 2 <= len(labels) <= 30 or noise > count // 10):
        raise ValueError("Jumlah segmen atau noise di luar batas")
    print(f"{filename} lulus pemeriksaan {count:,} ID dan nilai", flush=True)


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or TASKS:
        check(name)
