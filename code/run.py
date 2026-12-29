"""Jalankan setiap bagian secara berurutan agar memori dilepas antarproses."""

import argparse
import subprocess
import sys

from pypdf import PdfWriter

from check import ROOT, TASKS, check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--laporan", action="store_true", help="Gunakan hasil eksperimen tersimpan")
    args = parser.parse_args()
    report = PdfWriter()
    for name in TASKS:
        folder = ROOT / "code" / name
        if not (folder / "run.py").exists():
            print(f"Bagian {name} belum tersedia", flush=True)
            continue
        if not args.laporan:
            subprocess.run([sys.executable, folder / "run.py"], cwd=ROOT, check=True)
        check(name)
        subprocess.run([sys.executable, folder / "report.py"], cwd=ROOT, check=True)
        report.append(folder / "bagian.pdf")
    if not len(report.pages):
        raise RuntimeError("Belum ada laporan")
    report.write(ROOT / "laporan.pdf")


if __name__ == "__main__":
    main()
