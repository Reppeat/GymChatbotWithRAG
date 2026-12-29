#!/usr/bin/env python3
"""
run_all_experiments.py
Auto-run semua 15 eksperimen RAG secara berurutan tanpa intervensi manual.

Install dulu:
    pip install nbformat nbconvert jupyter

Usage:
    python run_all_experiments.py
    python run_all_experiments.py --start 5   # mulai dari eksperimen 5
    python run_all_experiments.py --start 5 --end 10  # hanya eksperimen 5-10
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Konfigurasi ───────────────────────────────────────────────────────────────
NOTEBOOK_PATH = "rag_gym_ragas_skripsi_1(testingv2).ipynb" # ← sesuaikan nama notebook
TOTAL_EXP     = 15
LOG_FILE      = "run_all_experiments.log"
# ─────────────────────────────────────────────────────────────────────────────


def log(msg: str):
    timestamp = datetime.now().strftime("%H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def set_experiment_number(notebook_path: str, nomor: int):
    """Ubah NOMOR_EKSPERIMEN di cell pertama notebook."""
    import nbformat
    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    for cell in nb.cells:
        if cell.cell_type == "code" and "NOMOR_EKSPERIMEN" in cell.source:
            # Ganti baris NOMOR_EKSPERIMEN
            lines = cell.source.split("\n")
            new_lines = []
            for line in lines:
                if line.strip().startswith("NOMOR_EKSPERIMEN"):
                    new_lines.append(f"NOMOR_EKSPERIMEN = {nomor}  # ← auto-set")
                else:
                    new_lines.append(line)
            cell.source = "\n".join(new_lines)
            break

    with open(notebook_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)


def run_notebook(notebook_path: str, timeout: int = 7200) -> bool:
    """Jalankan notebook menggunakan jupyter nbconvert."""
    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook",
        "--execute",
        "--inplace",
        f"--ExecutePreprocessor.timeout={timeout}",
        "--ExecutePreprocessor.kernel_name=python3",
        notebook_path,
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout + 60,
        )
        if result.returncode == 0:
            return True
        else:
            log(f"❌ Error output: {result.stderr[-500:]}")
            return False
    except subprocess.TimeoutExpired:
        log(f"❌ Timeout setelah {timeout} detik")
        return False
    except Exception as e:
        log(f"❌ Exception: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1, help="Mulai dari eksperimen ke-N")
    parser.add_argument("--end",   type=int, default=TOTAL_EXP, help="Selesai di eksperimen ke-N")
    args = parser.parse_args()

    start_exp = args.start
    end_exp   = min(args.end, TOTAL_EXP)

    if not Path(NOTEBOOK_PATH).exists():
        print(f"❌ Notebook tidak ditemukan: {NOTEBOOK_PATH}")
        print(f"   Pastikan script ini ada di folder yang sama dengan notebook!")
        sys.exit(1)

    log(f"🚀 Auto-run eksperimen {start_exp} sampai {end_exp}")
    log(f"   Notebook: {NOTEBOOK_PATH}")
    log("=" * 60)

    results = []
    start_total = time.time()

    for nomor in range(start_exp, end_exp + 1):
        log(f"\n▶  EKSPERIMEN {nomor}/{end_exp} dimulai...")
        start_eks = time.time()

        # Set nomor eksperimen di notebook
        try:
            set_experiment_number(NOTEBOOK_PATH, nomor)
            log(f"   ✅ NOMOR_EKSPERIMEN = {nomor} sudah di-set")
        except Exception as e:
            log(f"   ❌ Gagal set nomor eksperimen: {e}")
            results.append({"nomor": nomor, "status": "failed_setup"})
            continue

        # Jalankan notebook
        log(f"   ⏳ Menjalankan notebook... (timeout 2 jam)")
        success = run_notebook(NOTEBOOK_PATH, timeout=7200)
        elapsed = round(time.time() - start_eks, 1)

        if success:
            log(f"   ✅ Eksperimen {nomor} selesai ({elapsed}s = {elapsed/60:.1f} menit)")
            results.append({"nomor": nomor, "status": "success", "time": elapsed})
        else:
            log(f"   ❌ Eksperimen {nomor} GAGAL ({elapsed}s)")
            results.append({"nomor": nomor, "status": "failed", "time": elapsed})

        # Jeda 30 detik antar eksperimen supaya memory bersih
        if nomor < end_exp:
            log(f"   ⏳ Jeda 30 detik sebelum eksperimen berikutnya...")
            time.sleep(30)

    # Ringkasan
    total_time = round(time.time() - start_total, 1)
    success_count = sum(1 for r in results if r["status"] == "success")
    failed_count  = sum(1 for r in results if r["status"] != "success")

    log("\n" + "=" * 60)
    log(f"✅ SELESAI! {success_count}/{len(results)} eksperimen berhasil")
    log(f"⏱  Total waktu: {total_time}s ({total_time/3600:.1f} jam)")
    log("=" * 60)

    if failed_count > 0:
        log("\n❌ Eksperimen yang gagal:")
        for r in results:
            if r["status"] != "success":
                log(f"   - Eksperimen {r['nomor']}: {r['status']}")

    log(f"\n📋 Detail hasil:")
    for r in results:
        status = "✅" if r["status"] == "success" else "❌"
        waktu  = f"{r.get('time', 0)/60:.1f} menit" if "time" in r else "-"
        log(f"   {status} Eks {r['nomor']:2d} — {waktu}")

    log(f"\n📝 Log tersimpan di: {LOG_FILE}")


if __name__ == "__main__":
    main()
