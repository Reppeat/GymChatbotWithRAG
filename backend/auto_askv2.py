#!/usr/bin/env python3
"""
Auto Ask — GymBot RAG (Mistral-7B)
Otomasi browser menggunakan Playwright untuk mengirim pertanyaan
evaluasi secara berurutan ke chatbot, lalu menyimpan hasilnya.
Nilai RAGAS diambil langsung dari network response backend (akurat).

Install dulu (sekali saja):
    pip install playwright
    playwright install chromium

Usage:
    python auto_ask.py
"""

import asyncio
import csv
import json
import os
import time
from datetime import datetime
from playwright.async_api import async_playwright

# ── Konfigurasi ───────────────────────────────────────────────────────────────
URL = "http://localhost:3000"

QUESTIONS_FILES = [
    "eval_questions.txt",         # 40 pertanyaan dari dokumen resmi
    "eval_questions_custom.txt",  # 10 pertanyaan simpel buatan sendiri
]


def load_questions(filepaths: list) -> list:
    """Baca pertanyaan dari beberapa file .txt, skip komentar dan baris kosong."""
    questions = []
    for filepath in filepaths:
        if not os.path.exists(filepath):
            print(f"⚠️  File tidak ditemukan: {filepath} — dilewati")
            continue
        source = os.path.basename(filepath)
        count_before = len(questions)
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    questions.append({"question": line, "source": source})
        loaded = len(questions) - count_before
        print(f"📄 {filepath}: {loaded} pertanyaan dimuat")
    return questions


# ── Helper functions ──────────────────────────────────────────────────────────

async def is_loading_visible(page):
    """Cek apakah masih ada indikator loading (animasi titik-titik) di chat."""
    return await page.evaluate("""() => {
        const dots = document.querySelectorAll('.animate-bounce');
        return dots.length > 0;
    }""")


async def type_and_send(page, question: str, timeout: int = 180) -> bool:
    """Ketik pertanyaan ke textarea dan tekan Enter."""
    try:
        textarea = page.locator('textarea').first
        await textarea.click()
        await textarea.fill("")
        await asyncio.sleep(0.2)
        await textarea.fill(question)
        await asyncio.sleep(0.3)
        await textarea.press("Enter")
        return await wait_for_response(page, timeout)
    except Exception as e:
        print(f"  ❌ Gagal mengetik pertanyaan: {e}")
        return False


async def wait_for_response(page, timeout: int = 180) -> bool:
    """Tunggu sampai loading indicator hilang (jawaban selesai di-generate)."""
    start = time.time()
    # Tunggu loading muncul dulu (maks 10 detik)
    while time.time() - start < 10:
        if await is_loading_visible(page):
            break
        await asyncio.sleep(0.3)
    # Tunggu loading selesai
    while time.time() - start < timeout:
        if not await is_loading_visible(page):
            await asyncio.sleep(1)
            return True
        await asyncio.sleep(0.5)
    return False


# ── Main ──────────────────────────────────────────────────────────────────────

async def main():
    questions = load_questions(QUESTIONS_FILES)
    if not questions:
        print("❌ Tidak ada pertanyaan yang berhasil dimuat!")
        return

    print(f"\n🚀 Memulai otomasi {len(questions)} pertanyaan ke GymBot...")
    print(f"📌 URL: {URL}")

    output_dir = os.path.join(os.getcwd(), "gymbot_autoask_results")
    os.makedirs(output_dir, exist_ok=True)

    results = []

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            channel="msedge",
            headless=False,
            args=["--start-maximized"],
        )
        context = await browser.new_context(no_viewport=True)
        page    = await context.new_page()

        # ── Intercept response dari backend FastAPI ───────────────────────────
        latest_eval = {}

        async def handle_response(response):
            if "localhost:8000/chat" in response.url:
                try:
                    data = await response.json()
                    eval_result = data.get("eval_result") or {}
                    latest_eval["faithfulness"]       = eval_result.get("faithfulness")
                    latest_eval["response_relevancy"] = eval_result.get("response_relevancy")
                    latest_eval["context_precision"]  = eval_result.get("context_precision")
                    latest_eval["eval_time"]          = eval_result.get("eval_time")
                except Exception:
                    pass

        page.on("response", handle_response)
        # ─────────────────────────────────────────────────────────────────────

        print("🌐 Membuka halaman GymBot...")
        await page.goto(URL, wait_until="networkidle")
        await asyncio.sleep(2)

        print("\n" + "=" * 60)
        print("  ⚠️  PENTING — Sebelum lanjut, pastikan:")
        print("  1. Toggle 'Evaluasi ON' sudah aktif di sidebar")
        print("  2. Parameter chunk_size/overlap/top_k sudah sesuai")
        print("=" * 60)
        input("\nTekan Enter jika sudah siap...\n")

        success     = 0
        fail        = 0
        start_total = time.time()

        for i, item in enumerate(questions, 1):
            q      = item["question"]
            source = item["source"]

            print(f"\n📝 [{i:02d}/{len(questions)}] [{source}]")
            print(f"   {q[:65]}...")

            # Reset latest_eval sebelum kirim pertanyaan baru
            latest_eval.clear()
            start = time.time()

            ok      = await type_and_send(page, q, timeout=180)
            elapsed = round(time.time() - start, 1)

            if ok:
                success += 1
                f = latest_eval.get("faithfulness")
                r = latest_eval.get("response_relevancy")
                p = latest_eval.get("context_precision")
                e = latest_eval.get("eval_time")

                print(f"  ✅ Selesai ({elapsed}s)")
                print(f"     Faith : {f:.4f if f is not None else 'N/A'}" if f is not None else "     Faith : N/A")
                print(f"     Relev : {r:.4f}" if r is not None else "     Relev : N/A")
                print(f"     Prec  : {p:.4f}" if p is not None else "     Prec  : N/A")
                print(f"     Eval  : {e}s")

                results.append({
                    "no"                : i,
                    "source"            : source,
                    "question"          : q,
                    "status"            : "ok",
                    "response_time_sec" : elapsed,
                    "faithfulness"      : round(f, 4) if f is not None else None,
                    "response_relevancy": round(r, 4) if r is not None else None,
                    "context_precision" : round(p, 4) if p is not None else None,
                    "eval_time_sec"     : e,
                })
            else:
                fail += 1
                print(f"  ⚠️  Timeout/Gagal ({elapsed}s)")
                results.append({
                    "no"                : i,
                    "source"            : source,
                    "question"          : q,
                    "status"            : "timeout",
                    "response_time_sec" : elapsed,
                    "faithfulness"      : None,
                    "response_relevancy": None,
                    "context_precision" : None,
                    "eval_time_sec"     : None,
                })

            await asyncio.sleep(1.5)

        total_time = round(time.time() - start_total, 1)

        # ── Ringkasan ─────────────────────────────────────────────────────────
        done_results = [r for r in results if r["status"] == "ok"]

        def avg(key):
            vals = [r[key] for r in done_results if r[key] is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        print(f"\n{'='*60}")
        print(f"✅ Selesai! {success}/{len(questions)} berhasil, {fail} gagal")
        print(f"⏱  Total waktu: {total_time} detik ({total_time/60:.1f} menit)")
        print(f"{'='*60}")
        print(f"📊 Rata-rata:")
        print(f"   Faithfulness       : {avg('faithfulness')}")
        print(f"   Response Relevancy : {avg('response_relevancy')}")
        print(f"   Context Precision  : {avg('context_precision')}")
        print(f"   Response Time      : {avg('response_time_sec')}s")

        # ── Simpan ke CSV ─────────────────────────────────────────────────────
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path  = os.path.join(output_dir, f"gymbot_results_{timestamp}.csv")

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "no", "source", "question", "status", "response_time_sec",
                "faithfulness", "response_relevancy", "context_precision",
                "eval_time_sec"
            ])
            writer.writeheader()
            writer.writerows(results)

        print(f"\n💾 Hasil disimpan ke: {csv_path}")

        try:
            os.startfile(output_dir)
        except Exception:
            pass

        input("\nTekan Enter untuk menutup script (browser tetap terbuka)...")


if __name__ == "__main__":
    asyncio.run(main())
