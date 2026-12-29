#!/usr/bin/env python3
"""
Auto Ask — GymBot RAG (Mistral-7B)
Otomasi browser menggunakan Playwright untuk mengirim pertanyaan
evaluasi secara berurutan ke chatbot, lalu menyimpan hasilnya.

Install dulu (sekali saja):
    pip install playwright
    playwright install chromium

Usage:
    python auto_ask.py
"""

import asyncio
import csv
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


async def type_and_send(page, question: str, timeout: int = 90) -> bool:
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


async def wait_for_response(page, timeout: int = 90) -> bool:
    """Tunggu sampai loading indicator hilang (jawaban selesai di-generate)."""
    start = time.time()
    while time.time() - start < 10:
        if await is_loading_visible(page):
            break
        await asyncio.sleep(0.3)
    while time.time() - start < timeout:
        if not await is_loading_visible(page):
            await asyncio.sleep(1)
            return True
        await asyncio.sleep(0.5)
    return False


async def extract_eval_badges(page) -> dict:
    """Ambil nilai Faith, Relev, dan Prec dari badge yang muncul setelah jawaban."""
    try:
        result = await page.evaluate("""() => {
            const text = document.body.innerText;
            const faithMatch = text.match(/Faith[\\s:]+([\\d.]+|N\\/A|—)/g);
            const relevMatch = text.match(/Relev[\\s:]+([\\d.]+|N\\/A|—)/g);
            const precMatch  = text.match(/Prec[\\s:]+([\\d.]+|N\\/A|—)/g);
            return {
                faith: faithMatch ? faithMatch[faithMatch.length - 1] : null,
                relev: relevMatch ? relevMatch[relevMatch.length - 1] : null,
                prec : precMatch  ? precMatch[precMatch.length - 1]   : null,
            };
        }""")
        return result
    except Exception:
        return {"faith": None, "relev": None, "prec": None}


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

        print("🌐 Membuka halaman GymBot...")
        await page.goto(URL, wait_until="networkidle")
        await asyncio.sleep(2)

        print("\n" + "=" * 60)
        print("  ⚠️  PENTING — Sebelum lanjut, pastikan:")
        print("  1. Toggle 'Evaluasi ON' sudah aktif di sidebar")
        print("  2. Parameter chunk_size/overlap/top_k sudah sesuai")
        print("=" * 60)
        input("\nTekan Enter jika sudah siap...\n")

        success = 0
        fail    = 0
        start_total = time.time()

        for i, item in enumerate(questions, 1):
            q      = item["question"]
            source = item["source"]

            print(f"\n📝 [{i:02d}/{len(questions)}] [{source}]")
            print(f"   {q[:60]}...")
            start = time.time()

            ok = await type_and_send(page, q, timeout=90)
            elapsed = round(time.time() - start, 1)

            if ok:
                badges = await extract_eval_badges(page)
                success += 1
                print(f"  ✅ Berhasil ({elapsed}s) — "
                      f"Faith: {badges.get('faith')} | "
                      f"Relev: {badges.get('relev')} | "
                      f"Prec: {badges.get('prec')}")
                results.append({
                    "no"                : i,
                    "source"            : source,
                    "question"          : q,
                    "status"            : "ok",
                    "response_time"     : elapsed,
                    "faithfulness"      : badges.get("faith"),
                    "response_relevancy": badges.get("relev"),
                    "context_precision" : badges.get("prec"),
                })
            else:
                fail += 1
                print(f"  ⚠️  Timeout/Gagal ({elapsed}s)")
                results.append({
                    "no"                : i,
                    "source"            : source,
                    "question"          : q,
                    "status"            : "timeout",
                    "response_time"     : elapsed,
                    "faithfulness"      : None,
                    "response_relevancy": None,
                    "context_precision" : None,
                })

            await asyncio.sleep(1.5)

        total_time = round(time.time() - start_total, 1)

        print(f"\n{'='*60}")
        print(f"✅ Selesai! {success}/{len(questions)} berhasil, {fail} gagal")
        print(f"⏱  Total waktu: {total_time} detik ({total_time/60:.1f} menit)")
        print(f"{'='*60}")

        # Simpan ke CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path  = os.path.join(output_dir, f"gymbot_results_{timestamp}.csv")

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "no", "source", "question", "status", "response_time",
                "faithfulness", "response_relevancy", "context_precision"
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