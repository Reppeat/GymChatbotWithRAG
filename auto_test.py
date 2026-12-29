"""
Auto Test Script — GymBot RAG
Otomatis mengirim pertanyaan ke chatbot dan menampilkan hasil evaluasi di CMD
Jalankan: python auto_test.py
"""

import requests
import time
import json
from datetime import datetime

# ── Konfigurasi ───────────────────────────────────────────────────────────────
BACKEND_URL  = "http://localhost:8000/chat"
CHUNK_SIZE   = 1024
OVERLAP      = 10
TOP_K        = 5
EVALUATE     = True   # aktifkan evaluasi RAGAS
DELAY        = 3      # jeda antar pertanyaan (detik)

# ── 15 Pertanyaan Test ────────────────────────────────────────────────────────
TEST_QUESTIONS = [
    "Berapa menit aktivitas fisik intensitas sedang yang direkomendasikan per minggu?",
    "Apa yang dimaksud dengan progressive overload dalam latihan beban?",
    "Berapa gram protein per kg berat badan yang direkomendasikan untuk atlet kekuatan?",
    "Berapa gram gula tambahan maksimal per hari?",
    "Berapa frekuensi latihan aerobik per minggu untuk pemula?",
    "Berapa batas maksimal konsumsi garam per hari?",
    "Apa saja 10 pesan gizi seimbang?",
    "Berapa kebutuhan kalori harian pria dewasa aktif usia 19-30 tahun?",
    "Berapa gram buah dan sayuran yang direkomendasikan per hari?",
    "Apa perbedaan latihan aerobik dan anaerobik?",
    "Berapa gram karbohidrat yang direkomendasikan untuk atlet daya tahan?",
    "Berapa Angka Kecukupan Gizi protein untuk laki-laki usia 19-29 tahun?",
    "Berapa menit aktivitas fisik intensitas tinggi yang direkomendasikan per minggu?",
    "Berapa batas konsumsi lemak jenuh per hari?",
    "Apa yang dimaksud dengan Tumpeng Gizi Seimbang?",
]

# ── Warna Terminal ────────────────────────────────────────────────────────────
class C:
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    CYAN   = "\033[96m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    VIOLET = "\033[95m"
    GRAY   = "\033[90m"
    WHITE  = "\033[97m"

def badge_faith(val):
    if val is None: return f"{C.GRAY}F=N/A{C.RESET}"
    color = C.GREEN if val >= 0.7 else C.YELLOW if val >= 0.4 else C.RED
    return f"{color}F={val:.3f}{C.RESET}"

def badge_prec(val):
    if val is None: return f"{C.GRAY}P=N/A{C.RESET}"
    color = C.GREEN if val >= 0.7 else C.YELLOW if val >= 0.4 else C.RED
    return f"{color}P={val:.3f}{C.RESET}"

def print_header():
    print(f"\n{C.CYAN}{'='*65}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  🤖 GYMBOT RAG — AUTO TEST{C.RESET}")
    print(f"{C.CYAN}{'='*65}{C.RESET}")
    print(f"  {C.GRAY}Backend  : {BACKEND_URL}{C.RESET}")
    print(f"  {C.GRAY}Config   : chunk={CHUNK_SIZE} | overlap={OVERLAP}% | top_k={TOP_K}{C.RESET}")
    print(f"  {C.GRAY}Evaluasi : {'ON ⚡' if EVALUATE else 'OFF'}{C.RESET}")
    print(f"  {C.GRAY}Total    : {len(TEST_QUESTIONS)} pertanyaan{C.RESET}")
    print(f"  {C.GRAY}Waktu    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}{C.RESET}")
    print(f"{C.CYAN}{'='*65}{C.RESET}\n")

def ask(no: int, question: str) -> dict:
    print(f"{C.VIOLET}[{no:02d}/{len(TEST_QUESTIONS)}]{C.RESET} {C.WHITE}{question[:60]}...{C.RESET}")
    print(f"        {C.GRAY}⏳ Menunggu respons...{C.RESET}", end="\r")

    start = time.time()
    try:
        res = requests.post(BACKEND_URL, json={
            "message"   : question,
            "chunk_size": CHUNK_SIZE,
            "overlap"   : OVERLAP,
            "top_k"     : TOP_K,
            "evaluate"  : EVALUATE,
        }, timeout=120)
        data    = res.json()
        elapsed = round(time.time() - start, 1)

        answer  = data.get("answer", "")
        eval_r  = data.get("eval_result", None)

        # Print jawaban
        print(f"        {C.CYAN}💬 {answer[:100]}{'...' if len(answer) > 100 else ''}{C.RESET}")

        # Print evaluasi
        if eval_r:
            faith = eval_r.get("faithfulness")
            prec  = eval_r.get("context_precision")
            etime = eval_r.get("eval_time")
            print(f"        {badge_faith(faith)}  {badge_prec(prec)}  {C.GRAY}⏱ {etime}s{C.RESET}")
        else:
            print(f"        {C.GRAY}(evaluasi tidak tersedia){C.RESET}")

        print(f"        {C.GRAY}Total: {elapsed}s{C.RESET}")
        print()

        return {
            "no"               : no,
            "question"         : question,
            "answer"           : answer,
            "faithfulness"     : eval_r.get("faithfulness") if eval_r else None,
            "context_precision": eval_r.get("context_precision") if eval_r else None,
            "eval_time"        : eval_r.get("eval_time") if eval_r else None,
            "response_time"    : elapsed,
            "status"           : "ok",
        }

    except requests.exceptions.ConnectionError:
        print(f"        {C.RED}❌ Backend tidak bisa dihubungi! Pastikan uvicorn sudah jalan.{C.RESET}\n")
        return {"no": no, "question": question, "status": "error"}
    except Exception as e:
        print(f"        {C.RED}❌ Error: {str(e)[:60]}{C.RESET}\n")
        return {"no": no, "question": question, "status": "error"}

def print_summary(results: list):
    print(f"\n{C.CYAN}{'='*65}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  📊 RINGKASAN HASIL{C.RESET}")
    print(f"{C.CYAN}{'='*65}{C.RESET}")

    ok_results = [r for r in results if r.get("status") == "ok"]

    if ok_results:
        faith_vals = [r["faithfulness"] for r in ok_results if r.get("faithfulness") is not None]
        prec_vals  = [r["context_precision"] for r in ok_results if r.get("context_precision") is not None]
        time_vals  = [r["response_time"] for r in ok_results if r.get("response_time")]

        avg_faith = sum(faith_vals) / len(faith_vals) if faith_vals else 0
        avg_prec  = sum(prec_vals) / len(prec_vals) if prec_vals else 0
        avg_time  = sum(time_vals) / len(time_vals) if time_vals else 0

        print(f"\n  Berhasil     : {C.GREEN}{len(ok_results)}/{len(results)}{C.RESET}")
        print(f"  Avg Faith    : {badge_faith(avg_faith)}")
        print(f"  Avg Precision: {badge_prec(avg_prec)}")
        print(f"  Avg Time     : {C.GRAY}{avg_time:.1f}s{C.RESET}")

        # Tabel hasil
        print(f"\n  {'No':<4} {'Faithfulness':<14} {'Precision':<12} {'Time':<8} {'Status'}")
        print(f"  {'-'*50}")
        for r in results:
            if r.get("status") == "ok":
                f = r.get("faithfulness")
                p = r.get("context_precision")
                t = r.get("response_time", 0)
                fc = C.GREEN if f and f >= 0.7 else C.YELLOW if f and f >= 0.4 else C.RED
                pc = C.GREEN if p and p >= 0.7 else C.YELLOW if p and p >= 0.4 else C.RED
                print(f"  {r['no']:<4} {fc}{f:.3f}{C.RESET}{'':9} {pc}{p:.3f}{C.RESET}{'':5} {C.GRAY}{t:.1f}s{C.RESET}{'':4} {C.GREEN}✅{C.RESET}")
            else:
                print(f"  {r['no']:<4} {'—':<14} {'—':<12} {'—':<8} {C.RED}❌{C.RESET}")

    # Simpan ke JSON
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"C:/univ docs/SKRIPSI/auto_test_result_{timestamp}.json"
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n  {C.GREEN}✅ Hasil disimpan ke: {output_file}{C.RESET}")
    except Exception as e:
        print(f"\n  {C.YELLOW}⚠️  Gagal simpan JSON: {e}{C.RESET}")

    print(f"{C.CYAN}{'='*65}{C.RESET}\n")

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print_header()

    # Cek backend
    try:
        health = requests.get("http://localhost:8000/health", timeout=5)
        print(f"  {C.GREEN}✅ Backend online{C.RESET}\n")
    except:
        print(f"  {C.RED}❌ Backend offline! Jalankan uvicorn dulu.{C.RESET}")
        print(f"  {C.GRAY}   cd backend && uvicorn main:app --reload --port 8000{C.RESET}\n")
        exit(1)

    results = []
    start_total = time.time()

    for i, question in enumerate(TEST_QUESTIONS, 1):
        result = ask(i, question)
        results.append(result)
        if i < len(TEST_QUESTIONS):
            time.sleep(DELAY)

    total_time = round(time.time() - start_total, 1)
    print(f"\n  {C.GRAY}Total waktu: {total_time} detik{C.RESET}")

    print_summary(results)
