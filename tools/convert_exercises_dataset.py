#!/usr/bin/env python3
"""
convert_exercises_dataset.py
Ubah exercises-dataset-main.zip (1324 exercise) menjadi 1 file .txt per exercise
di dalam folder dataset RAG, lalu generate versi Bahasa Indonesia memakai Ollama.

Output .txt otomatis TERDETEKSI pipeline RAG yang sudah ada, tanpa ubah kode:
    DirectoryLoader(folder, glob="**/*.txt", loader_cls=TextLoader)

Usage:
    python convert_exercises_dataset.py --limit 5
    python convert_exercises_dataset.py
    python convert_exercises_dataset.py --no-translate
    python convert_exercises_dataset.py --model mistral-nemo:latest --workers 2

Catatan:
    - Hasil terjemahan di-cache ke .exercise_translation_cache.jsonl
      sehingga script aman diinterupsi & bisa diulang tanpa paying translate lagi.
    - Folder chroma_db_* TIDAK disentuh. Wajib build ulang lewat notebook
      karena korpus bertambah.
"""

import argparse
import json
import re
import shutil
import sys
import threading
import time
import unicodedata
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_ZIP    = "C:/univ docs/SKRIPSI/exercises-dataset-main.zip"
DEFAULT_OUT    = "C:/univ docs/SKRIPSI/dataset/exercises"
DEFAULT_CACHE  = "C:/univ docs/SKRIPSI/gym-chatbot/tools/.exercise_translation_cache.jsonl"
OLLAMA_URL     = "http://localhost:11434/api/chat"

MARKER    = "const EXERCISES"
SOURCE_TAG = "Gym visual (gymvisual.com)"

LABEL_BODY_PART = "Bagian Tubuh / Body Part"
LABEL_EQUIPMENT = "Alat / Equipment"

TRANSLATE_PROMPT = """Kamu penerjemah teknis fitness. Terjemahkan materi latihan berikut ke Bahasa Indonesia yang natural dan jelas.

Aturan:
1. Gunakan istilah kebugaran yang lazim di Indonesia (contoh: dumbbell -> bobot, squat -> jongkok, push-up -> dorong, core -> otot inti).
2. Jangan menambah, menghapus, atau menggabungkan langkah.
3. Jumlah hasil terjemahan harus sama dengan jumlah langkah Bahasa Inggris.
4. Balas HANYA JSON valid dengan format: {{"name_id": "...", "steps_id": ["...", "..."]}}
5. Jangan menambahkan penjelasan apa pun di luar JSON.

Nama latihan (EN): {name}
Jumlah langkah: {n}

Langkah (EN):
{steps}

JSON:"""

VOCAB_PROMPT = """Terjemahkan istilah fitness berikut ke Bahasa Indonesia.
Balas HANYA JSON object berisi pasangan key-value, dengan key persis istilah Inggrisnya.
Output harus punya tepat {n} pasangan.

{terms}

JSON:"""

TERM_ID = {
    "upper arms": "lengan atas",
    "upper legs": "paha atas",
    "back": "punggung",
    "waist": "perut bagian tengah / pinggang",
    "chest": "dada",
    "shoulders": "bahu",
    "lower legs": "betis / kaki bawah",
    "lower arms": "lengan bawah",
    "cardio": "aerobik / kardiovaskular",
    "neck": "leher",
    "body weight": "tanpa alat",
    "dumbbell": "bobot",
    "cable": "kabel",
    "barbell": "barbel",
    "leverage machine": "mesin tuas",
    "band": "pita elastis",
    "smith machine": "mesin smith",
    "kettlebell": "kettlebell",
    "weighted": "berbobot",
    "stability ball": "bola keseimbangan",
    "ez barbell": "barbel EZ",
    "sled machine": "mesin sled",
    "assisted": "dibantu mesin",
    "medicine ball": "bola medis",
    "rope": "tali",
    "roller": "roller",
    "resistance band": "pita resistensi",
    "bosu ball": "bola bosu",
    "wheel roller": "roda luncur",
    "olympic barbell": "barbel olimpiade",
    "tire": "ban",
    "trap bar": "trap bar",
    "stepmill machine": "mesin stepmill",
    "elliptical machine": "mesin elliptical",
    "hammer": "palu",
    "skierg machine": "mesin ski erg",
    "stationary bike": "sepeda statis",
    "upper body ergometer": "ergometer tubuh atas",
}


def slugify(text: str, max_len: int = 60) -> str:
    """Buat slug ASCII aman untuk nama file Windows."""
    norm = unicodedata.normalize("NFKD", str(text))
    ascii_text = norm.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    return (slug[:max_len].rstrip("-") or "exercise")


def load_exercises(zip_path: Path) -> list[dict]:
    """Baca array EXERCISES yang tertanam di index.html di dalam zip."""
    if not zip_path.exists():
        sys.exit(f"❌ Zip tidak ditemukan: {zip_path}")

    with zipfile.ZipFile(zip_path) as zf:
        target = None
        for name in zf.namelist():
            if name.endswith("index.html") and name.count("/") == 1:
                target = name
                break
        if target is None:
            sys.exit(f"❌ index.html tidak ada di dalam {zip_path}")
        html = zf.read(target).decode("utf-8", errors="replace")

    marker_at = html.find(MARKER)
    if marker_at < 0:
        sys.exit(f"❌ Penanda '{MARKER}' tidak ditemukan di {target}")

    payload_start = html.index("[", marker_at)
    exercises, _ = json.JSONDecoder().raw_decode(html, payload_start)

    print(f"✅ {len(exercises)} exercise terbaca dari {target}")
    return exercises


def pick_steps(exercise: dict) -> list[str]:
    """Ambil langkah Bahasa Inggris; fallback ke teks instruksi kalimat."""
    steps = (exercise.get("instruction_steps") or {}).get("en") or []
    steps = [s.strip() for s in steps if s and s.strip()]
    if steps:
        return steps

    paragraph = ((exercise.get("instructions") or {}).get("en") or "").strip()
    if not paragraph:
        return []
    return [s.strip() for s in re.split(r"(?<=\.)\s+", paragraph) if s.strip()]


def ollama_chat(prompt: str, model: str, timeout: int = 300) -> dict:
    """Kirim satu request ke Ollama dan parse balasan JSON."""
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "num_predict": 1024},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return json.loads(resp.json()["message"]["content"])


class Cache:
    """Cache JSONL: translate ulang hanya yang belum ada."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.data: dict[str, dict] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("key") and rec.get("value"):
                        self.data[rec["key"]] = rec["value"]
        self.lock_path = path
        print(f"✅ Cache: {len(self.data)} entri dimuat dari {path.name}")

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value: dict) -> None:
        with self.lock:
            self.data[key] = value
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def translate_exercise(ex: dict, steps: list[str], model: str, cache: Cache) -> dict | None:
    """Terjemahkan nama + langkah; None kalau gagal setelah 2 percobaan."""
    key = f"ex::{ex.get('id')}::{model}"
    if (hit := cache.get(key)) is not None:
        return hit

    prompt = TRANSLATE_PROMPT.format(
        name=ex.get("name", ""),
        n=len(steps),
        steps="\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps)),
    )

    for _ in range(2):
        try:
            data = ollama_chat(prompt, model)
        except Exception:
            return None
        steps_id = data.get("steps_id")
        if not isinstance(steps_id, list) or len(steps_id) != len(steps):
            continue
        value = {
            "name_id": str(data.get("name_id") or ex.get("name", "")),
            "steps_id": [str(s).strip() for s in steps_id],
        }
        cache.put(key, value)
        return value
    return None


def translate_vocab(values: list[str], model: str, cache: Cache) -> dict[str, str]:
    """Terjemahkan kosakata terkendali (body_part, equipment) per batch."""
    mapping: dict[str, str] = {}
    todo = [v for v in dict.fromkeys(values) if cache.get(f"vocab::{v}::{model}") is None]
    for term in values:
        if (hit := cache.get(f"vocab::{term}::{model}")) is not None:
            mapping[term] = hit
    if not todo:
        return mapping

    print(f"🌐 Menerjemahkan {len(todo)} kosakata ({model})...")
    batch_size = 20
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        prompt = VOCAB_PROMPT.format(n=len(batch), terms="\n".join(f"- {t}" for t in batch))
        try:
            data = ollama_chat(prompt, model, timeout=180)
        except Exception as exc:
            print(f"⚠️  Kosakata batch {start} gagal: {exc}")
            continue
        for term in batch:
            translated = data.get(term)
            if isinstance(translated, str) and translated.strip():
                cache.put(f"vocab::{term}::{model}", translated.strip())
                mapping[term] = translated.strip()
    return mapping


def build_document(ex: dict, steps: list[str], tr: dict | None, vocab: dict[str, str]) -> str:
    """Susun isi .txt per exercise (metadata bilingual, langkah Bahasa Inggris)."""
    body_part = ex.get("body_part", "")
    equipment = ex.get("equipment", "")
    secondary = ", ".join(ex.get("secondary_muscles") or [])

    def bilingual(en: str) -> str:
        id_term = vocab.get(en) or TERM_ID.get(en)
        if not id_term or id_term.lower() == en.lower():
            return en
        return f"{en} ({id_term})"

    lines = [
        f"Latihan / Exercise: {ex.get('name','')}"
        + (f" — {tr['name_id']}" if tr else ""),
        f"ID: {ex.get('id','')}",
        f"Kategori / Category: {ex.get('category','')}",
        f"{LABEL_BODY_PART}: {bilingual(body_part)}",
        f"{LABEL_EQUIPMENT}: {bilingual(equipment)}",
        f"Otot Utama / Primary Muscle: {ex.get('muscle_group','')}",
        f"Otot Pendukung / Secondary Muscles: {secondary}",
        f"Target: {ex.get('target','')}",
        f"Sumber / Source: {SOURCE_TAG}",
    ]

    if tr:
        lines += ["", "LANGKAH-LANGKAH / STEPS (Indonesia):"]
        lines += [f"{i}. {s}" for i, s in enumerate(tr["steps_id"], 1)]

    lines += ["", "INSTRUCTIONS (English):"]
    lines += [f"{i}. {s}" for i, s in enumerate(steps, 1)]

    return "\n".join(lines) + "\n"


def extract_media(zip_path: Path, out_dir: Path, exercises: list[dict]) -> Path:
    """Extract images/ dan videos/ ke <out-dir>/media/, lalu buat media_index.json."""
    media_dir = out_dir / "media"
    counters = {"images": 0, "videos": 0}

    with zipfile.ZipFile(zip_path) as zf:
        for folder in ("images", "videos"):
            target_dir = media_dir / folder
            target_dir.mkdir(parents=True, exist_ok=True)
            for name in zf.namelist():
                if not name.endswith((".jpg", ".gif")):
                    continue
                if f"/{folder}/" not in name:
                    continue
                dest = target_dir / Path(name).name
                if dest.exists():
                    counters[folder] += 1
                    continue
                with zf.open(name) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
                counters[folder] += 1
            print(f"📸 {folder}: {counters[folder]} file")

    index = {}
    for ex in exercises:
        ex_id = str(ex.get("id", ""))
        if not ex_id:
            continue
        image_name = Path(ex.get("image") or "").name
        gif_name = Path(ex.get("gif_url") or "").name
        index[ex_id] = {
            "name": ex.get("name", ""),
            "image": f"/media/images/{image_name}" if image_name else None,
            "gif": f"/media/videos/{gif_name}" if gif_name else None,
        }

    index_path = out_dir / "media_index.json"
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"🗂️  Index: {index_path} ({len(index)} entri)")
    return index_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Konversi exercises-dataset-main.zip ke .txt untuk RAG")
    ap.add_argument("--zip",        default=DEFAULT_ZIP)
    ap.add_argument("--out-dir",    default=DEFAULT_OUT)
    ap.add_argument("--cache",      default=DEFAULT_CACHE)
    ap.add_argument("--model",      default="mistral")
    ap.add_argument("--limit",      type=int, default=0, help="0 = semua exercise")
    ap.add_argument("--workers",    type=int, default=4)
    ap.add_argument("--no-translate", action="store_true", help="English saja, tanpa Ollama")
    ap.add_argument("--overwrite",  action="store_true", help="Tulis ulang file yang sudah ada")
    ap.add_argument("--extract-media", action="store_true",
                    help="Extract images/ + videos/ dan buat media_index.json (untuk GIF di chat)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    cache = Cache(Path(args.cache))
    exercises = load_exercises(Path(args.zip))

    if args.limit > 0:
        exercises = exercises[:args.limit]
        print(f"🔎 Mode test: hanya {len(exercises)} exercise")

    vocab: dict[str, str] = {}
    if not args.no_translate:
        vocab = translate_vocab(
            [e.get("body_part", "") for e in exercises]
            + [e.get("equipment", "") for e in exercises],
            args.model,
            cache,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Output: {out_dir}")
    print(f"🤖 Model : {args.model} | workers={args.workers}")
    print("=" * 60)

    stats = {"written": 0, "skipped": 0, "failed": 0, "no_steps": 0}
    started = time.time()
    prepared: list[tuple[dict, list[str]]] = []

    for ex in exercises:
        steps = pick_steps(ex)
        if not steps:
            stats["no_steps"] += 1
            continue
        target = out_dir / f"{ex.get('id','0000')}_{slugify(ex.get('name','exercise'))}.txt"
        if target.exists() and not args.overwrite:
            stats["skipped"] += 1
            continue
        prepared.append((ex, steps))

    print(f"📝 Perlu dibuat : {len(prepared)}")
    print(f"⏭️  Lewati (ada): {stats['skipped']}")
    print("=" * 60)

    def work(item: tuple[dict, list[str]]) -> tuple[str, str | None]:
        ex, steps = item
        tr = None if args.no_translate else translate_exercise(ex, steps, args.model, cache)
        return ex.get("id", ""), tr

    if args.no_translate:
        results = ((ex.get("id", ""), None) for ex, _ in prepared)
        translated = dict(results)
    else:
        translated = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, item) for item in prepared]
            for i, fut in enumerate(as_completed(futures), 1):
                ex_id, tr = fut.result()
                translated[ex_id] = tr
                if i % 50 == 0 or i == len(futures):
                    rate = (time.time() - started) / i
                    eta = rate * (len(futures) - i) / 60
                    print(f"   ⏳ {i}/{len(futures)} selesai | ETA {eta:.1f} menit")

    for ex, steps in prepared:
        target = out_dir / f"{ex.get('id','0000')}_{slugify(ex.get('name','exercise'))}.txt"
        if target.exists() and not args.overwrite:
            continue
        tr = translated.get(ex.get("id", ""))
        if tr is None and not args.no_translate:
            stats["failed"] += 1
        target.write_text(build_document(ex, steps, tr, vocab), encoding="utf-8")
        stats["written"] += 1

    total_txt = len(list(out_dir.glob("*.txt")))
    print("=" * 60)
    print(f"✅ Ditulis   : {stats['written']}")
    print(f"⏭️  Lewati    : {stats['skipped']} (file sudah ada, pakai --overwrite)")
    print(f"⚠️  Gagal    : {stats['failed']} (tersimpan English-only, tidak hilang)")
    print(f"⚠️  Tanpa step: {stats['no_steps']}")
    print(f"📊 Total .txt di {out_dir.name}: {total_txt}")
    print("=" * 60)
    if args.extract_media:
        extract_media(Path(args.zip), out_dir, exercises)
    print(f"⏱️  Waktu    : {round(time.time() - started, 1)} detik")
    print()
    print("⚠️  Corpus berubah → chroma_db_* dan hasil RAGAS lama tidak valid.")
    print("   Build ulang semua 15 eksperimen lewat notebook.")


if __name__ == "__main__":
    main()