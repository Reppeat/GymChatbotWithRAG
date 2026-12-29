from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from langchain_ollama import OllamaLLM, ChatOllama
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from ragas import evaluate, EvaluationDataset
from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference, ResponseRelevancy
from ragas.run_config import RunConfig
from dotenv import load_dotenv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import numpy as np

load_dotenv()

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

EMBEDDING_MODEL = "sentence-transformers/LaBSE"
embedding = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

EXERCISES_DIR   = "C:/univ docs/SKRIPSI/dataset/exercises"
MEDIA_DIR       = f"{EXERCISES_DIR}/media"
MEDIA_INDEX_JSON = f"{EXERCISES_DIR}/media_index.json"

if os.path.isdir(MEDIA_DIR):
    app.mount("/media", StaticFiles(directory=MEDIA_DIR), name="media")
    print(f"🖼️  Media statis: /media -> {MEDIA_DIR}")


def load_media_index() -> dict:
    """Baca media_index.json (id exercise -> gif + image), cache sekali jalan."""
    if not hasattr(load_media_index, "_cache"):
        try:
            with open(MEDIA_INDEX_JSON, "r", encoding="utf-8") as f:
                load_media_index._cache = json.load(f)
            print(f"🗂️  Media index: {len(load_media_index._cache)} exercise")
        except FileNotFoundError:
            load_media_index._cache = {}
            print(f"⚠️  Media index tidak ditemukan: {MEDIA_INDEX_JSON}")
    return load_media_index._cache


def collect_media(docs) -> list[dict]:
    """Petakan chunk yang bersumber dari file exercise ke GIF-nya, tanpa mengubah teks.

    Nama file .txt exercise berawalan ID (mis. 0346_dumbbell-press.txt), jadi
    ID exercise bisa diambil dari metadata source tanpa parsing isi dokumen.
    Dengan begitu corpus .txt tetap bersih dan embedding tidak perlu diulang.
    """
    index = load_media_index()
    if not index:
        return []

    found: dict[str, dict] = {}
    for doc in docs:
        filename = os.path.basename(doc.metadata.get("source", ""))
        ex_id = filename.split("_", 1)[0]
        if not re.fullmatch(r"\d{4}", ex_id) or ex_id in found:
            continue
        entry = index.get(ex_id)
        if not entry:
            continue
        found[ex_id] = {
            "id":    ex_id,
            "name":  entry.get("name", ""),
            "gif":   entry.get("gif"),
            "image": entry.get("image"),
        }

    return [m for m in found.values() if m["gif"] or m["image"]]


# ── Kartu hasil exercise ───────────────────────────────────────────────────
# Field di-parsing langsung dari dokumen sumber, bukan dari LLM, jadi isinya
# pasti sama dengan dokumen (penting untuk metrik faithfulness).
EXERCISE_FIELDS = {
    "name"             : "Latihan / Exercise",
    "category"         : "Kategori / Category",
    "body_part"        : "Bagian Tubuh / Body Part",
    "equipment"        : "Alat / Equipment",
    "primary_muscle"   : "Otot Utama / Primary Muscle",
    "secondary_muscles": "Otot Pendukung / Secondary Muscles",
    "target"           : "Target",
    "source"           : "Sumber / Source",
}


def parse_exercise_card(doc) -> dict | None:
    """Ambil header + langkah dari satu chunk exercise, atau None kalau bukan."""
    filename = os.path.basename(doc.metadata.get("source", ""))
    ex_id = filename.split("_", 1)[0]
    if not re.fullmatch(r"\d{4}", ex_id):
        return None

    text = doc.page_content
    card: dict = {"id": ex_id}

    for key, label in EXERCISE_FIELDS.items():
        match = re.search(rf"^{re.escape(label)}\s*:\s*(.+)$", text, re.MULTILINE)
        if match:
            card[key] = match.group(1).strip()

    steps = re.findall(r"^\s*(\d+)\.\s+(\S.*)$", text, re.MULTILINE)
    if steps:
        card["instructions"] = [f"{num}. {body.strip()}" for num, body in steps]

    if not card.get("name") and not card.get("instructions"):
        return None

    entry = load_media_index().get(ex_id) or {}
    card["gif"] = entry.get("gif")
    card["image"] = entry.get("image")
    return card


def collect_exercise_cards(docs) -> list[dict]:
    """Satu kartu per exercise unik yang ter-retrieve, urut dari chunk_score."""
    cards: dict[str, dict] = {}
    for doc in docs:
        card = parse_exercise_card(doc)
        if card and card["id"] not in cards:
            cards[card["id"]] = card
    return list(cards.values())


# ── Index exercise + filter facet─────────────────────────────────────────────
# Query "latihan shoulder apa saja" itu enumerasi, bukan similarity: top-k vektor
# tidak mungkin memunculkan 143 exercise. Facet (body_part/equipment/muscle) diambil
# dari header .txt lalu dipakai untuk menyaring hasil, sehingga yang tampil benar2
# sesuai yang ditanya.
FACET_KEYS = ("category", "body_part", "equipment",
              "primary_muscle", "secondary_muscles")

# Kata kunci Indonesia/Inggris -> nilai facet yang disimpan di header dokumen.
BODY_PART_TERMS = {
    "shoulders":   ["shoulder", "bahu", "deltoid", "delt"],
    "upper legs":  ["upper leg", "kaki", "paha atas", "paha", "quad",
                    "hamstring", "glute", "pinggul", "thigh"],
    "lower legs":  ["lower leg", "kaki", "kaki bawah", "betis", "calf"],
    "chest":       ["chest", "dada", "pectoral", "pektoral"],
    "back":        ["back", "punggung", "lat", "latus", "punggung"],
    "upper arms":  ["upper arm", "lengan atas", "biceps", "triceps", "lengan"],
    "lower arms":  ["lower arm", "lengan bawah", "forearm", "otot tangan",
                    "pergelangan"],
    "waist":       ["waist", "perut", "abs", "abdominal", "core", "oblique"],
    "cardio":      ["cardio", "aerobik", "kardio", "loning", "bersepeda"],
    "neck":        ["neck", "leher"],
}

# Nilai kuncinya harus cocok dengan awalan nilai yang benar-benar muncul di
# kolom "Alat / Equipment" pada 1324 file exercise.
EQUIPMENT_TERMS = {
    "dumbbell":         ["dumbbell", "dumbel", "bobot"],
    "barbell":          ["barbell", "barbel", "ez bar"],
    "smith machine":    ["smith machine", "smith", "mesin smith"],
    "cable":            ["cable", "kabel"],
    "kettlebell":       ["kettlebell", "ketel", "kettle"],
    "band":             ["band", "karet", "elastis", "pita"],
    "leverage machine": ["leverage machine", "lever", "mesin tuas"],
    "body weight":      ["body weight", "bodyweight", "berat badan", "tanpa alat"],
    "stability ball":   ["stability ball", "bola keseimbangan"],
    "medicine ball":    ["medicine ball", "bola medis"],
    "rope":             ["rope", "tali"],
    "weighted":         ["weighted", "berbobot"],
    "olympic barbell":  ["olympic barbell", "olympic bar"],
    "trap bar":         ["trap bar"],
    "bosu ball":        ["bosu ball"],
}

# Kata tanya enumerasi -> user mau daftar, bukan satu jawaban.
ENUM_MARKERS = ("apa saja", "apa aja", "macam apa", "macam-macam", "semua",
                "list", "daftar", "contoh", "bermacam", "berjenis",
                "jenis apa", "apa aja yang", "beberapa contoh")

VISUAL_MARKERS = ("gambar", "foto", "video", "gambarnya", "visual",
                  " demonstrasi", "shown", "show me")


def _split_values(raw: str) -> list[str]:
    """Pecah header multi-value, tapi abaikan pemisah di dalam kurung.

    "lower legs (betis / kaki bawah)" harus tetap satu nilai, bukan dua.
    """
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in raw:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if depth == 0 and ch in ",/":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [s.strip().lower() for s in parts if s.strip()]


def build_exercise_index() -> dict:
    """Parse header 1324 file .txt sekali jalan -> index untuk filter facet."""
    if hasattr(build_exercise_index, "_cache"):
        return build_exercise_index._cache

    # Bucket untuk tiap facet + by_id untuk lookup kartu.
    index: dict = {"by_id": {}, "name": {}}
    for key in FACET_KEYS:
        index[key] = {}
    if not os.path.isdir(EXERCISES_DIR):
        build_exercise_index._cache = index
        return index

    media = load_media_index()
    for fname in os.listdir(EXERCISES_DIR):
        if not fname.endswith(".txt"):
            continue
        ex_id = fname[:4]
        if not re.fullmatch(r"\d{4}", ex_id):
            continue
        try:
            with open(os.path.join(EXERCISES_DIR, fname),
                      "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue

        card: dict = {"id": ex_id}
        for key, label in EXERCISE_FIELDS.items():
            m = re.search(rf"^{re.escape(label)}\s*:\s*(.+)$", text, re.MULTILINE)
            if m:
                card[key] = m.group(1).strip()

        steps = re.findall(r"^\s*(\d+)\.\s+(\S.*)$", text, re.MULTILINE)
        card["instructions"] = [f"{n}. {b.strip()}" for n, b in steps]

        entry = media.get(ex_id) or {}
        card["gif"] = entry.get("gif")
        card["image"] = entry.get("image")

        index["by_id"][ex_id] = card

        name = (card.get("name") or fname[5:-4].replace("-", " ")).lower()
        index["name"][name] = ex_id

        for key in FACET_KEYS:
            raw = card.get(key)
            if not raw:
                continue
            for val in _split_values(raw):
                bucket = index[key].setdefault(val, [])
                if ex_id not in bucket:
                    bucket.append(ex_id)

    print(f"📇 Index exercise: {len(index['by_id'])} exercise, "
          f"{len(index['body_part'])} body_part, {len(index['equipment'])} equipment")
    build_exercise_index._cache = index
    return index


def _has_term(query: str | None, term: str) -> bool:
    """Cocokkan kata dengan batas kata, supaya "latihan" tidak dianggap "lat".

    Dia juga dipakai untuk mencocokkan nilai facet dari kartu, yang bisa None
    kalau header sumbernya tidak punya field tersebut.
    """
    if not query:
        return False
    return bool(re.search(rf"\b{re.escape(term)}\b", query))


def detect_facets(question: str) -> dict:
    """Kenali facet yang ditanya (body_part / equipment) dari kata kuncinya."""
    q = question.lower()
    hits: dict = {"body_part": [], "equipment": [], "enumeration": False,
                  "visual": False}

    for value, terms in BODY_PART_TERMS.items():
        for t in terms:
            if _has_term(q, t):
                hits["body_part"].append(value)
                break

    for value, terms in EQUIPMENT_TERMS.items():
        for t in terms:
            if _has_term(q, t):
                hits["equipment"].append(value)
                break

    hits["enumeration"] = any(m in q for m in ENUM_MARKERS)
    hits["visual"] = any(m in q for m in VISUAL_MARKERS)
    return hits


def _facet_ids(index: dict, facet: str, value: str) -> list[str]:
    """Ambil id exercise untuk satu nilai facet.

    Key di index adalah nilai lengkap dari header, mis. "shoulders (bahu)" atau
    "lower legs (betis / kaki bawah)", sedangkan nilai dari BODY_PART_TERMS
    lebih pendek ("shoulders", "lower legs"). Jadi pencocokan harus toleran
    terhadap imbuhan, bukan lookup exact.
    """
    out: list[str] = []
    for bucket_value, ids in index.get(facet, {}).items():
        if _has_term(bucket_value, value):
            for i in ids:
                if i not in out:
                    out.append(i)
    return out


_NAME_NOISE = {
    "gambar", "foto", "foto", "video", "gifs", "gif", "tunjukkan", "show",
    "latihan", "exercise", "exercises", "cara", "melakukan", "bagaimana",
    "dari", "untuk", "yang", "dan", "atau", "itu", "ini", "adalah", "pada",
    "dengan", "tentang", "boleh", "tolong", "minta", "minta", "saya", "aku",
    "apakah", "ada", "give", "show", "me", "the", "a", "an", "of", "for",
    "to", "please", "can", "you", "how", "do", "i", "in", "with",
}


def _norm_text(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_EXACT_NAME_BONUS = 10


def match_exercises_by_name(index: dict, question: str, limit: int = 3) -> list[str]:
    """Exercise yang namanya disebut utuh di dalam pertanyaan.

    Ini menutup celah yang tidak bisa ditangani similarity: kalau user menyebut
    "barbell bench press", latihan dengan nama persis itu harus tampil lebih dulu,
    bukan variasi seperti "incline" atau "close-grip" yang skornya lebih tinggi.
    """
    q = _norm_text(question)
    if not q:
        return []

    hits: list[tuple[int, int, str]] = []
    for name, ex_id in index["name"].items():
        n = _norm_text(name)
        if not n:
            continue

        words = n.split()

        # Sepadan kalau seluruh nama ada di pertanyaan.
        score = 0
        if n in q:
            # Bonus supaya nama persis ("push up") menang dari nama berawalan
            # ("clock push-up"), yang ekornya sama-sama "push up".
            score = len(words) + _EXACT_NAME_BONUS
        else:
            # Atau kalau ekor namanya ada, mis. query "cara melakukan bench
            # press" harus tetap menemukan "barbell bench press".
            for size in range(min(2, len(words)), 0, -1):
                tail = " ".join(words[-size:])
                if re.search(rf"\b{re.escape(tail)}\b", q):
                    score = size
                    break

        if not score:
            continue

        # Tie-break pakai urutan katalog (ID): ID kecil = latihan dasar yang
        # lebih umum, jadi "barbell bench press" lebih dulu dari "band bench press".
        hits.append((-score, int(ex_id) if ex_id.isdigit() else 0, ex_id))

    hits.sort()
    out: list[str] = []
    for _, _, ex_id in hits:
        if ex_id not in out:
            out.append(ex_id)
        if len(out) >= limit:
            break
    return out


def filter_cards_by_facets(cards: list[dict], facets: dict,
                          index: dict) -> tuple[list[dict], dict]:
    """Saring kartu supaya hanya yang sesuai facet. Kalau hasil saringan kosong,
    ambil kandidat dari index (bukan similarity) supaya user tetap dapat jawaban
    yang relevan."""
    bp = facets.get("body_part") or []
    eq = facets.get("equipment") or []

    def matches(card: dict) -> bool:
        if bp and not any(_has_term(card.get("body_part"), v) for v in bp):
            return False
        if eq and not any(_has_term(card.get("equipment"), v) for v in eq):
            return False
        return True

    kept = [c for c in cards if matches(c)]

    # Kalau hasil saringan kosong, ambil kandidat dari index (bukan similarity)
    # supaya user tetap dapat jawaban yang relevan.
    if not kept:
        pool: list[str] = []
        if bp:
            for v in bp:
                for i in _facet_ids(index, "body_part", v):
                    if i not in pool:
                        pool.append(i)
        if eq:
            for v in eq:
                for i in _facet_ids(index, "equipment", v):
                    if bp and i not in pool:
                        continue
                    if i not in pool:
                        pool.append(i)
        kept = [index["by_id"][i] for i in pool if i in index["by_id"]]

    return kept, {"body_part": bp, "equipment": eq}



# ── Model switcher: Ollama (lokal) + OpenAI (API) ───────────────────────────
# LLM RAGAS sengaja TIDAK ikut memakai model yang dipilih user, supaya skor
# evaluasi tetap comparable antar model (chat model != judge model).
EVAL_MODEL = "mistral"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OPENAI_API_KEY  = os.environ.get("OPENAI_API_KEY")

FALLBACK_MODEL = "mistral:latest"

MODEL_REGISTRY: dict[str, dict] = {
    "mistral:latest": {
        "provider"    : "ollama",
        "label"       : "Mistral 7B",
        "description" : "Lokal via Ollama, jalan di CPU",
    },
    "mistral-nemo:latest": {
        "provider"    : "ollama",
        "label"       : "Mistral Nemo 12B",
        "description" : "Lokal via Ollama, lebih akurat tapi lebih lambat",
    },
    "gpt-4o-mini": {
        "provider"    : "openai",
        "label"       : "GPT-4o mini",
        "description" : "OpenAI API, butuh OPENAI_API_KEY di backend/.env",
    },
}

_llm_cache: dict[str, object] = {}


def ollama_installed_models() -> set[str]:
    """Nama model yang benar-benar terpasang di Ollama, atau set() kalau Ollama mati."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return {m.get("name", "") for m in payload.get("models", [])}
    except Exception:
        return set()


def model_availability(model_id: str) -> tuple[bool, str | None]:
    """Cek apakah model bisa dipakai, plus alasan kalau tidak."""
    spec = MODEL_REGISTRY.get(model_id)
    if spec is None:
        return False, "Model tidak dikenal"

    if spec["provider"] == "ollama":
        installed = ollama_installed_models()
        if not installed:
            return False, f"Ollama tidak merespons di {OLLAMA_BASE_URL}"
        # Ollama MatchExact=False: "mistral" sah kalau yang terpasang "mistral:latest"
        base = model_id.split(":")[0]
        if model_id in installed or any(i.split(":")[0] == base for i in installed):
            return True, None
        return False, f"{model_id} belum di-install di Ollama (ollama pull {model_id})"

    if spec["provider"] == "openai":
        if not OPENAI_API_KEY:
            return False, "OPENAI_API_KEY belum diset di backend/.env"
        return True, None

    return False, "Provider tidak didukung"


def resolve_model(requested: str | None) -> str:
    """Terjemahkan pilihan user -> model id yang valid & available.

    Kalau user memilih model secara eksplisit, jangan pernah diam-diam
    diarahkan ke model lain: hasil eksperimen jadi tidak bisa dibandingkan.
    """
    if requested:
        if requested not in MODEL_REGISTRY:
            raise HTTPException(
                status_code=400,
                detail=f"Model '{requested}' tidak ada di daftar. Pilihan: {list(MODEL_REGISTRY)}",
            )
        available, reason = model_availability(requested)
        if not available:
            raise HTTPException(
                status_code=503,
                detail=f"Model '{requested}' belum siap: {reason}",
            )
        return requested

    for candidate in (os.environ.get("DEFAULT_MODEL"), FALLBACK_MODEL):
        if candidate and candidate in MODEL_REGISTRY and model_availability(candidate)[0]:
            return candidate

    raise HTTPException(status_code=503, detail="Tidak ada model yang siap dipakai.")


def get_llm(model_id: str):
    """Bangun (dan cache) objek LLM untuk model_id."""
    if model_id in _llm_cache:
        return _llm_cache[model_id]

    spec = MODEL_REGISTRY[model_id]
    provider = spec["provider"]

    if provider == "ollama":
        llm = OllamaLLM(
            model=model_id,
            temperature=0.0,
            num_predict=512,
            timeout=120,
        )
    else:
        llm = ChatOpenAI(
            model=model_id,
            temperature=0.0,
            max_tokens=512,
            timeout=120,
            api_key=OPENAI_API_KEY,
        )

    _llm_cache[model_id] = llm
    print(f"🤖 LLM siap: {model_id} ({provider})")
    return llm


# ── Small-talk router ──────────────────────────────────────────────────────
# Sapaan, ucapan terima kasih, dan pertanyaan meta dijawab tanpa Chroma.
# Tujuannya dua: user tidak lagi dapat "Informasi tidak tersedia", dan
# metrik RAGAS tetap murni mengukur jalur RAG (sapaan tidak ada di eval set).
SMALLTALK_MAX_WORDS = 7

GREETING_REPLY = (
    "Halo! Saya GymBot, asisten gym dan nutrisi. "
    "Silakan tanyakan soal latihan, teknik gerakan, atau kebutuhan gizi — "
    "misalnya \"cara melakukan dumbbell bench press\" atau "
    "\"berapa kebutuhan protein per kg berat badan\"."
)
THANKS_REPLY = (
    "Sama-sama! Kalau masih ada pertanyaan soal latihan atau nutrisi, "
    "silakan tanyakan lagi."
)
ASK_INTENT_REPLY = (
    "Tentu, silakan tanyakan. Saya menjawab dari koleksi dokumen latihan "
    "dan nutritional yang tersedia, jadi boleh tanya tentang exercise, "
    "teknik gerakan, atau kebutuhan gizi."
)
IDENTITY_REPLY = (
    "Saya GymBot, asisten gym dan nutrisi berbasis RAG. "
    "Jawaban saya disusun dari dokumen yang tersimpan, "
    "bukan dari pengetahuan umum model."
)
CAPABILITY_REPLY = (
    "Saya bisa menjawab pertanyaan tentang latihan fisik, teknik gerakan, "
    "dan kebutuhan gizi — misalnya gerakan, otot yang terlibat, "
    "program latihan, protein, hingga pedoman Kemenkes RI."
)
BYE_REPLY = "Sampai jumpa! Stay safe dan tetap semangat latihan."
APOLOGY_REPLY = "Tidak apa-apa. Silakan tanyakan apa yang ingin kamu tahu."

ASK_INTENT_RE = re.compile(
    r"\b(aku|saya|kak|lo|kamu)\s+(mau|ingin|bisa|boleh)\s+(tanya|nanya|bertanya)\b"
    r"|\b(tanya|nanya)\s+(dong|ya|nih|sih)\b"
)
THANKS_RE    = re.compile(r"^(terima kasih|makasih|mksh|thanks|thank you|tq)( banyak| ya| kak| banyak sekali)?$")
BYE_RE       = re.compile(r"^(bye|dadah|dah|sampai jumpa|selamat tinggal|goodbye)( ya| kak)?$")
APOLOGY_RE   = re.compile(r"^(maaf|maafkan|sorry|permisi)( ya| kak)?$")
IDENTITY_RE  = re.compile(r"^(kamu siapa|siapa kamu|nama kamu|kamu apa|apa kamu|kamu bot|kamu robot|kamu asisten)")
CAPABILITY_RE = re.compile(r"^(apa (yang|saja|yg) bisa|apa saja yang bisa|bisa apa|kamu bisa apa|apa yg bisa|kamu bisa nanya)")
GREETING_RE  = re.compile(r"^(hai|haii|halo|hello|hi|hey|hei|ohai|hola)( dong| ya| kak| sis| semua)?$")
TIME_GREETING_RE = re.compile(
    r"^(selamat )?(pagi|siang|sore|malam|petang|subah)( hari| ya| kak| dong)?$"
)


def smalltalk_reply(message: str) -> str | None:
    """Balasan singkat untuk sapaan/percakapan ringan, TANPA retrieval.

    Mengembalikan None kalau pesan bukan small talk, supaya pemanggil
    tetap berjalan melalui pipeline RAG seperti biasa.
    """
    text = re.sub(r"[^\w\s]", " ", message.lower())
    text = re.sub(r"\s+", " ", text).strip()

    if not text or len(text.split()) > SMALLTALK_MAX_WORDS:
        return None

    if ASK_INTENT_RE.search(text):
        return ASK_INTENT_REPLY
    if THANKS_RE.match(text):
        return THANKS_REPLY
    if BYE_RE.match(text):
        return BYE_REPLY
    if APOLOGY_RE.match(text):
        return APOLOGY_REPLY
    if IDENTITY_RE.match(text):
        return IDENTITY_REPLY
    if CAPABILITY_RE.match(text):
        return CAPABILITY_REPLY
    if GREETING_RE.match(text) or TIME_GREETING_RE.match(text):
        return GREETING_REPLY

    return None


PROMPT_TEMPLATE = """Kamu adalah asisten ahli gym dan nutrisi makanan.
Jawab pertanyaan berikut HANYA berdasarkan konteks dokumen yang diberikan.
Berikan jawaban MAKSIMAL 3 kalimat, langsung ke inti pertanyaan.
Hindari pengulangan dan informasi yang tidak ditanya.
Jika informasi tidak tersedia, katakan: "Informasi tidak tersedia."

Konteks: {context}
Pertanyaan: {question}
Jawaban singkat (maks 3 kalimat):"""

prompt = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

# Cache vectorstore & chain supaya tidak reload setiap request
_retriever_cache: dict = {}
_chain_cache: dict = {}


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def get_chroma_path(chunk_size: int, overlap: int, top_k: int) -> str:
    CHROMA_MAP = {
        (64,   0,   3):  "chroma_db_cs64_ov0_k3",
        (64,   10,  5):  "chroma_db_cs64_ov6_k5",
        (128,  0,   3):  "chroma_db_cs128_ov0_k3",
        (128,  10,  5):  "chroma_db_cs128_ov13_k5",
        (256,  0,   3):  "chroma_db_cs256_ov0_k3",
        (256,  10,  5):  "chroma_db_cs256_ov25_k5",
        (256,  20,  10): "chroma_db_cs256_ov50_k10",
        (256,  30,  5):  "chroma_db_cs256_ov77_k5",
        (512,  0,   3):  "chroma_db_cs512_ov0_k3",
        (512,  10,  5):  "chroma_db_cs512_ov50_k5",
        (512,  20,  10): "chroma_db_cs512_ov100_k10",
        (512,  30,  5):  "chroma_db_cs512_ov154_k5",
        (1024, 0,   3):  "chroma_db_cs1024_ov0_k3",
        (1024, 10,  5):  "chroma_db_cs1024_ov100_k5",
        (1024, 20,  10): "chroma_db_cs1024_ov200_k10",
    }
    base   = "C:/univ docs/SKRIPSI"

    override = os.environ.get("CHROMA_OVERRIDE_PATH")
    if override:
        print(f"🧪 CHROMA_OVERRIDE_PATH aktif: {override}")
        return override

    folder = CHROMA_MAP.get((chunk_size, overlap, top_k))

    if folder is None:
        folder = "chroma_db_cs1024_ov100_k5"
        print(f"⚠️  Konfigurasi ({chunk_size},{overlap},{top_k}) tidak ditemukan, fallback ke: {folder}")

    path = f"{base}/{folder}"
    print(f"🗂️  ChromaDB path: {path}")
    return path


def get_retriever(chunk_size: int, overlap: int, top_k: int):
    """Retriever Chroma + cache, dipakai bersama oleh chain dan endpoint debug."""
    cache_key = (chunk_size, overlap, top_k)
    if cache_key in _retriever_cache:
        return _retriever_cache[cache_key]

    chroma_path = get_chroma_path(chunk_size, overlap, top_k)
    fallback_path = "C:/univ docs/SKRIPSI/chroma_db_cs1024_ov100_k5"

    try:
        vectorstore = Chroma(
            persist_directory=chroma_path,
            embedding_function=embedding
        )
        print(f"✅ ChromaDB loaded: {chroma_path}")
    except Exception as e:
        print(f"⚠️  ChromaDB fallback: {e}")
        vectorstore = Chroma(
            persist_directory=fallback_path,
            embedding_function=embedding
        )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k}
    )
    _retriever_cache[cache_key] = retriever
    return retriever


def build_chain(chunk_size: int, overlap: int, top_k: int, model_id: str):
    cache_key = (chunk_size, overlap, top_k, model_id)
    if cache_key in _chain_cache:
        return _chain_cache[cache_key]

    retriever = get_retriever(chunk_size, overlap, top_k)
    llm = get_llm(model_id)

    chain = (
        {
            "context" : retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    _chain_cache[cache_key] = (chain, retriever)
    return chain, retriever


class ChatRequest(BaseModel):
    message   : str
    chunk_size: int  = 1024
    overlap   : int  = 10
    top_k     : int  = 5
    evaluate  : bool = True
    model     : str | None = None


class ModelInfo(BaseModel):
    id          : str
    label       : str
    provider    : str
    description : str
    available   : bool
    reason      : str | None = None


class ModelsResponse(BaseModel):
    default : str | None = None
    models  : list[ModelInfo]


class EvalResult(BaseModel):
    faithfulness       : float | None = None
    response_relevancy : float | None = None
    context_precision  : float | None = None
    eval_time          : float | None = None


class MediaItem(BaseModel):
    id    : str
    name  : str
    gif   : str | None = None
    image : str | None = None


class ExerciseCard(BaseModel):
    id                : str
    name              : str
    category          : str | None = None
    body_part         : str | None = None
    equipment         : str | None = None
    primary_muscle    : str | None = None
    secondary_muscles : str | None = None
    target            : str | None = None
    source            : str | None = None
    instructions      : list[str] = []
    gif               : str | None = None
    image             : str | None = None


class ChatResponse(BaseModel):
    answer      : str
    config      : dict
    eval_result : EvalResult | None = None
    media       : list[MediaItem] = []
    exercises   : list[ExerciseCard] = []
    total_facet : int = 0
    facet_label : str | None = None


@app.get("/models", response_model=ModelsResponse)
async def list_models():
    infos: list[ModelInfo] = []
    for model_id, spec in MODEL_REGISTRY.items():
        available, reason = model_availability(model_id)
        infos.append(ModelInfo(
            id          = model_id,
            label       = spec["label"],
            provider    = spec["provider"],
            description = spec["description"],
            available   = available,
            reason      = reason,
        ))

    default = None
    for candidate in (os.environ.get("DEFAULT_MODEL"), FALLBACK_MODEL):
        if candidate and any(i.id == candidate and i.available for i in infos):
            default = candidate
            break
    if default is None:
        default = next((i.id for i in infos if i.available), None)

    return ModelsResponse(default=default, models=infos)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    smalltalk = smalltalk_reply(req.message)
    if smalltalk:
        print(f"💬 [small-talk] {req.message[:60]}")
        return ChatResponse(
            answer      = smalltalk,
            config      = {
                "chunk_size": req.chunk_size,
                "overlap"   : req.overlap,
                "top_k"     : req.top_k,
                "model"     : None,
                "routing"   : "smalltalk",
            },
            eval_result = None,
            media       = [],
        )

    model_id = resolve_model(req.model)
    chain, retriever = build_chain(req.chunk_size, req.overlap, req.top_k, model_id)

    docs   = retriever.invoke(req.message)
    answer = chain.invoke(req.message)

    print(f"💬 [{model_id}] Q: {req.message[:60]}...")
    print(f"   A: {answer[:80]}...")

    eval_result = None

    print(f"📥 evaluate={req.evaluate} | docs={len(docs)} | answer_len={len(answer)}")
    if req.evaluate and docs and answer:
        print(f"⏳ Mulai evaluasi RAGAS (judge={EVAL_MODEL})...")
        try:
            eval_llm = ChatOllama(model=EVAL_MODEL, temperature=0, format="json")
            eval_embedding = embedding  

            dataset = EvaluationDataset.from_list([{
                "user_input"        : req.message,
                "response"          : answer,
                "retrieved_contexts": [d.page_content for d in docs],
            }])

            start_eval = time.time()
            result = evaluate(
                dataset=dataset,
                metrics=[
                    Faithfulness(llm=eval_llm),
                    ResponseRelevancy(llm=eval_llm, embeddings=eval_embedding),
                    LLMContextPrecisionWithoutReference(llm=eval_llm),
                ],
                run_config=RunConfig(max_workers=1, timeout=180),
            )
            eval_time = round(time.time() - start_eval, 1)

            faith = None
            relevancy = None
            prec  = None

            if hasattr(result, "scores") and result.scores:
                row = result.scores[0]
                print(f"📊 Score keys  : {list(row.keys())}")
                print(f"📊 Score values: {row}")

                def safe_score(value):
                    if value is None:
                        return None
                    if isinstance(value, float) and np.isnan(value):
                        return None
                    return round(float(value), 3)

                faith     = safe_score(row.get("faithfulness"))
                relevancy = safe_score(row.get("answer_relevancy"))
                prec      = safe_score(row.get("llm_context_precision_without_reference"))

            eval_result = EvalResult(
                faithfulness       = faith,
                response_relevancy = relevancy,
                context_precision  = prec,
                eval_time          = eval_time,
            )
            print(f"✅ Eval selesai: F={faith} R={relevancy} P={prec} ({eval_time}s)")

        except Exception as e:
            print(f"❌ Evaluasi gagal: {e}")
            import traceback
            traceback.print_exc()
            eval_result = None

    # Kartu exercise: parse dari dokumen, lalu saring sesuai facet yang ditanya
    # (body_part / equipment) supaya "tanya shoulder" tidak memunculkan kartu kaki.
    index = build_exercise_index()
    facets = detect_facets(req.message)
    exercises = collect_exercise_cards(docs)

    # Latihan yang namanya disebut eksplisit didahulukan, supaya pertanyaan
    # spesifik ("barbell bench press") tidak dikalahkan variasi lain.
    named = [i for i in match_exercises_by_name(index, req.message)
             if i in index["by_id"]]
    if named:
        by_id = index["by_id"]
        head = [by_id[i] for i in named]
        rest = [c for c in exercises if c["id"] not in set(named)]
        exercises = head + rest
        print(f"🎯 Name match: {', '.join(by_id[i].get('name', '?') for i in named)}")

    applied: dict = {}
    if facets["body_part"] or facets["equipment"]:
        before = len(exercises)
        exercises, applied = filter_cards_by_facets(exercises, facets, index)
        print(f"🔍 Facet {applied} | kartu {before} → {len(exercises)}")

    if not exercises and named:
        exercises = [index["by_id"][i] for i in named if i in index["by_id"]]

    # Enumerasi dijalankan kalau user memang meminta daftar, atau kalau dia
    # minta gambar untuk satu bagian tubuh ("gambar latihan dada") — di situ
    #相似度 top-k terlalu sedikit dan tombol "lihat semua" memang berguna.
    # Kalau yang disebut equipment/nama spesifik ("barbell bench press"),
    # jangan dijernihkan jadi seluruh katalog equipment itu.
    browse = facets["enumeration"] or (
        facets["visual"] and facets["body_part"] and not facets["equipment"]
    )

    if browse and (facets["body_part"] or facets["equipment"]):
        seen = {c["id"] for c in exercises}
        for v in applied.get("body_part", []):
            for i in _facet_ids(index, "body_part", v):
                if i in seen or i not in index["by_id"]:
                    continue
                exercises.append(index["by_id"][i])
                seen.add(i)
        for v in applied.get("equipment", []):
            for i in _facet_ids(index, "equipment", v):
                if i in seen or i not in index["by_id"]:
                    continue
                if applied.get("body_part") and not _has_term(
                        index["by_id"][i].get("body_part"),
                        applied["body_part"][0]):
                    continue
                exercises.append(index["by_id"][i])
                seen.add(i)

    # Jangan lampirkan kartu/media kalau jawaban menyatakan tidak tersedia.
    unavailable = "informasi tidak tersedia" in answer.lower()
    if unavailable:
        exercises = []

    total_facet = len(exercises)
    exercises = exercises[:24]

    _labels = applied.get("body_part", []) + applied.get("equipment", [])
    facet_label = ", ".join(dict.fromkeys(_labels)) or None

    # Untuk intent visual, jawaban LLM sering mengarang ID ("ID: 0030") atau
    # menyangkal kartu yang sebenarnya ada ("tidak tersedia" padahal gambarnya
    # ada). Jadi jawabannya disusun dari kartu yang benar-benar retrieved.
    if facets["visual"] and exercises:
        _names = ", ".join((c.get("name") or "?") for c in exercises[:5])
        _more = f", dan {len(exercises) - 5} lainnya" if len(exercises) > 5 else ""
        _scope = f" untuk {facet_label}" if facet_label else ""
        answer = (f"Berikut {len(exercises)} latihan{_scope} beserta gambar dan "
                  f"video animasinya: {_names}{_more}. "
                  f"Klik salah satu kartu untuk melihat gerakan lengkap "
                  f"dan langkah-langkahnya.")
        unavailable = False

    media = [{"id": c["id"], "name": c.get("name", ""),
              "gif": c.get("gif"), "image": c.get("image")}
             for c in exercises]

    if exercises:
        print(f"🏏️  Kartu exercise: {len(exercises)} → "
              f"{exercises[0].get('name', '?')}"
              f" (+{total_facet - len(exercises)} lainnya)")
    if exercises:
        print(f"🃏 Kartu exercise: {', '.join(e['name'] for e in exercises)}")

    return ChatResponse(
        answer     = answer,
        config     = {
            "chunk_size": req.chunk_size,
            "overlap"   : req.overlap,
            "top_k"     : req.top_k,
            "model"     : model_id,
            "provider"  : MODEL_REGISTRY[model_id]["provider"],
            "routing"   : "rag",
        },
        eval_result  = eval_result,
        media       = media,
        exercises   = exercises,
        total_facet = total_facet,
        facet_label = facet_label,
    )


@app.get("/exercises")
async def list_exercises(body_part: str | None = None,
                         equipment: str | None = None,
                         q: str | None = None,
                         limit: int = 300):
    """Daftar exercise berdasarkan facet, untuk tombol "lihat semua".

    Dipakai saat user menanyakan enumerasi ("latihan shoulder apa saja"), di mana
    top-k similarity tidak cukup karena hanya mengembalikan beberapa dokumen.
    """
    index = build_exercise_index()
    by_id = index["by_id"]

    # Satu facet bisa berisi beberapa nilai, mis. "upper legs, lower legs"
    # dari query "latihan kaki apa saja", jadi digabung bukan ditimpa.
    def _collect(facet: str, raw: str) -> list[str]:
        out: list[str] = []
        for value in _split_values(raw):
            for i in _facet_ids(index, facet, value):
                if i not in out:
                    out.append(i)
        return out

    ids: list[str] = []
    if body_part:
        ids = _collect("body_part", body_part)
    elif equipment:
        ids = _collect("equipment", equipment)
    else:
        ids = sorted(by_id)

    if q:
        needle = q.lower().strip()
        ids = [i for i in ids if needle in by_id.get(i, {}).get("name", "").lower()]

    items = []
    for i in ids[:limit]:
        c = by_id[i]
        items.append({
            "id"       : c["id"],
            "name"     : c.get("name"),
            "body_part": c.get("body_part"),
            "equipment": c.get("equipment"),
            "gif"      : c.get("gif"),
            "image"    : c.get("image"),
        })

    return {
        "total": len(ids),
        "shown": len(items),
        "facet": body_part or equipment,
        "items": items,
    }


@app.get("/health")
async def health():
    return {
        "status"    : "ok",
        "model"     : os.environ.get("DEFAULT_MODEL", FALLBACK_MODEL),
        "embedding" : EMBEDDING_MODEL,
        "eval_model": EVAL_MODEL,
    }


@app.get("/debug/retrieval")
async def debug_retrieval(q: str = "barbell bench press", top_k: int = 5,
                          chunk_size: int = 1024, overlap: int = 10):
    """DEBUG: tampilkan dokumen yang benar-benar di-retrieve."""
    retriever = get_retriever(chunk_size, overlap, top_k)
    docs = retriever.invoke(q)
    media_idx = load_media_index()
    return {
        "chroma_path"   : get_chroma_path(chunk_size, overlap, top_k),
        "override"      : os.environ.get("CHROMA_OVERRIDE_PATH"),
        "media_index_n" : len(media_idx),
        "n_docs"        : len(docs),
        "docs"          : [
            {
                "source"  : os.path.basename(d.metadata.get("source", "")),
                "keys"    : sorted(d.metadata.keys()),
                "card"    : parse_exercise_card(d),
                "head"    : d.page_content[:70].replace("\n", " "),
            }
            for d in docs
        ],
    }