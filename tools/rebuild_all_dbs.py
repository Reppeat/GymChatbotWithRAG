#!/usr/bin/env python3
"""
rebuild_all_dbs.py
Bangun ulang 15 vector store sesuai konfigurasi eksperimen skripsi.

Kenapa perlu:
    chroma_db_* yang lama dibangun sebelum 1324 file exercise masuk, jadi
    isinya hanya guideline. Akibatnya retrieval tidak pernah bisa menjawab
    pertanyaan tentang latihan/gambar, dan card selalu kosong.

Catatan:
    - Folder lama sudah di-backup, tapi build tetap pakai --force supaya nama
      folder di CHROMA_MAP pada backend/main.py tetap sama.
    - Collection name dikunci "langchain" supaya cocok dengan backend.
    - Setiap konfigurasi dicek jumlah chunk exercise-nya; kalau nol, build
      dianggap gagal dan dilaporkan.

Usage:
    python rebuild_all_dbs.py
    python rebuild_all_dbs.py --only cs1024_ov100_k5
    python rebuild_all_dbs.py --keep-going
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET     = "C:/univ docs/SKRIPSI/dataset"
BASE        = "C:/univ docs/SKRIPSI"
EMBED_MODEL = "sentence-transformers/LaBSE"
COLLECTION  = "langchain"
SEPARATORS  = ["\n\n", "\n", ". ", " ", ""]

# (chunk_size, overlap, top_k) -> nama folder, harus sama dengan CHROMA_MAP
# di backend/main.py.
CONFIGS = [
    (64,   0,   3,  "chroma_db_cs64_ov0_k3"),
    (64,   10,  5,  "chroma_db_cs64_ov6_k5"),
    (128,  0,   3,  "chroma_db_cs128_ov0_k3"),
    (128,  10,  5,  "chroma_db_cs128_ov13_k5"),
    (256,  0,   3,  "chroma_db_cs256_ov0_k3"),
    (256,  10,  5,  "chroma_db_cs256_ov25_k5"),
    (256,  20,  10, "chroma_db_cs256_ov50_k10"),
    (256,  30,  5,  "chroma_db_cs256_ov77_k5"),
    (512,  0,   3,  "chroma_db_cs512_ov0_k3"),
    (512,  10,  5,  "chroma_db_cs512_ov50_k5"),
    (512,  20,  10, "chroma_db_cs512_ov100_k10"),
    (512,  30,  5,  "chroma_db_cs512_ov154_k5"),
    (1024, 0,   3,  "chroma_db_cs1024_ov0_k3"),
    (1024, 10,  5,  "chroma_db_cs1024_ov100_k5"),
    (1024, 20,  10, "chroma_db_cs1024_ov200_k10"),
]

PROBE_QUERIES = [
    "cara melakukan squat",
    "latihan untuk otot lengan atas",
    "gambar latihan bench press",
]


def build_one(chunk_size: int, overlap: int, top_k: int, folder: str) -> dict:
    from langchain_community.document_loaders import DirectoryLoader, TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma

    db_path = Path(BASE) / folder
    t0 = time.time()

    # Folder harus dibersihkan dulu. Chroma.from_documents Menambah chunk ke
    # collection yang sudah ada, jadi tanpa ini hasil build lama ikut tertinggal
    # dan counts-nya tidak bisa dipercaya.
    if db_path.exists():
        shutil.rmtree(db_path)
    db_path.mkdir(parents=True, exist_ok=True)

    print("=" * 66, flush=True)
    print(f"  {folder}   chunk_size={chunk_size} overlap={overlap} top_k={top_k}",
          flush=True)
    print("=" * 66, flush=True)

    docs = DirectoryLoader(
        DATASET,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    ).load()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=SEPARATORS,
    ).split_documents(docs)
    print(f"📄 dokumen={len(docs)}  ✂️ chunks={len(chunks)}", flush=True)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(db_path),
        collection_name=COLLECTION,
    )

    store = Chroma(
        embedding_function=embeddings,
        persist_directory=str(db_path),
        collection_name=COLLECTION,
    )

    total = store._collection.count()
    ex_ids = {
        os.path.basename(d.metadata.get("source", "")).split("_", 1)[0]
        for d in chunks
    }
    ex_ids = {i for i in ex_ids if len(i) == 4 and i.isdigit()}
    print(f"✅ total chunks={total}  exercise={len(ex_ids)}", flush=True)

    # Sanity check Retrieval: harusnya exercise muncul di top-k.
    retriever = store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
    hits: dict = {}
    for q in PROBE_QUERIES:
        got = []
        for d in retriever.invoke(q):
            name = os.path.basename(d.metadata.get("source", "?"))
            if name[:4].isdigit():
                got.append(name)
        hits[q] = got[:3]
        print(f"   🔎 {q} -> {got[:3]}", flush=True)

    ok = total > 0 and len(ex_ids) > 1000
    if not ok:
        print(f"❌ build {folder} TIDAK memenuhi syarat (chunks={total}, exercise={len(ex_ids)})",
              flush=True)

    return {
        "folder"    : folder,
        "chunk_size": chunk_size,
        "overlap"   : overlap,
        "top_k"     : top_k,
        "chunks"    : total,
        "exercises" : len(ex_ids),
        "probe"     : hits,
        "seconds"   : round(time.time() - t0, 1),
        "ok"        : ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="Hanya build folder tertentu")
    ap.add_argument("--keep-going", action="store_true",
                    help="Lanjut meski ada build yang gagal")
    args = ap.parse_args()

    targets = [c for c in CONFIGS if not args.only or c[3] in args.only]
    if not targets:
        print("Tidak ada konfigurasi yang cocok dengan --only")
        sys.exit(1)

    print(f"Membangun {len(targets)}/{len(CONFIGS)} vector store")
    print(f"Dataset : {DATASET}")
    print(f"Backup  : sudah dilakukan manual, folder lama akan ditimpa\n")

    results = []
    for i, (cs, ov, k, folder) in enumerate(targets, 1):
        print(f"\n### [{i}/{len(targets)}] {folder}", flush=True)
        try:
            res = build_one(cs, ov, k, folder)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            res = {"folder": folder, "chunks": 0, "exercises": 0,
                   "seconds": 0, "ok": False, "error": str(exc)}
            if not args.keep_going:
                print("\nBerhenti. Pakai --keep-going untuk lanjut.")
                results.append(res)
                break
        results.append(res)
        print(f"⏱️  {res['seconds']} detik", flush=True)

    out = Path(__file__).resolve().parent / "rebuild_report.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                   encoding="utf-8")

    print("\n" + "=" * 66)
    print("RINGKASAN")
    print("=" * 66)
    for r in results:
        flag = "OK  " if r.get("ok") else "GAGAL"
        print(f"  {flag} {r['folder']:<30} chunks={r.get('chunks',0):<7} "
              f"exercise={r.get('exercises',0):<6} {r.get('seconds',0)}s")

    bad = [r for r in results if not r.get("ok")]
    print(f"\nBerhasil : {len(results) - len(bad)}/{len(results)}")
    print(f"Laporan  : {out}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()