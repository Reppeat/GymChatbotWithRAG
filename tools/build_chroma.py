#!/usr/bin/env python3
"""
build_chroma.py
Build ChromaDB dari folder dataset untuk satu konfigurasi chunking.
Mencerminkan notebook RAG (Cell 4-6) tapi bisa dipanggil dari terminal.

Kenapa perlu script ini:
    Dataset bertambah 1324 file exercise -> semua chroma_db_* lama jadi basi.
    Script ini membangun vector store baru tanpa menimpa yang lama, supaya
    hasil 15 eksperimen skripsi tetap aman.

Usage:
    python build_chroma.py --chunk-size 1024 --overlap 100 --db-path "C:/univ docs/SKRIPSI/chroma_db_test_exercise"
    python build_chroma.py --chunk-size 512 --overlap 50 --db-path "C:/univ docs/SKRIPSI/chroma_db_test_exercise" --test
    python build_chroma.py --chunk-size 1024 --overlap 100 --label cs1024_ov100_k5 --force

Contoh test retrieval Indonesia:
    --test "cara melakukan squat" "latihan untuk otot lengan atas" "manfaat exercise untuk jantung"
"""

import argparse
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET    = "C:/univ docs/SKRIPSI/dataset"
BASE       = "C:/univ docs/SKRIPSI"
EMBED_MODEL = "sentence-transformers/LaBSE"
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ChromaDB untuk satu konfigurasi chunking")
    ap.add_argument("--chunk-size", type=int, required=True)
    ap.add_argument("--overlap",    type=int, required=True)
    ap.add_argument("--top-k",      type=int, default=5, help="Hanya dipakai saat --test")
    ap.add_argument("--label",      default="", help="cs{cs}_ov{ov}_k{k} untuk penamaan folder")
    ap.add_argument("--db-path",    default="")
    ap.add_argument("--test",       nargs="*", default=None, help="Pertanyaan untuk cek retrieval")
    ap.add_argument("--force",      action="store_true", help="Timpa folder db yang sudah ada")
    args = ap.parse_args()

    label   = args.label or f"cs{args.chunk_size}_ov{args.overlap}_k{args.top_k}"
    db_path = Path(args.db_path) if args.db_path else Path(f"{BASE}/chroma_db_{label}")

    if db_path.exists() and any(db_path.iterdir()):
        if not args.force:
            print(f"❌ Folder sudah ada dan berisi data: {db_path}")
            print(f"   Pakai nama lain, atau --force untuk menimpanya.")
            sys.exit(1)
        print(f"⚠️  Menimpa: {db_path}")

    from langchain_community.document_loaders import DirectoryLoader, TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma

    print("=" * 60)
    print(f"  Konfigurasi : {label}")
    print(f"  chunk_size  : {args.chunk_size}")
    print(f"  overlap     : {args.overlap}")
    print(f"  dataset     : {DATASET}")
    print(f"  db_path     : {db_path}")
    print("=" * 60)

    t0 = time.time()
    docs = DirectoryLoader(
        DATASET,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    ).load()
    print(f"📄 Dokumen dimuat : {len(docs)}")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
        separators=SEPARATORS,
    ).split_documents(docs)
    print(f"✂️  Chunks dibuat  : {len(chunks)}")
    print(f"   ({round(time.time() - t0, 1)} detik)")

    print(f"🔮 Embedding dengan {EMBED_MODEL}...")
    t1 = time.time()
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    db_path.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(db_path),
    )
    count = vectorstore._collection.count()
    print(f"✅ Chunks tersimpan : {count}")
    print(f"   ({round(time.time() - t1, 1)} detik embedding)")

    if args.test is not None:
        queries = args.test or [
            "Berapa menit minimal latihan fisik per minggu untuk orang dewasa?",
            "Apa saja makanan yang kaya protein untuk pemulihan otot?",
            "cara melakukan squat",
            "latihan untuk otot lengan atas",
            "manfaat exercise untuk kesehatan jantung",
            "bagaimana cara melakukan plank",
        ]
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": args.top_k},
        )
        for q in queries:
            print("\n" + "─" * 60)
            print(f"❓ {q}")
            for rank, d in enumerate(retriever.invoke(q), 1):
                src = Path(d.metadata.get("source", "?")).name
                print(f"  {rank}. [{src}]")
                preview = d.page_content.replace("\n", " ")
                print(f"     {preview[:160]}...")

    print("\n" + "=" * 60)
    print(f"⏱️  Total: {round(time.time() - t0, 1)} detik")


if __name__ == "__main__":
    main()