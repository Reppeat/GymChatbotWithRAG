# GymBot RAG — Chatbot Kebugaran & Nutrisi (Skripsi)

**Implementasi RAG Menggunakan Mistral-7B untuk Chatbot Kebugaran dan Nutrisi**

Repository ini adalah **arsip kode dan dokumentasi hasil penelitian/skripsi** untuk keperluan portofolio dan tinjauan akademik.

> **Catatan penting:** Ini bukan paket aplikasi yang siap dijalankan. Korpus dokumen, media latihan, vector store, dan kredensial **tidak disertakan** dalam repository ini, sehingga program tidak dapat dioperasikan langsung dari klon repository. Seluruh kode, data hasil riset, dan dokumentasi dilindungi hak cipta; tidak diperkenankan menjalankan, memodifikasi, atau memakai ulang tanpa izin penulis.

---

## Ringkasan Penelitian

Chatbot tanya-jawab seputar gym dan nutrisi berbasis **RAG (*Retrieval-Augmented Generation*)** yang menjawab mengacu pada dokumen pedoman resmi, dilengkapi kartu latihan bergambar, filter atribut latihan, serta evaluasi kualitas jawaban menggunakan **RAGAS**.

### Fitur yang Dibangun

- **Jawaban berbasis sumber** — retrieval dari korpus dokumen pedoman resmi (WHO, Kemenkes RI, ACSM, dll.) sebelum dirangkai oleh model bahasa.
- **Kartu latihan + media** — nama, kategori, bagian tubuh, alat, otot utama/pendukung, langkah gerakan, serta GIF/gambar referensi.
- **Deteksi facet** — pengenalan atribut dari pertanyaan (body part, equipment, otot, nama latihan) untuk mempersempit hasil pencarian.
- **Pilihan model** — Mistral-7B (Ollama) atau `gpt-4o-mini` (OpenAI), dengan pengecekan ketersediaan model.
- **Panel evaluasi RAGAS** — *Faithfulness*, *Response Relevancy*, dan *LLM Context Precision Without Reference*.
- **Kontrol parameter RAG** — variasi `chunk_size`, `chunk_overlap`, dan `top_k` pada antarmuka.
- **Otomasi pengujian** — skrip auto-ask berbasis Playwright dan runner eksperimen notebook.

---

## Teknologi

| Lapisan | Stack |
|---|---|
| Backend | Python 3.12, FastAPI, LangChain (`langchain-ollama`, `langchain-openai`, `langchain-community`, `langchain-core`) |
| Embedding & Vector Store | `sentence-transformers/LaBSE` + ChromaDB |
| Model Bahasa | Mistral-7B via Ollama / opsional `gpt-4o-mini` via OpenAI |
| Frontend | Next.js 16, React 19, TypeScript, Tailwind CSS 4 |
| Evaluasi | RAGAS, Jupyter Notebook, Playwright |
| Korpus | Dokumen pedoman `.txt` + 1324 data latihan (hasil konversi dataset latihan) |

---

## Struktur Repository

```text
.
├── backend/
│   ├── main.py                     # FastAPI: /chat, /models, /exercises, /health, /debug/retrieval
│   ├── auto_ask.py, auto_askv2.py  # Skrip otomasi pengiriman pertanyaan evaluasi
│   ├── eval_questions*.txt         # Daftar pertanyaan evaluasi backend
│   ├── .env.example                # Template variabel lingkungan (tanpa nilai kredensial)
│   └── gymbot_autoask_results/     # Arsip hasil evaluasi (CSV)
├── frontend/
│   ├── app/page.tsx                # Antarmuka chat + kontrol parameter + kartu latihan
│   ├── app/autotest/page.tsx       # Halaman auto-test
│   └── public/                     # Aset ikon & avatar
├── tools/
│   ├── convert_exercises_dataset.py  # Konversi dataset latihan ke korpus .txt + terjemahan
│   ├── build_chroma.py               # Pembangunan vector store per konfigurasi
│   ├── rebuild_all_dbs.py            # Pembangunan ulang seluruh konfigurasi
│   └── rebuild_report.json           # Laporan hasil pembangunan ulang
├── rag_gym_ragas_skripsi_1(testingv2).ipynb        # Notebook eksperimen beserta output
├── rag_gym_ragas_skripsi_1(testingv2)_CLEAN.ipynb  # Versi Ringkas
├── run_all_experiments.py / .log     # Runner otomatis 15 eksperimen
├── auto_test.py                      # Skrip pengujian 15 pertanyaan + RAGAS
├── eval_questions*.txt               # 50 pertanyaan evaluasi (40 dokumen resmi + 10 umum)
├── chart_comparison.png, chart_heatmap.png  # Visualisasi perbandingan & heatmap skor
└── gymbot_autoask_results/           # Arsip hasil auto-ask (CSV)
```

---

## Eksperimen & Hasil Evaluasi

Notebook evaluasi menjalankan **15 kombinasi** parameter chunking dan retrieval:

| No | chunk_size | overlap | top_k | No | chunk_size | overlap | top_k |
|---|---|---|---|---|---|---|---|
| 1 | 64 | 0 | 3 | 9 | 512 | 0 | 3 |
| 2 | 64 | 6 | 5 | 10 | 512 | 50 | 5 |
| 3 | 128 | 0 | 3 | 11 | 512 | 100 | 10 |
| 4 | 128 | 13 | 5 | 12 | 512 | 154 | 5 |
| 5 | 256 | 0 | 3 | 13 | 1024 | 0 | 3 |
| 6 | 256 | 25 | 5 | 14 | 1024 | 100 | 5 |
| 7 | 256 | 50 | 10 | 15 | 1024 | 200 | 10 |
| 8 | 256 | 77 | 5 | | | | |

- **Metrik RAGAS:** Faithfulness, Response Relevancy, LLM Context Precision Without Reference.
- **Dataset evaluasi:** 40 pertanyaan dari dokumen resmi + 10 pertanyaan umum seputar gym & nutrisi.
- **Visualisasi:** `chart_comparison.png` (perbandingan skor antar eksperimen) dan `chart_heatmap.png` (heatmap skor).
- **Arsip hasil:** `gymbot_autoask_results/*.csv`, `backend/gymbot_autoask_results/*.csv`, dan output pada notebook utama.

---

## Hak Cipta & Penggunaan

Repository ini dipublikasikan **hanya untuk dilihat sebagai dokumentasi/portofolio akademik**. Tidak ada lisensi penggunaan ulang yang diberikan (*All rights reserved*). Kredensial, dataset, media, dan basis data vektor sengaja tidak disertakan. Untuk pertanyaan akademik atau permintaan izin, silakan hubungi penulis.

**Disclaimer:** Konten aplikasi dan hasil evaluasi bersifat informasi umum penelitian, bukan nasihat medis, diagnostik, atau pengganti konsultasi dengan dokter/ahli gizi.
