"use client";

import { useState, useRef, useEffect, useMemo } from "react";

const API = "http://localhost:8000";

interface EvalResult {
  faithfulness: number | null;
  response_relevancy: number | null;
  context_precision: number | null;
  eval_time: number | null;
}

interface MediaItem {
  id: string;
  name: string;
  gif: string | null;
  image: string | null;
}

interface ExerciseCard {
  id: string;
  name: string;
  category: string | null;
  body_part: string | null;
  equipment: string | null;
  primary_muscle: string | null;
  secondary_muscles: string | null;
  target: string | null;
  source: string | null;
  instructions: string[];
  gif: string | null;
  image: string | null;
}

interface ModelInfo {
  id: string;
  label: string;
  provider: string;
  description: string;
  available: boolean;
  reason: string | null;
}

interface Message {
  role: "user" | "assistant";
  content: string;
  eval_result?: EvalResult | null;
  media?: MediaItem[];
  exercises?: ExerciseCard[];
  model?: string | null;
  routing?: string;
  timestamp?: string;
  total_facet?: number;
  facet_label?: string | null;
}

const CS_VALUES = [64, 128, 256, 512, 1024];
const OV_VALUES = [0, 10, 20];
const TK_VALUES = [3, 5, 10];

const SAMPLE_QUESTIONS = [
  "Berapa menit aktivitas fisik intensitas sedang yang direkomendasikan per minggu?",
  "Apa yang dimaksud dengan progressive overload dalam latihan beban?",
  "Berapa gram protein per kg berat badan untuk atlet kekuatan?",
  "Berapa gram gula tambahan maksimal per hari?",
  "Apa manfaat latihan squat untuk otot?",
  "Berapa frekuensi latihan aerobik per minggu untuk pemula?",
  "Berapa batas maksimal konsumsi garam per hari?",
  "Apa saja 10 pesan gizi seimbang menurut Kemenkes RI?",
  "Berapa kebutuhan kalori harian pria dewasa aktif usia 19-30 tahun?",
  "Berapa gram buah dan sayur per hari yang direkomendasikan?",
];

const FOLLOWUP_SUGGESTIONS = [
  ["Berapa gram protein per kg berat badan untuk atlet?", "Apa sumber protein terbaik untuk gym?"],
  ["Berapa kalori yang dibakar saat latihan beban?", "Apa latihan terbaik untuk pemula?"],
  ["Apa perbedaan whey protein dan casein?", "Kapan waktu terbaik minum protein shake?"],
  ["Berapa porsi sayur per hari yang dianjurkan?", "Apa manfaat makan sayur sebelum latihan?"],
];

function getTime() {
  return new Date().toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit" });
}

/* ── Icons ─────────────────────────────────────────────────────────────── */

function IconDumbbell({ className = "" }: { className?: string }) {
  return (
    <svg className={"w-4 h-4 " + className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M6.5 6.5v11M3.5 9v6M17.5 6.5v11M20.5 9v6M6.5 12h11" />
    </svg>
  );
}

function IconSend({ className = "" }: { className?: string }) {
  return (
    <svg className={"w-4 h-4 " + className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M4 12l16-8-5 8 5 8-16-8z" />
    </svg>
  );
}

function IconTrash({ className = "" }: { className?: string }) {
  return (
    <svg className={"w-4 h-4 " + className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M4 7h16M9 7V5h6v2M6 7l1 13h10l1-13" />
    </svg>
  );
}

function IconDice({ className = "" }: { className?: string }) {
  return (
    <svg className={"w-4 h-4 " + className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <rect x="3" y="3" width="18" height="18" rx="3" />
      <circle cx="8.5" cy="8.5" r="1" fill="currentColor" />
      <circle cx="15.5" cy="15.5" r="1" fill="currentColor" />
      <circle cx="12" cy="12" r="1" fill="currentColor" />
    </svg>
  );
}

function IconCopy({ className = "" }: { className?: string }) {
  return (
    <svg className={"w-3.5 h-3.5 " + className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="9" width="12" height="12" rx="2" />
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
    </svg>
  );
}

function IconCheck({ className = "" }: { className?: string }) {
  return (
    <svg className={"w-3.5 h-3.5 " + className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
      <path d="M20 6L9 17l-5-5" />
    </svg>
  );
}

function IconArrowDown({ className = "" }: { className?: string }) {
  return (
    <svg className={"w-4 h-4 " + className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 5v14M6 13l6 6 6-6" />
    </svg>
  );
}

function IconChevron({ className = "" }: { className?: string }) {
  return (
    <svg className={"w-3.5 h-3.5 " + className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M6 9l6 6 6-6" />
    </svg>
  );
}

function IconClose({ className = "" }: { className?: string }) {
  return (
    <svg className={"w-4 h-4 " + className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M6 6l12 12M18 6L6 18" />
    </svg>
  );
}

function IconExternal({ className = "" }: { className?: string }) {
  return (
    <svg className={"w-3.5 h-3.5 " + className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M15 3h6v6M10 14L21 3M18 13v7a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h7" />
    </svg>
  );
}

/* ── Primitives ────────────────────────────────────────────────────────── */

function Stepper({
  label,
  values,
  index,
  onIndex,
  format,
}: {
  label: string;
  values: number[];
  index: number;
  onIndex: (i: number) => void;
  format: (v: number) => string;
}) {
  const value = values[index];
  return (
    <div className="flex shrink-0 items-center gap-1 rounded-lg border border-stone-200 bg-white pl-2.5 pr-1">
      <span className="text-[11px] font-medium text-stone-400">{label}</span>
      <button
        onClick={() => onIndex(Math.max(0, index - 1))}
        disabled={index === 0}
        title={`Kurangi ${label}`}
        className="flex h-6 w-6 items-center justify-center rounded-md text-stone-500 transition-colors hover:bg-stone-100 disabled:cursor-not-allowed disabled:opacity-30"
      >
        <svg className="h-3 w-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
          <path d="M5 12h14" />
        </svg>
      </button>
      <span className="min-w-[3.25rem] text-center text-xs font-semibold tabular-nums text-stone-800">
        {format(value)}
      </span>
      <button
        onClick={() => onIndex(Math.min(values.length - 1, index + 1))}
        disabled={index === values.length - 1}
        title={`Tambah ${label}`}
        className="flex h-6 w-6 items-center justify-center rounded-md text-stone-500 transition-colors hover:bg-stone-100 disabled:cursor-not-allowed disabled:opacity-30"
      >
        <svg className="h-3 w-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
          <path d="M12 5v14M5 12h14" />
        </svg>
      </button>
    </div>
  );
}

function Chip({ label, value }: { label: string; value: string | null }) {
  if (!value) return null;
  return (
    <span className="inline-flex items-baseline gap-1.5 rounded-md bg-stone-50 px-2 py-1 text-[11px]">
      <span className="text-stone-400">{label}</span>
      <span className="font-medium text-stone-700">{value}</span>
    </span>
  );
}

function ModelPicker({
  models,
  modelId,
  onSelect,
}: {
  models: ModelInfo[];
  modelId: string;
  onSelect: (id: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);
  const active = models.find((m) => m.id === modelId) ?? null;

  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (!wrapRef.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div ref={wrapRef} className="relative shrink-0">
      <button
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-haspopup="listbox"
        className="flex items-center gap-2 rounded-lg border border-stone-200 bg-white px-2.5 py-1.5 transition-colors hover:border-stone-300"
      >
        <span
          className={`h-1.5 w-1.5 rounded-full ${active?.available ? "bg-ok" : "bg-bad"}`}
        />
        <span className="text-[11px] font-medium text-stone-500">Model</span>
        <span className="text-xs font-semibold text-stone-800">
          {active ? active.label : "pilih"}
        </span>
        <IconChevron />
      </button>

      {open && (
        <div
          role="listbox"
          className="absolute bottom-full left-0 z-50 mb-2 w-80 max-h-[60vh] overflow-y-auto overscroll-contain rounded-xl border border-stone-200 bg-white shadow-lg"
        >
          {models.map((m) => (
            <button
              key={m.id}
              onClick={() => {
                if (!m.available) return;
                onSelect(m.id);
                setOpen(false);
              }}
              disabled={!m.available}
              className={`flex w-full items-start gap-3 px-3 py-2.5 text-left transition-colors ${
                m.available ? "hover:bg-stone-50" : "cursor-not-allowed opacity-45"
              }`}
            >
              <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-stone-300" />
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-stone-800">{m.label}</span>
                  <span className="rounded border border-stone-200 px-1 text-[10px] text-stone-400">
                    {m.provider}
                  </span>
                  {m.id === modelId && <IconCheck className="text-accent" />}
                </span>
                <span className="mt-0.5 block text-[11px] leading-snug text-stone-500">
                  {m.available ? m.description : m.reason}
                </span>
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function RagasToggle({ on, onToggle }: { on: boolean; onToggle: () => void }) {
  return (
    <button
      onClick={onToggle}
      className={`flex shrink-0 items-center gap-2 rounded-lg border px-2.5 py-1.5 transition-colors ${
        on
          ? "border-accent bg-accent-soft text-accent-dark"
          : "border-stone-200 bg-white text-stone-500 hover:border-stone-300"
      }`}
    >
      <span className="text-[11px] font-medium">RAGAS</span>
      <span
        className={`relative h-4 w-7 rounded-full transition-colors ${on ? "bg-accent" : "bg-stone-300"}`}
      >
        <span
          className={`absolute top-0.5 h-3 w-3 rounded-full bg-white transition-all ${on ? "left-3.5" : "left-0.5"}`}
        />
      </span>
    </button>
  );
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      onClick={() => {
        navigator.clipboard.writeText(text);
        setCopied(true);
        setTimeout(() => setCopied(false), 2000);
      }}
      title={copied ? "Tersalin" : "Salin"}
      className="rounded-md p-1 text-stone-300 transition-colors hover:bg-stone-100 hover:text-stone-600"
    >
      {copied ? <IconCheck /> : <IconCopy />}
    </button>
  );
}

function EvalBadge({ eval_result }: { eval_result: EvalResult }) {
  const metrics = [
    { label: "Faithfulness", val: eval_result.faithfulness },
    { label: "Relevancy", val: eval_result.response_relevancy },
    { label: "Precision", val: eval_result.context_precision },
  ];

  const tone = (val: number | null) => {
    if (val === null) return { text: "text-stone-400", bar: "bg-stone-300" };
    if (val >= 0.7) return { text: "text-ok", bar: "bg-ok" };
    if (val >= 0.4) return { text: "text-warn", bar: "bg-warn" };
    return { text: "text-bad", bar: "bg-bad" };
  };

  return (
    <div className="mt-3 flex flex-wrap gap-2">
      {metrics.map(({ label, val }) => {
        const t = tone(val);
        return (
          <div key={label} className="min-w-[92px] flex-1 rounded-lg bg-stone-50 px-3 py-2">
            <p className="text-[10px] uppercase tracking-wide text-stone-400">{label}</p>
            <p className={`mt-0.5 text-sm font-semibold tabular-nums ${t.text}`}>
              {val !== null ? val.toFixed(3) : "—"}
            </p>
            <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-stone-200">
              <div className={`h-full rounded-full ${t.bar}`} style={{ width: `${val !== null ? Math.round(val * 100) : 0}%` }} />
            </div>
          </div>
        );
      })}
      {eval_result.eval_time !== null && (
        <div className="flex items-center px-1 text-[11px] tabular-nums text-stone-400">
          {eval_result.eval_time}s
        </div>
      )}
    </div>
  );
}

interface ListItem {
  id: string;
  name: string | null;
  body_part: string | null;
  equipment: string | null;
  gif: string | null;
  image: string | null;
}

function AllExercisesDrawer({
  facet,
  onClose,
  onOpenCard,
}: {
  facet: string | null;
  onClose: () => void;
  onOpenCard: (card: ExerciseCard) => void;
}) {
  const [items, setItems] = useState<ListItem[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const [term, setTerm] = useState("");

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setFailed(false);
    const url = `${API}/exercises?limit=300${facet ? `&body_part=${encodeURIComponent(facet)}` : ""}`;
    fetch(url)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((d: { items: ListItem[]; total: number }) => {
        if (!alive) return;
        setItems(d.items);
        setTotal(d.total);
      })
      .catch(() => alive && setFailed(true))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, [facet]);

  const shown = useMemo(() => {
    const n = term.trim().toLowerCase();
    if (!n) return items;
    return items.filter((it) => (it.name ?? "").toLowerCase().includes(n));
  }, [items, term]);

  return (
    <>
      <div onClick={onClose} className="fixed inset-0 z-40 bg-stone-900/20" />
      <aside className="fixed right-0 top-0 z-50 flex h-full w-full flex-col border-l border-stone-200 bg-white sm:w-[560px]">
        <div className="shrink-0 border-b border-stone-200 px-5 py-4">
          <div className="flex items-center justify-between">
            <div className="min-w-0">
              <p className="text-[10px] uppercase tracking-wide text-stone-400">
                {loading ? "Memuat" : `${total} latihan`}
              </p>
              <p className="truncate text-sm font-semibold text-stone-900">
                {facet ? `Latihan ${facet}` : "Semua latihan"}
              </p>
            </div>
            <button
              onClick={onClose}
              title="Tutup"
              className="rounded-md p-1.5 text-stone-400 transition-colors hover:bg-stone-100 hover:text-stone-700"
            >
              <IconClose />
            </button>
          </div>

          <div className="mt-3 flex items-center gap-2 rounded-lg border border-stone-200 px-3 py-1.5 focus-within:border-stone-400">
            <input
              value={term}
              onChange={(e) => setTerm(e.target.value)}
              placeholder="Saring nama latihan..."
              className="w-full bg-transparent text-xs text-stone-800 outline-none placeholder:text-stone-400"
            />
            {term && (
              <button
                onClick={() => setTerm("")}
                title="Bersihkan"
                className="text-stone-300 hover:text-stone-600"
              >
                <IconClose className="h-3 w-3" />
              </button>
            )}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-5">
          {loading && <p className="text-xs text-stone-400">Memuat daftar latihan...</p>}
          {failed && (
            <p className="text-xs text-bad">
              Gagal memuat daftar. Pastikan backend berjalan di port 8000.
            </p>
          )}
          {!loading && !failed && shown.length === 0 && (
            <p className="text-xs text-stone-400">Tidak ada latihan yang cocok.</p>
          )}

          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {shown.map((it) => (
              <button
                key={it.id}
                onClick={() =>
                  onOpenCard({
                    id: it.id,
                    name: it.name ?? "",
                    category: null,
                    body_part: it.body_part,
                    equipment: it.equipment,
                    primary_muscle: null,
                    secondary_muscles: null,
                    target: null,
                    source: null,
                    instructions: [],
                    gif: it.gif,
                    image: it.image,
                  })
                }
                className="group overflow-hidden rounded-lg border border-stone-200 bg-white text-left transition-colors hover:border-stone-300"
              >
                {it.gif || it.image ? (
                  <img
                    src={`${API}${it.gif ?? it.image}`}
                    alt={it.name ?? ""}
                    className="h-24 w-full bg-stone-100 object-cover"
                    loading="lazy"
                  />
                ) : (
                  <span className="block h-24 w-full bg-stone-100" />
                )}
                <span className="block px-2 py-1.5">
                  <span className="block truncate text-[11px] font-medium text-stone-800">
                    {it.name}
                  </span>
                  <span className="block truncate text-[10px] text-stone-400">
                    {it.body_part ?? "—"}
                  </span>
                </span>
              </button>
            ))}
          </div>
        </div>
      </aside>
    </>
  );
}

/* ── Result cards (ringkas di chat, detail di drawer) ───────────────────── */

function ResultCards({
  cards,
  total,
  facet,
  onOpen,
  onShowAll,
}: {
  cards: ExerciseCard[];
  total: number;
  facet: string | null;
  onOpen: (card: ExerciseCard) => void;
  onShowAll: () => void;
}) {
  if (!cards?.length) return null;
  const hidden = Math.max(0, total - cards.length);

  return (
    <div className="mt-3 flex flex-col gap-1.5">
      {cards.map((c) => (
        <button
          key={c.id}
          onClick={() => onOpen(c)}
          className="group flex items-center gap-3 rounded-lg border border-stone-200 bg-white p-2 text-left transition-colors hover:border-stone-300"
        >
          {c.gif || c.image ? (
            <img
              src={`${API}${c.gif ?? c.image}`}
              alt={c.name}
              className="h-12 w-12 shrink-0 rounded-md bg-stone-100 object-cover"
              loading="lazy"
            />
          ) : (
            <span className="h-12 w-12 shrink-0 rounded-md bg-stone-100" />
          )}
          <span className="min-w-0 flex-1">
            <span className="block truncate text-[13px] font-medium text-stone-800">{c.name}</span>
            <span className="mt-0.5 block truncate text-[11px] text-stone-400">
              {c.primary_muscle ?? "—"}
              {c.body_part ? ` · ${c.body_part}` : ""}
              {c.instructions.length ? ` · ${c.instructions.length} langkah` : ""}
            </span>
          </span>
          <IconExternal className="shrink-0 text-stone-300 transition-colors group-hover:text-stone-500" />
        </button>
      ))}

      {hidden > 0 && (
        <button
          onClick={onShowAll}
          className="mt-1 flex items-center justify-center gap-2 rounded-lg border border-dashed border-stone-300 px-4 py-2.5 text-xs font-medium text-stone-600 transition-colors hover:border-stone-400 hover:bg-stone-50"
        >
          Lihat semua {total} latihan
          {facet ? <span className="text-stone-400">({facet})</span> : null}
          <IconChevron />
        </button>
      )}
    </div>
  );
}

function MediaStrip({ media }: { media: MediaItem[] }) {
  if (!media?.length) return null;
  return (
    <div className="mt-3 flex gap-2 overflow-x-auto pb-1" style={{ scrollbarWidth: "thin" }}>
      {media.map((m) => (
        <figure key={m.id} className="w-[128px] shrink-0 overflow-hidden rounded-lg border border-stone-200 bg-white">
          <img
            src={`${API}${m.gif ?? m.image}`}
            alt={m.name}
            className="h-[128px] w-full bg-stone-100 object-cover"
            loading="lazy"
          />
          <figcaption className="line-clamp-2 px-2 py-1.5 text-[10px] leading-snug text-stone-500">
            {m.name}
          </figcaption>
        </figure>
      ))}
    </div>
  );
}

function DetailDrawer({
  card,
  onClose,
}: {
  card: ExerciseCard;
  onClose: () => void;
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const tags = [
    { label: "Otot utama", value: card.primary_muscle },
    { label: "Pendukung", value: card.secondary_muscles },
    { label: "Target", value: card.target },
    { label: "Alat", value: card.equipment },
    { label: "Area tubuh", value: card.body_part },
  ].filter((t) => t.value);

  return (
    <>
      <div onClick={onClose} className="fixed inset-0 z-40 bg-stone-900/20" />
      <aside className="fixed right-0 top-0 z-50 flex h-full w-full flex-col border-l border-stone-200 bg-white sm:w-[460px]">
        <div className="flex h-14 shrink-0 items-center justify-between border-b border-stone-200 px-5">
          <div className="min-w-0">
            <p className="text-[10px] uppercase tracking-wide text-stone-400">#{card.id}</p>
            <p className="truncate text-sm font-semibold text-stone-900">{card.name}</p>
          </div>
          <button
            onClick={onClose}
            title="Tutup"
            className="rounded-md p-1.5 text-stone-400 transition-colors hover:bg-stone-100 hover:text-stone-700"
          >
            <IconClose />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto">
          {card.gif || card.image ? (
            <div className="border-b border-stone-200 bg-stone-50 p-5">
              <img
                src={`${API}${card.gif ?? card.image}`}
                alt={card.name}
                className="mx-auto max-h-64 w-full rounded-lg bg-white object-contain"
              />
            </div>
          ) : null}

          <div className="px-5 py-5">
            {tags.length > 0 && (
              <div className="mb-6 flex flex-wrap gap-1.5">
                {tags.map((t) => (
                  <Chip key={t.label} label={t.label} value={t.value} />
                ))}
              </div>
            )}

            <p className="text-[11px] font-semibold uppercase tracking-wide text-stone-400">
              Langkah
            </p>
            {card.instructions.length > 0 ? (
              <ol className="mt-3 flex flex-col gap-3">
                {card.instructions.map((s, i) => (
                  <li key={i} className="flex gap-3 text-[13px] leading-relaxed text-stone-700">
                    <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-accent-soft text-[10px] font-semibold text-accent-dark">
                      {i + 1}
                    </span>
                    <span>{s.replace(/^\d+\.\s*/, "")}</span>
                  </li>
                ))}
              </ol>
            ) : (
              <p className="mt-2 text-[13px] text-stone-400">Langkah tidak tersedia.</p>
            )}

            {card.source && (
              <p className="mt-6 border-t border-stone-100 pt-4 text-[11px] text-stone-400">
                Sumber: {card.source}
              </p>
            )}
          </div>
        </div>
      </aside>
    </>
  );
}

/* ── Page ──────────────────────────────────────────────────────────────── */

export default function Home() {
  const [messages, setMessages]     = useState<Message[]>([]);
  const [input, setInput]           = useState("");
  const [loading, setLoading]       = useState(false);
  const [evalMode, setEvalMode]     = useState(false);
  const [csIdx, setCsIdx]           = useState(3);
  const [ovIdx, setOvIdx]           = useState(1);
  const [tkIdx, setTkIdx]           = useState(2);
  const [models, setModels]         = useState<ModelInfo[]>([]);
  const [modelId, setModelId]       = useState("");
  const [detail, setDetail]         = useState<ExerciseCard | null>(null);
  const [listFacet, setListFacet]   = useState<string | null>(null);
  const [showScrollBtn, setShowScrollBtn] = useState(false);

  const bottomRef   = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const chatRef     = useRef<HTMLDivElement>(null);

  const chunkSize   = CS_VALUES[csIdx];
  const overlap     = OV_VALUES[ovIdx];
  const topK        = TK_VALUES[tkIdx];
  const hasMessages = messages.length > 0;

  useEffect(() => {
    fetch(`${API}/models`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((data: { default: string | null; models: ModelInfo[] }) => {
        setModels(data.models);
        if (data.default) setModelId(data.default);
      })
      .catch(() =>
        setModels([
          {
            id: "mistral:latest",
            label: "Mistral 7B",
            provider: "ollama",
            description: "Lokal via Ollama",
            available: false,
            reason: "Backend tidak merespons di :8000",
          },
        ])
      );
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ block: "end" });
  }, [messages, loading]);

  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = Math.min(ta.scrollHeight, 160) + "px";
  }, [input]);

  useEffect(() => {
    const el = chatRef.current;
    if (!el) return;
    const onScroll = () => {
      setShowScrollBtn(el.scrollHeight - el.scrollTop - el.clientHeight > 200);
    };
    el.addEventListener("scroll", onScroll);
    return () => el.removeEventListener("scroll", onScroll);
  }, []);

  const sendMessage = async (text?: string) => {
    const msg = text || input;
    if (!msg.trim() || loading) return;

    setMessages((prev) => [...prev, { role: "user", content: msg, timestamp: getTime() }]);
    setInput("");
    setLoading(true);

    try {
      const res = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: msg,
          chunk_size: chunkSize,
          overlap,
          top_k: topK,
          evaluate: evalMode,
          model: modelId || null,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail ?? `HTTP ${res.status}`);

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.answer,
          eval_result: data.eval_result ?? null,
          media: data.media ?? [],
          exercises: data.exercises ?? [],
          model: data.config?.model ?? null,
          routing: data.config?.routing ?? "rag",
          timestamp: getTime(),
          total_facet: data.total_facet ?? 0,
          facet_label: data.facet_label ?? null,
        },
      ]);
    } catch (err) {
      const msgErr = err instanceof Error ? err.message : "Kesalahan tidak diketahui";
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `Permintaan gagal: ${msgErr}`, timestamp: getTime() },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <div className="flex h-screen bg-stone-100 text-stone-800">
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Header tipis */}
        <header className="flex h-14 shrink-0 items-center justify-between border-b border-stone-200 bg-white px-5">
          <div className="flex items-center gap-2.5">
            <span className="flex h-7 w-7 items-center justify-center rounded-md bg-accent text-white">
              <IconDumbbell />
            </span>
            <span className="text-sm font-semibold text-stone-900">GymBot</span>
            <span className="hidden text-[11px] text-stone-400 sm:inline">
              Berbasis dokumen retrieval
            </span>
          </div>

          <div className="flex items-center gap-1">
            {hasMessages && (
              <span className="mr-1 text-[11px] tabular-nums text-stone-400">
                {messages.filter((m) => m.role === "user").length} pertanyaan
              </span>
            )}
            <button
              onClick={() => sendMessage(SAMPLE_QUESTIONS[Math.floor(Math.random() * SAMPLE_QUESTIONS.length)])}
              disabled={loading}
              title="Pertanyaan acak"
              className="rounded-md p-2 text-stone-400 transition-colors hover:bg-stone-100 hover:text-stone-700 disabled:opacity-40"
            >
              <IconDice />
            </button>
            <button
              onClick={() => setMessages([])}
              disabled={loading || !hasMessages}
              title="Chat baru"
              className="rounded-md p-2 text-stone-400 transition-colors hover:bg-stone-100 hover:text-stone-700 disabled:opacity-40"
            >
              <IconTrash />
            </button>
          </div>
        </header>

        {/* Konten */}
        <main ref={chatRef} className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-3xl px-5 py-8">
            {!hasMessages ? (
              <div className="flex flex-col items-center pt-10 text-center">
                <span className="flex h-12 w-12 items-center justify-center rounded-xl bg-accent text-white">
                  <IconDumbbell className="h-6 w-6" />
                </span>
                <h1 className="mt-5 text-xl font-semibold text-stone-900">
                  Tanya apa saja soal latihan
                </h1>
                <p className="mt-2 max-w-md text-sm leading-relaxed text-stone-500">
                  Jawaban disusun dari dokumen yang tersimpan — 1.334 exercise,
                  pedoman Kemenkes, dan guideline PIS. Di luar dokumen, sistem
                  akan bilang tidak tersedia.
                </p>

                <div className="mt-8 grid w-full grid-cols-1 gap-2 sm:grid-cols-2">
                  {SAMPLE_QUESTIONS.slice(0, 6).map((q, i) => (
                    <button
                      key={i}
                      onClick={() => sendMessage(q)}
                      className="rounded-lg border border-stone-200 bg-white px-4 py-3 text-left text-xs leading-relaxed text-stone-600 transition-colors hover:border-stone-300 hover:bg-stone-50"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="flex flex-col gap-7">
                {messages.map((msg, i) => (
                  <div key={i}>
                    {msg.role === "user" ? (
                      <div className="flex justify-end">
                        <div className="max-w-[85%]">
                          <div className="mb-1 flex justify-end">
                            {msg.timestamp && (
                              <span className="text-[10px] text-stone-400">{msg.timestamp}</span>
                            )}
                          </div>
                          <p className="whitespace-pre-wrap rounded-2xl rounded-tr-sm bg-stone-900 px-4 py-2.5 text-sm leading-relaxed text-stone-50">
                            {msg.content}
                          </p>
                        </div>
                      </div>
                    ) : (
                      <div>
                        <div className="mb-1.5 flex items-center gap-2">
                          <span className="flex h-5 w-5 items-center justify-center rounded bg-accent text-white">
                            <IconDumbbell className="h-3 w-3" />
                          </span>
                          <span className="text-[11px] font-semibold text-stone-700">GymBot</span>
                          {msg.model && (
                            <span className="rounded border border-stone-200 px-1.5 py-px text-[10px] text-stone-400">
                              {models.find((m) => m.id === msg.model)?.label ?? msg.model}
                            </span>
                          )}
                          {msg.routing === "smalltalk" && (
                            <span className="text-[10px] text-stone-300">tanpa retrieval</span>
                          )}
                          {msg.timestamp && (
                            <span className="text-[10px] text-stone-400">{msg.timestamp}</span>
                          )}
                          <span className="ml-auto">
                            <CopyButton text={msg.content} />
                          </span>
                        </div>

                        <p className="whitespace-pre-wrap text-[15px] leading-relaxed text-stone-800">
                          {msg.content}
                        </p>

                        {msg.exercises && msg.exercises.length > 0 && (
                          <ResultCards
                            cards={msg.exercises}
                            total={msg.total_facet ?? msg.exercises.length}
                            facet={msg.facet_label ?? null}
                            onOpen={setDetail}
                            onShowAll={() => setListFacet(msg.facet_label ?? null)}
                          />
                        )}
                        {msg.exercises && msg.exercises.length === 0 && msg.media && msg.media.length > 0 && (
                          <MediaStrip media={msg.media} />
                        )}
                        {msg.eval_result && <EvalBadge eval_result={msg.eval_result} />}

                        {i === messages.length - 1 && !loading && (
                          <div className="mt-3 flex flex-wrap gap-1.5">
                            {FOLLOWUP_SUGGESTIONS[i % FOLLOWUP_SUGGESTIONS.length].map((q) => (
                              <button
                                key={q}
                                onClick={() => sendMessage(q)}
                                className="rounded-full border border-stone-200 bg-white px-3 py-1.5 text-[11px] text-stone-500 transition-colors hover:border-stone-300 hover:text-stone-800"
                              >
                                {q}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                ))}

                {loading && (
                  <div className="flex items-center gap-2 text-[13px] text-stone-400">
                    <span className="flex gap-1">
                      <span className="h-1.5 w-1.5 rounded-full bg-stone-300" />
                      <span className="h-1.5 w-1.5 rounded-full bg-stone-300" />
                      <span className="h-1.5 w-1.5 rounded-full bg-stone-300" />
                    </span>
                    {evalMode ? "Mengambil konteks, menghitung RAGAS..." : "Mengambil konteks..."}
                  </div>
                )}

                <div ref={bottomRef} />
              </div>
            )}
          </div>
        </main>

        {showScrollBtn && (
          <button
            onClick={() => bottomRef.current?.scrollIntoView({ block: "end" })}
            title="Ke bawah"
            className="absolute bottom-36 right-6 flex h-8 w-8 items-center justify-center rounded-full border border-stone-200 bg-white text-stone-400 transition-colors hover:text-stone-700"
          >
            <IconArrowDown />
          </button>
        )}

        {/* Composer + parameter pills */}
        <div className="shrink-0 border-t border-stone-200 bg-white px-5 py-3">
          <div className="mx-auto max-w-3xl">
            <div className="mb-2.5 flex flex-wrap items-center gap-1.5">
              <ModelPicker models={models} modelId={modelId} onSelect={setModelId} />
              <Stepper label="Chunk" values={CS_VALUES} index={csIdx} onIndex={setCsIdx} format={(v) => `${v}`} />
              <Stepper label="Overlap" values={OV_VALUES} index={ovIdx} onIndex={setOvIdx} format={(v) => `${v}%`} />
              <Stepper label="Top-k" values={TK_VALUES} index={tkIdx} onIndex={setTkIdx} format={(v) => `${v}`} />
              <RagasToggle on={evalMode} onToggle={() => setEvalMode(!evalMode)} />
            </div>

            <div className="flex items-end gap-3 rounded-xl border border-stone-300 bg-white px-4 py-2.5 transition-colors focus-within:border-stone-400">
              <textarea
                ref={textareaRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Tanyakan tentang latihan gym atau nutrisi..."
                rows={1}
                className="max-h-40 flex-1 resize-none bg-transparent py-1 text-sm leading-relaxed text-stone-800 outline-none placeholder:text-stone-400"
              />
              <button
                onClick={() => sendMessage()}
                disabled={loading || !input.trim()}
                className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent text-white transition-colors hover:bg-accent-dark disabled:cursor-not-allowed disabled:bg-stone-200 disabled:text-stone-400"
              >
                <IconSend />
              </button>
            </div>

            <p className="mt-2 text-center text-[10px] text-stone-400">
              Enter untuk kirim · Shift+Enter untuk baris baru
            </p>
          </div>
        </div>
      </div>

      {listFacet !== null && (
        <AllExercisesDrawer
          facet={listFacet}
          onClose={() => setListFacet(null)}
          onOpenCard={(c) => {
            setListFacet(null);
            setDetail(c);
          }}
        />
      )}

      {detail && <DetailDrawer card={detail} onClose={() => setDetail(null)} />}
    </div>
  );
}