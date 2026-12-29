"use client";

import { useState, useRef, useEffect } from "react";

const BACKEND = "http://localhost:8000/chat";
const CONFIG  = { chunk_size: 1024, overlap: 10, top_k: 5, evaluate: true };

const QUESTIONS = [
  "Berapa menit aktivitas fisik intensitas sedang yang direkomendasikan per minggu untuk orang dewasa?",
  "Berapa menit aktivitas fisik intensitas tinggi yang direkomendasikan per minggu untuk orang dewasa?",
  "Apa target global untuk mengurangi ketidakaktifan fisik pada tahun 2030?",
  "Berapa menit aktivitas fisik per hari yang direkomendasikan untuk anak-anak usia 5-17 tahun?",
  "Apa manfaat aktivitas fisik reguler bagi kesehatan?",
  "Apa yang dimaksud dengan prinsip FITT-VP dalam pedoman latihan fisik?",
  "Berapa set dan repetisi yang direkomendasikan untuk latihan kekuatan otot?",
  "Apa yang dimaksud dengan progressive overload dalam latihan beban?",
  "Berapa frekuensi latihan kardiovaskular per minggu yang direkomendasikan untuk pemula?",
  "Apa perbedaan latihan aerobik intensitas sedang dan tinggi?",
  "Berapa menit aktivitas aerobik intensitas sedang yang direkomendasikan per minggu?",
  "Apa manfaat aktivitas fisik bagi kesehatan mental?",
  "Berapa hari per minggu latihan kekuatan direkomendasikan?",
  "Apa yang dimaksud dengan aktivitas fisik intensitas ringan?",
  "Bagaimana aktivitas fisik aerobik didefinisikan dalam pedoman kesehatan?",
  "Berapa gram protein per kg berat badan yang direkomendasikan untuk atlet kekuatan?",
  "Berapa gram karbohidrat per kg berat badan yang direkomendasikan untuk atlet daya tahan?",
  "Apa rekomendasi waktu konsumsi protein setelah latihan?",
  "Berapa kebutuhan energi harian atlet daya tahan?",
  "Apa fungsi lemak dalam diet atlet?",
  "Berapa gram gula tambahan maksimal yang direkomendasikan per hari?",
  "Berapa persen kalori dari lemak jenuh yang direkomendasikan per hari?",
  "Apa rekomendasi konsumsi sayuran per hari?",
  "Berapa gram serat yang direkomendasikan per hari untuk orang dewasa?",
  "Apa yang dimaksud dengan pola makan sehat dalam pedoman gizi?",
  "Berapa Angka Kecukupan Gizi protein untuk laki-laki usia 19-29 tahun?",
  "Apa saja 10 pesan gizi seimbang?",
  "Berapa porsi nasi yang direkomendasikan per hari untuk orang dewasa?",
  "Apa yang dimaksud dengan Tumpeng Gizi Seimbang?",
  "Berapa kebutuhan air minum per hari?",
  "Berapa gram natrium maksimal yang direkomendasikan per hari?",
  "Apa rekomendasi mengenai konsumsi lemak trans?",
  "Berapa porsi ikan yang direkomendasikan per minggu?",
  "Apa manfaat konsumsi biji-bijian utuh bagi kesehatan?",
  "Berapa batas konsumsi daging merah yang direkomendasikan per minggu?",
  "Berapa gram buah dan sayuran per hari yang direkomendasikan untuk diet sehat?",
  "Berapa persen total energi dari gula bebas yang direkomendasikan?",
  "Berapa gram garam yang direkomendasikan per hari?",
  "Berapa persen total energi dari lemak jenuh yang direkomendasikan?",
  "Apa yang dimaksud dengan diet sehat?",
];

interface EvalResult {
  faithfulness      : number | null;
  context_precision : number | null;
  eval_time         : number | null;
}

interface TestResult {
  no            : number;
  question      : string;
  answer        : string;
  eval_result   : EvalResult | null;
  response_time : number;
  status        : "running" | "done" | "error";
  error?        : string;
}

/* ----------------------------- helpers ----------------------------- */

function getScoreTone(val: number | null | undefined) {
  if (val === null || val === undefined) return "border-white/15 text-white/40";
  if (val >= 0.7) return "border-white text-white";
  if (val >= 0.4) return "border-white/50 text-white/70";
  return "border-white/25 text-white/35";
}

function getRowTone(result: TestResult) {
  if (result.status === "running") return "border-white/60";
  if (result.status === "error")   return "border-white/20";
  const f   = result.eval_result?.faithfulness ?? 0;
  const p   = result.eval_result?.context_precision ?? 0;
  const avg = (f + p) / 2;
  if (avg >= 0.7) return "border-white/40";
  if (avg >= 0.4) return "border-white/20";
  return "border-white/10";
}

function nanAvg(arr: (number | null | undefined)[]) {
  const clean = arr.filter((v): v is number => v !== null && v !== undefined && !isNaN(v));
  if (!clean.length) return null;
  return clean.reduce((a, b) => a + b, 0) / clean.length;
}

/* ------------------------- starfield backdrop ------------------------- */

function Starfield() {
  const [stars, setStars] = useState<{ x: number; y: number; s: number; d: number }[]>([]);

  useEffect(() => {
    const arr = Array.from({ length: 140 }, () => ({
      x: Math.random() * 100,
      y: Math.random() * 100,
      s: Math.random() * 1.6 + 0.4,
      d: Math.random() * 4 + 2,
    }));
    setStars(arr);
  }, []);

  return (
    <div className="fixed inset-0 -z-10 overflow-hidden bg-black">
      {stars.map((star, i) => (
        <span
          key={i}
          className="absolute rounded-full bg-white animate-twinkle"
          style={{
            left: `${star.x}%`,
            top: `${star.y}%`,
            width: `${star.s}px`,
            height: `${star.s}px`,
            animationDuration: `${star.d}s`,
            animationDelay: `${(i % 10) * 0.3}s`,
            opacity: 0.5,
          }}
        />
      ))}
      {/* subtle vignette so content stays readable */}
      <div className="absolute inset-0 bg-gradient-to-b from-black/40 via-transparent to-black/60" />
    </div>
  );
}

/* ----------------------------- stat card ----------------------------- */

function StatCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="border border-white/15 rounded-xl p-3 bg-black/40 backdrop-blur-sm transition-colors hover:border-white/30">
      <p className="text-[11px] text-white/40 mb-1 tracking-wide uppercase">{label}</p>
      <p className="text-2xl font-light text-white tabular-nums">{value}</p>
    </div>
  );
}

/* -------------------------------- page -------------------------------- */

export default function AutoTest() {
  const [results, setResults] = useState<TestResult[]>([]);
  const [running, setRunning] = useState(false);
  const stopRef               = useRef(false);
  const bottomRef             = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [results]);

  const doneResults = results.filter(r => r.status === "done");
  const avgFaith    = nanAvg(doneResults.map(r => r.eval_result?.faithfulness));
  const avgPrec     = nanAvg(doneResults.map(r => r.eval_result?.context_precision));
  const avgTime     = nanAvg(doneResults.map(r => r.response_time));
  const progress    = (results.length / QUESTIONS.length) * 100;

  async function startTest() {
    if (running) return;
    setRunning(true);
    stopRef.current = false;
    setResults([]);

    for (let i = 0; i < QUESTIONS.length; i++) {
      if (stopRef.current) break;

      const no = i + 1;
      const q  = QUESTIONS[i];

      setResults(prev => [...prev, {
        no, question: q, answer: "",
        eval_result: null, response_time: 0, status: "running",
      }]);

      const start = Date.now();
      try {
        const res  = await fetch(BACKEND, {
          method : "POST",
          headers: { "Content-Type": "application/json" },
          body   : JSON.stringify({ message: q, ...CONFIG }),
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);

        const data          = await res.json();
        const response_time = parseFloat(((Date.now() - start) / 1000).toFixed(1));

        setResults(prev => prev.map(r =>
          r.no === no ? {
            ...r,
            status       : "done",
            answer       : data.answer ?? "",
            eval_result  : data.eval_result ?? null,
            response_time,
          } : r
        ));
      } catch (e: unknown) {
        setResults(prev => prev.map(r =>
          r.no === no ? {
            ...r, status: "error",
            error: e instanceof Error ? e.message.substring(0, 80) : "Backend offline",
          } : r
        ));
      }

      if (i < QUESTIONS.length - 1 && !stopRef.current) {
        await new Promise(resolve => setTimeout(resolve, 3000));
      }
    }

    setRunning(false);
  }

  function stopTest() {
    stopRef.current = true;
    setRunning(false);
  }

  return (
    <main className="relative min-h-screen text-white p-6 font-light">
      <Starfield />

      <style jsx global>{`
        @keyframes twinkle {
          0%, 100% { opacity: 0.15; transform: scale(1); }
          50%      { opacity: 0.9;  transform: scale(1.4); }
        }
        .animate-twinkle { animation: twinkle ease-in-out infinite; }

        @keyframes rise {
          from { opacity: 0; transform: translateY(8px); }
          to   { opacity: 1; transform: translateY(0); }
        }
        .animate-rise { animation: rise 0.35s ease-out both; }

        @keyframes pulseRing {
          0%   { box-shadow: 0 0 0 0 rgba(255,255,255,0.25); }
          70%  { box-shadow: 0 0 0 6px rgba(255,255,255,0); }
          100% { box-shadow: 0 0 0 0 rgba(255,255,255,0); }
        }
        .animate-pulse-ring { animation: pulseRing 1.6s ease-out infinite; }
      `}</style>

      <div className="relative max-w-4xl mx-auto">

        {/* Header */}
        <div className="flex items-center justify-between mb-6 animate-rise">
          <div>
            <h1 className="text-xl font-medium text-white tracking-tight">GymBot Auto Test</h1>
            <p className="text-sm text-white/40 mt-1">
              Evaluasi otomatis {QUESTIONS.length} pertanyaan dengan skor RAGAS real-time
            </p>
          </div>
          <div className="flex gap-2 flex-wrap justify-end">
            <span className="text-[11px] px-3 py-1 rounded-full border border-white/25 text-white/70">
              cs:{CONFIG.chunk_size} · ov:{CONFIG.overlap}% · k:{CONFIG.top_k}
            </span>
            <span className="text-[11px] px-3 py-1 rounded-full border border-white text-white flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-white animate-pulse-ring" />
              Eval: ON
            </span>
          </div>
        </div>

        {/* Controls */}
        <div className="flex items-center gap-3 mb-4 flex-wrap animate-rise" style={{ animationDelay: "60ms" }}>
          {!running ? (
            <button onClick={startTest}
              className="px-5 py-2 rounded-lg border border-white text-white text-sm hover:bg-white hover:text-black transition-all duration-200">
              ▶ Mulai Auto Test
            </button>
          ) : (
            <button onClick={stopTest}
              className="px-5 py-2 rounded-lg border border-white/40 text-white/80 text-sm hover:border-white hover:text-white transition-all duration-200">
              ■ Stop
            </button>
          )}
          {!running && results.length > 0 && (
            <button onClick={() => setResults([])}
              className="px-5 py-2 rounded-lg border border-white/15 text-white/50 text-sm hover:text-white hover:border-white/40 transition-all duration-200">
              Bersihkan
            </button>
          )}
          <div className="flex-1 flex items-center gap-3 min-w-[120px]">
            <div className="flex-1 h-1.5 bg-white/10 rounded-full overflow-hidden">
              <div className="h-full bg-white rounded-full transition-all duration-500 ease-out"
                style={{ width: `${progress}%` }} />
            </div>
            <span className="text-[11px] text-white/40 min-w-[40px] tabular-nums">
              {results.length}/{QUESTIONS.length}
            </span>
          </div>
        </div>

        {/* Stats */}
        <div className="grid grid-cols-4 gap-3 mb-4 animate-rise" style={{ animationDelay: "120ms" }}>
          <StatCard label="Selesai" value={`${doneResults.length}/${QUESTIONS.length}`} />
          <StatCard label="Avg Faithfulness" value={avgFaith !== null ? avgFaith.toFixed(3) : "—"} />
          <StatCard label="Avg Precision" value={avgPrec !== null ? avgPrec.toFixed(3) : "—"} />
          <StatCard label="Avg Waktu" value={avgTime !== null ? `${avgTime.toFixed(1)}s` : "—"} />
        </div>

        {/* Results */}
        <div className="flex flex-col gap-2">
          {results.length === 0 && (
            <div className="text-center py-16 text-white/30 text-sm border border-dashed border-white/15 rounded-xl animate-rise" style={{ animationDelay: "180ms" }}>
              Klik &ldquo;Mulai Auto Test&rdquo; untuk menjalankan {QUESTIONS.length} pertanyaan secara otomatis
            </div>
          )}

          {results.map((r, idx) => (
            <div key={r.no}
              className={`border rounded-xl p-3 transition-all duration-300 bg-black/50 backdrop-blur-sm animate-rise ${getRowTone(r)}`}
              style={{ animationDelay: `${Math.min(idx, 8) * 40}ms` }}>

              <div className="flex items-center gap-3">
                <span className="text-[11px] text-white/40 font-medium min-w-[40px] tabular-nums">
                  {String(r.no).padStart(2, "0")}/{QUESTIONS.length}
                </span>
                <span className="text-sm text-white/85 flex-1 truncate">{r.question}</span>
                {r.status === "running" && (
                  <span className="flex gap-1">
                    {[0, 1, 2].map(d => (
                      <span key={d}
                        className="w-1 h-1 bg-white rounded-full animate-bounce"
                        style={{ animationDelay: `${d * 150}ms` }}
                      />
                    ))}
                  </span>
                )}
                {r.status === "done"  && <span className="text-white">✓</span>}
                {r.status === "error" && <span className="text-white/40">✗</span>}
              </div>

              {r.status === "done" && r.answer && (
                <p className="text-[12px] text-white/50 mt-2 pt-2 border-t border-white/10 leading-relaxed">
                  {r.answer.substring(0, 200)}{r.answer.length > 200 ? "..." : ""}
                </p>
              )}

              {r.status === "error" && (
                <p className="text-[12px] text-white/40 mt-2 pt-2 border-t border-white/10">
                  {r.error}
                </p>
              )}

              {r.status === "done" && (
                <div className="flex gap-2 mt-2 flex-wrap">
                  <span className={`text-[11px] px-2 py-0.5 rounded-full border ${getScoreTone(r.eval_result?.faithfulness)}`}>
                    Faith: {r.eval_result?.faithfulness != null
                      ? r.eval_result.faithfulness.toFixed(3) : "N/A"}
                  </span>
                  <span className={`text-[11px] px-2 py-0.5 rounded-full border ${getScoreTone(r.eval_result?.context_precision)}`}>
                    Prec: {r.eval_result?.context_precision != null
                      ? r.eval_result.context_precision.toFixed(3) : "N/A"}
                  </span>
                  {r.eval_result?.eval_time != null && (
                    <span className="text-[11px] px-2 py-0.5 rounded-full border border-white/10 text-white/35">
                      eval: {r.eval_result.eval_time}s
                    </span>
                  )}
                  <span className="text-[11px] px-2 py-0.5 rounded-full border border-white/10 text-white/35">
                    {r.response_time}s
                  </span>
                </div>
              )}
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        <div className="mt-6 text-center">
          <a href="/" className="text-[12px] text-white/30 hover:text-white transition-colors">
            ← Kembali ke chatbot
          </a>
        </div>

      </div>
    </main>
  );
}