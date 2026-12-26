"use client";

// Interactive visualizations for the first batch. Each is self-contained:
// local state only, controls beside the visual they change.
import { useEffect, useMemo, useState } from "react";

const YELLOW = "#f2c14e";
const TEAL = "#2dd4bf";
const INDIGO = "#a79bff";
const PINK = "#f472b6";
const GRID = "rgba(255,255,255,0.12)";
const DIMT = "rgba(238,240,243,0.65)";

function Stage({ children, label }: { children: React.ReactNode; label: string }) {
  return (
    <div role="img" aria-label={label} className="rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-4 sm:p-6 overflow-hidden shadow-xl">
      {children}
    </div>
  );
}
function Slider({ label, value, min, max, step, onChange, format }: {
  label: string; value: number; min: number; max: number; step: number;
  onChange: (v: number) => void; format?: (v: number) => string;
}) {
  return (
    <label className="flex items-center gap-3 text-sm min-h-[40px]">
      <span className="w-28 shrink-0 text-[var(--dim)]">{label}</span>
      <input aria-label={label} type="range" className="flex-1 min-w-0" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(Number(e.target.value))} />
      <span className="font-mono2 w-16 text-right text-sm">{format ? format(value) : value}</span>
    </label>
  );
}
function Readout({ items }: { items: [string, string][] }) {
  return (
    <div className="flex flex-wrap gap-x-5 gap-y-1 mt-3 font-mono2 text-sm" aria-live="polite">
      {items.map(([k, v]) => (
        <span key={k}><span style={{ color: DIMT }}>{k} </span><span style={{ color: YELLOW }}>{v}</span></span>
      ))}
    </div>
  );
}

/* ---------- Linear Regression ---------- */
const LR_POINTS: [number, number][] = [[1, 2.1], [2, 2.9], [3, 4.2], [4, 4.8], [5, 6.1], [6, 6.7], [7, 8.2], [8, 8.9]];
export function LinearRegressionViz() {
  const [m, setM] = useState(0.6);
  const [b, setB] = useState(2.2);
  const [fitting, setFitting] = useState(false);
  useEffect(() => {
    if (!fitting) return;
    const id = setInterval(() => {
      setM((v) => v + (0.98 - v) * 0.12);
      setB((v) => v + (1.05 - v) * 0.12);
    }, 50);
    const stop = setTimeout(() => setFitting(false), 1800);
    return () => { clearInterval(id); clearTimeout(stop); };
  }, [fitting]);
  const mse = LR_POINTS.reduce((s, [x, y]) => s + (y - (m * x + b)) ** 2, 0) / LR_POINTS.length;
  const W = 520, H = 300, px = (x: number) => 40 + (x / 9) * (W - 70), py = (y: number) => H - 30 - (y / 11) * (H - 60);
  return (
    <div>
      <Stage label={`Scatter plot with regression line slope ${m.toFixed(2)}, intercept ${b.toFixed(2)}, MSE ${mse.toFixed(2)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[0, 2, 4, 6, 8, 10].map((y) => (
            <g key={y}><line x1={40} x2={W - 30} y1={py(y)} y2={py(y)} stroke={GRID} /><text x={32} y={py(y) + 4} fill={DIMT} fontSize={11} textAnchor="end">{y}</text></g>
          ))}
          {LR_POINTS.map(([x, y], i) => (
            <line key={i} x1={px(x)} x2={px(x)} y1={py(y)} y2={py(m * x + b)} stroke={PINK} strokeDasharray="3 3" strokeWidth={1.5} />
          ))}
          <line x1={px(0)} y1={py(b)} x2={px(9)} y2={py(m * 9 + b)} stroke={YELLOW} strokeWidth={3.5} strokeLinecap="round" style={{ transition: "all .12s linear" }} />
          {LR_POINTS.map(([x, y], i) => <circle key={i} cx={px(x)} cy={py(y)} r={6} fill={TEAL} stroke="#101826" strokeWidth={2} />)}
          <text x={W - 30} y={H - 8} fill={DIMT} fontSize={11} textAnchor="end">hours studied →</text>
        </svg>
        <Readout items={[["ŷ =", `${m.toFixed(2)}x ${b >= 0 ? "+" : "−"} ${Math.abs(b).toFixed(2)}`], ["MSE", mse.toFixed(3)], ["best ≈", "0.13"]]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Slope (m)" value={m} min={0} max={1.6} step={0.01} onChange={setM} format={(v) => v.toFixed(2)} />
        <Slider label="Intercept (b)" value={b} min={-1} max={4} step={0.01} onChange={setB} format={(v) => v.toFixed(2)} />
        <div className="flex flex-wrap gap-2 mt-2">
          <button type="button" className="px-4 py-2 rounded-full bg-[var(--accent)] text-[var(--on-accent)] font-medium min-h-[40px]" onClick={() => setFitting(true)}>▶ Animate: fit the line</button>
          <button type="button" className="px-4 py-2 rounded-full border border-[var(--border)] min-h-[40px]" onClick={() => { setFitting(false); setM(0.6); setB(2.2); }}>Reset line</button>
        </div>
        <p className="text-sm text-[var(--dim)] mt-2">Pink threads are residuals. Press play and watch the line settle where MSE is lowest — or drag the sliders and hunt yourself (slope ≈ 0.98, intercept ≈ 1.05).</p>
      </div>
    </div>
  );
}

/* ---------- Gradient Descent ---------- */
export function GradientDescentViz() {
  const [lr, setLr] = useState(0.15);
  const [path, setPath] = useState<number[]>([0]);
  const [running, setRunning] = useState(false);
  const w = path[path.length - 1] ?? 0;
  const loss = (x: number) => (x - 3) ** 2;
  const step = () => setPath((p) => {
    const cur = p[p.length - 1] ?? 0;
    const next = cur - lr * 2 * (cur - 3);
    return [...p.slice(-40), Math.max(-4, Math.min(10, next))];
  });
  useEffect(() => {
    if (!running) return;
    const id = setInterval(step, 350);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, lr]);
  const W = 520, H = 300, px = (x: number) => 40 + ((x + 1) / 8) * (W - 70), py = (y: number) => H - 30 - (Math.min(y, 16) / 16) * (H - 60);
  const curve = Array.from({ length: 81 }, (_, i) => { const x = -1 + i * 0.1; return `${px(x)},${py(loss(x))}`; }).join(" ");
  const diverged = Math.abs(w - 3) > 6;
  return (
    <div>
      <Stage label={`Loss curve with ball at w equals ${w.toFixed(2)}, loss ${loss(w).toFixed(2)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          <polyline points={curve} fill="none" stroke={INDIGO} strokeWidth={3} />
          {path.map((x, i) => <circle key={i} className={i === path.length - 1 ? "viz-ball" : undefined} cx={px(x)} cy={py(loss(x))} r={i === path.length - 1 ? 10 : 4} fill={i === path.length - 1 ? YELLOW : "rgba(242,193,78,0.45)"} stroke="#101826" strokeWidth={2} />)}
          <text x={px(3)} y={H - 8} fill={DIMT} fontSize={11} textAnchor="middle">minimum w = 3</text>
        </svg>
        <Readout items={[["w", w.toFixed(3)], ["loss", loss(w).toFixed(3)], ["steps", String(path.length - 1)], ...(diverged ? [["state", "DIVERGING"] as [string, string]] : [])]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Learning rate η" value={lr} min={0.01} max={1.2} step={0.01} onChange={setLr} format={(v) => v.toFixed(2)} />
        <div className="flex flex-wrap gap-2 mt-1">
          <button type="button" className="px-4 py-2 rounded-full bg-[var(--accent)] text-[var(--on-accent)] font-medium min-h-[40px]" onClick={step}>Step once</button>
          <button type="button" className="px-4 py-2 rounded-full border border-[var(--border)] min-h-[40px]" onClick={() => setRunning((r) => !r)}>{running ? "Pause" : "Play"}</button>
          <button type="button" className="px-4 py-2 rounded-full border border-[var(--border)] min-h-[40px]" onClick={() => { setPath([0]); setRunning(false); }}>Reset</button>
        </div>
        <p className="text-sm text-[var(--dim)] mt-2">η ≈ 0.5 jumps straight to the bottom. η above 1.0 overshoots further every step — try it.</p>
      </div>
    </div>
  );
}

/* ---------- Logistic Regression ---------- */
const LOG_POINTS: [number, number][] = [[0.5, 0], [1, 0], [1.5, 1], [2, 0], [2.5, 0], [3, 1], [3.5, 0], [4, 1], [4.5, 1], [5, 1], [5.5, 0], [6, 1], [6.5, 1], [7, 1]];
const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
export function LogisticViz() {
  const [thr, setThr] = useState(0.5);
  const [sweeping, setSweeping] = useState(false);
  useEffect(() => {
    if (!sweeping) return;
    let dir = 1;
    const id = setInterval(() => setThr((v) => {
      let n = v + dir * 0.02;
      if (n >= 0.95) { n = 0.95; dir = -1; }
      if (n <= 0.05) { n = 0.05; dir = 1; }
      return n;
    }), 60);
    return () => clearInterval(id);
  }, [sweeping]);
  const prob = (x: number) => sigmoid(1.1 * x - 3.6);
  const stats = LOG_POINTS.reduce((s, [x, y]) => {
    const pred = prob(x) >= thr ? 1 : 0;
    if (pred === 1 && y === 1) s.tp++; else if (pred === 1) s.fp++; else if (y === 1) s.fn++; else s.tn++;
    return s;
  }, { tp: 0, fp: 0, fn: 0, tn: 0 });
  const W = 520, H = 300, px = (x: number) => 40 + (x / 8) * (W - 70), py = (p: number) => H - 30 - p * (H - 60);
  const curve = Array.from({ length: 81 }, (_, i) => { const x = i * 0.1; return `${px(x)},${py(prob(x))}`; }).join(" ");
  // x where prob == thr
  const xThr = (Math.log(thr / (1 - thr)) + 3.6) / 1.1;
  return (
    <div>
      <Stage label={`Sigmoid curve with threshold ${thr.toFixed(2)}; ${stats.tp} true positives, ${stats.fp} false positives, ${stats.fn} false negatives`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[0, 0.5, 1].map((p) => (
            <g key={p}><line x1={40} x2={W - 30} y1={py(p)} y2={py(p)} stroke={GRID} /><text x={32} y={py(p) + 4} fill={DIMT} fontSize={11} textAnchor="end">{p.toFixed(1)}</text></g>
          ))}
          <line x1={40} x2={W - 30} y1={py(thr)} y2={py(thr)} stroke={PINK} strokeWidth={2} strokeDasharray="6 4" />
          {xThr > 0 && xThr < 8 && <line x1={px(xThr)} x2={px(xThr)} y1={py(0)} y2={py(1)} stroke={PINK} strokeWidth={1} strokeDasharray="2 4" opacity={0.6} />}
          <polyline points={curve} fill="none" stroke={YELLOW} strokeWidth={3} />
          {LOG_POINTS.map(([x, y], i) => {
            const pred = prob(x) >= thr ? 1 : 0;
            const wrong = pred !== y;
            return <circle key={i} cx={px(x)} cy={py(y === 1 ? 0.93 : 0.07)} r={7} fill={y === 1 ? TEAL : INDIGO} stroke={wrong ? PINK : "#101826"} strokeWidth={wrong ? 3 : 2} />;
          })}
          <text x={W - 30} y={H - 8} fill={DIMT} fontSize={11} textAnchor="end">hours studied →</text>
          <text x={46} y={py(0.93) - 12} fill={TEAL} fontSize={11}>passed</text>
          <text x={46} y={py(0.07) + 20} fill={INDIGO} fontSize={11}>failed</text>
        </svg>
        <Readout items={[["TP", String(stats.tp)], ["FP", String(stats.fp)], ["FN", String(stats.fn)], ["TN", String(stats.tn)]]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Threshold" value={thr} min={0.05} max={0.95} step={0.01} onChange={setThr} format={(v) => v.toFixed(2)} />
        <div className="flex flex-wrap gap-2 mt-1">
          <button type="button" className="px-4 py-2 rounded-full bg-[var(--accent)] text-[var(--on-accent)] font-medium min-h-[40px]" onClick={() => setSweeping((v) => !v)}>{sweeping ? "Pause sweep" : "▶ Sweep the threshold"}</button>
        </div>
        <p className="text-sm text-[var(--dim)] mt-2">Pink-ringed points are misclassified. Sweep the threshold and watch points flip class: lower = fewer missed passes (FN↓), more false alarms (FP↑).</p>
      </div>
    </div>
  );
}

/* ---------- K-Means ---------- */
type Pt = [number, number];
const KM_POINTS: Pt[] = [[1, 2], [1.5, 3], [2, 1.5], [2.5, 2.5], [1, 4], [7, 7], [8, 6.5], [7.5, 8], [8.5, 7.5], [6.5, 8.5], [7, 1.5], [8, 2], [7.5, 3], [8.5, 1], [6.5, 2.5]];
const KM_COLORS = [TEAL, YELLOW, PINK];
const KM_STARTS: Pt[][] = [[[2, 6], [5, 5], [8, 4]], [[1, 1], [9, 9], [9, 1]], [[5, 9], [2, 2], [8, 8]]];
export function KMeansViz() {
  const [seed, setSeed] = useState(0);
  const [centroids, setCentroids] = useState<Pt[]>(KM_STARTS[0] as Pt[]);
  const [iter, setIter] = useState(0);
  const [running, setRunning] = useState(false);
  const assign = KM_POINTS.map((p) => {
    let best = 0, bd = Infinity;
    centroids.forEach((c, i) => { const d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2; if (d < bd) { bd = d; best = i; } });
    return best;
  });
  const inertia = KM_POINTS.reduce((s, p, i) => { const c = centroids[assign[i] ?? 0] as Pt; return s + (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2; }, 0);
  const step = () => {
    setCentroids((cs) => cs.map((c, k) => {
      const members = KM_POINTS.filter((_, i) => assign[i] === k);
      if (!members.length) return c;
      return [members.reduce((s, p) => s + p[0], 0) / members.length, members.reduce((s, p) => s + p[1], 0) / members.length] as Pt;
    }));
    setIter((i) => i + 1);
  };
  useEffect(() => {
    if (!running) return;
    const id = setInterval(step, 700);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, centroids]);
  const reset = (s: number) => { setSeed(s); setCentroids(KM_STARTS[s % KM_STARTS.length] as Pt[]); setIter(0); setRunning(false); };
  const W = 520, H = 320, px = (x: number) => 30 + (x / 10) * (W - 60), py = (y: number) => H - 25 - (y / 10) * (H - 50);
  return (
    <div>
      <Stage label={`K-Means scatter, iteration ${iter}, inertia ${inertia.toFixed(1)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {KM_POINTS.map((p, i) => {
            const c = centroids[assign[i] ?? 0] as Pt;
            return <line key={`l${i}`} x1={px(p[0])} y1={py(p[1])} x2={px(c[0])} y2={py(c[1])} stroke={KM_COLORS[assign[i] ?? 0]} strokeWidth={1} opacity={0.35} />;
          })}
          {KM_POINTS.map((p, i) => <circle key={i} cx={px(p[0])} cy={py(p[1])} r={6} fill={KM_COLORS[assign[i] ?? 0]} stroke="#101826" strokeWidth={2} />)}
          {centroids.map((c, k) => (
            <g key={k} className="viz-move" style={{ transform: `translate(${px(c[0])}px, ${py(c[1])}px)` }}>
              <path d="M-11,-11 L11,11 M11,-11 L-11,11" stroke={KM_COLORS[k]} strokeWidth={4} strokeLinecap="round" />
              <circle r={14} fill="none" stroke={KM_COLORS[k]} strokeWidth={2} />
            </g>
          ))}
        </svg>
        <Readout items={[["iteration", String(iter)], ["inertia (SSE)", inertia.toFixed(1)], ["K", "3"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <button type="button" className="px-4 py-2 rounded-full bg-[var(--accent)] text-[var(--on-accent)] font-medium min-h-[40px]" onClick={step}>Step: assign + move centroids</button>
        <button type="button" className="px-4 py-2 rounded-full border border-[var(--border)] min-h-[40px]" onClick={() => setRunning((r) => !r)}>{running ? "Pause" : "Play"}</button>
        <button type="button" className="px-4 py-2 rounded-full border border-[var(--border)] min-h-[40px]" onClick={() => reset(seed + 1)}>New random start</button>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">✕ marks are centroids. Each step: points join the nearest centroid (color), then centroids move to their members' mean. Inertia only falls.</p>
    </div>
  );
}

/* ---------- Confusion Matrix ---------- */
export function ConfusionViz() {
  const [tp, setTp] = useState(8); const [fp, setFp] = useState(4);
  const [fn, setFn] = useState(2); const [tn, setTn] = useState(86);
  const precision = tp + fp ? tp / (tp + fp) : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  const acc = (tp + tn) / Math.max(1, tp + fp + fn + tn);
  const cell = (label: string, v: number, good: boolean) => (
    <div className="rounded-[10px] p-4 text-center" style={{ background: good ? "rgba(45,212,191,0.16)" : "rgba(244,114,182,0.16)", border: `1px solid ${good ? TEAL : PINK}` }}>
      <div className="font-mono2 text-3xl" style={{ color: good ? TEAL : PINK }}>{v}</div>
      <div className="text-xs mt-1" style={{ color: DIMT }}>{label}</div>
    </div>
  );
  const bar = (label: string, v: number, color: string) => (
    <div className="flex items-center gap-3 text-sm">
      <span className="w-20 shrink-0" style={{ color: DIMT }}>{label}</span>
      <div className="flex-1 h-3 rounded-full" style={{ background: "rgba(255,255,255,0.1)" }}>
        <div className="h-3 rounded-full" style={{ width: `${Math.round(v * 100)}%`, background: color, transition: "width 0.25s" }} />
      </div>
      <span className="font-mono2 w-14 text-right">{(v * 100).toFixed(1)}%</span>
    </div>
  );
  return (
    <div>
      <Stage label={`Confusion matrix TP ${tp} FP ${fp} FN ${fn} TN ${tn}; precision ${(precision * 100).toFixed(0)} percent, recall ${(recall * 100).toFixed(0)} percent`}>
        <div className="grid grid-cols-2 gap-3 max-w-md mx-auto">
          {cell("TP — caught it", tp, true)}{cell("FP — false alarm", fp, false)}
          {cell("FN — missed it", fn, false)}{cell("TN — correctly cleared", tn, true)}
        </div>
        <div className="mt-5 space-y-2 max-w-md mx-auto">
          {bar("Precision", precision, TEAL)}{bar("Recall", recall, YELLOW)}{bar("F1-score", f1, INDIGO)}{bar("Accuracy", acc, DIMT)}
        </div>
      </Stage>
      <div className="mt-2">
        <Slider label="True Positives" value={tp} min={0} max={100} step={1} onChange={setTp} />
        <Slider label="False Positives" value={fp} min={0} max={100} step={1} onChange={setFp} />
        <Slider label="False Negatives" value={fn} min={0} max={100} step={1} onChange={setFn} />
        <Slider label="True Negatives" value={tn} min={0} max={200} step={1} onChange={setTn} />
        <p className="text-sm text-[var(--dim)] mt-1">Try the trap: TP=0, FP=0, FN=10, TN=990… (TN maxes at 200 here — TP=0, FN=2, TN=198 gives 99% accuracy and a useless model.)</p>
      </div>
    </div>
  );
}

/* ---------- Tokenization ---------- */
// Simplified BPE-like splitter for illustration: common chunks + subword fragments.
const COMMON = [" the", " is", " and", " of", " to", " in", " a", "Token", "ization", "ing", "tion", "er", "ed", "ly", " AI", " ML", " learn", " model", " data"];
export function tokenize(text: string): string[] {
  const out: string[] = [];
  let rest = text;
  while (rest.length) {
    const hit = COMMON.find((c) => rest.startsWith(c));
    if (hit) { out.push(hit); rest = rest.slice(hit.length); continue; }
    const m = rest.match(/^( ?[A-Za-z]{1,4}| ?\d|[^A-Za-z0-9\s]|\s+)/);
    const tok = m ? m[0] : rest[0] as string;
    out.push(tok); rest = rest.slice(tok.length);
  }
  return out.filter((t) => t.length > 0);
}
export function TokenViz() {
  const [text, setText] = useState("Tokenization turns text into numbers a model can learn from!");
  const tokens = useMemo(() => tokenize(text), [text]);
  const colors = [TEAL, YELLOW, INDIGO, PINK, "#7dd3fc", "#a3e635"];
  return (
    <div>
      <Stage label={`${tokens.length} tokens`}>
        <div className="flex flex-wrap gap-1.5" aria-live="polite">
          {tokens.map((t, i) => (
            <span key={`${i}-${t}`} className="token-chip font-mono2 text-sm px-2 py-1.5 rounded-md" style={{ animationDelay: `${Math.min(i, 24) * 0.07}s`, background: "rgba(255,255,255,0.07)", border: `1px solid ${colors[i % colors.length]}`, color: colors[i % colors.length] }}>
              {t.replace(/ /g, "␣")}
              <span className="block text-[10px] opacity-60">{1000 + ((t.charCodeAt(0) * 137 + t.length * 31) % 49000)}</span>
            </span>
          ))}
          {tokens.length === 0 && <span style={{ color: DIMT }}>Type something below…</span>}
        </div>
        <Readout items={[["tokens", String(tokens.length)], ["characters", String(text.length)], ["chars/token", tokens.length ? (text.length / tokens.length).toFixed(1) : "—"]]} />
      </Stage>
      <label className="block mt-3">
        <span className="text-sm text-[var(--dim)]">Type any text — watch it split into tokens (␣ = space, number = token ID)</span>
        <textarea aria-label="Text to tokenize" value={text} onChange={(e) => setText(e.target.value.slice(0, 280))} rows={3}
          className="mt-1 w-full rounded-[10px] border border-[var(--border)] bg-[var(--surface)] p-3 text-base" />
      </label>
      <p className="text-sm text-[var(--dim)] mt-1">Illustrative splitter in the spirit of BPE — real tokenizers (tiktoken, SentencePiece) learn their chunk vocabulary from data, but behave the same way: common text = big chunks, rare text = fragments.</p>
    </div>
  );
}

/* ---------- Embedding ---------- */
const WORDS: { w: string; x: number; y: number; group: string }[] = [
  { w: "cat", x: 1.2, y: 8.2, group: "animal" }, { w: "dog", x: 2.0, y: 7.6, group: "animal" },
  { w: "tiger", x: 1.0, y: 6.8, group: "animal" }, { w: "horse", x: 2.6, y: 8.6, group: "animal" },
  { w: "king", x: 7.8, y: 8.4, group: "royalty" }, { w: "queen", x: 8.6, y: 7.7, group: "royalty" },
  { w: "prince", x: 7.2, y: 7.4, group: "royalty" }, { w: "throne", x: 8.9, y: 8.8, group: "royalty" },
  { w: "python", x: 2.2, y: 2.0, group: "tech" }, { w: "code", x: 3.1, y: 2.7, group: "tech" },
  { w: "model", x: 1.6, y: 3.2, group: "tech" }, { w: "data", x: 3.4, y: 1.4, group: "tech" },
  { w: "car", x: 7.6, y: 2.2, group: "vehicle" }, { w: "bus", x: 8.5, y: 3.0, group: "vehicle" },
  { w: "train", x: 7.0, y: 3.4, group: "vehicle" }, { w: "road", x: 8.8, y: 1.6, group: "vehicle" },
];
const GROUP_COLORS: Record<string, string> = { animal: TEAL, royalty: YELLOW, tech: INDIGO, vehicle: PINK };
export function EmbeddingViz() {
  const [sel, setSel] = useState("cat");
  const me = WORDS.find((w) => w.w === sel) ?? (WORDS[0] as typeof WORDS[number]);
  const neighbors = WORDS.filter((w) => w.w !== sel)
    .map((w) => ({ w: w.w, d: Math.hypot(w.x - me.x, w.y - me.y) }))
    .sort((a, b) => a.d - b.d).slice(0, 4);
  const W = 520, H = 340, px = (x: number) => 30 + (x / 10) * (W - 60), py = (y: number) => H - 25 - (y / 10) * (H - 50);
  return (
    <div>
      <Stage label={`Embedding map, selected word ${sel}, nearest neighbors ${neighbors.map((n) => n.w).join(", ")}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {neighbors.map((n) => {
            const t = WORDS.find((w) => w.w === n.w) as typeof WORDS[number];
            return <line key={n.w} className="attn-line" x1={px(me.x)} y1={py(me.y)} x2={px(t.x)} y2={py(t.y)} stroke={YELLOW} strokeWidth={1.8} opacity={0.9} />;
          })}
          {WORDS.map((w) => (
            <g key={w.w} onClick={() => setSel(w.w)} style={{ cursor: "pointer" }}>
              <circle cx={px(w.x)} cy={py(w.y)} r={w.w === sel ? 10 : 6} fill={GROUP_COLORS[w.group]} stroke={w.w === sel ? "#fff" : "#101826"} strokeWidth={2} />
              <text x={px(w.x)} y={py(w.y) - 13} fill={w.w === sel ? "#fff" : DIMT} fontSize={13} textAnchor="middle" fontWeight={w.w === sel ? 700 : 400}>{w.w}</text>
            </g>
          ))}
        </svg>
        <Readout items={[["selected", sel], ...neighbors.map((n): [string, string] => [n.w, n.d.toFixed(2)])]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Choose a word">
        {WORDS.map((w) => (
          <button key={w.w} type="button" aria-pressed={sel === w.w} onClick={() => setSel(w.w)}
            className={`px-3 py-1.5 rounded-full border text-sm min-h-[40px] ${sel === w.w ? "bg-[var(--accent-ai)] text-white border-transparent" : "border-[var(--border)]"}`}>{w.w}</button>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">A 2D shadow of a real embedding space (hundreds of dimensions). Meaning = position; relatedness = distance.</p>
    </div>
  );
}

/* ---------- Self-Attention ---------- */
const SENT = ["The", "animal", "didn't", "cross", "the", "street", "because", "it", "was", "tired"];
// Hand-set illustrative attention rows (each sums to ~1).
const ATTN: Record<number, number[]> = {
  0: [0.5, 0.3, 0.05, 0.05, 0.02, 0.03, 0.02, 0.01, 0.01, 0.01],
  1: [0.25, 0.45, 0.1, 0.08, 0.02, 0.04, 0.02, 0.02, 0.01, 0.01],
  2: [0.05, 0.3, 0.3, 0.2, 0.02, 0.05, 0.03, 0.02, 0.02, 0.01],
  3: [0.03, 0.35, 0.15, 0.25, 0.04, 0.12, 0.02, 0.02, 0.01, 0.01],
  4: [0.1, 0.05, 0.02, 0.08, 0.45, 0.25, 0.02, 0.01, 0.01, 0.01],
  5: [0.03, 0.08, 0.03, 0.3, 0.2, 0.3, 0.02, 0.01, 0.01, 0.02],
  6: [0.02, 0.15, 0.1, 0.2, 0.02, 0.08, 0.3, 0.05, 0.04, 0.04],
  7: [0.03, 0.55, 0.04, 0.06, 0.02, 0.1, 0.05, 0.08, 0.04, 0.03],
  8: [0.02, 0.2, 0.03, 0.05, 0.02, 0.03, 0.08, 0.35, 0.15, 0.07],
  9: [0.02, 0.4, 0.03, 0.05, 0.02, 0.04, 0.06, 0.2, 0.08, 0.1],
};
export function AttentionViz() {
  const [focus, setFocus] = useState(7); // "it"
  const weights = ATTN[focus] ?? [];
  const top = weights.indexOf(Math.max(...weights));
  return (
    <div>
      <Stage label={`Attention from ${SENT[focus]}; strongest weight on ${SENT[top]}`}>
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Choose a word to see its attention">
          {SENT.map((w, i) => {
            const weight = weights[i] ?? 0;
            return (
              <button key={i} type="button" aria-pressed={focus === i} onClick={() => setFocus(i)}
                className="px-2.5 py-2 rounded-md font-mono2 text-sm min-h-[40px]"
                style={{
                  background: focus === i ? YELLOW : `rgba(167,155,255,${0.08 + weight * 1.4})`,
                  color: focus === i ? "#101826" : "#eef0f3",
                  border: `1px solid ${focus === i ? YELLOW : "rgba(167,155,255,0.4)"}`,
                  fontWeight: focus === i ? 700 : 400,
                }}>{w}</button>
            );
          })}
        </div>
        <div className="mt-5 space-y-1.5" aria-live="polite">
          {SENT.map((w, i) => (
            <div key={i} className="flex items-center gap-3 text-sm">
              <span className="w-16 shrink-0 font-mono2 text-right" style={{ color: i === focus ? YELLOW : DIMT }}>{w}</span>
              <div className="flex-1 h-3.5 rounded-full" style={{ background: "rgba(255,255,255,0.08)" }}>
                <div className="h-3.5 rounded-full" style={{ width: `${Math.round((weights[i] ?? 0) * 100)}%`, background: i === top ? YELLOW : INDIGO, transition: "width 0.3s" }} />
              </div>
              <span className="font-mono2 w-12">{((weights[i] ?? 0) * 100).toFixed(0)}%</span>
            </div>
          ))}
        </div>
        <Readout items={[["query", SENT[focus] ?? ""], ["attends most to", SENT[top] ?? ""]]} />
      </Stage>
      <p className="text-sm text-[var(--dim)] mt-2">Tap any word: bars show where its attention goes. “it” attends to “animal” — that's coreference being resolved. Weights are illustrative; a real model computes them from Q·K for every sentence.</p>
    </div>
  );
}

/* ---------- Temperature / Top-K / Top-P ---------- */
const CANDIDATES: [string, number][] = [["Paris", 5], ["Lyon", 2], ["London", 1], ["Berlin", 0.5], ["Madrid", 0], ["banana", -1], ["the", -2]];
export function SamplingViz() {
  const [temp, setTemp] = useState(1);
  const [topK, setTopK] = useState(7);
  const [topP, setTopP] = useState(1);
  const exps = CANDIDATES.map(([w, logit]) => ({ w, e: Math.exp(logit / temp) }));
  const sum = exps.reduce((s, x) => s + x.e, 0);
  let probs: { w: string; p: number; kept: boolean }[] = exps
    .map((x) => ({ w: x.w, p: x.e / sum, kept: true })).sort((a, b) => b.p - a.p);
  // apply top-k then top-p, renormalize kept
  let cum = 0;
  probs = probs.map((x, i) => {
    const before = cum; cum += x.p;
    const kept = i < topK && before < topP;
    return { ...x, kept };
  });
  const keptSum = probs.filter((x) => x.kept).reduce((s, x) => s + x.p, 0) || 1;
  return (
    <div>
      <Stage label={`Next-token probabilities at temperature ${temp.toFixed(1)}; top token ${probs[0]?.w} at ${(((probs[0]?.p ?? 0) / keptSum) * 100).toFixed(0)} percent`}>
        <p className="font-mono2 text-sm mb-4" style={{ color: DIMT }}>“The capital of France is ___”</p>
        <div className="space-y-2" aria-live="polite">
          {probs.map((x) => (
            <div key={x.w} className="flex items-center gap-3 text-sm" style={{ opacity: x.kept ? 1 : 0.35 }}>
              <span className="w-16 shrink-0 font-mono2 text-right">{x.w}</span>
              <div className="flex-1 h-4 rounded-full" style={{ background: "rgba(255,255,255,0.08)" }}>
                <div className="h-4 rounded-full" style={{ width: `${Math.max(1, Math.round((x.kept ? x.p / keptSum : x.p) * 100))}%`, background: x.kept ? INDIGO : "#555", transition: "width 0.25s" }} />
              </div>
              <span className="font-mono2 w-20">{x.kept ? `${((x.p / keptSum) * 100).toFixed(1)}%` : "cut"}</span>
            </div>
          ))}
        </div>
      </Stage>
      <div className="mt-2">
        <Slider label="Temperature" value={temp} min={0.1} max={2} step={0.05} onChange={setTemp} format={(v) => v.toFixed(2)} />
        <Slider label="Top-K" value={topK} min={1} max={7} step={1} onChange={setTopK} />
        <Slider label="Top-P" value={topP} min={0.1} max={1} step={0.01} onChange={setTopP} format={(v) => v.toFixed(2)} />
        <p className="text-sm text-[var(--dim)] mt-1">Low temperature = Paris almost surely. High temperature = banana gets a real chance. Top-K/Top-P cut the tail before sampling.</p>
      </div>
    </div>
  );
}

/* ---------- RAG Pipeline ---------- */
const RAG_STEPS = [
  { title: "1 · Chunk", body: "Split your documents into ~500-token pieces with overlap, keeping metadata (source, page, section).", visual: ["HR policy p.1–3", "HR policy p.4–6", "Leave rules §2", "Payroll FAQ", "Travel policy"] },
  { title: "2 · Embed", body: "An embedding model turns each chunk into a vector — meaning as coordinates, like the Embedding concept.", visual: ["[0.21, −0.84, 0.37, …]", "[−0.12, 0.55, 0.91, …]", "[0.78, 0.03, −0.44, …]"] },
  { title: "3 · Store in vector DB", body: "Vectors + text + metadata go into a vector database (FAISS, Chroma, Pinecone) with an index (HNSW) for fast nearest-neighbor search.", visual: ["index: HNSW", "120 chunks", "dim: 1536"] },
  { title: "4 · Embed the question", body: "“How many casual leaves do I get?” is embedded with the same model, into the same space.", visual: ["Q → [0.74, 0.01, −0.40, …]"] },
  { title: "5 · Retrieve top-k", body: "Cosine similarity ranks chunks; the nearest few are the most relevant passages — no keyword match required.", visual: ["Leave rules §2 · 0.87", "HR policy p.4–6 · 0.71", "Payroll FAQ · 0.38"] },
  { title: "6 · Generate grounded answer", body: "Retrieved chunks go into the prompt as context. The LLM answers from them — and can cite the source.", visual: ["“You get 12 casual leaves per year [Leave rules §2].”"] },
];
export function RagViz() {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setStep((v) => {
      if (v >= RAG_STEPS.length - 1) { setPlaying(false); return v; }
      return v + 1;
    }), 1600);
    return () => clearInterval(id);
  }, [playing]);
  const s = RAG_STEPS[step] as typeof RAG_STEPS[number];
  return (
    <div>
      <Stage label={`RAG pipeline step ${step + 1} of ${RAG_STEPS.length}: ${s.title}`}>
        <div className="flex flex-wrap gap-1.5 mb-4" role="group" aria-label="RAG pipeline steps">
          {RAG_STEPS.map((r, i) => (
            <button key={r.title} type="button" aria-pressed={step === i} onClick={() => setStep(i)}
              className="px-2.5 py-1.5 rounded-full font-mono2 text-xs min-h-[40px]"
              style={{
                background: i === step ? YELLOW : i < step ? "rgba(45,212,191,0.25)" : "rgba(255,255,255,0.07)",
                color: i === step ? "#101826" : "#eef0f3",
                border: "1px solid rgba(255,255,255,0.2)", fontWeight: i === step ? 700 : 400,
              }}>{r.title}</button>
          ))}
        </div>
        <p className="text-base leading-relaxed">{s.body}</p>
        <div className="flex flex-wrap gap-2 mt-4" aria-live="polite">
          {s.visual.map((v) => (
            <span key={`${step}-${v}`} className="token-chip font-mono2 text-sm px-3 py-2 rounded-md" style={{ background: "rgba(167,155,255,0.14)", border: `1px solid ${INDIGO}`, color: "#e6e2ff" }}>{v}</span>
          ))}
        </div>
      </Stage>
      <div className="flex gap-2 mt-3">
        <button type="button" className="px-4 py-2 rounded-full bg-[var(--accent-ai)] text-white font-medium min-h-[40px]" onClick={() => { if (step >= RAG_STEPS.length - 1) setStep(0); setPlaying((v) => !v); }}>{playing ? "Pause pipeline" : "▶ Play pipeline"}</button>
        <button type="button" className="px-4 py-2 rounded-full border border-[var(--border)] min-h-[40px] disabled:opacity-40" disabled={step === 0} onClick={() => setStep(step - 1)}>← Previous step</button>
        <button type="button" className="px-4 py-2 rounded-full bg-[var(--accent-ai)] text-white font-medium min-h-[40px] disabled:opacity-40" disabled={step === RAG_STEPS.length - 1} onClick={() => setStep(step + 1)}>Next step →</button>
      </div>
    </div>
  );
}

import { VIZ2 } from "./viz2";
import { VIZ3 } from "./viz3";
import { VIZ4 } from "./viz4";
import { VIZ5 } from "./viz5";
import { VIZ6 } from "./viz6";
import { VIZ7 } from "./viz7";
import { VIZ8 } from "./viz8";
import { VIZ9 } from "./viz9";
import { VIZ10 } from "./viz10";
import { VIZ11 } from "./viz11";
import { VIZ12 } from "./viz12";
import { VIZ13 } from "./viz13";
import { VIZ14 } from "./viz14";
import { VIZ15 } from "./viz15";
import { VIZ16 } from "./viz16";
import { VIZ17 } from "./viz17";
import { VIZ18 } from "./viz18";
import { VIZ19 } from "./viz19";
import { VIZ20 } from "./viz20";
import { VIZ21 } from "./viz21";
import { VIZ22 } from "./viz22";
import { VIZ23 } from "./viz23";
import { VIZ24 } from "./viz24";
import { VIZ25 } from "./viz25";
export const VIZ: Record<string, () => React.ReactElement> = {
  "ml-linear-regression": LinearRegressionViz,
  "ml-gradient-descent": GradientDescentViz,
  "ml-logistic-regression": LogisticViz,
  "ml-k-means-clustering": KMeansViz,
  "ml-confusion-matrix": ConfusionViz,
  "ai-token": TokenViz,
  "ai-embedding": EmbeddingViz,
  "ai-self-attention": AttentionViz,
  "ai-temperature": SamplingViz,
  "ai-rag-retrieval-augmented-generation": RagViz,
  ...VIZ2,
  ...VIZ3,
  ...VIZ4,
  ...VIZ5,
  ...VIZ6,
  ...VIZ7,
  ...VIZ8,
  ...VIZ9,
  ...VIZ10,
  ...VIZ11,
  ...VIZ12,
  ...VIZ13,
  ...VIZ14,
  ...VIZ15,
  ...VIZ16,
  ...VIZ17,
  ...VIZ18,
  ...VIZ19,
  ...VIZ20,
  ...VIZ21,
  ...VIZ22,
  ...VIZ23,
  ...VIZ24,
  ...VIZ25,
};
