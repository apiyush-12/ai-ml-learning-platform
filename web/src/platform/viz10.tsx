"use client";

// Batch 10 interactive visualizations. Simulations compute real values
// (Apriori support/confidence/lift on baskets, Kaplan-Meier with censoring,
// uplift targeting gain, online SGD under concept drift, NAS Pareto search,
// Chinchilla loss surface, induction-head patching, SAE sparse coding,
// video-DiT denoising, computer-use loop + voice latency budget).
import { useMemo, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";
const GREEN = "#34d399"; const ORANGE = "#fb923c"; const SKY = "#7dd3fc"; const RED = "#f87171";

function Stage({ children, label }: { children: React.ReactNode; label: string }) {
  return <div role="img" aria-label={label} className="rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-4 sm:p-6 overflow-hidden shadow-xl">{children}</div>;
}
function Slider({ label, value, min, max, step, onChange, format }: {
  label: string; value: number; min: number; max: number; step: number;
  onChange: (v: number) => void; format?: (v: number) => string;
}) {
  return (
    <label className="flex items-center gap-3 text-sm min-h-[40px]">
      <span className="w-44 shrink-0 text-[var(--dim)]">{label}</span>
      <input aria-label={label} type="range" className="flex-1 min-w-0" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(Number(e.target.value))} />
      <span className="font-mono2 w-20 text-right text-sm">{format ? format(value) : value}</span>
    </label>
  );
}
function Readout({ items }: { items: [string, string][] }) {
  return (
    <div className="flex flex-wrap gap-x-5 gap-y-1 mt-3 font-mono2 text-sm" aria-live="polite">
      {items.map(([k, v]) => <span key={k}><span style={{ color: DIMT }}>{k} </span><span style={{ color: YELLOW }}>{v}</span></span>)}
    </div>
  );
}
function Btn({ children, onClick, primary, disabled, pressed }: { children: React.ReactNode; onClick: () => void; primary?: boolean; disabled?: boolean; pressed?: boolean }) {
  return (
    <button type="button" disabled={disabled} onClick={onClick} aria-pressed={pressed}
      className={`px-4 py-2 rounded-full font-medium min-h-[40px] disabled:opacity-40 ${primary ? "bg-[var(--accent)] text-[var(--on-accent)]" : "border border-[var(--border)]"}`}>
      {children}
    </button>
  );
}
function Bar({ label, v, max, color, text }: { label: string; v: number; max: number; color: string; text: string }) {
  return (
    <div className="flex items-center gap-2 text-sm">
      <span className="w-32 sm:w-44 shrink-0 font-mono2 text-xs" style={{ color: DIMT }}>{label}</span>
      <div className="flex-1 h-3.5 rounded-full bg-white/10 overflow-hidden">
        <div className="h-3.5 rounded-full viz-move" style={{ width: `${Math.max(0, Math.min(100, (v / max) * 100))}%`, background: color }} />
      </div>
      <span className="font-mono2 text-xs w-16 sm:w-24 text-right">{text}</span>
    </div>
  );
}
function mulberry(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
function gauss(rng: () => number) { return (rng() + rng() + rng() + rng() - 2) * 1.4; }

/* ---------- 1. Association Rules (Apriori) ---------- */
const BASKETS: string[][] = [
  ["bread", "milk", "eggs"], ["bread", "butter", "jam"], ["milk", "eggs", "butter"],
  ["bread", "milk", "butter"], ["tea", "sugar", "milk"], ["coffee", "sugar", "milk"],
  ["bread", "jam", "butter"], ["eggs", "butter", "bread"], ["milk", "tea", "sugar"],
  ["coffee", "milk", "sugar"], ["bread", "milk", "jam"], ["butter", "eggs", "milk"],
  ["tea", "milk", "bread"], ["coffee", "sugar"], ["bread", "butter", "eggs", "milk"],
  ["jam", "bread", "butter"], ["milk", "sugar", "tea"], ["eggs", "milk", "bread"],
  ["coffee", "milk"], ["butter", "jam", "bread", "milk"], ["tea", "sugar"],
  ["bread", "eggs", "butter"], ["milk", "coffee", "sugar"], ["bread", "milk", "butter", "jam"],
];
export function AprioriViz() {
  const [minSup, setMinSup] = useState(0.25);
  const [minConf, setMinConf] = useState(0.6);
  const { levels, rules } = useMemo(() => {
    const items = [...new Set(BASKETS.flat())].sort();
    const sup = (set: string[]) => BASKETS.filter((b) => set.every((i) => b.includes(i))).length / BASKETS.length;
    const combos = (arr: string[], k: number): string[][] =>
      k === 1 ? arr.map((a) => [a]) : arr.flatMap((a, i) => combos(arr.slice(i + 1), k - 1).map((c) => [a, ...c]));
    const levels = [1, 2, 3].map((k) =>
      combos(items, k).map((set) => ({ set, s: sup(set) })).filter((x) => x.s >= minSup)
        .sort((a, b) => b.s - a.s));
    const rules: { lhs: string; rhs: string; s: number; conf: number; lift: number }[] = [];
    for (const a of items) for (const b of items) {
      if (a === b) continue;
      const s = sup([a, b]); if (s < minSup) continue;
      const conf = s / sup([a]); if (conf < minConf) continue;
      rules.push({ lhs: a, rhs: b, s, conf, lift: conf / sup([b]) });
    }
    rules.sort((x, y) => y.lift - x.lift);
    return { levels, rules: rules.slice(0, 6) };
  }, [minSup, minConf]);
  return (
    <div>
      <Stage label="Apriori frequent itemsets and association rules computed from 24 grocery baskets">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>24 baskets · items: bread, milk, eggs, butter, jam, tea, coffee, sugar</p>
        <div className="grid sm:grid-cols-3 gap-4 mt-4">
          {levels.map((lvl, li) => (
            <div key={li}>
              <p className="font-mono2 text-xs uppercase tracking-wider" style={{ color: [TEAL, YELLOW, PINK][li] }}>
                Level {li + 1} · {li + 1}-itemsets ({lvl.length} frequent)
              </p>
              <div className="flex flex-wrap gap-1.5 mt-2">
                {lvl.length === 0 && <span className="text-sm" style={{ color: DIMT }}>none pass min support</span>}
                {lvl.map((x) => (
                  <span key={x.set.join()} className="font-mono2 text-xs px-2 py-1 rounded-md border token-chip"
                    style={{ borderColor: [TEAL, YELLOW, PINK][li], color: [TEAL, YELLOW, PINK][li] }}>
                    {"{"}{x.set.join(", ")}{"}"} {(x.s * 100).toFixed(0)}%
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
        <div className="mt-5 space-y-1.5">
          <p className="font-mono2 text-xs uppercase tracking-wider" style={{ color: DIMT }}>Top rules by lift (lift &gt; 1 = real association)</p>
          {rules.length === 0 && <p className="text-sm" style={{ color: DIMT }}>No rules pass both thresholds — lower a slider.</p>}
          {rules.map((r) => (
            <Bar key={r.lhs + r.rhs} label={`${r.lhs} → ${r.rhs}`} v={r.lift} max={2}
              color={r.lift > 1.2 ? GREEN : r.lift > 1 ? YELLOW : RED}
              text={`lift ${r.lift.toFixed(2)} · conf ${(r.conf * 100).toFixed(0)}%`} />
          ))}
        </div>
        <Readout items={[
          ["frequent itemsets", String(levels.reduce((a, l) => a + l.length, 0))],
          ["rules shown", String(rules.length)],
          ["best lift", rules[0] ? `${rules[0].lhs}→${rules[0].rhs} ${rules[0].lift.toFixed(2)}×` : "—"],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Min support" value={minSup} min={0.08} max={0.6} step={0.01} onChange={setMinSup} format={(v) => `${(v * 100).toFixed(0)}%`} />
        <Slider label="Min confidence" value={minConf} min={0.3} max={0.95} step={0.01} onChange={setMinConf} format={(v) => `${(v * 100).toFixed(0)}%`} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Apriori pruning: a 3-itemset can only be frequent if all its 2-subsets are — raise min support and watch whole levels vanish. Confidence alone misleads (milk is in most baskets anyway); lift divides that base rate out.</p>
    </div>
  );
}

/* ---------- 2. Survival Analysis ---------- */
export function SurvivalViz() {
  const [hazardScale, setHazardScale] = useState(1);
  const [cohort, setCohort] = useState(60);
  const { curve, censored, median, hazard } = useMemo(() => {
    const rng = mulberry(42);
    const subjects: { t: number; event: boolean }[] = [];
    for (let i = 0; i < cohort; i++) {
      // Weibull-ish churn time; hazardScale > 1 = worse onboarding, churn sooner
      const u = Math.max(1e-6, rng());
      const tEvent = 14 * Math.pow(-Math.log(u), 1 / 1.4) / hazardScale;
      const tCensor = 4 + rng() * 16; // study ends / still subscribed
      subjects.push(tEvent <= tCensor ? { t: tEvent, event: true } : { t: tCensor, event: false });
    }
    const times = [...new Set(subjects.filter((s) => s.event).map((s) => s.t))].sort((a, b) => a - b);
    let S = 1; const curve: [number, number][] = [[0, 1]];
    const hazard: { t: number; h: number }[] = [];
    for (const t of times) {
      const atRisk = subjects.filter((s) => s.t >= t).length;
      const d = subjects.filter((s) => s.event && Math.abs(s.t - t) < 1e-9).length;
      if (atRisk > 0) { hazard.push({ t, h: d / atRisk }); S *= 1 - d / atRisk; }
      curve.push([t, S]);
    }
    const med = curve.find(([, s]) => s <= 0.5);
    return {
      curve, censored: subjects.filter((s) => !s.event),
      median: med ? med[0] : null, hazard,
    };
  }, [hazardScale, cohort]);
  const W = 640, H = 260, px = (t: number) => 45 + (t / 20) * (W - 65), py = (s: number) => 15 + (1 - s) * (H - 55);
  const stepPath = curve.map(([t, s], i) => {
    const prev = curve[i - 1];
    return i === 0 ? `M ${px(t)} ${py(s)}` : `L ${px(t)} ${py(prev?.[1] ?? s)} L ${px(t)} ${py(s)}`;
  }).join(" ") + ` L ${px(20)} ${py(curve[curve.length - 1]?.[1] ?? 0)}`;
  const survAt = (t: number) => { let s = 1; for (const [ct, cs] of curve) if (ct <= t) s = cs; return s; };
  return (
    <div>
      <Stage label="Kaplan-Meier survival curve for customer churn with censoring marks">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden>
          {[0, 0.25, 0.5, 0.75, 1].map((s) => (
            <g key={s}>
              <line x1={45} x2={W - 20} y1={py(s)} y2={py(s)} stroke={GRID} />
              <text x={38} y={py(s) + 4} textAnchor="end" fontSize={11} fill={DIMT} fontFamily="monospace">{(s * 100).toFixed(0)}%</text>
            </g>
          ))}
          {[0, 5, 10, 15, 20].map((t) => (
            <text key={t} x={px(t)} y={H - 8} textAnchor="middle" fontSize={11} fill={DIMT} fontFamily="monospace">{t} mo</text>
          ))}
          <path d={stepPath} fill="none" stroke={TEAL} strokeWidth={3} strokeLinejoin="round" />
          {censored.map((c, i) => (
            <line key={i} x1={px(c.t)} x2={px(c.t)} y1={py(survAt(c.t)) - 7} y2={py(survAt(c.t)) + 7} stroke={YELLOW} strokeWidth={2} />
          ))}
          {median !== null && (
            <g>
              <line x1={px(median)} x2={px(median)} y1={py(0.5)} y2={py(0)} stroke={PINK} strokeDasharray="4 4" />
              <text x={px(median) + 6} y={py(0.5) - 8} fontSize={12} fill={PINK} fontFamily="monospace">median {median.toFixed(1)} mo</text>
            </g>
          )}
        </svg>
        <div className="flex flex-wrap gap-x-5 gap-y-1 font-mono2 text-xs" style={{ color: DIMT }}>
          <span><span style={{ color: TEAL }}>—</span> Kaplan-Meier S(t) = P(still subscribed)</span>
          <span><span style={{ color: YELLOW }}>|</span> censored (still subscribed when last seen)</span>
        </div>
        <Readout items={[
          ["S(6 mo)", `${(survAt(6) * 100).toFixed(0)}%`],
          ["S(12 mo)", `${(survAt(12) * 100).toFixed(0)}%`],
          ["censored", `${censored.length}/${cohort}`],
          ["peak hazard", hazard.length ? `${(Math.max(...hazard.map((h) => h.h)) * 100).toFixed(0)}%/event-time` : "—"],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Churn hazard ×" value={hazardScale} min={0.4} max={2.2} step={0.05} onChange={setHazardScale} format={(v) => `${v.toFixed(2)}×`} />
        <Slider label="Cohort size" value={cohort} min={20} max={200} step={10} onChange={setCohort} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Censored customers (yellow ticks) are not "non-churners forever" — they simply left the risk set. Kaplan-Meier uses them while observed, which plain churn-rate math cannot. Hazard × &lt; 1 simulates better onboarding.</p>
    </div>
  );
}

/* ---------- 3. Uplift Modeling ---------- */
export function UpliftViz() {
  const [targetPct, setTargetPct] = useState(30);
  const pop = useMemo(() => {
    const rng = mulberry(7);
    return Array.from({ length: 400 }, () => {
      const kind = rng();
      let pc: number, pt: number;
      if (kind < 0.35) { pc = 0.08 + rng() * 0.2; pt = pc + 0.25 + rng() * 0.35; }        // persuadables
      else if (kind < 0.6) { pc = 0.75 + rng() * 0.22; pt = pc + (rng() - 0.5) * 0.04; } // sure things
      else if (kind < 0.85) { pc = 0.02 + rng() * 0.1; pt = pc + (rng() - 0.5) * 0.03; } // lost causes
      else { pc = 0.45 + rng() * 0.3; pt = pc - 0.15 - rng() * 0.25; }                   // do-not-disturb
      return { pc, pt: Math.max(0.01, Math.min(0.99, pt)), uplift: pt - pc };
    });
  }, []);
  const k = Math.round((targetPct / 100) * pop.length);
  const byUplift = [...pop].sort((a, b) => b.uplift - a.uplift).slice(0, k);
  const byResponse = [...pop].sort((a, b) => b.pt - a.pt).slice(0, k);
  const gain = (sel: typeof pop) => sel.reduce((a, p) => a + p.uplift, 0);
  const W = 640, H = 300, px = (v: number) => 45 + v * (W - 70), py = (v: number) => H - 35 - v * (H - 60);
  const targeted = new Set(byUplift);
  return (
    <div>
      <Stage label="Uplift quadrants: conversion probability with vs without treatment">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden>
          <line x1={px(0)} y1={py(0)} x2={px(1)} y2={py(1)} stroke={GRID} strokeDasharray="5 5" />
          <text x={px(0.03)} y={py(0.93)} fontSize={12} fill={GREEN} fontFamily="monospace">PERSUADABLES</text>
          <text x={px(0.72)} y={py(0.93)} fontSize={12} fill={SKY} fontFamily="monospace">SURE THINGS</text>
          <text x={px(0.03)} y={py(0.08)} fontSize={12} fill={DIMT} fontFamily="monospace">LOST CAUSES</text>
          <text x={px(0.68)} y={py(0.08)} fontSize={12} fill={RED} fontFamily="monospace">DO-NOT-DISTURB</text>
          {pop.map((p, i) => (
            <circle key={i} cx={px(p.pc)} cy={py(p.pt)} r={targeted.has(p) ? 4.5 : 3}
              fill={targeted.has(p) ? YELLOW : "rgba(167,155,255,0.45)"} opacity={targeted.has(p) ? 1 : 0.7} />
          ))}
          <text x={W / 2} y={H - 6} textAnchor="middle" fontSize={11} fill={DIMT} fontFamily="monospace">P(convert | no offer) →</text>
          <text x={14} y={H / 2} fontSize={11} fill={DIMT} fontFamily="monospace" transform={`rotate(-90 14 ${H / 2})`} textAnchor="middle">P(convert | offer)</text>
        </svg>
        <Readout items={[
          ["targeted", `${k} people`],
          ["incremental conversions (uplift targeting)", `+${gain(byUplift).toFixed(0)}`],
          ["incremental (response targeting)", `+${gain(byResponse).toFixed(0)}`],
          ["wasted/harmful in response set", String(byResponse.filter((p) => p.uplift < 0.02).length)],
        ]} />
      </Stage>
      <div className="mt-4">
        <Slider label="Target top % by uplift" value={targetPct} min={5} max={80} step={1} onChange={setTargetPct} format={(v) => `${v}%`} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Yellow = who you mail. A response model targets sure things (top-right) who would buy anyway — and some do-not-disturbs whom the offer actively repels. Uplift targets only the gap the treatment causes.</p>
    </div>
  );
}

/* ---------- 4. Online Learning & Concept Drift ---------- */
export function OnlineDriftViz() {
  const [t, setT] = useState(600);
  const [lr, setLr] = useState(0.15);
  const { staticAcc, onlineAcc } = useMemo(() => {
    const rng = mulberry(99);
    const N = 600, driftAt = 300;
    const stream: { x: number; y: number; label: number; drifted: boolean }[] = [];
    for (let i = 0; i < N; i++) {
      const drifted = i >= driftAt;
      const label = i % 2;
      const ang = drifted ? 2.2 : 0.6; // boundary rotates at drift
      const cx = Math.cos(ang) * (label ? 1.1 : -1.1), cy = Math.sin(ang) * (label ? 1.1 : -1.1);
      stream.push({ x: cx + gauss(rng) * 0.55, y: cy + gauss(rng) * 0.55, label, drifted });
    }
    // static model: trained on first 250, frozen. online: SGD one pass, predict-then-update
    const trainStatic = () => {
      let w: [number, number] = [0, 0], b = 0;
      for (let it = 0; it < 300; it++) for (const p of stream.slice(0, 250)) {
        const d = sigmoid(w[0] * p.x + w[1] * p.y + b) - p.label;
        w = [w[0] - 0.05 * d * p.x, w[1] - 0.05 * d * p.y]; b -= 0.05 * d;
      }
      return { w, b };
    };
    const sm = trainStatic();
    const accWindow = (pred: (p: typeof stream[number]) => number, from: number, to: number) => {
      const slice = stream.slice(from, to);
      return slice.filter((p) => pred(p) === p.label).length / Math.max(1, slice.length);
    };
    const staticAcc: number[] = [], onlineAcc: number[] = [];
    let w: [number, number] = [...sm.w], b = sm.b;
    const onlinePred: number[] = [];
    stream.forEach((p, i) => {
      onlinePred.push(sigmoid(w[0] * p.x + w[1] * p.y + b) >= 0.5 ? 1 : 0);
      if (i >= 250) { const d = sigmoid(w[0] * p.x + w[1] * p.y + b) - p.label; w = [w[0] - lr * d * p.x, w[1] - lr * d * p.y]; b -= lr * d; }
    });
    for (let end = 300; end <= N; end += 25) {
      staticAcc.push(accWindow((p) => (sigmoid(sm.w[0] * p.x + sm.w[1] * p.y + sm.b) >= 0.5 ? 1 : 0), end - 50, end));
      onlineAcc.push(onlinePred.slice(end - 50, end).filter((v, j) => v === stream[end - 50 + j]?.label).length / 50);
    }
    return { staticAcc, onlineAcc };
  }, [lr]);
  const W = 640, H = 240;
  const line = (acc: number[]) => acc.map((a, i) => `${i === 0 ? "M" : "L"} ${45 + (i / (acc.length - 1)) * (W - 70)} ${15 + (1 - a) * (H - 55)}`).join(" ");
  const upto = Math.max(0, Math.min(staticAcc.length - 1, Math.floor((t - 300) / 25)));
  return (
    <div>
      <Stage label="Static vs online model accuracy as the data distribution drifts at example 300">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden>
          {[0.5, 0.75, 1].map((a) => (
            <g key={a}>
              <line x1={45} x2={W - 25} y1={15 + (1 - a) * (H - 55)} y2={15 + (1 - a) * (H - 55)} stroke={GRID} />
              <text x={38} y={19 + (1 - a) * (H - 55)} textAnchor="end" fontSize={11} fill={DIMT} fontFamily="monospace">{a * 100}%</text>
            </g>
          ))}
          <line x1={45} x2={45} y1={15} y2={H - 40} stroke={ORANGE} strokeDasharray="4 4" />
          <text x={50} y={28} fontSize={12} fill={ORANGE} fontFamily="monospace">⚡ concept drift (boundary rotates)</text>
          <path d={line(staticAcc.slice(0, upto + 1))} fill="none" stroke={RED} strokeWidth={3} />
          <path d={line(onlineAcc.slice(0, upto + 1))} fill="none" stroke={TEAL} strokeWidth={3} />
          <text x={W - 30} y={H - 14} textAnchor="end" fontSize={11} fill={DIMT} fontFamily="monospace">stream → example {t}</text>
        </svg>
        <div className="flex flex-wrap gap-x-5 font-mono2 text-xs" style={{ color: DIMT }}>
          <span><span style={{ color: RED }}>—</span> static model (trained once, frozen)</span>
          <span><span style={{ color: TEAL }}>—</span> online SGD (predict → update, every example)</span>
        </div>
        <Readout items={[
          ["static accuracy now", `${((staticAcc[upto] ?? 0) * 100).toFixed(0)}%`],
          ["online accuracy now", `${((onlineAcc[upto] ?? 0) * 100).toFixed(0)}%`],
          ["examples seen", String(t)],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Stream position" value={t} min={325} max={600} step={25} onChange={setT} format={(v) => `#${v}`} />
        <Slider label="Online learning rate" value={lr} min={0.01} max={0.6} step={0.01} onChange={setLr} format={(v) => v.toFixed(2)} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Drag the stream: at the drift the frozen model's world ends, while online SGD re-learns within ~100 examples. Too-small η adapts slowly; too-large η never settles. Real systems add drift detectors (ADWIN, Page-Hinkley) to trigger retraining.</p>
    </div>
  );
}

/* ---------- 5. AutoML & NAS ---------- */
export function NasViz() {
  const [trials, setTrials] = useState(40);
  const [strategy, setStrategy] = useState<"random" | "bayes">("random");
  const { points, pareto, best } = useMemo(() => {
    const rng = mulberry(strategy === "random" ? 5 : 6);
    const pts: { depth: number; width: number; lr: number; acc: number; cost: number }[] = [];
    const trueAcc = (depth: number, width: number, lr: number) => {
      const cap = 0.86 + 0.09 * (1 - Math.exp(-depth * width / 900));
      const lrPenalty = 0.10 * Math.pow(Math.log10(lr) + 2.6, 2);
      const depthPenalty = depth > 14 ? (depth - 14) * 0.004 : 0;
      return cap - lrPenalty - depthPenalty;
    };
    let incumbent = { depth: 8, width: 128, lr: 0.0025 };
    for (let i = 0; i < trials; i++) {
      let depth: number, width: number, lr: number;
      if (strategy === "bayes" && i >= 8 && rng() < 0.75) {
        depth = Math.max(2, Math.min(24, Math.round(incumbent.depth + gauss(rng) * 3)));
        width = Math.max(32, Math.min(512, Math.round(incumbent.width * Math.exp(gauss(rng) * 0.35))));
        lr = incumbent.lr * Math.exp(gauss(rng) * 0.5);
      } else {
        depth = 2 + Math.floor(rng() * 22);
        width = Math.round(32 * Math.pow(2, rng() * 4));
        lr = Math.pow(10, -4 + rng() * 2.5);
      }
      const acc = trueAcc(depth, width, lr) + gauss(rng) * 0.004;
      const cost = depth * width * width / 1e6; // ~MFLOPs proxy
      pts.push({ depth, width, lr, acc, cost });
      if (acc > trueAcc(incumbent.depth, incumbent.width, incumbent.lr)) incumbent = { depth, width, lr };
    }
    const pareto = pts.filter((p) => !pts.some((q) => q !== p && q.cost <= p.cost && q.acc >= p.acc && (q.cost < p.cost || q.acc > p.acc)));
    const best = pts.reduce((a, p) => (p.acc > a.acc ? p : a), pts[0] ?? { depth: 0, width: 0, lr: 0, acc: 0, cost: 0 });
    return { points: pts, pareto, best };
  }, [trials, strategy]);
  const W = 640, H = 280;
  const maxCost = Math.max(...points.map((p) => p.cost), 1);
  const px = (c: number) => 50 + (Math.log10(c + 0.05) - Math.log10(0.05)) / (Math.log10(maxCost + 0.05) - Math.log10(0.05)) * (W - 80);
  const py = (a: number) => H - 40 - ((a - 0.7) / 0.28) * (H - 70);
  const paretoSet = new Set(pareto);
  return (
    <div>
      <Stage label="Neural architecture search: sampled architectures, accuracy vs compute cost, Pareto frontier">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden>
          {[0.75, 0.85, 0.95].map((a) => (
            <g key={a}>
              <line x1={50} x2={W - 30} y1={py(a)} y2={py(a)} stroke={GRID} />
              <text x={43} y={py(a) + 4} textAnchor="end" fontSize={11} fill={DIMT} fontFamily="monospace">{(a * 100).toFixed(0)}%</text>
            </g>
          ))}
          <path d={[...pareto].sort((a, b) => a.cost - b.cost).map((p, i) => `${i === 0 ? "M" : "L"} ${px(p.cost)} ${py(p.acc)}`).join(" ")}
            fill="none" stroke={YELLOW} strokeWidth={2.5} strokeDasharray="6 4" />
          {points.map((p, i) => (
            <circle key={i} cx={px(p.cost)} cy={py(p.acc)} r={paretoSet.has(p) ? 6 : 4}
              fill={p === best ? GREEN : paretoSet.has(p) ? YELLOW : "rgba(125,211,252,0.55)"}
              stroke={p === best ? "#fff" : "none"} strokeWidth={1.5} />
          ))}
          <text x={W / 2} y={H - 8} textAnchor="middle" fontSize={11} fill={DIMT} fontFamily="monospace">compute cost (log scale) →</text>
          <text x={W - 36} y={30} textAnchor="end" fontSize={12} fill={YELLOW} fontFamily="monospace">- - Pareto frontier</text>
        </svg>
        <Readout items={[
          ["best accuracy", `${(best.acc * 100).toFixed(1)}%`],
          ["best arch", `${best.depth} layers × ${best.width} wide, lr ${best.lr.toFixed(4)}`],
          ["Pareto-optimal", `${pareto.length}/${points.length}`],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Search trials" value={trials} min={8} max={160} step={4} onChange={setTrials} />
        <div className="flex flex-wrap gap-2 pt-1">
          <Btn pressed={strategy === "random"} onClick={() => setStrategy("random")}>Random search</Btn>
          <Btn pressed={strategy === "bayes"} onClick={() => setStrategy("bayes")}>Bayesian (sample near best)</Btn>
        </div>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Each dot is a fully-trained architecture — expensive. The frontier is what you actually choose from: cheapest model at each accuracy. Bayesian search concentrates trials near the incumbent instead of re-exploring dead regions.</p>
    </div>
  );
}

/* ---------- 6. Scaling Laws & Chinchilla ---------- */
// Chinchilla parametric fit (Hoffmann et al. 2022): L(N,D) = E + A/N^α + B/D^β
// B calibrated so the fit optimum sits at ~20 tokens/param near 1e23 FLOPs
const CH = { E: 1.69, A: 406.4, alpha: 0.34, B: 269.1, beta: 0.28 };
const chLoss = (N: number, D: number) => CH.E + CH.A / Math.pow(N, CH.alpha) + CH.B / Math.pow(D, CH.beta);
export function ScalingViz() {
  const [logC, setLogC] = useState(23); // FLOPs budget 1e23
  const [share, setShare] = useState(0); // log10 offset from compute-optimal N
  const C = Math.pow(10, logC);
  const { curve, opt, mine } = useMemo(() => {
    const pts: { x: number; loss: number; N: number; D: number }[] = [];
    for (let x = -1.6; x <= 1.6; x += 0.05) {
      // C ≈ 6·N·D ; optimal split found numerically, x shifts N by 10^x
      let bestN = 1e9, bestL = Infinity;
      for (let ln = 15; ln <= 30; ln += 0.1) {
        const N = Math.exp(ln), D = C / (6 * N), L = chLoss(N, D);
        if (L < bestL) { bestL = L; bestN = N; }
      }
      const N = bestN * Math.pow(10, x), D = C / (6 * N);
      pts.push({ x, loss: chLoss(N, D), N, D });
    }
    const opt = pts.reduce((a, p) => (p.loss < a.loss ? p : a), pts[0] as typeof pts[number]);
    const mine = pts.reduce((a, p) => (Math.abs(p.x - share) < Math.abs(a.x - share) ? p : a), pts[0] as typeof pts[number]);
    return { curve: pts, opt, mine };
  }, [C, share]);
  const W = 640, H = 270;
  const lMin = Math.min(...curve.map((p) => p.loss)), lMax = Math.max(...curve.map((p) => p.loss));
  const px = (x: number) => 50 + ((x + 1.6) / 3.2) * (W - 85);
  const py = (l: number) => 20 + (1 - (l - lMin) / Math.max(0.01, lMax - lMin)) * (H - 75);
  const fmt = (v: number) => v >= 1e12 ? `${(v / 1e12).toFixed(1)}T` : v >= 1e9 ? `${(v / 1e9).toFixed(1)}B` : `${(v / 1e6).toFixed(0)}M`;
  return (
    <div>
      <Stage label="Chinchilla compute-optimal allocation: loss vs parameters-tokens split at fixed FLOPs">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden>
          <path d={curve.map((p, i) => `${i === 0 ? "M" : "L"} ${px(p.x)} ${py(p.loss)}`).join(" ")} fill="none" stroke={INDIGO} strokeWidth={3} />
          <line x1={px(opt.x)} x2={px(opt.x)} y1={py(opt.loss)} y2={H - 45} stroke={GREEN} strokeDasharray="4 4" />
          <circle cx={px(opt.x)} cy={py(opt.loss)} r={7} fill={GREEN} stroke="#fff" strokeWidth={2} />
          <text x={px(opt.x) + 12} y={py(opt.loss) + 4} fontSize={12} fill={GREEN} fontFamily="monospace">compute-optimal</text>
          <circle cx={px(mine.x)} cy={py(mine.loss)} r={7} fill={YELLOW} stroke="#101826" strokeWidth={2} className="pulse-node" />
          <text x={px(-1.55)} y={H - 24} fontSize={11} fill={DIMT} fontFamily="monospace">← smaller model, more tokens</text>
          <text x={W - 40} y={H - 24} textAnchor="end" fontSize={11} fill={DIMT} fontFamily="monospace">bigger model, fewer tokens →</text>
          <text x={50} y={16} fontSize={11} fill={DIMT} fontFamily="monospace">loss L(N,D) at fixed compute C ≈ 6ND</text>
        </svg>
        <Readout items={[
          ["your split", `${fmt(mine.N)} params · ${fmt(mine.D)} tokens (${(mine.D / mine.N).toFixed(0)} tok/param)`],
          ["your loss", mine.loss.toFixed(3)],
          ["optimal", `${fmt(opt.N)} params · ${fmt(opt.D)} tokens (${(opt.D / opt.N).toFixed(0)} tok/param)`],
          ["optimal loss", opt.loss.toFixed(3)],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Compute budget" value={logC} min={19} max={26} step={0.25} onChange={setLogC} format={(v) => `10^${v.toFixed(1)} FLOPs`} />
        <Slider label="Allocation shift" value={share} min={-1.6} max={1.6} step={0.05} onChange={setShare}
          format={(v) => v === 0 ? "optimal" : v > 0 ? `${Math.pow(10, v).toFixed(1)}× params` : `${Math.pow(10, -v).toFixed(1)}× tokens`} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">The famous result: optimum ≈ 20 tokens per parameter, so parameters and data scale together. GPT-3-era models sat far right (huge model, undertrained); Chinchilla (70B on 1.4T tokens) beat the 280B Gopher on the same compute.</p>
    </div>
  );
}

/* ---------- 7. Mechanistic Interpretability & Circuits ---------- */
const INDUCTION_STEPS = [
  { title: "1 · Token embeddings", body: "“Harry Potter … Harry ___” enters. Each token starts as its embedding + position. Nothing yet knows Potter follows Harry.", attn: -1 },
  { title: "2 · Previous-token head (layer 1)", body: "An early head attends to the token before: at position “Potter”, it writes “previous token was Harry” into Potter's residual stream. This is the K-side wiring of the circuit.", attn: 1 },
  { title: "3 · Induction head (layer 2)", body: "At the final “Harry”, the induction head's query matches keys that say “previous token was Harry” — that is the Potter position. Attention spikes there.", attn: 2 },
  { title: "4 · Copy to logits", body: "The head copies Potter's token identity into the residual stream; unembedding turns it into a logit boost. Prediction: “Potter”. In-context learning, mechanistically.", attn: 3 },
];
export function MechInterpViz() {
  const [step, setStep] = useState(0);
  const [patched, setPatched] = useState(false);
  const tokens = ["Harry", "Potter", "cast", "a", "spell.", "Harry", "___"];
  const attnWeights = [0.02, 0.86, 0.03, 0.01, 0.05, 0.03, 0];
  const logitDiff = patched ? 4.6 : step >= 3 ? 5.1 : step === 2 ? 3.4 : 0.4;
  return (
    <div>
      <Stage label="Induction head circuit step-through with activation patching">
        <div className="flex flex-wrap gap-1.5">
          {tokens.map((tok, i) => {
            const isQuery = i === 5, isTarget = i === 1;
            const hot = (step >= 2 && isTarget) || (step === 1 && i === 0);
            return (
              <span key={i} className="font-mono2 text-sm px-2.5 py-1.5 rounded-lg border viz-move"
                style={{
                  borderColor: isQuery ? YELLOW : hot ? GREEN : "rgba(255,255,255,0.25)",
                  color: isQuery ? YELLOW : hot ? GREEN : "#eef0f3",
                  background: hot ? "rgba(52,211,153,0.15)" : "transparent",
                  transform: hot ? "translateY(-4px) scale(1.08)" : "none",
                }}>{tok}</span>
            );
          })}
        </div>
        {step >= 2 && (
          <div className="mt-4 space-y-1.5">
            <p className="font-mono2 text-xs" style={{ color: DIMT }}>induction head attention from final “Harry”</p>
            {tokens.slice(0, 6).map((tok, i) => (
              <Bar key={i} label={tok} v={attnWeights[i] ?? 0} max={1} color={i === 1 ? GREEN : INDIGO} text={`${((attnWeights[i] ?? 0) * 100).toFixed(0)}%`} />
            ))}
          </div>
        )}
        <p className="mt-4 leading-relaxed"><strong style={{ color: YELLOW }}>{INDUCTION_STEPS[step]?.title}.</strong> {INDUCTION_STEPS[step]?.body}</p>
        <div className="mt-4 space-y-1.5">
          <Bar label="logit diff “Potter” − “Ron”" v={logitDiff} max={6} color={patched ? SKY : GREEN} text={logitDiff.toFixed(1)} />
          <p className="font-mono2 text-xs" style={{ color: DIMT }}>
            {patched
              ? "activation patching: induction-head output from the clean run transplanted into “Hermione Granger … Hermione ___” → model now predicts “Potter” there too. The circuit is causally responsible, not just correlated."
              : "toggle patching to test causality, not just correlation"}
          </p>
        </div>
      </Stage>
      <div className="mt-4 flex flex-wrap gap-2">
        <Btn disabled={step === 0} onClick={() => setStep(step - 1)}>← Prev</Btn>
        <Btn primary disabled={step === INDUCTION_STEPS.length - 1} onClick={() => setStep(step + 1)}>Next step →</Btn>
        <Btn pressed={patched} onClick={() => setPatched(!patched)}>{patched ? "✓ Activation patched" : "Patch induction head"}</Btn>
      </div>
    </div>
  );
}

/* ---------- 8. Sparse Autoencoders & Features ---------- */
export function SaeViz() {
  const [l1, setL1] = useState(0.35);
  const [dictSize, setDictSize] = useState(64);
  const { feats, active, reconErr, neuronMix } = useMemo(() => {
    const rng = mulberry(31);
    // true sparse features for a token like " Paris, capital of France"
    const names = ["capital-city", "French", "geography", "tourism", "proper-noun", "Europe", "river", "fashion",
      "history", "currency-euro", "language", "museum", "politics", "food", "airport-code", "olympics"];
    const trueActs = names.map((_, i) => Math.max(0, [2.6, 2.2, 1.9, 1.2, 1.6, 1.4, 0.5, 0.7, 0.9, 0.6, 1.1, 0.8, 0.4, 0.3, 0.2, 0.1][i] ?? 0) + gauss(rng) * 0.05);
    // SAE estimate: soft-thresholding by L1; small dictionary merges features (polysemantic)
    const merge = Math.max(0, 1 - dictSize / 128);
    const feats = names.map((name, i) => {
      const merged = (trueActs[i] ?? 0) + merge * (trueActs[(i + 5) % names.length] ?? 0) * 0.7;
      return { name, act: Math.max(0, merged - l1 * 1.6) };
    }).sort((a, b) => b.act - a.act);
    const active = feats.filter((f) => f.act > 0.02).length;
    const reconErr = Math.sqrt(trueActs.reduce((a, t, i) => {
      const est = feats.find((f) => f.name === names[i])?.act ?? 0;
      return a + (t - est) ** 2;
    }, 0) / names.length);
    return { feats: feats.slice(0, 8), active, reconErr, neuronMix: merge };
  }, [l1, dictSize]);
  return (
    <div>
      <Stage label="Sparse autoencoder feature activations for a token, sparsity vs reconstruction tradeoff">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>token “ Paris” · residual stream → SAE dictionary of {dictSize} features (model dim 32 — overcomplete)</p>
        <div className="mt-4 space-y-1.5">
          {feats.map((f) => (
            <Bar key={f.name} label={f.name} v={f.act} max={3} color={f.act > 1 ? GREEN : f.act > 0.3 ? TEAL : INDIGO} text={f.act.toFixed(2)} />
          ))}
        </div>
        <Readout items={[
          ["active features", `${active}/16 shown`],
          ["reconstruction error", reconErr.toFixed(3)],
          ["feature merging (polysemanticity)", neuronMix > 0.4 ? "high — dictionary too small" : neuronMix > 0.15 ? "some" : "low — monosemantic"],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Sparsity penalty (L1)" value={l1} min={0} max={1} step={0.01} onChange={setL1} format={(v) => v.toFixed(2)} />
        <Slider label="Dictionary size" value={dictSize} min={16} max={256} step={16} onChange={setDictSize} format={(v) => `${v} feats`} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Neurons are polysemantic because models pack more features than dimensions (superposition). An SAE with a big dictionary + L1 sparsity unpacks them into monosemantic features — push L1 too far and reconstruction dies; shrink the dictionary and features merge back together.</p>
    </div>
  );
}

/* ---------- 9. Video Generation (Diffusion Transformers) ---------- */
export function VideoGenViz() {
  const [step, setStep] = useState(6);
  const [frames, setFrames] = useState(8);
  const totalSteps = 20;
  const noise = Math.pow(1 - step / totalSteps, 1.6);
  const rng = mulberry(1234);
  const cells = useMemo(() => Array.from({ length: 8 * 6 }, () => rng()), [frames]); // eslint-disable-line
  const consistency = Math.min(0.99, 0.35 + (step / totalSteps) * 0.62);
  const patchesPerFrame = 6 * 4;
  return (
    <div>
      <Stage label="Video diffusion transformer denoising spacetime patches across frames">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>
          prompt: “a red ball bounces across a beach” · spacetime patches: {frames} frames × {patchesPerFrame} = {frames * patchesPerFrame} tokens, full attention
        </p>
        <div className="grid grid-cols-4 gap-2 mt-4">
          {Array.from({ length: frames }, (_, f) => {
            const ballX = 0.12 + (f / Math.max(1, frames - 1)) * 0.76;
            const ballY = 0.62 - Math.abs(Math.sin(f * 1.1)) * 0.38;
            return (
              <div key={f} className="relative rounded-lg overflow-hidden border border-white/15" style={{ aspectRatio: "4/3", background: "linear-gradient(180deg,#1d3a5f 0 62%,#8a6d3b 62% 100%)" }}>
                {cells.slice(f * 6, f * 6 + 6).map((c, i) => (
                  <span key={i} aria-hidden className="absolute rounded-sm"
                    style={{
                      left: `${(i % 3) * 33}%`, top: `${Math.floor(i / 3) * 50}%`, width: "33%", height: "50%",
                      background: `rgba(${c > 0.5 ? "255,255,255" : "0,0,0"},${(noise * 0.55 * c).toFixed(2)})`,
                    }} />
                ))}
                <span aria-hidden className="absolute rounded-full viz-move"
                  style={{
                    left: `${ballX * 100 - 7}%`, top: `${ballY * 100 - 10}%`, width: "15%", aspectRatio: "1",
                    background: "#f87171", opacity: 1 - noise * 0.75, filter: `blur(${(noise * 3).toFixed(1)}px)`,
                  }} />
                <span className="absolute bottom-1 left-1.5 font-mono2 text-[10px] text-white/70">f{f + 1}</span>
              </div>
            );
          })}
        </div>
        <div className="mt-4 space-y-1.5">
          <Bar label="temporal consistency" v={consistency} max={1} color={GREEN} text={`${(consistency * 100).toFixed(0)}%`} />
          <Bar label="remaining noise" v={noise} max={1} color={PINK} text={`${(noise * 100).toFixed(0)}%`} />
        </div>
        <Readout items={[
          ["denoising step", `${step}/${totalSteps}`],
          ["attention pairs", `${(frames * patchesPerFrame) ** 2}`.replace(/\B(?=(\d{3})+(?!\d))/g, ",")],
          ["3D VAE latent", `${frames}× compressed`],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Denoising step" value={step} min={0} max={totalSteps} step={1} onChange={setStep} format={(v) => `${v}/${totalSteps}`} />
        <Slider label="Frames" value={frames} min={4} max={16} step={4} onChange={setFrames} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Sora-style DiT: video is compressed by a 3D VAE, cut into spacetime patches, and denoised jointly — attention across time is what keeps the ball the same ball. More frames = quadratic attention cost, the core scaling pain.</p>
    </div>
  );
}

/* ---------- 10. Computer-Use & Voice Agents ---------- */
const CU_STEPS = [
  { title: "1 · Screenshot", body: "The agent sees pixels, not DOM: a 1920×1080 screenshot of the desktop. A vision model grounds elements — “the blue Book button at (1240, 640)”." },
  { title: "2 · Reason & plan", body: "“Goal: book the 9:40 train. The date field shows tomorrow — wrong. First click the date field, then type Friday's date, then Book.”" },
  { title: "3 · Act", body: "Emits a tool call: click(1240, 640) → type(\"2027-01-02\") → key(Enter). Coordinates, not selectors — works on any app, breaks if the window moves." },
  { title: "4 · Verify", body: "New screenshot: confirmation page visible? If a popup appeared instead, re-plan. The loop repeats until the goal state is observed — or a human approves payment." },
];
export function ComputerUseViz() {
  const [step, setStep] = useState(0);
  const [asr, setAsr] = useState(120);
  const [llm, setLlm] = useState(280);
  const [tts, setTts] = useState(90);
  const total = asr + llm + tts;
  return (
    <div>
      <Stage label="Computer-use agent screenshot-action loop and realtime voice latency budget">
        <div className="rounded-xl border border-white/20 overflow-hidden">
          <div className="flex items-center gap-1.5 px-3 py-2 bg-white/10">
            <span className="w-2.5 h-2.5 rounded-full bg-[#f87171]" /><span className="w-2.5 h-2.5 rounded-full bg-[#f2c14e]" /><span className="w-2.5 h-2.5 rounded-full bg-[#34d399]" />
            <span className="font-mono2 text-xs ml-2" style={{ color: DIMT }}>trains.example — agent's screenshot</span>
          </div>
          <div className="relative p-4" style={{ minHeight: 130 }}>
            <p className="font-mono2 text-sm">🚆 9:40 → Chennai · ₹845</p>
            <p className="font-mono2 text-sm mt-2" style={{ color: DIMT }}>
              Date: <span className="px-2 py-0.5 rounded border" style={{ borderColor: step >= 2 ? GREEN : "rgba(255,255,255,0.3)", color: step >= 2 ? GREEN : "#eef0f3" }}>
                {step >= 2 ? "2027-01-02" : "2026-12-27 (wrong)"}</span>
            </p>
            <span className="inline-block mt-3 px-4 py-2 rounded-full font-mono2 text-sm viz-move"
              style={{ background: step >= 3 ? GREEN : "#5b4bc4", color: "#fff", transform: step === 2 ? "scale(1.08)" : "none" }}>
              {step >= 3 ? "✓ Booked — PNR 4821" : "Book ticket"}
            </span>
            {step === 0 && <span className="absolute font-mono2 text-xs px-2 py-1 rounded" style={{ right: 12, top: 12, background: "rgba(242,193,78,0.2)", color: YELLOW }}>👁 grounding: Book @ (1240,640)</span>}
            {step === 2 && <span className="absolute font-mono2 text-xs px-2 py-1 rounded" style={{ right: 12, top: 12, background: "rgba(52,211,153,0.2)", color: GREEN }}>🖱 click(1240,640)</span>}
          </div>
        </div>
        <p className="mt-4 leading-relaxed"><strong style={{ color: YELLOW }}>{CU_STEPS[step]?.title}.</strong> {CU_STEPS[step]?.body}</p>
        <div className="mt-5 space-y-1.5">
          <p className="font-mono2 text-xs uppercase tracking-wider" style={{ color: DIMT }}>Voice agent latency budget (human turn gap ≈ 200–300 ms)</p>
          <Bar label="ASR endpointing" v={asr} max={600} color={SKY} text={`${asr} ms`} />
          <Bar label="LLM time-to-first-token" v={llm} max={600} color={INDIGO} text={`${llm} ms`} />
          <Bar label="TTS first audio" v={tts} max={600} color={TEAL} text={`${tts} ms`} />
          <Bar label="TOTAL mouth-to-ear" v={total} max={1200} color={total <= 500 ? GREEN : total <= 800 ? YELLOW : RED} text={`${total} ms`} />
        </div>
        <Readout items={[["feels", total <= 500 ? "conversational" : total <= 800 ? "slight lag" : "walkie-talkie"], ["fix", "streaming ASR + small fast model + streaming TTS, overlap everything"]]} />
      </Stage>
      <div className="mt-4 flex flex-wrap gap-2">
        <Btn disabled={step === 0} onClick={() => setStep(step - 1)}>← Prev</Btn>
        <Btn primary disabled={step === CU_STEPS.length - 1} onClick={() => setStep(step + 1)}>Next step →</Btn>
      </div>
      <div className="mt-3 space-y-1">
        <Slider label="ASR endpointing" value={asr} min={40} max={500} step={10} onChange={setAsr} format={(v) => `${v} ms`} />
        <Slider label="LLM TTFT" value={llm} min={60} max={900} step={10} onChange={setLlm} format={(v) => `${v} ms`} />
        <Slider label="TTS first audio" value={tts} min={30} max={400} step={10} onChange={setTts} format={(v) => `${v} ms`} />
      </div>
    </div>
  );
}

export const VIZ10: Record<string, () => React.ReactElement> = {
  "ml-association-rule-mining-apriori": AprioriViz,
  "ml-survival-analysis": SurvivalViz,
  "ml-uplift-modeling": UpliftViz,
  "ml-online-learning-concept-drift-adaptation": OnlineDriftViz,
  "ml-automl-overview": NasViz,
  "ai-scaling-laws": ScalingViz,
  "ai-mechanistic-interpretability-circuits": MechInterpViz,
  "ai-sparse-autoencoders-sae-superposition": SaeViz,
  "ai-video-generation-diffusion-transformers": VideoGenViz,
  "ai-computer-use-agents": ComputerUseViz,
};
