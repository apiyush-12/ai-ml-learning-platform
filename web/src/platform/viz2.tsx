"use client";

// Batch 2 interactive visualizations.
import { useEffect, useMemo, useRef, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";

function Stage({ children, label }: { children: React.ReactNode; label: string }) {
  return <div role="img" aria-label={label} className="rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-4 sm:p-6 overflow-hidden shadow-xl">{children}</div>;
}
function Slider({ label, value, min, max, step, onChange, format }: {
  label: string; value: number; min: number; max: number; step: number;
  onChange: (v: number) => void; format?: (v: number) => string;
}) {
  return (
    <label className="flex items-center gap-3 text-sm min-h-[40px]">
      <span className="w-32 shrink-0 text-[var(--dim)]">{label}</span>
      <input aria-label={label} type="range" className="flex-1 min-w-0" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(Number(e.target.value))} />
      <span className="font-mono2 w-16 text-right text-sm">{format ? format(value) : value}</span>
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
function Btn({ children, onClick, primary, disabled }: { children: React.ReactNode; onClick: () => void; primary?: boolean; disabled?: boolean }) {
  return (
    <button type="button" disabled={disabled} onClick={onClick}
      className={`px-4 py-2 rounded-full font-medium min-h-[40px] disabled:opacity-40 ${primary ? "bg-[var(--accent)] text-[var(--on-accent)]" : "border border-[var(--border)]"}`}>
      {children}
    </button>
  );
}

/* ---------- Train-Test Split & K-Fold ---------- */
export function KFoldViz() {
  const [testPct, setTestPct] = useState(20);
  const [fold, setFold] = useState(0);
  const [playing, setPlaying] = useState(false);
  const K = 5, N = 20;
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setFold((f) => (f + 1) % K), 900);
    return () => clearInterval(id);
  }, [playing]);
  const scores = [83, 86, 82, 85, 84];
  return (
    <div>
      <Stage label={`K-fold rotation, test fold ${fold + 1} of 5, mean score 84 percent`}>
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>Single split — train (teal) vs held-out test (pink)</p>
        <div className="flex h-9 rounded-xl overflow-hidden" aria-hidden>
          <div className="grid place-items-center font-mono2 text-sm text-[#06231e] font-semibold" style={{ width: `${100 - testPct}%`, background: TEAL, transition: "width .3s" }}>train {100 - testPct}%</div>
          <div className="grid place-items-center font-mono2 text-sm text-[#2b0a1a] font-semibold" style={{ width: `${testPct}%`, background: PINK, transition: "width .3s" }}>test {testPct}%</div>
        </div>
        <p className="font-mono2 text-xs mt-6 mb-2" style={{ color: DIMT }}>5-Fold cross-validation — the pink test fold rotates; every row is tested once</p>
        <div className="space-y-1.5" aria-hidden>
          {Array.from({ length: K }, (_, r) => (
            <div key={r} className="flex items-center gap-2">
              <span className="font-mono2 text-[11px] w-14 shrink-0" style={{ color: r === fold ? YELLOW : DIMT }}>round {r + 1}</span>
              <div className="flex gap-1 flex-1">
                {Array.from({ length: N }, (_, i) => {
                  const isTest = Math.floor(i / (N / K)) === r;
                  const active = r === fold;
                  return <div key={i} className="h-5 flex-1 rounded-[4px]" style={{
                    background: isTest ? PINK : TEAL, opacity: active ? 1 : 0.28,
                    transform: active && isTest ? "scaleY(1.25)" : "none", transition: "all .35s",
                  }} />;
                })}
              </div>
              <span className="font-mono2 text-xs w-12 text-right" style={{ color: r === fold ? YELLOW : DIMT }}>{scores[r]}%</span>
            </div>
          ))}
        </div>
        <Readout items={[["test fold", `${fold + 1} / 5`], ["this round", `${scores[fold]}%`], ["CV mean", "84.0%"], ["spread", "±1.4%"]]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Test size %" value={testPct} min={10} max={50} step={5} onChange={setTestPct} format={(v) => `${v}%`} />
        <div className="flex flex-wrap gap-2 mt-1">
          <Btn primary onClick={() => setPlaying((p) => !p)}>{playing ? "Pause fold rotation" : "▶ Play fold rotation"}</Btn>
          <Btn onClick={() => setFold((fold + 1) % K)}>Next fold →</Btn>
        </div>
        <p className="text-sm text-[var(--dim)] mt-2">One split = one possibly lucky score. K-fold averages K honest scores — stabler, and every row gets its turn as the exam.</p>
      </div>
    </div>
  );
}

/* ---------- Feature Scaling ---------- */
const SCALE_PTS: [number, number][] = [[25000, 24], [32000, 31], [41000, 29], [48000, 38], [55000, 44], [63000, 41], [72000, 52], [88000, 58], [95000, 49], [110000, 63]];
export function ScalingViz() {
  const [method, setMethod] = useState<"raw" | "standard" | "minmax">("raw");
  const xs = SCALE_PTS.map((p) => p[0]), ys = SCALE_PTS.map((p) => p[1]);
  const stat = (a: number[]) => { const m = a.reduce((s, v) => s + v, 0) / a.length; const sd = Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length); return { m, sd, min: Math.min(...a), max: Math.max(...a) }; };
  const sx = stat(xs), sy = stat(ys);
  const tx = (v: number) => method === "raw" ? v / 120000 : method === "standard" ? ((v - sx.m) / sx.sd + 2.2) / 4.4 : (v - sx.min) / (sx.max - sx.min);
  const ty = (v: number) => method === "raw" ? v / 70 : method === "standard" ? ((v - sy.m) / sy.sd + 2.2) / 4.4 : (v - sy.min) / (sy.max - sy.min);
  const W = 520, H = 300, px = (u: number) => 45 + u * (W - 80), py = (u: number) => H - 35 - u * (H - 70);
  const labels = { raw: ["salary ₹ →", "age"], standard: ["salary z-score →", "age z"], minmax: ["salary [0,1] →", "age [0,1]"] } as const;
  return (
    <div>
      <Stage label={`Scatter of salary versus age, scaling method ${method}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[0.25, 0.5, 0.75].map((u) => <g key={u}><line x1={45} x2={W - 35} y1={py(u)} y2={py(u)} stroke={GRID} /><line x1={px(u)} x2={px(u)} y1={py(0)} y2={py(1)} stroke={GRID} /></g>)}
          {method !== "raw" && <line x1={px(0)} y1={py(0)} x2={px(1)} y2={py(1)} stroke={INDIGO} strokeDasharray="5 5" opacity={0.6} />}
          {SCALE_PTS.map(([x, y], i) => (
            <circle key={i} className="viz-ball" cx={px(tx(x))} cy={py(ty(y))} r={7} fill={TEAL} stroke="#101826" strokeWidth={2} />
          ))}
          <text x={W - 35} y={H - 10} fill={DIMT} fontSize={12} textAnchor="end">{labels[method][0]}</text>
          <text x={12} y={30} fill={DIMT} fontSize={12}>{labels[method][1]}</text>
        </svg>
        <Readout items={[["method", method === "raw" ? "raw units" : method === "standard" ? "z = (x−μ)/σ" : "(x−min)/(max−min)"],
          ["salary range", method === "raw" ? "25k–110k" : method === "standard" ? "mean 0, σ 1" : "0 – 1"],
          ["age range", method === "raw" ? "24–63" : method === "standard" ? "mean 0, σ 1" : "0 – 1"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Scaling method">
        {([["raw", "Raw (unscaled)"], ["standard", "Standardization"], ["minmax", "Min-Max normalization"]] as const).map(([m, label]) => (
          <button key={m} type="button" aria-pressed={method === m} onClick={() => setMethod(m)}
            className={`px-4 py-2 rounded-full font-medium min-h-[40px] ${method === m ? "bg-[var(--accent)] text-[var(--on-accent)]" : "border border-[var(--border)]"}`}>{label}</button>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Same 10 people, three unit systems. Raw: salary's huge numbers dominate any distance. Scaled: both features speak at the same volume.</p>
    </div>
  );
}

/* ---------- One-Hot Encoding ---------- */
const OH_ROWS = ["Delhi", "Mumbai", "Delhi", "Chennai", "Mumbai", "Delhi"];
const OH_CATS = ["Chennai", "Delhi", "Mumbai"];
export function OneHotViz() {
  const [shown, setShown] = useState(1);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setShown((s) => { if (s >= OH_ROWS.length) { setPlaying(false); return s; } return s + 1; }), 750);
    return () => clearInterval(id);
  }, [playing]);
  return (
    <div>
      <Stage label={`One-hot encoding table, ${shown} of ${OH_ROWS.length} rows transformed`}>
        <div className="overflow-x-auto">
          <table className="w-full font-mono2 text-sm" aria-hidden>
            <thead><tr className="text-left" style={{ color: DIMT }}>
              <th className="py-2 pr-3 font-medium">city (raw)</th><th className="py-2 pr-3 font-medium">label-encoded ✗</th>
              {OH_CATS.map((c) => <th key={c} className="py-2 px-2 font-medium text-center">city_{c}</th>)}
            </tr></thead>
            <tbody>
              {OH_ROWS.map((city, r) => (
                <tr key={r} style={{ opacity: r < shown ? 1 : 0.25, transition: "opacity .4s" }}>
                  <td className="py-2 pr-3">{city}</td>
                  <td className="py-2 pr-3" style={{ color: PINK }}>{OH_CATS.indexOf(city)}</td>
                  {OH_CATS.map((c) => {
                    const hot = r < shown && c === city;
                    return <td key={c} className="py-1.5 px-2 text-center">
                      <span className="inline-grid place-items-center w-9 h-9 rounded-lg font-semibold" style={{
                        background: hot ? TEAL : "rgba(255,255,255,0.07)", color: hot ? "#06231e" : DIMT,
                        transform: hot ? "scale(1.12)" : "none", transition: "all .35s",
                      }}>{r < shown ? (c === city ? 1 : 0) : "·"}</span>
                    </td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Readout items={[["rows encoded", `${shown}/${OH_ROWS.length}`], ["columns created", "3"], ["fake order?", "none ✓"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary onClick={() => { if (shown >= OH_ROWS.length) setShown(0); setPlaying((p) => !p); }}>{playing ? "Pause" : "▶ Encode row by row"}</Btn>
        <Btn disabled={shown >= OH_ROWS.length} onClick={() => setShown(shown + 1)}>Encode next row</Btn>
        <Btn onClick={() => { setShown(0); setPlaying(false); }}>Reset</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Label encoding (pink) claims Mumbai(2) &gt; Delhi(1) &gt; Chennai(0). One-hot makes no such claim — each city gets its own switch.</p>
    </div>
  );
}

/* ---------- Bias-Variance ---------- */
const BV_TRAIN: [number, number][] = [[0.2, 0.4], [0.8, 0.5], [1.4, 1.3], [2.0, 1.9], [2.6, 3.2], [3.2, 4.3], [3.8, 6.0], [4.4, 7.5], [5.0, 9.6]];
const BV_TEST: [number, number][] = [[0.5, 0.9], [1.7, 1.2], [2.9, 4.3], [4.1, 6.1], [4.8, 9.4]];
function polyFit(pts: [number, number][], degree: number): number[] {
  const n = degree + 1;
  const A: number[][] = Array.from({ length: n }, () => Array(n).fill(0));
  const b: number[] = Array(n).fill(0);
  for (const [x, y] of pts) {
    const powers = Array.from({ length: n }, (_, i) => (x / 5) ** i);
    for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) A[i]![j]! += powers[i]! * powers[j]!; b[i]! += powers[i]! * y; }
  }
  for (let i = 0; i < n; i++) A[i]![i]! += 1e-6;
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(A[r]![col]!) > Math.abs(A[piv]![col]!)) piv = r;
    [A[col], A[piv]] = [A[piv]!, A[col]!]; [b[col], b[piv]] = [b[piv]!, b[col]!];
    const d = A[col]![col]! || 1e-9;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = A[r]![col]! / d;
      for (let c = col; c < n; c++) A[r]![c]! -= f * A[col]![c]!;
      b[r]! -= f * b[col]!;
    }
  }
  return b.map((v, i) => v / (A[i]![i]! || 1e-9));
}
export function BiasVarianceViz() {
  const [degree, setDegree] = useState(1);
  const coef = useMemo(() => polyFit(BV_TRAIN, degree), [degree]);
  const pred = (x: number) => coef.reduce((s, c, i) => s + c * (x / 5) ** i, 0);
  const mse = (pts: [number, number][]) => pts.reduce((s, [x, y]) => s + (y - pred(x)) ** 2, 0) / pts.length;
  const trainErr = mse(BV_TRAIN), testErr = mse(BV_TEST);
  const verdict = degree <= 1 ? "UNDERFITTING — high bias" : degree <= 4 ? "SWEET SPOT ✓" : "OVERFITTING — high variance";
  const W = 520, H = 300, px = (x: number) => 40 + (x / 5.4) * (W - 70), py = (y: number) => H - 30 - (Math.max(-2, Math.min(13, y)) / 13) * (H - 60);
  const curve = Array.from({ length: 109 }, (_, i) => { const x = i * 0.05; return `${px(x)},${py(pred(x))}`; }).join(" ");
  return (
    <div>
      <Stage label={`Polynomial degree ${degree}, train MSE ${trainErr.toFixed(2)}, test MSE ${testErr.toFixed(2)}, ${verdict}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[0, 4, 8, 12].map((y) => <g key={y}><line x1={40} x2={W - 30} y1={py(y)} y2={py(y)} stroke={GRID} /><text x={32} y={py(y) + 4} fill={DIMT} fontSize={11} textAnchor="end">{y}</text></g>)}
          <polyline points={curve} fill="none" stroke={YELLOW} strokeWidth={3.5} strokeLinejoin="round" style={{ transition: "all .2s" }} />
          {BV_TRAIN.map(([x, y], i) => <circle key={i} cx={px(x)} cy={py(y)} r={6} fill={TEAL} stroke="#101826" strokeWidth={2} />)}
          {BV_TEST.map(([x, y], i) => <rect key={i} x={px(x) - 6} y={py(y) - 6} width={12} height={12} fill={PINK} stroke="#101826" strokeWidth={2} />)}
          <text x={46} y={26} fill={TEAL} fontSize={12}>● train</text>
          <text x={110} y={26} fill={PINK} fontSize={12}>■ test (unseen)</text>
          <text x={W - 30} y={26} fill={YELLOW} fontSize={13} textAnchor="end" fontWeight={700}>{verdict}</text>
        </svg>
        <Readout items={[["degree", String(degree)], ["train MSE", trainErr.toFixed(2)], ["test MSE", testErr.toFixed(2)], ["gap", (testErr - trainErr).toFixed(2)]]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Polynomial degree" value={degree} min={1} max={8} step={1} onChange={setDegree} />
        <p className="text-sm text-[var(--dim)] mt-1">Degree 1: line misses the curve (bias). Degree 2–3: captures it. Degree 8: snakes through every train point and misses the pink test squares (variance).</p>
      </div>
    </div>
  );
}

/* ---------- Decision Tree split / Entropy / Gini ---------- */
const DT_PTS: [number, number][] = [[12, 0], [18, 0], [22, 0], [27, 1], [31, 0], [35, 1], [40, 1], [44, 0], [48, 1], [52, 1], [57, 1], [63, 1], [68, 0], [74, 1]];
const entropy = (pts: [number, number][]) => {
  if (!pts.length) return 0;
  const p = pts.filter((d) => d[1] === 1).length / pts.length;
  if (p === 0 || p === 1) return 0;
  return -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
};
const gini = (pts: [number, number][]) => {
  if (!pts.length) return 0;
  const p = pts.filter((d) => d[1] === 1).length / pts.length;
  return 1 - p * p - (1 - p) * (1 - p);
};
export function DecisionTreeViz() {
  const [thr, setThr] = useState(45);
  const left = DT_PTS.filter((d) => d[0] <= thr), right = DT_PTS.filter((d) => d[0] > thr);
  const parentH = entropy(DT_PTS);
  const gain = parentH - (left.length / DT_PTS.length) * entropy(left) - (right.length / DT_PTS.length) * entropy(right);
  const W = 520, H = 240, px = (x: number) => 40 + (x / 85) * (W - 70);
  const bar = (label: string, v: number, max: number, color: string) => (
    <div className="flex items-center gap-3 text-sm">
      <span className="w-36 shrink-0" style={{ color: DIMT }}>{label}</span>
      <div className="flex-1 h-3.5 rounded-full" style={{ background: "rgba(255,255,255,0.08)" }}>
        <div className="h-3.5 rounded-full" style={{ width: `${Math.round((v / max) * 100)}%`, background: color, transition: "width .25s" }} />
      </div>
      <span className="font-mono2 w-14 text-right">{v.toFixed(3)}</span>
    </div>
  );
  return (
    <div>
      <Stage label={`Split at income ${thr}k, information gain ${gain.toFixed(3)}`}>
        <p className="font-mono2 text-sm mb-1">Will they buy? <span style={{ color: TEAL }}>● yes</span> <span style={{ color: PINK }}>● no</span> <span style={{ color: DIMT }}>— x-axis: income (₹k)</span></p>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          <rect x={px(0)} y={30} width={px(thr) - px(0)} height={130} fill="rgba(45,212,191,0.07)" />
          <rect x={px(thr)} y={30} width={px(85) - px(thr)} height={130} fill="rgba(167,155,255,0.09)" />
          <line x1={px(thr)} x2={px(thr)} y1={20} y2={175} stroke={YELLOW} strokeWidth={3} strokeDasharray="7 4" style={{ transition: "all .15s" }} />
          <text x={px(thr)} y={16} fill={YELLOW} fontSize={13} textAnchor="middle" fontWeight={700}>income ≤ {thr}k ?</text>
          {DT_PTS.map(([x, y], i) => (
            <circle key={i} className="viz-ball" cx={px(x)} cy={y === 1 ? 70 : 125} r={9} fill={y === 1 ? TEAL : PINK} stroke="#101826" strokeWidth={2} />
          ))}
          <text x={(px(0) + px(thr)) / 2} y={195} fill={DIMT} fontSize={12} textAnchor="middle">left: {left.filter((d) => d[1] === 1).length} yes / {left.filter((d) => d[1] === 0).length} no</text>
          <text x={(px(thr) + px(85)) / 2} y={195} fill={DIMT} fontSize={12} textAnchor="middle">right: {right.filter((d) => d[1] === 1).length} yes / {right.filter((d) => d[1] === 0).length} no</text>
        </svg>
        <div className="space-y-2 mt-2">
          {bar("Entropy (parent)", parentH, 1, DIMT)}
          {bar("Entropy left", entropy(left), 1, TEAL)}
          {bar("Entropy right", entropy(right), 1, INDIGO)}
          {bar("Information gain", Math.max(0, gain), 1, YELLOW)}
          {bar("Gini left / right", (gini(left) + gini(right)) / 2, 0.5, PINK)}
        </div>
      </Stage>
      <div className="mt-2">
        <Slider label="Split threshold ₹k" value={thr} min={10} max={80} step={1} onChange={setThr} format={(v) => `${v}k`} />
        <p className="text-sm text-[var(--dim)] mt-1">Hunt for the threshold where information gain peaks (try ~33k). That maximum-gain question is exactly what the tree algorithm picks.</p>
      </div>
    </div>
  );
}

/* ---------- Neuron & Activations ---------- */
const ACTS = {
  ReLU: (z: number) => Math.max(0, z),
  Sigmoid: (z: number) => 1 / (1 + Math.exp(-z)),
  Tanh: (z: number) => Math.tanh(z),
  GELU: (z: number) => 0.5 * z * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (z + 0.044715 * z ** 3))),
} as const;
type ActName = keyof typeof ACTS;
export function NeuronViz() {
  const [x, setX] = useState(1.5); const [w, setW] = useState(1.2); const [b, setB] = useState(-0.5);
  const [act, setAct] = useState<ActName>("ReLU");
  const z = w * x + b, out = ACTS[act](z);
  const W = 520, H = 280, px = (v: number) => 40 + ((v + 5) / 10) * (W - 70), py = (v: number) => H - 35 - ((v + 1.5) / 5) * (H - 65);
  const curve = Array.from({ length: 101 }, (_, i) => { const v = -5 + i * 0.1; return `${px(v)},${py(Math.max(-1.5, Math.min(3.5, ACTS[act](v))))}`; }).join(" ");
  return (
    <div>
      <Stage label={`Neuron z equals ${z.toFixed(2)}, ${act} output ${out.toFixed(3)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          <line x1={px(-5)} x2={px(5)} y1={py(0)} y2={py(0)} stroke={GRID} />
          <line x1={px(0)} x2={px(0)} y1={py(-1.5)} y2={py(3.5)} stroke={GRID} />
          <polyline points={curve} fill="none" stroke={INDIGO} strokeWidth={3.5} strokeLinejoin="round" />
          <line x1={px(Math.max(-5, Math.min(5, z)))} x2={px(Math.max(-5, Math.min(5, z)))} y1={py(0)} y2={py(out)} stroke={YELLOW} strokeDasharray="4 4" />
          <circle className="viz-ball" cx={px(Math.max(-5, Math.min(5, z)))} cy={py(out)} r={10} fill={YELLOW} stroke="#101826" strokeWidth={2} />
          <text x={W - 30} y={py(0) - 8} fill={DIMT} fontSize={12} textAnchor="end">z = w·x + b →</text>
          <text x={46} y={26} fill={DIMT} fontSize={12}>{act}(z)</text>
        </svg>
        <Readout items={[["z", z.toFixed(2)], [`${act}(z)`, out.toFixed(3)], ["fires?", out > 0.5 ? "yes ●" : "weak ○"]]} />
      </Stage>
      <div className="mt-2">
        <div className="flex flex-wrap gap-2 mb-1" role="group" aria-label="Activation function">
          {(Object.keys(ACTS) as ActName[]).map((a) => (
            <button key={a} type="button" aria-pressed={act === a} onClick={() => setAct(a)}
              className={`px-4 py-2 rounded-full font-medium min-h-[40px] ${act === a ? "bg-[var(--accent-ai)] text-white" : "border border-[var(--border)]"}`}>{a}</button>
          ))}
        </div>
        <Slider label="Input x" value={x} min={-3} max={3} step={0.1} onChange={setX} format={(v) => v.toFixed(1)} />
        <Slider label="Weight w" value={w} min={-2.5} max={2.5} step={0.1} onChange={setW} format={(v) => v.toFixed(1)} />
        <Slider label="Bias b" value={b} min={-3} max={3} step={0.1} onChange={setB} format={(v) => v.toFixed(1)} />
        <p className="text-sm text-[var(--dim)] mt-1">Push z negative with ReLU: output pins to 0 (dead neuron). Sigmoid saturates at both ends — where gradients vanish.</p>
      </div>
    </div>
  );
}

/* ---------- Backpropagation ---------- */
const BP_PHASES = [
  { title: "Ready", body: "Inputs x₁=2, x₂=−1 wait at the left. Target y=3. Press Step to run the forward pass." },
  { title: "Forward · hidden layer", body: "Hidden neurons compute weighted sums + ReLU. Activations are cached — backward will need them." },
  { title: "Forward · output & loss", body: "Prediction ŷ=1.0 vs target 3 → Loss=(1−3)²=4. The miss is measured." },
  { title: "Backward · output gradient", body: "∂L/∂ŷ = 2(ŷ−y) = −4. Negative: raising ŷ would reduce loss. Error signal starts flowing back (pink)." },
  { title: "Backward · hidden gradients", body: "Chain rule: each weight's gradient = error signal × input it saw. Gradients reach every edge." },
  { title: "Update weights", body: "w ← w − η·∂L/∂w for every weight. Next forward pass predicts closer to 3. Repeat millions of times = training." },
];
export function BackpropViz() {
  const [phase, setPhase] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setPhase((p) => { if (p >= BP_PHASES.length - 1) { setPlaying(false); return p; } return p + 1; }), 1700);
    return () => clearInterval(id);
  }, [playing]);
  const inputs: [number, number, string][] = [[70, 80, "x₁=2"], [70, 210, "x₂=−1"]];
  const hidden: [number, number, string][] = [[250, 55, "h₁"], [250, 145, "h₂"], [250, 235, "h₃"]];
  const output: [number, number, string] = [430, 145, "ŷ"];
  const fwd = phase >= 1, fwd2 = phase >= 2, bwd = phase >= 3, bwd2 = phase >= 4, upd = phase >= 5;
  const edge = (x1: number, y1: number, x2: number, y2: number, state: "idle" | "fwd" | "bwd", key: string) => (
    <line key={key} x1={x1} y1={y1} x2={x2} y2={y2}
      stroke={state === "fwd" ? TEAL : state === "bwd" ? PINK : "rgba(255,255,255,0.18)"}
      strokeWidth={state === "idle" ? 1.5 : 3} className={state !== "idle" ? "attn-line" : undefined}
      style={{ transition: "stroke .4s" }} />
  );
  const node = (x: number, y: number, label: string, lit: boolean, color: string) => (
    <g key={label}>
      <circle cx={x} cy={y} r={27} fill={lit ? color : "#1e222b"} stroke={lit ? color : "rgba(255,255,255,0.3)"} strokeWidth={2} style={{ transition: "fill .4s" }} />
      <text x={x} y={y + 5} fill={lit ? "#101826" : DIMT} fontSize={14} textAnchor="middle" fontWeight={700}>{label}</text>
    </g>
  );
  const cur = BP_PHASES[phase] as typeof BP_PHASES[number];
  return (
    <div>
      <Stage label={`Backpropagation phase ${phase + 1}: ${cur.title}`}>
        <svg viewBox="0 0 520 290" className="w-full h-auto">
          {inputs.map(([x, y]) => hidden.map(([hx, hy], j) => edge(x + 27, y, hx - 27, hy, bwd2 ? "bwd" : fwd ? "fwd" : "idle", `${x}-${j}`)))}
          {hidden.map(([hx, hy], j) => edge(hx + 27, hy, output[0] - 27, output[1], bwd ? "bwd" : fwd2 ? "fwd" : "idle", `o-${j}`))}
          {inputs.map(([x, y, l]) => node(x, y, l, true, TEAL))}
          {hidden.map(([x, y, l]) => node(x, y, l, fwd, bwd2 ? PINK : INDIGO))}
          {node(output[0], output[1], fwd2 ? "ŷ=1" : "ŷ", fwd2, bwd ? PINK : YELLOW)}
          {fwd2 && <text x={430} y={215} fill={YELLOW} fontSize={14} textAnchor="middle" fontWeight={700}>Loss = 4</text>}
          {bwd && <text x={430} y={238} fill={PINK} fontSize={13} textAnchor="middle">∂L/∂ŷ = −4</text>}
          {upd && <text x={260} y={282} fill={TEAL} fontSize={14} textAnchor="middle" fontWeight={700}>w ← w − η·∂L/∂w ✓</text>}
        </svg>
        <div aria-live="polite">
          <p className="font-semibold">{phase + 1}. {cur.title}</p>
          <p className="mt-1 leading-relaxed" style={{ color: DIMT }}>{cur.body}</p>
        </div>
        <div className="flex gap-1.5 mt-4" aria-hidden>
          {BP_PHASES.map((_, i) => <div key={i} className="h-1.5 flex-1 rounded-full" style={{ background: i <= phase ? YELLOW : "rgba(255,255,255,0.15)", transition: "background .3s" }} />)}
        </div>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary onClick={() => { if (phase >= BP_PHASES.length - 1) setPhase(0); setPlaying((p) => !p); }}>{playing ? "Pause" : "▶ Play forward + backward"}</Btn>
        <Btn disabled={phase >= BP_PHASES.length - 1} onClick={() => setPhase(phase + 1)}>Step →</Btn>
        <Btn onClick={() => { setPhase(0); setPlaying(false); }}>Reset</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Teal = activations flowing forward. Pink = gradients flowing backward, blaming each weight for its share of the error.</p>
    </div>
  );
}

/* ---------- Positional Encoding & RoPE ---------- */
export function PositionalViz() {
  const [pos, setPos] = useState(3);
  const [mode, setMode] = useState<"sinusoidal" | "rope">("rope");
  const dims = 12;
  const pe = Array.from({ length: dims }, (_, i) => {
    const angle = pos / Math.pow(10000, (2 * Math.floor(i / 2)) / dims);
    return i % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
  });
  const pairs = [0.9, 0.45, 0.18].map((theta, i) => ({ theta, angle: pos * theta, color: [TEAL, YELLOW, INDIGO][i] as string }));
  const C = 130, R = 95;
  return (
    <div>
      <Stage label={`Positional encoding at position ${pos}, mode ${mode}`}>
        {mode === "sinusoidal" ? (
          <div aria-hidden>
            <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>PE(position {pos}) added to the token embedding — each bar is one dimension</p>
            <div className="flex items-end gap-1.5 h-40">
              {pe.map((v, i) => (
                <div key={i} className="flex-1 flex flex-col justify-end h-full">
                  <div className="rounded-t-md" style={{
                    height: `${Math.max(4, ((v + 1) / 2) * 100)}%`,
                    background: v >= 0 ? TEAL : PINK, transition: "height .35s",
                  }} />
                  <span className="font-mono2 text-[10px] text-center mt-1" style={{ color: DIMT }}>{i}</span>
                </div>
              ))}
            </div>
            <p className="font-mono2 text-xs mt-2" style={{ color: DIMT }}>fast waves (left) = fine position · slow waves (right) = coarse position</p>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-6" aria-hidden>
            <svg viewBox="0 0 260 260" className="w-[240px] h-auto shrink-0 mx-auto">
              <circle cx={C} cy={C} r={R} fill="none" stroke={GRID} />
              <line x1={C - R} x2={C + R} y1={C} y2={C} stroke={GRID} /><line x1={C} x2={C} y1={C - R} y2={C + R} stroke={GRID} />
              {pairs.map((p, i) => {
                const r = R - i * 26;
                const x2 = C + r * Math.cos(-p.angle), y2 = C + r * Math.sin(-p.angle);
                return (
                  <g key={i}>
                    <line x1={C} y1={C} x2={x2} y2={y2} stroke={p.color} strokeWidth={3.5} strokeLinecap="round" style={{ transition: "all .4s" }} />
                    <circle className="viz-ball" cx={x2} cy={y2} r={7} fill={p.color} stroke="#101826" strokeWidth={2} />
                  </g>
                );
              })}
              <circle cx={C} cy={C} r={5} fill="#fff" />
            </svg>
            <div className="flex-1 min-w-[200px]">
              <p className="leading-relaxed">RoPE rotates each Query/Key vector pair by <strong>position × θ</strong>. Different dimension pairs rotate at different speeds (θ).</p>
              <div className="mt-3 space-y-1.5 font-mono2 text-sm">
                {pairs.map((p, i) => (
                  <p key={i}><span style={{ color: p.color }}>●</span> pair {i + 1}: θ={p.theta} → rotated {((p.angle * 180) / Math.PI).toFixed(0)}° at position {pos}</p>
                ))}
              </div>
              <p className="mt-3 text-sm" style={{ color: DIMT }}>Attention between positions m and n then depends on (m−n) — relative distance, built into the geometry.</p>
            </div>
          </div>
        )}
        <Readout items={[["position", String(pos)], ["mode", mode], ["order visible?", "yes ✓"]]} />
      </Stage>
      <div className="mt-2">
        <div className="flex flex-wrap gap-2 mb-1" role="group" aria-label="Positional encoding type">
          {([["sinusoidal", "Sinusoidal (added)"], ["rope", "RoPE (rotation)"]] as const).map(([m, label]) => (
            <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}
              className={`px-4 py-2 rounded-full font-medium min-h-[40px] ${mode === m ? "bg-[var(--accent-ai)] text-white" : "border border-[var(--border)]"}`}>{label}</button>
          ))}
        </div>
        <Slider label="Token position" value={pos} min={0} max={15} step={1} onChange={setPos} />
        <p className="text-sm text-[var(--dim)] mt-1">Slide the position: sinusoidal fingerprints shift uniquely; RoPE vectors rotate further. Either way, 'dog bites man' ≠ 'man bites dog'.</p>
      </div>
    </div>
  );
}

/* ---------- Multi-Head Attention ---------- */
const MH_WORDS = ["The", "animal", "crossed", "because", "it", "was", "tired"];
const MH_HEADS: { name: string; role: string; weights: number[] }[] = [
  { name: "Head 1", role: "coreference: it → animal", weights: [0.04, 0.58, 0.05, 0.06, 0.08, 0.05, 0.14] },
  { name: "Head 2", role: "syntax: previous token", weights: [0.03, 0.05, 0.04, 0.62, 0.1, 0.08, 0.08] },
  { name: "Head 3", role: "verb link: it → crossed", weights: [0.05, 0.12, 0.48, 0.08, 0.07, 0.1, 0.1] },
  { name: "Head 4", role: "state: it → tired", weights: [0.03, 0.18, 0.04, 0.05, 0.06, 0.12, 0.52] },
];
const MH_COLORS = [YELLOW, TEAL, INDIGO, PINK];
export function MultiHeadViz() {
  const [head, setHead] = useState(0);
  const [auto, setAuto] = useState(false);
  useEffect(() => {
    if (!auto) return;
    const id = setInterval(() => setHead((h) => (h + 1) % MH_HEADS.length), 1400);
    return () => clearInterval(id);
  }, [auto]);
  const cur = MH_HEADS[head] as typeof MH_HEADS[number];
  return (
    <div>
      <Stage label={`Multi-head attention, ${cur.name} selected: ${cur.role}`}>
        <p className="font-mono2 text-sm mb-3" style={{ color: DIMT }}>Query token: <span style={{ color: YELLOW, fontWeight: 700 }}>“it”</span> — where does each head look?</p>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3" aria-hidden>
          {MH_HEADS.map((h, hi) => (
            <div key={h.name} className="rounded-2xl p-3" style={{
              border: `2px solid ${hi === head ? MH_COLORS[hi] : "rgba(255,255,255,0.14)"}`,
              background: hi === head ? "rgba(255,255,255,0.06)" : "transparent",
              opacity: hi === head ? 1 : 0.55, transition: "all .35s",
            }}>
              <p className="font-mono2 text-xs font-semibold" style={{ color: MH_COLORS[hi] }}>{h.name}</p>
              <div className="mt-2 space-y-1">
                {MH_WORDS.map((w, wi) => (
                  <div key={w} className="flex items-center gap-1.5">
                    <span className="font-mono2 text-[10px] w-12 text-right" style={{ color: DIMT }}>{w}</span>
                    <div className="flex-1 h-2 rounded-full" style={{ background: "rgba(255,255,255,0.08)" }}>
                      <div className="h-2 rounded-full" style={{ width: `${Math.round((h.weights[wi] ?? 0) * 100)}%`, background: MH_COLORS[hi], transition: "width .4s" }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
        <div aria-live="polite" className="mt-4">
          <p className="font-semibold" style={{ color: MH_COLORS[head] }}>{cur.name} — {cur.role}</p>
          <p className="text-sm mt-1" style={{ color: DIMT }}>Outputs of all heads are concatenated, then mixed by W^O. Same sentence, four simultaneous relationships.</p>
        </div>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Select attention head">
        {MH_HEADS.map((h, i) => (
          <button key={h.name} type="button" aria-pressed={head === i} onClick={() => setHead(i)}
            className={`px-4 py-2 rounded-full font-medium min-h-[40px] ${head === i ? "bg-[var(--accent-ai)] text-white" : "border border-[var(--border)]"}`}>{h.name}</button>
        ))}
        <Btn onClick={() => setAuto((a) => !a)}>{auto ? "Pause cycle" : "▶ Cycle heads"}</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Illustrative patterns: real heads learn their roles from data, and a model may have 32+ heads per layer.</p>
    </div>
  );
}

/* ---------- Cosine Similarity & Vector Search ---------- */
const DOCS: { name: string; angle: number; len: number }[] = [
  { name: "Leave policy §2", angle: 18, len: 0.95 },
  { name: "HR handbook ch.4", angle: 42, len: 0.8 },
  { name: "Payroll FAQ", angle: 78, len: 0.9 },
  { name: "Travel policy", angle: 125, len: 0.75 },
  { name: "Canteen menu", angle: 168, len: 0.85 },
  { name: "IT security guide", angle: -55, len: 0.9 },
];
export function CosineViz() {
  const [qAngle, setQAngle] = useState(25);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const ranked = DOCS.map((d) => ({ ...d, cos: Math.cos(((d.angle - qAngle) * Math.PI) / 180) }))
    .sort((a, b) => b.cos - a.cos);
  const C = 150, R = 118;
  const pt = (angle: number, len: number): [number, number] => [C + R * len * Math.cos((angle * Math.PI) / 180), C - R * len * Math.sin((angle * Math.PI) / 180)];
  const [qx, qy] = pt(qAngle, 1);
  const onPointer = (e: React.PointerEvent) => {
    if (!dragging.current || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * 300 - C;
    const y = C - ((e.clientY - rect.top) / rect.height) * 300;
    setQAngle(Math.round((Math.atan2(y, x) * 180) / Math.PI));
  };
  return (
    <div>
      <Stage label={`Cosine similarity search; best match ${ranked[0]?.name} at ${(ranked[0]?.cos ?? 0).toFixed(2)}`}>
        <div className="flex flex-wrap gap-6 items-center">
          <svg ref={svgRef} viewBox="0 0 300 300" className="w-[270px] h-auto shrink-0 mx-auto touch-none select-none"
            onPointerMove={onPointer} onPointerUp={() => { dragging.current = false; }} onPointerLeave={() => { dragging.current = false; }}>
            <circle cx={C} cy={C} r={R} fill="none" stroke={GRID} />
            <circle cx={C} cy={C} r={R / 2} fill="none" stroke={GRID} />
            <line x1={C - R} x2={C + R} y1={C} y2={C} stroke={GRID} /><line x1={C} x2={C} y1={C - R} y2={C + R} stroke={GRID} />
            {DOCS.map((d) => {
              const [x, y] = pt(d.angle, d.len);
              const isTop = ranked[0]?.name === d.name;
              return (
                <g key={d.name}>
                  <line x1={C} y1={C} x2={x} y2={y} stroke={isTop ? TEAL : INDIGO} strokeWidth={isTop ? 3.5 : 2} opacity={isTop ? 1 : 0.55} style={{ transition: "all .2s" }} />
                  <circle cx={x} cy={y} r={isTop ? 7 : 5} fill={isTop ? TEAL : INDIGO} stroke="#101826" strokeWidth={2} />
                </g>
              );
            })}
            <line x1={C} y1={C} x2={qx} y2={qy} stroke={YELLOW} strokeWidth={4} strokeLinecap="round" />
            <circle cx={qx} cy={qy} r={13} fill={YELLOW} stroke="#101826" strokeWidth={2.5}
              style={{ cursor: "grab" }} role="slider" aria-label="Drag query vector angle" aria-valuenow={qAngle}
              onPointerDown={(e) => { dragging.current = true; (e.target as Element).setPointerCapture?.(e.pointerId); }} />
            <text x={qx} y={qy - 20} fill={YELLOW} fontSize={13} textAnchor="middle" fontWeight={700}>query ⟳ drag</text>
            <circle cx={C} cy={C} r={4} fill="#fff" />
          </svg>
          <div className="flex-1 min-w-[230px]" aria-live="polite">
            <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>RETRIEVAL RANKING — cosine(query, doc)</p>
            <ol className="space-y-1.5">
              {ranked.map((d, i) => (
                <li key={d.name} className="flex items-center gap-2.5 text-sm rounded-xl px-3 py-2"
                  style={{ background: i === 0 ? "rgba(45,212,191,0.14)" : "rgba(255,255,255,0.04)", border: `1px solid ${i === 0 ? TEAL : "transparent"}`, transition: "all .25s" }}>
                  <span className="font-mono2 w-6" style={{ color: DIMT }}>#{i + 1}</span>
                  <span className="flex-1 font-medium">{d.name}</span>
                  <span className="font-mono2" style={{ color: d.cos > 0.7 ? TEAL : d.cos > 0 ? YELLOW : PINK }}>{d.cos.toFixed(2)}</span>
                </li>
              ))}
            </ol>
          </div>
        </div>
      </Stage>
      <div className="mt-2">
        <Slider label="Query angle °" value={qAngle} min={-180} max={180} step={1} onChange={setQAngle} format={(v) => `${v}°`} />
        <p className="text-sm text-[var(--dim)] mt-1">Drag the yellow query vector (or use the slider). Smallest angle = highest cosine = top retrieved document. This is the heart of RAG retrieval.</p>
      </div>
    </div>
  );
}

export const VIZ2: Record<string, () => React.ReactElement> = {
  "ml-train-test-split": KFoldViz,
  "ml-feature-scaling": ScalingViz,
  "ml-one-hot-encoding": OneHotViz,
  "ml-bias-variance-tradeoff": BiasVarianceViz,
  "ml-decision-tree": DecisionTreeViz,
  "ai-neuron": NeuronViz,
  "ai-backpropagation": BackpropViz,
  "ai-positional-encoding": PositionalViz,
  "ai-multi-head-attention": MultiHeadViz,
  "ai-cosine-similarity": CosineViz,
};
