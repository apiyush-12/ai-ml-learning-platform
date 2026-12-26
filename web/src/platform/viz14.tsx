"use client";

// Batch 14 interactive visualizations. Real computation throughout:
// Chebyshev-basis polynomial fits + interaction slopes, a genuinely trained
// MLP solving XOR, linear-autoencoder (PCA) bottleneck reconstruction,
// triplet-loss embedding training, CRF Viterbi decoding, SimCLR/DINO
// embedding dynamics, MAE masking + context inpainting, JEPA pixel-vs-latent
// prediction error, AlphaFold pipeline step-through, and NeRF volume
// rendering vs 3D Gaussian splatting rendered pixel by pixel.
import { useMemo, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";
const GREEN = "#34d399"; const SKY = "#7dd3fc"; const RED = "#f87171"; const ORANGE = "#fb923c";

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
      <span className="font-mono2 text-xs w-20 sm:w-28 text-right">{text}</span>
    </div>
  );
}
function rnd(seed: number) { const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); }
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/* ---------- 1. Polynomial regression & interactions ---------- */
const POLY_TRAIN: [number, number][] = Array.from({ length: 14 }, (_, i) => {
  const x = -1 + (2 * i) / 13;
  return [x, Math.sin(2.2 * x) + 0.5 * x + (rnd(i * 7 + 3) - 0.5) * 0.36];
});
const polyTrue = (x: number) => Math.sin(2.2 * x) + 0.5 * x;
function cheb(x: number, deg: number): number[] {
  const t = [1, x];
  for (let k = 2; k <= deg; k++) t.push(2 * x * (t[k - 1] ?? 0) - (t[k - 2] ?? 0));
  return t.slice(0, deg + 1);
}
function polyFit(deg: number): (x: number) => number {
  const n = deg + 1;
  const A: number[][] = Array.from({ length: n }, () => Array(n + 1).fill(0));
  for (const [x, y] of POLY_TRAIN) {
    const t = cheb(x, deg);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) (A[i] as number[])[j] = ((A[i] as number[])[j] ?? 0) + (t[i] ?? 0) * (t[j] ?? 0);
      (A[i] as number[])[n] = ((A[i] as number[])[n] ?? 0) + (t[i] ?? 0) * y;
    }
  }
  for (let i = 0; i < n; i++) (A[i] as number[])[i] = ((A[i] as number[])[i] ?? 0) + 1e-6;
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r]?.[c] ?? 0) > Math.abs(A[piv]?.[c] ?? 0)) piv = r;
    const tmp = A[c]; A[c] = A[piv] as number[]; A[piv] = tmp as number[];
    const d = A[c]?.[c] ?? 1;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = (A[r]?.[c] ?? 0) / d;
      for (let k = c; k <= n; k++) (A[r] as number[])[k] = ((A[r] as number[])[k] ?? 0) - f * ((A[c] as number[])[k] ?? 0);
    }
  }
  const coef = A.map((row, i) => (row[n] ?? 0) / (row[i] ?? 1));
  return (x) => cheb(x, deg).reduce((s, t, i) => s + t * (coef[i] ?? 0), 0);
}
function PolyViz() {
  const [deg, setDeg] = useState(3);
  const [temp, setTemp] = useState(30);
  const [interact, setInteract] = useState(true);
  const fit = useMemo(() => polyFit(deg), [deg]);
  const trainRmse = Math.sqrt(POLY_TRAIN.reduce((s, [x, y]) => s + (y - fit(x)) ** 2, 0) / POLY_TRAIN.length);
  const testRmse = Math.sqrt(Array.from({ length: 61 }, (_, i) => -1 + i / 30)
    .reduce((s, x) => s + (polyTrue(x) - fit(x)) ** 2, 0) / 61);
  const W = 520, H = 290, px = (x: number) => 45 + ((x + 1) / 2) * (W - 80), py = (y: number) => H / 2 - y * 78;
  const curve = Array.from({ length: 121 }, (_, i) => -1 + i / 60)
    .map((x) => `${px(x).toFixed(1)},${py(clamp(fit(x), -1.9, 1.9)).toFixed(1)}`).join(" ");
  const truth = Array.from({ length: 61 }, (_, i) => -1 + i / 30)
    .map((x) => `${px(x).toFixed(1)},${py(polyTrue(x)).toFixed(1)}`).join(" ");
  const slopeAds = interact ? 2 + 0.15 * temp : 2;
  const verdict = deg <= 2 ? "underfitting — too stiff to bend" : deg <= 5 ? "sweet spot — bends like the truth" : "overfitting — chasing noise, wiggling between points";
  return (
    <div>
      <Stage label={`Polynomial degree ${deg} fit, train RMSE ${trainRmse.toFixed(3)}, true-function RMSE ${testRmse.toFixed(3)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[-1.5, -1, -0.5, 0, 0.5, 1, 1.5].map((y) => (
            <g key={y}><line x1={45} x2={W - 35} y1={py(y)} y2={py(y)} stroke={GRID} />
              <text x={38} y={py(y) + 4} fill={DIMT} fontSize={11} textAnchor="end">{y}</text></g>
          ))}
          <polyline points={truth} fill="none" stroke={SKY} strokeWidth={2} strokeDasharray="5 5" opacity={0.8} />
          <polyline points={curve} fill="none" stroke={YELLOW} strokeWidth={3.5} strokeLinejoin="round" />
          {POLY_TRAIN.map(([x, y], i) => <circle key={i} cx={px(x)} cy={py(y)} r={6} fill={TEAL} stroke="#101826" strokeWidth={2} />)}
          <text x={W - 35} y={26} fill={SKY} fontSize={12} textAnchor="end">- - true function</text>
          <text x={W - 35} y={44} fill={YELLOW} fontSize={12} textAnchor="end">— degree-{deg} fit</text>
        </svg>
        <Readout items={[["degree", String(deg)], ["train RMSE", trainRmse.toFixed(3)], ["vs truth RMSE", testRmse.toFixed(3)], ["verdict", verdict]]} />
        <div className="mt-5 pt-4 border-t border-white/10">
          <p className="font-mono2 text-xs uppercase tracking-[0.14em]" style={{ color: DIMT }}>
            Interaction term: ice-cream sales = 10 + 2·ads + 1·temp {interact ? "+ 0.15·ads·temp" : "(no interaction)"}
          </p>
          <div className="mt-3 space-y-2">
            <Bar label="ads effect @ 10°C" v={interact ? 3.5 : 2} max={9} color={TEAL} text={`+${(interact ? 3.5 : 2).toFixed(2)} / ad unit`} />
            <Bar label={`ads effect @ ${temp}°C`} v={slopeAds} max={9} color={YELLOW} text={`+${slopeAds.toFixed(2)} / ad unit`} />
          </div>
          <p className="text-sm mt-2" style={{ color: DIMT }}>
            {interact ? "With β₁₂x₁x₂ the effect of ads depends on temperature — advertising works harder on hot days."
              : "Without the interaction, ads have one fixed effect whatever the weather. Toggle it on and drag temperature."}
          </p>
        </div>
      </Stage>
      <div className="mt-2">
        <Slider label="Polynomial degree" value={deg} min={1} max={12} step={1} onChange={setDeg} />
        <Slider label="Temperature (°C)" value={temp} min={0} max={40} step={1} onChange={setTemp} format={(v) => `${v}°C`} />
        <div className="flex flex-wrap gap-2 mt-2">
          <Btn pressed={interact} primary={interact} onClick={() => setInteract(!interact)}>
            {interact ? "✓ Interaction term on" : "Interaction term off"}
          </Btn>
          <Btn onClick={() => setDeg(12)}>Jump to degree 12 (overfit)</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 2. Perceptron & MLP: XOR ---------- */
const XOR_CORNERS: [number, number, number][] = [[0, 0, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1]];
const XOR_PTS: [number, number, number][] = XOR_CORNERS.flatMap(([cx, cy, c], ci) =>
  Array.from({ length: 14 }, (_, i) => [
    clamp(cx + (rnd(ci * 31 + i * 3) - 0.5) * 0.34, -0.25, 1.25),
    clamp(cy + (rnd(ci * 47 + i * 5) - 0.5) * 0.34, -0.25, 1.25), c,
  ] as [number, number, number]));
function trainXor(hidden: number, epochs: number): (x: number, y: number) => number {
  if (hidden === 0) {
    // Original perceptron rule: update only on mistakes. XOR is not separable,
    // so it cycles forever — keep the best snapshot seen (3/4 corners).
    let w = [0.2, 0.2], b = -0.1;
    let bestW = [...w], bestB = b, bestScore = -1;
    for (let ep = 0; ep < epochs; ep++) {
      for (const [x, y, c] of XOR_CORNERS) {
        const pred = (w[0] as number) * x + (w[1] as number) * y + b > 0 ? 1 : 0;
        if (pred !== c) { w = [(w[0] as number) + 0.05 * (c - pred) * x, (w[1] as number) + 0.05 * (c - pred) * y]; b += 0.05 * (c - pred); }
      }
      const cornerAcc = XOR_CORNERS.filter(([x, y, c]) => ((w[0] as number) * x + (w[1] as number) * y + b > 0 ? 1 : 0) === c).length;
      const clusterAcc = XOR_PTS.filter(([x, y, c]) => ((w[0] as number) * x + (w[1] as number) * y + b > 0 ? 1 : 0) === c).length / XOR_PTS.length;
      const score = cornerAcc * 10 + clusterAcc;
      if (score > bestScore) { bestScore = score; bestW = [...w]; bestB = b; }
    }
    return (x, y) => sigmoid(2.5 * ((bestW[0] as number) * x + (bestW[1] as number) * y + bestB));
  }
  let best: ((x: number, y: number) => number) | null = null;
  let bestLoss = Infinity;
  for (let seed = 0; seed < 8; seed++) {
    const H = Math.max(hidden, 1);
    let w1 = Array.from({ length: H }, (_, h) => [(rnd(seed * 91 + h * 7) - 0.5) * 3, (rnd(seed * 57 + h * 11) - 0.5) * 3, (rnd(seed * 23 + h * 13) - 0.5) * 2]);
    let w2 = Array.from({ length: H }, (_, h) => (rnd(seed * 41 + h * 17) - 0.5) * 3);
    let b2 = 0;
    const lr = hidden === 0 ? 1.2 : 0.9;
    for (let ep = 0; ep < epochs; ep++) {
      const g1 = w1.map(() => [0, 0, 0]); const g2 = w2.map(() => 0); let gb = 0;
      for (const [x, y, c] of XOR_CORNERS) {
        const inp = hidden === 0 ? [x, y] : null;
        const hid = hidden === 0 ? inp as number[] : w1.map((w) => Math.tanh((w[0] ?? 0) * x + (w[1] ?? 0) * y + (w[2] ?? 0)));
        const z = hid.reduce((s, h, i) => s + h * (w2[i] ?? 0), b2);
        const err = sigmoid(z) - c;
        hid.forEach((h, i) => { g2[i] = (g2[i] ?? 0) + err * h; });
        gb += err;
        if (hidden > 0) {
          w1.forEach((_, i) => {
            const dh = err * (w2[i] ?? 0) * (1 - (hid[i] ?? 0) ** 2);
            (g1[i] as number[])[0] = ((g1[i] as number[])[0] ?? 0) + dh * x;
            (g1[i] as number[])[1] = ((g1[i] as number[])[1] ?? 0) + dh * y;
            (g1[i] as number[])[2] = ((g1[i] as number[])[2] ?? 0) + dh;
          });
        }
      }
      const n = XOR_CORNERS.length;
      w2 = w2.map((w, i) => w - (lr / n) * (g2[i] ?? 0));
      b2 -= (lr / n) * gb;
      if (hidden > 0) w1 = w1.map((w, i) => w.map((v, j) => v - (lr / n) * ((g1[i] as number[])[j] ?? 0)));
      else w1 = w1; // perceptron weights live in w2 directly
    }
    const f = (x: number, y: number) => {
      const hid = hidden === 0 ? [x, y] : w1.map((w) => Math.tanh((w[0] ?? 0) * x + (w[1] ?? 0) * y + (w[2] ?? 0)));
      return sigmoid(hid.reduce((s, h, i) => s + h * (w2[i] ?? 0), b2));
    };
    const loss = XOR_CORNERS.reduce((s, [x, y, c]) => s + (f(x, y) - c) ** 2, 0);
    if (loss < bestLoss) { bestLoss = loss; best = f; }
    if (hidden === 0) break;
  }
  return best as (x: number, y: number) => number;
}
function XorViz() {
  const [mode, setMode] = useState<"perc" | "mlp">("mlp");
  const [hidden, setHidden] = useState(3);
  const [epochs, setEpochs] = useState(2500);
  const f = useMemo(() => trainXor(mode === "perc" ? 0 : hidden, epochs), [mode, hidden, epochs]);
  const acc = XOR_PTS.filter(([x, y, c]) => (f(x, y) > 0.5 ? 1 : 0) === c).length / XOR_PTS.length;
  const cornerAcc = XOR_CORNERS.filter(([x, y, c]) => (f(x, y) > 0.5 ? 1 : 0) === c).length;
  const W = 440, H = 340, px = (x: number) => 55 + ((x + 0.3) / 1.6) * (W - 90), py = (y: number) => H - 45 - ((y + 0.3) / 1.6) * (H - 80);
  const G = 26;
  return (
    <div>
      <Stage label={`${mode === "perc" ? "Single perceptron" : `MLP with ${hidden} hidden units`} on XOR, cluster accuracy ${(acc * 100).toFixed(0)} percent`}>
        <div className="flex flex-col sm:flex-row gap-4 items-start">
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full sm:w-[62%] h-auto shrink-0">
            {Array.from({ length: G }, (_, i) => Array.from({ length: G }, (_, j) => {
              const x = -0.3 + (1.6 * i) / (G - 1), y = -0.3 + (1.6 * j) / (G - 1);
              const p = f(x, y);
              return <rect key={`${i}-${j}`} x={px(x) - 7} y={py(y) - 7} width={14.5} height={14.5}
                fill={p > 0.5 ? PINK : TEAL} opacity={0.12 + Math.abs(p - 0.5) * 0.75} />;
            }))}
            {XOR_PTS.map(([x, y, c], i) => (
              <circle key={i} cx={px(x)} cy={py(y)} r={6.5} fill={c ? PINK : TEAL} stroke="#101826" strokeWidth={2} />
            ))}
            <text x={px(0)} y={H - 18} fill={DIMT} fontSize={12} textAnchor="middle">x₁ = 0</text>
            <text x={px(1)} y={H - 18} fill={DIMT} fontSize={12} textAnchor="middle">x₁ = 1</text>
            <text x={22} y={py(1)} fill={DIMT} fontSize={12}>x₂=1</text>
            <text x={22} y={py(0)} fill={DIMT} fontSize={12}>x₂=0</text>
          </svg>
          <div className="flex-1 min-w-0">
            <p className="font-mono2 text-xs uppercase tracking-[0.14em]" style={{ color: DIMT }}>XOR truth table</p>
            <div className="mt-2 space-y-1.5 font-mono2 text-sm">
              {XOR_CORNERS.map(([x, y, c]) => (
                <div key={`${x}${y}`} className="flex justify-between gap-3">
                  <span>({x}, {y}) → {c}</span>
                  <span style={{ color: (f(x, y) > 0.5 ? 1 : 0) === c ? GREEN : RED }}>
                    p = {f(x, y).toFixed(2)} {(f(x, y) > 0.5 ? 1 : 0) === c ? "✓" : "✗"}
                  </span>
                </div>
              ))}
            </div>
            <p className="text-sm leading-relaxed mt-4" style={{ color: DIMT }}>
              {mode === "perc"
                ? "One straight line cannot separate the pink corners from the teal ones — XOR is not linearly separable. Best possible: 3 of 4 corners. This limitation stalled neural nets in 1969 (Minsky & Papert)."
                : "Hidden units each draw their own line; the output layer combines half-planes into a curved, two-island boundary. That composition is the universal approximation idea in miniature."}
            </p>
          </div>
        </div>
        <Readout items={[
          ["model", mode === "perc" ? "perceptron (no hidden layer)" : `MLP · ${hidden} hidden units`],
          ["corners correct", `${cornerAcc}/4`], ["cluster accuracy", `${(acc * 100).toFixed(0)}%`],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={mode === "perc"} primary={mode === "perc"} onClick={() => setMode("perc")}>Perceptron only</Btn>
        <Btn pressed={mode === "mlp"} primary={mode === "mlp"} onClick={() => setMode("mlp")}>MLP with hidden layer</Btn>
      </div>
      <div className="mt-1">
        <Slider label="Hidden units" value={hidden} min={2} max={8} step={1} onChange={(v) => { setHidden(v); setMode("mlp"); }} />
        <Slider label="Training epochs" value={epochs} min={100} max={4000} step={100} onChange={setEpochs} />
      </div>
    </div>
  );
}

/* ---------- 3. Autoencoders: bottleneck ---------- */
const AE_BASIS: number[][] = [0, 1, 2, 3].map((k) =>
  Array.from({ length: 64 }, (_, i) => {
    const x = (i % 8) / 7, y = Math.floor(i / 8) / 7;
    if (k === 0) return Math.sin(Math.PI * x) * Math.cos(Math.PI * y * 0.7);
    if (k === 1) return Math.cos(Math.PI * y) * Math.sin(Math.PI * x * 0.6);
    if (k === 2) return Math.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.08) * 1.6 - 0.4;
    return Math.sin(2 * Math.PI * (x + y) / 2) * 0.8;
  }));
const AE_CENTERS = [[1.4, -0.6, 0.8, 0.2], [-1.2, 1.1, -0.5, 0.9], [0.1, 0.3, 1.5, -1.2]];
const AE_DATA: { x: number[]; cls: number }[] = Array.from({ length: 60 }, (_, i) => {
  const cls = i % 3;
  const z = (AE_CENTERS[cls] as number[]).map((c, k) => c + (rnd(i * 13 + k * 29) - 0.5) * 0.7);
  const x = Array.from({ length: 64 }, (_, p) =>
    0.5 + z.reduce((s, zk, k) => s + zk * 0.22 * ((AE_BASIS[k] as number[])[p] ?? 0), 0) + (rnd(i * 71 + p * 3) - 0.5) * 0.06);
  return { x, cls };
});
function aePca(): { mean: number[]; comps: number[][]; vals: number[]; totalVar: number } {
  const mean = Array.from({ length: 64 }, (_, p) => AE_DATA.reduce((s, d) => s + (d.x[p] ?? 0), 0) / AE_DATA.length);
  const cov: number[][] = Array.from({ length: 64 }, () => Array(64).fill(0));
  for (const d of AE_DATA) {
    const c = d.x.map((v, p) => v - (mean[p] ?? 0));
    for (let i = 0; i < 64; i++) for (let j = 0; j < 64; j++)
      (cov[i] as number[])[j] = ((cov[i] as number[])[j] ?? 0) + ((c[i] ?? 0) * (c[j] ?? 0)) / AE_DATA.length;
  }
  const totalVar = cov.reduce((s, row, i) => s + (row[i] ?? 0), 0);
  const comps: number[][] = []; const vals: number[] = [];
  const M = cov.map((r) => [...r]);
  for (let k = 0; k < 16; k++) {
    let v = Array.from({ length: 64 }, (_, i) => rnd(k * 101 + i) - 0.5);
    for (let it = 0; it < 120; it++) {
      const w = M.map((row) => row.reduce((s, mij, j) => s + mij * (v[j] ?? 0), 0));
      const norm = Math.sqrt(w.reduce((s, x) => s + x * x, 0)) || 1;
      v = w.map((x) => x / norm);
    }
    const Mv = M.map((row) => row.reduce((s, mij, j) => s + mij * (v[j] ?? 0), 0));
    const lam = v.reduce((s, vi, i) => s + vi * (Mv[i] ?? 0), 0);
    comps.push(v); vals.push(Math.max(lam, 0));
    for (let i = 0; i < 64; i++) for (let j = 0; j < 64; j++)
      (M[i] as number[])[j] = ((M[i] as number[])[j] ?? 0) - lam * (v[i] ?? 0) * (v[j] ?? 0);
  }
  return { mean, comps, vals, totalVar };
}
function PixelGrid({ vals, label }: { vals: number[]; label: string }) {
  return (
    <div>
      <div className="grid grid-cols-8 gap-[2px] w-[128px] sm:w-[152px]" aria-hidden>
        {vals.map((v, i) => {
          const t = clamp(v, 0, 1);
          return <div key={i} className="aspect-square rounded-[3px]" style={{ background: `rgb(${Math.round(16 + t * 40)},${Math.round(24 + t * 190)},${Math.round(38 + t * 160)})` }} />;
        })}
      </div>
      <p className="font-mono2 text-xs text-center mt-2" style={{ color: DIMT }}>{label}</p>
    </div>
  );
}
function AutoencoderViz() {
  const [dims, setDims] = useState(4);
  const [noise, setNoise] = useState(0.35);
  const [cls, setCls] = useState(0);
  const pca = useMemo(aePca, []);
  const sample = AE_DATA.find((d) => d.cls === cls) as { x: number[]; cls: number };
  const noisy = sample.x.map((v, p) => v + (rnd(p * 17 + cls * 131) - 0.5) * 2 * noise * 0.45);
  const encode = (x: number[]) => pca.comps.slice(0, dims).map((c) =>
    c.reduce((s, ci, p) => s + ci * ((x[p] ?? 0) - (pca.mean[p] ?? 0)), 0));
  const z = encode(noisy);
  const recon = pca.mean.map((m, p) => m + z.reduce((s, zk, k) => s + zk * ((pca.comps[k] as number[])[p] ?? 0), 0));
  const mse = (a: number[], b: number[]) => a.reduce((s, v, i) => s + (v - (b[i] ?? 0)) ** 2, 0) / a.length;
  const keptVar = pca.vals.slice(0, dims).reduce((s, v) => s + v, 0) / pca.totalVar;
  const latent = AE_DATA.map((d) => ({
    cls: d.cls,
    a: (pca.comps[0] as number[]).reduce((s, ci, p) => s + ci * ((d.x[p] ?? 0) - (pca.mean[p] ?? 0)), 0),
    b: (pca.comps[1] as number[]).reduce((s, ci, p) => s + ci * ((d.x[p] ?? 0) - (pca.mean[p] ?? 0)), 0),
  }));
  const clsColors = [TEAL, PINK, YELLOW];
  return (
    <div>
      <Stage label={`Autoencoder bottleneck ${dims} dimensions, reconstruction MSE ${mse(recon, sample.x).toFixed(4)}, variance kept ${(keptVar * 100).toFixed(0)} percent`}>
        <div className="flex flex-wrap gap-4 sm:gap-6 items-start justify-center">
          <PixelGrid vals={sample.x} label="original 8×8 (64 values)" />
          <PixelGrid vals={noisy} label={`noisy input (σ≈${(noise * 0.26).toFixed(2)})`} />
          <PixelGrid vals={recon} label={`reconstruction from ${dims} numbers`} />
          <div>
            <svg viewBox="0 0 170 150" className="w-[152px] h-auto" aria-hidden>
              <line x1={85} x2={85} y1={5} y2={145} stroke={GRID} /><line x1={5} x2={165} y1={75} y2={75} stroke={GRID} />
              {latent.map((p, i) => (
                <circle key={i} cx={85 + p.a * 55} cy={75 - p.b * 55} r={4.5} fill={clsColors[p.cls]} opacity={0.85} />
              ))}
              <circle cx={85 + (z[0] ?? 0) * 55} cy={75 - (z[1] ?? 0) * 55} r={8} fill="none" stroke="#fff" strokeWidth={2} />
            </svg>
            <p className="font-mono2 text-xs text-center mt-1" style={{ color: DIMT }}>latent space (z₁, z₂) · ○ = this image</p>
          </div>
        </div>
        <div className="flex items-center justify-center gap-1.5 mt-5 font-mono2 text-xs" aria-hidden>
          {[64, 32, dims, 32, 64].map((w, i) => (
            <span key={i} className="flex items-center gap-1.5">
              <span className="rounded-md px-2 py-2 text-center viz-move"
                style={{ background: i === 2 ? YELLOW : "rgba(255,255,255,0.1)", color: i === 2 ? "#101826" : "#eef0f3", minWidth: 44, fontWeight: i === 2 ? 700 : 400 }}>
                {w}{i === 2 ? " z" : ""}
              </span>
              {i < 4 && <span style={{ color: DIMT }}>→</span>}
            </span>
          ))}
        </div>
        <p className="text-center font-mono2 text-xs mt-1.5" style={{ color: DIMT }}>encoder → bottleneck → decoder (linear AE shown = PCA projection)</p>
        <Readout items={[
          ["bottleneck", `${dims} dims (64→${dims}, ${(64 / dims).toFixed(1)}× compression)`],
          ["variance kept", `${(keptVar * 100).toFixed(1)}%`],
          ["recon MSE vs clean", mse(recon, sample.x).toFixed(4)],
          ["noisy MSE vs clean", mse(noisy, sample.x).toFixed(4)],
        ]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Bottleneck size (dims)" value={dims} min={1} max={16} step={1} onChange={setDims} />
        <Slider label="Input noise" value={noise} min={0} max={1} step={0.05} onChange={setNoise} format={(v) => v.toFixed(2)} />
        <div className="flex flex-wrap gap-2 mt-2">
          {[0, 1, 2].map((c) => (
            <Btn key={c} pressed={cls === c} primary={cls === c} onClick={() => setCls(c)}>Pattern class {c + 1}</Btn>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ---------- 4. Metric learning & triplet loss ---------- */
const TRIP_INIT: { p: [number, number]; cls: number }[] = Array.from({ length: 30 }, (_, i) => {
  const cls = Math.floor(i / 10);
  const centers: [number, number][] = [[-0.5, 0.4], [0.55, 0.5], [0, -0.6]];
  const c = centers[cls] as [number, number];
  return { cls, p: [c[0] + (rnd(i * 19) - 0.5) * 1.7, c[1] + (rnd(i * 23) - 0.5) * 1.7] };
});
function tripletTrajectory(margin: number): { p: [number, number]; cls: number }[][] {
  let pts = TRIP_INIT.map((d) => ({ cls: d.cls, p: [...d.p] as [number, number] }));
  const snaps = [pts.map((d) => ({ cls: d.cls, p: [...d.p] as [number, number] }))];
  for (let step = 1; step <= 300; step++) {
    const grad = pts.map(() => [0, 0] as [number, number]);
    for (let t = 0; t < 40; t++) {
      const ai = Math.floor(rnd(step * 1000 + t * 7) * 30);
      const a = pts[ai] as { p: [number, number]; cls: number };
      const posIdx = pts.map((d, i) => (d.cls === a.cls && i !== ai ? i : -1)).filter((i) => i >= 0);
      const negIdx = pts.map((d, i) => (d.cls !== a.cls ? i : -1)).filter((i) => i >= 0);
      const pi = posIdx[Math.floor(rnd(step * 500 + t * 11) * posIdx.length)] as number;
      const ni = negIdx[Math.floor(rnd(step * 300 + t * 13) * negIdx.length)] as number;
      const p = (pts[pi] as { p: [number, number] }).p, n = (pts[ni] as { p: [number, number] }).p;
      const dap = (a.p[0] - p[0]) ** 2 + (a.p[1] - p[1]) ** 2;
      const dan = (a.p[0] - n[0]) ** 2 + (a.p[1] - n[1]) ** 2;
      if (dap - dan + margin <= 0) continue;
      const ga = grad[ai] as [number, number], gp = grad[pi] as [number, number], gn = grad[ni] as [number, number];
      ga[0] += 2 * (n[0] - p[0]); ga[1] += 2 * (n[1] - p[1]);
      gp[0] += 2 * (p[0] - a.p[0]); gp[1] += 2 * (p[1] - a.p[1]);
      gn[0] += 2 * (a.p[0] - n[0]); gn[1] += 2 * (a.p[1] - n[1]);
    }
    const lr = 0.012;
    pts = pts.map((d, i) => ({
      cls: d.cls,
      p: [clamp(d.p[0] - lr * ((grad[i] as [number, number])[0] / 8) - 0.001 * d.p[0], -2.6, 2.6),
          clamp(d.p[1] - lr * ((grad[i] as [number, number])[1] / 8) - 0.001 * d.p[1], -2.6, 2.6)] as [number, number],
    }));
    if (step % 10 === 0) snaps.push(pts.map((d) => ({ cls: d.cls, p: [...d.p] as [number, number] })));
  }
  return snaps;
}
function TripletViz() {
  const [margin, setMargin] = useState(0.5);
  const [step, setStep] = useState(0);
  const snaps = useMemo(() => tripletTrajectory(margin), [margin]);
  const pts = snaps[Math.min(step / 10, snaps.length - 1)] as { p: [number, number]; cls: number }[];
  const A = pts[0] as { p: [number, number] }, P = pts[3] as { p: [number, number] }, N = pts[12] as { p: [number, number] };
  const dap = Math.hypot(A.p[0] - P.p[0], A.p[1] - P.p[1]);
  const dan = Math.hypot(A.p[0] - N.p[0], A.p[1] - N.p[1]);
  const loss = Math.max(0, dap ** 2 - dan ** 2 + margin);
  const knnAcc = pts.filter((d, i) => {
    const near = pts.map((o, j) => ({ j, dist: Math.hypot(d.p[0] - o.p[0], d.p[1] - o.p[1]) }))
      .filter((o) => o.j !== i).sort((a, b) => a.dist - b.dist)[0];
    return near && (pts[near.j] as { cls: number }).cls === d.cls;
  }).length / pts.length;
  const W = 480, H = 330, px = (x: number) => W / 2 + x * 82, py = (y: number) => H / 2 - y * 82;
  const colors = [TEAL, PINK, YELLOW];
  return (
    <div>
      <Stage label={`Triplet embedding training step ${step}, anchor-positive distance ${dap.toFixed(2)}, anchor-negative ${dan.toFixed(2)}, 1-NN accuracy ${(knnAcc * 100).toFixed(0)} percent`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[-2, -1, 0, 1, 2].map((g) => (
            <g key={g}><line x1={px(g)} x2={px(g)} y1={10} y2={H - 10} stroke={GRID} />
              <line x1={10} x2={W - 10} y1={py(g)} y2={py(g)} stroke={GRID} /></g>
          ))}
          <line x1={px(A.p[0])} y1={py(A.p[1])} x2={px(P.p[0])} y2={py(P.p[1])} stroke={GREEN} strokeWidth={3} />
          <line x1={px(A.p[0])} y1={py(A.p[1])} x2={px(N.p[0])} y2={py(N.p[1])} stroke={RED} strokeWidth={3} strokeDasharray="6 4" />
          {pts.map((d, i) => (
            <circle key={i} cx={px(d.p[0])} cy={py(d.p[1])} r={i === 0 || i === 3 || i === 12 ? 10 : 7}
              fill={colors[d.cls]} stroke={i === 0 ? "#fff" : "#101826"} strokeWidth={i === 0 ? 3 : 2} className="viz-ball" />
          ))}
          <text x={px(A.p[0]) + 13} y={py(A.p[1]) - 8} fill="#fff" fontSize={13} fontWeight={700}>anchor</text>
          <text x={px(P.p[0]) + 13} y={py(P.p[1]) - 8} fill={GREEN} fontSize={13}>positive (same class)</text>
          <text x={px(N.p[0]) + 13} y={py(N.p[1]) - 8} fill={RED} fontSize={13}>negative</text>
        </svg>
        <Readout items={[
          ["step", String(step)], ["d(anchor, +)", dap.toFixed(2)], ["d(anchor, −)", dan.toFixed(2)],
          ["triplet loss", loss.toFixed(3)], ["1-NN accuracy", `${(knnAcc * 100).toFixed(0)}%`],
        ]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>
          Loss = max(0, d(a,p)² − d(a,n)² + margin). It is zero only when the negative is farther than the
          positive by at least the margin — drag training steps and watch three overlapping clouds separate.
        </p>
      </Stage>
      <div className="mt-2">
        <Slider label="Training steps" value={step} min={0} max={300} step={10} onChange={setStep} />
        <Slider label="Margin" value={margin} min={0} max={2} step={0.1} onChange={(v) => { setMargin(v); }} format={(v) => v.toFixed(1)} />
        <div className="flex flex-wrap gap-2 mt-2">
          <Btn primary onClick={() => setStep(300)}>▶ Train to step 300</Btn>
          <Btn onClick={() => setStep(0)}>Reset embeddings</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 5. CRFs & sequence labeling ---------- */
const CRF_TOKENS = ["Priya", "Sharma", "joined", "Google", "in", "Bengaluru"];
const CRF_TAGS = ["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "B-LOC"];
const CRF_GOLD = [0, 1, 2, 3, 2, 5];
// emissions[token][tag]
const CRF_EMIT: number[][] = [
  [2.6, 0.2, 0.1, 0.3, -0.5, 0.4],
  [2.1, 2.0, 0.2, 0.1, -0.4, 0.3],
  [0.0, -0.6, 2.8, 0.1, -0.5, 0.0],
  [0.2, -0.5, 0.4, 2.0, 2.2, 0.6],
  [0.0, -0.7, 2.9, 0.0, -0.6, 0.2],
  [0.3, -0.4, 0.5, 0.4, -0.3, 2.7],
];
function crfTrans(from: number, to: number): number {
  const f = CRF_TAGS[from] as string, t = CRF_TAGS[to] as string;
  if (t.startsWith("I-")) return f === `B-${t.slice(2)}` || f === t ? 1.6 : -3.5;
  if (f.startsWith("B-") && t === f) return -2.0;
  if (t === "O") return 0.5;
  if (f === "O") return 0.5;
  return 0.1;
}
const crfStart = (tag: number) => ((CRF_TAGS[tag] as string).startsWith("I-") ? -3.5 : 0.3);
function crfViterbi(): { path: number[]; score: number; dp: number[][] } {
  const T = CRF_TOKENS.length, K = CRF_TAGS.length;
  const dp: number[][] = [CRF_TAGS.map((_, k) => crfStart(k) + ((CRF_EMIT[0] as number[])[k] ?? 0))];
  const back: number[][] = [Array(K).fill(-1)];
  for (let t = 1; t < T; t++) {
    const row: number[] = [], brow: number[] = [];
    for (let k = 0; k < K; k++) {
      let best = -Infinity, arg = 0;
      for (let j = 0; j < K; j++) {
        const v = ((dp[t - 1] as number[])[j] ?? 0) + crfTrans(j, k);
        if (v > best) { best = v; arg = j; }
      }
      row.push(best + ((CRF_EMIT[t] as number[])[k] ?? 0)); brow.push(arg);
    }
    dp.push(row); back.push(brow);
  }
  let last = 0;
  (dp[T - 1] as number[]).forEach((v, k) => { if (v > ((dp[T - 1] as number[])[last] ?? 0)) last = k; });
  const path = [last];
  for (let t = T - 1; t > 0; t--) path.unshift((back[t] as number[])[path[0] as number] ?? 0);
  return { path, score: (dp[T - 1] as number[])[last] ?? 0, dp };
}
function crfPathScore(path: number[]): number {
  return path.reduce((s, tag, t) =>
    s + ((CRF_EMIT[t] as number[])[tag] ?? 0) + (t === 0 ? crfStart(tag) : crfTrans(path[t - 1] as number, tag)), 0);
}
function CrfViz() {
  const [mode, setMode] = useState<"indep" | "viterbi">("viterbi");
  const [upto, setUpto] = useState(6);
  const vit = useMemo(crfViterbi, []);
  const indep = CRF_EMIT.map((row) => row.indexOf(Math.max(...row)));
  const shown = mode === "viterbi" ? vit.path : indep;
  const tagColor = (tag: string) => tag.endsWith("PER") ? TEAL : tag.endsWith("ORG") ? PINK : tag.endsWith("LOC") ? YELLOW : DIMT;
  return (
    <div>
      <Stage label={`NER tagging with ${mode === "viterbi" ? "CRF Viterbi decoding" : "independent per-token classification"}`}>
        <div className="flex flex-wrap gap-2">
          {CRF_TOKENS.map((tok, t) => {
            const tag = CRF_TAGS[shown[t] as number] as string;
            const revealed = t < upto;
            const correct = shown[t] === CRF_GOLD[t];
            return (
              <div key={tok} className="rounded-2xl border px-3 py-2.5 text-center viz-move"
                style={{ borderColor: revealed ? tagColor(tag) : "rgba(255,255,255,0.15)", opacity: revealed ? 1 : 0.35, minWidth: 86 }}>
                <div className="font-medium">{tok}</div>
                <div className="font-mono2 text-sm font-bold" style={{ color: tagColor(tag) }}>
                  {revealed ? tag : "···"} {revealed ? (correct ? "✓" : "✗") : ""}
                </div>
                <div className="font-mono2 text-[11px]" style={{ color: DIMT }}>
                  emit {((CRF_EMIT[t] as number[])[shown[t] as number] ?? 0).toFixed(1)}
                  {t > 0 && revealed ? ` · trans ${crfTrans(shown[t - 1] as number, shown[t] as number).toFixed(1)}` : ""}
                </div>
              </div>
            );
          })}
        </div>
        <div className="mt-5 overflow-x-auto">
          <table className="font-mono2 text-xs sm:text-sm border-collapse">
            <thead><tr><th className="text-left pr-3 py-1" style={{ color: DIMT }}>Viterbi δ(tag)</th>
              {CRF_TOKENS.map((tok) => <th key={tok} className="px-2 py-1 font-medium">{tok}</th>)}</tr></thead>
            <tbody>
              {CRF_TAGS.map((tag, k) => (
                <tr key={tag}>
                  <td className="pr-3 py-1 font-bold" style={{ color: tagColor(tag) }}>{tag}</td>
                  {CRF_TOKENS.map((_, t) => (
                    <td key={t} className="px-2 py-1 text-center rounded"
                      style={{
                        opacity: t < upto ? 1 : 0.3,
                        background: mode === "viterbi" && vit.path[t] === k && t < upto ? "rgba(242,193,78,0.25)" : "transparent",
                        color: mode === "viterbi" && vit.path[t] === k ? YELLOW : "#eef0f3",
                        fontWeight: mode === "viterbi" && vit.path[t] === k ? 700 : 400,
                      }}>
                      {((vit.dp[t] as number[])[k] ?? 0).toFixed(1)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Readout items={[
          ["decoder", mode === "viterbi" ? "CRF + Viterbi (global best path)" : "independent argmax per token"],
          ["path score", crfPathScore(shown).toFixed(1)],
          ["gold tags", `${shown.filter((t, i) => t === CRF_GOLD[i]).length}/6`],
        ]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>
          {mode === "indep"
            ? "Independent classifiers pick Sharma→B-PER (a second person starting mid-name!) and Google→I-ORG (inside an organization that never began). Locally best, globally impossible."
            : "Transition scores reward B-PER→I-PER (+1.6) and punish O→I-ORG (−3.5), so Viterbi's globally best path is the valid one — even though two emissions alone preferred the wrong tag."}
        </p>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={mode === "indep"} primary={mode === "indep"} onClick={() => setMode("indep")}>Independent classifiers</Btn>
        <Btn pressed={mode === "viterbi"} primary={mode === "viterbi"} onClick={() => setMode("viterbi")}>CRF + Viterbi</Btn>
      </div>
      <Slider label="Reveal tokens (DP step)" value={upto} min={1} max={6} step={1} onChange={setUpto} />
    </div>
  );
}

/* ---------- 6. Self-supervised vision: SimCLR & DINO ---------- */
const SSL_INIT: { p: [number, number]; cls: number; img: number }[] = Array.from({ length: 16 }, (_, i) => {
  const img = Math.floor(i / 2), cls = Math.floor(img / 2);
  const ang = rnd(img * 37) * Math.PI * 2 + (i % 2 === 0 ? -0.55 : 0.55);
  return { cls, img, p: [Math.cos(ang) * 1.5 + (rnd(i * 7) - 0.5) * 0.4, Math.sin(ang) * 1.5 + (rnd(i * 11) - 0.5) * 0.4] };
});
function sslTrajectory(mode: "simclr" | "dino", tau: number): { p: [number, number]; cls: number; img: number }[][] {
  let pts = SSL_INIT.map((d) => ({ ...d, p: [...d.p] as [number, number] }));
  const snaps = [pts.map((d) => ({ ...d, p: [...d.p] as [number, number] }))];
  const proto: [number, number][] = [[-1.5, 1.1], [1.5, 1.1], [-1.5, -1.1], [1.5, -1.1]];
  for (let step = 1; step <= 120; step++) {
    const next = pts.map((d, i) => {
      const pos = pts[i % 2 === 0 ? i + 1 : i - 1] as { p: [number, number] };
      let gx = 0, gy = 0;
      if (mode === "simclr") {
        gx += (pos.p[0] - d.p[0]) * 0.9; gy += (pos.p[1] - d.p[1]) * 0.9;
        const sims = pts.map((o, j) => (j === i || o.img === d.img ? -Infinity :
          (d.p[0] * o.p[0] + d.p[1] * o.p[1]) / 2.25 / tau));
        const mx = Math.max(...sims.filter((s) => s > -Infinity));
        const exps = sims.map((s) => (s === -Infinity ? 0 : Math.exp(s - mx)));
        const sum = exps.reduce((s, v) => s + v, 0) || 1;
        pts.forEach((o, j) => {
          const w = (exps[j] ?? 0) / sum;
          gx -= w * (o.p[0] - d.p[0]) * 1.15; gy -= w * (o.p[1] - d.p[1]) * 1.15;
        });
      } else {
        const pr = proto[d.cls] as [number, number];
        gx += (pr[0] - d.p[0]) * 0.85 + (pos.p[0] - d.p[0]) * 0.35;
        gy += (pr[1] - d.p[1]) * 0.85 + (pos.p[1] - d.p[1]) * 0.35;
      }
      const lr = 0.045;
      return { ...d, p: [clamp(d.p[0] + lr * gx, -2.4, 2.4), clamp(d.p[1] + lr * gy, -2.4, 2.4)] as [number, number] };
    });
    pts = next;
    if (step % 6 === 0) snaps.push(pts.map((d) => ({ ...d, p: [...d.p] as [number, number] })));
  }
  return snaps;
}
function SslViz() {
  const [mode, setMode] = useState<"simclr" | "dino">("simclr");
  const [tau, setTau] = useState(0.2);
  const [step, setStep] = useState(0);
  const snaps = useMemo(() => sslTrajectory(mode, tau), [mode, tau]);
  const pts = snaps[Math.min(Math.floor(step / 6), snaps.length - 1)] as typeof SSL_INIT;
  const align = pts.reduce((s, d, i) => {
    const pos = pts[i % 2 === 0 ? i + 1 : i - 1] as { p: [number, number] };
    return s + Math.hypot(d.p[0] - pos.p[0], d.p[1] - pos.p[1]);
  }, 0) / pts.length;
  let pairSum = 0, pairN = 0;
  pts.forEach((a, i) => pts.forEach((b, j) => {
    if (j > i && a.img !== b.img) { pairSum += Math.hypot(a.p[0] - b.p[0], a.p[1] - b.p[1]); pairN++; }
  }));
  const uniformity = pairSum / pairN;
  const W = 480, H = 320, px = (x: number) => W / 2 + x * 88, py = (y: number) => H / 2 - y * 88;
  const colors = [TEAL, PINK, YELLOW, SKY];
  const clsNames = ["cat", "dog", "car", "bird"];
  return (
    <div>
      <Stage label={`${mode === "simclr" ? "SimCLR contrastive" : "DINO self-distillation"} embedding step ${step}, alignment ${align.toFixed(2)}, spread ${uniformity.toFixed(2)}`}>
        <div className="flex flex-wrap items-center gap-3 mb-3">
          <span className="font-mono2 text-xs" style={{ color: DIMT }}>one image → two augmented views:</span>
          {["crop+flip", "color jitter", "blur+ crop"].map((a, i) => (
            <span key={a} className="flex items-center gap-2">
              <span aria-hidden className="inline-block w-9 h-9 rounded-lg border border-white/25"
                style={{ background: `linear-gradient(${45 + i * 70}deg, ${colors[i]}, ${colors[(i + 1) % 4]})`, transform: i === 1 ? "scaleX(-1)" : undefined, filter: i === 2 ? "blur(1px) saturate(1.8)" : undefined }} />
              <span className="font-mono2 text-xs">{a}</span>
            </span>
          ))}
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[-2, -1, 0, 1, 2].map((g) => (
            <g key={g}><line x1={px(g)} x2={px(g)} y1={8} y2={H - 8} stroke={GRID} />
              <line x1={8} x2={W - 8} y1={py(g)} y2={py(g)} stroke={GRID} /></g>
          ))}
          {pts.filter((_, i) => i % 2 === 0).map((d, k) => {
            const pos = pts[k * 2 + 1] as { p: [number, number] };
            return <line key={k} x1={px(d.p[0])} y1={py(d.p[1])} x2={px(pos.p[0])} y2={py(pos.p[1])}
              stroke={colors[d.cls]} strokeWidth={2} strokeDasharray="4 3" opacity={0.75} />;
          })}
          {pts.map((d, i) => (
            <circle key={i} cx={px(d.p[0])} cy={py(d.p[1])} r={8} fill={colors[d.cls]}
              stroke="#101826" strokeWidth={2} className="viz-ball" />
          ))}
        </svg>
        <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono2 text-xs">
          {clsNames.map((n, i) => <span key={n}><span style={{ color: colors[i] }}>●</span> {n} (2 images × 2 views)</span>)}
        </div>
        <Readout items={[
          ["method", mode === "simclr" ? `SimCLR · τ=${tau.toFixed(2)}` : "DINO · teacher prototypes"],
          ["alignment ↓", align.toFixed(2)], ["spread (uniformity) ↑", uniformity.toFixed(2)],
        ]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>
          {mode === "simclr"
            ? "No labels: the two views of one image are the only 'positive pair'. NT-Xent pulls them together and pushes every other image away — semantics emerge because augmentations preserve meaning."
            : "DINO has no negative pairs: a student matches a teacher's sharpened, centered prototype distribution for another crop. Centering + sharpening are the two tricks that stop everything collapsing to one point."}
        </p>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={mode === "simclr"} primary={mode === "simclr"} onClick={() => setMode("simclr")}>SimCLR (contrastive)</Btn>
        <Btn pressed={mode === "dino"} primary={mode === "dino"} onClick={() => setMode("dino")}>DINO (self-distillation)</Btn>
      </div>
      <div className="mt-1">
        <Slider label="Training steps" value={step} min={0} max={120} step={6} onChange={setStep} />
        <Slider label="Temperature τ (SimCLR)" value={tau} min={0.05} max={0.6} step={0.05} onChange={setTau} format={(v) => v.toFixed(2)} />
        <div className="flex flex-wrap gap-2 mt-2">
          <Btn primary onClick={() => setStep(120)}>▶ Train to step 120</Btn>
          <Btn onClick={() => setStep(0)}>Reset embeddings</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 7. Masked autoencoders (MAE) ---------- */
function maeScene(x: number, y: number): [number, number, number] {
  // x,y in 0..7 patch grid: sky, sun, house, roof, tree, ground
  if (y >= 6) return [52, 140, 74];
  const sunD = Math.hypot(x - 6.3, y - 0.8);
  if (sunD < 1.05) return [250, 205, 70];
  if (x >= 2 && x <= 4 && y >= 3 && y <= 5) {
    if (x === 3 && y === 5) return [110, 72, 40];
    if (y === 3 && x !== 3) return [235, 220, 195];
    return [240, 228, 205];
  }
  if (y === 2 && x >= 2 && x <= 4) return [196, 74, 58];
  if (x === 0 && y >= 3 && y <= 4) return [38, 120, 66];
  if (x === 1 && y === 4) return [46, 134, 76];
  if (x === 0 && y === 5) return [120, 82, 50];
  const t = y / 7;
  return [Math.round(96 + t * 70), Math.round(165 + t * 40), 225];
}
const MAE_PATCHES: [number, number, number][] = Array.from({ length: 64 }, (_, i) => maeScene(i % 8, Math.floor(i / 8)));
function MaeViz() {
  const [ratio, setRatio] = useState(0.75);
  const [seed, setSeed] = useState(1);
  const masked = MAE_PATCHES.map((_, i) => rnd(seed * 977 + i * 31) < ratio);
  if (masked.every(Boolean)) masked[27] = false;
  if (masked.every((m) => !m)) masked[27] = true;
  const recon = useMemo(() => {
    const vis = MAE_PATCHES.filter((_, i) => !masked[i]);
    const mean: [number, number, number] = [0, 1, 2].map((c) =>
      vis.reduce((s, p) => s + (p[c] ?? 0), 0) / Math.max(vis.length, 1)) as [number, number, number];
    let grid = MAE_PATCHES.map((p, i) => (masked[i] ? [...mean] as [number, number, number] : [...p] as [number, number, number]));
    for (let it = 0; it < 240; it++) {
      grid = grid.map((p, i) => {
        if (!masked[i]) return p;
        const x = i % 8, y = Math.floor(i / 8);
        const nb = [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]
          .filter(([a, b]) => (a as number) >= 0 && (a as number) < 8 && (b as number) >= 0 && (b as number) < 8)
          .map(([a, b]) => grid[(b as number) * 8 + (a as number)] as [number, number, number]);
        return [0, 1, 2].map((c) => nb.reduce((s, q) => s + (q[c] ?? 0), 0) / nb.length) as [number, number, number];
      });
    }
    return grid;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ratio, seed]);
  const maskedIdx = masked.map((m, i) => (m ? i : -1)).filter((i) => i >= 0);
  const err = Math.sqrt(maskedIdx.reduce((s, i) => {
    const a = MAE_PATCHES[i] as [number, number, number], b = recon[i] as [number, number, number];
    return s + ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) / 3;
  }, 0) / Math.max(maskedIdx.length, 1));
  const visible = 64 - maskedIdx.length;
  const grid = (vals: ([number, number, number] | null)[], label: string) => (
    <div>
      <div className="grid grid-cols-8 gap-[2px] w-[136px] sm:w-[168px]" aria-hidden>
        {vals.map((p, i) => (
          <div key={i} className="aspect-square rounded-[3px] grid place-items-center font-mono2 text-[11px]"
            style={{ background: p ? `rgb(${p[0]},${p[1]},${p[2]})` : "rgba(255,255,255,0.14)", color: DIMT }}>
            {p ? "" : "?"}
          </div>
        ))}
      </div>
      <p className="font-mono2 text-xs text-center mt-2" style={{ color: DIMT }}>{label}</p>
    </div>
  );
  return (
    <div>
      <Stage label={`MAE masking ${(ratio * 100).toFixed(0)} percent, ${visible} of 64 patches visible, reconstruction error ${err.toFixed(0)}`}>
        <div className="flex flex-wrap gap-4 sm:gap-6 justify-center items-start">
          {grid(MAE_PATCHES, "original image (8×8 patches)")}
          {grid(MAE_PATCHES.map((p, i) => (masked[i] ? null : p)), `encoder sees only ${visible} patches`)}
          {grid(recon, "decoder reconstructs all 64")}
        </div>
        <Readout items={[
          ["masking ratio", `${(ratio * 100).toFixed(0)}%`],
          ["visible tokens", `${visible}/64`],
          ["encoder compute saved", `≈${(100 - (visible / 64) ** 2 * 100).toFixed(0)}% (attention ~n²)`],
          ["recon error (masked)", err.toFixed(0)],
        ]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>
          MAE masks ~75% of patches — far more than BERT's 15% — because images are spatially redundant.
          The encoder runs only on visible patches (cheap); a light decoder must hallucinate the rest from
          context. Here the fill is simple context diffusion; a trained MAE decoder does it with learned
          object knowledge, which is why its features transfer so well.
        </p>
      </Stage>
      <div className="mt-2">
        <Slider label="Masking ratio" value={ratio} min={0.1} max={0.95} step={0.05} onChange={setRatio} format={(v) => `${(v * 100).toFixed(0)}%`} />
        <div className="flex flex-wrap gap-2 mt-2">
          <Btn primary onClick={() => setSeed(seed + 1)}>🎲 New random mask</Btn>
          <Btn onClick={() => setRatio(0.75)}>MAE default: 75%</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 8. JEPA & latent prediction ---------- */
function JepaViz() {
  const [detail, setDetail] = useState(0.8);
  const [frame, setFrame] = useState(4);
  const [mode, setMode] = useState<"pixel" | "latent">("latent");
  const N = 12;
  const objX = 1 + frame * 1.05, objY = 5.5 + Math.sin(frame * 0.9) * 1.6;
  const target: number[] = [], structure: number[] = [];
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const s = Math.exp(-((x - objX) ** 2 + (y - objY) ** 2) / 2.2);
    structure.push(s);
    target.push(s + (rnd(frame * 1009 + y * N + x) - 0.5) * 2 * detail * 0.85);
  }
  const pixelMse = target.reduce((s, v, i) => s + (v - (structure[i] ?? 0)) ** 2, 0) / target.length;
  const pool = (arr: number[]) => {
    const out: number[] = [];
    for (let by = 0; by < 3; by++) for (let bx = 0; bx < 3; bx++) {
      let s = 0;
      for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) s += arr[(by * 4 + y) * N + bx * 4 + x] ?? 0;
      out.push(s / 16);
    }
    return out;
  };
  const latT = pool(target), latP = pool(structure);
  const latentMse = latT.reduce((s, v, i) => s + (v - (latP[i] ?? 0)) ** 2, 0) / latT.length;
  const cellGrid = (vals: number[], n: number, color: string) => (
    <div className="grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${n}, 1fr)`, width: n === 12 ? 168 : 84 }} aria-hidden>
      {vals.map((v, i) => (
        <div key={i} className="aspect-square rounded-[2px]" style={{ background: color, opacity: 0.08 + clamp(v, 0, 1.2) * 0.8 }} />
      ))}
    </div>
  );
  return (
    <div>
      <Stage label={`JEPA frame ${frame}, pixel prediction MSE ${pixelMse.toFixed(3)}, latent prediction MSE ${latentMse.toFixed(4)}`}>
        <div className="flex flex-wrap gap-5 items-start justify-center">
          <div>
            {cellGrid(target, 12, SKY)}
            <p className="font-mono2 text-xs text-center mt-2" style={{ color: DIMT }}>future frame: object + unpredictable detail (leaves, texture)</p>
          </div>
          <div className="flex flex-col gap-4">
            <div className="rounded-2xl border p-3 viz-move" style={{ borderColor: mode === "pixel" ? PINK : "rgba(255,255,255,0.15)", opacity: mode === "pixel" ? 1 : 0.55 }}>
              <div className="flex items-center gap-3">{cellGrid(structure, 12, PINK)}
                <div className="font-mono2 text-sm">pixel-space<br />prediction<br /><span style={{ color: PINK }}>MSE {pixelMse.toFixed(3)}</span></div>
              </div>
            </div>
            <div className="rounded-2xl border p-3 viz-move" style={{ borderColor: mode === "latent" ? TEAL : "rgba(255,255,255,0.15)", opacity: mode === "latent" ? 1 : 0.55 }}>
              <div className="flex items-center gap-3">{cellGrid(latP.map((v) => v * 3), 3, TEAL)}
                <div className="font-mono2 text-sm">latent-space<br />prediction (JEPA)<br /><span style={{ color: TEAL }}>MSE {latentMse.toFixed(4)}</span></div>
              </div>
            </div>
          </div>
        </div>
        <Readout items={[
          ["frame", String(frame)], ["detail amount", detail.toFixed(2)],
          ["pixel MSE", pixelMse.toFixed(3)], ["latent MSE", latentMse.toFixed(4)],
          ["latent advantage", `${(pixelMse / Math.max(latentMse, 1e-6)).toFixed(0)}× lower error`],
        ]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>
          Both predictors know exactly where the object will be. The pixel predictor is still punished for
          every leaf it cannot foresee, so capacity goes to texture. JEPA predicts the target encoder's
          representation instead — pooling averages the unpredictable detail away, and the loss only rewards
          understanding structure and motion. Raise the detail slider: pixel error explodes, latent barely moves.
        </p>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={mode === "pixel"} primary={mode === "pixel"} onClick={() => setMode("pixel")}>Predict pixels (generative)</Btn>
        <Btn pressed={mode === "latent"} primary={mode === "latent"} onClick={() => setMode("latent")}>Predict latents (JEPA)</Btn>
      </div>
      <div className="mt-1">
        <Slider label="Unpredictable detail" value={detail} min={0} max={1} step={0.05} onChange={setDetail} format={(v) => v.toFixed(2)} />
        <Slider label="Future frame" value={frame} min={0} max={9} step={1} onChange={setFrame} />
      </div>
    </div>
  );
}

/* ---------- 9. AlphaFold & protein structure ---------- */
const AF_SEQ = "MKTAYIAKQRQISFVKSHFSRQDLGW";
const AF_MSA = [
  "MKTAYIAKQRQISFVKSHFSRQDLGW",
  "MKTAYIAKQRQISFVKSHFSRQDLGW",
  "MKTAFIAKQRQISFVKSHFSRQELGW",
  "MKTAYVAKQRQISFVKSYFSRQDLGW",
  "MKTAFIAKQRQVAFVKSHFSRQDLGW",
  "MKTAYIAKQRQISFVKSHFARQDLGW",
  "MKSAFIAKQRQISFVKSHFSRQDLGW",
  "MKTAYIAKQRQISFVKSHFSRQDLGW",
];
const AF_COORDS: [number, number, number][] = AF_SEQ.split("").map((_, i) => {
  if (i < 10) { const a = i * 1.75; return [Math.cos(a) * 1.1, i * 0.52 - 2.6, Math.sin(a) * 1.1]; }
  if (i < 15) { const t = (i - 9) / 6; return [1.1 + Math.sin(t * Math.PI) * 1.7, 2.1 - t * 1.4, Math.cos(t * Math.PI) * 1.2]; }
  const j = i - 15; return [2.6 - j * 0.34, 0.6 - j * 0.42, -1.2 + (j % 2) * 0.55];
});
const AF_PLDDT = AF_SEQ.split("").map((_, i) =>
  Math.round(clamp(94 - (i >= 10 && i < 15 ? 26 : 0) - (i > 22 ? 14 : 0) + (rnd(i * 7) - 0.5) * 8, 48, 98)));
const AF_STEPS = [
  { title: "1 · Sequence", body: "Input is just a string of amino acids. The 3D fold is determined by this sequence (Anfinsen's dogma) — AlphaFold's job is to compute it without a wet lab." },
  { title: "2 · MSA + templates", body: "Search sequence databases for evolutionary relatives and align them (MSA). Columns that mutate together (coevolution) hint at residues touching in 3D — if position 5 changes, position 19 compensates." },
  { title: "3 · Evoformer", body: "48 transformer-like blocks refine two representations together: the MSA (rows = sequences) and a pair representation (i,j = relationship between residues i and j), exchanging information via triangle attention/multiplication until the pair map looks like a contact map." },
  { title: "4 · Structure module", body: "Residues start as frames at the origin and are moved by Invariant Point Attention (IPA) — attention in actual 3D space, rotation/translation invariant — then refined by a physics-inspired violation loss (bond lengths, clashes)." },
  { title: "5 · Confidence (pLDDT)", body: "Every residue gets a predicted lDDT confidence 0–100. >90 very high, 70–90 confident backbone, 50–70 low, <50 often intrinsically disordered. Never trust a low-pLDDT region's coordinates." },
];
function AlphaFoldViz() {
  const [step, setStep] = useState(0);
  const [rot, setRot] = useState(30);
  const s = AF_STEPS[step] as { title: string; body: string };
  const plddtColor = (v: number) => v > 90 ? "#2456c8" : v > 70 ? SKY : v > 50 ? YELLOW : ORANGE;
  const rad = (rot * Math.PI) / 180;
  const proj = AF_COORDS.map(([x, y, z]) => {
    const xr = x * Math.cos(rad) + z * Math.sin(rad);
    const zr = -x * Math.sin(rad) + z * Math.cos(rad);
    return { x: 190 + xr * 42, y: 150 + y * 42, z: zr };
  });
  const contact = (i: number, j: number) => {
    const a = AF_COORDS[i] as [number, number, number], b = AF_COORDS[j] as [number, number, number];
    const d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    return clamp(1.6 - d / 3.2, 0, 1);
  };
  return (
    <div>
      <Stage label={`AlphaFold pipeline step ${step + 1}: ${s.title}`}>
        <div className="flex flex-wrap gap-1.5 mb-4">
          {AF_STEPS.map((st, i) => (
            <button key={st.title} type="button" onClick={() => setStep(i)} aria-pressed={i === step}
              className="px-2.5 py-1.5 rounded-full font-mono2 text-xs min-h-[40px]"
              style={{
                background: i === step ? YELLOW : i < step ? "rgba(45,212,191,0.25)" : "rgba(255,255,255,0.07)",
                color: i === step ? "#101826" : "#eef0f3",
                border: "1px solid rgba(255,255,255,0.2)", fontWeight: i === step ? 700 : 400,
              }}>{st.title}</button>
          ))}
        </div>
        {step === 0 && (
          <div className="flex flex-wrap gap-1">
            {AF_SEQ.split("").map((aa, i) => (
              <span key={i} className="token-chip font-mono2 text-sm w-8 h-10 grid place-items-center rounded-lg border"
                style={{ animationDelay: `${i * 0.05}s`, borderColor: plddtColor(AF_PLDDT[i] as number), color: plddtColor(AF_PLDDT[i] as number) }}>{aa}</span>
            ))}
          </div>
        )}
        {step === 1 && (
          <div className="font-mono2 text-[13px] sm:text-sm leading-relaxed overflow-x-auto">
            {AF_MSA.map((row, r) => (
              <div key={r} className="whitespace-nowrap">
                <span style={{ color: DIMT }}>seq{r + 1} </span>
                {row.split("").map((aa, i) => (
                  <span key={i} style={{
                    color: aa !== AF_SEQ[i] ? PINK : (i === 4 || i === 18) ? YELLOW : "#eef0f3",
                    fontWeight: i === 4 || i === 18 ? 700 : 400,
                  }}>{aa}</span>
                ))}
              </div>
            ))}
            <p className="text-xs mt-2" style={{ color: DIMT }}>pink = mutations · yellow columns 5 &amp; 19 covary → likely in contact in 3D</p>
          </div>
        )}
        {step === 2 && (
          <div className="flex flex-wrap gap-5 items-start">
            <div>
              <div className="grid gap-[1px]" style={{ gridTemplateColumns: "repeat(26, 1fr)", width: 260 }} aria-hidden>
                {AF_SEQ.split("").map((_, i) => AF_SEQ.split("").map((_, j) => (
                  <div key={`${i}-${j}`} className="aspect-square" style={{ background: INDIGO, opacity: 0.05 + contact(i, j) * 0.95 }} />
                )))}
              </div>
              <p className="font-mono2 text-xs mt-2" style={{ color: DIMT }}>pair representation → contact map (bright = close in 3D)</p>
            </div>
            <div className="font-mono2 text-sm space-y-2">
              <p>MSA repr: <span style={{ color: TEAL }}>8 × 26 × 256</span></p>
              <p>Pair repr: <span style={{ color: INDIGO }}>26 × 26 × 128</span></p>
              <p>Evoformer blocks: <span style={{ color: YELLOW }}>48</span></p>
              <p>Triangle update: <span style={{ color: PINK }}>i→j via every k</span></p>
            </div>
          </div>
        )}
        {step >= 3 && (
          <div className="flex flex-col sm:flex-row gap-4 items-start">
            <svg viewBox="0 0 380 300" className="w-full sm:w-[58%] h-auto shrink-0" aria-hidden>
              {proj.slice(1).map((p, i) => {
                const q = proj[i] as { x: number; y: number };
                return <line key={i} x1={q.x} y1={q.y} x2={p.x} y2={p.y} stroke={plddtColor(AF_PLDDT[i + 1] as number)} strokeWidth={5} strokeLinecap="round" opacity={0.9} />;
              })}
              {proj.map((p, i) => (
                <circle key={i} cx={p.x} cy={p.y} r={6 + clamp(p.z, -2, 2)} fill={plddtColor(AF_PLDDT[i] as number)} stroke="#101826" strokeWidth={1.5} />
              ))}
              <text x={14} y={26} fill={DIMT} fontSize={12}>α-helix → loop → β-strand · drag rotate</text>
            </svg>
            <div className="flex-1 min-w-0 w-full">
              <p className="font-mono2 text-xs uppercase tracking-[0.14em]" style={{ color: DIMT }}>pLDDT per residue</p>
              <div className="flex items-end gap-[2px] h-[110px] mt-2" aria-hidden>
                {AF_PLDDT.map((v, i) => (
                  <div key={i} className="flex-1 rounded-t viz-move" style={{ height: `${v}%`, background: plddtColor(v) }} />
                ))}
              </div>
              <div className="flex justify-between font-mono2 text-[11px] mt-1" style={{ color: DIMT }}>
                <span>residue 1</span><span>loop dips ≈68</span><span>26</span>
              </div>
              <p className="font-mono2 text-sm mt-3">mean pLDDT <span style={{ color: YELLOW }}>{(AF_PLDDT.reduce((a, b) => a + b, 0) / AF_PLDDT.length).toFixed(0)}</span></p>
            </div>
          </div>
        )}
        <p className="text-base leading-relaxed mt-4">{s.body}</p>
        <Readout items={[["step", `${step + 1}/5`], ["residues", "26"], ["MSA depth", "8 sequences (real: thousands)"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn disabled={step === 0} onClick={() => setStep(step - 1)}>← Previous step</Btn>
        <Btn primary disabled={step === 4} onClick={() => setStep(step + 1)}>Next step →</Btn>
      </div>
      <Slider label="Rotate structure (°)" value={rot} min={0} max={360} step={5} onChange={(v) => { setRot(v); if (step < 3) setStep(3); }} format={(v) => `${v}°`} />
    </div>
  );
}

/* ---------- 10. NeRF & 3D Gaussian Splatting ---------- */
const SPLAT_SCENE: { c: [number, number, number]; r: number; col: [number, number, number] }[] = [
  { c: [0, 0.1, 0], r: 0.85, col: [45, 212, 191] },
  { c: [-1.35, -0.55, 0.5], r: 0.55, col: [244, 114, 182] },
  { c: [1.3, -0.6, -0.3], r: 0.62, col: [242, 193, 78] },
  { c: [0.75, 0.95, 0.65], r: 0.42, col: [167, 155, 255] },
  { c: [-0.85, 0.85, -0.7], r: 0.48, col: [125, 211, 252] },
];
function renderScene(angleDeg: number): { nerf: [number, number, number][]; splat: [number, number, number][] } {
  const W = 36, H = 24, a = (angleDeg * Math.PI) / 180;
  const cam: [number, number, number] = [Math.sin(a) * 5.2, 1.1, Math.cos(a) * 5.2];
  const fwd: [number, number, number] = [-cam[0], -cam[1] + 0.1, -cam[2]];
  const fl = Math.hypot(...fwd); const f: [number, number, number] = [fwd[0] / fl, fwd[1] / fl, fwd[2] / fl];
  const right: [number, number, number] = [f[2], 0, -f[0]];
  const rl = Math.hypot(...right) || 1; right[0] /= rl; right[2] /= rl;
  const up: [number, number, number] = [
    right[1] * f[2] - right[2] * f[1], right[2] * f[0] - right[0] * f[2], right[0] * f[1] - right[1] * f[0]];
  const nerf: [number, number, number][] = [], splat: [number, number, number][] = [];
  const bg = (v: number): [number, number, number] => [16 + v * 14, 24 + v * 18, 38 + v * 26];
  for (let pyi = 0; pyi < H; pyi++) for (let pxi = 0; pxi < W; pxi++) {
    const u = (pxi / (W - 1) - 0.5) * 1.12, v = (0.5 - pyi / (H - 1)) * 0.75;
    const dir: [number, number, number] = [
      f[0] + right[0] * u + up[0] * v, f[1] + right[1] * u + up[1] * v, f[2] + right[2] * u + up[2] * v];
    const dl = Math.hypot(...dir); dir[0] /= dl; dir[1] /= dl; dir[2] /= dl;
    // NeRF: march samples, volume-render alpha compositing
    let T = 1; const col: [number, number, number] = [0, 0, 0];
    const SAMPLES = 56, dt = 0.14;
    for (let sIdx = 0; sIdx < SAMPLES && T > 0.01; sIdx++) {
      const t = 1.6 + sIdx * dt;
      const p: [number, number, number] = [cam[0] + dir[0] * t, cam[1] + dir[1] * t, cam[2] + dir[2] * t];
      for (const s of SPLAT_SCENE) {
        const d = Math.hypot(p[0] - s.c[0], p[1] - s.c[1], p[2] - s.c[2]);
        if (d < s.r) {
          const sigma = 9 * (1 - d / s.r) + 2;
          const alpha = 1 - Math.exp(-sigma * dt);
          const shade = 0.55 + 0.45 * clamp((p[1] - s.c[1]) / s.r, -1, 1);
          for (let c = 0; c < 3; c++) col[c] = (col[c] as number) + T * alpha * (s.col[c] as number) * shade;
          T *= 1 - alpha;
        }
      }
    }
    const b = bg(pyi / H);
    nerf.push([col[0] + T * b[0], col[1] + T * b[1], col[2] + T * b[2]]);
    // 3DGS: project gaussians, splat far-to-near
    const projected = SPLAT_SCENE.map((s) => {
      const rel: [number, number, number] = [s.c[0] - cam[0], s.c[1] - cam[1], s.c[2] - cam[2]];
      const depth = rel[0] * f[0] + rel[1] * f[1] + rel[2] * f[2];
      const x = (rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2]) / depth;
      const y = (rel[0] * up[0] + rel[1] * up[1] + rel[2] * up[2]) / depth;
      return { s, depth, x, y, sigma: (s.r / depth) * 0.62 };
    }).sort((p1, p2) => p2.depth - p1.depth);
    const scol: [number, number, number] = [...b] as [number, number, number];
    for (const pr of projected) {
      const d2 = (u - pr.x) ** 2 + (v - pr.y) ** 2;
      const alpha = 0.92 * Math.exp(-d2 / (2 * pr.sigma ** 2));
      for (let c = 0; c < 3; c++) scol[c] = alpha * (pr.s.col[c] as number) * 0.92 + (1 - alpha) * (scol[c] as number);
    }
    splat.push(scol);
  }
  return { nerf, splat };
}
function NerfViz() {
  const [angle, setAngle] = useState(25);
  const [mode, setMode] = useState<"nerf" | "splat">("splat");
  const { nerf, splat } = useMemo(() => renderScene(angle), [angle]);
  const img = mode === "nerf" ? nerf : splat;
  const diff = Math.sqrt(nerf.reduce((s, p, i) => {
    const q = splat[i] as [number, number, number];
    return s + ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2) / 3;
  }, 0) / nerf.length);
  const a = (angle * Math.PI) / 180;
  return (
    <div>
      <Stage label={`${mode === "nerf" ? "NeRF volume rendering" : "3D Gaussian splatting"} from orbit angle ${angle} degrees`}>
        <div className="flex flex-col sm:flex-row gap-5 items-start">
          <div className="flex-1 w-full min-w-0">
            <div className="grid gap-0 rounded-2xl overflow-hidden" style={{ gridTemplateColumns: "repeat(36, 1fr)" }} aria-hidden>
              {img.map((p, i) => (
                <div key={i} className="aspect-square" style={{ background: `rgb(${clamp(Math.round(p[0]), 0, 255)},${clamp(Math.round(p[1]), 0, 255)},${clamp(Math.round(p[2]), 0, 255)})` }} />
              ))}
            </div>
            <p className="font-mono2 text-xs text-center mt-2" style={{ color: DIMT }}>
              rendered novel view · {mode === "nerf" ? "56 samples marched per ray" : "5 gaussians splatted, depth-sorted"}
            </p>
          </div>
          <div className="shrink-0 mx-auto">
            <svg viewBox="0 0 190 190" className="w-[170px] h-auto" aria-hidden>
              <circle cx={95} cy={95} r={72} fill="none" stroke={GRID} strokeDasharray="4 4" />
              {SPLAT_SCENE.map((s, i) => (
                <circle key={i} cx={95 + s.c[0] * 30} cy={95 - s.c[2] * 30} r={s.r * 22}
                  fill={`rgb(${s.col[0]},${s.col[1]},${s.col[2]})`} opacity={0.85} />
              ))}
              <line x1={95 + Math.sin(a) * 72} y1={95 - Math.cos(a) * 72} x2={95} y2={95} stroke={YELLOW} strokeDasharray="4 3" />
              <circle cx={95 + Math.sin(a) * 72} cy={95 - Math.cos(a) * 72} r={8} fill={YELLOW} stroke="#101826" strokeWidth={2} />
              <text x={95 + Math.sin(a) * 72} y={95 - Math.cos(a) * 72 - 13} fill={YELLOW} fontSize={11} textAnchor="middle">camera</text>
            </svg>
            <p className="font-mono2 text-xs text-center" style={{ color: DIMT }}>top-down: orbit the camera</p>
          </div>
        </div>
        <Readout items={[
          ["renderer", mode === "nerf" ? "NeRF (implicit MLP field)" : "3DGS (explicit gaussians)"],
          ["orbit angle", `${angle}°`],
          ["work per pixel", mode === "nerf" ? "56 MLP evals" : "5 splats"],
          ["NeRF↔3DGS pixel diff", diff.toFixed(1)],
        ]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>
          Same scene, same camera, two representations. NeRF stores the scene inside an MLP and must query it
          dozens of times along every ray (volume rendering: color = Σ Tᵢαᵢcᵢ). 3DGS stores millions of
          explicit 3D gaussians and rasterizes them like a game engine — similar images, ~100× faster rendering.
          Orbit and toggle: parallax is real in both.
        </p>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={mode === "nerf"} primary={mode === "nerf"} onClick={() => setMode("nerf")}>NeRF volume rendering</Btn>
        <Btn pressed={mode === "splat"} primary={mode === "splat"} onClick={() => setMode("splat")}>3D Gaussian Splatting</Btn>
      </div>
      <Slider label="Camera orbit angle" value={angle} min={-80} max={80} step={5} onChange={setAngle} format={(v) => `${v}°`} />
    </div>
  );
}

export const VIZ14: Record<string, () => React.ReactElement> = {
  "ml-polynomial-regression": PolyViz,
  "ml-perceptron": XorViz,
  "ml-autoencoders-bottleneck": AutoencoderViz,
  "ml-metric-learning-triplet-loss": TripletViz,
  "ml-conditional-random-fields-crf-sequence-labeling": CrfViz,
  "ai-self-supervised-vision-simclr-dino": SslViz,
  "ai-masked-autoencoders-mae": MaeViz,
  "ai-jepa-latent-prediction": JepaViz,
  "ai-alphafold-protein-structure-prediction": AlphaFoldViz,
  "ai-nerf-3d-gaussian-splatting": NerfViz,
};
