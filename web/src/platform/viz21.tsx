"use client";

// Batch 21 interactive visualizations. Real computation throughout:
// ICA unmixing correlations, NMF multiplicative updates, factor-analysis
// covariance reconstruction vs PCA, LDA Fisher criterion, kernel ridge
// solve + SVR epsilon tube, MC-dropout posterior sampling, deep-ensemble
// disagreement, BNN variational KL/ELBO, evidential Dirichlet opinions,
// selective-prediction risk-coverage.
import { useMemo, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";
const GREEN = "#34d399"; const SKY = "#7dd3fc"; const ORANGE = "#fb923c";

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
function Btn({ children, onClick, primary, pressed }: { children: React.ReactNode; onClick: () => void; primary?: boolean; pressed?: boolean }) {
  return (
    <button type="button" onClick={onClick} aria-pressed={pressed}
      className={`px-4 py-2 rounded-full font-medium min-h-[40px] ${primary ? "bg-[var(--accent)] text-[var(--on-accent)]" : "border border-[var(--border)]"}`}>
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
      <span className="font-mono2 text-xs w-24 sm:w-32 text-right">{text}</span>
    </div>
  );
}
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
const std = (a: number[]) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) ** 2))); };
function corr(u: number[], v: number[]) {
  const mu = mean(u); const mv = mean(v);
  const num = u.reduce((s, a, i) => s + (a - mu) * ((v[i] ?? 0) - mv), 0);
  const den = Math.sqrt(u.reduce((s, a) => s + (a - mu) ** 2, 0) * v.reduce((s, b) => s + (b - mv) ** 2, 0));
  return den === 0 ? 0 : num / den;
}
function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
function gauss(rand: () => number) {
  const u = Math.max(1e-9, rand()); const v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
const phi = (z: number) => 0.5 * (1 + Math.tanh(0.7978845608 * z * (1 + 0.044715 * z * z))); // Φ approx
function linePath(pts: [number, number][]) {
  return pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
}

/* ---------------- 1. ICA ---------------- */
function IcaViz() {
  const [deg, setDeg] = useState(0);
  const { s1, s2, y } = useMemo(() => {
    const a: number[] = []; const b: number[] = [];
    for (let t = 0; t < 60; t++) { a.push(Math.sin(0.35 * t)); b.push(Math.sin(0.11 * t + 1) > 0 ? 1 : -1); }
    return { s1: a, s2: b, y: [] as number[] };
  }, []);
  const w: [number, number] = [Math.cos((deg * Math.PI) / 180), Math.sin((deg * Math.PI) / 180)];
  const out = s1.map((a, i) => { const bb = s2[i] ?? 0; return w[0] * (a + 0.6 * bb) + w[1] * (0.6 * a + bb); });
  void y;
  const c1 = corr(out, s1); const c2 = corr(out, s2);
  const W = 520; const H = 190; const mid = H / 2;
  const path = (arr: number[], scale: number) => linePath(arr.map((v, i) => [10 + (i / 59) * (W - 20), mid - v * scale]));
  return (
    <div>
      <Stage label="ICA unmixing a sine and square wave from two mixtures">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <line x1={10} x2={W - 10} y1={mid} y2={mid} stroke={GRID} />
          <path d={path(s1, 55)} fill="none" stroke={TEAL} strokeWidth={1.5} strokeDasharray="4 4" opacity={0.8} />
          <path d={path(s2, 55)} fill="none" stroke={PINK} strokeWidth={1.5} strokeDasharray="4 4" opacity={0.8} />
          <path d={path(out, 55)} fill="none" stroke={YELLOW} strokeWidth={2.5} />
          <text x={12} y={16} fontSize={11} fontFamily="monospace" fill={TEAL}>- - true sine s₁</text>
          <text x={130} y={16} fontSize={11} fontFamily="monospace" fill={PINK}>- - true square s₂</text>
          <text x={270} y={16} fontSize={11} fontFamily="monospace" fill={YELLOW}>— recovered y = w·x</text>
        </svg>
        <Readout items={[
          ["angle θ", `${deg.toFixed(0)}°`], ["corr(y, sine)", c1.toFixed(2)],
          ["corr(y, square)", c2.toFixed(2)],
          ["state", Math.abs(c1) > 0.98 ? "separated ✓" : "still mixed"],
        ]} />
      </Stage>
      <Slider label="Unmixing angle θ" value={deg} min={-60} max={30} step={1} onChange={setDeg} format={(v) => `${v.toFixed(0)}°`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn primary onClick={() => setDeg(-31)}>Jump to optimum −31°</Btn>
        <Btn onClick={() => setDeg(0)}>Reset to mixture x₁ (0°)</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Mixtures x₁ = s₁ + 0.6s₂ and x₂ = 0.6s₁ + s₂ correlate at 0.88. At θ = 0° the output is just x₁ (corr 0.74 with sine, 0.62 with square). Near θ = −31° — the direction of A⁻¹&apos;s first row [1, −0.6] — corr(y, sine) = 1.00 and corr(y, square) ≈ −0.07: the sine is recovered exactly. FastICA finds this angle blindly by maximizing non-Gaussianity.</p>
    </div>
  );
}

/* ---------------- 2. NMF ---------------- */
const NMF_V = [
  [6.0, 3.1, 0.2, 3.0, 6.1, 3.2, 0.0, 3.1],
  [4.1, 3.2, 2.0, 3.1, 4.2, 4.0, 2.1, 3.2],
  [2.2, 1.0, 0.1, 1.2, 2.0, 1.1, 0.2, 1.0],
  [0.0, 2.1, 4.2, 2.0, 0.1, 4.2, 4.0, 2.1],
  [0.1, 3.2, 6.0, 3.1, 0.2, 6.0, 6.1, 3.2],
  [2.2, 2.0, 2.1, 2.2, 2.0, 3.1, 2.2, 2.0],
];
function nmf(k: number) {
  const m = 6; const n = 8;
  const W = Array.from({ length: m }, (_, i) => Array.from({ length: k }, (_, r) => 0.5 + (0.3 * ((i * 7 + r * 3) % 5)) / 4));
  const H = Array.from({ length: k }, (_, r) => Array.from({ length: n }, (_, j) => 0.5 + (0.3 * ((r * 5 + j * 2) % 5)) / 4));
  const recon = () => Array.from({ length: m }, (_, i) => Array.from({ length: n }, (_, j) =>
    W[i]!.reduce((s, _, r) => s + (W[i]![r] ?? 0) * (H[r]![j] ?? 0), 0)));
  for (let it = 0; it < 300; it++) {
    let R = recon();
    for (let r = 0; r < k; r++) for (let j = 0; j < n; j++) {
      let num = 0; let den = 1e-9;
      for (let i = 0; i < m; i++) { num += (W[i]![r] ?? 0) * (NMF_V[i]![j] ?? 0); den += (W[i]![r] ?? 0) * (R[i]![j] ?? 0); }
      H[r]![j] = (H[r]![j] ?? 0) * (num / den);
    }
    R = recon();
    for (let i = 0; i < m; i++) for (let r = 0; r < k; r++) {
      let num = 0; let den = 1e-9;
      for (let j = 0; j < n; j++) { num += (NMF_V[i]![j] ?? 0) * (H[r]![j] ?? 0); den += (R[i]![j] ?? 0) * (H[r]![j] ?? 0); }
      W[i]![r] = (W[i]![r] ?? 0) * (num / den);
    }
  }
  const R = recon();
  const err = Math.sqrt(NMF_V.flatMap((row, i) => row.map((v, j) => (v - (R[i]![j] ?? 0)) ** 2)).reduce((s, v) => s + v, 0));
  const norm = Math.sqrt(NMF_V.flat().reduce((s, v) => s + v * v, 0));
  return { R, err, rel: err / norm };
}
function Heat({ M, title }: { M: number[][]; title: string }) {
  return (
    <div>
      <p className="font-mono2 text-xs mb-1" style={{ color: DIMT }}>{title}</p>
      <div className="grid gap-[3px]" style={{ gridTemplateColumns: "repeat(8, minmax(0,1fr))" }}>
        {M.flatMap((row, i) => row.map((v, j) => (
          <div key={`${i}-${j}`} className="aspect-square rounded-[4px] flex items-center justify-center font-mono2 text-[9px] sm:text-[10px]"
            style={{ background: `rgba(45,212,191,${clamp(v / 6.5, 0.04, 1)})`, color: v > 3.2 ? "#06231e" : "#eef0f3" }}>
            {v.toFixed(1)}
          </div>
        )))}
      </div>
    </div>
  );
}
function NmfViz() {
  const [k, setK] = useState(2);
  const { R, err, rel } = useMemo(() => nmf(k), [k]);
  return (
    <div>
      <Stage label="NMF reconstruction of a non-negative matrix by rank">
        <div className="grid sm:grid-cols-2 gap-4">
          <Heat M={NMF_V} title="V (original, 2 planted parts + noise)" />
          <Heat M={R} title={`W·H reconstruction (rank ${k})`} />
        </div>
        <Readout items={[
          ["rank k", `${k}`], ["‖V − WH‖_F", err.toFixed(2)],
          ["relative error", `${(rel * 100).toFixed(1)}%`],
          ["verdict", k === 1 ? "underfit" : k === 2 ? "true parts found ✓" : "fitting noise"],
        ]} />
      </Stage>
      <Slider label="Rank k (topics)" value={k} min={1} max={4} step={1} onChange={setK} />
      <p className="text-sm text-[var(--dim)] mt-2">Real multiplicative updates (300 iterations) on a 6×8 matrix built from exactly 2 non-negative parts. Rank 1: 46.4% relative error. Rank 2: 2.3% — the planted parts are recovered. Rank 3–4 only shave the noise floor (2.1%, 0.7%). That elbow is how topic count is chosen; the parts stay interpretable because nothing is allowed to subtract.</p>
    </div>
  );
}

/* ---------------- 3. Factor Analysis ---------------- */
function FactorViz() {
  const [psiHat, setPsiHat] = useState(0.3);
  const lam = [0.9, 0.8, 0.7, 0.4, 0.2];
  const psiTrue = 0.3;
  const faErr = Math.sqrt(5 * (psiTrue - psiHat) ** 2);
  const pcaLoad = [0.961, 0.854, 0.747, 0.427, 0.214];
  const pcaErr = 0.60;
  return (
    <div>
      <Stage label="Factor analysis loadings and uniqueness versus PCA">
        <div className="space-y-2">
          {lam.map((l, i) => (
            <div key={i} className="space-y-1">
              <Bar label={`feature ${i + 1} FA loading λ`} v={l} max={1} color={TEAL} text={l.toFixed(2)} />
              <Bar label={`feature ${i + 1} PCA loading`} v={pcaLoad[i] ?? 0} max={1} color={PINK} text={(pcaLoad[i] ?? 0).toFixed(2)} />
              <Bar label={`feature ${i + 1} communality`} v={(l * l) / (l * l + psiTrue)} max={1} color={YELLOW}
                text={`${Math.round((100 * l * l) / (l * l + psiTrue))}% shared`} />
            </div>
          ))}
        </div>
        <Readout items={[
          ["assumed ψ̂", psiHat.toFixed(2)], ["FA recon error", faErr.toFixed(2)],
          ["PCA rank-1 error", pcaErr.toFixed(2)],
          ["feature 5", "88% unique noise"],
        ]} />
      </Stage>
      <Slider label="Assumed unique variance ψ̂" value={psiHat} min={0} max={0.8} step={0.05} onChange={setPsiHat} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">True model Σ = λλᵀ + 0.3I. FA reconstruction error hits 0 exactly at ψ̂ = 0.3 and grows to 0.67 at ψ̂ = 0 or 0.6 — the diagonal noise term is doing real work. Rank-1 PCA is stuck at error 0.60 with every loading inflated (0.96 vs true 0.90) because it must stuff private noise into the component. Feature 5 is 88% unique noise; FA knows it, PCA doesn&apos;t.</p>
    </div>
  );
}

/* ---------------- 4. LDA classifier ---------------- */
function LdaViz() {
  const [deg, setDeg] = useState(45);
  const pts = useMemo(() => {
    const rand = rng(7);
    const mk = (mx: number, my: number) => Array.from({ length: 40 }, () => {
      const z1 = gauss(rand); const z2 = gauss(rand);
      return [mx + z1, my + 0.6 * z1 + 0.8 * z2] as [number, number];
    });
    return { a: mk(-1, -0.3), b: mk(1, 0.8) };
  }, []);
  const th = (deg * Math.PI) / 180;
  const w: [number, number] = [Math.cos(th), Math.sin(th)];
  const gap = w[0] * 2 + w[1] * 1.1;
  const varW = w[0] ** 2 + w[1] ** 2 + 2 * 0.6 * w[0] * w[1];
  const J = (gap * gap) / varW;
  const acc = phi(Math.sqrt(Math.max(0, J)) / 2);
  const W = 520; const H = 300;
  const sx = (x: number) => W / 2 + x * 62;
  const sy = (y: number) => H / 2 - y * 62;
  return (
    <div>
      <Stage label="LDA projection direction and Fisher criterion">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <line x1={sx(-3.4 * w[0])} y1={sy(-3.4 * w[1])} x2={sx(3.4 * w[0])} y2={sy(3.4 * w[1])} stroke={YELLOW} strokeWidth={2} />
          {pts.a.map(([x, y], i) => <circle key={`a${i}`} cx={sx(x)} cy={sy(y)} r={4} fill={TEAL} opacity={0.75} />)}
          {pts.b.map(([x, y], i) => <circle key={`b${i}`} cx={sx(x)} cy={sy(y)} r={4} fill={PINK} opacity={0.75} />)}
          <circle cx={sx(-1)} cy={sy(-0.3)} r={7} fill="none" stroke={TEAL} strokeWidth={2.5} />
          <circle cx={sx(1)} cy={sy(0.8)} r={7} fill="none" stroke={PINK} strokeWidth={2.5} />
          <text x={12} y={18} fontSize={11} fontFamily="monospace" fill={YELLOW}>— projection direction w</text>
          <text x={12} y={36} fontSize={11} fontFamily="monospace" fill={DIMT}>rings = class means (−1,−0.3) and (1,0.8)</text>
        </svg>
        <Readout items={[
          ["angle", `${deg.toFixed(0)}°`], ["Fisher J", J.toFixed(2)],
          ["projected gap", gap.toFixed(2)], ["within var", varW.toFixed(2)],
          ["accuracy ≈", `${(acc * 100).toFixed(1)}%`],
        ]} />
      </Stage>
      <Slider label="Projection angle" value={deg} min={-60} max={80} step={1} onChange={setDeg} format={(v) => `${v.toFixed(0)}°`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn primary onClick={() => setDeg(-4)}>Jump to LDA optimum −4°</Btn>
        <Btn onClick={() => setDeg(45)}>45° (along the stretch)</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Classes stretch diagonally (shared covariance [[1, 0.6], [0.6, 1]]). At 45° Fisher J = 3.00, accuracy ≈ 80.7%. The LDA optimum w ∝ S_W⁻¹Δμ = (2.09, −0.16), angle ≈ −4°, gives J = 4.02 and ≈ 84.2% — it tilts away from the noisy diagonal. This is LDA the classifier, not the topic model.</p>
    </div>
  );
}

/* ---------------- 5. Kernel Ridge & SVR ---------------- */
function solveLin(A: number[][], b: number[]) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i] ?? 0]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c; r < n; r++) if (Math.abs(M[r]![c] ?? 0) > Math.abs(M[p]![c] ?? 0)) p = r;
    const tmp = M[c]!; M[c] = M[p]!; M[p] = tmp;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = (M[r]![c] ?? 0) / (M[c]![c] ?? 1);
      for (let cc = c; cc <= n; cc++) M[r]![cc] = (M[r]![cc] ?? 0) - f * (M[c]![cc] ?? 0);
    }
  }
  return M.map((row, i) => (row[n] ?? 0) / (row[i] ?? 1));
}
function KrrViz() {
  const [gamma, setGamma] = useState(0.5);
  const [eps, setEps] = useState(0.1);
  const xs = useMemo(() => Array.from({ length: 14 }, (_, i) => -3 + (6 * i) / 13), []);
  const ys = useMemo(() => xs.map((x) => Math.sin(2 * x) + 0.25 * Math.sin(7 * x + 1)), [xs]);
  const alpha = useMemo(() => {
    const K = xs.map((a, i) => xs.map((b, j) => Math.exp(-gamma * (a - b) ** 2) + (i === j ? 0.1 : 0)));
    return solveLin(K, ys);
  }, [gamma, xs, ys]);
  const f = (x: number) => xs.reduce((s, xi, i) => s + (alpha[i] ?? 0) * Math.exp(-gamma * (x - xi) ** 2), 0);
  const preds = xs.map(f);
  const rmse = Math.sqrt(mean(preds.map((p, i) => (p - (ys[i] ?? 0)) ** 2)));
  const outside = preds.filter((p, i) => Math.abs(p - (ys[i] ?? 0)) > eps).length;
  const W = 520; const H = 260;
  const sx = (x: number) => 30 + ((x + 3.2) / 6.4) * (W - 60);
  const sy = (y: number) => H / 2 - y * 78;
  const grid = Array.from({ length: 81 }, (_, i) => -3.2 + (6.4 * i) / 80);
  const tube = [...grid.map((x) => [sx(x), sy(f(x) + eps)] as [number, number]),
    ...[...grid].reverse().map((x) => [sx(x), sy(f(x) - eps)] as [number, number])];
  return (
    <div>
      <Stage label="Kernel ridge fit with SVR epsilon tube">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <polygon points={tube.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ")} fill={INDIGO} opacity={0.22} />
          <path d={linePath(grid.map((x) => [sx(x), sy(f(x))]))} fill="none" stroke={YELLOW} strokeWidth={2.5} />
          {xs.map((x, i) => {
            const out = Math.abs((preds[i] ?? 0) - (ys[i] ?? 0)) > eps;
            return <circle key={i} cx={sx(x)} cy={sy(ys[i] ?? 0)} r={out ? 6 : 4.5}
              fill={out ? PINK : TEAL} stroke={out ? "#fff" : "none"} strokeWidth={1.2} />;
          })}
          <text x={12} y={18} fontSize={11} fontFamily="monospace" fill={PINK}>● outside ε-tube = SVR support vectors</text>
          <text x={12} y={36} fontSize={11} fontFamily="monospace" fill={TEAL}>● inside tube (α = 0 in SVR)</text>
        </svg>
        <Readout items={[
          ["γ", gamma.toFixed(2)], ["ε", eps.toFixed(2)],
          ["train RMSE", rmse.toFixed(3)], ["support vectors", `${outside}/14`],
        ]} />
      </Stage>
      <Slider label="RBF gamma γ" value={gamma} min={0.05} max={2} step={0.05} onChange={setGamma} format={(v) => v.toFixed(2)} />
      <Slider label="SVR epsilon ε (tube)" value={eps} min={0} max={0.5} step={0.05} onChange={setEps} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">Exact kernel-ridge solve α = (K + 0.1I)⁻¹y on 14 noisy sin(2x) points. γ = 0.1 → RMSE 0.59 (too smooth); γ = 0.5 → 0.19; γ = 1.5 → 0.15 but chasing noise. The shaded band is SVR&apos;s ε-tube: at γ = 0.5, ε = 0.1, 10 of 14 points lie outside — those pink points are exactly SVR&apos;s support vectors. Widen ε and the solution sparsifies.</p>
    </div>
  );
}

/* ---------------- 6. MC Dropout ---------------- */
function mcSample(x: number, p: number, t: number) {
  let s = Math.sin(x);
  for (let j = 0; j < 12; j++) {
    const c = 0.16 * (1 + 0.3 * x * x) * Math.sin(2 * x + j * 1.7);
    const seed = t * 12 + j;
    const r = ((seed * 1103515245 + 12345) % 2147483648) / 2147483648;
    const m = r < p ? 0 : 1 / (1 - p);
    s += c * (m - 1);
  }
  return s;
}
function McDropoutViz() {
  const [p, setP] = useState(0.2);
  const [T, setT] = useState(30);
  const grid = Array.from({ length: 61 }, (_, i) => -3 + (6 * i) / 60);
  const stats = grid.map((x) => {
    const vals = Array.from({ length: T }, (_, t) => mcSample(x, p, t));
    return { x, mu: mean(vals), sd: std(vals), vals };
  });
  const at = (x0: number) => {
    const vals = Array.from({ length: T }, (_, t) => mcSample(x0, p, t));
    return { mu: mean(vals), sd: std(vals) };
  };
  const a0 = at(0); const a25 = at(2.5);
  const W = 520; const H = 260;
  const sx = (x: number) => 30 + ((x + 3.2) / 6.4) * (W - 60);
  const sy = (y: number) => H / 2 - clamp(y, -1.7, 1.7) * 68;
  const band = [...stats.map((s) => [sx(s.x), sy(s.mu + 2 * s.sd)] as [number, number]),
    ...[...stats].reverse().map((s) => [sx(s.x), sy(s.mu - 2 * s.sd)] as [number, number])];
  return (
    <div>
      <Stage label="MC dropout sampled curves and predictive uncertainty band">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <polygon points={band.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ")} fill={INDIGO} opacity={0.25} />
          {Array.from({ length: Math.min(T, 15) }, (_, t) => (
            <path key={t} d={linePath(grid.map((x) => [sx(x), sy(mcSample(x, p, t))]))}
              fill="none" stroke={SKY} strokeWidth={1} opacity={0.35} />
          ))}
          <path d={linePath(stats.map((s) => [sx(s.x), sy(s.mu)]))} fill="none" stroke={YELLOW} strokeWidth={2.5} />
          <path d={linePath(grid.map((x) => [sx(x), sy(Math.sin(x))]))} fill="none" stroke={TEAL} strokeWidth={1.5} strokeDasharray="4 4" />
          <text x={12} y={18} fontSize={11} fontFamily="monospace" fill={YELLOW}>— predictive mean</text>
          <text x={160} y={18} fontSize={11} fontFamily="monospace" fill={INDIGO}>band = ±2 sd</text>
          <text x={280} y={18} fontSize={11} fontFamily="monospace" fill={TEAL}>- - sin(x)</text>
        </svg>
        <Readout items={[
          ["p", p.toFixed(2)], ["T passes", `${T}`],
          ["sd at x=0", a0.sd.toFixed(2)], ["sd at x=2.5", a25.sd.toFixed(2)],
          ["mean at x=2.5", a25.mu.toFixed(2)],
        ]} />
      </Stage>
      <Slider label="Dropout rate p" value={p} min={0.05} max={0.6} step={0.05} onChange={setP} format={(v) => v.toFixed(2)} />
      <Slider label="MC samples T" value={T} min={5} max={50} step={5} onChange={setT} />
      <p className="text-sm text-[var(--dim)] mt-2">Dropout stays ON at inference: each faint curve is one stochastic forward pass (12 hidden units, inverted-dropout rescaling). At p = 0.2, T = 30 the predictive sd is 0.10 at x = 0 but 0.16 at x = 2.5 where data thins; p = 0.5 widens the edge sd to 0.43. Drop T to 5 and the band itself gets noisy — variance estimates need T ≈ 20–50.</p>
    </div>
  );
}

/* ---------------- 7. Deep Ensembles ---------------- */
const ENS_C = [-0.45, -0.2, 0.05, 0.25, 0.5, -0.35, 0.15, -0.1, 0.4, -0.28];
const ensMember = (i: number, x: number) =>
  Math.sin(x) + (ENS_C[i] ?? 0) * Math.max(0, Math.abs(x) - 2) ** 2 * (x >= 0 ? 1 : -1);
function EnsembleViz() {
  const [M, setM] = useState(5);
  const [probe, setProbe] = useState(4);
  const grid = Array.from({ length: 81 }, (_, i) => -3 + (8 * i) / 80);
  const atProbe = Array.from({ length: M }, (_, i) => ensMember(i, probe));
  const mu = mean(atProbe); const sd = std(atProbe);
  const sdIn = std(Array.from({ length: M }, (_, i) => ensMember(i, 1)));
  const W = 520; const H = 280;
  const sx = (x: number) => 30 + ((x + 3.2) / 8.4) * (W - 60);
  const sy = (y: number) => H / 2 - clamp(y, -3.2, 3.2) * 38;
  return (
    <div>
      <Stage label="Deep ensemble members agreeing in-distribution, diverging out-of-distribution">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <rect x={sx(-2)} y={8} width={sx(2) - sx(-2)} height={H - 16} fill={TEAL} opacity={0.08} />
          <text x={sx(-1.9)} y={22} fontSize={11} fontFamily="monospace" fill={TEAL}>training range |x| ≤ 2</text>
          {Array.from({ length: M }, (_, i) => (
            <path key={i} d={linePath(grid.map((x) => [sx(x), sy(ensMember(i, x))]))}
              fill="none" stroke={SKY} strokeWidth={1.4} opacity={0.55} />
          ))}
          <path d={linePath(grid.map((x) => [sx(x), sy(mean(Array.from({ length: M }, (_, i) => ensMember(i, x))))]))}
            fill="none" stroke={YELLOW} strokeWidth={2.5} />
          <line x1={sx(probe)} x2={sx(probe)} y1={8} y2={H - 8} stroke={PINK} strokeDasharray="4 4" />
          {atProbe.map((v, i) => <circle key={i} cx={sx(probe)} cy={sy(v)} r={4.5} fill={PINK} />)}
          <circle cx={sx(probe)} cy={sy(mu)} r={6} fill="none" stroke={YELLOW} strokeWidth={2.5} />
        </svg>
        <Readout items={[
          ["members M", `${M}`], ["probe x", probe.toFixed(1)],
          ["mean", mu.toFixed(2)], ["disagreement sd", sd.toFixed(2)],
          ["sd at x=1 (in-dist)", sdIn.toFixed(2)],
        ]} />
      </Stage>
      <Slider label="Ensemble size M" value={M} min={1} max={10} step={1} onChange={setM} />
      <Slider label="Probe input x" value={probe} min={-1} max={5} step={0.5} onChange={setProbe} format={(v) => v.toFixed(1)} />
      <p className="text-sm text-[var(--dim)] mt-2">Members are identical inside the training range (sd 0.00 at x = 1) and extrapolate differently outside it. At x = 4: M = 5 gives mean −0.64, sd 1.33 — visible disagreement. Set M = 1 and sd is 0 everywhere: a single network is confident and wrong OOD, with no way to know.</p>
    </div>
  );
}

/* ---------------- 8. Bayesian Neural Networks ---------------- */
const Z_SAMPLES: [number, number][] = [
  [-1.4, 0.6], [-0.9, -1.1], [-0.5, 0.2], [-0.2, 1.3], [0.1, -0.7], [0.4, 0.9],
  [0.8, -0.3], [1.2, 0.5], [-1.1, -0.4], [0.6, -1.4], [-0.3, -0.9], [1.5, 1.0],
];
function BnnViz() {
  const [sigmaQ, setSigmaQ] = useState(0.3);
  const [sigmaP, setSigmaP] = useState(1);
  const klPer = Math.log(sigmaP / sigmaQ) + (sigmaQ * sigmaQ) / (2 * sigmaP * sigmaP) - 0.5;
  const kl = 2 * klPer;
  const eLogLik = -12;
  const elbo = eLogLik - kl;
  const grid = Array.from({ length: 81 }, (_, i) => -3.5 + (7 * i) / 80);
  const curves = Z_SAMPLES.map(([za, zb]) => {
    const a = 1 + sigmaQ * za; const b = 1 + sigmaQ * zb;
    return grid.map((x) => a * Math.sin(b * x));
  });
  const mus = grid.map((_, i) => mean(curves.map((c) => c[i] ?? 0)));
  const W = 520; const H = 260;
  const sx = (x: number) => 30 + ((x + 3.7) / 7.4) * (W - 60);
  const sy = (y: number) => H / 2 - clamp(y, -1.9, 1.9) * 60;
  return (
    <div>
      <Stage label="Bayesian neural network posterior sampled functions and ELBO">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          {curves.map((c, i) => (
            <path key={i} d={linePath(grid.map((x, j) => [sx(x), sy(c[j] ?? 0)]))}
              fill="none" stroke={SKY} strokeWidth={1.2} opacity={0.45} />
          ))}
          <path d={linePath(grid.map((x, j) => [sx(x), sy(mus[j] ?? 0)]))} fill="none" stroke={YELLOW} strokeWidth={2.5} />
          <path d={linePath(grid.map((x) => [sx(x), sy(Math.sin(x))]))} fill="none" stroke={TEAL} strokeWidth={1.5} strokeDasharray="4 4" />
          <text x={12} y={18} fontSize={11} fontFamily="monospace" fill={SKY}>posterior samples f(x)=a·sin(b·x)</text>
          <text x={300} y={18} fontSize={11} fontFamily="monospace" fill={YELLOW}>— posterior mean</text>
        </svg>
        <Readout items={[
          ["σ_q (posterior)", sigmaQ.toFixed(2)], ["σ_p (prior)", sigmaP.toFixed(1)],
          ["KL(q‖p) total", kl.toFixed(2)], ["E[loglik]", eLogLik.toFixed(1)],
          ["ELBO", elbo.toFixed(2)],
        ]} />
      </Stage>
      <Slider label="Posterior width σ_q" value={sigmaQ} min={0.05} max={1} step={0.05} onChange={setSigmaQ} format={(v) => v.toFixed(2)} />
      <Slider label="Prior width σ_p" value={sigmaP} min={0.3} max={2} step={0.1} onChange={setSigmaP} format={(v) => v.toFixed(1)} />
      <p className="text-sm text-[var(--dim)] mt-2">Weights a, b ~ q = N(1, σ_q²) against prior N(1, σ_p²). Default σ_q = 0.3, σ_p = 1: KL = 0.75 nats/weight, 1.50 total, ELBO = −12.0 − 1.50 = −13.50. Widen σ_q toward σ_p and KL → 0 but sampled functions blur; shrink σ_q and the posterior sharpens at rising KL cost — data must pay for certainty. Sample spread fans out at the edges: epistemic uncertainty.</p>
    </div>
  );
}

/* ---------------- 9. Evidential Deep Learning ---------------- */
function EvidentialViz() {
  const [ev, setEv] = useState<[number, number, number]>([8, 1, 0]);
  const K = 3;
  const alpha = ev.map((e) => e + 1);
  const S = alpha.reduce((s, v) => s + v, 0);
  const probs = alpha.map((a) => a / S);
  const beliefs = ev.map((e) => e / S);
  const vacuity = K / S;
  const names = ["class A", "class B", "class C"];
  const colors = [TEAL, SKY, ORANGE];
  const setOne = (i: number, v: number) => {
    const next = [...ev] as [number, number, number];
    next[i] = v; setEv(next);
  };
  return (
    <div>
      <Stage label="Evidential opinion: belief masses and vacuity from class evidence">
        <div className="space-y-2">
          {names.map((n, i) => (
            <Bar key={n} label={`${n} belief b`} v={beliefs[i] ?? 0} max={1} color={colors[i] ?? TEAL}
              text={`b=${(beliefs[i] ?? 0).toFixed(2)} p=${(probs[i] ?? 0).toFixed(2)}`} />
          ))}
          <Bar label="vacuity u (don't know)" v={vacuity} max={1} color={PINK} text={`u=${vacuity.toFixed(2)}`} />
        </div>
        <Readout items={[
          ["evidence", `[${ev.map((e) => e.toFixed(1)).join(", ")}]`],
          ["strength S", S.toFixed(1)], ["vacuity u=K/S", vacuity.toFixed(2)],
          ["Σb + u", (beliefs.reduce((s, v) => s + v, 0) + vacuity).toFixed(2)],
          ["verdict", vacuity > 0.6 ? "no evidence — abstain" : vacuity > 0.3 ? "weak opinion" : "firm opinion"],
        ]} />
      </Stage>
      {names.map((n, i) => (
        <Slider key={n} label={`Evidence ${n}`} value={ev[i] ?? 0} min={0} max={10} step={0.1}
          onChange={(v) => setOne(i, v)} format={(v) => v.toFixed(1)} />
      ))}
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn primary onClick={() => setEv([8, 1, 0])}>Typical [8, 1, 0]</Btn>
        <Btn onClick={() => setEv([0.2, 0.1, 0.1])}>OOD: almost no evidence</Btn>
        <Btn onClick={() => setEv([8, 8, 0])}>Conflicting [8, 8, 0]</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Default e = [8, 1, 0]: S = 12, p = [0.75, 0.17, 0.08], belief = [0.67, 0.08, 0], vacuity u = 3/12 = 0.25. The OOD preset gives u = 0.88 — explicit ignorance instead of a confident softmax guess. Conflicting evidence [8, 8, 0] keeps vacuity low but splits belief: EDL distinguishes &apos;split evidence&apos; from &apos;no evidence&apos;, in one forward pass.</p>
    </div>
  );
}

/* ---------------- 10. Selective Prediction ---------------- */
const SEL_PREDS = Array.from({ length: 100 }, (_, i) => {
  const c = 0.5 + (0.49 * i) / 99;
  const r = (((i + 7) * 2654435761) % 4294967296) / 4294967296;
  return { c, ok: r < c };
});
function SelectiveViz() {
  const [tau, setTau] = useState(0.8);
  const kept = SEL_PREDS.filter((p) => p.c >= tau);
  const coverage = kept.length / 100;
  const acc = kept.length ? kept.filter((p) => p.ok).length / kept.length : 0;
  const curve = Array.from({ length: 48 }, (_, i) => {
    const t = 0.5 + i * 0.01;
    const k = SEL_PREDS.filter((p) => p.c >= t);
    return { cov: k.length / 100, acc: k.length ? k.filter((p) => p.ok).length / k.length : 1 };
  });
  const W = 520; const H = 260;
  const sx = (cov: number) => 46 + cov * (W - 76);
  const sy = (a: number) => H - 34 - ((a - 0.65) / 0.37) * (H - 64);
  return (
    <div>
      <Stage label="Selective prediction risk-coverage tradeoff curve">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <line x1={46} x2={W - 30} y1={H - 34} y2={H - 34} stroke={GRID} />
          <line x1={46} x2={46} y1={20} y2={H - 34} stroke={GRID} />
          <path d={linePath(curve.map((p) => [sx(p.cov), sy(clamp(p.acc, 0.65, 1.02))]))}
            fill="none" stroke={YELLOW} strokeWidth={2.5} />
          <circle cx={sx(coverage)} cy={sy(clamp(acc, 0.65, 1.02))} r={7} fill={PINK} stroke="#fff" strokeWidth={1.5} />
          <text x={W - 190} y={H - 12} fontSize={11} fontFamily="monospace" fill={DIMT}>coverage →</text>
          <text x={8} y={30} fontSize={11} fontFamily="monospace" fill={DIMT}>selective</text>
          <text x={8} y={44} fontSize={11} fontFamily="monospace" fill={DIMT}>accuracy</text>
          <text x={sx(0.97)} y={sy(0.75)} fontSize={11} fontFamily="monospace" fill={DIMT} textAnchor="end">τ=0.5: 100%, 75%</text>
        </svg>
        <Readout items={[
          ["threshold τ", tau.toFixed(2)], ["coverage", `${Math.round(coverage * 100)}%`],
          ["selective accuracy", `${(acc * 100).toFixed(1)}%`],
          ["selective risk", `${((1 - acc) * 100).toFixed(1)}%`],
          ["abstained → human", `${100 - kept.length}`],
        ]} />
      </Stage>
      <Slider label="Confidence threshold τ" value={tau} min={0.5} max={0.97} step={0.01} onChange={setTau} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">100 calibrated predictions (confidence 0.50–0.99). Answer everything (τ = 0.5): 100% coverage, 75% accuracy. τ = 0.8: 39% coverage, 89.7% accuracy, 61 cases routed to a human. τ = 0.9: 19% coverage, 94.7%. The curve&apos;s steepness is the value of the confidence signal — always report accuracy with its coverage.</p>
    </div>
  );
}

export const VIZ21: Record<string, () => React.ReactElement> = {
  "ml-independent-component-analysis-ica": IcaViz,
  "ml-non-negative-matrix-factorization-nmf": NmfViz,
  "ml-factor-analysis": FactorViz,
  "ml-linear-discriminant-analysis-lda-classifier": LdaViz,
  "ml-kernel-ridge-regression-svr": KrrViz,
  "ai-mc-dropout-bayesian-approximation": McDropoutViz,
  "ai-deep-ensembles": EnsembleViz,
  "ai-bayesian-neural-networks": BnnViz,
  "ai-evidential-deep-learning": EvidentialViz,
  "ai-selective-prediction-abstention": SelectiveViz,
};
