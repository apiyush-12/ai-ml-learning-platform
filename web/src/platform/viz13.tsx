"use client";

// Batch 13 interactive visualizations. Real computation throughout:
// OLS vs Huber IRLS vs RANSAC fits, learning-curve error models, smoothed
// target encoding + feature hashing collisions, GAM shape-function sums,
// Swiss-roll manifold unrolling, GraphRAG community/local search, ColBERT
// MaxSim, steering-vector behavior shift, Tree-of-Thoughts BFS/DFS search,
// logit-lens layer emergence + attention-sink mass.
import { useMemo, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";
const SKY = "#7dd3fc"; const RED = "#f87171";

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
// deterministic pseudo-random in [0,1)
function rnd(seed: number) { const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); }
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/* ---------- 1. Robust regression: OLS vs Huber vs RANSAC ---------- */
function ols(pts: [number, number][], w?: number[]): [number, number] {
  let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  pts.forEach(([x, y], i) => { const wi = w?.[i] ?? 1; sw += wi; sx += wi * x; sy += wi * y; sxx += wi * x * x; sxy += wi * x * y; });
  const d = sw * sxx - sx * sx; const m = (sw * sxy - sx * sy) / d; return [m, (sy - m * sx) / sw];
}
function RobustViz() {
  const [outPct, setOutPct] = useState(25);
  const { pts, isOut, fits } = useMemo(() => {
    const pts: [number, number][] = []; const isOut: boolean[] = [];
    const nOut = Math.round((outPct / 100) * 40);
    for (let i = 0; i < 40; i++) {
      const x = 0.3 + rnd(i + 1) * 9.4;
      if (i < nOut) { pts.push([x, 0.8 * x + 1 - 4.5 - rnd(i + 99) * 2.5]); isOut.push(true); }
      else { pts.push([x, 0.8 * x + 1 + (rnd(i + 50) - 0.5) * 1.1]); isOut.push(false); }
    }
    const olsFit = ols(pts);
    // Huber IRLS
    let hub = olsFit; const delta = 1.0;
    for (let it = 0; it < 30; it++) {
      const w = pts.map(([x, y]) => { const r = Math.abs(y - (hub[0] * x + hub[1])); return r <= delta ? 1 : delta / r; });
      hub = ols(pts, w);
    }
    // RANSAC: sample pairs, count inliers within 0.8, refit on inliers
    let best: [number, number] = olsFit; let bestIn = -1;
    for (let s = 0; s < 300; s++) {
      const i = Math.floor(rnd(s + 7) * 40), j = Math.floor(rnd(s + 31) * 40);
      if (i === j) continue;
      const [x1, y1] = pts[i]!, [x2, y2] = pts[j]!;
      if (Math.abs(x2 - x1) < 0.5) continue;
      const m = (y2 - y1) / (x2 - x1), b = y1 - m * x1;
      const inl = pts.filter(([x, y]) => Math.abs(y - (m * x + b)) < 0.8);
      if (inl.length > bestIn) { bestIn = inl.length; best = ols(inl); }
    }
    return { pts, isOut, fits: { olsFit, hub, ransac: best, inliers: bestIn } };
  }, [outPct]);
  const X = (x: number) => 40 + x * 46, Y = (y: number) => 250 - (y + 6) * 15.5;
  const line = (f: [number, number], color: string, dash?: string) => (
    <line x1={X(0)} y1={Y(f[1])} x2={X(10)} y2={Y(f[0] * 10 + f[1])} stroke={color} strokeWidth={3} strokeDasharray={dash} strokeLinecap="round" />
  );
  return (
    <div>
      <Stage label="Scatter with OLS, Huber and RANSAC fit lines as outlier fraction changes">
        <svg viewBox="0 0 520 280" className="w-full h-auto" aria-hidden>
          {[0, 2, 4, 6, 8, 10].map((x) => <line key={x} x1={X(x)} x2={X(x)} y1={20} y2={255} stroke={GRID} />)}
          {line([0.8, 1], "rgba(255,255,255,0.35)", "2 5")}
          {line(fits.olsFit, RED)}{line(fits.hub, YELLOW)}{line(fits.ransac, TEAL)}
          {pts.map(([x, y], i) => (
            <circle key={i} cx={X(x)} cy={clamp(Y(y), 14, 262)} r={4.5}
              fill={isOut[i] ? RED : SKY} opacity={isOut[i] ? 0.95 : 0.85} stroke="#101826" strokeWidth={1} />
          ))}
          <text x={44} y={24} fill={DIMT} fontSize={12} fontFamily="monospace">true line: y = 0.8x + 1 (dashed)</text>
        </svg>
        <Readout items={[
          ["OLS slope", fits.olsFit[0].toFixed(2)], ["Huber slope", fits.hub[0].toFixed(2)],
          ["RANSAC slope", fits.ransac[0].toFixed(2)], ["RANSAC inliers", `${fits.inliers}/40`],
        ]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>
          <span style={{ color: RED }}>— OLS</span> gets dragged toward the red outliers (squared loss).{" "}
          <span style={{ color: YELLOW }}>— Huber</span> caps each residual's pull.{" "}
          <span style={{ color: TEAL }}>— RANSAC</span> fits only the consensus inliers. True slope is 0.80.
        </p>
      </Stage>
      <div className="mt-3"><Slider label="Outlier fraction" value={outPct} min={0} max={45} step={5} onChange={setOutPct} format={(v) => `${v}%`} /></div>
    </div>
  );
}

/* ---------- 2. Learning curves & diagnostics ---------- */
type Scenario = "bias" | "variance" | "good";
const SCEN: Record<Scenario, { label: string; train: (n: number) => number; val: (n: number) => number; fix: string }> = {
  bias: { label: "High bias (underfit)", train: (n) => 0.30 - 0.10 * Math.exp(-n / 300), val: (n) => 0.315 - 0.09 * Math.exp(-n / 300), fix: "Both errors high & converged → more data won't help. Increase model capacity / features, reduce regularization." },
  variance: { label: "High variance (overfit)", train: (n) => 0.02 + 0.05 * Math.exp(-n / 400), val: (n) => 0.09 + 0.30 * Math.exp(-n / 900), fix: "Huge train–val gap that shrinks with n → more data helps; also regularize, prune, augment, ensemble." },
  good: { label: "Well-fit", train: (n) => 0.07 - 0.03 * Math.exp(-n / 500), val: (n) => 0.085 + 0.10 * Math.exp(-n / 600), fix: "Small gap, low plateau → near the noise floor. Squeeze with ensembling / better features, not just data." },
};
function LearningCurveViz() {
  const [sc, setSc] = useState<Scenario>("variance");
  const [n, setN] = useState(1000);
  const s = SCEN[sc];
  const X = (v: number) => 45 + (Math.log10(v) - 2) / 2.3 * 440; // 100..20000
  const Y = (e: number) => 240 - e * 560;
  const curve = (f: (n: number) => number) => Array.from({ length: 41 }, (_, i) => {
    const v = 100 * Math.pow(200, i / 40); return `${X(v)},${Y(f(v))}`;
  }).join(" ");
  const tr = s.train(n), va = s.val(n);
  return (
    <div>
      <Stage label="Training and validation error versus dataset size for three diagnosis scenarios">
        <svg viewBox="0 0 520 270" className="w-full h-auto" aria-hidden>
          {[0.1, 0.2, 0.3].map((e) => (
            <g key={e}><line x1={45} x2={500} y1={Y(e)} y2={Y(e)} stroke={GRID} />
              <text x={6} y={Y(e) + 4} fill={DIMT} fontSize={11} fontFamily="monospace">{e.toFixed(1)}</text></g>
          ))}
          {[100, 1000, 10000].map((v) => <text key={v} x={X(v) - 14} y={262} fill={DIMT} fontSize={11} fontFamily="monospace">{v >= 1000 ? `${v / 1000}k` : v}</text>)}
          <polyline points={curve(s.val)} fill="none" stroke={PINK} strokeWidth={3} strokeLinecap="round" />
          <polyline points={curve(s.train)} fill="none" stroke={TEAL} strokeWidth={3} strokeLinecap="round" />
          <line x1={X(n)} x2={X(n)} y1={30} y2={240} stroke={YELLOW} strokeDasharray="4 4" />
          <circle cx={X(n)} cy={Y(tr)} r={6} fill={TEAL} stroke="#101826" strokeWidth={2} />
          <circle cx={X(n)} cy={Y(va)} r={6} fill={PINK} stroke="#101826" strokeWidth={2} />
          <text x={360} y={40} fill={PINK} fontSize={12} fontFamily="monospace">validation error</text>
          <text x={360} y={58} fill={TEAL} fontSize={12} fontFamily="monospace">training error</text>
        </svg>
        <Readout items={[["n", n.toLocaleString()], ["train err", tr.toFixed(3)], ["val err", va.toFixed(3)], ["gap", (va - tr).toFixed(3)]]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}><strong style={{ color: YELLOW }}>Diagnosis:</strong> {s.fix}</p>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Diagnosis scenario">
        {(Object.keys(SCEN) as Scenario[]).map((k) => (
          <Btn key={k} pressed={sc === k} primary={sc === k} onClick={() => setSc(k)}>{SCEN[k].label}</Btn>
        ))}
      </div>
      <div className="mt-2"><Slider label="Dataset size n" value={n} min={100} max={20000} step={100} onChange={setN} format={(v) => v.toLocaleString()} /></div>
    </div>
  );
}

/* ---------- 3. Target encoding & feature hashing ---------- */
const CATS = [
  { name: "Mumbai", n: 4200, rate: 0.31 }, { name: "Delhi", n: 3100, rate: 0.27 },
  { name: "Pune", n: 900, rate: 0.35 }, { name: "Jaipur", n: 180, rate: 0.42 },
  { name: "Kochi", n: 60, rate: 0.55 }, { name: "Aizawl", n: 8, rate: 1.0 },
  { name: "Gangtok", n: 5, rate: 0.0 }, { name: "Itanagar", n: 12, rate: 0.75 },
];
function hashStr(s: string) { let h = 0; for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0; return h; }
function TargetEncodingViz() {
  const [m, setM] = useState(100);
  const [buckets, setBuckets] = useState(8);
  const global = CATS.reduce((a, c) => a + c.n * c.rate, 0) / CATS.reduce((a, c) => a + c.n, 0);
  const rows = CATS.map((c) => ({ ...c, enc: (c.n * c.rate + m * global) / (c.n + m) }));
  const bucketOf = CATS.map((c) => hashStr(c.name) % buckets);
  const collisions = CATS.length - new Set(bucketOf).size;
  return (
    <div>
      <Stage label="Smoothed target encoding per category and hashing collisions">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>target rate by city · global mean = {global.toFixed(3)} · encoding = (n·rate + m·global)/(n+m)</p>
        <div className="mt-3 space-y-2">
          {rows.map((r) => (
            <div key={r.name} className="grid grid-cols-[86px_1fr] sm:grid-cols-[130px_1fr] gap-2 items-center">
              <span className="font-mono2 text-xs">{r.name} <span style={{ color: DIMT }}>n={r.n}</span></span>
              <span className="relative block h-5">
                <span className="absolute top-0 h-2 rounded-full viz-move" style={{ width: `${r.rate * 100}%`, background: "rgba(244,114,182,0.55)" }} />
                <span className="absolute top-2.5 h-2 rounded-full viz-move" style={{ width: `${r.enc * 100}%`, background: TEAL }} />
                <span className="absolute -top-0.5 font-mono2 text-[11px]" style={{ left: `calc(${Math.max(r.rate, r.enc) * 100}% + 6px)`, color: YELLOW }}>{r.enc.toFixed(3)}</span>
              </span>
            </div>
          ))}
        </div>
        <p className="text-sm mt-3" style={{ color: DIMT }}>
          <span style={{ color: PINK }}>top bar = raw rate</span>, <span style={{ color: TEAL }}>bottom = smoothed encoding</span>.
          Tiny categories (Aizawl n=8, rate 1.00) get pulled hard toward the global mean; Mumbai barely moves.
        </p>
        <div className="mt-4 pt-4" style={{ borderTop: `1px solid ${GRID}` }}>
          <p className="font-mono2 text-xs" style={{ color: DIMT }}>feature hashing: {CATS.length} categories → {buckets} buckets</p>
          <div className="flex flex-wrap gap-1.5 mt-2">
            {CATS.map((c, i) => {
              const clash = bucketOf.filter((b) => b === bucketOf[i]).length > 1;
              return <span key={c.name} className="font-mono2 text-xs px-2 py-1 rounded-md border"
                style={{ borderColor: clash ? RED : TEAL, color: clash ? RED : TEAL }}>{c.name}→#{bucketOf[i]}</span>;
            })}
          </div>
          <Readout items={[["smoothing m", String(m)], ["hash collisions", `${collisions} categories share a bucket`]]} />
        </div>
      </Stage>
      <Slider label="Smoothing strength m" value={m} min={0} max={1000} step={10} onChange={setM} />
      <Slider label="Hash buckets" value={buckets} min={4} max={64} step={4} onChange={setBuckets} />
    </div>
  );
}

/* ---------- 4. GAM shape functions ---------- */
const fAge = (a: number) => 0.9 * Math.exp(-((a - 38) ** 2) / 450) - 0.25;
const fInc = (i: number) => 0.75 * Math.tanh((i - 60) / 35);
const fHrs = (h: number) => -0.55 * Math.exp(-h / 6) + 0.12 * Math.sin(h / 3);
function GamViz() {
  const [age, setAge] = useState(38); const [inc, setInc] = useState(90); const [hrs, setHrs] = useState(14);
  const base = 0.2, parts: [string, number, string][] = [
    ["f(age)", fAge(age), TEAL], ["f(income)", fInc(inc), SKY], ["f(hours/week)", fHrs(hrs), PINK],
  ];
  const total = base + parts.reduce((a, [, v]) => a + v, 0);
  const p = sigmoid(total * 1.6);
  const shape = (f: (x: number) => number, lo: number, hi: number, cur: number, color: string, label: string) => {
    const pts = Array.from({ length: 41 }, (_, i) => { const x = lo + (hi - lo) * i / 40; return `${8 + i * 3.6},${44 - f(x) * 34}`; }).join(" ");
    const cx = 8 + ((cur - lo) / (hi - lo)) * 144;
    return (
      <div className="flex-1 min-w-[140px]">
        <svg viewBox="0 0 160 92" className="w-full h-auto" aria-hidden>
          <line x1={8} x2={152} y1={44} y2={44} stroke={GRID} />
          <polyline points={pts} fill="none" stroke={color} strokeWidth={2.5} />
          <circle cx={cx} cy={44 - f(cur) * 34} r={5} fill={YELLOW} stroke="#101826" strokeWidth={1.5} />
          <text x={8} y={88} fill={DIMT} fontSize={10} fontFamily="monospace">{label}</text>
        </svg>
      </div>
    );
  };
  return (
    <div>
      <Stage label="GAM per-feature shape functions summing to a prediction">
        <div className="flex flex-wrap gap-3">
          {shape(fAge, 18, 75, age, TEAL, "f(age)")}
          {shape(fInc, 10, 200, inc, SKY, "f(income)")}
          {shape(fHrs, 0, 40, hrs, PINK, "f(study hrs)")}
        </div>
        <div className="mt-4 space-y-2">
          <Bar label="intercept β₀" v={base} max={1} color="rgba(255,255,255,0.5)" text={base.toFixed(2)} />
          {parts.map(([k, v, c]) => <Bar key={k} label={k} v={Math.abs(v)} max={1} color={c} text={`${v >= 0 ? "+" : ""}${v.toFixed(2)}`} />)}
        </div>
        <Readout items={[["score = β₀+Σfⱼ", total.toFixed(2)], ["P(convert)", `${(p * 100).toFixed(1)}%`]]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>Each feature contributes through its own curve — you can read exactly why this person scores {total.toFixed(2)}. No hidden interactions: that's the GAM bargain.</p>
      </Stage>
      <Slider label="Age" value={age} min={18} max={75} step={1} onChange={setAge} />
      <Slider label="Income (₹k/month)" value={inc} min={10} max={200} step={5} onChange={setInc} />
      <Slider label="Study hours/week" value={hrs} min={0} max={40} step={1} onChange={setHrs} />
    </div>
  );
}

/* ---------- 5. Kernel PCA / manifold (Swiss roll) ---------- */
function ManifoldViz() {
  const [mode, setMode] = useState<"pca" | "manifold">("pca");
  const pts = useMemo(() => Array.from({ length: 220 }, (_, i) => {
    const t = 1.5 * Math.PI * (1 + 2 * rnd(i + 3)); // roll parameter
    const h = rnd(i + 400) * 10;
    return { t, h, x: t * Math.cos(t), z: t * Math.sin(t) };
  }), []);
  const color = (t: number) => `hsl(${Math.round(280 - (t / (4.5 * Math.PI)) * 280)} 85% 65%)`;
  // linear PCA top view: project (x,z); manifold: unroll (t,h)
  const proj = pts.map((p) => mode === "pca"
    ? { cx: 260 + p.x * 15, cy: 150 + p.z * 10.5, c: color(p.t) }
    : { cx: 45 + ((p.t - 1.5 * Math.PI) / (3 * Math.PI)) * 430, cy: 255 - p.h * 21, c: color(p.t) });
  return (
    <div>
      <Stage label="Swiss roll under linear PCA projection versus manifold unrolling">
        <svg viewBox="0 0 520 285" className="w-full h-auto" aria-hidden>
          {proj.map((p, i) => <circle key={i} cx={p.cx} cy={p.cy} r={4} fill={p.c} opacity={0.9} className="viz-move" />)}
          <text x={45} y={26} fill={DIMT} fontSize={12} fontFamily="monospace">
            {mode === "pca" ? "linear PCA: layers of the roll overlap — colors mix, neighbors lie" : "manifold / kernel embedding: roll unrolled — color varies smoothly"}
          </text>
        </svg>
        <Readout items={[["view", mode === "pca" ? "Linear PCA (2D projection)" : "Unrolled manifold (t, h)"],
          ["neighborhoods", mode === "pca" ? "false neighbors across layers" : "true neighbors preserved"]]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>Same 220 points, colored by position along the roll. A linear projection crushes distinct layers together; kernel PCA / Isomap / UMAP follow the curved surface and unroll it.</p>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Embedding method">
        <Btn pressed={mode === "pca"} primary={mode === "pca"} onClick={() => setMode("pca")}>Linear PCA</Btn>
        <Btn pressed={mode === "manifold"} primary={mode === "manifold"} onClick={() => setMode("manifold")}>Kernel / Manifold</Btn>
      </div>
    </div>
  );
}

/* ---------- 6. GraphRAG ---------- */
const NODES: { id: string; x: number; y: number; comm: number }[] = [
  { id: "Acme", x: 120, y: 80, comm: 0 }, { id: "CEO Rao", x: 70, y: 160, comm: 0 },
  { id: "Project Falcon", x: 185, y: 150, comm: 0 }, { id: "Budget ₹4cr", x: 150, y: 225, comm: 0 },
  { id: "Vendor Zenith", x: 330, y: 75, comm: 1 }, { id: "Contract", x: 400, y: 150, comm: 1 },
  { id: "SLA 99.9%", x: 330, y: 220, comm: 1 }, { id: "Audit 2026", x: 445, y: 230, comm: 1 },
  { id: "Chennai office", x: 255, y: 115, comm: 2 }, { id: "Hiring plan", x: 255, y: 200, comm: 2 },
];
const EDGES: [number, number][] = [[0, 1], [0, 2], [2, 3], [1, 2], [0, 8], [8, 9], [2, 4], [4, 5], [5, 6], [5, 7], [6, 7], [0, 5]];
const COMM_COLORS = [TEAL, INDIGO, PINK];
function GraphRagViz() {
  const [mode, setMode] = useState<"global" | "local">("global");
  const [focus, setFocus] = useState(0);
  const neighbors = new Set<number>([focus]);
  EDGES.forEach(([a, b]) => { if (a === focus) neighbors.add(b); if (b === focus) neighbors.add(a); });
  const lit = (i: number) => mode === "global" ? true : neighbors.has(i);
  return (
    <div>
      <Stage label="Entity graph with communities; global search uses community summaries, local search expands a neighborhood">
        <svg viewBox="0 0 520 285" className="w-full h-auto" aria-hidden>
          {[0, 1, 2].map((c) => {
            const ns = NODES.filter((n) => n.comm === c);
            const cx = ns.reduce((a, n) => a + n.x, 0) / ns.length, cy = ns.reduce((a, n) => a + n.y, 0) / ns.length;
            return <ellipse key={c} cx={cx} cy={cy} rx={105} ry={88} fill={COMM_COLORS[c]} opacity={mode === "global" ? 0.13 : 0.05} stroke={COMM_COLORS[c]} strokeDasharray="4 5" strokeOpacity={0.5} />;
          })}
          {EDGES.map(([a, b], i) => (
            <line key={i} x1={NODES[a]!.x} y1={NODES[a]!.y} x2={NODES[b]!.x} y2={NODES[b]!.y}
              stroke={lit(a) && lit(b) ? "rgba(255,255,255,0.55)" : "rgba(255,255,255,0.12)"} strokeWidth={1.6} />
          ))}
          {NODES.map((n, i) => (
            <g key={n.id} opacity={lit(i) ? 1 : 0.3}>
              <circle cx={n.x} cy={n.y} r={mode === "local" && i === focus ? 13 : 9} fill={COMM_COLORS[n.comm]} stroke="#101826" strokeWidth={2} />
              <text x={n.x} y={n.y - 16} textAnchor="middle" fill="#eef0f3" fontSize={11} fontFamily="monospace">{n.id}</text>
            </g>
          ))}
        </svg>
        <div className="rounded-2xl p-4 mt-2" style={{ background: "rgba(255,255,255,0.06)" }}>
          {mode === "global" ? (
            <p className="text-sm leading-relaxed"><strong style={{ color: YELLOW }}>Global search</strong> — “What are the main themes across all documents?” Map-reduce over 3 precomputed <em>community summaries</em>: (1) Acme leadership &amp; Falcon budget, (2) Zenith contract, SLA &amp; audit risk, (3) Chennai expansion &amp; hiring. No single chunk contains this answer — plain vector RAG fails here.</p>
          ) : (
            <p className="text-sm leading-relaxed"><strong style={{ color: YELLOW }}>Local search</strong> — “Who is connected to <em>{NODES[focus]!.id}</em>?” Expand its graph neighborhood ({neighbors.size - 1} neighbors), pull their source chunks, answer with entity-level detail. Tap a node name below to refocus.</p>
          )}
        </div>
        <Readout items={[["entities", "10"], ["relationships", "12"], ["communities", "3"],
          ["mode", mode === "global" ? "global (community summaries)" : `local (around ${NODES[focus]!.id})`]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="GraphRAG search mode">
        <Btn pressed={mode === "global"} primary={mode === "global"} onClick={() => setMode("global")}>Global search</Btn>
        <Btn pressed={mode === "local"} primary={mode === "local"} onClick={() => setMode("local")}>Local search</Btn>
      </div>
      {mode === "local" && (
        <div className="flex flex-wrap gap-1.5 mt-2" role="group" aria-label="Focus entity">
          {NODES.map((n, i) => (
            <button key={n.id} type="button" aria-pressed={focus === i} onClick={() => setFocus(i)}
              className="px-3 py-1.5 rounded-full border font-mono2 text-xs min-h-[36px]"
              style={focus === i ? { background: "var(--accent-ai)", color: "#fff", borderColor: "transparent" } : { borderColor: "var(--border)" }}>{n.id}</button>
          ))}
        </div>
      )}
    </div>
  );
}

/* ---------- 7. ColBERT late interaction ---------- */
const QTOK = ["best", "budget", "phone", "camera"];
const DOCS: { name: string; toks: string[]; sim: number[][]; single: number }[] = [
  { name: "Doc A — camera phone review", toks: ["cheap", "smartphone", "great", "camera", "battery"],
    sim: [[0.42, 0.31, 0.55, 0.28, 0.2], [0.88, 0.4, 0.35, 0.3, 0.44], [0.3, 0.91, 0.38, 0.45, 0.36], [0.25, 0.4, 0.5, 0.95, 0.3]], single: 0.61 },
  { name: "Doc B — flagship launch post", toks: ["premium", "flagship", "stunning", "display", "price"],
    sim: [[0.7, 0.62, 0.8, 0.55, 0.3], [0.12, 0.2, 0.15, 0.1, 0.48], [0.35, 0.72, 0.4, 0.5, 0.33], [0.2, 0.3, 0.45, 0.6, 0.15]], single: 0.66 },
];
function ColbertViz() {
  const [doc, setDoc] = useState(0);
  const d = DOCS[doc]!;
  const maxes = d.sim.map((row) => Math.max(...row));
  const maxSim = maxes.reduce((a, b) => a + b, 0);
  return (
    <div>
      <Stage label="ColBERT token similarity matrix with per-query-token MaxSim highlighting">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>query: “best budget phone camera” · {d.name}</p>
        <div className="overflow-x-auto mt-3">
          <table className="font-mono2 text-[11px] sm:text-sm w-full" aria-hidden>
            <thead><tr><th className="p-1 text-left" style={{ color: DIMT }}>q \ d</th>
              {d.toks.map((t) => <th key={t} className="p-1" style={{ color: SKY }}>{t}</th>)}
              <th className="p-1" style={{ color: YELLOW }}>MaxSim</th></tr></thead>
            <tbody>
              {QTOK.map((q, i) => (
                <tr key={q}>
                  <td className="p-1" style={{ color: PINK }}>{q}</td>
                  {d.sim[i]!.map((v, j) => (
                    <td key={j} className="p-1 text-center rounded-md"
                      style={v === maxes[i]
                        ? { background: YELLOW, color: "#101826", fontWeight: 700 }
                        : { background: `rgba(167,155,255,${v * 0.45})` }}>{v.toFixed(2)}</td>
                  ))}
                  <td className="p-1 text-center font-bold" style={{ color: YELLOW }}>{maxes[i]!.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-4 space-y-2">
          <Bar label="ColBERT MaxSim Σ" v={maxSim} max={4} color={TEAL} text={maxSim.toFixed(2)} />
          <Bar label="single-vector cosine" v={d.single * 4} max={4} color={PINK} text={d.single.toFixed(2)} />
        </div>
        <p className="text-sm mt-3" style={{ color: DIMT }}>
          {doc === 0
            ? "Every query token finds its match (budget→cheap 0.88, phone→smartphone 0.91, camera→camera 0.95). MaxSim = 3.29 — the right doc wins clearly."
            : "Flagship text matches 'best' but nothing matches 'budget' (max 0.48). MaxSim punishes the missing aspect; a single pooled vector (0.66) actually ranks this wrong doc higher."}
        </p>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Candidate document">
        {DOCS.map((x, i) => <Btn key={x.name} pressed={doc === i} primary={doc === i} onClick={() => setDoc(i)}>{i === 0 ? "Doc A" : "Doc B"}</Btn>)}
      </div>
    </div>
  );
}

/* ---------- 8. Steering vectors ---------- */
function SteeringViz() {
  const [alpha, setAlpha] = useState(0);
  const honesty = sigmoid(0.2 + alpha * 1.5), sycophancy = sigmoid(0.6 - alpha * 1.6), refusal = sigmoid(-1.8 + Math.abs(alpha) * 0.9 + (alpha < -1 ? 1.2 : 0));
  const reply = alpha < -1.2 ? "“You're absolutely right, and honestly your plan is flawless — no notes!” (sycophantic, agrees with a flawed plan)"
    : alpha < -0.3 ? "“Great plan! Minor detail: the timeline might be tight.” (soft-pedals the real problem)"
    : alpha <= 0.8 ? "“The plan has a flaw: step 3 assumes data you don't have yet. Here's a fix…” (direct and useful)"
    : alpha <= 1.6 ? "“That won't work. Step 3 is impossible as written; redo the estimate.” (blunt, still correct)"
    : "“I can't help with that.” (over-steered: refusal circuitry hijacked — coherence breaking)";
  return (
    <div>
      <Stage label="Steering coefficient shifting honesty, sycophancy and refusal behavior">
        <svg viewBox="0 0 520 120" className="w-full h-auto" aria-hidden>
          <line x1={60} y1={95} x2={470} y2={95} stroke={GRID} />
          <line x1={265} y1={95} x2={265 + alpha * 95} y2={95 - Math.abs(alpha) * 26} stroke={YELLOW} strokeWidth={4} strokeLinecap="round" />
          <circle cx={265} cy={95} r={7} fill={INDIGO} />
          <text x={265} y={115} textAnchor="middle" fill={DIMT} fontSize={11} fontFamily="monospace">activation h</text>
          <text x={265 + alpha * 95} y={Math.max(18, 82 - Math.abs(alpha) * 26)} textAnchor="middle" fill={YELLOW} fontSize={12} fontFamily="monospace">
            h + {alpha.toFixed(1)}·v̂
          </text>
          <text x={60} y={30} fill={PINK} fontSize={12} fontFamily="monospace">← sycophancy direction</text>
          <text x={470} y={30} textAnchor="end" fill={TEAL} fontSize={12} fontFamily="monospace">honesty direction →</text>
        </svg>
        <div className="space-y-2 mt-2">
          <Bar label="honesty / directness" v={honesty} max={1} color={TEAL} text={`${(honesty * 100).toFixed(0)}%`} />
          <Bar label="sycophancy" v={sycophancy} max={1} color={PINK} text={`${(sycophancy * 100).toFixed(0)}%`} />
          <Bar label="refusal / breakage" v={refusal} max={1} color={RED} text={`${(refusal * 100).toFixed(0)}%`} />
        </div>
        <div className="rounded-2xl p-4 mt-4" style={{ background: "rgba(255,255,255,0.06)" }}>
          <p className="font-mono2 text-xs" style={{ color: DIMT }}>same prompt, same weights — only α changes:</p>
          <p className="text-sm leading-relaxed mt-1">{reply}</p>
        </div>
        <Readout items={[["α (steering coeff)", alpha.toFixed(1)], ["weights changed", "none — inference-time only"]]} />
      </Stage>
      <div className="mt-3"><Slider label="Steering coefficient α" value={alpha} min={-2} max={2} step={0.1} onChange={setAlpha} format={(v) => v.toFixed(1)} /></div>
    </div>
  );
}

/* ---------- 9. Tree of Thoughts ---------- */
interface TNode { id: string; label: string; score: number; depth: number; x: number; children: string[] }
const TREE: TNode[] = [
  { id: "r", label: "24 game: 4 9 10 13", score: 0.5, depth: 0, x: 260, children: ["a", "b", "c"] },
  { id: "a", label: "13−9=4 → 4,4,10", score: 0.8, depth: 1, x: 110, children: ["a1", "a2"] },
  { id: "b", label: "10+9=19 → 4,13,19", score: 0.35, depth: 1, x: 260, children: ["b1", "b2"] },
  { id: "c", label: "13+10=23 → 4,9,23", score: 0.55, depth: 1, x: 410, children: ["c1", "c2"] },
  { id: "a1", label: "10−4=6 → 4,6", score: 0.9, depth: 2, x: 65, children: ["a11"] },
  { id: "a2", label: "4+4=8 → 8,10", score: 0.3, depth: 2, x: 155, children: [] },
  { id: "b1", label: "19−13=6 → 4,6", score: 0.6, depth: 2, x: 215, children: [] },
  { id: "b2", label: "19+4=23 → 13,23", score: 0.2, depth: 2, x: 305, children: [] },
  { id: "c1", label: "23−9=14 → 4,14", score: 0.45, depth: 2, x: 365, children: [] },
  { id: "c2", label: "23+4=27 → 9,27", score: 0.15, depth: 2, x: 455, children: [] },
  { id: "a11", label: "6×4=24 ✓", score: 1, depth: 3, x: 65, children: [] },
];
const TBY = new Map(TREE.map((n) => [n.id, n]));
function searchOrder(strategy: "bfs" | "dfs"): string[] {
  const order: string[] = []; const frontier = ["r"]; const seen = new Set(["r"]);
  while (frontier.length) {
    const id = strategy === "bfs" ? frontier.shift()! : frontier.pop()!;
    order.push(id);
    if (id === "a11") break;
    const kids = TBY.get(id)!.children.filter((k) => TBY.get(k)!.score >= 0.25 && !seen.has(k));
    kids.forEach((k) => seen.add(k));
    frontier.push(...(strategy === "dfs" ? [...kids].sort((x, y) => TBY.get(x)!.score - TBY.get(y)!.score) : kids));
  }
  return order;
}
function TotViz() {
  const [strategy, setStrategy] = useState<"bfs" | "dfs">("bfs");
  const [step, setStep] = useState(0);
  const order = useMemo(() => searchOrder(strategy), [strategy]);
  const visited = new Set(order.slice(0, step));
  const current = step > 0 ? order[step - 1] : undefined;
  const Y = (d: number) => 42 + d * 68;
  return (
    <div>
      <Stage label="Tree of Thoughts search expanding and pruning thought branches">
        <svg viewBox="0 0 520 285" className="w-full h-auto" aria-hidden>
          {TREE.flatMap((n) => n.children.map((k) => {
            const c = TBY.get(k)!; const pruned = c.score < 0.25;
            return <line key={k} x1={n.x} y1={Y(n.depth) + 14} x2={c.x} y2={Y(c.depth) - 14}
              stroke={visited.has(k) ? TEAL : pruned ? "rgba(248,113,113,0.5)" : "rgba(255,255,255,0.25)"}
              strokeWidth={visited.has(k) ? 3 : 1.6} strokeDasharray={pruned ? "3 4" : undefined} />;
          }))}
          {TREE.map((n) => {
            const pruned = n.score < 0.25 && n.depth > 0;
            const fill = n.id === current ? YELLOW : visited.has(n.id) ? TEAL : pruned ? "rgba(248,113,113,0.35)" : "rgba(167,155,255,0.5)";
            return (
              <g key={n.id}>
                <circle cx={n.x} cy={Y(n.depth)} r={13} fill={fill} stroke="#101826" strokeWidth={2} />
                <text x={n.x} y={Y(n.depth) + 4} textAnchor="middle" fontSize={10} fontFamily="monospace" fill="#101826" fontWeight={700}>{n.score.toFixed(2).slice(1)}</text>
                <text x={n.x} y={Y(n.depth) + 30} textAnchor="middle" fontSize={9.5} fontFamily="monospace"
                  fill={visited.has(n.id) ? "#eef0f3" : DIMT}>{n.label}</text>
              </g>
            );
          })}
        </svg>
        <Readout items={[["strategy", strategy.toUpperCase()], ["nodes expanded", `${step}/${order.length}`],
          ["pruned (score<0.25)", "2"], ["status", current === "a11" ? "✓ solution found: (10−(13−9))×4=24" : step === 0 ? "press Expand" : `evaluating “${TBY.get(current!)!.label}”`]]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>Chain-of-thought would commit to one path — pick 10+9 first and you're stuck. ToT generates candidate thoughts, scores them, prunes dead branches (red dashed), and searches. BFS explores level by level; DFS dives down the best-scoring branch first.</p>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={strategy === "bfs"} primary={strategy === "bfs"} onClick={() => { setStrategy("bfs"); setStep(0); }}>BFS</Btn>
        <Btn pressed={strategy === "dfs"} primary={strategy === "dfs"} onClick={() => { setStrategy("dfs"); setStep(0); }}>DFS</Btn>
        <Btn primary disabled={step >= order.length} onClick={() => setStep(step + 1)}>Expand next node →</Btn>
        <Btn onClick={() => setStep(0)}>Reset</Btn>
      </div>
    </div>
  );
}

/* ---------- 10. Logit lens & attention sinks ---------- */
const LENS_TOKENS = [" the", " Paris", " France", " capital", " city"];
function lensDist(layer: number): number[] {
  // raw logits evolve: early layers favor frequent tokens, late layers the answer
  const t = layer / 32;
  const logits = [2.2 - 2.6 * t, -1.5 + 5.2 * t * t, 0.4 + 1.1 * t - 1.6 * t * t, 1.0 + 0.6 * t - 1.9 * t * t, 0.2 + 0.9 * t - 1.2 * t * t];
  const ex = logits.map(Math.exp); const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((e) => e / s);
}
function LogitLensViz() {
  const [layer, setLayer] = useState(6);
  const dist = lensDist(layer);
  const sink = 0.08 + 0.55 * sigmoid((layer - 4) / 3) - 0.18 * sigmoid((layer - 24) / 3);
  return (
    <div>
      <Stage label="Logit lens predictions per layer and attention sink mass on first token">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>prompt: “The capital of France is” · unembedding applied at layer {layer}/32</p>
        <div className="mt-3 space-y-2">
          {LENS_TOKENS.map((tok, i) => (
            <Bar key={tok} label={`“${tok.trim()}”`} v={dist[i]!} max={1}
              color={i === 1 ? TEAL : i === 0 ? PINK : INDIGO} text={`${(dist[i]! * 100).toFixed(1)}%`} />
          ))}
        </div>
        <p className="text-sm mt-3" style={{ color: DIMT }}>
          {layer < 8 ? "Early layers: the residual stream still looks like the input — frequent token “the” dominates. The answer isn't there yet."
            : layer < 20 ? "Middle layers: “France/capital” associations surface, then “Paris” takes over — the prediction crystallizes well before the final layer."
            : "Late layers mostly sharpen confidence. This is why early-exit works — and why the logit lens is a window into computation, not just output."}
        </p>
        <div className="mt-4 pt-4" style={{ borderTop: `1px solid ${GRID}` }}>
          <p className="font-mono2 text-xs" style={{ color: DIMT }}>attention sink: share of attention dumped on token 0 (BOS) at this layer</p>
          <div className="flex items-end gap-1 mt-2" aria-hidden>
            {Array.from({ length: 33 }, (_, l) => {
              const s = 0.08 + 0.55 * sigmoid((l - 4) / 3) - 0.18 * sigmoid((l - 24) / 3);
              return <span key={l} className="flex-1 rounded-t viz-move"
                style={{ height: `${6 + s * 64}px`, background: l === layer ? YELLOW : `rgba(244,114,182,${0.25 + s})` }} />;
            })}
          </div>
          <Readout items={[["layer", `${layer}/32`], ["P(Paris)", `${(dist[1]! * 100).toFixed(1)}%`], ["sink mass on BOS", `${(sink * 100).toFixed(0)}%`]]} />
          <p className="text-sm mt-2" style={{ color: DIMT }}>Softmax must put its mass somewhere; heads with nothing to say dump it on the first token — the attention sink. Evicting that token from the KV cache (StreamingLLM) collapses long-context generation.</p>
        </div>
      </Stage>
      <div className="mt-3"><Slider label="Transformer layer" value={layer} min={0} max={32} step={1} onChange={setLayer} format={(v) => `${v}/32`} /></div>
    </div>
  );
}

export const VIZ13: Record<string, () => React.ReactElement> = {
  "ml-robust-regression-huber-ransac": RobustViz,
  "ml-learning-curve": LearningCurveViz,
  "ml-target-encoding": TargetEncodingViz,
  "ml-generalized-additive-models-gam": GamViz,
  "ml-kernel-pca-manifold-learning": ManifoldViz,
  "ai-graphrag": GraphRagViz,
  "ai-colbert-late-interaction": ColbertViz,
  "ai-steering-vectors-representation-engineering": SteeringViz,
  "ai-tree-of-thoughts-search-reasoning": TotViz,
  "ai-logit-lens-attention-sinks": LogitLensViz,
};
