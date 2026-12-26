"use client";

// Batch 7 interactive visualizations. Simulations compute real values
// (tangents/gradients, SVD via Jacobi eigendecomposition, isolation-tree path
// lengths, TF-IDF, Q-learning updates, router gates, rejection sampling,
// KV-cache bytes, constrained decoding, IoU/NMS) on small data.
import { useEffect, useMemo, useRef, useState } from "react";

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
      <span className="w-40 shrink-0 text-[var(--dim)]">{label}</span>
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
      <span className="w-44 shrink-0 font-mono2 text-xs" style={{ color: DIMT }}>{label}</span>
      <div className="flex-1 h-3.5 rounded-full bg-white/10 overflow-hidden">
        <div className="h-3.5 rounded-full viz-move" style={{ width: `${Math.max(0, Math.min(100, (v / max) * 100))}%`, background: color }} />
      </div>
      <span className="font-mono2 text-xs w-24 text-right">{text}</span>
    </div>
  );
}
function seeded(i: number) { const x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); }
function mulberry(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

/* ---------- 1. Calculus: tangent, gradient field, chain rule ---------- */
export function CalculusViz() {
  const [x, setX] = useState(0.2);
  const [cx, setCx] = useState(1);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const f = (v: number) => (v - 2) * (v - 2) + 1;
  const fp = (v: number) => 2 * (v - 2);
  const X = (v: number) => 30 + ((v + 1) / 6) * 230;
  const Y = (v: number) => 252 - ((v - 0) / 11) * 220;
  const curve = Array.from({ length: 61 }, (_, i) => { const v = -1 + (i / 60) * 6; return `${X(v)},${Y(f(v))}`; }).join(" ");
  const slope = fp(x);
  const t1x = x - 1.1, t2x = x + 1.1;
  const onMove = (e: React.PointerEvent) => {
    if (!svgRef.current || e.buttons === 0) return;
    const r = svgRef.current.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * 460;
    if (px > 275) return;
    setX(Math.max(-0.8, Math.min(4.8, Math.round((((px - 30) / 230) * 6 - 1) * 10) / 10)));
  };
  // gradient field of L(w,b) = w^2 + 2b^2  ->  grad = (2w, 4b)
  const arrows: { x1: number; y1: number; x2: number; y2: number }[] = [];
  for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) {
    if (i === 0 && j === 0) continue;
    const gx = 2 * (i / 2), gy = 4 * (j / 2);
    const len = Math.hypot(gx, gy) || 1;
    const cxp = 368 + i * 30, cyp = 140 - j * 42;
    arrows.push({ x1: cxp, y1: cyp, x2: cxp + (gx / len) * 13, y2: cyp - (gy / len) * 13 });
  }
  const u = 3 * cx + 1;
  return (
    <div>
      <Stage label="Drag the point on the parabola: tangent slope is the derivative. Right: gradient field arrows point uphill, away from the minimum.">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>drag the point on f(x)=(x−2)²+1 · right: gradient field ∇L of L(w,b)=w²+2b² (arrows = steepest uphill)</p>
        <svg ref={svgRef} viewBox="0 0 460 285" className="w-full h-auto mt-2 touch-none" aria-hidden
          onPointerDown={onMove} onPointerMove={onMove}>
          <line x1={25} x2={268} y1={Y(0)} y2={Y(0)} stroke={GRID} />
          <polyline points={curve} fill="none" stroke={SKY} strokeWidth={3} strokeLinecap="round" />
          <line x1={X(t1x)} y1={Y(f(x) + slope * (t1x - x))} x2={X(t2x)} y2={Y(f(x) + slope * (t2x - x))}
            stroke={YELLOW} strokeWidth={3} strokeLinecap="round" />
          <circle cx={X(x)} cy={Y(f(x))} r={11} fill={YELLOW} stroke="#101826" strokeWidth={2.5} style={{ cursor: "grab" }} />
          <text x={X(2)} y={Y(1) + 24} fill={GREEN} fontSize={12} fontFamily="monospace" textAnchor="middle">min: f′=0</text>
          <text x={X(x)} y={Math.max(18, Y(f(x)) - 20)} fill={YELLOW} fontSize={13} fontFamily="monospace" fontWeight={700} textAnchor="middle">
            f′({x.toFixed(1)})={slope.toFixed(1)}
          </text>
          {[0.55, 1, 1.7, 2.6].map((r, i) => (
            <ellipse key={i} cx={368} cy={140} rx={r * 30} ry={r * 21} fill="none" stroke={GRID} />
          ))}
          {arrows.map((a, i) => (
            <g key={i}>
              <line x1={a.x1} y1={a.y1} x2={a.x2} y2={a.y2} stroke={PINK} strokeWidth={2} />
              <circle cx={a.x2} cy={a.y2} r={2.6} fill={PINK} />
            </g>
          ))}
          <circle cx={368} cy={140} r={6} fill={GREEN} />
          <text x={368} y={262} fill={DIMT} fontSize={11} fontFamily="monospace" textAnchor="middle">descent walks against ∇L → center</text>
        </svg>
        <Readout items={[
          ["x", x.toFixed(1)], ["f(x)", f(x).toFixed(2)],
          ["slope f′(x)", slope.toFixed(2)],
          ["meaning", Math.abs(slope) < 0.15 ? "flat — at the minimum" : slope < 0 ? "falling — move right to descend" : "climbing — move left to descend"],
        ]} />
        <div className="mt-4 rounded-2xl border border-white/15 p-4">
          <p className="font-mono2 text-xs" style={{ color: DIMT }}>chain rule: y=(3x+1)² — local slopes multiply</p>
          <div className="flex flex-wrap items-center gap-2 mt-2.5 font-mono2 text-sm">
            <span className="px-2.5 py-1.5 rounded-lg" style={{ background: "rgba(125,211,252,0.15)", color: SKY }}>x={cx.toFixed(1)}</span>
            <span aria-hidden>→ ×3+1 →</span>
            <span className="px-2.5 py-1.5 rounded-lg" style={{ background: "rgba(167,155,255,0.15)", color: INDIGO }}>u={u.toFixed(1)}</span>
            <span aria-hidden>→ square →</span>
            <span className="px-2.5 py-1.5 rounded-lg" style={{ background: "rgba(242,193,78,0.15)", color: YELLOW }}>y={(u * u).toFixed(1)}</span>
          </div>
          <p className="font-mono2 text-sm mt-2.5">
            dy/dx = <span style={{ color: INDIGO }}>dy/du={2 * u >= 0 ? "" : ""}{(2 * u).toFixed(1)}</span> × <span style={{ color: SKY }}>du/dx=3</span> = <span style={{ color: YELLOW }}>{(6 * u).toFixed(1)}</span>
          </p>
        </div>
      </Stage>
      <div className="mt-2">
        <Slider label="Point x on curve" value={x} min={-0.8} max={4.8} step={0.1} onChange={setX} format={(v) => v.toFixed(1)} />
        <Slider label="Chain-rule input x" value={cx} min={-1} max={2} step={0.1} onChange={setCx} format={(v) => v.toFixed(1)} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">The tangent's slope is the derivative: negative left of the minimum, zero at it, positive right of it. In many dimensions each input gets a partial derivative and the stacked gradient points steepest-uphill — descent steps the other way. Composed functions multiply local slopes (chain rule), which is exactly how backpropagation reaches every weight.</p>
    </div>
  );
}

/* ---------- 2. Eigenvalues & SVD ---------- */
function jacobiEigen(input: number[][]): { values: number[]; vectors: number[][] } {
  const n = input.length;
  const a = input.map((row) => [...row]);
  const v: number[][] = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += (a[p]?.[q] ?? 0) ** 2;
    if (off < 1e-14) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = a[p]?.[q] ?? 0;
      if (Math.abs(apq) < 1e-15) continue;
      const app = a[p]?.[p] ?? 0, aqq = a[q]?.[q] ?? 0;
      const theta = 0.5 * Math.atan2(2 * apq, app - aqq);
      const c = Math.cos(theta), s = Math.sin(theta);
      for (let k = 0; k < n; k++) {
        const akp = a[k]?.[p] ?? 0, akq = a[k]?.[q] ?? 0;
        const rowK = a[k]; if (rowK) { rowK[p] = c * akp + s * akq; rowK[q] = -s * akp + c * akq; }
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p]?.[k] ?? 0, aqk = a[q]?.[k] ?? 0;
        const rowP = a[p], rowQ = a[q]; if (rowP && rowQ) { rowP[k] = c * apk + s * aqk; rowQ[k] = -s * apk + c * aqk; }
      }
      for (let k = 0; k < n; k++) {
        const vkp = v[k]?.[p] ?? 0, vkq = v[k]?.[q] ?? 0;
        const vRow = v[k]; if (vRow) { vRow[p] = c * vkp + s * vkq; vRow[q] = -s * vkp + c * vkq; }
      }
    }
  }
  const order = a.map((row, i) => ({ val: row[i] ?? 0, i })).sort((m, n2) => n2.val - m.val);
  return {
    values: order.map((o) => Math.max(0, o.val)),
    vectors: order.map((o) => v.map((row) => row[o.i] ?? 0)),
  };
}

const IMG_N = 20;
function baseImage(): number[][] {
  return Array.from({ length: IMG_N }, (_, r) => Array.from({ length: IMG_N }, (_, c) => {
    const dx = c - 7, dy = r - 7;
    let v = 0.15 + 0.25 * (c / IMG_N);
    if (dx * dx + dy * dy < 22) v = 0.95;
    if (r > 12 && r < 17 && c > 11 && c < 18) v = 0.75;
    if (Math.abs(r - c) < 1.5 && r > 10) v = 0.55;
    return v;
  }));
}

export function EigenSvdViz() {
  const [deg, setDeg] = useState(10);
  const [step, setStep] = useState(3);
  const [rank, setRank] = useState(3);
  // A = [[2,1],[1,2]]: eigenvalues 3 (dir 45deg), 1 (dir -45deg); SVD = same (symmetric PSD)
  const rad = (deg * Math.PI) / 180;
  const vx = Math.cos(rad), vy = Math.sin(rad);
  const ax = 2 * vx + vy, ay = vx + 2 * vy;
  const cross = Math.abs(vx * ay - vy * ax);
  const aligned = cross < 0.06;
  const lambda = Math.hypot(ax, ay);
  const X = (v: number) => 105 + v * 26;
  const Y = (v: number) => 140 - v * 26;
  // SVD steps on unit circle points: V^T rotate -45, Sigma stretch (3,1), U rotate +45
  const circlePts = Array.from({ length: 49 }, (_, i) => {
    const t = (i / 48) * Math.PI * 2;
    let px = Math.cos(t), py = Math.sin(t);
    if (step >= 1) { const c = Math.SQRT1_2; const nx = c * px + c * py, ny = -c * px + c * py; px = nx; py = ny; }
    if (step >= 2) { px *= 3; py *= 1; }
    if (step >= 3) { const c = Math.SQRT1_2; const nx = c * px - c * py, ny = c * px + c * py; px = nx; py = ny; }
    return `${X(px)},${Y(py)}`;
  }).join(" ");
  const stepNames = ["unit circle", "Vᵀ: rotate −45°", "Σ: stretch ×3, ×1", "U: rotate +45° → ellipse"];
  const svd = useMemo(() => {
    const img = baseImage();
    // Gram matrix img * img^T (20x20 symmetric), Jacobi eigendecomposition
    const gram = img.map((rowI) => img.map((rowJ) => rowI.reduce((s, v, k) => s + v * (rowJ[k] ?? 0), 0)));
    const { values, vectors } = jacobiEigen(gram);
    const sigma = values.map((v) => Math.sqrt(v));
    // right singular vectors: v_i = img^T u_i / sigma_i
    const rights = vectors.map((u, i) => {
      const s = sigma[i] ?? 0;
      if (s < 1e-9) return new Array(IMG_N).fill(0) as number[];
      return Array.from({ length: IMG_N }, (_, c) =>
        img.reduce((sum, row, r) => sum + (row[c] ?? 0) * (u[r] ?? 0), 0) / s);
    });
    return { img, sigma, left: vectors, right: rights };
  }, []);
  const recon = useMemo(() => {
    const out = Array.from({ length: IMG_N }, () => new Array(IMG_N).fill(0) as number[]);
    for (let i = 0; i < rank; i++) {
      const s = svd.sigma[i] ?? 0, u = svd.left[i] ?? [], v = svd.right[i] ?? [];
      for (let r = 0; r < IMG_N; r++) for (let c = 0; c < IMG_N; c++) {
        const row = out[r]; if (row) row[c] = (row[c] ?? 0) + s * (u[r] ?? 0) * (v[c] ?? 0);
      }
    }
    return out;
  }, [rank, svd]);
  const totalEnergy = svd.sigma.reduce((s, v) => s + v * v, 0);
  const keptEnergy = svd.sigma.slice(0, rank).reduce((s, v) => s + v * v, 0) / totalEnergy;
  const cell = 7.6;
  return (
    <div>
      <Stage label="Rotate a test vector: only along eigen-directions does the matrix output stay aligned. Below, rank-k SVD reconstructs an image.">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>A=[[2,1],[1,2]] · teal = v, pink = A·v · eigen-directions at 45° (λ=3) and −45° (λ=1)</p>
        <svg viewBox="0 0 460 285" className="w-full h-auto mt-2" aria-hidden>
          <line x1={10} x2={205} y1={140} y2={140} stroke={GRID} />
          <line x1={105} x2={105} y1={25} y2={255} stroke={GRID} />
          <polyline points={circlePts} fill="none" stroke={INDIGO} strokeWidth={2} opacity={0.75} />
          <line x1={X(-2.2 * Math.SQRT1_2)} y1={Y(-2.2 * Math.SQRT1_2)} x2={X(2.2 * Math.SQRT1_2)} y2={Y(2.2 * Math.SQRT1_2)} stroke={GREEN} strokeDasharray="5 5" />
          <line x1={X(-1.1 * Math.SQRT1_2)} y1={Y(1.1 * Math.SQRT1_2)} x2={X(1.1 * Math.SQRT1_2)} y2={Y(-1.1 * Math.SQRT1_2)} stroke={GREEN} strokeDasharray="5 5" opacity={0.6} />
          <line x1={X(0)} y1={Y(0)} x2={X(ax)} y2={Y(ay)} stroke={PINK} strokeWidth={3.5} strokeLinecap="round" />
          <line x1={X(0)} y1={Y(0)} x2={X(vx * 1.6)} y2={Y(vy * 1.6)} stroke={TEAL} strokeWidth={3.5} strokeLinecap="round" />
          <circle cx={X(vx * 1.6)} cy={Y(vy * 1.6)} r={8} fill={TEAL} stroke="#101826" strokeWidth={2} />
          <circle cx={X(ax)} cy={Y(ay)} r={8} fill={PINK} stroke="#101826" strokeWidth={2} />
          <text x={X(vx * 1.6) + 12} y={Y(vy * 1.6)} fill={TEAL} fontSize={13} fontFamily="monospace" fontWeight={700}>v</text>
          <text x={X(ax) + 12} y={Y(ay)} fill={PINK} fontSize={13} fontFamily="monospace" fontWeight={700}>A·v</text>
          <text x={105} y={278} fill={aligned ? GREEN : DIMT} fontSize={12} fontFamily="monospace" textAnchor="middle">
            {aligned ? `eigenvector! A·v = ${lambda.toFixed(1)}·v` : "direction changed — not an eigenvector"}
          </text>
          <text x={318} y={32} fill={DIMT} fontSize={11} fontFamily="monospace" textAnchor="middle">rank-{rank} reconstruction</text>
          {recon.map((row, r) => row.map((v, c) => (
            <rect key={`${r}-${c}`} x={242 + c * cell} y={42 + r * cell} width={cell - 0.6} height={cell - 0.6}
              fill={`rgb(${Math.round(30 + Math.max(0, Math.min(1, v)) * 225)},${Math.round(40 + Math.max(0, Math.min(1, v)) * 180)},${Math.round(90 + Math.max(0, Math.min(1, v)) * 60)})`} />
          )))}
          <text x={318} y={212} fill={DIMT} fontSize={11} fontFamily="monospace" textAnchor="middle">
            σ: {svd.sigma.slice(0, 5).map((s) => s.toFixed(1)).join(", ")}…
          </text>
          <text x={318} y={232} fill={YELLOW} fontSize={12} fontFamily="monospace" textAnchor="middle">
            energy kept {(keptEnergy * 100).toFixed(1)}%
          </text>
          <text x={318} y={254} fill={DIMT} fontSize={11} fontFamily="monospace" textAnchor="middle">
            stores {rank}×(20+20)={rank * 40} of 400 numbers
          </text>
        </svg>
        <Readout items={[
          ["SVD step", stepNames[step] ?? ""],
          ["|A·v| / |v|", lambda.toFixed(2)],
          ["rank k", String(rank)],
        ]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Test vector angle" value={deg} min={-90} max={90} step={1} onChange={setDeg} format={(v) => `${v}°`} />
        <Slider label="SVD rank k (image)" value={rank} min={1} max={12} step={1} onChange={setRank} />
      </div>
      <div className="flex flex-wrap gap-2 mt-2" role="group" aria-label="SVD steps">
        {stepNames.map((n, i) => (
          <Btn key={n} pressed={step === i} primary={step === i} onClick={() => setStep(i)}>{n}</Btn>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Slide the angle to 45° or −45°: only there does A·v stay on v's line, stretched by λ=3 or λ=1. SVD says every matrix is rotate → stretch → rotate; the circle becomes an ellipse with semi-axes σ₁, σ₂. Keeping only the top-k singular values is the optimal rank-k compression — the image above is reconstructed live from its true SVD.</p>
    </div>
  );
}

/* ---------- 3. Anomaly detection & Isolation Forest ---------- */
interface Pt { x: number; y: number }
const ANOM_POINTS: Pt[] = (() => {
  const pts: Pt[] = [];
  for (let i = 0; i < 74; i++) {
    const a = seeded(i * 3 + 1) * Math.PI * 2;
    const r = Math.sqrt(seeded(i * 3 + 2)) * 0.16;
    pts.push({ x: 0.42 + Math.cos(a) * r, y: 0.52 + Math.sin(a) * r * 0.85 });
  }
  for (let i = 0; i < 14; i++) {
    const a = seeded(300 + i * 3) * Math.PI * 2;
    const r = Math.sqrt(seeded(301 + i * 3)) * 0.09;
    pts.push({ x: 0.74 + Math.cos(a) * r, y: 0.3 + Math.sin(a) * r * 0.85 });
  }
  pts.push({ x: 0.08, y: 0.12 }, { x: 0.92, y: 0.88 }, { x: 0.15, y: 0.9 }, { x: 0.88, y: 0.08 }, { x: 0.55, y: 0.95 });
  return pts;
})();

function isolationPathLengths(points: Pt[], trees: number, seed: number): number[] {
  const rand = mulberry(seed);
  const totals = new Array(points.length).fill(0) as number[];
  const build = (idxs: number[], depth: number, path: Map<number, number>) => {
    if (idxs.length <= 1 || depth >= 12) { idxs.forEach((i) => path.set(i, depth)); return; }
    const feat = rand() < 0.5 ? "x" : "y";
    const vals = idxs.map((i) => points[i]?.[feat] ?? 0);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    if (hi - lo < 1e-9) { idxs.forEach((i) => path.set(i, depth)); return; }
    const split = lo + rand() * (hi - lo);
    const left = idxs.filter((i) => (points[i]?.[feat] ?? 0) < split);
    const right = idxs.filter((i) => (points[i]?.[feat] ?? 0) >= split);
    if (!left.length || !right.length) { idxs.forEach((i) => path.set(i, depth)); return; }
    build(left, depth + 1, path);
    build(right, depth + 1, path);
  };
  for (let t = 0; t < trees; t++) {
    const path = new Map<number, number>();
    build(points.map((_, i) => i), 0, path);
    path.forEach((d, i) => { totals[i] = (totals[i] ?? 0) + d; });
  }
  return totals.map((v) => v / trees);
}

interface Cut { feat: "x" | "y"; at: number; x0: number; x1: number; y0: number; y1: number }
function demoCuts(points: Pt[]): Cut[] {
  const rand = mulberry(42);
  const cuts: Cut[] = [];
  const build = (idxs: number[], depth: number, box: { x0: number; x1: number; y0: number; y1: number }) => {
    if (idxs.length <= 1 || depth >= 7 || cuts.length >= 14) return;
    const feat = rand() < 0.5 ? "x" : "y";
    const vals = idxs.map((i) => points[i]?.[feat] ?? 0);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    if (hi - lo < 1e-9) return;
    const split = lo + rand() * (hi - lo);
    cuts.push({ feat, at: split, ...box });
    const left = idxs.filter((i) => (points[i]?.[feat] ?? 0) < split);
    const right = idxs.filter((i) => (points[i]?.[feat] ?? 0) >= split);
    const lb = feat === "x" ? { ...box, x1: split } : { ...box, y1: split };
    const rb = feat === "x" ? { ...box, x0: split } : { ...box, y0: split };
    build(left, depth + 1, lb);
    build(right, depth + 1, rb);
  };
  build(points.map((_, i) => i), 0, { x0: 0, x1: 1, y0: 0, y1: 1 });
  return cuts;
}

export function AnomalyViz() {
  const [contam, setContam] = useState(5);
  const [shownCuts, setShownCuts] = useState(0);
  const scores = useMemo(() => {
    const paths = isolationPathLengths(ANOM_POINTS, 80, 7);
    const n = ANOM_POINTS.length;
    const c = 2 * (Math.log(n - 1) + 0.5772) - (2 * (n - 1)) / n;
    return paths.map((h) => Math.pow(2, -h / c));
  }, []);
  const cuts = useMemo(() => demoCuts(ANOM_POINTS), []);
  const flagCount = Math.max(1, Math.round((contam / 100) * ANOM_POINTS.length));
  const flagged = useMemo(() => {
    const order = scores.map((s, i) => ({ s, i })).sort((a, b) => b.s - a.s);
    return new Set(order.slice(0, flagCount).map((o) => o.i));
  }, [scores, flagCount]);
  const X = (v: number) => 35 + v * 390;
  const Y = (v: number) => 262 - v * 228;
  const topScore = Math.max(...scores);
  return (
    <div>
      <Stage label="Scatter of mostly clustered points with isolated outliers; random isolation cuts separate outliers in a few steps.">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>93 points · step the random cuts of one isolation tree · red = flagged by anomaly score (80 trees)</p>
        <svg viewBox="0 0 460 285" className="w-full h-auto mt-2" aria-hidden>
          <rect x={35} y={34} width={390} height={228} fill="none" stroke={GRID} />
          {cuts.slice(0, shownCuts).map((cut, i) => cut.feat === "x"
            ? <line key={i} x1={X(cut.at)} x2={X(cut.at)} y1={Y(cut.y1)} y2={Y(cut.y0)} stroke={YELLOW} strokeWidth={1.6} opacity={0.75} />
            : <line key={i} x1={X(cut.x0)} x2={X(cut.x1)} y1={Y(cut.at)} y2={Y(cut.at)} stroke={YELLOW} strokeWidth={1.6} opacity={0.75} />)}
          {ANOM_POINTS.map((p, i) => (
            <circle key={i} cx={X(p.x)} cy={Y(p.y)} r={flagged.has(i) ? 7 : 4.2}
              fill={flagged.has(i) ? RED : TEAL} opacity={flagged.has(i) ? 1 : 0.75}
              stroke={flagged.has(i) ? "#fff" : "none"} strokeWidth={1.4} />
          ))}
          <text x={35} y={282} fill={DIMT} fontSize={11} fontFamily="monospace">amount →</text>
          <text x={425} y={282} fill={DIMT} fontSize={11} fontFamily="monospace" textAnchor="end">hour of day ↑</text>
        </svg>
        <Readout items={[
          ["cuts shown", `${shownCuts} / ${cuts.length}`],
          ["flagged", `${flagCount} pts (contamination ${contam}%)`],
          ["top anomaly score", topScore.toFixed(2)],
        ]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Contamination" value={contam} min={1} max={20} step={1} onChange={setContam} format={(v) => `${v}%`} />
      </div>
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn primary disabled={shownCuts >= cuts.length} onClick={() => setShownCuts((v) => Math.min(cuts.length, v + 1))}>
          Step one random cut
        </Btn>
        <Btn onClick={() => setShownCuts(cuts.length)}>Show all cuts</Btn>
        <Btn onClick={() => setShownCuts(0)}>Reset cuts</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Outliers get boxed off by the first few random cuts; points inside the dense cluster need many. Averaging path length over 80 real isolation trees gives each point a score near 1 (anomalous) or ~0.5 (normal). Contamination sets how many top scores you flag — slide it and watch false alarms appear.</p>
    </div>
  );
}

/* ---------- 4. TF-IDF & Word2Vec ---------- */
const TFIDF_DOCS = [
  "the cat sat on the mat and the cat slept",
  "the dog sat on the log and the dog barked",
  "quantum entanglement links distant particles instantly",
];
export function TfidfViz() {
  const [doc, setDoc] = useState(0);
  const [analogy, setAnalogy] = useState(0);
  const [showResult, setShowResult] = useState(false);
  const weights = useMemo(() => {
    const tokenized = TFIDF_DOCS.map((d) => d.split(" "));
    const df = new Map<string, number>();
    tokenized.forEach((toks) => new Set(toks).forEach((t) => df.set(t, (df.get(t) ?? 0) + 1)));
    return tokenized.map((toks) => {
      const counts = new Map<string, number>();
      toks.forEach((t) => counts.set(t, (counts.get(t) ?? 0) + 1));
      return [...counts.entries()].map(([term, count]) => ({
        term,
        tf: count / toks.length,
        idf: Math.log(TFIDF_DOCS.length / (df.get(term) ?? 1)),
        w: (count / toks.length) * Math.log(TFIDF_DOCS.length / (df.get(term) ?? 1)),
      })).sort((a, b) => b.w - a.w);
    });
  }, []);
  const docWeights = weights[doc] ?? [];
  const maxW = Math.max(0.01, ...docWeights.map((w) => w.w));
  const spaces = [
    {
      label: "king − man + woman ≈ ?",
      words: { man: [0.8, 0.2], woman: [0.2, 0.2], king: [0.9, 0.8], queen: [0.3, 0.85], prince: [0.85, 0.52], princess: [0.25, 0.52] } as Record<string, [number, number]>,
      a: "king", b: "man", c: "woman",
    },
    {
      label: "paris − france + italy ≈ ?",
      words: { france: [0.7, 0.35], italy: [0.25, 0.35], paris: [0.85, 0.75], rome: [0.4, 0.78], berlin: [0.62, 0.8], germany: [0.48, 0.32] } as Record<string, [number, number]>,
      a: "paris", b: "france", c: "italy",
    },
  ];
  const sp = spaces[analogy] ?? spaces[0] as typeof spaces[number];
  const pa = sp.words[sp.a] ?? [0, 0], pb = sp.words[sp.b] ?? [0, 0], pc = sp.words[sp.c] ?? [0, 0];
  const result: [number, number] = [pa[0] - pb[0] + pc[0], pa[1] - pb[1] + pc[1]];
  const nearest = Object.entries(sp.words)
    .filter(([w]) => w !== sp.a && w !== sp.b && w !== sp.c)
    .sort((m, n) => Math.hypot(m[1][0] - result[0], m[1][1] - result[1]) - Math.hypot(n[1][0] - result[0], n[1][1] - result[1]))[0];
  const X = (v: number) => 60 + v * 340;
  const Y = (v: number) => 240 - v * 190;
  return (
    <div>
      <Stage label="TF-IDF term weights per document, and word-vector analogy arithmetic in a 2D embedding space.">
        <div className="flex flex-wrap gap-2" role="group" aria-label="Choose document">
          {TFIDF_DOCS.map((d, i) => (
            <button key={i} type="button" aria-pressed={doc === i} onClick={() => setDoc(i)}
              className="px-3 py-2 rounded-full font-mono2 text-xs min-h-[40px]"
              style={{ background: doc === i ? YELLOW : "rgba(255,255,255,0.08)", color: doc === i ? "#101826" : "#eef0f3", fontWeight: doc === i ? 700 : 400 }}>
              doc {i + 1}: “{d.slice(0, 26)}…”
            </button>
          ))}
        </div>
        <div className="space-y-1.5 mt-4">
          {docWeights.slice(0, 7).map((w) => (
            <Bar key={w.term} label={w.term} v={w.w} max={maxW}
              color={w.idf === 0 ? "rgba(255,255,255,0.25)" : TEAL}
              text={`tf ${w.tf.toFixed(2)} × idf ${w.idf.toFixed(2)} = ${w.w.toFixed(3)}`} />
          ))}
        </div>
        <p className="font-mono2 text-xs mt-2" style={{ color: DIMT }}>“the” is in every doc → IDF = log(3/3) = 0 → weight 0. Rare-but-present words win.</p>
        <div className="border-t border-white/10 mt-5 pt-4">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono2 text-sm" style={{ color: YELLOW }}>{sp.label}</span>
            <button type="button" aria-pressed={showResult} onClick={() => setShowResult(!showResult)}
              className="px-3.5 py-2 rounded-full font-medium min-h-[40px] text-sm"
              style={{ background: "var(--accent-ai)", color: "#fff" }}>
              {showResult ? "Hide arithmetic" : "Do the vector arithmetic"}
            </button>
            <button type="button" onClick={() => { setAnalogy((analogy + 1) % spaces.length); setShowResult(false); }}
              className="px-3.5 py-2 rounded-full font-medium min-h-[40px] text-sm border border-white/25">
              Switch analogy
            </button>
          </div>
          <svg viewBox="0 0 460 262" className="w-full h-auto mt-1" aria-hidden>
            <line x1={45} x2={430} y1={240} y2={240} stroke={GRID} />
            <line x1={60} x2={60} y1={30} y2={240} stroke={GRID} />
            {showResult && (
              <>
                <line x1={X(pb[0])} y1={Y(pb[1])} x2={X(pa[0])} y2={Y(pa[1])} stroke={SKY} strokeWidth={2.5} strokeDasharray="6 4" />
                <line x1={X(pc[0])} y1={Y(pc[1])} x2={X(result[0])} y2={Y(result[1])} stroke={YELLOW} strokeWidth={3} />
                <circle cx={X(result[0])} cy={Y(result[1])} r={10} fill="none" stroke={YELLOW} strokeWidth={2.5} className="pulse-node" />
                <text x={X(result[0]) + 14} y={Y(result[1]) - 8} fill={YELLOW} fontSize={12} fontFamily="monospace" fontWeight={700}>
                  result → nearest: {nearest?.[0]}
                </text>
              </>
            )}
            {Object.entries(sp.words).map(([w, [wx, wy]]) => (
              <g key={w}>
                <circle cx={X(wx)} cy={Y(wy)} r={7}
                  fill={showResult && nearest?.[0] === w ? GREEN : INDIGO} stroke="#101826" strokeWidth={2} />
                <text x={X(wx) + 11} y={Y(wy) + 4} fill="#eef0f3" fontSize={13} fontFamily="monospace">{w}</text>
              </g>
            ))}
          </svg>
        </div>
        <Readout items={[
          ["top TF-IDF term", docWeights[0] ? `${docWeights[0].term} (${docWeights[0].w.toFixed(3)})` : "—"],
          ["analogy answer", showResult ? (nearest?.[0] ?? "—") : "press the button"],
        ]} />
      </Stage>
      <p className="text-sm text-[var(--dim)] mt-2">TF-IDF = frequent here × rare everywhere: identifying words get weight, stopwords vanish. Word2Vec replaces sparse counts with dense geometry — the man→king direction (dashed) applied to woman lands on queen. Relationships as vector arithmetic is the seed of all modern embeddings.</p>
    </div>
  );
}

/* ---------- 5. RL: MDP & Q-Learning gridworld ---------- */
const GW = 5;
const WALLS = new Set(["1,1", "2,1", "3,3", "1,3"]);
const GOAL = { r: 0, c: 4 };
const START = { r: 4, c: 0 };
const DIRS = [[-1, 0], [1, 0], [0, -1], [0, 1]] as const;
const DIR_ARROWS = ["↑", "↓", "←", "→"];
function gwStep(s: { r: number; c: number }, a: number): { s: { r: number; c: number }; reward: number; done: boolean } {
  const d = DIRS[a] ?? [0, 0];
  const nr = s.r + d[0], nc = s.c + d[1];
  if (nr < 0 || nr >= GW || nc < 0 || nc >= GW || WALLS.has(`${nr},${nc}`)) {
    return { s, reward: -1, done: false };
  }
  if (nr === GOAL.r && nc === GOAL.c) return { s: { r: nr, c: nc }, reward: 10, done: true };
  return { s: { r: nr, c: nc }, reward: -1, done: false };
}
export function QLearningViz() {
  const [eps, setEps] = useState(20);
  const [state, setState] = useState(() => ({
    q: new Array(GW * GW * 4).fill(0) as number[],
    episodes: 0, successes: 0, lastSteps: 0, totalSteps: 0, seed: 1234,
  }));
  const [pathStep, setPathStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const train = (n: number) => {
    setState((prev) => {
      const q = [...prev.q];
      const rand = mulberry(prev.seed + prev.episodes * 7919);
      let successes = prev.successes, lastSteps = prev.lastSteps, totalSteps = prev.totalSteps;
      for (let ep = 0; ep < n; ep++) {
        let s = { ...START };
        let steps = 0, done = false;
        while (!done && steps < 120) {
          const si = (s.r * GW + s.c) * 4;
          const a = rand() * 100 < eps ? Math.floor(rand() * 4)
            : [0, 1, 2, 3].reduce((best, i) => ((q[si + i] ?? 0) > (q[si + best] ?? 0) ? i : best), 0);
          const out = gwStep(s, a);
          const ni = (out.s.r * GW + out.s.c) * 4;
          const maxNext = out.done ? 0 : Math.max(q[ni] ?? 0, q[ni + 1] ?? 0, q[ni + 2] ?? 0, q[ni + 3] ?? 0);
          q[si + a] = (q[si + a] ?? 0) + 0.5 * (out.reward + 0.9 * maxNext - (q[si + a] ?? 0));
          s = out.s; done = out.done; steps++;
        }
        if (done) successes++;
        lastSteps = steps; totalSteps += steps;
      }
      return { q, episodes: prev.episodes + n, successes, lastSteps, totalSteps, seed: prev.seed };
    });
    setPathStep(0); setPlaying(false);
  };
  const greedyPath = useMemo(() => {
    const path = [{ ...START }];
    let s = { ...START };
    for (let i = 0; i < 30; i++) {
      if (s.r === GOAL.r && s.c === GOAL.c) break;
      const si = (s.r * GW + s.c) * 4;
      const a = [0, 1, 2, 3].reduce((best, j) => ((state.q[si + j] ?? 0) > (state.q[si + best] ?? 0) ? j : best), 0);
      const out = gwStep(s, a);
      if (out.s.r === s.r && out.s.c === s.c) break;
      s = out.s; path.push({ ...s });
    }
    return path;
  }, [state.q]);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setPathStep((v) => {
      if (v >= greedyPath.length - 1) { setPlaying(false); return v; }
      return v + 1;
    }), 420);
    return () => clearInterval(id);
  }, [playing, greedyPath.length]);
  const agent = greedyPath[Math.min(pathStep, greedyPath.length - 1)] ?? START;
  const maxQ = Math.max(1, ...state.q);
  const cellSize = 52;
  const reachedGoal = (greedyPath[greedyPath.length - 1]?.r === GOAL.r) && (greedyPath[greedyPath.length - 1]?.c === GOAL.c);
  return (
    <div>
      <Stage label="Gridworld: cell color is learned Q-value, arrows are the greedy policy, agent walks the learned route to the goal.">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>goal +10 · step −1 · walls block · cell = max Q(s,·), arrow = greedy action · α=0.5, γ=0.9</p>
        <svg viewBox="0 0 460 300" className="w-full h-auto mt-2" aria-hidden>
          {Array.from({ length: GW }, (_, r) => Array.from({ length: GW }, (_, c) => {
            const si = (r * GW + c) * 4;
            const best = Math.max(state.q[si] ?? 0, state.q[si + 1] ?? 0, state.q[si + 2] ?? 0, state.q[si + 3] ?? 0);
            const bestA = [0, 1, 2, 3].reduce((b, j) => ((state.q[si + j] ?? 0) > (state.q[si + b] ?? 0) ? j : b), 0);
            const isWall = WALLS.has(`${r},${c}`);
            const isGoal = r === GOAL.r && c === GOAL.c;
            const heat = Math.max(0, Math.min(1, best / maxQ));
            return (
              <g key={`${r}-${c}`}>
                <rect x={95 + c * cellSize} y={18 + r * cellSize} width={cellSize - 3} height={cellSize - 3} rx={8}
                  fill={isWall ? "rgba(255,255,255,0.16)" : isGoal ? "rgba(52,211,153,0.5)" : `rgba(242,193,78,${0.06 + heat * 0.55})`}
                  stroke={GRID} />
                <text x={95 + c * cellSize + cellSize / 2 - 1} y={18 + r * cellSize + 22} textAnchor="middle"
                  fontSize={15} fill="#eef0f3">
                  {isWall ? "▦" : isGoal ? "★" : state.episodes > 0 ? DIR_ARROWS[bestA] : "·"}
                </text>
                {!isWall && !isGoal && (
                  <text x={95 + c * cellSize + cellSize / 2 - 1} y={18 + r * cellSize + 40} textAnchor="middle"
                    fontSize={10.5} fontFamily="monospace" fill={DIMT}>{best.toFixed(1)}</text>
                )}
              </g>
            );
          }))}
          <circle cx={95 + agent.c * cellSize + cellSize / 2 - 1} cy={18 + agent.r * cellSize + cellSize / 2 - 1}
            r={13} fill={SKY} stroke="#101826" strokeWidth={2.5} className="viz-move" />
          <text x={95 + agent.c * cellSize + cellSize / 2 - 1} y={18 + agent.r * cellSize + cellSize / 2 + 4}
            textAnchor="middle" fontSize={12} fontWeight={700} fill="#101826">A</text>
          <text x={230} y={296} fill={DIMT} fontSize={11.5} fontFamily="monospace" textAnchor="middle">
            {state.episodes === 0 ? "untrained — Q all zero, agent knows nothing"
              : reachedGoal ? `greedy policy reaches ★ in ${greedyPath.length - 1} steps`
              : "greedy policy not reaching goal yet — train more / explore"}
          </text>
        </svg>
        <Readout items={[
          ["episodes", String(state.episodes)],
          ["reached goal", state.episodes ? `${Math.round((state.successes / state.episodes) * 100)}% of episodes` : "—"],
          ["last episode", state.episodes ? `${state.lastSteps} steps` : "—"],
          ["avg steps", state.episodes ? (state.totalSteps / state.episodes).toFixed(1) : "—"],
        ]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Exploration ε" value={eps} min={0} max={80} step={5} onChange={setEps} format={(v) => `${v}%`} />
      </div>
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn primary onClick={() => train(10)}>Train 10 episodes</Btn>
        <Btn primary onClick={() => train(100)}>Train 100 episodes</Btn>
        <Btn onClick={() => { setPathStep(0); setPlaying(true); }} disabled={state.episodes === 0}>▶ Walk greedy policy</Btn>
        <Btn onClick={() => { setState({ q: new Array(GW * GW * 4).fill(0) as number[], episodes: 0, successes: 0, lastSteps: 0, totalSteps: 0, seed: 1234 }); setPathStep(0); setPlaying(false); }}>
          Reset Q-table
        </Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Real Q-learning: every step applies Q += α[r + γ·max Q(s′) − Q]. Value starts at the goal and propagates backward; the heatmap becomes a gradient the greedy policy climbs. Try ε=0 from reset — the agent may never find the goal. Exploration is not optional.</p>
    </div>
  );
}

/* ---------- 6. Mixture of Experts ---------- */
const MOE_TOKENS: { token: string; kind: string; prefs: number[] }[] = [
  { token: "def", kind: "code", prefs: [0.2, 0.1, 2.4, 0.3, 1.5, 0.1, 0.4, 0.2] },
  { token: "bonjour", kind: "french", prefs: [2.2, 0.3, 0.1, 0.2, 0.4, 1.4, 0.2, 0.3] },
  { token: "∫x²dx", kind: "math", prefs: [0.1, 2.3, 0.4, 1.6, 0.2, 0.1, 0.3, 0.2] },
  { token: "return", kind: "code", prefs: [0.3, 0.2, 2.1, 0.2, 1.7, 0.1, 0.3, 0.1] },
  { token: "merci", kind: "french", prefs: [2.0, 0.2, 0.2, 0.3, 0.3, 1.6, 0.1, 0.2] },
  { token: "the", kind: "chat", prefs: [0.8, 0.7, 0.9, 0.8, 0.7, 0.8, 1.9, 1.2] },
  { token: "class", kind: "code", prefs: [0.2, 0.3, 2.5, 0.4, 1.3, 0.2, 0.2, 0.3] },
  { token: "√144", kind: "math", prefs: [0.2, 2.1, 0.3, 1.8, 0.1, 0.2, 0.2, 0.1] },
  { token: "please", kind: "chat", prefs: [0.9, 0.6, 0.7, 0.9, 0.8, 0.7, 2.0, 1.1] },
  { token: "import", kind: "code", prefs: [0.1, 0.2, 2.3, 0.3, 1.6, 0.1, 0.4, 0.2] },
];
const EXPERT_COLORS = [TEAL, SKY, PINK, INDIGO, ORANGE, GREEN, YELLOW, RED];
export function MoeViz() {
  const [idx, setIdx] = useState(0);
  const [loads, setLoads] = useState<number[]>(new Array(8).fill(0) as number[]);
  const [balance, setBalance] = useState(true);
  const [lastRoute, setLastRoute] = useState<{ experts: number[]; gates: number[] } | null>(null);
  const routeMany = (n: number) => {
    let curLoads = [...loads];
    let last: { experts: number[]; gates: number[] } | null = null;
    for (let step = 0; step < n; step++) {
      const tok = MOE_TOKENS[(idx + step) % MOE_TOKENS.length] as typeof MOE_TOKENS[number];
      const total = curLoads.reduce((s, v) => s + v, 0);
      const logits = tok.prefs.map((p, e) => {
        const share = total > 0 ? (curLoads[e] ?? 0) / total : 0;
        // balance loss effect: penalize overloaded experts; without it, rich-get-richer
        return balance ? p - share * 3.2 : p + share * 2.4;
      });
      const order = logits.map((l, e) => ({ l, e })).sort((a, b) => b.l - a.l);
      const top = order.slice(0, 2);
      const exps = top.map((t) => Math.exp(t.l));
      const gateSum = exps.reduce((s, v) => s + v, 0);
      last = { experts: top.map((t) => t.e), gates: exps.map((v) => v / gateSum) };
      curLoads = curLoads.map((v, e) => v + (top.some((t) => t.e === e) ? 1 : 0));
    }
    setLastRoute(last);
    setLoads(curLoads);
    setIdx((v) => v + n);
  };
  const routeNext = () => routeMany(1);
  const routed = loads.reduce((s, v) => s + v, 0);
  const maxLoad = Math.max(1, ...loads);
  const current = MOE_TOKENS[idx % MOE_TOKENS.length] as typeof MOE_TOKENS[number];
  const prev = idx > 0 ? MOE_TOKENS[(idx - 1) % MOE_TOKENS.length] as typeof MOE_TOKENS[number] : null;
  return (
    <div>
      <Stage label="Router sends each token to its top-2 of 8 experts; expert load bars show balance or collapse.">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>8 experts · top-k=2 per token · experts specialize by token kind</p>
        <div className="flex flex-wrap items-center gap-2 mt-3 font-mono2 text-sm">
          <span style={{ color: DIMT }}>next token:</span>
          <span className="px-3 py-1.5 rounded-lg border" style={{ borderColor: YELLOW, color: YELLOW }}>“{current.token}”</span>
          <span style={{ color: DIMT }}>({current.kind})</span>
          {prev && lastRoute && (
            <span style={{ color: DIMT }}>
              last: “{prev.token}” → {lastRoute.experts.map((e, i) => `E${e + 1} (${((lastRoute.gates[i] ?? 0) * 100).toFixed(0)}%)`).join(" + ")}
            </span>
          )}
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 mt-4">
          {loads.map((load, e) => {
            const active = lastRoute?.experts.includes(e) ?? false;
            return (
              <div key={e} className="rounded-2xl border p-3 viz-move"
                style={{
                  borderColor: active ? EXPERT_COLORS[e] : "rgba(255,255,255,0.14)",
                  background: active ? "rgba(255,255,255,0.07)" : "transparent",
                  boxShadow: active ? `0 0 0 2px ${EXPERT_COLORS[e]}` : "none",
                }}>
                <p className="font-mono2 text-sm font-semibold" style={{ color: EXPERT_COLORS[e] }}>Expert {e + 1}{active ? " ●" : ""}</p>
                <div className="h-2.5 rounded-full bg-white/10 overflow-hidden mt-2">
                  <div className="h-2.5 rounded-full viz-move" style={{ width: `${(load / maxLoad) * 100}%`, background: EXPERT_COLORS[e] }} />
                </div>
                <p className="font-mono2 text-xs mt-1.5" style={{ color: DIMT }}>{load} tokens{routed ? ` · ${Math.round((load / routed) * 100)}%` : ""}</p>
              </div>
            );
          })}
        </div>
        <Readout items={[
          ["tokens routed", String(idx)],
          ["balance loss", balance ? "ON — overloaded experts penalized" : "OFF — rich get richer"],
          ["params", "47B total · ~13B active/token (Mixtral-style)"],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary onClick={routeNext}>Route next token →</Btn>
        <Btn onClick={() => routeMany(10)}>Route 10 tokens</Btn>
        <Btn pressed={balance} primary={balance} onClick={() => setBalance(!balance)}>
          Balance loss: {balance ? "on" : "off"}
        </Btn>
        <Btn onClick={() => { setLoads(new Array(8).fill(0) as number[]); setIdx(0); setLastRoute(null); }}>Reset loads</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Code tokens flock to E3/E5, French to E1/E6, math to E2/E4 — specialization emerges from routing alone. Turn balance loss off, reset, and route 10+ tokens: popular experts attract even more (router collapse) while others starve. Capacity lives in total params; speed pays only for the active top-2.</p>
    </div>
  );
}

/* ---------- 7. Speculative decoding ---------- */
interface DraftTok { tok: string; pDraft: number; pTarget: number; coin: number; corrected?: string }
const SPEC_ROUNDS: DraftTok[][] = [
  [
    { tok: " Paris", pDraft: 0.9, pTarget: 0.93, coin: 0.4 },
    { tok: ",", pDraft: 0.8, pTarget: 0.85, coin: 0.2 },
    { tok: " known", pDraft: 0.6, pTarget: 0.3, coin: 0.72, corrected: " which" },
    { tok: " for", pDraft: 0.7, pTarget: 0.75, coin: 0.1 },
  ],
  [
    { tok: " is", pDraft: 0.85, pTarget: 0.88, coin: 0.3 },
    { tok: " famous", pDraft: 0.55, pTarget: 0.6, coin: 0.5 },
    { tok: " for", pDraft: 0.9, pTarget: 0.92, coin: 0.1 },
    { tok: " the", pDraft: 0.88, pTarget: 0.9, coin: 0.6 },
  ],
  [
    { tok: " Eiffel", pDraft: 0.7, pTarget: 0.82, coin: 0.2 },
    { tok: " Tower", pDraft: 0.95, pTarget: 0.97, coin: 0.4 },
    { tok: " and", pDraft: 0.5, pTarget: 0.25, coin: 0.8, corrected: "." },
    { tok: " more", pDraft: 0.6, pTarget: 0.65, coin: 0.3 },
  ],
  [
    { tok: " It", pDraft: 0.65, pTarget: 0.7, coin: 0.5 },
    { tok: " was", pDraft: 0.9, pTarget: 0.91, coin: 0.2 },
    { tok: " built", pDraft: 0.8, pTarget: 0.84, coin: 0.7 },
    { tok: " in", pDraft: 0.92, pTarget: 0.94, coin: 0.1 },
  ],
];
export function SpeculativeViz() {
  const [round, setRound] = useState(0);
  const [history, setHistory] = useState<{ text: string; kind: "accepted" | "corrected" | "bonus" }[]>([
    { text: "The capital of France is", kind: "bonus" },
  ]);
  const [stats, setStats] = useState({ passes: 0, tokens: 0, drafted: 0, accepted: 0 });
  const [lastDetail, setLastDetail] = useState<DraftTok[] | null>(null);
  const [lastOutcome, setLastOutcome] = useState<boolean[]>([]);
  const stepRound = () => {
    const drafts = SPEC_ROUNDS[round % SPEC_ROUNDS.length] as DraftTok[];
    const outcome: boolean[] = [];
    const newTokens: { text: string; kind: "accepted" | "corrected" | "bonus" }[] = [];
    let accepted = 0, rejected = false;
    for (const d of drafts) {
      if (rejected) { outcome.push(false); continue; }
      const acceptProb = Math.min(1, d.pTarget / d.pDraft);
      if (d.coin < acceptProb) {
        outcome.push(true); accepted++;
        newTokens.push({ text: d.tok, kind: "accepted" });
      } else {
        outcome.push(false); rejected = true;
        newTokens.push({ text: d.corrected ?? " …", kind: "corrected" });
      }
    }
    if (!rejected) newTokens.push({ text: " (bonus)", kind: "bonus" });
    setHistory((h) => [...h, ...newTokens]);
    setStats((s) => ({
      passes: s.passes + 1,
      tokens: s.tokens + newTokens.length,
      drafted: s.drafted + drafts.length,
      accepted: s.accepted + accepted,
    }));
    setLastDetail(drafts);
    setLastOutcome(outcome);
    setRound((r) => r + 1);
  };
  const reset = () => {
    setRound(0);
    setHistory([{ text: "The capital of France is", kind: "bonus" }]);
    setStats({ passes: 0, tokens: 0, drafted: 0, accepted: 0 });
    setLastDetail(null); setLastOutcome([]);
  };
  const speedup = stats.passes ? stats.tokens / stats.passes : 0;
  return (
    <div>
      <Stage label="Draft model proposes 4 tokens, target model verifies in one pass, tokens accepted or rejected by probability ratio.">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>draft proposes 4 → target verifies all 4 in ONE pass → accept with prob min(1, p_target/p_draft)</p>
        <div className="mt-3.5 leading-[2.1] text-[15px]" aria-live="polite">
          {history.map((t, i) => (
            <span key={i} className="token-chip inline-block px-1.5 py-0.5 rounded-md mr-0.5 font-mono2 text-sm"
              style={{
                background: t.kind === "accepted" ? "rgba(52,211,153,0.18)" : t.kind === "corrected" ? "rgba(242,193,78,0.2)" : "rgba(255,255,255,0.07)",
                color: t.kind === "accepted" ? GREEN : t.kind === "corrected" ? YELLOW : "#eef0f3",
                border: `1px solid ${t.kind === "accepted" ? GREEN : t.kind === "corrected" ? YELLOW : "rgba(255,255,255,0.15)"}`,
              }}>{t.text}</span>
          ))}
        </div>
        {lastDetail && (
          <div className="mt-4 space-y-1.5">
            {lastDetail.map((d, i) => {
              const acceptProb = Math.min(1, d.pTarget / d.pDraft);
              const wasRejectedBefore = lastOutcome.slice(0, i).some((o, j) => !o && lastDetail[j] !== undefined && j < i && (lastOutcome[j] === false) && j === lastOutcome.findIndex((x) => !x));
              return (
                <div key={i} className="flex flex-wrap items-center gap-x-3 gap-y-0.5 font-mono2 text-[13px]">
                  <span className="w-24" style={{ color: lastOutcome[i] ? GREEN : RED }}>
                    {lastOutcome[i] ? "✓ accept" : "✗ reject"} “{d.tok.trim()}”
                  </span>
                  <span style={{ color: DIMT }}>p_draft {d.pDraft.toFixed(2)} · p_target {d.pTarget.toFixed(2)} · accept prob {acceptProb.toFixed(2)} · coin {d.coin.toFixed(2)}</span>
                  {!lastOutcome[i] && !wasRejectedBefore && d.corrected && (
                    <span style={{ color: YELLOW }}>→ resampled “{d.corrected.trim()}”, rest discarded</span>
                  )}
                  {!lastOutcome[i] && wasRejectedBefore && <span style={{ color: DIMT }}>(discarded)</span>}
                </div>
              );
            })}
          </div>
        )}
        <Readout items={[
          ["target passes", String(stats.passes)],
          ["tokens produced", String(stats.tokens)],
          ["acceptance rate", stats.drafted ? `${Math.round((stats.accepted / stats.drafted) * 100)}%` : "—"],
          ["speedup vs 1-by-1", stats.passes ? `${speedup.toFixed(2)}×` : "—"],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary onClick={stepRound}>Run one speculative round (draft 4 → verify)</Btn>
        <Btn onClick={reset}>Reset</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Each round costs one expensive target pass but yields 2–5 tokens (accepted drafts + corrected/bonus token). The accept/resample rule is rejection sampling, so the output distribution is provably identical to the target model alone — speculation buys speed, never trades quality. Green = accepted draft, yellow = corrected resample.</p>
    </div>
  );
}

/* ---------- 8. GQA / MQA & long context ---------- */
export function GqaViz() {
  const [mode, setMode] = useState<"MHA" | "GQA" | "MQA">("GQA");
  const [ctxIdx, setCtxIdx] = useState(3);
  const contexts = [1024, 4096, 8192, 32768, 131072, 524288];
  const ctx = contexts[ctxIdx] ?? 8192;
  const kvHeads = mode === "MHA" ? 32 : mode === "GQA" ? 8 : 1;
  const kvGB = (2 * 32 * kvHeads * 128 * ctx * 2) / 1e9;
  const mhaGB = (2 * 32 * 32 * 128 * ctx * 2) / 1e9;
  const trainedCtx = 8192;
  const ropeScale = Math.max(1, ctx / trainedCtx);
  return (
    <div>
      <Stage label="Query heads grouped onto fewer shared KV heads; KV cache size grows with context length.">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>32 query heads · 32 layers · head_dim 128 · FP16 cache — who shares K/V?</p>
        <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-3 mt-4">
          <div>
            <p className="font-mono2 text-xs mb-2" style={{ color: SKY }}>Q heads (32, current token only)</p>
            <div className="grid grid-cols-8 gap-1">
              {Array.from({ length: 32 }, (_, i) => (
                <span key={i} className="h-4 rounded" style={{ background: SKY, opacity: 0.35 + (i % 8) * 0.08 }} />
              ))}
            </div>
          </div>
          <span aria-hidden className="text-xl" style={{ color: DIMT }}>→</span>
          <div>
            <p className="font-mono2 text-xs mb-2" style={{ color: YELLOW }}>KV heads ({kvHeads}, cached for every token)</p>
            <div className="grid grid-cols-8 gap-1">
              {Array.from({ length: 32 }, (_, i) => (
                <span key={i} className="h-4 rounded viz-move"
                  style={{ background: i < kvHeads ? YELLOW : "rgba(255,255,255,0.07)", opacity: i < kvHeads ? 0.95 : 1 }} />
              ))}
            </div>
          </div>
        </div>
        <div className="space-y-1.5 mt-5">
          <Bar label={`KV cache (${mode})`} v={kvGB} max={Math.max(mhaGB, 0.01)} color={YELLOW}
            text={kvGB >= 1 ? `${kvGB.toFixed(1)} GB` : `${(kvGB * 1024).toFixed(0)} MB`} />
          <Bar label="KV cache (MHA baseline)" v={mhaGB} max={Math.max(mhaGB, 0.01)} color={PINK}
            text={mhaGB >= 1 ? `${mhaGB.toFixed(1)} GB` : `${(mhaGB * 1024).toFixed(0)} MB`} />
          <Bar label="Model weights (8B FP16)" v={16} max={Math.max(mhaGB, 16)} color={TEAL} text="16 GB" />
        </div>
        <Readout items={[
          ["mode", mode === "MHA" ? "MHA: 32 KV heads" : mode === "GQA" ? "GQA: groups of 4 share KV" : "MQA: 1 shared KV head"],
          ["context", ctx >= 1024 ? `${ctx / 1024}k tokens` : `${ctx}`],
          ["cache saving vs MHA", `${(mhaGB / Math.max(kvGB, 1e-9)).toFixed(0)}×`],
          ["RoPE scaling needed", ropeScale > 1 ? `${ropeScale.toFixed(0)}× beyond 8k training (NTK/YaRN)` : "none (within training length)"],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Attention variant">
        {(["MHA", "GQA", "MQA"] as const).map((m) => (
          <Btn key={m} pressed={mode === m} primary={mode === m} onClick={() => setMode(m)}>{m}</Btn>
        ))}
      </div>
      <div className="mt-1">
        <Slider label="Context length" value={ctxIdx} min={0} max={contexts.length - 1} step={1} onChange={setCtxIdx}
          format={(v) => `${(contexts[v] ?? 0) / 1024}k`} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Only K/V are cached, so sharing them is pure saving: GQA (8 KV heads) cuts cache 4× at near-MHA quality — the modern default (Llama, Mistral). Slide context to 128k+: even GQA cache rivals the 16 GB weights, which is why long-context serving is memory engineering, and RoPE frequencies must be stretched (NTK/YaRN) beyond training length.</p>
    </div>
  );
}

/* ---------- 9. Structured outputs & function calling ---------- */
export function StructuredViz() {
  const [fields, setFields] = useState({ city: true, temp: true, condition: true, humidity: false });
  const [constrained, setConstrained] = useState(true);
  const [step, setStep] = useState(0);
  const [variant, setVariant] = useState(0);
  const tokens: { text: string; forced: boolean }[] = useMemo(() => {
    if (!constrained) {
      const bad = [
        ["Sure!", " Here is the weather:", " {city: Pune,", " temp: 31C,", " condition: sunny}", " hope that helps!"],
        ["```json", " {\"city\": \"Pune\",", " \"temp_c\": \"31\",", " \"condition\": \"Sunny\",}", " ```"],
        ["{\"city\": \"Pune\",", " \"temperature\": 31,", " \"condition\": \"sunny\"}"],
      ];
      return (bad[variant % bad.length] as string[]).map((text) => ({ text, forced: false }));
    }
    const t: { text: string; forced: boolean }[] = [{ text: "{", forced: true }];
    const parts: { key: string; value: string }[] = [];
    if (fields.city) parts.push({ key: "\"city\": ", value: "\"Pune\"" });
    if (fields.temp) parts.push({ key: "\"temp_c\": ", value: "31" });
    if (fields.condition) parts.push({ key: "\"condition\": ", value: "\"sunny\"" });
    if (fields.humidity) parts.push({ key: "\"humidity_pct\": ", value: "42" });
    parts.forEach((p, i) => {
      t.push({ text: (i > 0 ? ", " : "") + p.key, forced: true });
      t.push({ text: p.value, forced: false });
    });
    t.push({ text: "}", forced: true });
    return t;
  }, [constrained, fields, variant]);
  const done = step >= tokens.length;
  const toggle = (k: keyof typeof fields) => { setFields((f) => ({ ...f, [k]: !f[k] })); setStep(0); };
  const failReasons = [
    "prose around JSON · unquoted keys · temp is not a number → json.loads crashes",
    "markdown fences · temp_c is a string · trailing comma · enum case mismatch",
    "valid JSON but wrong field name (temperature ≠ temp_c) → schema validation fails",
  ];
  return (
    <div>
      <Stage label="Schema-constrained decoding forces structural tokens and frees only values; unconstrained output breaks parsing.">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>
          schema: {"{"}{[fields.city && "city: string", fields.temp && "temp_c: number", fields.condition && "condition: enum[sunny|rainy|cloudy]", fields.humidity && "humidity_pct: number"].filter(Boolean).join(", ")}{"}"}
        </p>
        <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Schema fields">
          {(Object.keys(fields) as (keyof typeof fields)[]).map((k) => (
            <button key={k} type="button" aria-pressed={fields[k]} onClick={() => toggle(k)}
              className="px-3 py-2 rounded-full font-mono2 text-xs min-h-[40px]"
              style={{
                background: fields[k] ? YELLOW : "rgba(255,255,255,0.08)",
                color: fields[k] ? "#101826" : "#eef0f3", fontWeight: fields[k] ? 700 : 400,
              }}>
              {fields[k] ? "✓ " : "+ "}{k}
            </button>
          ))}
        </div>
        <div className="mt-4 rounded-2xl border border-white/15 p-4 min-h-[92px]" aria-live="polite">
          <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
            {constrained ? "constrained decoding — amber = forced by grammar, teal = model chooses value" : "unconstrained — model writes whatever it likes"}
          </p>
          <p className="font-mono2 text-[15px] leading-[1.9] break-all">
            {tokens.slice(0, step).map((t, i) => (
              <span key={i} className="token-chip inline-block px-1 rounded"
                style={{
                  background: t.forced ? "rgba(242,193,78,0.18)" : "rgba(45,212,191,0.16)",
                  color: t.forced ? YELLOW : TEAL,
                }}>{t.text}</span>
            ))}
            {!done && <span aria-hidden className="animate-pulse">▍</span>}
            {step === 0 && <span style={{ color: DIMT }}>press Generate…</span>}
          </p>
        </div>
        {done && (
          <p role="status" className="mt-3 font-mono2 text-sm" style={{ color: constrained ? GREEN : RED }}>
            {constrained
              ? "✓ schema validation PASSED — parseable, typed, enum-valid by construction"
              : `✗ validation FAILED — ${failReasons[variant % failReasons.length]}`}
          </p>
        )}
        <Readout items={[
          ["mode", constrained ? "structured outputs (grammar-masked)" : "prompt-and-pray"],
          ["tokens", `${Math.min(step, tokens.length)} / ${tokens.length}`],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary disabled={done} onClick={() => setStep((s) => Math.min(tokens.length, s + 1))}>Generate next token</Btn>
        <Btn primary onClick={() => setStep(tokens.length)}>Generate all</Btn>
        <Btn pressed={constrained} primary={constrained} onClick={() => { setConstrained(!constrained); setStep(0); if (constrained) setVariant((v) => v + 1); }}>
          Constrained: {constrained ? "on" : "off"}
        </Btn>
        <Btn onClick={() => setStep(0)}>Reset</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">The schema compiles to a grammar: structural tokens are forced, value tokens are the model's free choice, and anything schema-invalid has its logit masked to −∞. Function calling is the same contract — the model emits {"{name, arguments}"}, your code validates and executes. Shape is guaranteed; truth still needs your checks.</p>
    </div>
  );
}

/* ---------- 10. Object detection (YOLO) & NMS ---------- */
interface Box { x: number; y: number; w: number; h: number; cls: string; conf: number; color: string }
const PRED_BOXES: Box[] = [
  { x: 60, y: 150, w: 170, h: 85, cls: "car", conf: 0.92, color: SKY },
  { x: 72, y: 158, w: 165, h: 82, cls: "car", conf: 0.88, color: SKY },
  { x: 48, y: 142, w: 180, h: 92, cls: "car", conf: 0.71, color: SKY },
  { x: 300, y: 175, w: 95, h: 60, cls: "dog", conf: 0.86, color: ORANGE },
  { x: 308, y: 182, w: 90, h: 56, cls: "dog", conf: 0.64, color: ORANGE },
  { x: 330, y: 55, w: 52, h: 115, cls: "person", conf: 0.78, color: GREEN },
  { x: 120, y: 60, w: 70, h: 45, cls: "car", conf: 0.18, color: PINK },
];
function iou(a: Box, b: Box): number {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}
export function YoloViz() {
  const [iouThresh, setIouThresh] = useState(50);
  const [confThresh, setConfThresh] = useState(25);
  const [nmsStep, setNmsStep] = useState(0);
  const [showMasks, setShowMasks] = useState(false);
  const candidates = useMemo(
    () => PRED_BOXES.filter((b) => b.conf * 100 >= confThresh).sort((a, b) => b.conf - a.conf),
    [confThresh],
  );
  // NMS trace: list of decisions in order
  const trace = useMemo(() => {
    const kept: Box[] = [];
    const decisions: { box: Box; kept: boolean; reason: string }[] = [];
    for (const box of candidates) {
      const clash = kept.find((k) => k.cls === box.cls && iou(k, box) > iouThresh / 100);
      if (clash) {
        decisions.push({ box, kept: false, reason: `IoU ${iou(clash, box).toFixed(2)} with kept ${clash.cls} ${clash.conf.toFixed(2)} > ${(iouThresh / 100).toFixed(2)} → suppressed` });
      } else {
        kept.push(box);
        decisions.push({ box, kept: true, reason: `highest remaining confidence → kept` });
      }
    }
    return decisions;
  }, [candidates, iouThresh]);
  const decided = trace.slice(0, nmsStep);
  const keptSoFar = decided.filter((d) => d.kept).map((d) => d.box);
  const suppressedSoFar = new Set(decided.filter((d) => !d.kept).map((d) => d.box));
  const finalKept = trace.filter((d) => d.kept).length;
  return (
    <div>
      <Stage label="Street scene with predicted boxes; NMS keeps the best box per object and suppresses overlapping duplicates by IoU.">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>YOLO raw predictions → confidence filter → NMS by IoU · step through the cleanup</p>
        <svg viewBox="0 0 460 285" className="w-full h-auto mt-2" aria-hidden>
          <rect x={20} y={25} width={420} height={215} rx={10} fill="rgba(125,211,252,0.07)" stroke={GRID} />
          <rect x={20} y={205} width={420} height={35} fill="rgba(255,255,255,0.06)" />
          {[0, 1, 2, 3, 4, 5].map((i) => (
            <rect key={i} x={45 + i * 68} y={220} width={34} height={5} fill="rgba(242,193,78,0.5)" />
          ))}
          {/* simple scene silhouettes */}
          <g fill="rgba(238,240,243,0.28)">
            <rect x={75} y={185} width={140} height={42} rx={12} />
            <path d="M105 185 L128 158 L185 158 L205 185 Z" />
            <circle cx={105} cy={230} r={13} /><circle cx={190} cy={230} r={13} />
            <ellipse cx={345} cy={208} rx={42} ry={22} />
            <circle cx={388} cy={192} r={15} />
            <rect x={312} y={222} width={8} height={20} /><rect x={368} y={222} width={8} height={20} />
            <circle cx={356} cy={72} r={14} />
            <rect x={346} y={86} width={20} height={52} rx={8} />
            <rect x={346} y={136} width={8} height={40} /><rect x={359} y={136} width={8} height={40} />
          </g>
          {showMasks && (
            <g opacity={0.4}>
              <path d="M75 227 L75 195 Q75 185 95 183 L120 155 L188 155 L212 183 Q218 190 215 227 L203 227 A14 14 0 0 0 118 227 L118 227 A14 14 0 0 0 90 227 Z" fill={SKY} />
              <ellipse cx={345} cy={208} rx={46} ry={26} fill={ORANGE} />
              <circle cx={388} cy={192} r={17} fill={ORANGE} />
              <rect x={342} y={56} width={28} height={122} rx={14} fill={GREEN} />
            </g>
          )}
          {candidates.map((b, i) => {
            const isKept = keptSoFar.includes(b);
            const isSuppressed = suppressedSoFar.has(b);
            const decidedYet = isKept || isSuppressed;
            return (
              <g key={i} opacity={isSuppressed ? 0.22 : 1} className="viz-move">
                <rect x={b.x} y={b.y} width={b.w} height={b.h} rx={4} fill="none"
                  stroke={isSuppressed ? RED : b.color} strokeWidth={isKept ? 3.2 : 1.8}
                  strokeDasharray={decidedYet ? undefined : "6 4"} />
                <text x={b.x + 4} y={b.y - 5} fontSize={11.5} fontFamily="monospace" fontWeight={700}
                  fill={isSuppressed ? RED : b.color}>
                  {b.cls} {b.conf.toFixed(2)}{isKept ? " ✓" : isSuppressed ? " ✗" : ""}
                </text>
              </g>
            );
          })}
          <text x={230} y={272} fill={DIMT} fontSize={11.5} fontFamily="monospace" textAnchor="middle">
            {nmsStep === 0 ? `${candidates.length} candidate boxes (dashed = undecided)`
              : nmsStep < trace.length ? `decided ${nmsStep}/${trace.length} — kept ${keptSoFar.length}, suppressed ${suppressedSoFar.size}`
              : `NMS done: ${finalKept} objects kept, ${trace.length - finalKept} duplicates suppressed`}
          </text>
        </svg>
        {nmsStep > 0 && trace[nmsStep - 1] && (
          <p role="status" className="font-mono2 text-[13px] mt-1" style={{ color: trace[nmsStep - 1]?.kept ? GREEN : RED }}>
            {trace[nmsStep - 1]?.box.cls} {trace[nmsStep - 1]?.box.conf.toFixed(2)}: {trace[nmsStep - 1]?.reason}
          </p>
        )}
        <Readout items={[
          ["IoU(car 0.92, car 0.88)", iou(PRED_BOXES[0] as Box, PRED_BOXES[1] as Box).toFixed(2)],
          ["candidates", String(candidates.length)],
          ["final objects", nmsStep >= trace.length ? String(finalKept) : "run NMS"],
        ]} />
      </Stage>
      <div className="mt-2">
        <Slider label="NMS IoU threshold" value={iouThresh} min={10} max={90} step={5}
          onChange={(v) => { setIouThresh(v); setNmsStep(0); }} format={(v) => (v / 100).toFixed(2)} />
        <Slider label="Confidence threshold" value={confThresh} min={10} max={90} step={5}
          onChange={(v) => { setConfThresh(v); setNmsStep(0); }} format={(v) => (v / 100).toFixed(2)} />
      </div>
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn primary disabled={nmsStep >= trace.length} onClick={() => setNmsStep((s) => Math.min(trace.length, s + 1))}>
          Step NMS
        </Btn>
        <Btn primary onClick={() => setNmsStep(trace.length)}>Run full NMS</Btn>
        <Btn pressed={showMasks} primary={showMasks} onClick={() => setShowMasks(!showMasks)}>
          Segmentation masks: {showMasks ? "on" : "off"}
        </Btn>
        <Btn onClick={() => setNmsStep(0)}>Reset NMS</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">YOLO predicts many overlapping boxes in one pass; NMS sorts by confidence, keeps the best, and suppresses same-class boxes with IoU above the threshold. Raise IoU to 0.90 and duplicates survive; drop confidence to 0.10 and a phantom car appears in the sky. Masks show instance segmentation — pixels, not just boxes.</p>
    </div>
  );
}

export const VIZ7: Record<string, () => React.ReactElement> = {
  "ml-derivative-partial-derivative": CalculusViz,
  "ml-eigenvalues-eigenvectors": EigenSvdViz,
  "ml-anomaly-detection": AnomalyViz,
  "ml-text-features-tf-idf": TfidfViz,
  "ml-reinforcement-learning-overview": QLearningViz,
  "ai-mixture-of-experts-moe-router": MoeViz,
  "ai-speculative-decoding": SpeculativeViz,
  "ai-grouped-query-attention-gqa-mqa": GqaViz,
  "ai-structured-output-json-mode": StructuredViz,
  "ai-object-detection-yolo-overview": YoloViz,
};
