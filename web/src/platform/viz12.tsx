"use client";

// Batch 12 interactive visualizations. Simulations compute real values
// (EM for a Gaussian mixture, spectral embedding via Jacobi eigendecomposition
// of the normalized Laplacian, pinball-loss quantile fits, split-conformal
// calibration, Laplace mechanism, task-vector arithmetic, forgetting matrix,
// green-list watermark z-score, early-exit sample simulation, needle heatmap).
import { useMemo, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";
const GREEN = "#34d399"; const SKY = "#7dd3fc"; const RED = "#f87171";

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
function mulberry(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function gauss(rng: () => number) {
  let u = 0; while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));

/* ---------- 1. EM Algorithm & Gaussian Mixtures ---------- */
const EM_COLORS = [TEAL, PINK, YELLOW];
const EM_RGB: [number, number, number][] = [[45, 212, 191], [244, 114, 182], [242, 193, 78]];
interface EmState { means: [number, number][]; covs: [number, number, number][]; weights: number[]; resp: number[][]; ll: number }
const EM_PTS: [number, number][] = (() => {
  const rng = mulberry(42);
  const centers: [number, number, number, number][] = [[-2.2, 1.4, 0.75, 0.45], [0.4, -1.5, 1.0, 0.55], [2.4, 1.6, 0.6, 0.8]];
  const pts: [number, number][] = [];
  centers.forEach(([cx, cy, sx, sy], ci) => {
    const n = [34, 40, 26][ci] ?? 30;
    for (let i = 0; i < n; i++) pts.push([cx + gauss(rng) * sx, cy + gauss(rng) * sy]);
  });
  return pts;
})();
function emRun(iters: number): EmState[] {
  const K = 3;
  let means: [number, number][] = [[-0.5, 0.2], [0.8, 0.6], [0.1, -0.4]];
  let covs: [number, number, number][] = [[2.2, 0, 2.2], [2.2, 0, 2.2], [2.2, 0, 2.2]];
  let weights = [1 / 3, 1 / 3, 1 / 3];
  const states: EmState[] = [];
  const density = (p: [number, number], k: number) => {
    const [mx, my] = means[k] ?? [0, 0];
    const [a, b, c] = covs[k] ?? [1, 0, 1];
    const det = Math.max(1e-6, a * c - b * b);
    const dx = p[0] - mx; const dy = p[1] - my;
    const q = (c * dx * dx - 2 * b * dx * dy + a * dy * dy) / det;
    return Math.exp(-0.5 * q) / (2 * Math.PI * Math.sqrt(det));
  };
  for (let it = 0; it <= iters; it++) {
    // E-step
    let ll = 0;
    const resp = EM_PTS.map((p) => {
      const raw = Array.from({ length: K }, (_, k) => (weights[k] ?? 0) * density(p, k));
      const tot = raw.reduce((s, v) => s + v, 0) || 1e-12;
      ll += Math.log(tot);
      return raw.map((v) => v / tot);
    });
    states.push({ means: means.map((m) => [...m] as [number, number]), covs: covs.map((c) => [...c] as [number, number, number]), weights: [...weights], resp, ll });
    if (it === iters) break;
    // M-step
    const Nk = Array.from({ length: K }, (_, k) => resp.reduce((s, r) => s + (r[k] ?? 0), 0));
    weights = Nk.map((v) => v / EM_PTS.length);
    means = means.map((_, k) => {
      const nk = Math.max(1e-6, Nk[k] ?? 1);
      return [
        EM_PTS.reduce((s, p, i) => s + (resp[i]?.[k] ?? 0) * p[0], 0) / nk,
        EM_PTS.reduce((s, p, i) => s + (resp[i]?.[k] ?? 0) * p[1], 0) / nk,
      ] as [number, number];
    });
    covs = covs.map((_, k) => {
      const nk = Math.max(1e-6, Nk[k] ?? 1);
      const [mx, my] = means[k] ?? [0, 0];
      let a = 0; let b = 0; let c = 0;
      EM_PTS.forEach((p, i) => {
        const r = resp[i]?.[k] ?? 0; const dx = p[0] - mx; const dy = p[1] - my;
        a += r * dx * dx; b += r * dx * dy; c += r * dy * dy;
      });
      return [a / nk + 0.02, b / nk, c / nk + 0.02] as [number, number, number];
    });
  }
  return states;
}
export function EmViz() {
  const states = useMemo(() => emRun(24), []);
  const [iter, setIter] = useState(0);
  const st = states[iter] ?? states[0];
  if (!st) return <div />;
  const X = (x: number) => 30 + ((x + 4.6) / 9.2) * 440;
  const Y = (y: number) => 300 - ((y + 3.6) / 7.2) * 280;
  const sx = 440 / 9.2; const sy = 280 / 7.2;
  const mix = (r: number[]) => {
    const c = [0, 1, 2].map((ch) => Math.round(r.reduce((s, v, k) => s + v * (EM_RGB[k]?.[ch] ?? 0), 0)));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  };
  const llMin = states[0]?.ll ?? 0; const llMax = states[states.length - 1]?.ll ?? 1;
  const llPath = states.map((s, i) => `${i === 0 ? "M" : "L"}${(520 + (i / 24) * 150).toFixed(1)},${(150 - ((s.ll - llMin) / (llMax - llMin)) * 110).toFixed(1)}`).join(" ");
  return (
    <div>
      <Stage label="EM iterations: soft responsibilities color each point, component ellipses move and shrink, log-likelihood climbs and plateaus">
        <svg viewBox="0 0 700 330" className="w-full h-auto" aria-hidden>
          {st.covs.map((cov, k) => {
            const [a, b, c] = cov;
            const tr = a + c; const det = a * c - b * b;
            const disc = Math.sqrt(Math.max(0, (tr / 2) ** 2 - det));
            const l1 = tr / 2 + disc; const l2 = Math.max(0.001, tr / 2 - disc);
            const ang = Math.atan2(l1 - a, b || 1e-9) * 180 / Math.PI;
            const [mx, my] = st.means[k] ?? [0, 0];
            return (
              <g key={k}>
                {[2, 1].map((m) => (
                  <ellipse key={m} cx={X(mx)} cy={Y(my)} rx={m * Math.sqrt(l1) * sx} ry={m * Math.sqrt(l2) * sy}
                    transform={`rotate(${-ang} ${X(mx)} ${Y(my)})`}
                    fill={EM_COLORS[k]} fillOpacity={m === 1 ? 0.16 : 0.06} stroke={EM_COLORS[k]} strokeOpacity={0.75} strokeWidth={1.4} />
                ))}
                <circle cx={X(mx)} cy={Y(my)} r={5} fill={EM_COLORS[k]} stroke="#0b0d11" strokeWidth={1.5} />
                <text x={X(mx) + 10} y={Y(my) - 8} fontSize={12} fill={EM_COLORS[k]} fontFamily="IBM Plex Mono">μ{k + 1} π={(st.weights[k] ?? 0).toFixed(2)}</text>
              </g>
            );
          })}
          {EM_PTS.map((p, i) => (
            <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={4} fill={mix(st.resp[i] ?? [1, 0, 0])} fillOpacity={0.9} />
          ))}
          <text x={520} y={28} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">log-likelihood</text>
          <path d={llPath} fill="none" stroke={GRID} strokeWidth={2} />
          <path d={states.slice(0, iter + 1).map((s, i) => `${i === 0 ? "M" : "L"}${(520 + (i / 24) * 150).toFixed(1)},${(150 - ((s.ll - llMin) / (llMax - llMin)) * 110).toFixed(1)}`).join(" ")}
            fill="none" stroke={GREEN} strokeWidth={2.5} />
          <circle cx={520 + (iter / 24) * 150} cy={150 - ((st.ll - llMin) / (llMax - llMin)) * 110} r={4.5} fill={GREEN} />
          <text x={520} y={185} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">point color = responsibilities</text>
          <text x={520} y={205} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">r = [0.7, 0.3, 0] → blended</text>
          <text x={520} y={240} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">E-step: soft-assign</text>
          <text x={520} y={260} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">M-step: weighted refit</text>
          <text x={520} y={290} fontSize={12} fill={YELLOW} fontFamily="IBM Plex Mono">LL never decreases</text>
        </svg>
        <Readout items={[
          ["iteration", `${iter} / 24`],
          ["log-likelihood", st.ll.toFixed(1)],
          ["weights π", st.weights.map((w) => w.toFixed(2)).join(" / ")],
          ["means", st.means.map((m) => `(${m[0].toFixed(1)},${m[1].toFixed(1)})`).join(" ")],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="EM iteration" value={iter} min={0} max={24} step={1} onChange={setIter} format={(v) => `${v}`} />
        <div className="flex flex-wrap gap-2">
          <Btn primary onClick={() => setIter((v) => Math.min(24, v + 1))} disabled={iter >= 24}>Run one E+M step →</Btn>
          <Btn onClick={() => setIter(24)}>Converge</Btn>
          <Btn onClick={() => setIter(0)}>Reset (bad init)</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 2. Spectral Clustering ---------- */
const MOONS: [number, number][] = (() => {
  const rng = mulberry(7);
  const pts: [number, number][] = [];
  for (let i = 0; i < 34; i++) {
    const t = (i / 33) * Math.PI;
    pts.push([Math.cos(t) + gauss(rng) * 0.05, Math.sin(t) * 0.85 + gauss(rng) * 0.05]);
  }
  for (let i = 0; i < 34; i++) {
    const t = (i / 33) * Math.PI;
    pts.push([1 - Math.cos(t) + gauss(rng) * 0.05, 0.4 - Math.sin(t) * 0.85 + gauss(rng) * 0.05]);
  }
  return pts;
})();
function jacobiEig(Ain: number[][]): { values: number[]; vectors: number[][] } {
  const n = Ain.length;
  const A = Ain.map((r) => [...r]);
  const V: number[][] = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 30; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += (A[p]?.[q] ?? 0) ** 2;
    if (off < 1e-12) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p]?.[q] ?? 0;
        if (Math.abs(apq) < 1e-12) continue;
        const app = A[p]?.[p] ?? 0; const aqq = A[q]?.[q] ?? 0;
        const theta = 0.5 * Math.atan2(2 * apq, app - aqq);
        const c = Math.cos(theta); const s = Math.sin(theta);
        for (let k = 0; k < n; k++) {
          const akp = A[k]?.[p] ?? 0; const akq = A[k]?.[q] ?? 0;
          const rowK = A[k]; if (rowK) { rowK[p] = c * akp + s * akq; rowK[q] = -s * akp + c * akq; }
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p]?.[k] ?? 0; const aqk = A[q]?.[k] ?? 0;
          const rowP = A[p]; if (rowP) rowP[k] = c * apk + s * aqk;
          const rowQ = A[q]; if (rowQ) rowQ[k] = -s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k]?.[p] ?? 0; const vkq = V[k]?.[q] ?? 0;
          const vRow = V[k]; if (vRow) { vRow[p] = c * vkp + s * vkq; vRow[q] = -s * vkp + c * vkq; }
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => (A[a]?.[a] ?? 0) - (A[b]?.[b] ?? 0));
  return {
    values: order.map((i) => A[i]?.[i] ?? 0),
    vectors: order.map((col) => V.map((row) => row[col] ?? 0)),
  };
}
function kmeans2(pts: [number, number][], seedA: number, seedB: number): number[] {
  let ca = pts[seedA] ?? [0, 0]; let cb = pts[seedB] ?? [1, 1];
  let labels = pts.map(() => 0);
  for (let it = 0; it < 50; it++) {
    labels = pts.map((p) => ((p[0] - ca[0]) ** 2 + (p[1] - ca[1]) ** 2 <= (p[0] - cb[0]) ** 2 + (p[1] - cb[1]) ** 2 ? 0 : 1));
    const upd = (lab: number, prev: [number, number]): [number, number] => {
      const sel = pts.filter((_, i) => labels[i] === lab);
      if (!sel.length) return prev;
      return [sel.reduce((s, p) => s + p[0], 0) / sel.length, sel.reduce((s, p) => s + p[1], 0) / sel.length];
    };
    ca = upd(0, ca); cb = upd(1, cb);
  }
  return labels;
}
export function SpectralViz() {
  const [sigma, setSigma] = useState(0.22);
  const [method, setMethod] = useState<"spectral" | "kmeans">("spectral");
  const { labels, embedding, eig } = useMemo(() => {
    const n = MOONS.length;
    const W: number[][] = Array.from({ length: n }, () => Array.from({ length: n }, () => 0));
    for (let i = 0; i < n; i++) {
      const dists = MOONS.map((p, j) => ({ j, d: Math.hypot(p[0] - (MOONS[i]?.[0] ?? 0), p[1] - (MOONS[i]?.[1] ?? 0)) }))
        .filter((x) => x.j !== i).sort((a, b) => a.d - b.d).slice(0, 6);
      for (const { j, d } of dists) {
        const w = Math.exp(-(d * d) / (2 * sigma * sigma));
        const wi = W[i]; if (wi) wi[j] = Math.max(wi[j] ?? 0, w);
        const wj = W[j]; if (wj) wj[i] = Math.max(wj[i] ?? 0, w);
      }
    }
    const deg = W.map((row) => row.reduce((s, v) => s + v, 0) || 1e-9);
    const L = W.map((row, i) => row.map((w, j) => (i === j ? 1 : 0) - w / Math.sqrt((deg[i] ?? 1) * (deg[j] ?? 1))));
    const { values, vectors } = jacobiEig(L);
    // Ng-Jordan-Weiss: first k eigenvectors, row-normalized to unit sphere.
    const v1 = vectors[0] ?? []; const v2 = vectors[1] ?? [];
    const emb: [number, number][] = MOONS.map((_, i) => {
      const a = v1[i] ?? 0; const b = v2[i] ?? 0;
      const norm = Math.hypot(a, b) || 1;
      return [a / norm, b / norm];
    });
    let far = 0; let farD = -1;
    emb.forEach((p, i) => {
      const d = (p[0] - (emb[0]?.[0] ?? 0)) ** 2 + (p[1] - (emb[0]?.[1] ?? 0)) ** 2;
      if (d > farD) { farD = d; far = i; }
    });
    return { labels: kmeans2(emb, 0, far), embedding: emb, eig: values };
  }, [sigma]);
  const kmLabels = useMemo(() => kmeans2(MOONS, 0, MOONS.length - 1), []);
  const shown = method === "spectral" ? labels : kmLabels;
  const purity = (lab: number[]) => {
    const agree = lab.filter((l, i) => (i < 34) === (l === (lab[0] ?? 0))).length;
    return Math.max(agree, lab.length - agree) / lab.length;
  };
  const X = (x: number) => 40 + ((x + 1.35) / 3.7) * 330;
  const Y = (y: number) => 290 - ((y + 0.75) / 2.0) * 260;
  const EX = (x: number) => 560 + x * 95;
  const EY = (y: number) => 165 - y * 95;
  return (
    <div>
      <Stage label="Two moons: K-Means cuts through both moons, spectral clustering separates them via the Laplacian eigenvector embedding">
        <svg viewBox="0 0 700 330" className="w-full h-auto" aria-hidden>
          <text x={40} y={24} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">original space — {method === "spectral" ? "spectral labels" : "K-Means labels"}</text>
          {MOONS.map((p, i) => (
            <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={5} fill={shown[i] === 0 ? TEAL : PINK} fillOpacity={0.9} />
          ))}
          <text x={445} y={24} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">spectral embedding (v₁, v₂) NJW</text>
          <line x1={445} y1={165} x2={675} y2={165} stroke={GRID} />
          <line x1={560} y1={45} x2={560} y2={285} stroke={GRID} />
          {embedding.map((p, i) => (
            <circle key={i} cx={EX(p[0])} cy={EY(p[1])} r={4.5} fill={labels[i] === 0 ? TEAL : PINK} fillOpacity={0.9} />
          ))}
          <text x={445} y={312} fontSize={12} fill={YELLOW} fontFamily="IBM Plex Mono">moons become two blobs → K-Means works here</text>
        </svg>
        <Readout items={[
          ["spectral purity", `${(purity(labels) * 100).toFixed(0)}%`],
          ["K-Means purity", `${(purity(kmLabels) * 100).toFixed(0)}%`],
          ["λ₁, λ₂, λ₃", eig.slice(0, 3).map((v) => v.toFixed(3)).join(", ")],
          ["graph", "6-NN, Gaussian weights"],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Kernel width σ" value={sigma} min={0.1} max={0.8} step={0.02} onChange={setSigma} format={(v) => v.toFixed(2)} />
        <div className="flex flex-wrap gap-2">
          <Btn primary={method === "spectral"} pressed={method === "spectral"} onClick={() => setMethod("spectral")}>Spectral labels</Btn>
          <Btn primary={method === "kmeans"} pressed={method === "kmeans"} onClick={() => setMethod("kmeans")}>K-Means labels (fails)</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 3. Quantile Regression ---------- */
const QR_PTS: [number, number][] = (() => {
  const rng = mulberry(11);
  return Array.from({ length: 110 }, () => {
    const x = rng() * 10;
    const spread = 0.5 + x * 0.42;
    return [x, 2 + 1.15 * x + gauss(rng) * spread] as [number, number];
  });
})();
function fitQuantile(tau: number): { a: number; b: number; loss: number } {
  // Subgradient descent on pinball loss for y ≈ a + b·x (standardized x).
  let a = 6; let b = 1;
  for (let it = 0; it < 4000; it++) {
    const lr = 0.6 / (1 + it / 500);
    let ga = 0; let gb = 0;
    for (const [x, y] of QR_PTS) {
      const u = y - (a + b * (x - 5));
      const g = u >= 0 ? -tau : 1 - tau;
      ga += g; gb += g * (x - 5);
    }
    a -= (lr * ga) / QR_PTS.length * 4;
    b -= (lr * gb) / QR_PTS.length * 4;
  }
  const loss = QR_PTS.reduce((s, [x, y]) => {
    const u = y - (a + b * (x - 5));
    return s + (u >= 0 ? tau * u : (tau - 1) * u);
  }, 0) / QR_PTS.length;
  return { a, b, loss };
}
export function QuantileViz() {
  const [tau, setTau] = useState(0.9);
  const fits = useMemo(() => ({ q10: fitQuantile(0.1), q50: fitQuantile(0.5), q90: fitQuantile(0.9) }), []);
  const fitTau = useMemo(() => fitQuantile(tau), [tau]);
  const pred = (f: { a: number; b: number }, x: number) => f.a + f.b * (x - 5);
  const inside = QR_PTS.filter(([x, y]) => y >= pred(fits.q10, x) && y <= pred(fits.q90, x)).length / QR_PTS.length;
  const below = QR_PTS.filter(([x, y]) => y <= pred(fitTau, x)).length / QR_PTS.length;
  const X = (x: number) => 50 + (x / 10) * 600;
  const Y = (y: number) => 300 - ((y + 2) / 22) * 270;
  const line = (f: { a: number; b: number }) => `M${X(0)},${Y(pred(f, 0))} L${X(10)},${Y(pred(f, 10))}`;
  return (
    <div>
      <Stage label="Quantile regression lines at the 10th, 50th and 90th percentiles form a widening prediction band; a slider fits any quantile via pinball loss">
        <svg viewBox="0 0 700 330" className="w-full h-auto" aria-hidden>
          <polygon points={`${X(0)},${Y(pred(fits.q90, 0))} ${X(10)},${Y(pred(fits.q90, 10))} ${X(10)},${Y(pred(fits.q10, 10))} ${X(0)},${Y(pred(fits.q10, 0))}`}
            fill={TEAL} fillOpacity={0.13} />
          {QR_PTS.map((p, i) => <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={3.4} fill="#eef0f3" fillOpacity={0.75} />)}
          <path d={line(fits.q90)} stroke={SKY} strokeWidth={2.2} fill="none" />
          <path d={line(fits.q50)} stroke={YELLOW} strokeWidth={2.6} fill="none" />
          <path d={line(fits.q10)} stroke={PINK} strokeWidth={2.2} fill="none" />
          <path d={line(fitTau)} stroke={GREEN} strokeWidth={2.4} strokeDasharray="7 5" fill="none" />
          <text x={X(8.6)} y={Y(pred(fits.q90, 8.6)) - 8} fontSize={12} fill={SKY} fontFamily="IBM Plex Mono">τ=0.90</text>
          <text x={X(8.6)} y={Y(pred(fits.q50, 8.6)) - 8} fontSize={12} fill={YELLOW} fontFamily="IBM Plex Mono">τ=0.50 median</text>
          <text x={X(8.6)} y={Y(pred(fits.q10, 8.6)) + 18} fontSize={12} fill={PINK} fontFamily="IBM Plex Mono">τ=0.10</text>
          <text x={50} y={24} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">noise grows with x → band widens (heteroscedasticity)</text>
        </svg>
        <Readout items={[
          ["points inside 10–90 band", `${(inside * 100).toFixed(0)}% (target 80%)`],
          [`τ=${tau.toFixed(2)} line: points below`, `${(below * 100).toFixed(0)}%`],
          ["pinball loss", fitTau.loss.toFixed(3)],
          ["median slope", fits.q50.b.toFixed(2)],
        ]} />
      </Stage>
      <div className="mt-3">
        <Slider label="Quantile τ (dashed line)" value={tau} min={0.05} max={0.95} step={0.05} onChange={setTau} format={(v) => v.toFixed(2)} />
      </div>
    </div>
  );
}

/* ---------- 4. Conformal Prediction ---------- */
export function ConformalViz() {
  const [coverage, setCoverage] = useState(0.9);
  const [nCal, setNCal] = useState(200);
  const [seed, setSeed] = useState(5);
  const { qhat, empirical, width, calRes, test } = useMemo(() => {
    const rng = mulberry(seed * 1000 + nCal);
    const truth = (x: number) => 3 + 0.9 * x + 1.4 * Math.sin(x * 1.3);
    const model = (x: number) => 3.2 + 0.88 * x + 1.1 * Math.sin(x * 1.3);
    const cal = Array.from({ length: nCal }, () => {
      const x = rng() * 10;
      const y = truth(x) + gauss(rng) * (0.7 + x * 0.12);
      return Math.abs(y - model(x));
    }).sort((a, b) => a - b);
    const alpha = 1 - coverage;
    const rank = Math.min(nCal, Math.ceil((nCal + 1) * (1 - alpha)));
    const q = cal[rank - 1] ?? cal[cal.length - 1] ?? 0;
    const testPts = Array.from({ length: 400 }, () => {
      const x = rng() * 10;
      const y = truth(x) + gauss(rng) * (0.7 + x * 0.12);
      return { x, y, covered: Math.abs(y - model(x)) <= q };
    });
    return {
      qhat: q,
      empirical: testPts.filter((t) => t.covered).length / testPts.length,
      width: 2 * q,
      calRes: cal,
      test: testPts.slice(0, 90),
      model,
    };
  }, [coverage, nCal, seed]);
  const model = (x: number) => 3.2 + 0.88 * x + 1.1 * Math.sin(x * 1.3);
  const X = (x: number) => 50 + (x / 10) * 600;
  const Y = (y: number) => 300 - ((y + 1) / 17) * 270;
  const band = (sign: number) => Array.from({ length: 41 }, (_, i) => {
    const x = i / 4;
    return `${i === 0 ? "M" : "L"}${X(x).toFixed(1)},${Y(model(x) + sign * qhat).toFixed(1)}`;
  }).join(" ");
  const maxRes = Math.max(...calRes, qhat) * 1.05;
  return (
    <div>
      <Stage label="Split conformal prediction: calibration residuals set the interval half-width so test coverage matches the guaranteed level">
        <svg viewBox="0 0 700 330" className="w-full h-auto" aria-hidden>
          <path d={`${band(1)} ${Array.from({ length: 41 }, (_, i) => { const x = 10 - i / 4; return `L${X(x).toFixed(1)},${Y(model(x) - qhat).toFixed(1)}`; }).join(" ")} Z`}
            fill={INDIGO} fillOpacity={0.16} />
          <path d={band(0)} stroke={YELLOW} strokeWidth={2.4} fill="none" />
          {test.map((t, i) => (
            <circle key={i} cx={X(t.x)} cy={Y(t.y)} r={3.6} fill={t.covered ? TEAL : RED} fillOpacity={0.9} />
          ))}
          <text x={50} y={24} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">interval = ŷ ± q̂ · red = misses (should be ≈ {(100 - coverage * 100).toFixed(0)}%)</text>
          {calRes.filter((_, i) => i % Math.ceil(nCal / 60) === 0).map((r, i) => (
            <rect key={i} x={50 + i * 10} y={322 - (r / maxRes) * 26} width={6} height={(r / maxRes) * 26}
              fill={r <= qhat ? "rgba(45,212,191,0.55)" : "rgba(248,113,113,0.8)"} />
          ))}
        </svg>
        <Readout items={[
          ["guaranteed coverage", `${(coverage * 100).toFixed(0)}%`],
          ["empirical (400 test)", `${(empirical * 100).toFixed(1)}%`],
          ["q̂ half-width", qhat.toFixed(2)],
          ["interval width", width.toFixed(2)],
          ["calibration n", `${nCal}`],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Coverage 1−α" value={coverage} min={0.8} max={0.99} step={0.01} onChange={setCoverage} format={(v) => `${(v * 100).toFixed(0)}%`} />
        <Slider label="Calibration set size" value={nCal} min={50} max={500} step={50} onChange={setNCal} format={(v) => `${v}`} />
        <Btn onClick={() => setSeed((s) => s + 1)}>Resample data</Btn>
      </div>
    </div>
  );
}

/* ---------- 5. Differential Privacy ---------- */
export function DpViz() {
  const [logEps, setLogEps] = useState(-0.7);
  const [draws, setDraws] = useState<number[]>([]);
  const eps = Math.pow(10, logEps);
  const TRUE_COUNT = 1240;
  const b = 1 / eps; // sensitivity Δ=1 for a count query
  const laplace = (rng: () => number) => {
    const u = rng() - 0.5;
    return -b * Math.sign(u) * Math.log(1 - 2 * Math.abs(u));
  };
  const sample = (k: number) => {
    const rng = mulberry(Date.now() % 100000 + draws.length * 17);
    setDraws((d) => [...d, ...Array.from({ length: k }, () => TRUE_COUNT + laplace(rng))].slice(-300));
  };
  const mae = draws.length ? draws.reduce((s, v) => s + Math.abs(v - TRUE_COUNT), 0) / draws.length : 0;
  const bins = useMemo(() => {
    const lo = TRUE_COUNT - 60; const hi = TRUE_COUNT + 60; const nb = 30;
    const counts = Array.from({ length: nb }, () => 0);
    for (const d of draws) {
      const idx = clamp(Math.floor(((d - lo) / (hi - lo)) * nb), 0, nb - 1);
      counts[idx] = (counts[idx] ?? 0) + 1;
    }
    return counts;
  }, [draws]);
  const maxBin = Math.max(1, ...bins);
  const curve = Array.from({ length: 41 }, (_, i) => {
    const e = Math.pow(10, -2 + (i / 40) * 2.7);
    return `${i === 0 ? "M" : "L"}${(430 + (i / 40) * 230).toFixed(1)},${(270 - clamp(Math.log10(1 / e + 1) / 2.1, 0, 1) * 200).toFixed(1)}`;
  }).join(" ");
  const markerX = 430 + ((logEps + 2) / 2.7) * 230;
  const markerY = 270 - clamp(Math.log10(b + 1) / 2.1, 0, 1) * 200;
  return (
    <div>
      <Stage label="Laplace mechanism: epsilon controls noise scale on a count query; smaller epsilon means stronger privacy and larger error">
        <svg viewBox="0 0 700 330" className="w-full h-auto" aria-hidden>
          <text x={40} y={24} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">noisy answers to “how many users clicked?” (true = {TRUE_COUNT})</text>
          {bins.map((c, i) => (
            <rect key={i} x={40 + i * 11.5} y={290 - (c / maxBin) * 210} width={9} height={(c / maxBin) * 210}
              fill={TEAL} fillOpacity={0.8} />
          ))}
          <line x1={40 + 15 * 11.5} y1={60} x2={40 + 15 * 11.5} y2={292} stroke={YELLOW} strokeWidth={2} strokeDasharray="5 4" />
          <text x={40} y={314} fontSize={11} fill={DIMT} fontFamily="IBM Plex Mono">1180</text>
          <text x={330} y={314} fontSize={11} fill={DIMT} fontFamily="IBM Plex Mono">1300</text>
          <text x={430} y={24} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">expected |error| = Δ/ε</text>
          <path d={curve} stroke={PINK} strokeWidth={2.5} fill="none" />
          <circle cx={markerX} cy={markerY} r={5.5} fill={YELLOW} />
          <text x={430} y={300} fontSize={11} fill={DIMT} fontFamily="IBM Plex Mono">ε=0.01 private</text>
          <text x={575} y={300} fontSize={11} fill={DIMT} fontFamily="IBM Plex Mono">ε=5 weak</text>
        </svg>
        <Readout items={[
          ["ε", eps < 0.1 ? eps.toFixed(3) : eps.toFixed(2)],
          ["noise scale b=Δ/ε", b.toFixed(1)],
          ["expected |error|", b.toFixed(1)],
          ["samples", `${draws.length}`],
          ["observed MAE", draws.length ? mae.toFixed(1) : "—"],
          ["10 queries compose to", `ε_total=${(10 * eps).toFixed(2)}`],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Privacy budget ε (log)" value={logEps} min={-2} max={0.7} step={0.05}
          onChange={(v) => { setLogEps(v); setDraws([]); }} format={() => (eps < 0.1 ? eps.toFixed(3) : eps.toFixed(2))} />
        <div className="flex flex-wrap gap-2">
          <Btn primary onClick={() => sample(50)}>Answer query ×50</Btn>
          <Btn onClick={() => setDraws([])}>Clear</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 6. Model Merging & Task Arithmetic ---------- */
const MERGE_SKILLS = ["Math", "Code", "Chat", "Reasoning"];
const MERGE_BASE = [42, 45, 68, 48];
const MERGE_EFFECT: number[][] = [
  [38, -6, -9, 22],   // math task vector
  [-4, 40, -7, 18],   // code task vector
  [-8, -5, 24, 4],    // chat task vector
];
const MERGE_VEC: [number, number][] = [[120, -70], [95, 85], [-110, 55]];
export function MergeViz() {
  const [lam, setLam] = useState<[number, number, number]>([0.7, 0.7, 0]);
  const set = (i: number, v: number) => setLam((L) => L.map((x, j) => (j === i ? v : x)) as [number, number, number]);
  const skills = MERGE_SKILLS.map((_, s) => {
    let v = MERGE_BASE[s] ?? 0;
    for (let t = 0; t < 3; t++) v += (lam[t] ?? 0) * (MERGE_EFFECT[t]?.[s] ?? 0);
    // interference: overlapping edits collide quadratically
    for (let t = 0; t < 3; t++) for (let u = t + 1; u < 3; u++) v -= 6 * Math.abs((lam[t] ?? 0) * (lam[u] ?? 0));
    return clamp(v, 2, 99);
  });
  const merged: [number, number] = [
    lam.reduce((s, l, t) => s + l * (MERGE_VEC[t]?.[0] ?? 0), 0),
    lam.reduce((s, l, t) => s + l * (MERGE_VEC[t]?.[1] ?? 0), 0),
  ];
  const OX = 190; const OY = 175;
  const vecColors = [SKY, GREEN, PINK];
  const vecNames = ["τ_math", "τ_code", "τ_chat"];
  return (
    <div>
      <Stage label="Task arithmetic: merged weights equal base plus scaled task vectors; skill bars show gains, losses and interference">
        <div className="grid sm:grid-cols-2 gap-4">
          <svg viewBox="0 0 380 330" className="w-full h-auto" aria-hidden>
            <text x={16} y={22} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">weight space (2D slice)</text>
            <circle cx={OX} cy={OY} r={6} fill="#eef0f3" />
            <text x={OX + 10} y={OY + 4} fontSize={12} fill="#eef0f3" fontFamily="IBM Plex Mono">θ_base</text>
            {MERGE_VEC.map((v, t) => (
              <g key={t}>
                <line x1={OX} y1={OY} x2={OX + v[0]} y2={OY + v[1]} stroke={vecColors[t]} strokeWidth={1.6} strokeDasharray="4 4" strokeOpacity={0.65} />
                <line x1={OX} y1={OY} x2={OX + (lam[t] ?? 0) * v[0]} y2={OY + (lam[t] ?? 0) * v[1]} stroke={vecColors[t]} strokeWidth={3} />
                <circle cx={OX + v[0]} cy={OY + v[1]} r={4} fill={vecColors[t]} fillOpacity={0.6} />
                <text x={OX + v[0] + 8} y={OY + v[1]} fontSize={12} fill={vecColors[t]} fontFamily="IBM Plex Mono">{vecNames[t]} λ={(lam[t] ?? 0).toFixed(2)}</text>
              </g>
            ))}
            <circle cx={OX + merged[0]} cy={OY + merged[1]} r={7} fill={YELLOW} stroke="#0b0d11" strokeWidth={2} />
            <text x={OX + merged[0] + 11} y={OY + merged[1] + 4} fontSize={12} fill={YELLOW} fontFamily="IBM Plex Mono">θ_merged</text>
          </svg>
          <div className="space-y-3 self-center">
            <p className="font-mono2 text-xs" style={{ color: DIMT }}>skill scores (base = tick)</p>
            {MERGE_SKILLS.map((s, i) => (
              <div key={s}>
                <Bar label={s} v={skills[i] ?? 0} max={100}
                  color={(skills[i] ?? 0) >= (MERGE_BASE[i] ?? 0) ? GREEN : RED}
                  text={`${(skills[i] ?? 0).toFixed(0)} (base ${MERGE_BASE[i]})`} />
              </div>
            ))}
            <p className="text-sm" style={{ color: DIMT }}>
              θ_merged = θ_base + Σ λᵢ·τᵢ. Negative λ <em>subtracts</em> a skill — try λ_chat = −0.5 to unlearn chatty style.
              Large λ on several vectors at once → interference eats the gains.
            </p>
          </div>
        </div>
        <Readout items={[
          ["λ math/code/chat", lam.map((l) => l.toFixed(2)).join(" / ")],
          ["avg skill", (skills.reduce((s, v) => s + v, 0) / 4).toFixed(1)],
          ["training cost", "0 gradient steps"],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="λ math vector" value={lam[0]} min={-0.6} max={1.4} step={0.05} onChange={(v) => set(0, v)} format={(v) => v.toFixed(2)} />
        <Slider label="λ code vector" value={lam[1]} min={-0.6} max={1.4} step={0.05} onChange={(v) => set(1, v)} format={(v) => v.toFixed(2)} />
        <Slider label="λ chat vector" value={lam[2]} min={-0.6} max={1.4} step={0.05} onChange={(v) => set(2, v)} format={(v) => v.toFixed(2)} />
      </div>
    </div>
  );
}

/* ---------- 7. Continual Learning & Catastrophic Forgetting ---------- */
const CL_TASKS = ["Task A\nanimals", "Task B\nvehicles", "Task C\nfood", "Task D\nscenes"];
export function ContinualViz() {
  const [mit, setMit] = useState<"none" | "replay" | "ewc">("none");
  const [step, setStep] = useState(4);
  const peak = [94, 92, 93, 91];
  const decay = mit === "none" ? 0.72 : mit === "replay" ? 0.95 : 0.88;
  const acc = (task: number, after: number) => {
    if (after < task) return null;
    const age = after - task;
    const floor = 38;
    return floor + ((peak[task] ?? 90) - floor) * Math.pow(decay, age);
  };
  const shown = CL_TASKS.map((_, t) => acc(t, step - 1));
  const avg = shown.filter((v): v is number => v !== null).reduce((s, v) => s + v, 0) / Math.max(1, step);
  const forgetting = step > 1
    ? CL_TASKS.slice(0, step - 1).reduce((s, _, t) => s + ((peak[t] ?? 90) - (acc(t, step - 1) ?? 0)), 0) / (step - 1)
    : 0;
  const cellColor = (v: number) => v >= 85 ? "rgba(52,211,153,0.85)" : v >= 70 ? "rgba(242,193,78,0.8)" : v >= 55 ? "rgba(251,146,60,0.85)" : "rgba(248,113,113,0.85)";
  return (
    <div>
      <Stage label="Accuracy matrix over sequentially learned tasks; without mitigation earlier tasks are catastrophically forgotten">
        <div className="overflow-x-auto">
          <table className="font-mono2 text-sm mx-auto" aria-label="Accuracy matrix">
            <thead>
              <tr>
                <th className="p-2 text-left" style={{ color: DIMT }}>after training ↓ / tested on →</th>
                {CL_TASKS.map((t) => <th key={t} className="p-2 whitespace-pre-line" style={{ color: DIMT }}>{t}</th>)}
              </tr>
            </thead>
            <tbody>
              {CL_TASKS.map((rowT, after) => (
                <tr key={rowT} style={{ opacity: after < step ? 1 : 0.25 }}>
                  <td className="p-2 whitespace-pre-line" style={{ color: DIMT }}>{rowT}</td>
                  {CL_TASKS.map((_, task) => {
                    const v = acc(task, after);
                    return (
                      <td key={task} className="p-1">
                        <div className="w-14 sm:w-20 h-12 sm:h-14 rounded-xl flex items-center justify-center font-semibold text-sm sm:text-base"
                          style={{ background: v === null ? "rgba(255,255,255,0.06)" : cellColor(v), color: v === null ? DIMT : "#101826" }}>
                          {v === null ? "—" : `${v.toFixed(0)}%`}
                        </div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Readout items={[
          ["mitigation", mit === "none" ? "none (naive fine-tune)" : mit === "replay" ? "experience replay" : "EWC penalty"],
          ["avg accuracy so far", `${avg.toFixed(1)}%`],
          ["avg forgetting (peak − now)", `${forgetting.toFixed(1)} pts`],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Tasks trained so far" value={step} min={1} max={4} step={1} onChange={setStep} format={(v) => `${v} / 4`} />
        <div className="flex flex-wrap gap-2">
          <Btn primary={mit === "none"} pressed={mit === "none"} onClick={() => setMit("none")}>No mitigation</Btn>
          <Btn primary={mit === "replay"} pressed={mit === "replay"} onClick={() => setMit("replay")}>Replay buffer</Btn>
          <Btn primary={mit === "ewc"} pressed={mit === "ewc"} onClick={() => setMit("ewc")}>EWC</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 8. LLM Watermarking & Detection ---------- */
const WM_WORDS = ["the", "model", "learns", "patterns", "from", "data", "and", "generalizes", "to", "new", "examples", "with", "careful", "training", "signal", "noise", "weights", "update", "gradient", "loss"];
export function WatermarkViz() {
  const [gamma, setGamma] = useState(0.5);
  const [delta, setDelta] = useState(2);
  const [paraphrase, setParaphrase] = useState(0);
  const T = 120;
  const { tokens, greenCount, z } = useMemo(() => {
    const rng = mulberry(99);
    const toks: { word: string; green: boolean }[] = [];
    for (let i = 0; i < T; i++) {
      // Logit bias δ on the green list: P(green) = γe^δ / (γe^δ + (1−γ)),
      // tempered ×0.75 because real next-token distributions aren't uniform.
      const pGreen = 1 / (1 + ((1 - gamma) / gamma) * Math.exp(-delta * 0.75));
      let green = rng() < pGreen;
      if (rng() < paraphrase) green = rng() < gamma; // paraphrase rewrites token at random
      toks.push({ word: WM_WORDS[Math.floor(rng() * WM_WORDS.length)] ?? "the", green });
    }
    const g = toks.filter((t) => t.green).length;
    const zz = (g - gamma * T) / Math.sqrt(T * gamma * (1 - gamma));
    return { tokens: toks, greenCount: g, z: zz };
  }, [gamma, delta, paraphrase]);
  const detected = z > 4;
  return (
    <div>
      <Stage label="Green-list watermark: biased token choices create a statistical signal; paraphrasing weakens the detection z-score">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          generated text — <span style={{ color: GREEN }}>green-list tokens</span> highlighted (invisible to readers in reality)
        </p>
        <p className="leading-8 text-[15px]">
          {tokens.slice(0, 72).map((t, i) => (
            <span key={i} className="rounded px-1 py-0.5 mr-1"
              style={t.green ? { background: "rgba(52,211,153,0.28)", color: "#d1fae5" } : { color: DIMT }}>
              {t.word}
            </span>
          ))}
          <span style={{ color: DIMT }}>…</span>
        </p>
        <div className="mt-4 space-y-2">
          <Bar label="green fraction" v={greenCount / T} max={1} color={GREEN} text={`${greenCount}/${T} = ${(greenCount / T * 100).toFixed(0)}%`} />
          <Bar label="expected if human" v={gamma} max={1} color={SKY} text={`γ = ${(gamma * 100).toFixed(0)}%`} />
          <Bar label="detection z-score" v={clamp(z, 0, 10)} max={10} color={detected ? GREEN : RED} text={`z = ${z.toFixed(2)}`} />
        </div>
        <Readout items={[
          ["verdict (z > 4)", detected ? "WATERMARKED ✓" : "not detected"],
          ["false-positive rate at z=4", "≈ 3 × 10⁻⁵"],
          ["tokens needed", "≈ 50–200 for reliability"],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Green-list fraction γ" value={gamma} min={0.1} max={0.9} step={0.05} onChange={setGamma} format={(v) => v.toFixed(2)} />
        <Slider label="Logit bias δ" value={delta} min={0} max={4} step={0.25} onChange={setDelta} format={(v) => v.toFixed(2)} />
        <Slider label="Paraphrase attack" value={paraphrase} min={0} max={1} step={0.05} onChange={setParaphrase} format={(v) => `${(v * 100).toFixed(0)}% rewritten`} />
      </div>
    </div>
  );
}

/* ---------- 9. Early Exit & Adaptive Compute ---------- */
export function EarlyExitViz() {
  const [thresh, setThresh] = useState(0.85);
  const LAYERS = 12;
  const samples = useMemo(() => {
    const rng = mulberry(31);
    return Array.from({ length: 600 }, () => {
      const difficulty = rng(); // 0 easy … 1 hard
      const never = rng() < 0.08; // irreducible errors: never confident, never correct
      const needed = never ? 99 : 1.5 + Math.pow(difficulty, 1.3) * 10;
      const conf: number[] = [];
      const correct: boolean[] = [];
      for (let l = 1; l <= LAYERS; l++) {
        conf.push(clamp(1 / (1 + Math.exp(-(l - needed + 2.2) * 0.55)) + gauss(rng) * 0.05, 0.01, 0.999));
        correct.push(l >= needed);
      }
      return { conf, correct };
    });
  }, []);
  const evalAt = (t: number) => {
    let layers = 0; let right = 0;
    const exits = Array.from({ length: LAYERS }, () => 0);
    for (const s of samples) {
      let exit = LAYERS - 1;
      for (let l = 0; l < LAYERS; l++) if ((s.conf[l] ?? 0) >= t) { exit = l; break; }
      exits[exit] = (exits[exit] ?? 0) + 1;
      layers += exit + 1;
      if (s.correct[exit]) right++;
    }
    return { avgLayers: layers / samples.length, acc: right / samples.length, exits };
  };
  const cur = evalAt(thresh);
  const full = evalAt(1.01);
  const curve = Array.from({ length: 21 }, (_, i) => {
    const t = 0.5 + (i / 20) * 0.5;
    const e = evalAt(t);
    return { t, ...e };
  });
  const maxExit = Math.max(1, ...cur.exits);
  return (
    <div>
      <Stage label="Early exit: samples leave at the first layer whose confidence clears the threshold, trading a little accuracy for large latency savings">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>where 600 samples exit (12-layer model)</p>
        <div className="flex items-end gap-1.5 h-36" aria-hidden>
          {cur.exits.map((c, l) => (
            <div key={l} className="flex-1 flex flex-col items-center gap-1">
              <span className="font-mono2 text-[11px]" style={{ color: DIMT }}>{c || ""}</span>
              <div className="w-full rounded-t-md viz-move" style={{ height: `${(c / maxExit) * 100}px`, background: l === LAYERS - 1 ? PINK : TEAL, minHeight: c ? 4 : 0 }} />
              <span className="font-mono2 text-[11px]" style={{ color: DIMT }}>L{l + 1}</span>
            </div>
          ))}
        </div>
        <svg viewBox="0 0 700 120" className="w-full h-auto mt-2" aria-hidden>
          <text x={40} y={16} fontSize={12} fill={DIMT} fontFamily="IBM Plex Mono">accuracy vs avg layers as threshold sweeps 0.50 → 1.00</text>
          <path d={curve.map((p, i) => `${i === 0 ? "M" : "L"}${(60 + ((p.avgLayers - 2) / 11) * 580).toFixed(1)},${(105 - clamp((p.acc - 0.6) / 0.35, 0, 1) * 70).toFixed(1)}`).join(" ")}
            stroke={INDIGO} strokeWidth={2.5} fill="none" />
          <circle cx={60 + ((cur.avgLayers - 2) / 11) * 580} cy={105 - clamp((cur.acc - 0.6) / 0.35, 0, 1) * 70} r={6} fill={YELLOW} />
        </svg>
        <Readout items={[
          ["threshold", thresh.toFixed(2)],
          ["avg layers used", `${cur.avgLayers.toFixed(1)} / 12`],
          ["accuracy", `${(cur.acc * 100).toFixed(1)}% (full depth ${(full.acc * 100).toFixed(1)}%)`],
          ["compute saved", `${((1 - cur.avgLayers / 12) * 100).toFixed(0)}%`],
        ]} />
      </Stage>
      <div className="mt-3">
        <Slider label="Confidence threshold" value={thresh} min={0.5} max={0.99} step={0.01} onChange={setThresh} format={(v) => v.toFixed(2)} />
      </div>
    </div>
  );
}

/* ---------- 10. Needle in a Haystack ---------- */
const NEEDLE_LENGTHS = [4, 8, 16, 32, 64, 128];
function needleScore(lenK: number, depth: number, seed: number): number {
  const rng = mulberry(seed * 7919 + lenK * 131 + Math.round(depth * 100));
  const lenPenalty = Math.log2(lenK / 4) * 0.028;
  const middleDip = Math.exp(-((depth - 0.5) ** 2) / (2 * 0.16 ** 2)) * (0.02 + Math.log2(lenK / 4) * 0.075);
  const edgeBoost = depth < 0.08 || depth > 0.92 ? 0.05 : 0;
  return clamp(0.99 - lenPenalty - middleDip + edgeBoost + (rng() - 0.5) * 0.05, 0.02, 1);
}
export function NeedleViz() {
  const [lenIdx, setLenIdx] = useState(4);
  const [depth, setDepth] = useState(0.5);
  const lenK = NEEDLE_LENGTHS[lenIdx] ?? 64;
  const depths = Array.from({ length: 20 }, (_, i) => (i + 0.5) / 20);
  const cellColor = (v: number) => v >= 0.9 ? "rgba(52,211,153,0.9)" : v >= 0.75 ? "rgba(163,230,53,0.85)" : v >= 0.55 ? "rgba(242,193,78,0.9)" : v >= 0.35 ? "rgba(251,146,60,0.9)" : "rgba(248,113,113,0.9)";
  const here = needleScore(lenK, depth, 3);
  return (
    <div>
      <Stage label="Needle-in-a-haystack heatmap: retrieval score by context length and needle depth, showing the lost-in-the-middle dip">
        <div className="overflow-x-auto">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <span className="w-16 shrink-0" />
              <div className="flex-1 flex justify-between font-mono2 text-[11px]" style={{ color: DIMT }}>
                <span>needle at start (0%)</span><span>middle (50%)</span><span>end (100%)</span>
              </div>
            </div>
            {NEEDLE_LENGTHS.map((L, li) => (
              <div key={L} className="flex items-center gap-2 mb-1">
                <span className="w-16 shrink-0 font-mono2 text-xs text-right" style={{ color: li === lenIdx ? YELLOW : DIMT }}>{L}k tok</span>
                <div className="flex-1 flex gap-[3px]">
                  {depths.map((d, di) => {
                    const v = needleScore(L, d, 3);
                    const selected = li === lenIdx && Math.abs(d - depth) < 0.026;
                    return (
                      <button key={di} type="button" aria-label={`${L}k tokens, depth ${(d * 100).toFixed(0)} percent, score ${(v * 100).toFixed(0)} percent`}
                        onClick={() => { setLenIdx(li); setDepth(d); }}
                        className="flex-1 min-w-0 h-9 rounded-md font-mono2 text-[9px] sm:text-[10px] min-h-[36px] px-0"
                        style={{ background: cellColor(v), color: "#101826", outline: selected ? "3px solid #fff" : "none", outlineOffset: -1 }}>
                        <span className="hidden sm:inline">{Math.round(v * 100)}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </div>
        <Readout items={[
          ["context", `${lenK}k tokens`],
          ["needle depth", `${(depth * 100).toFixed(0)}%`],
          ["retrieval score", `${(here * 100).toFixed(0)}%`],
          ["pattern", "lost in the middle"],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Context length" value={lenIdx} min={0} max={5} step={1} onChange={setLenIdx} format={(v) => `${NEEDLE_LENGTHS[v] ?? 4}k`} />
        <Slider label="Needle depth" value={depth} min={0.025} max={0.975} step={0.05} onChange={setDepth} format={(v) => `${(v * 100).toFixed(0)}%`} />
      </div>
    </div>
  );
}

export const VIZ12: Record<string, () => React.ReactElement> = {
  "ml-gaussian-mixture-model-gmm": EmViz,
  "ml-spectral-clustering": SpectralViz,
  "ml-quantile-regression": QuantileViz,
  "ml-conformal-prediction": ConformalViz,
  "ml-differential-privacy": DpViz,
  "ai-model-merging-task-arithmetic": MergeViz,
  "ai-continual-learning-catastrophic-forgetting": ContinualViz,
  "ai-llm-watermarking-detection": WatermarkViz,
  "ai-early-exit-adaptive-compute": EarlyExitViz,
  "ai-needle-in-a-haystack-evaluation": NeedleViz,
};
