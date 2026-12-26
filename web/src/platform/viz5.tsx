"use client";

// Batch 5 interactive visualizations. Simulations compute real values
// (MSE/MAE optima, PSI, convolution, diffusion noising) on small fixed data.
import { useEffect, useMemo, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";
const GREEN = "#34d399"; const ORANGE = "#fb923c";

function Stage({ children, label }: { children: React.ReactNode; label: string }) {
  return <div role="img" aria-label={label} className="rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-4 sm:p-6 overflow-hidden shadow-xl">{children}</div>;
}
function Slider({ label, value, min, max, step, onChange, format }: {
  label: string; value: number; min: number; max: number; step: number;
  onChange: (v: number) => void; format?: (v: number) => string;
}) {
  return (
    <label className="flex items-center gap-3 text-sm min-h-[40px]">
      <span className="w-36 shrink-0 text-[var(--dim)]">{label}</span>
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
      <span className="w-40 shrink-0 font-mono2 text-xs" style={{ color: DIMT }}>{label}</span>
      <div className="flex-1 h-3.5 rounded-full bg-white/10 overflow-hidden">
        <div className="h-3.5 rounded-full viz-move" style={{ width: `${Math.min(100, (v / max) * 100)}%`, background: color }} />
      </div>
      <span className="font-mono2 text-xs w-20 text-right">{text}</span>
    </div>
  );
}
const median = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)] ?? 0; };
const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;

/* ---------- 1. Cost functions ---------- */
export function CostViz() {
  const [outlier, setOutlier] = useState(100);
  const [p, setP] = useState(0.9);
  const y = [10, 12, 11, 13, outlier];
  const mu = mean(y); const med = median(y);
  const mse = (pred: number) => mean(y.map((v) => (v - pred) ** 2));
  const mae = (pred: number) => mean(y.map((v) => Math.abs(v - pred)));
  const X = (v: number) => 30 + (v / 110) * 400;
  const logLoss = -Math.log(Math.max(0.001, p));
  return (
    <div>
      <Stage label="Strip plot: mean chases the outlier, median stays put; MSE and MAE compared">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>y = [10, 12, 11, 13, outlier] — drag the outlier</p>
        <svg viewBox="0 0 460 120" className="w-full h-auto mt-2" aria-hidden>
          <line x1={30} x2={430} y1={70} y2={70} stroke={GRID} />
          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}><line x1={X(v)} x2={X(v)} y1={64} y2={76} stroke={GRID} />
              <text x={X(v)} y={94} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">{v}</text></g>
          ))}
          <line x1={X(mu)} x2={X(mu)} y1={18} y2={70} stroke={PINK} strokeWidth={2.5} className="viz-move" />
          <text x={X(mu)} y={14} fill={PINK} fontSize={12} textAnchor="middle" fontFamily="monospace">mean {mu.toFixed(1)} (MSE-optimal)</text>
          <line x1={X(med)} x2={X(med)} y1={70} y2={104} stroke={TEAL} strokeWidth={2.5} />
          <text x={X(med)} y={116} fill={TEAL} fontSize={12} textAnchor="middle" fontFamily="monospace">median {med} (MAE-optimal)</text>
          {y.map((v, i) => (
            <circle key={i} cx={X(v)} cy={70} r={i === 4 ? 9 : 7} fill={i === 4 ? ORANGE : TEAL}
              stroke="#101826" strokeWidth={2} className="viz-ball" />
          ))}
        </svg>
        <div className="space-y-2 mt-2">
          <Bar label="MSE @ mean" v={mse(mu)} max={Math.max(mse(mu), mse(med), 1)} color={PINK} text={mse(mu).toFixed(0)} />
          <Bar label="MSE @ median" v={mse(med)} max={Math.max(mse(mu), mse(med), 1)} color={TEAL} text={mse(med).toFixed(0)} />
          <Bar label="MAE @ mean" v={mae(mu)} max={Math.max(mae(mu), mae(med), 1)} color={PINK} text={mae(mu).toFixed(1)} />
          <Bar label="MAE @ median" v={mae(med)} max={Math.max(mae(mu), mae(med), 1)} color={TEAL} text={mae(med).toFixed(1)} />
        </div>
        <Readout items={[["mean", mu.toFixed(1)], ["median", String(med)], ["log-loss @ p", logLoss.toFixed(3)]]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Outlier value" value={outlier} min={13} max={100} step={1} onChange={setOutlier} />
        <Slider label="Log-loss: p(true class)" value={p} min={0.01} max={0.99} step={0.01} onChange={setP} format={(v) => v.toFixed(2)} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-1">MSE's optimum (mean) chases the outlier; MAE's (median) ignores its size. Log-loss explodes as p→0: confident wrongness is punished hardest. Huber loss splits the difference — quadratic near zero, linear in the tails.</p>
    </div>
  );
}

/* ---------- 2. Data cleaning ---------- */
export function CleaningViz() {
  const [impute, setImpute] = useState(false);
  const [dropOut, setDropOut] = useState(false);
  const [balance, setBalance] = useState<"none" | "weight" | "smote">("none");
  const raw: (number | null)[] = [22, 25, null, 28, 24, 200, 26, 23];
  const present = raw.filter((v): v is number => v !== null);
  const med = median(present.filter((v) => v < 100));
  let cleaned = raw.map((v) => (v === null ? (impute ? med : null) : v));
  if (dropOut) cleaned = cleaned.map((v) => (v !== null && v > 35.5 ? null : v));
  const kept = cleaned.filter((v): v is number => v !== null);
  const legit = 990; const fraud = 10;
  const effFraud = balance === "none" ? fraud : balance === "weight" ? fraud * 99 : legit;
  return (
    <div>
      <Stage label="Cleaning toggles: median imputation, IQR outlier removal, class balancing">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>ages = [22, 25, NaN, 28, 24, 200, 26, 23] · IQR upper fence ≈ 35.5</p>
        <div className="flex flex-wrap gap-2 mt-3">
          {raw.map((v, i) => {
            const c = cleaned[i];
            const changed = v === null && impute;
            const removed = v !== null && c === null;
            return (
              <span key={i} className="font-mono2 text-sm px-3 py-2 rounded-lg border token-chip"
                style={{
                  borderColor: removed ? PINK : changed ? YELLOW : GRID,
                  color: removed ? PINK : changed ? YELLOW : v === null ? ORANGE : "#eef0f3",
                  textDecoration: removed ? "line-through" : "none", animationDelay: `${i * 0.08}s`,
                }}>
                {v === null ? (impute ? `${med} (filled)` : "NaN") : v}
              </span>
            );
          })}
        </div>
        <div className="space-y-2 mt-5">
          <Bar label="legitimate (990)" v={legit} max={990} color={TEAL} text="990" />
          <Bar label={balance === "weight" ? "fraud ×99 weight" : balance === "smote" ? "fraud after SMOTE" : "fraud (10)"}
            v={effFraud} max={990} color={PINK} text={balance === "weight" ? "10 rows, 99× loss" : String(effFraud)} />
        </div>
        <Readout items={[
          ["usable rows", `${kept.length}/8`],
          ["mean age", kept.length ? mean(kept).toFixed(1) : "—"],
          ["always-legit accuracy", "99% (fraud recall 0%)"],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={impute} primary={impute} onClick={() => setImpute(!impute)}>Median-impute NaN</Btn>
        <Btn pressed={dropOut} primary={dropOut} onClick={() => setDropOut(!dropOut)}>Remove IQR outliers</Btn>
        {(["none", "weight", "smote"] as const).map((b) => (
          <Btn key={b} pressed={balance === b} primary={balance === b} onClick={() => setBalance(b)}>
            {b === "none" ? "No balancing" : b === "weight" ? "class_weight" : "SMOTE"}
          </Btn>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Watch the mean age: 200 alone drags it from ~24.7 to ~47. Impute and clean inside the training fold only — and never SMOTE the test set.</p>
    </div>
  );
}

/* ---------- 3. t-SNE / UMAP ---------- */
function seeded(i: number) { const x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); }
export function TsneViz() {
  const [perp, setPerp] = useState(30);
  const [mode, setMode] = useState<"tsne" | "umap" | "pca">("tsne");
  const centers: [number, number][] = [[130, 90], [320, 80], [225, 200]];
  const colors = [TEAL, PINK, YELLOW];
  const pts = useMemo(() => Array.from({ length: 150 }, (_, i) => {
    const g = i % 3; const sub = Math.floor(i / 3) % 5;
    return { g, sub, r1: seeded(i * 2 + 1), r2: seeded(i * 2 + 2), ang: seeded(i * 3 + 5) * Math.PI * 2 };
  }), []);
  const pos = (p: typeof pts[number]): [number, number] => {
    const [cx, cy] = centers[p.g] as [number, number];
    if (mode === "pca") {
      // overlapping elongated blobs: global variance directions
      return [230 + (cx - 230) * 0.45 + Math.cos(p.ang) * p.r1 * 95, 140 + (cy - 140) * 0.4 + Math.sin(p.ang) * p.r2 * 42];
    }
    const eff = mode === "umap" ? 12 + perp * 0.35 : perp;
    const frag = Math.max(0, (14 - eff) / 14);            // low perplexity -> fragmentation
    const merge = Math.max(0, (eff - 55) / 60);           // high perplexity -> merging
    const subAng = (p.sub / 5) * Math.PI * 2;
    const spread = 16 + p.r1 * 30 + merge * 26;
    const ccx = 230 + (cx - 230) * (1 - merge * 0.55) + Math.cos(subAng) * frag * 44;
    const ccy = 140 + (cy - 140) * (1 - merge * 0.55) + Math.sin(subAng) * frag * 34;
    return [ccx + Math.cos(p.ang) * spread * (0.4 + p.r2 * 0.6), ccy + Math.sin(p.ang) * spread * 0.72 * (0.4 + p.r2 * 0.6)];
  };
  const verdict = mode === "pca" ? "PCA: linear, global — groups overlap"
    : perp < 12 ? "perplexity too low — clusters shatter into confetti"
    : perp > 60 ? "perplexity too high — clusters swell and merge"
    : "sweet spot — three clean islands";
  return (
    <div>
      <Stage label="t-SNE map of 150 points from 3 hidden groups; perplexity slider changes cluster structure">
        <svg viewBox="0 0 460 280" className="w-full h-auto" aria-hidden>
          {pts.map((p, i) => { const [x, y] = pos(p); return (
            <circle key={i} cx={x} cy={y} r={4.2} fill={colors[p.g]} opacity={0.85} className="viz-ball" />
          ); })}
        </svg>
        <p className="font-mono2 text-sm" aria-live="polite" style={{ color: YELLOW }}>{verdict}</p>
        <Readout items={[["mode", mode === "tsne" ? "t-SNE" : mode.toUpperCase()], ["perplexity", String(perp)], ["points", "150 · 3 groups · 50-D"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        {(["tsne", "umap", "pca"] as const).map((m) => (
          <Btn key={m} pressed={mode === m} primary={mode === m} onClick={() => setMode(m)}>
            {m === "tsne" ? "t-SNE" : m === "umap" ? "UMAP" : "PCA (compare)"}
          </Btn>
        ))}
      </div>
      <div className="mt-2">
        <Slider label="Perplexity" value={perp} min={2} max={100} step={1} onChange={setPerp} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-1">Cluster membership is meaningful; distances between islands and island sizes are not. UMAP reaches a similar map faster; PCA keeps global variance but can't separate nonlinear groups.</p>
    </div>
  );
}

/* ---------- 4. Time series ---------- */
export function TimeSeriesViz() {
  const [trend, setTrend] = useState(2);
  const [season, setSeason] = useState(40);
  const days = 42; const horizon = 14;
  const value = (t: number) => 100 + trend * t + ((t % 7 === 5 || t % 7 === 6) ? season : 0) + Math.sin(t * 1.7) * 4;
  const all = Array.from({ length: days + horizon }, (_, t) => value(t));
  const maxV = Math.max(...all) * 1.08; const minV = Math.min(60, Math.min(...all) * 0.92);
  const X = (t: number) => 34 + (t / (days + horizon - 1)) * 400;
  const Y = (v: number) => 196 - ((v - minV) / (maxV - minV)) * 168;
  const hist = all.slice(0, days).map((v, t) => `${X(t)},${Y(v)}`).join(" ");
  const fc = all.slice(days - 1).map((v, i) => `${X(days - 1 + i)},${Y(v)}`).join(" ");
  const band = (sign: number) => all.slice(days - 1).map((v, i) => `${X(days - 1 + i)},${Y(v + sign * (3 + i * 2.6))}`).join(" ");
  return (
    <div>
      <Stage label="Time series with trend and weekly seasonality, time-based split and forecast band">
        <svg viewBox="0 0 460 220" className="w-full h-auto" aria-hidden>
          {[0.25, 0.5, 0.75].map((f) => <line key={f} x1={34} x2={434} y1={196 - f * 168} y2={196 - f * 168} stroke={GRID} />)}
          <polygon points={`${band(1)} ${band(-1).split(" ").reverse().join(" ")}`} fill={INDIGO} opacity={0.22} />
          <polyline points={hist} fill="none" stroke={TEAL} strokeWidth={2.5} strokeLinejoin="round" />
          <polyline points={fc} fill="none" stroke={YELLOW} strokeWidth={2.5} strokeDasharray="6 4" strokeLinejoin="round" />
          <line x1={X(days - 1)} x2={X(days - 1)} y1={22} y2={196} stroke={PINK} strokeWidth={2} strokeDasharray="4 4" />
          <text x={X(days - 1) - 6} y={18} fill={PINK} fontSize={12} textAnchor="end" fontFamily="monospace">train | test split (by time)</text>
          <text x={40} y={214} fill={DIMT} fontSize={11} fontFamily="monospace">day 0</text>
          <text x={434} y={214} fill={DIMT} fontSize={11} textAnchor="end" fontFamily="monospace">day {days + horizon} forecast →</text>
          {all.slice(0, days).map((v, t) => (t % 7 === 5 || t % 7 === 6) &&
            <circle key={t} cx={X(t)} cy={Y(v)} r={3.4} fill={ORANGE} />)}
        </svg>
        <Readout items={[["trend", `+${trend}/day`], ["weekend lift", `+${season}`], ["forecast day 56", value(55).toFixed(0)], ["band", "widens with horizon"]]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Trend (per day)" value={trend} min={0} max={5} step={0.5} onChange={setTrend} format={(v) => v.toFixed(1)} />
        <Slider label="Seasonality (weekend)" value={season} min={0} max={80} step={2} onChange={setSeason} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-1">Orange dots are weekends — seasonality, not growth. ⚠ Never shuffle-split a time series: the future would leak into training and validation becomes fantasy.</p>
    </div>
  );
}

/* ---------- 5. Drift / monitoring ---------- */
export function DriftViz() {
  const [shift, setShift] = useState(0.15);
  const bins = 10;
  const gauss = (x: number, mu: number, sd: number) => Math.exp(-((x - mu) ** 2) / (2 * sd * sd));
  const train = Array.from({ length: bins }, (_, i) => gauss(i, 4.5, 1.6));
  const live = Array.from({ length: bins }, (_, i) => gauss(i, 4.5 + shift * 4, 1.6 + shift * 0.9));
  const norm = (a: number[]) => { const s = a.reduce((x, y) => x + y, 0); return a.map((v) => v / s); };
  const e = norm(train); const a = norm(live);
  const psi = e.reduce((s, ev, i) => { const av = Math.max(a[i] ?? 0, 1e-4); const ee = Math.max(ev, 1e-4); return s + (av - ee) * Math.log(av / ee); }, 0);
  const accuracy = Math.max(0.45, 0.92 - shift * 0.55);
  const status: [string, string] = psi < 0.1 ? ["stable", GREEN] : psi <= 0.25 ? ["moderate — watch", YELLOW] : ["significant — investigate + retrain", PINK];
  const maxH = Math.max(...e, ...a);
  return (
    <div>
      <Stage label="Training vs live feature distributions with PSI and accuracy decay">
        <div className="flex items-end gap-1.5 h-[150px]" aria-hidden>
          {e.map((ev, i) => (
            <div key={i} className="flex-1 flex items-end gap-[2px] h-full">
              <div className="flex-1 rounded-t viz-move" style={{ height: `${(ev / maxH) * 100}%`, background: TEAL, opacity: 0.85 }} />
              <div className="flex-1 rounded-t viz-move" style={{ height: `${((a[i] ?? 0) / maxH) * 100}%`, background: ORANGE, opacity: 0.9 }} />
            </div>
          ))}
        </div>
        <div className="flex gap-5 font-mono2 text-xs mt-2" style={{ color: DIMT }}>
          <span><span style={{ color: TEAL }}>■</span> training distribution</span>
          <span><span style={{ color: ORANGE }}>■</span> live distribution</span>
        </div>
        <div className="space-y-2 mt-4">
          <Bar label="PSI" v={psi} max={0.6} color={status[1]} text={psi.toFixed(3)} />
          <Bar label="live accuracy" v={accuracy} max={1} color={accuracy > 0.8 ? GREEN : PINK} text={accuracy.toFixed(2)} />
        </div>
        <p className="font-mono2 text-sm mt-3" aria-live="polite" style={{ color: status[1] }}>
          {psi > 0.25 ? "🚨 retrain trigger: " : "status: "}{status[0]} (PSI {psi.toFixed(2)})
        </p>
        <Readout items={[["shift", `${Math.round(shift * 100)}%`], ["PSI", psi.toFixed(3)], ["accuracy", accuracy.toFixed(2)]]} />
      </Stage>
      <div className="mt-3">
        <Slider label="Distribution shift" value={shift} min={0} max={1} step={0.01} onChange={setShift} format={(v) => `${Math.round(v * 100)}%`} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-1">PSI &lt; 0.1 stable · 0.1–0.25 watch · &gt; 0.25 significant. Input drift fires before labels arrive — that's why you monitor inputs, not just accuracy. Check for data bugs before retraining.</p>
    </div>
  );
}

/* ---------- 6. CNN convolution ---------- */
const CNN_IMG = [
  [0, 0, 0, 9, 9, 9], [0, 0, 0, 9, 9, 9], [0, 0, 1, 9, 8, 9],
  [0, 1, 0, 8, 9, 9], [0, 0, 0, 9, 9, 8], [0, 0, 0, 9, 9, 9],
];
const KERNELS: Record<string, { label: string; k: number[][] }> = {
  edge: { label: "Vertical edge", k: [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]] },
  blur: { label: "Blur (avg)", k: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]] },
  sharpen: { label: "Sharpen", k: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] },
};
export function CnnViz() {
  const [kernelName, setKernelName] = useState<keyof typeof KERNELS>("edge");
  const [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [pool, setPool] = useState(false);
  const kernel = (KERNELS[kernelName] as { k: number[][] }).k;
  const fmap = useMemo(() => Array.from({ length: 4 }, (_, r) =>
    Array.from({ length: 4 }, (_, c) =>
      kernel.reduce((s, krow, u) => s + krow.reduce((s2, kv, v) => s2 + kv * ((CNN_IMG[r + u] as number[])[c + v] ?? 0), 0), 0),
    )), [kernel]);
  const flat = fmap.flat();
  const maxAbs = Math.max(...flat.map(Math.abs), 1);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setPos((p) => { if (p >= 15) { setPlaying(false); return p; } return p + 1; }), 420);
    return () => clearInterval(id);
  }, [playing]);
  const pr = Math.floor(pos / 4); const pc = pos % 4;
  const pooled = [0, 1].map((r) => [0, 1].map((c) =>
    Math.max(fmap[r * 2]?.[c * 2] ?? 0, fmap[r * 2]?.[c * 2 + 1] ?? 0, fmap[r * 2 + 1]?.[c * 2] ?? 0, fmap[r * 2 + 1]?.[c * 2 + 1] ?? 0)));
  const cell = (v: number, size: number, key: string, ring?: boolean) => (
    <div key={key} className="grid place-items-center rounded-md font-mono2 viz-move"
      style={{
        width: size, height: size, fontSize: size > 40 ? 13 : 11,
        background: `rgba(45,212,191,${0.08 + (Math.abs(v) / maxAbs) * 0.75})`,
        color: Math.abs(v) / maxAbs > 0.55 ? "#06231e" : "#eef0f3",
        outline: ring ? `2.5px solid ${YELLOW}` : "none",
      }}>{Number.isInteger(v) ? v : v.toFixed(1)}</div>
  );
  return (
    <div>
      <Stage label="Convolution kernel sliding over a 6 by 6 image building a 4 by 4 feature map">
        <div className="flex flex-wrap gap-6">
          <div>
            <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>image 6×6 (vertical edge)</p>
            <div className="grid grid-cols-6 gap-1">
              {CNN_IMG.map((row, r) => row.map((v, c) => (
                <div key={`${r}-${c}`} className="grid place-items-center rounded-md font-mono2 text-[11px]"
                  style={{
                    width: 34, height: 34,
                    background: `rgba(238,240,243,${0.06 + (v / 9) * 0.8})`,
                    color: v > 4 ? "#101826" : "#eef0f3",
                    outline: r >= pr && r < pr + 3 && c >= pc && c < pc + 3 ? `2.5px solid ${YELLOW}` : "none",
                  }}>{v}</div>
              )))}
            </div>
          </div>
          <div>
            <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>kernel 3×3 · {(KERNELS[kernelName] as { label: string }).label}</p>
            <div className="grid grid-cols-3 gap-1">
              {kernel.map((row, r) => row.map((v, c) => (
                <div key={`${r}-${c}`} className="grid place-items-center rounded-md font-mono2 text-xs border"
                  style={{ width: 40, height: 40, borderColor: INDIGO, color: INDIGO }}>
                  {kernelName === "blur" ? "1/9" : v}
                </div>
              )))}
            </div>
            <p className="font-mono2 text-sm mt-3" aria-live="polite">
              <span style={{ color: DIMT }}>position ({pr},{pc}) → </span>
              <span style={{ color: YELLOW }}>{(fmap[pr]?.[pc] ?? 0).toFixed(1)}</span>
            </p>
          </div>
          <div>
            <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>feature map 4×4</p>
            <div className="grid grid-cols-4 gap-1">
              {fmap.map((row, r) => row.map((v, c) => {
                const idx = r * 4 + c;
                return idx <= pos ? cell(v, 42, `${r}-${c}`, idx === pos)
                  : <div key={`${r}-${c}`} className="rounded-md border border-dashed" style={{ width: 42, height: 42, borderColor: GRID }} />;
              }))}
            </div>
            {pool && pos >= 15 && (
              <div className="mt-3">
                <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>max-pool 2×2 → 2×2</p>
                <div className="grid grid-cols-2 gap-1">{pooled.flat().map((v, i) => cell(v, 42, `p${i}`))}</div>
              </div>
            )}
          </div>
        </div>
        <Readout items={[["kernel", (KERNELS[kernelName] as { label: string }).label], ["cells computed", `${pos + 1}/16`], ["strongest response", Math.max(...flat).toFixed(1)]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        {(Object.keys(KERNELS) as (keyof typeof KERNELS)[]).map((k) => (
          <Btn key={k} pressed={kernelName === k} primary={kernelName === k}
            onClick={() => { setKernelName(k); setPos(0); }}>{(KERNELS[k] as { label: string }).label}</Btn>
        ))}
        <Btn primary onClick={() => { if (pos >= 15) setPos(0); setPlaying(!playing); }}>{playing ? "⏸ Pause slide" : "▶ Slide kernel"}</Btn>
        <Btn onClick={() => setPos(Math.min(15, pos + 1))} disabled={pos >= 15}>Step →</Btn>
        <Btn pressed={pool} primary={pool} onClick={() => setPool(!pool)}>Max-pooling</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">The edge kernel lights up only where the image actually has a vertical edge. In a real CNN these 9 numbers are learned, and hundreds of kernels run in parallel.</p>
    </div>
  );
}

/* ---------- 7. RNN / LSTM ---------- */
export function RnnViz() {
  const words = ["The", "keys", "that", "I", "left", "yesterday", "are", "___"];
  const [step, setStep] = useState(0);
  const [mode, setMode] = useState<"rnn" | "lstm">("rnn");
  const decay = mode === "rnn" ? 0.72 : 0.97;
  const memory = words.map((_, i) => (i > step ? 0 : Math.pow(decay, step - i)));
  return (
    <div>
      <Stage label="Sequence unrolling: hidden state memory of early words fading in RNN, preserved in LSTM">
        <div className="flex flex-wrap gap-1.5">
          {words.map((w, i) => (
            <span key={i} className="font-mono2 text-sm px-2.5 py-1.5 rounded-lg border viz-move"
              style={{
                borderColor: i === step ? YELLOW : GRID,
                background: i === step ? "rgba(242,193,78,0.18)" : i < step ? "rgba(167,155,255,0.12)" : "transparent",
                color: i <= step ? "#eef0f3" : DIMT, opacity: i > step ? 0.45 : 1,
              }}>{w}</span>
          ))}
        </div>
        <p className="font-mono2 text-xs mt-5 mb-2" style={{ color: DIMT }}>
          how much of each word survives in {mode === "rnn" ? "hidden state h" : "cell state c"} at step {step + 1}
        </p>
        <div className="space-y-1.5">
          {words.slice(0, step + 1).map((w, i) => (
            <Bar key={i} label={`“${w}”`} v={memory[i] ?? 0} max={1}
              color={(memory[i] ?? 0) > 0.5 ? TEAL : (memory[i] ?? 0) > 0.2 ? YELLOW : PINK}
              text={`${Math.round((memory[i] ?? 0) * 100)}%`} />
          ))}
        </div>
        {mode === "lstm" && (
          <div className="flex flex-wrap gap-2 mt-4 font-mono2 text-xs">
            {[["forget gate f", "0.97 keep"], ["input gate i", "0.62 write"], ["output gate o", "0.81 read"]].map(([g, v]) => (
              <span key={g} className="px-3 py-2 rounded-lg border" style={{ borderColor: INDIGO, color: INDIGO }}>{g} · {v}</span>
            ))}
          </div>
        )}
        <Readout items={[["mode", mode.toUpperCase()], ["step", `${step + 1}/${words.length}`],
          ["memory of “keys”", step >= 1 ? `${Math.round((memory[1] ?? 0) * 100)}%` : "—"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={mode === "rnn"} primary={mode === "rnn"} onClick={() => setMode("rnn")}>Vanilla RNN</Btn>
        <Btn pressed={mode === "lstm"} primary={mode === "lstm"} onClick={() => setMode("lstm")}>LSTM (gates)</Btn>
        <Btn onClick={() => setStep(Math.max(0, step - 1))} disabled={step === 0}>← Back</Btn>
        <Btn primary onClick={() => setStep(Math.min(words.length - 1, step + 1))} disabled={step >= words.length - 1}>Next word →</Btn>
        <Btn onClick={() => setStep(0)}>Reset</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">To predict “___” the model must remember “keys” from 6 steps ago. RNN memory decays ~×0.72/step (vanishing gradient); LSTM's cell state with forget gate ≈1 carries it across. GRU does the same with two gates instead of three.</p>
    </div>
  );
}

/* ---------- 8. Diffusion ---------- */
export function DiffusionViz() {
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const N = 14;
  const alphaBar = Math.pow(1 - t / 1000, 2.2);
  const cells = useMemo(() => Array.from({ length: N * N }, (_, i) => {
    const r = Math.floor(i / N); const c = i % N;
    const d = Math.hypot(r - 6.5, c - 6.5);
    const clean = d < 4.6 ? 0.92 : d < 5.6 ? 0.45 : 0.08;
    const noise = seeded(i * 7 + 13);
    return { clean, noise };
  }), []);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setT((v) => { if (v <= 0) { setPlaying(false); return 0; } return Math.max(0, v - 25); }), 90);
    return () => clearInterval(id);
  }, [playing]);
  return (
    <div>
      <Stage label="Diffusion: image dissolving into noise as timestep increases, denoising in reverse">
        <div className="flex flex-wrap gap-6 items-start">
          <div className="grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${N}, 18px)` }} aria-hidden>
            {cells.map((cell, i) => {
              const v = Math.sqrt(alphaBar) * cell.clean + Math.sqrt(1 - alphaBar) * cell.noise;
              return <div key={i} className="rounded-[3px]" style={{
                width: 18, height: 18,
                background: `rgba(45,212,191,${Math.min(1, v).toFixed(3)})`,
              }} />;
            })}
          </div>
          <div className="flex-1 min-w-[220px]">
            <p className="font-mono2 text-sm" aria-live="polite">
              <span style={{ color: DIMT }}>timestep t = </span><span style={{ color: YELLOW }}>{t}</span>
              <span style={{ color: DIMT }}> / 1000</span>
            </p>
            <div className="space-y-2 mt-3">
              <Bar label="signal √ᾱ" v={Math.sqrt(alphaBar)} max={1} color={TEAL} text={Math.sqrt(alphaBar).toFixed(2)} />
              <Bar label="noise √(1−ᾱ)" v={Math.sqrt(1 - alphaBar)} max={1} color={PINK} text={Math.sqrt(1 - alphaBar).toFixed(2)} />
            </div>
            <p className="text-sm mt-3" style={{ color: DIMT }}>
              {t === 0 ? "Clean image x₀." : t < 300 ? "Grainy but recognizable — network learns to predict this noise."
                : t < 750 ? "Shapes dissolving. Conditioning text steers the reverse path."
                : "Nearly pure noise — generation starts here and denoises step by step."}
            </p>
            <p className="font-mono2 text-xs mt-3" style={{ color: INDIGO }}>prompt conditioning: “a glowing circle” · guidance steers each denoise step</p>
          </div>
        </div>
        <Readout items={[["t", String(t)], ["signal", `${Math.round(Math.sqrt(alphaBar) * 100)}%`], ["training target", "predict the noise ε"]]} />
      </Stage>
      <div className="mt-3">
        <Slider label="Timestep t (scrub)" value={t} min={0} max={1000} step={10} onChange={(v) => { setPlaying(false); setT(v); }} />
      </div>
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn primary onClick={() => { if (t === 0) setT(1000); setPlaying(!playing); }}>
          {playing ? "⏸ Pause denoising" : "▶ Generate: denoise from noise"}
        </Btn>
        <Btn onClick={() => { setPlaying(false); setT(1000); }}>Jump to pure noise</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Forward process adds noise on a fixed schedule; the network only learns “what noise was added?”. Generation plays it backwards from static, guided by the text embedding at every step.</p>
    </div>
  );
}

/* ---------- 9. CLIP ---------- */
export function ClipViz() {
  const images = ["🐶 dog photo", "🚗 car photo", "🏖 beach photo", "🐴 horse photo"];
  const texts = ["“a dog”", "“a red car”", "“a beach”", "“a horse”"];
  const sim = [
    [0.91, 0.12, 0.18, 0.34], [0.10, 0.89, 0.15, 0.08],
    [0.16, 0.11, 0.90, 0.13], [0.38, 0.09, 0.14, 0.88],
  ];
  const [sel, setSel] = useState(3);
  const row = sim[sel] as number[];
  const best = row.indexOf(Math.max(...row));
  return (
    <div>
      <Stage label="CLIP cosine similarity matrix between images and texts, bright diagonal">
        <div className="overflow-x-auto">
          <table className="font-mono2 text-sm border-separate" style={{ borderSpacing: 4 }}>
            <thead><tr><th className="text-left pr-2" style={{ color: DIMT }}>image ↓ · text →</th>
              {texts.map((tx) => <th key={tx} className="px-2" style={{ color: DIMT }}>{tx}</th>)}</tr></thead>
            <tbody>
              {images.map((im, r) => (
                <tr key={im}>
                  <td className="pr-2 whitespace-nowrap">
                    <button type="button" onClick={() => setSel(r)} aria-pressed={sel === r}
                      className="px-3 py-2 rounded-lg border min-h-[40px]"
                      style={{ borderColor: sel === r ? YELLOW : GRID, color: sel === r ? YELLOW : "#eef0f3" }}>{im}</button>
                  </td>
                  {(sim[r] as number[]).map((v, c) => (
                    <td key={c} className="text-center rounded-lg px-3 py-2 viz-move"
                      style={{
                        background: `rgba(45,212,191,${(v * 0.85).toFixed(2)})`,
                        color: v > 0.5 ? "#06231e" : "#eef0f3",
                        outline: r === sel && c === best ? `2.5px solid ${YELLOW}` : "none",
                        fontWeight: r === c ? 700 : 400,
                      }}>{v.toFixed(2)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="font-mono2 text-sm mt-3" aria-live="polite">
          <span style={{ color: DIMT }}>zero-shot prediction for {images[sel]}: </span>
          <span style={{ color: YELLOW }}>{texts[best]}</span>
          <span style={{ color: DIMT }}> (cos {(row[best] ?? 0).toFixed(2)}) — no classifier trained</span>
        </p>
        <Readout items={[["objective", "bright diagonal"], ["space", "shared image+text"], ["dog↔horse", "0.34–0.38 (related!)"]]} />
      </Stage>
      <p className="text-sm text-[var(--dim)] mt-2">Tap an image row. Training pushes the diagonal up and everything else down (contrastive loss). Note dog↔horse similarity is elevated — the shared space captures semantic relatedness, enabling zero-shot labels the model was never explicitly taught.</p>
    </div>
  );
}

/* ---------- 10. Prompt engineering ---------- */
export function PromptViz() {
  const [fewShot, setFewShot] = useState(false);
  const [cot, setCot] = useState(false);
  const [system, setSystem] = useState(false);
  const quality = 35 + (fewShot ? 22 : 0) + (cot ? 30 : 0) + (system ? 13 : 0);
  const prompt = [
    system ? "SYSTEM: You are a maths tutor. Show steps, end with ANSWER: <value>." : null,
    fewShot ? "Q: Packs of 4 cost ₹60. Cost for 10 items, packs unsplittable?\nA: ceil(10/4)=3 packs → 3×60=180. ANSWER: 180" : null,
    "Q: Packs of 6 cost ₹90. Cost for 14 pens, packs unsplittable?",
    cot ? "Think step by step." : null,
  ].filter(Boolean).join("\n\n");
  const output = cot || fewShot
    ? "14 pens need ceil(14/6) = 3 packs (2 packs = 12 pens, not enough).\n3 × ₹90 = ₹270.\nANSWER: 270 ✓"
    : "14 × (₹90/6) = 14 × ₹15 = ₹210 ✗ (ignores unsplittable packs)";
  return (
    <div>
      <Stage label="Prompt builder: toggles for few-shot, chain-of-thought and system role change output quality">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>the prompt sent to the model</p>
        <pre className="rounded-2xl p-4 font-mono2 text-[13px] leading-relaxed whitespace-pre-wrap border" style={{ borderColor: GRID, background: "rgba(255,255,255,0.04)" }}>{prompt}</pre>
        <p className="font-mono2 text-xs mt-4 mb-2" style={{ color: DIMT }}>model output (same frozen model)</p>
        <pre className="rounded-2xl p-4 font-mono2 text-[13px] leading-relaxed whitespace-pre-wrap border viz-move"
          style={{ borderColor: cot || fewShot ? TEAL : PINK, background: "rgba(255,255,255,0.04)" }}>{output}</pre>
        <div className="mt-4">
          <Bar label="output quality" v={quality} max={100} color={quality > 75 ? GREEN : quality > 50 ? YELLOW : PINK} text={`${quality}%`} />
        </div>
        <Readout items={[["mode", fewShot ? "few-shot" : "zero-shot"], ["CoT", cot ? "on" : "off"], ["system role", system ? "set" : "none"], ["weights changed", "none"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={fewShot} primary={fewShot} onClick={() => setFewShot(!fewShot)}>Few-shot examples</Btn>
        <Btn pressed={cot} primary={cot} onClick={() => setCot(!cot)}>Chain-of-thought</Btn>
        <Btn pressed={system} primary={system} onClick={() => setSystem(!system)}>System role + format</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Same task, same model — only the prompt changes. Examples fix the method, CoT gives reasoning scratchpad, system role fixes format. Add JSON mode when code must parse the answer.</p>
    </div>
  );
}

export const VIZ5: Record<string, () => React.ReactElement> = {
  "ml-cost-function-loss-function": CostViz,
  "ml-data-cleaning": CleaningViz,
  "ml-t-sne": TsneViz,
  "ml-time-series-data": TimeSeriesViz,
  "ml-data-drift-model-drift": DriftViz,
  "ai-convolution-operation": CnnViz,
  "ai-rnn-hidden-state": RnnViz,
  "ai-diffusion-models-noise-denoising": DiffusionViz,
  "ai-clip-contrastive-learning": ClipViz,
  "ai-prompt-engineering": PromptViz,
};
