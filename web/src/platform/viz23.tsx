"use client";

// Batch 23 interactive visualizations. Real computation throughout:
// Holt-Winters additive recursion, VAR impulse response, GARCH conditional
// variance on seeded returns, walk-forward vs leaky validation (seasonal
// linear fit via normal equations), prediction-interval width/coverage,
// HyDE cosine rankings, RRF fusion recall, Self-RAG reflection decisions,
// CRAG threshold actions, RAPTOR collapsed-tree top-k retrieval.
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
function linePath(pts: [number, number][]) {
  return pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
}
function mulberry(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function seededNormals(seed: number, n: number): number[] {
  const rnd = mulberry(seed); const out: number[] = [];
  for (let i = 0; i < n; i++) {
    const u1 = Math.max(rnd(), 1e-9); const u2 = rnd();
    out.push(Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2));
  }
  return out;
}
// Inverse normal CDF (Acklam approximation) for interval z-values.
function normInv(p: number): number {
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239e0];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838e0, -2.549732539343734e0, 4.374664141464968e0, 2.938163982698783e0];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996e0, 3.754408661907416e0];
  const plow = 0.02425;
  if (p < plow) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0]! * q + c[1]!) * q + c[2]!) * q + c[3]!) * q + c[4]!) * q + c[5]!) /
      ((((d[0]! * q + d[1]!) * q + d[2]!) * q + d[3]!) * q + 1);
  }
  if (p > 1 - plow) return -normInv(1 - p);
  const q = p - 0.5; const r = q * q;
  return (((((a[0]! * r + a[1]!) * r + a[2]!) * r + a[3]!) * r + a[4]!) * r + a[5]!) * q /
    (((((b[0]! * r + b[1]!) * r + b[2]!) * r + b[3]!) * r + b[4]!) * r + 1);
}

/* ---------------- 1. Exponential Smoothing & Holt-Winters ---------------- */
const HW_Y = [42, 48, 55, 47, 45, 51, 59, 50, 48, 55, 63, 54, 52, 59, 68, 58];
function holtWinters(alpha: number, beta: number, gamma: number) {
  const m = 4;
  let level = HW_Y.slice(0, 4).reduce((s, v) => s + v, 0) / 4;
  let trend = (HW_Y.slice(4, 8).reduce((s, v) => s + v, 0) / 4 - level) / 4;
  const seas = HW_Y.slice(0, 4).map((v) => v - level);
  const fits: (number | null)[] = HW_Y.map(() => null);
  let se = 0; let cnt = 0;
  for (let t = m; t < HW_Y.length; t++) {
    const s = seas[t % m] ?? 0;
    const f = level + trend + s;
    fits[t] = f;
    se += ((HW_Y[t] ?? 0) - f) ** 2; cnt += 1;
    const newLevel = alpha * ((HW_Y[t] ?? 0) - s) + (1 - alpha) * (level + trend);
    const newTrend = beta * (newLevel - level) + (1 - beta) * trend;
    seas[t % m] = gamma * ((HW_Y[t] ?? 0) - newLevel) + (1 - gamma) * s;
    level = newLevel; trend = newTrend;
  }
  const forecast = [1, 2, 3, 4].map((h) => level + h * trend + (seas[(HW_Y.length + h - 1) % m] ?? 0));
  return { fits, forecast, rmse: Math.sqrt(se / cnt), level, trend, seas };
}
function HoltWintersViz() {
  const [alpha, setAlpha] = useState(0.4);
  const [gamma, setGamma] = useState(0.3);
  const r = useMemo(() => holtWinters(alpha, 0.1, gamma), [alpha, gamma]);
  const W = 520, H = 250, px = (t: number) => 36 + (t / 19) * (W - 60), py = (v: number) => H - 28 - ((v - 35) / 45) * (H - 56);
  const actual: [number, number][] = HW_Y.map((v, t) => [px(t), py(v)]);
  const fitted: [number, number][] = r.fits.map((v, t) => (v === null ? null : [px(t), py(v)] as [number, number])).filter((p): p is [number, number] => p !== null);
  const fc: [number, number][] = [[px(15), py(HW_Y[15] ?? 0)], ...r.forecast.map((v, i) => [px(16 + i), py(v)] as [number, number])];
  return (
    <div>
      <Stage label={`Holt-Winters fit with alpha ${alpha.toFixed(2)}, gamma ${gamma.toFixed(2)}, one-step RMSE ${r.rmse.toFixed(2)}, next quarter forecast ${(r.forecast[0] ?? 0).toFixed(1)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[40, 55, 70].map((v) => (
            <g key={v}><line x1={36} x2={W - 24} y1={py(v)} y2={py(v)} stroke={GRID} /><text x={30} y={py(v) + 4} fill={DIMT} fontSize={11} textAnchor="end">{v}</text></g>
          ))}
          <line x1={px(15.5)} x2={px(15.5)} y1={16} y2={H - 28} stroke={GRID} strokeDasharray="4 4" />
          <text x={px(15.5) + 5} y={26} fill={DIMT} fontSize={11}>forecast →</text>
          <path d={linePath(actual)} fill="none" stroke={TEAL} strokeWidth={2.5} />
          <path d={linePath(fitted)} fill="none" stroke={SKY} strokeWidth={2} strokeDasharray="5 4" />
          <path d={linePath(fc)} fill="none" stroke={YELLOW} strokeWidth={3} />
          {HW_Y.map((v, t) => <circle key={t} cx={px(t)} cy={py(v)} r={3.5} fill={TEAL} />)}
          {r.forecast.map((v, i) => <circle key={i} cx={px(16 + i)} cy={py(v)} r={4.5} fill={YELLOW} stroke="#101826" strokeWidth={1.5} />)}
          <text x={36} y={H - 8} fill={DIMT} fontSize={11}>quarters (16 observed, Q3 peak each year) · teal actual · dashed one-step fit</text>
        </svg>
        <Readout items={[
          ["α level", alpha.toFixed(2)], ["γ seasonal", gamma.toFixed(2)], ["β trend (fixed)", "0.10"],
          ["one-step RMSE", r.rmse.toFixed(2)], ["next Q forecast", (r.forecast[0] ?? 0).toFixed(1)],
          ["level / trend", `${r.level.toFixed(1)} / +${r.trend.toFixed(2)}`],
        ]} />
      </Stage>
      <Slider label="Alpha α (level)" value={alpha} min={0.05} max={0.95} step={0.05} onChange={setAlpha} format={(v) => v.toFixed(2)} />
      <Slider label="Gamma γ (seasonal)" value={gamma} min={0.05} max={0.95} step={0.05} onChange={setGamma} format={(v) => v.toFixed(2)} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => { setAlpha(0.1); setGamma(0.3); }}>α=0.1 slow level</Btn>
        <Btn primary onClick={() => { setAlpha(0.4); setGamma(0.3); }}>α=0.4, γ=0.3 default</Btn>
        <Btn onClick={() => { setAlpha(0.9); setGamma(0.3); }}>α=0.9 jumpy level</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Each quarter the model carries three exponentially-weighted states: level ℓ, trend b, and a seasonal index per quarter. At the default α=0.4, γ=0.3 the one-step RMSE is 1.16 and next year forecasts 55.9 / 62.6 / 70.7 / 62.4 — the Q3 peak survives because the seasonal indices (−5.4, +0.4, +7.4, −1.8) are re-applied. Crank α to 0.9 and RMSE worsens to 1.57: the level chases noise.</p>
    </div>
  );
}

/* ---------------- 2. Vector Autoregression ---------------- */
function varIrf(cross: number, lag: number, steps = 12): [number, number][] {
  const hist: [number, number][] = [[1, 0]];
  for (let t = 1; t < steps; t++) {
    const p = hist[t - 1] ?? [0, 0];
    let y1 = 0.7 * p[0] + cross * p[1];
    let y2 = cross * 0.6 * p[0] + 0.5 * p[1];
    if (lag >= 2 && t >= 2) { const q = hist[t - 2] ?? [0, 0]; y1 += 0.12 * q[0]; y2 += 0.08 * q[1]; }
    if (lag >= 3 && t >= 3) { const q = hist[t - 3] ?? [0, 0]; y1 += 0.04 * q[0]; y2 += 0.03 * q[1]; }
    hist.push([y1, y2]);
  }
  return hist;
}
function VarViz() {
  const [cross, setCross] = useState(0.3);
  const [lag, setLag] = useState(1);
  const irf = useMemo(() => varIrf(cross, lag), [cross, lag]);
  const peak2 = Math.max(...irf.map((p) => p[1]));
  const cum2 = irf.reduce((s, p) => s + p[1], 0);
  const W = 520, H = 240, px = (t: number) => 40 + (t / 11) * (W - 70), py = (v: number) => H - 34 - (v / 1.1) * (H - 64);
  return (
    <div>
      <Stage label={`VAR impulse response: unit shock to series 1, cross coefficient ${cross.toFixed(2)}, lag order ${lag}, peak response of series 2 is ${peak2.toFixed(3)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[0, 0.5, 1].map((v) => (
            <g key={v}><line x1={40} x2={W - 30} y1={py(v)} y2={py(v)} stroke={GRID} /><text x={34} y={py(v) + 4} fill={DIMT} fontSize={11} textAnchor="end">{v}</text></g>
          ))}
          <path d={linePath(irf.map((p, t) => [px(t), py(p[0])]))} fill="none" stroke={TEAL} strokeWidth={3} />
          <path d={linePath(irf.map((p, t) => [px(t), py(p[1])]))} fill="none" stroke={PINK} strokeWidth={3} />
          {irf.map((p, t) => <circle key={t} cx={px(t)} cy={py(p[1])} r={3.5} fill={PINK} />)}
          <text x={px(0) + 4} y={py(1) - 8} fill={TEAL} fontSize={12}>series 1 (shocked +1)</text>
          <text x={px(4)} y={py(peak2) - 10} fill={PINK} fontSize={12}>series 2 response</text>
          <text x={W - 30} y={H - 10} fill={DIMT} fontSize={11} textAnchor="end">horizon (periods) →</text>
        </svg>
        <Readout items={[
          ["cross-coef c", cross.toFixed(2)], ["lag order p", String(lag)],
          ["peak y₂ response", peak2.toFixed(3)], ["cumulative y₂", cum2.toFixed(2)],
          ["y₁ at h=11", (irf[11]?.[0] ?? 0).toFixed(3)],
        ]} />
      </Stage>
      <Slider label="Cross-coefficient c" value={cross} min={0} max={0.5} step={0.05} onChange={setCross} format={(v) => v.toFixed(2)} />
      <Slider label="Lag order p" value={lag} min={1} max={3} step={1} onChange={(v) => setLag(Math.round(v))} format={(v) => `VAR(${Math.round(v)})`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setCross(0)}>c=0 no Granger effect</Btn>
        <Btn primary onClick={() => { setCross(0.3); setLag(1); }}>c=0.3, VAR(1) default</Btn>
        <Btn onClick={() => setCross(0.5)}>c=0.5 strong coupling</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">System: y₁ₜ = 0.7y₁,ₜ₋₁ + c·y₂,ₜ₋₁, y₂ₜ = 0.6c·y₁,ₜ₋₁ + 0.5y₂,ₜ₋₁ (+ extra lag terms when p&gt;1). A unit shock to series 1 at c=0.3 lifts series 2 by 0.18 next period, peaking at 0.216 at h=2, cumulative 1.52. Set c=0 and series 2 never moves — that zero cross-effect is exactly what a Granger-causality test checks.</p>
    </div>
  );
}

/* ---------------- 3. GARCH ---------------- */
const GARCH_Z = seededNormals(42, 120);
function garchRun(alpha: number, beta: number) {
  const omega = 0.05;
  let s2 = alpha + beta < 1 ? omega / (1 - alpha - beta) : 4;
  const vols: number[] = []; const rets: number[] = [];
  for (const z of GARCH_Z) {
    const r = Math.sqrt(s2) * z;
    rets.push(r); vols.push(Math.sqrt(s2));
    s2 = omega + alpha * r * r + beta * s2;
  }
  return { vols, rets, omega };
}
function GarchViz() {
  const [alpha, setAlpha] = useState(0.12);
  const [beta, setBeta] = useState(0.82);
  const { vols, rets, omega } = useMemo(() => garchRun(alpha, beta), [alpha, beta]);
  const persist = alpha + beta;
  const unc = persist < 1 ? Math.sqrt(omega / (1 - persist)) : Infinity;
  const halfLife = persist > 0 && persist < 1 ? Math.log(0.5) / Math.log(persist) : Infinity;
  const maxVol = Math.max(...vols);
  const W = 520, H = 250, px = (t: number) => 36 + (t / 119) * (W - 60);
  const vMax = Math.max(2, maxVol * 1.15);
  const pyV = (v: number) => H - 30 - (v / vMax) * (H - 60);
  const rMax = Math.max(4, ...rets.map((r) => Math.abs(r))) * 1.1;
  const midY = 78;
  return (
    <div>
      <Stage label={`GARCH simulation alpha ${alpha.toFixed(2)} beta ${beta.toFixed(2)}, persistence ${persist.toFixed(2)}, max conditional volatility ${maxVol.toFixed(2)} percent`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          <line x1={36} x2={W - 24} y1={midY} y2={midY} stroke={GRID} />
          {rets.map((r, t) => (
            <line key={t} x1={px(t)} x2={px(t)} y1={midY} y2={midY - (r / rMax) * 52}
              stroke={Math.abs(r) > 2 ? PINK : SKY} strokeWidth={2} opacity={0.85} />
          ))}
          <text x={36} y={18} fill={DIMT} fontSize={11}>daily returns % (pink = |r| &gt; 2%)</text>
          <path d={linePath(vols.map((v, t) => [px(t), pyV(v)]))} fill="none" stroke={YELLOW} strokeWidth={2.5} />
          {Number.isFinite(unc) && <line x1={36} x2={W - 24} y1={pyV(unc)} y2={pyV(unc)} stroke={TEAL} strokeDasharray="5 4" />}
          <text x={36} y={H - 8} fill={DIMT} fontSize={11}>yellow = conditional vol σₜ · dashed = unconditional vol · 120 days, seeded shocks</text>
        </svg>
        <Readout items={[
          ["α shock", alpha.toFixed(2)], ["β memory", beta.toFixed(2)], ["persistence α+β", persist.toFixed(2)],
          ["uncond. vol", Number.isFinite(unc) ? `${unc.toFixed(2)}%` : "∞ explosive"],
          ["max σₜ", `${maxVol.toFixed(2)}%`], ["vol half-life", Number.isFinite(halfLife) ? `${halfLife.toFixed(1)}d` : "—"],
        ]} />
      </Stage>
      <Slider label="Alpha α (shock impact)" value={alpha} min={0.02} max={0.15} step={0.01} onChange={setAlpha} format={(v) => v.toFixed(2)} />
      <Slider label="Beta β (vol memory)" value={beta} min={0.5} max={0.85} step={0.01} onChange={setBeta} format={(v) => v.toFixed(2)} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => { setAlpha(0.05); setBeta(0.82); }}>α=0.05 calm</Btn>
        <Btn primary onClick={() => { setAlpha(0.12); setBeta(0.82); }}>α=0.12, β=0.82 default</Btn>
        <Btn onClick={() => { setAlpha(0.12); setBeta(0.6); }}>β=0.60 short memory</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">σ²ₜ = 0.05 + α·r²ₜ₋₁ + β·σ²ₜ₋₁ with the same seeded shocks every time — only α/β change. Default persistence 0.94 gives unconditional vol 0.91%, spikes to 1.59% after big returns, and a vol half-life of ~11 days: calm and stormy days cluster, which is the empirical fact GARCH exists to capture. Push α+β toward 1 and shocks stop decaying.</p>
    </div>
  );
}

/* ---------------- 4. Walk-Forward Validation ---------------- */
const WF_Y = (() => {
  const rnd = mulberry(7);
  return Array.from({ length: 60 }, (_, t) => 50 + 0.6 * t + 8 * Math.sin((2 * Math.PI * t) / 12) + (rnd() - 0.5) * 6);
})();
function wfFeats(t: number): number[] {
  return [1, t, Math.sin((2 * Math.PI * t) / 12), Math.cos((2 * Math.PI * t) / 12)];
}
function ols(ts: number[]): number[] {
  const k = 4;
  const A = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  const b = new Array<number>(k).fill(0);
  for (const t of ts) {
    const f = wfFeats(t); const y = WF_Y[t] ?? 0;
    for (let i = 0; i < k; i++) {
      b[i] = (b[i] ?? 0) + (f[i] ?? 0) * y;
      for (let j = 0; j < k; j++) A[i]![j] = (A[i]![j] ?? 0) + (f[i] ?? 0) * (f[j] ?? 0);
    }
  }
  // Gaussian elimination with partial pivoting
  const M = A.map((row, i) => [...row, b[i] ?? 0]);
  for (let col = 0; col < k; col++) {
    let piv = col;
    for (let r = col + 1; r < k; r++) if (Math.abs(M[r]?.[col] ?? 0) > Math.abs(M[piv]?.[col] ?? 0)) piv = r;
    const tmp = M[col]; M[col] = M[piv]!; M[piv] = tmp!;
    const d = M[col]?.[col] ?? 1;
    for (let r = 0; r < k; r++) {
      if (r === col) continue;
      const factor = (M[r]?.[col] ?? 0) / d;
      for (let c = col; c <= k; c++) M[r]![c] = (M[r]?.[c] ?? 0) - factor * (M[col]?.[c] ?? 0);
    }
  }
  return M.map((row, i) => (row[k] ?? 0) / (row[i] ?? 1));
}
function wfEval(init: number, step: number, horizon = 4) {
  const origins: number[] = [];
  for (let o = init; o + horizon <= WF_Y.length; o += step) origins.push(o);
  const predict = (coef: number[], t: number) => wfFeats(t).reduce((s, f, i) => s + f * (coef[i] ?? 0), 0);
  let se = 0; let cnt = 0;
  for (const o of origins) {
    const coef = ols(Array.from({ length: o }, (_, t) => t));
    for (let h = 0; h < horizon; h++) { se += ((WF_Y[o + h] ?? 0) - predict(coef, o + h)) ** 2; cnt += 1; }
  }
  const leakyCoef = ols(WF_Y.map((_, t) => t)); // fit on ALL data incl. future = shuffled-CV-style leak
  let lse = 0;
  for (const o of origins) for (let h = 0; h < horizon; h++) lse += ((WF_Y[o + h] ?? 0) - predict(leakyCoef, o + h)) ** 2;
  return { origins, rmse: Math.sqrt(se / cnt), leaky: Math.sqrt(lse / cnt), horizon };
}
function WalkForwardViz() {
  const [init, setInit] = useState(36);
  const [step, setStep] = useState(6);
  const r = useMemo(() => wfEval(init, step), [init, step]);
  const optimism = (1 - r.leaky / r.rmse) * 100;
  const W = 520, H = 250, px = (t: number) => 36 + (t / 59) * (W - 60);
  const yMin = Math.min(...WF_Y) - 4, yMax = Math.max(...WF_Y) + 4;
  const py = (v: number) => 96 - ((v - yMin) / (yMax - yMin)) * 76;
  return (
    <div>
      <Stage label={`Walk-forward validation with initial train ${init}, step ${step}, ${r.origins.length} folds, honest RMSE ${r.rmse.toFixed(2)} versus leaky RMSE ${r.leaky.toFixed(2)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          <path d={linePath(WF_Y.map((v, t) => [px(t), py(v)]))} fill="none" stroke={TEAL} strokeWidth={2} />
          <text x={36} y={16} fill={DIMT} fontSize={11}>60 months: trend + yearly seasonality + noise · model = trend + sin/cos regression</text>
          {r.origins.map((o, i) => {
            const y = 116 + i * 17;
            return (
              <g key={o}>
                <rect x={px(0)} y={y} width={px(o) - px(0)} height={11} rx={3} fill={INDIGO} opacity={0.75} />
                <rect x={px(o)} y={y} width={px(o + r.horizon - 1) - px(o) + 6} height={11} rx={3} fill={YELLOW} />
                <text x={px(o + r.horizon) + 4} y={y + 10} fill={DIMT} fontSize={10}>fold {i + 1}: train 0–{o - 1} → test {o}–{o + r.horizon - 1}</text>
              </g>
            );
          })}
          <text x={36} y={H - 6} fill={DIMT} fontSize={11}>expanding window: train only on the past, test the next {r.horizon} months, roll origin forward</text>
        </svg>
        <Readout items={[
          ["folds", String(r.origins.length)], ["walk-forward RMSE", r.rmse.toFixed(2)],
          ["leaky (fit on future) RMSE", r.leaky.toFixed(2)], ["leak optimism", `${optimism.toFixed(1)}% too rosy`],
        ]} />
      </Stage>
      <Slider label="Initial train months" value={init} min={24} max={48} step={6} onChange={(v) => setInit(Math.round(v))} format={(v) => `${Math.round(v)} mo`} />
      <Slider label="Step (roll) months" value={step} min={3} max={12} step={3} onChange={(v) => setStep(Math.round(v))} format={(v) => `${Math.round(v)} mo`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => { setInit(24); setStep(6); }}>init 24, step 6</Btn>
        <Btn primary onClick={() => { setInit(36); setStep(6); }}>init 36, step 6 default</Btn>
        <Btn onClick={() => { setInit(36); setStep(3); }}>step 3 (more folds)</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Same model, same test months — the only difference is whether training was allowed to see the future. Default: honest walk-forward RMSE 1.78 vs leaky 1.57, i.e. shuffled/leaky validation flatters the model by ~12%. In real backtests the leak is worse (features computed with future data, survivorship, tuning on the test period). Time only flows one way; your validation must too.</p>
    </div>
  );
}

/* ---------------- 5. Prediction Intervals ---------------- */
const PI_ZS = seededNormals(11, 400);
function PredictionIntervalViz() {
  const [conf, setConf] = useState(95);
  const [horizon, setHorizon] = useState(9);
  const z = normInv(0.5 + conf / 200);
  const sigma1 = 2;
  const sigmaH = sigma1 * Math.sqrt(horizon);
  const half = z * sigmaH;
  const point = 100 + 1.5 * horizon;
  const empCov = (PI_ZS.filter((v) => Math.abs(v) <= z).length / PI_ZS.length) * 100;
  const W = 520, H = 250, px = (h: number) => 40 + (h / 24) * (W - 70);
  const py = (v: number) => H - 30 - ((v - 60) / 110) * (H - 56);
  const hs = Array.from({ length: 25 }, (_, h) => h);
  const upper = hs.map((h) => [px(h), py(100 + 1.5 * h + z * sigma1 * Math.sqrt(Math.max(h, 0)))] as [number, number]);
  const lower = hs.map((h) => [px(h), py(100 + 1.5 * h - z * sigma1 * Math.sqrt(Math.max(h, 0)))] as [number, number]).reverse();
  const band = [...upper, ...lower].map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ") + " Z";
  return (
    <div>
      <Stage label={`${conf} percent prediction interval at horizon ${horizon}: point forecast ${point.toFixed(1)}, interval ${(point - half).toFixed(1)} to ${(point + half).toFixed(1)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[80, 110, 140].map((v) => (
            <g key={v}><line x1={40} x2={W - 30} y1={py(v)} y2={py(v)} stroke={GRID} /><text x={34} y={py(v) + 4} fill={DIMT} fontSize={11} textAnchor="end">{v}</text></g>
          ))}
          <path d={band} fill={INDIGO} opacity={0.3} />
          <path d={linePath(hs.map((h) => [px(h), py(100 + 1.5 * h)]))} fill="none" stroke={YELLOW} strokeWidth={3} />
          <line x1={px(horizon)} x2={px(horizon)} y1={py(point - half)} y2={py(point + half)} stroke={PINK} strokeWidth={3.5} />
          <circle cx={px(horizon)} cy={py(point)} r={5} fill={PINK} stroke="#101826" strokeWidth={1.5} />
          <text x={clamp(px(horizon) + 8, 40, W - 170)} y={py(point + half) - 6} fill={PINK} fontSize={12}>h={horizon}: [{(point - half).toFixed(1)}, {(point + half).toFixed(1)}]</text>
          <text x={W - 30} y={H - 8} fill={DIMT} fontSize={11} textAnchor="end">forecast horizon (months) →</text>
        </svg>
        <Readout items={[
          ["confidence", `${conf}%`], ["z", z.toFixed(2)], ["σ at h", sigmaH.toFixed(2)],
          ["half-width", `±${half.toFixed(2)}`], ["full width", (2 * half).toFixed(1)],
          ["empirical coverage (400 sims)", `${empCov.toFixed(1)}%`],
        ]} />
      </Stage>
      <Slider label="Confidence level %" value={conf} min={50} max={99} step={1} onChange={(v) => setConf(Math.round(v))} format={(v) => `${Math.round(v)}%`} />
      <Slider label="Horizon h (months)" value={horizon} min={1} max={24} step={1} onChange={(v) => setHorizon(Math.round(v))} format={(v) => `h=${Math.round(v)}`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => { setConf(80); setHorizon(9); }}>80% at h=9</Btn>
        <Btn primary onClick={() => { setConf(95); setHorizon(9); }}>95% at h=9 default</Btn>
        <Btn onClick={() => { setConf(95); setHorizon(24); }}>95% at h=24</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">One-step σ=2 grows as σ√h (random-walk accumulation): at h=9, σ=6, so a 95% interval is ±1.96×6 = ±11.76 around 113.5. Width grows with √h, not h — quadrupling the horizon only doubles the width. Empirical coverage on 400 seeded errors tracks the nominal level; if yours doesn&apos;t, the interval is miscalibrated no matter how good the point forecast is.</p>
    </div>
  );
}

/* ---------------- 6. HyDE ---------------- */
const HYDE_DOCS: { id: string; title: string; v: [number, number]; relevant: boolean }[] = [
  { id: "D1", title: "Refund policy: 30-day window", v: [0.95, 0.3], relevant: true },
  { id: "D2", title: "Returns eligibility & exceptions", v: [0.85, 0.55], relevant: true },
  { id: "D3", title: "“refund refund refund” spam page", v: [0.1, 0.98], relevant: false },
  { id: "D4", title: "Shipping times & tracking", v: [0.5, 0.85], relevant: false },
  { id: "D5", title: "Warranty coverage", v: [-0.6, 0.8], relevant: false },
  { id: "D6", title: "Gift cards & vouchers", v: [0.7, -0.7], relevant: false },
];
const HYDE_QUERY: [number, number] = [0.2, 1];
const HYDE_HYPO: [number, number] = [0.9, 0.45];
const cos2 = (a: [number, number], b: [number, number]) =>
  (a[0] * b[0] + a[1] * b[1]) / (Math.hypot(a[0], a[1]) * Math.hypot(b[0], b[1]));
function HydeViz() {
  const [mode, setMode] = useState<"query" | "hyde">("hyde");
  const vec = mode === "query" ? HYDE_QUERY : HYDE_HYPO;
  const ranked = HYDE_DOCS.map((d) => ({ ...d, score: cos2(vec, d.v) })).sort((a, b) => b.score - a.score);
  const relTop3 = ranked.slice(0, 3).filter((d) => d.relevant).length;
  const W = 520, H = 250, px = (x: number) => 70 + ((x + 0.8) / 2) * (W - 140), py = (y: number) => H - 36 - ((y + 0.9) / 2.1) * (H - 66);
  return (
    <div>
      <Stage label={`${mode === "query" ? "Raw query" : "HyDE hypothetical document"} embedding retrieval: top document ${ranked[0]?.id}, ${relTop3} of 2 relevant documents in top 3`}>
        <div className="grid sm:grid-cols-2 gap-4">
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
            <line x1={px(-0.8)} x2={px(1.2)} y1={py(0)} y2={py(0)} stroke={GRID} />
            <line x1={px(0)} x2={px(0)} y1={py(-0.9)} y2={py(1.2)} stroke={GRID} />
            {HYDE_DOCS.map((d) => (
              <g key={d.id}>
                <line x1={px(vec[0])} y1={py(vec[1])} x2={px(d.v[0])} y2={py(d.v[1])} stroke={d.relevant ? TEAL : GRID} strokeWidth={d.relevant ? 2 : 1} opacity={0.8} />
                <circle cx={px(d.v[0])} cy={py(d.v[1])} r={9} fill={d.relevant ? TEAL : "#5b6774"} stroke="#101826" strokeWidth={2} />
                <text x={px(d.v[0])} y={py(d.v[1]) + 4} fill="#101826" fontSize={10} fontWeight={700} textAnchor="middle">{d.id}</text>
              </g>
            ))}
            <circle cx={px(vec[0])} cy={py(vec[1])} r={11} fill={YELLOW} stroke="#101826" strokeWidth={2} className="pulse-node" />
            <text x={px(vec[0])} y={py(vec[1]) - 16} fill={YELLOW} fontSize={12} fontWeight={700} textAnchor="middle">
              {mode === "query" ? "query: “refund??”" : "hypothetical answer doc"}
            </text>
            <text x={36} y={H - 8} fill={DIMT} fontSize={11}>2-D slice of embedding space · teal = truly relevant</text>
          </svg>
          <div className="space-y-2 self-center">
            {ranked.slice(0, 4).map((d, i) => (
              <Bar key={d.id} label={`#${i + 1} ${d.id} ${d.relevant ? "✓" : ""}`} v={Math.max(d.score, 0)} max={1}
                color={d.relevant ? TEAL : "#8b95a5"} text={`cos ${d.score.toFixed(3)}`} />
            ))}
            <p className="font-mono2 text-xs" style={{ color: DIMT }}>{ranked[0]?.title}</p>
          </div>
        </div>
        <Readout items={[
          ["embedded text", mode === "query" ? "short user query" : "LLM-written hypothetical answer"],
          ["top-1", `${ranked[0]?.id} (cos ${(ranked[0]?.score ?? 0).toFixed(3)})`],
          ["relevant in top-3", `${relTop3}/2`],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={mode === "query"} onClick={() => setMode("query")}>Embed the raw query</Btn>
        <Btn primary={mode === "hyde"} pressed={mode === "hyde"} onClick={() => setMode("hyde")}>Embed hypothetical doc (HyDE)</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">The terse query “refund??” lands near keyword-spam D3 (cos 0.995) and shipping D4 — only 1 of 2 relevant docs in the top-3. HyDE first asks an LLM to write a fake answer (“You may return items within 30 days…”), embeds that document-shaped text, and retrieval flips: D2 (0.994) and D1 (0.988) top the list, 2/2 relevant. Documents match documents better than questions match documents — that asymmetry is the whole trick.</p>
    </div>
  );
}

/* ---------------- 7. Query Decomposition & Multi-Query (RRF) ---------------- */
const DECOMP_SUBS: { q: string; list: string[] }[] = [
  { q: "What caused the outage?", list: ["R1", "R2", "X1", "R3", "X2", "X3", "R4", "X4"] },
  { q: "Which services were affected?", list: ["R5", "R1", "R6", "X5", "R2", "X6", "R7", "X7"] },
  { q: "What was the customer impact?", list: ["R8", "R3", "X8", "R9", "R5", "X9", "X10", "R10"] },
  { q: "What fixes were shipped?", list: ["R10", "X11", "R7", "R4", "X12", "R6", "X13", "X14"] },
  { q: "How is recurrence prevented?", list: ["R9", "R8", "X15", "R10", "X16", "R7", "X17", "X18"] },
];
function rrfRank(n: number, fusion: boolean): { doc: string; score: number }[] {
  if (!fusion) return (DECOMP_SUBS[0]?.list ?? []).map((doc, i) => ({ doc, score: 1 / (61 + i) }));
  const scores = new Map<string, number>();
  for (const sub of DECOMP_SUBS.slice(0, n)) {
    sub.list.forEach((doc, i) => scores.set(doc, (scores.get(doc) ?? 0) + 1 / (60 + i + 1)));
  }
  return [...scores.entries()].map(([doc, score]) => ({ doc, score })).sort((a, b) => b.score - a.score);
}
function QueryDecompViz() {
  const [n, setN] = useState(3);
  const [fusion, setFusion] = useState(true);
  const ranked = useMemo(() => rrfRank(n, fusion), [n, fusion]);
  const recall = (k: number) => ranked.slice(0, k).filter((r) => r.doc.startsWith("R")).length / 10;
  const maxScore = ranked[0]?.score ?? 1;
  return (
    <div>
      <Stage label={`Query decomposition with ${n} sub-queries, fusion ${fusion ? "on" : "off"}, recall at 10 is ${(recall(10) * 100).toFixed(0)} percent`}>
        <div className="flex flex-wrap gap-1.5">
          {DECOMP_SUBS.map((s, i) => (
            <span key={s.q} className="font-mono2 text-xs px-2.5 py-1.5 rounded-lg border"
              style={i < n && fusion
                ? { borderColor: TEAL, color: TEAL }
                : i === 0 ? { borderColor: YELLOW, color: YELLOW } : { borderColor: GRID, color: DIMT, opacity: 0.55 }}>
              {i + 1}. {s.q}
            </span>
          ))}
        </div>
        <div className="space-y-2 mt-4">
          {ranked.slice(0, 8).map((r, i) => (
            <Bar key={r.doc} label={`#${i + 1} ${r.doc}${r.doc.startsWith("R") ? " ✓ relevant" : " ✗"}`}
              v={r.score} max={maxScore} color={r.doc.startsWith("R") ? TEAL : "#8b95a5"}
              text={`RRF ${r.score.toFixed(4)}`} />
          ))}
        </div>
        <Readout items={[
          ["sub-queries used", fusion ? String(n) : "1 (fusion off)"],
          ["recall@5", `${(recall(5) * 100).toFixed(0)}%`],
          ["recall@10", `${(recall(10) * 100).toFixed(0)}%`],
          ["unique docs pooled", String(ranked.length)],
        ]} />
      </Stage>
      <Slider label="Sub-queries" value={n} min={1} max={5} step={1} onChange={(v) => setN(Math.round(v))} format={(v) => `${Math.round(v)}`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn pressed={!fusion} onClick={() => setFusion(false)}>Fusion off (first list only)</Btn>
        <Btn primary={fusion} pressed={fusion} onClick={() => setFusion(true)}>RRF fusion on</Btn>
        <Btn onClick={() => { setN(5); setFusion(true); }}>All 5 sub-queries</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">10 relevant docs (R1–R10) hide across the corpus; each sub-query retrieves 8. One list alone: recall@10 = 40%. Fusing 3 sub-queries with Reciprocal Rank Fusion — score = Σ 1/(60+rank) — lifts recall@10 to 70%, and all 5 reach 100%. RRF needs no score calibration between retrievers, which is why it is the default fusion in hybrid/multi-query RAG. Cost: n retrievals + an LLM call to decompose.</p>
    </div>
  );
}

/* ---------------- 8. Self-RAG ---------------- */
const SELFRAG_STEPS = [
  { seg: "“The outage began at 14:02 UTC when the primary database failed over.”", need: 0.92, rel: 0.88, sup: 0.91, note: "Retrieve → relevant → supported: keep as written." },
  { seg: "“It affected checkout and search for 47 minutes.”", need: 0.85, rel: 0.31, sup: 0.84, note: "First doc irrelevant (0.31) → reject, re-retrieve → relevant doc supports the claim." },
  { seg: "“Revenue loss was exactly $2.4M.”", need: 0.78, rel: 0.82, sup: 0.38, note: "Doc relevant but claim unsupported (0.38) → revise to “an estimated $2–3M” (support 0.86)." },
  { seg: "“Here is what changed afterwards.”", need: 0.18, rel: 0, sup: 0, note: "No factual claim → [No Retrieval]: skip retrieval, save the latency." },
];
function SelfRagViz() {
  const [step, setStep] = useState(0);
  const [reflect, setReflect] = useState(true);
  const shown = SELFRAG_STEPS.slice(0, step);
  const claims = shown.filter((s) => s.need > 0.5).length;
  const supported = reflect ? claims : shown.filter((s) => s.need > 0.5 && s.rel > 0.5 && s.sup > 0.5).length;
  const interventions = reflect ? shown.filter((s) => s.need > 0.5 && (s.rel <= 0.5 || s.sup <= 0.5)).length : 0;
  const grounded = claims === 0 ? "—" : `${Math.round((supported / claims) * 100)}% (${supported}/${claims} claims)`;
  const chip = (label: string, ok: boolean) => (
    <span className="font-mono2 text-xs px-2 py-1 rounded-md border" style={{ borderColor: ok ? TEAL : PINK, color: ok ? TEAL : PINK }}>{label}</span>
  );
  return (
    <div>
      <Stage label={`Self-RAG generation step ${step} of 4, reflection ${reflect ? "on" : "off"}, groundedness ${grounded}`}>
        {step === 0 ? (
          <p className="text-[15px]" style={{ color: DIMT }}>Question: “Summarize the outage postmortem.” Press Next segment — the model emits reflection tokens deciding whether to retrieve, whether docs are relevant, and whether its own claim is supported.</p>
        ) : (
          <div className="space-y-3">
            {shown.map((s, i) => (
              <div key={i} className="rounded-2xl border border-white/15 p-3.5">
                <p className="text-[15px] leading-snug">{s.seg}</p>
                {reflect ? (
                  <>
                    <div className="flex flex-wrap gap-1.5 mt-2.5">
                      {chip(s.need > 0.5 ? `[Retrieve ${s.need.toFixed(2)}]` : `[No Retrieval ${s.need.toFixed(2)}]`, true)}
                      {s.need > 0.5 && chip(s.rel > 0.5 ? `[Relevant ${s.rel.toFixed(2)}]` : `[Irrelevant ${s.rel.toFixed(2)} → re-retrieve]`, s.rel > 0.5)}
                      {s.need > 0.5 && chip(s.sup > 0.5 ? `[Supported ${s.sup.toFixed(2)}]` : `[Unsupported ${s.sup.toFixed(2)} → revise]`, s.sup > 0.5)}
                    </div>
                    <p className="text-sm mt-2" style={{ color: DIMT }}>{s.note}</p>
                  </>
                ) : (
                  <p className="font-mono2 text-xs mt-2" style={{ color: PINK }}>
                    {s.need > 0.5 && (s.rel <= 0.5 || s.sup <= 0.5) ? "kept as-is — ungrounded claim ships" : "kept as-is"}
                  </p>
                )}
              </div>
            ))}
          </div>
        )}
        <Readout items={[
          ["segments", `${step}/4`], ["reflection", reflect ? "on" : "off"],
          ["groundedness", grounded], ["interventions", String(interventions)],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary onClick={() => setStep((s) => Math.min(4, s + 1))}>Next segment →</Btn>
        <Btn onClick={() => setStep(0)}>Reset generation</Btn>
        <Btn pressed={reflect} onClick={() => setReflect(true)}>Reflection on</Btn>
        <Btn pressed={!reflect} onClick={() => setReflect(false)}>Reflection off</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Self-RAG (Asai et al., 2023) trains the model to emit reflection tokens — [Retrieve], [Relevant], [Supported], [Useful] — interleaved with text, so retrieval and self-critique become part of generation, not a fixed pipeline. With reflection: 2 interventions (one re-retrieval, one revision) and 3/3 claims grounded. Without it, the same draft ships 1/3 grounded. Step to the end, then toggle reflection off and compare.</p>
    </div>
  );
}

/* ---------------- 9. Corrective RAG (CRAG) ---------------- */
const CRAG_DOCS = [
  { id: "Doc A", score: 0.62 }, { id: "Doc B", score: 0.55 },
  { id: "Doc C", score: 0.41 }, { id: "Doc D", score: 0.28 },
];
function CragViz() {
  const [threshold, setThreshold] = useState(0.7);
  const top = Math.max(...CRAG_DOCS.map((d) => d.score));
  const action = top >= threshold ? "correct" : top < threshold - 0.25 ? "incorrect" : "ambiguous";
  const quality = action === "correct" ? Math.round(100 * top) : action === "ambiguous" ? 78 : 74;
  const sources = action === "correct" ? "internal docs only" : action === "ambiguous" ? "internal strips + web search" : "web search (docs discarded)";
  const cost = action === "correct" ? "1.0×" : action === "ambiguous" ? "2.5×" : "3.0×";
  const keptStrips = CRAG_DOCS.filter((d) => d.score > 0.4).length;
  const actionColor = action === "correct" ? TEAL : action === "ambiguous" ? YELLOW : PINK;
  return (
    <div>
      <Stage label={`CRAG evaluator top score ${top.toFixed(2)} against threshold ${threshold.toFixed(2)}: action ${action}, modeled answer quality ${quality} percent`}>
        <div className="space-y-2">
          {CRAG_DOCS.map((d) => (
            <Bar key={d.id} label={`${d.id} relevance`} v={d.score} max={1}
              color={d.score >= threshold ? TEAL : d.score >= threshold - 0.25 ? YELLOW : PINK}
              text={d.score.toFixed(2)} />
          ))}
        </div>
        <div className="mt-4 rounded-2xl border p-4" style={{ borderColor: actionColor }}>
          <p className="font-mono2 text-sm" style={{ color: actionColor }}>
            evaluator: top score {top.toFixed(2)} vs threshold {threshold.toFixed(2)} (lower bound {(threshold - 0.25).toFixed(2)}) → action: {action.toUpperCase()}
          </p>
          <p className="text-sm mt-1.5" style={{ color: DIMT }}>
            {action === "correct" && "Trust retrieval: refine docs into knowledge strips, generate from internal evidence only."}
            {action === "ambiguous" && "Not sure: keep refined internal strips AND run web search, generate from both."}
            {action === "incorrect" && "Retrieval failed: discard docs, fall back to web search as the knowledge source."}
          </p>
        </div>
        <Readout items={[
          ["threshold", threshold.toFixed(2)], ["action", action],
          ["modeled answer quality", `${quality}%`], ["sources", sources], ["relative cost", cost],
          ["strips kept after refinement", `${keptStrips}/4`],
        ]} />
      </Stage>
      <Slider label="Confidence threshold" value={threshold} min={0.4} max={0.95} step={0.05} onChange={setThreshold} format={(v) => v.toFixed(2)} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setThreshold(0.5)}>T=0.50 trusting</Btn>
        <Btn primary onClick={() => setThreshold(0.7)}>T=0.70 default</Btn>
        <Btn onClick={() => setThreshold(0.9)}>T=0.90 strict</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">CRAG (Yan et al., 2024) grades retrieval before generation. Here the best doc scores only 0.62: a trusting threshold (0.50) calls it “correct” and answers from weak evidence (modeled quality 62%); the default 0.70 lands in the ambiguous band, adds web search, and reaches 78%; an overly strict 0.90 discards everything for pure web fallback (74%, highest cost). Threshold calibration is the whole game — quality here is a modeled estimate, not a benchmark.</p>
    </div>
  );
}

/* ---------------- 10. RAPTOR ---------------- */
const RAPTOR_NODES = [
  { level: 0, name: "leaf A1 (chunk)", rel: 0.91, tokens: 120 },
  { level: 0, name: "leaf A2 (chunk)", rel: 0.88, tokens: 120 },
  { level: 0, name: "leaf B1 (chunk)", rel: 0.62, tokens: 120 },
  { level: 0, name: "leaf C1 (chunk)", rel: 0.55, tokens: 120 },
  { level: 1, name: "cluster A summary", rel: 0.86, tokens: 180 },
  { level: 1, name: "cluster B summary", rel: 0.74, tokens: 180 },
  { level: 1, name: "cluster C summary", rel: 0.48, tokens: 180 },
  { level: 2, name: "section AB summary", rel: 0.79, tokens: 240 },
  { level: 2, name: "section C summary", rel: 0.44, tokens: 240 },
  { level: 3, name: "root summary", rel: 0.77, tokens: 320 },
];
const RAPTOR_LEVEL_NAMES = ["leaves only", "+ cluster summaries", "+ section summaries", "+ root (full tree)"];
function RaptorViz() {
  const [level, setLevel] = useState(2);
  const pool = RAPTOR_NODES.filter((n) => n.level <= level);
  const top = [...pool].sort((a, b) => b.rel - a.rel).slice(0, 5);
  const avgRel = top.reduce((s, n) => s + n.rel, 0) / top.length;
  const tokens = top.reduce((s, n) => s + n.tokens, 0);
  const mix = [0, 1, 2, 3].map((l) => top.filter((n) => n.level === l).length);
  const levelColor = [TEAL, SKY, INDIGO, YELLOW];
  return (
    <div>
      <Stage label={`RAPTOR collapsed-tree retrieval up to level ${level}: average relevance ${avgRel.toFixed(3)}, ${tokens} context tokens, mix ${mix.join("/")}`}>
        <div className="space-y-1.5" aria-hidden>
          {[3, 2, 1, 0].map((l) => (
            <div key={l} className="flex items-center gap-2">
              <span className="font-mono2 text-[11px] w-16 shrink-0 text-right" style={{ color: DIMT }}>level {l}</span>
              <div className="flex gap-1.5 flex-1">
                {RAPTOR_NODES.filter((n) => n.level === l).map((n) => {
                  const picked = top.includes(n);
                  return (
                    <span key={n.name} className="h-4 rounded-md viz-move"
                      style={{
                        flex: 1, background: levelColor[l],
                        opacity: l > level ? 0.12 : picked ? 1 : 0.35,
                        outline: picked ? "2px solid #fff" : "none",
                      }} />
                  );
                })}
              </div>
              <span className="font-mono2 text-[11px] w-24 shrink-0" style={{ color: DIMT }}>
                {l === 0 ? "chunks" : l === 3 ? "root" : "summaries"}
              </span>
            </div>
          ))}
        </div>
        <div className="space-y-2 mt-4">
          {top.map((n, i) => (
            <Bar key={n.name} label={`#${i + 1} ${n.name}`} v={n.rel} max={1}
              color={levelColor[n.level] ?? TEAL} text={`rel ${n.rel.toFixed(2)} · ${n.tokens} tok`} />
          ))}
        </div>
        <Readout items={[
          ["tree depth searched", RAPTOR_LEVEL_NAMES[level] ?? ""],
          ["avg relevance top-5", avgRel.toFixed(3)],
          ["context tokens", String(tokens)],
          ["mix L0/L1/L2/L3", mix.join(" / ")],
        ]} />
      </Stage>
      <Slider label="Tree levels searched" value={level} min={0} max={3} step={1} onChange={(v) => setLevel(Math.round(v))}
        format={(v) => `up to L${Math.round(v)}`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setLevel(0)}>Leaves only (flat RAG)</Btn>
        <Btn primary onClick={() => setLevel(2)}>Up to L2 default</Btn>
        <Btn onClick={() => setLevel(3)}>Full tree</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">RAPTOR (Sarthi et al., 2024) recursively clusters chunks and summarizes them into a tree, then retrieves from the collapsed tree — all levels compete in one top-k. Leaves only: avg relevance 0.740 over 4 chunks (480 tokens) and no big-picture context. Searching to L2 mixes 2 leaves + 2 cluster summaries + 1 section summary: avg relevance 0.836, 840 tokens. Summaries answer “what is this document about?” questions that no single chunk can.</p>
    </div>
  );
}

export const VIZ23: Record<string, () => React.ReactElement> = {
  "ml-exponential-smoothing-holt-winters": HoltWintersViz,
  "ml-vector-autoregression-var": VarViz,
  "ml-garch-volatility-modeling": GarchViz,
  "ml-walk-forward-validation-backtesting": WalkForwardViz,
  "ml-prediction-intervals-for-forecasting": PredictionIntervalViz,
  "ai-hyde": HydeViz,
  "ai-query-decomposition-multi-query-retrieval": QueryDecompViz,
  "ai-self-rag": SelfRagViz,
  "ai-corrective-rag-crag": CragViz,
  "ai-raptor-hierarchical-retrieval": RaptorViz,
};
