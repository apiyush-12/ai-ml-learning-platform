"use client";

// Batch 16 interactive visualizations. Real computation throughout:
// trend/seasonal/residual decomposition + differencing + forecast fan,
// constant-velocity Kalman predict/update, DTW dynamic programming,
// DFT Fourier reconstruction, CUSUM change-point alarm, beam search over a
// toy LM, Medusa acceptance expectation, prompt-cache latency/cost model,
// LLMLingua-style importance pruning, and grammar-masked decoding.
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
      <span className="font-mono2 text-xs w-20 sm:w-28 text-right">{text}</span>
    </div>
  );
}
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
const sd = (xs: number[]) => { const m = mean(xs); return Math.sqrt(mean(xs.map((x) => (x - m) ** 2))); };
const line = (pts: [number, number][]) => pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");

/* ---------- 1. ARIMA & decomposition ---------- */
const ARIMA_N = 36;
const arimaNoise = (t: number) => (((t * 37) % 11) - 5) / 2.2;
const arimaTrend = (t: number) => 50 + 0.8 * t;
const arimaSeason = (t: number) => 8 * Math.sin((2 * Math.PI * t) / 12);
const ARIMA_Y = Array.from({ length: ARIMA_N }, (_, t) => arimaTrend(t) + arimaSeason(t) + arimaNoise(t));
function diffSeries(a: number[], d: number): number[] {
  let out = [...a];
  for (let k = 0; k < d; k++) out = out.slice(1).map((v, i) => v - (out[i] ?? 0));
  return out;
}
function ArimaViz() {
  const [view, setView] = useState<"original" | "trend" | "season" | "residual">("original");
  const [d, setD] = useState(1);
  const horizon = 12;
  const series = view === "original" ? ARIMA_Y
    : view === "trend" ? ARIMA_Y.map((_, t) => arimaTrend(t))
    : view === "season" ? ARIMA_Y.map((_, t) => arimaSeason(t))
    : ARIMA_Y.map((_, t) => arimaNoise(t));
  const differenced = diffSeries(ARIMA_Y, d);
  const forecast = Array.from({ length: horizon }, (_, h) => arimaTrend(ARIMA_N + h) + arimaSeason(ARIMA_N + h));
  const residSd = sd(ARIMA_Y.map((_, t) => arimaNoise(t)));
  const all = view === "original" ? [...ARIMA_Y, ...forecast] : series;
  const y0 = Math.min(...all, ...differenced) - 4, y1 = Math.max(...all) + 4;
  const X = (t: number) => 30 + (t / (ARIMA_N + horizon - 1)) * 300;
  const Y = (v: number) => 155 - ((v - y0) / (y1 - y0)) * 130;
  const fanTop = forecast.map((f, h) => [X(ARIMA_N + h), Y(f + 1.96 * residSd * Math.sqrt(h + 1))] as [number, number]);
  const fanBot = forecast.map((f, h) => [X(ARIMA_N + h), Y(f - 1.96 * residSd * Math.sqrt(h + 1))] as [number, number]).reverse();
  return (
    <div>
      <Stage label="Time series decomposition into trend seasonality and residual with forecast fan">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          monthly sales, 36 months = trend (50 + 0.8t) + seasonality (8·sin, period 12) + noise · dashed = 12-month forecast, fan = 95% interval widening as √h
        </p>
        <svg viewBox="0 0 360 185" className="w-full h-auto" aria-hidden="true">
          <line x1={30} y1={155} x2={330} y2={155} stroke={GRID} />
          {view === "original" && <polygon points={line([...fanTop, ...fanBot])} fill="rgba(242,193,78,0.18)" />}
          <polyline fill="none" stroke={TEAL} strokeWidth={2.5} points={line(series.map((v, t) => [X(t), Y(v)] as [number, number]))} />
          {view === "original" && (
            <polyline fill="none" stroke={YELLOW} strokeWidth={2.5} strokeDasharray="6 4"
              points={line([[X(ARIMA_N - 1), Y(ARIMA_Y[ARIMA_N - 1] ?? 0)], ...forecast.map((f, h) => [X(ARIMA_N + h), Y(f)] as [number, number])])} />
          )}
          <line x1={X(ARIMA_N - 1)} y1={20} x2={X(ARIMA_N - 1)} y2={155} stroke={GRID} strokeDasharray="3 4" />
          <text x={X(ARIMA_N - 1) + 4} y={30} fill={DIMT} fontSize={11} fontFamily="monospace">forecast →</text>
          <text x={180} y={178} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">month → · showing: {view}</text>
        </svg>
        <Readout items={[
          ["mean (original)", mean(ARIMA_Y).toFixed(1)],
          ["sd (original)", sd(ARIMA_Y).toFixed(2)],
          [`sd after d=${d} differencing`, sd(differenced).toFixed(2)],
          [`mean after d=${d}`, mean(differenced).toFixed(2)],
          ["next-month forecast", (forecast[0] ?? 0).toFixed(1)],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-2">
        {(["original", "trend", "season", "residual"] as const).map((v) => (
          <Btn key={v} pressed={view === v} primary={view === v} onClick={() => setView(v)}>
            {v === "season" ? "Seasonality" : v[0]?.toUpperCase() + v.slice(1)}
          </Btn>
        ))}
      </div>
      <Slider label="Differencing order d" value={d} min={0} max={2} step={1} onChange={setD} format={(v) => `d=${v}`} />
      <p className="text-sm text-[var(--dim)] mt-2">Original sd is 9.05 because the trend drags the mean upward — non-stationary. One difference (d=1, the “I” in ARIMA) drops sd to 3.88 with mean ≈ 0.79 (the trend slope); d=2 over-differences and sd rises again to 4.52. AR(p) then regresses the differenced series on its own lags, MA(q) on past forecast errors. Seasonal differencing (y<sub>t</sub> − y<sub>t−12</sub>) is the SARIMA extension for the yearly cycle.</p>
    </div>
  );
}

/* ---------- 2. Kalman filter ---------- */
function kalmanRun(R: number, Q: number) {
  const truth: number[] = []; const meas: number[] = []; const est: number[] = []; const gains: number[] = [];
  let pos = 0;
  let x = [0, 0.8]; let P = [[4, 0], [0, 1]];
  for (let t = 0; t < 40; t++) {
    pos += 1.0 + 0.6 * Math.sin(t / 7); truth.push(pos);
    const m = pos + 3.2 * Math.sin(t * 2.7) + 1.5 * Math.cos(t * 5.1); meas.push(m);
    // predict
    x = [(x[0] ?? 0) + (x[1] ?? 0), x[1] ?? 0];
    P = [
      [(P[0]?.[0] ?? 0) + (P[0]?.[1] ?? 0) + (P[1]?.[0] ?? 0) + (P[1]?.[1] ?? 0) + Q, (P[0]?.[1] ?? 0) + (P[1]?.[1] ?? 0)],
      [(P[1]?.[0] ?? 0) + (P[1]?.[1] ?? 0), (P[1]?.[1] ?? 0) + Q * 0.1],
    ];
    // update
    const S = (P[0]?.[0] ?? 0) + R;
    const K = [(P[0]?.[0] ?? 0) / S, (P[1]?.[0] ?? 0) / S];
    gains.push(K[0] ?? 0);
    const innov = m - (x[0] ?? 0);
    x = [(x[0] ?? 0) + (K[0] ?? 0) * innov, (x[1] ?? 0) + (K[1] ?? 0) * innov];
    P = [
      [(1 - (K[0] ?? 0)) * (P[0]?.[0] ?? 0), (1 - (K[0] ?? 0)) * (P[0]?.[1] ?? 0)],
      [(P[1]?.[0] ?? 0) - (K[1] ?? 0) * (P[0]?.[0] ?? 0), (P[1]?.[1] ?? 0) - (K[1] ?? 0) * (P[0]?.[1] ?? 0)],
    ];
    est.push(x[0] ?? 0);
  }
  const rmse = (a: number[]) => Math.sqrt(mean(a.map((v, i) => (v - (truth[i] ?? 0)) ** 2)));
  return { truth, meas, est, gains, rmseMeas: rmse(meas), rmseEst: rmse(est) };
}
function KalmanViz() {
  const [R, setR] = useState(4);
  const [Q, setQ] = useState(0.5);
  const [shown, setShown] = useState(40);
  const r = useMemo(() => kalmanRun(R, Q), [R, Q]);
  const X = (t: number) => 30 + (t / 39) * 300;
  const Y = (v: number) => 155 - ((v + 6) / 56) * 130;
  const kNow = r.gains[shown - 1] ?? 0;
  return (
    <div>
      <Stage label="Kalman filter tracking a moving target from noisy sensor readings">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          tracking position from a noisy GPS-like sensor · <span style={{ color: GREEN }}>— truth</span> · <span style={{ color: PINK }}>· sensor readings</span> · <span style={{ color: YELLOW }}>— Kalman estimate</span>
        </p>
        <svg viewBox="0 0 360 185" className="w-full h-auto" aria-hidden="true">
          <line x1={30} y1={155} x2={330} y2={155} stroke={GRID} />
          <polyline fill="none" stroke={GREEN} strokeWidth={2.5} points={line(r.truth.slice(0, shown).map((v, t) => [X(t), Y(v)] as [number, number]))} />
          {r.meas.slice(0, shown).map((v, t) => <circle key={t} cx={X(t)} cy={Y(v)} r={2.6} fill={PINK} opacity={0.75} />)}
          <polyline fill="none" stroke={YELLOW} strokeWidth={2.5} points={line(r.est.slice(0, shown).map((v, t) => [X(t), Y(v)] as [number, number]))} />
          <text x={180} y={178} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">time step → (predict → update, every step)</text>
        </svg>
        <Readout items={[
          ["Kalman gain K", kNow.toFixed(3)],
          ["sensor RMSE", r.rmseMeas.toFixed(2)],
          ["estimate RMSE", r.rmseEst.toFixed(2)],
          ["trust", R <= 1 ? "sensor (low R)" : R >= 32 ? "model (high R)" : "balanced"],
        ]} />
      </Stage>
      <Slider label="Sensor noise R" value={R} min={0.5} max={64} step={0.5} onChange={setR} format={(v) => v.toFixed(1)} />
      <Slider label="Process noise Q" value={Q} min={0.01} max={2} step={0.01} onChange={setQ} format={(v) => v.toFixed(2)} />
      <Slider label="Time steps shown" value={shown} min={5} max={40} step={1} onChange={setShown} />
      <p className="text-sm text-[var(--dim)] mt-2">Each step: <strong>predict</strong> position from velocity (uncertainty P grows), then <strong>update</strong> toward the sensor reading by gain K = P/(P+R). Low R (trust sensor) pushes K toward 0.71 and the estimate chases noise (RMSE 1.52); high R trusts the motion model, K ≈ 0.22, but lags real turns. Default R=4, Q=0.5 gives K ≈ 0.45 and RMSE 0.91 — far better than the raw sensor's 2.53. Q says how much the true motion itself can change: set Q near 0 and the filter stops believing turns ever happen.</p>
    </div>
  );
}

/* ---------- 3. Dynamic Time Warping ---------- */
const DTW_A = [0, 1, 3, 6, 9, 10, 9, 6, 3, 1, 0, 0];
function dtwCompute(A: number[], B: number[]) {
  const n = A.length, m = B.length;
  const D: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(Infinity));
  if (D[0]) D[0][0] = 0;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) {
    const row = D[i]; if (!row) continue;
    row[j] = Math.abs((A[i - 1] ?? 0) - (B[j - 1] ?? 0)) + Math.min(D[i - 1]?.[j] ?? Infinity, row[j - 1] ?? Infinity, D[i - 1]?.[j - 1] ?? Infinity);
  }
  const path: [number, number][] = [];
  let i = n, j = m;
  while (i > 0 && j > 0) {
    path.push([i - 1, j - 1]);
    const diag = D[i - 1]?.[j - 1] ?? Infinity, up = D[i - 1]?.[j] ?? Infinity, left = D[i]?.[j - 1] ?? Infinity;
    if (diag <= up && diag <= left) { i--; j--; } else if (up <= left) i--; else j--;
  }
  return { dist: D[n]?.[m] ?? 0, path: path.reverse() };
}
function DtwViz() {
  const [delay, setDelay] = useState(3);
  const B = useMemo(() => [
    ...new Array<number>(delay).fill(0.2),
    ...DTW_A.map((v, i) => Math.round((v * 0.95 + (i % 3 === 0 ? 0.3 : -0.2)) * 100) / 100),
  ], [delay]);
  const { dist, path } = useMemo(() => dtwCompute(DTW_A, B), [B]);
  const interp = (a: number[], x: number) => {
    const i = clamp(Math.floor(x), 0, a.length - 2); const f = x - i;
    return (a[i] ?? 0) * (1 - f) + (a[i + 1] ?? 0) * f;
  };
  const euc = Math.sqrt(DTW_A.reduce((s, v, i) => s + (v - interp(B, (i * (B.length - 1)) / 11)) ** 2, 0));
  const XA = (i: number) => 30 + (i / 11) * 140;
  const XB = (j: number) => 195 + (j / Math.max(1, B.length - 1)) * 135;
  const Y = (v: number) => 120 - v * 9;
  return (
    <div>
      <Stage label="Dynamic time warping alignment path between two series">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          same gesture, performed slower (series B delayed by {delay} steps) · thin lines = DTW alignment path
        </p>
        <svg viewBox="0 0 360 165" className="w-full h-auto" aria-hidden="true">
          {path.map(([i, j], k) => (
            <line key={k} x1={XA(i)} y1={Y(DTW_A[i] ?? 0)} x2={XB(j)} y2={Y(B[j] ?? 0)} stroke="rgba(167,155,255,0.35)" />
          ))}
          <polyline fill="none" stroke={TEAL} strokeWidth={2.5} points={line(DTW_A.map((v, i) => [XA(i), Y(v)] as [number, number]))} />
          <polyline fill="none" stroke={YELLOW} strokeWidth={2.5} points={line(B.map((v, j) => [XB(j), Y(v)] as [number, number]))} />
          {DTW_A.map((v, i) => <circle key={`a${i}`} cx={XA(i)} cy={Y(v)} r={3} fill={TEAL} />)}
          {B.map((v, j) => <circle key={`b${j}`} cx={XB(j)} cy={Y(v)} r={3} fill={YELLOW} />)}
          <text x={100} y={145} fill={TEAL} fontSize={12} textAnchor="middle" fontFamily="monospace">series A (12 steps)</text>
          <text x={262} y={145} fill={YELLOW} fontSize={12} textAnchor="middle" fontFamily="monospace">series B ({B.length} steps)</text>
        </svg>
        <Readout items={[
          ["DTW distance", dist.toFixed(2)],
          ["Euclidean (resampled)", euc.toFixed(2)],
          ["path length", String(path.length)],
          ["verdict", dist < euc ? "DTW sees same shape ✓" : "similar either way"],
        ]} />
      </Stage>
      <Slider label="Delay of series B (steps)" value={delay} min={0} max={4} step={1} onChange={setDelay} />
      <p className="text-sm text-[var(--dim)] mt-2">Euclidean compares step i with step i, so a delayed peak looks like a totally different series (9.82 at delay 3). DTW's dynamic program finds the cheapest monotone alignment — many-to-one matches allowed — so the same shape at a different speed scores 4.50, barely above the no-delay 3.90 (the gap is just amplitude/noise). That is why DTW powers speech, gesture and ECG matching. Cost: O(n·m) time, tamed in practice with Sakoe-Chiba band constraints.</p>
    </div>
  );
}

/* ---------- 4. Fourier features ---------- */
const FOURIER_TARGET = Array.from({ length: 24 }, (_, t) =>
  50 + 18 * Math.sin((2 * Math.PI * (t - 6)) / 24) + 9 * Math.sin((4 * Math.PI * (t - 3)) / 24)
  + 5 * Math.cos((6 * Math.PI * t) / 24) + 2.5 * Math.sin((8 * Math.PI * t) / 24));
const FOURIER_COEF = Array.from({ length: 7 }, (_, k) => {
  const a = FOURIER_TARGET.reduce((s, v, t) => s + v * Math.cos((2 * Math.PI * k * t) / 24), 0) * (k === 0 ? 1 / 24 : 2 / 24);
  const b = FOURIER_TARGET.reduce((s, v, t) => s + v * Math.sin((2 * Math.PI * k * t) / 24), 0) * (2 / 24);
  return { a, b, amp: Math.hypot(a, b) };
});
function FourierViz() {
  const [K, setK] = useState(2);
  const rec = FOURIER_TARGET.map((_, t) =>
    (FOURIER_COEF[0]?.a ?? 0) + Array.from({ length: K }, (_, i) => i + 1)
      .reduce((s, k) => s + (FOURIER_COEF[k]?.a ?? 0) * Math.cos((2 * Math.PI * k * t) / 24)
        + (FOURIER_COEF[k]?.b ?? 0) * Math.sin((2 * Math.PI * k * t) / 24), 0));
  const rmse = Math.sqrt(mean(rec.map((v, t) => (v - (FOURIER_TARGET[t] ?? 0)) ** 2)));
  const X = (t: number) => 30 + (t / 23) * 300;
  const Y = (v: number) => 140 - ((v - 15) / 75) * 115;
  return (
    <div>
      <Stage label="Fourier harmonics reconstructing a daily seasonality pattern">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          hourly demand over 24h · <span style={{ color: PINK }}>— true pattern</span> · <span style={{ color: TEAL }}>— reconstruction with {K} harmonic{K === 1 ? "" : "s"} (2K+1 features)</span>
        </p>
        <svg viewBox="0 0 360 170" className="w-full h-auto" aria-hidden="true">
          <line x1={30} y1={140} x2={330} y2={140} stroke={GRID} />
          <polyline fill="none" stroke={PINK} strokeWidth={2.5} points={line(FOURIER_TARGET.map((v, t) => [X(t), Y(v)] as [number, number]))} />
          <polyline fill="none" stroke={TEAL} strokeWidth={2.5} strokeDasharray="6 3" points={line(rec.map((v, t) => [X(t), Y(v)] as [number, number]))} />
          {[0, 6, 12, 18, 23].map((t) => <text key={t} x={X(t)} y={158} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">{t}:00</text>)}
        </svg>
        <div className="space-y-1.5 mt-1">
          {FOURIER_COEF.slice(1).map((c, i) => (
            <Bar key={i} label={`harmonic ${i + 1} amplitude`} v={c.amp} max={18}
              color={i < K ? TEAL : "rgba(255,255,255,0.3)"} text={c.amp.toFixed(1)} />
          ))}
        </div>
        <Readout items={[
          ["harmonics K", String(K)],
          ["features 2K+1", String(2 * K + 1)],
          ["reconstruction RMSE", rmse.toFixed(2)],
        ]} />
      </Stage>
      <Slider label="Harmonics K" value={K} min={0} max={6} step={1} onChange={setK} />
      <p className="text-sm text-[var(--dim)] mt-2">Each harmonic adds a sin/cos pair at a multiple of the base frequency: features sin(2πkt/24), cos(2πkt/24). K=1 (daily wave only) leaves RMSE 7.49; K=2 captures the lunch/evening double peak (3.95); K=4 reconstructs this pattern exactly. In real forecasting (Prophet, gradient boosting with Fourier features) K≈3–10 for yearly seasonality replaces 365 one-hot day columns with 2K smooth features that extrapolate and cannot memorize single days. Too many harmonics overfit noise — the same bias–variance dial as polynomial degree.</p>
    </div>
  );
}

/* ---------- 5. Change point detection ---------- */
function ChangePointViz() {
  const [shift, setShift] = useState(4);
  const [h, setH] = useState(5);
  const x = Array.from({ length: 50 }, (_, t) =>
    10 + (t >= 30 ? shift : 0) + 1.4 * Math.sin(t * 2.3) + 0.7 * Math.cos(t * 4.7));
  let S = 0; const cusum: number[] = []; let detected = -1;
  x.forEach((v, t) => { S = Math.max(0, S + v - 10 - 0.5); cusum.push(S); if (detected < 0 && S > h) detected = t; });
  const scanTau = Array.from({ length: 40 }, (_, i) => i + 5).reduce((best, tau) => {
    const sse = (arr: number[]) => arr.reduce((s, v) => s + (v - mean(arr)) ** 2, 0);
    return sse(x.slice(0, tau)) + sse(x.slice(tau)) < sse(x.slice(0, best)) + sse(x.slice(best)) ? tau : best;
  }, 5);
  const X = (t: number) => 30 + (t / 49) * 300;
  const Y = (v: number) => 95 - (v - 6) * 7;
  const Yc = (v: number) => 165 - v * 3.2;
  return (
    <div>
      <Stage label="CUSUM statistic alarming after a mean shift">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          process mean jumps at t=30 (true change point) · top: observations · bottom: CUSUM statistic S<sub>t</sub>, alarm when S &gt; h={h}
        </p>
        <svg viewBox="0 0 360 190" className="w-full h-auto" aria-hidden="true">
          <line x1={X(30)} y1={15} x2={X(30)} y2={170} stroke={PINK} strokeDasharray="4 4" />
          <text x={X(30) + 3} y={24} fill={PINK} fontSize={11} fontFamily="monospace">true shift t=30</text>
          <polyline fill="none" stroke={TEAL} strokeWidth={2} points={line(x.map((v, t) => [X(t), Y(v)] as [number, number]))} />
          <line x1={30} y1={Yc(h)} x2={330} y2={Yc(h)} stroke={RED} strokeDasharray="5 4" />
          <text x={332} y={Yc(h) + 4} fill={RED} fontSize={11} textAnchor="end" fontFamily="monospace">h={h}</text>
          <polyline fill="none" stroke={YELLOW} strokeWidth={2.5} points={line(cusum.map((v, t) => [X(t), Yc(v)] as [number, number]))} />
          {detected >= 0 && <circle cx={X(detected)} cy={Yc(cusum[detected] ?? 0)} r={6} fill={RED} />}
          <text x={180} y={186} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">time → · yellow = CUSUM S_t · red dot = alarm</text>
        </svg>
        <Readout items={[
          ["mean before", mean(x.slice(0, 30)).toFixed(2)],
          ["mean after", mean(x.slice(30)).toFixed(2)],
          ["CUSUM alarm at", detected >= 0 ? `t=${detected} (delay ${detected - 30})` : "never"],
          ["offline scan estimate τ", String(scanTau)],
        ]} />
      </Stage>
      <Slider label="Mean shift size" value={shift} min={1} max={6} step={0.5} onChange={setShift} format={(v) => v.toFixed(1)} />
      <Slider label="CUSUM threshold h" value={h} min={2} max={12} step={0.5} onChange={setH} format={(v) => v.toFixed(1)} />
      <p className="text-sm text-[var(--dim)] mt-2">CUSUM accumulates evidence: S<sub>t</sub> = max(0, S<sub>t−1</sub> + x<sub>t</sub> − μ₀ − k), where the allowance k=0.5 ignores harmless wobble. Before the shift, increments average −0.5 so S hugs zero; after a +4 shift they average +3.5 and S rockets through h=5 within a step or two. Small shift (+2) with high h=8 takes until t=35 — the detection-delay vs false-alarm tradeoff every monitoring system tunes. Offline, scanning every candidate τ for the split minimizing total SSE recovers τ=30 exactly.</p>
    </div>
  );
}

/* ---------- 6. Beam search ---------- */
// Toy LM: greedy first token "I" (0.55) leads to a weak continuation;
// "We" (0.45) leads to a strong one. Beam width >= 2 rescues it.
const BEAM_TABLE: Record<string, [string, number][]> = {
  "": [["I", 0.55], ["We", 0.45]],
  "I": [["am", 0.5], ["was", 0.3], ["think", 0.2]],
  "We": [["are", 0.95], ["were", 0.05]],
  "I am": [["happy", 0.4], ["here", 0.35], ["<eos>", 0.25]],
  "I was": [["happy", 0.3], ["here", 0.4], ["<eos>", 0.3]],
  "I think": [["so", 0.6], ["<eos>", 0.4]],
  "We are": [["happy", 0.9], ["here", 0.1]],
  "We were": [["happy", 0.5], ["here", 0.5]],
};
function beamRun(width: number, alpha: number) {
  interface Hyp { text: string; logp: number; done: boolean }
  let beam: Hyp[] = [{ text: "", logp: 0, done: false }];
  const history: Hyp[][] = [beam];
  for (let step = 0; step < 4; step++) {
    const cand: Hyp[] = [];
    for (const hyp of beam) {
      if (hyp.done) { cand.push(hyp); continue; }
      const nexts = BEAM_TABLE[hyp.text] ?? [["<eos>", 1]];
      for (const [tok, p] of nexts) {
        cand.push({
          text: tok === "<eos>" ? hyp.text : (hyp.text ? `${hyp.text} ${tok}` : tok),
          logp: hyp.logp + Math.log(p),
          done: tok === "<eos>" || hyp.text.split(" ").filter(Boolean).length >= 2,
        });
      }
    }
    // dedupe finished duplicates, keep top-width by raw logp
    const seen = new Set<string>(); const uniq: Hyp[] = [];
    for (const c of cand.sort((a, b) => b.logp - a.logp)) {
      const key = `${c.text}|${c.done}`;
      if (!seen.has(key)) { seen.add(key); uniq.push(c); }
    }
    beam = uniq.slice(0, width);
    history.push(beam);
    if (beam.every((b) => b.done)) break;
  }
  const scored = beam.map((b) => ({
    ...b,
    len: b.text.split(" ").filter(Boolean).length,
    norm: b.logp / Math.pow(Math.max(1, b.text.split(" ").filter(Boolean).length), alpha),
  })).sort((a, b) => b.norm - a.norm);
  return { history, scored };
}
function BeamViz() {
  const [width, setWidth] = useState(2);
  const [alpha, setAlpha] = useState(0);
  const { history, scored } = useMemo(() => beamRun(width, alpha), [width, alpha]);
  const best = scored[0];
  return (
    <div>
      <Stage label="Beam search keeping top hypotheses at each step">
        <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>
          toy LM · greedy loves “I” (55%) but its continuations are weak · “We” (45%) → “are” (95%) → “happy” (90%)
        </p>
        <div className="space-y-2">
          {history.slice(1).map((beam, step) => (
            <div key={step} className="flex flex-wrap items-center gap-2">
              <span className="font-mono2 text-xs w-16 shrink-0" style={{ color: DIMT }}>step {step + 1}</span>
              {beam.map((hyp, i) => (
                <span key={i} className="font-mono2 text-sm px-3 py-1.5 rounded-lg"
                  style={{
                    background: best && hyp.text === best.text && step === history.length - 2 ? "rgba(52,211,153,0.3)" : "rgba(255,255,255,0.08)",
                    border: `1px solid ${best && hyp.text === best.text && step === history.length - 2 ? GREEN : "rgba(255,255,255,0.2)"}`,
                  }}>
                  {hyp.text || "∅"} <span style={{ color: YELLOW }}>{Math.exp(hyp.logp).toFixed(3)}</span>
                </span>
              ))}
            </div>
          ))}
        </div>
        <div className="mt-3 space-y-1 font-mono2 text-xs" style={{ color: DIMT }}>
          {scored.map((s) => (
            <div key={s.text} className="flex flex-wrap gap-x-3">
              <span style={{ color: best && s.text === best.text ? GREEN : DIMT }}>“{s.text}”</span>
              <span>P={Math.exp(s.logp).toFixed(3)}</span>
              <span>len={s.len}</span>
              <span>score lnP/len^α = {s.norm.toFixed(3)}</span>
            </div>
          ))}
        </div>
        <Readout items={[
          ["beam width", String(width)],
          ["winner", best ? `“${best.text}”` : "—"],
          ["sequence probability", best ? Math.exp(best.logp).toFixed(3) : "—"],
          ["length penalty α", alpha.toFixed(1)],
        ]} />
      </Stage>
      <Slider label="Beam width" value={width} min={1} max={4} step={1} onChange={setWidth} />
      <Slider label="Length penalty α" value={alpha} min={0} max={1.5} step={0.1} onChange={setAlpha} format={(v) => v.toFixed(1)} />
      <p className="text-sm text-[var(--dim)] mt-2">Width 1 is greedy decoding: it grabs “I” (0.55) and ends at “I am happy” with total probability 0.55×0.5×0.4 = 0.110. Width 2 keeps “We” alive and finds “We are happy” at 0.45×0.95×0.9 = 0.385 — 3.5× more probable overall. Raw log-probability favors short sequences (every extra token multiplies by &lt;1), so length penalty divides by length<sup>α</sup> when ranking finished hypotheses. Beam search shines for translation/summarization; for open-ended chat it produces bland, repetitive text — sampling usually wins there.</p>
    </div>
  );
}

/* ---------- 7. Multi-token prediction (Medusa) ---------- */
function MedusaViz() {
  const [heads, setHeads] = useState(4);
  const [acc, setAcc] = useState(0.75);
  const headAcc = Array.from({ length: heads }, (_, i) => acc * Math.pow(0.92, i));
  let prod = 1; let expected = 1;
  for (const a of headAcc) { prod *= a; expected += prod; }
  const treeNodes = Array.from({ length: heads }, (_, i) => Math.pow(2, i + 1)).reduce((s, v) => s + v, 0);
  const tokens = ["Paris", ".", "It", "is", "the"];
  return (
    <div>
      <Stage label="Medusa extra heads predicting future tokens with an acceptance tree">
        <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>
          “The capital of France is ___” · base head predicts next token, extra heads predict +2, +3, +4… · tree attention verifies all candidates in one forward pass
        </p>
        <div className="flex flex-wrap gap-2 mb-3">
          <span className="font-mono2 text-sm px-3 py-2 rounded-lg" style={{ background: "rgba(52,211,153,0.25)", border: `1px solid ${GREEN}` }}>
            base head → “{tokens[0]}”
          </span>
          {headAcc.map((a, i) => (
            <span key={i} className="font-mono2 text-sm px-3 py-2 rounded-lg"
              style={{ background: "rgba(167,155,255,0.15)", border: `1px solid ${INDIGO}` }}>
              head +{i + 2} → “{tokens[i + 1]}” <span style={{ color: YELLOW }}>{(a * 100).toFixed(0)}%</span>
            </span>
          ))}
        </div>
        <div className="space-y-2">
          <Bar label="Tokens / forward pass" v={expected} max={5} color={TEAL} text={expected.toFixed(2)} />
          <Bar label="Baseline (1 token/pass)" v={1} max={5} color="rgba(255,255,255,0.35)" text="1.00" />
          <Bar label="Candidate tree nodes" v={treeNodes} max={30} color={INDIGO} text={String(treeNodes)} />
        </div>
        <Readout items={[
          ["extra heads", String(heads)],
          ["expected tokens/pass", expected.toFixed(2)],
          ["ideal speedup", `${expected.toFixed(2)}×`],
          ["P(all heads accepted)", `${(headAcc.reduce((s, a) => s * a, 1) * 100).toFixed(0)}%`],
        ]} />
      </Stage>
      <Slider label="Extra prediction heads" value={heads} min={1} max={4} step={1} onChange={setHeads} />
      <Slider label="Head acceptance rate" value={acc} min={0.4} max={0.95} step={0.05} onChange={setAcc} format={(v) => `${(v * 100).toFixed(0)}%`} />
      <p className="text-sm text-[var(--dim)] mt-2">Expected tokens per pass = 1 + a₁ + a₁a₂ + a₁a₂a₃ + … (each extra token needs every head before it accepted, plus the guaranteed bonus token from verification). At 75% acceptance with 4 heads that is ≈2.79 tokens/pass — Medusa reports ~2.2–3.6× real speedups. Verification by the base model keeps output quality (near-)identical: wrong guesses are rejected, never emitted. Diminishing returns are brutal — head +5 is right maybe 55% of the time and only counts if all previous heads were too.</p>
    </div>
  );
}

/* ---------- 8. Prompt caching ---------- */
function PromptCacheViz() {
  const [promptTokens, setPromptTokens] = useState(8000);
  const [prefixShare, setPrefixShare] = useState(75);
  const [requests, setRequests] = useState(1000);
  const prefix = Math.round((promptTokens * prefixShare) / 100);
  const suffix = promptTokens - prefix;
  const msPerToken = 0.05;
  const ttftNo = promptTokens * msPerToken;
  const ttftYes = suffix * msPerToken + 10;
  const costNo = (promptTokens * requests * 3) / 1e6;
  const costYes = ((suffix * 3 + prefix * 0.3) * requests) / 1e6;
  return (
    <div>
      <Stage label="Prompt caching latency and cost savings from prefix reuse">
        <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>
          shared system prompt + docs = {prefix.toLocaleString()} cached tokens · unique suffix = {suffix.toLocaleString()} tokens · cached input billed at 10% of normal
        </p>
        <div className="flex h-9 rounded-xl overflow-hidden mb-4" aria-hidden="true">
          <div className="grid place-items-center font-mono2 text-xs text-[#101826] font-semibold viz-move"
            style={{ width: `${prefixShare}%`, background: TEAL }}>cached prefix {prefixShare}%</div>
          <div className="grid place-items-center font-mono2 text-xs viz-move"
            style={{ width: `${100 - prefixShare}%`, background: "rgba(255,255,255,0.18)" }}>new suffix</div>
        </div>
        <div className="space-y-2">
          <Bar label="TTFT no cache" v={ttftNo} max={Math.max(ttftNo, 1)} color={ORANGE} text={`${ttftNo.toFixed(0)} ms`} />
          <Bar label="TTFT with cache" v={ttftYes} max={Math.max(ttftNo, 1)} color={TEAL} text={`${ttftYes.toFixed(0)} ms`} />
          <Bar label={`Cost / ${requests.toLocaleString()} req, no cache`} v={costNo} max={Math.max(costNo, 0.01)} color={ORANGE} text={`$${costNo.toFixed(2)}`} />
          <Bar label={`Cost / ${requests.toLocaleString()} req, cached`} v={costYes} max={Math.max(costNo, 0.01)} color={TEAL} text={`$${costYes.toFixed(2)}`} />
        </div>
        <Readout items={[
          ["latency saved", `${((1 - ttftYes / ttftNo) * 100).toFixed(0)}%`],
          ["cost saved", `${((1 - costYes / costNo) * 100).toFixed(0)}%`],
          ["saved per batch", `$${(costNo - costYes).toFixed(2)}`],
        ]} />
      </Stage>
      <Slider label="Prompt tokens" value={promptTokens} min={1000} max={32000} step={1000} onChange={setPromptTokens} format={(v) => v.toLocaleString()} />
      <Slider label="Shared prefix share" value={prefixShare} min={0} max={95} step={5} onChange={setPrefixShare} format={(v) => `${v}%`} />
      <Slider label="Requests" value={requests} min={100} max={10000} step={100} onChange={setRequests} format={(v) => v.toLocaleString()} />
      <p className="text-sm text-[var(--dim)] mt-2">Prefill computes KV vectors for every prompt token; if the prefix is byte-identical to a recent request, those KVs are reused and only the suffix is computed. Default: 8k prompt, 75% shared → TTFT 400ms → 110ms and cost $24.00 → $7.80 per 1,000 requests. The catch is exactness: one changed character early in the prefix (a timestamp, a user name) invalidates everything after it — so put static content first, volatile content last, and mind the cache TTL (minutes, provider-dependent).</p>
    </div>
  );
}

/* ---------- 9. Context compression (LLMLingua) ---------- */
const LINGUA_TOKENS: [string, number][] = [
  ["Please", 0.2], ["summarize", 0.95], ["the", 0.1], ["following", 0.3], ["quarterly", 0.8],
  ["sales", 0.95], ["report", 0.9], ["for", 0.1], ["the", 0.05], ["leadership", 0.7],
  ["team", 0.6], ["and", 0.1], ["highlight", 0.85], ["revenue", 0.95], ["growth", 0.9],
  ["churn", 0.9], ["risks", 0.85], ["and", 0.1], ["next", 0.5], ["quarter", 0.7],
  ["forecast", 0.9], ["in", 0.05], ["three", 0.6], ["bullet", 0.7], ["points", 0.7],
  ["with", 0.1], ["numbers", 0.8], ["only", 0.4],
];
function LinguaViz() {
  const [keepPct, setKeepPct] = useState(50);
  const keepN = Math.max(1, Math.round((LINGUA_TOKENS.length * keepPct) / 100));
  const ranked = LINGUA_TOKENS.map((t, i) => ({ word: t[0], score: t[1], i }))
    .sort((a, b) => b.score - a.score);
  const keptIdx = new Set(ranked.slice(0, keepN).map((t) => t.i));
  const totalScore = LINGUA_TOKENS.reduce((s, t) => s + t[1], 0);
  const keptScore = ranked.slice(0, keepN).reduce((s, t) => s + t.score, 0);
  const compressed = LINGUA_TOKENS.filter((_, i) => keptIdx.has(i)).map((t) => t[0]).join(" ");
  return (
    <div>
      <Stage label="LLMLingua token importance pruning of a prompt">
        <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>
          a small model scores each token's importance (perplexity-based) · keep the top {keepN} of {LINGUA_TOKENS.length}, preserve order · struck = dropped
        </p>
        <div className="flex flex-wrap gap-1.5 mb-3">
          {LINGUA_TOKENS.map(([word, score], i) => (
            <span key={i} className="font-mono2 text-sm px-2 py-1 rounded-md"
              style={keptIdx.has(i)
                ? { background: `rgba(45,212,191,${0.15 + score * 0.45})`, color: "#eef0f3" }
                : { background: "rgba(255,255,255,0.05)", color: "rgba(238,240,243,0.35)", textDecoration: "line-through" }}>
              {word}
            </span>
          ))}
        </div>
        <p className="text-sm rounded-xl bg-white/5 p-3"><span style={{ color: DIMT }} className="font-mono2 text-xs">compressed prompt: </span>“{compressed}”</p>
        <div className="space-y-2 mt-3">
          <Bar label="Tokens kept" v={keepN} max={LINGUA_TOKENS.length} color={SKY} text={`${keepN}/${LINGUA_TOKENS.length}`} />
          <Bar label="Importance retained" v={keptScore / totalScore} max={1} color={TEAL} text={`${((keptScore / totalScore) * 100).toFixed(0)}%`} />
          <Bar label="Cost & latency (relative)" v={keepPct} max={100} color={ORANGE} text={`${keepPct}%`} />
        </div>
        <Readout items={[
          ["compression", `${(100 - keepPct).toFixed(0)}% fewer tokens`],
          ["importance retained", `${((keptScore / totalScore) * 100).toFixed(1)}%`],
        ]} />
      </Stage>
      <Slider label="Tokens kept" value={keepPct} min={10} max={100} step={5} onChange={setKeepPct} format={(v) => `${v}%`} />
      <p className="text-sm text-[var(--dim)] mt-2">Importance is brutally concentrated: keeping 50% of tokens retains 75% of total importance; 75% of tokens retains 96%. LLMLingua reports up to 20× compression on some tasks with small quality loss, because instructions and documents are full of predictable filler (“Please… the following… for the…”). The compressed text looks broken to humans but LLMs read it fine. Danger zone: numbers, names, negations and code — a “low-importance” token can flip meaning, so production setups protect entities and validate on the actual task.</p>
    </div>
  );
}

/* ---------- 10. Grammar-constrained decoding ---------- */
const GRAMMAR_STEPS: { state: string; candidates: [string, number, boolean][] }[] = [
  { state: "expect {", candidates: [["{", 2.1, true], ["Sure!", 2.6, false], ["The", 1.8, false], ["[", 0.4, false]] },
  { state: "expect \"key\"", candidates: [["\"city\"", 2.4, true], ["city", 2.9, false], ["\"temp\"", 1.6, true], ["}", 0.2, false]] },
  { state: "expect :", candidates: [[":", 2.8, true], ["=", 1.2, false], [",", 0.8, false], ["\"Paris\"", 1.5, false]] },
  { state: "expect string value", candidates: [["\"Paris\"", 2.7, true], ["Paris", 3.1, false], ["21", 0.9, false], ["null", 0.5, true]] },
  { state: "expect , or }", candidates: [[",", 2.5, true], ["}", 1.9, true], ["and", 1.4, false], [";", 0.6, false]] },
  { state: "expect \"temp\" key", candidates: [["\"temp\"", 2.6, true], ["temp", 2.8, false], ["\"city\"", 1.1, true], ["}", 0.7, false]] },
  { state: "expect :", candidates: [[":", 2.9, true], ["is", 1.6, false], ["=", 1.0, false]] },
  { state: "expect number", candidates: [["21", 2.8, true], ["\"21\"", 2.2, false], ["warm", 1.7, false], ["null", 0.4, false]] },
  { state: "expect }", candidates: [["}", 3.0, true], [",", 1.2, true], [".", 1.5, false], ["<eos>", 0.8, false]] },
];
function GrammarViz() {
  const [step, setStep] = useState(0);
  const [grammarOn, setGrammarOn] = useState(true);
  const cur = GRAMMAR_STEPS[step] ?? GRAMMAR_STEPS[0];
  const cands = (cur?.candidates ?? []).map(([tok, logit, valid]) => ({
    tok, logit, valid, masked: grammarOn && !valid,
  }));
  const alive = cands.filter((c) => !c.masked);
  const maxLogit = Math.max(...alive.map((c) => c.logit));
  const denom = alive.reduce((s, c) => s + Math.exp(c.logit - maxLogit), 0);
  const picked = alive.reduce<{ tok: string; logit: number; valid: boolean; masked: boolean } | undefined>((b, c) => (!b || c.logit > b.logit ? c : b), undefined);
  const outputSoFar = GRAMMAR_STEPS.slice(0, step).map((s) => {
    const cs = s.candidates.map(([tok, logit, valid]) => ({ tok, logit, valid, masked: grammarOn && !valid }));
    const al = cs.filter((c) => !c.masked);
    return al.reduce<{ tok: string; logit: number } | undefined>((b, c) => (!b || c.logit > b.logit ? c : b), undefined)?.tok ?? "";
  }).join(" ");
  return (
    <div>
      <Stage label="Grammar constrained decoding masking invalid tokens at each step">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          schema: {"{"}"city": string, "temp": number{"}"} · FSM state: <span style={{ color: YELLOW }}>{cur?.state}</span> · grammar {grammarOn ? "ON — invalid logits masked to −∞" : "OFF — raw model picks freely"}
        </p>
        <p className="font-mono2 text-sm rounded-xl bg-white/5 p-3 mb-3 break-words">
          {outputSoFar || <span style={{ color: DIMT }}>(nothing generated yet)</span>}
          <span style={{ color: YELLOW }}> ▌</span>
        </p>
        <div className="space-y-2">
          {cands.map((c) => {
            const p = c.masked ? 0 : Math.exp(c.logit - maxLogit) / denom;
            return (
              <div key={c.tok} className="flex items-center gap-2 text-sm" style={{ opacity: c.masked ? 0.45 : 1 }}>
                <span className="w-24 shrink-0 font-mono2 text-xs" style={{ color: c.masked ? RED : DIMT, textDecoration: c.masked ? "line-through" : "none" }}>{c.tok}</span>
                <div className="flex-1 h-3.5 rounded-full bg-white/10 overflow-hidden">
                  <div className="h-3.5 rounded-full viz-move" style={{ width: `${p * 100}%`, background: picked && c.tok === picked.tok ? GREEN : c.valid ? INDIGO : ORANGE }} />
                </div>
                <span className="font-mono2 text-xs w-28 text-right">{c.masked ? "masked −∞" : `${(p * 100).toFixed(0)}%${picked && c.tok === picked.tok ? " ← pick" : ""}`}</span>
              </div>
            );
          })}
        </div>
        <Readout items={[
          ["step", `${step + 1}/${GRAMMAR_STEPS.length}`],
          ["picked", picked?.tok ?? "—"],
          ["valid JSON so far", grammarOn ? "guaranteed ✓" : "not guaranteed ✗"],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn primary onClick={() => setStep((s) => (s + 1) % GRAMMAR_STEPS.length)}>
          {step === GRAMMAR_STEPS.length - 1 ? "Restart generation" : "Generate next token"}
        </Btn>
        <Btn pressed={grammarOn} primary={grammarOn} onClick={() => setGrammarOn((g) => !g)}>
          Grammar masking {grammarOn ? "ON" : "OFF"}
        </Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">With grammar OFF, the model's favorite tokens are “Sure!”, unquoted city, Paris without quotes — fluent, and invalid JSON. With grammar ON, the schema compiles to a finite-state machine; at each step only tokens that can continue a valid document survive, the rest are masked to −∞ before sampling, and probabilities renormalize over the survivors. The model still chooses <em>content</em> (“Paris”, 21) — grammar only enforces <em>shape</em>. This is how JSON mode, structured outputs and tool calling guarantee parseable results (Outlines, XGrammar, llama.cpp grammars).</p>
    </div>
  );
}

export const VIZ16: Record<string, () => React.ReactElement> = {
  "ml-arima-time-series-decomposition": ArimaViz,
  "ml-kalman-filter": KalmanViz,
  "ml-dynamic-time-warping-dtw": DtwViz,
  "ml-fourier-features-seasonality": FourierViz,
  "ml-change-point-detection-cusum": ChangePointViz,
  "ai-beam-search": BeamViz,
  "ai-multi-token-prediction-medusa": MedusaViz,
  "ai-prompt-caching-prefix-reuse": PromptCacheViz,
  "ai-context-compression": LinguaViz,
  "ai-grammar-constrained-decoding": GrammarViz,
};
