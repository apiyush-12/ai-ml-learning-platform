"use client";

// Batch 6 interactive visualizations. Simulations compute real values
// (dot products, sampling, p-values, cosine similarity, attention) on small data.
import { useEffect, useMemo, useRef, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";
const GREEN = "#34d399"; const ORANGE = "#fb923c"; const SKY = "#7dd3fc";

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
const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);

/* ---------- 1. Linear algebra: vectors, dot product, matrix transform ---------- */
const MATRICES: Record<string, { label: string; m: [number, number, number, number] }> = {
  rotate: { label: "Rotate 40°", m: [0.766, -0.643, 0.643, 0.766] },
  scale: { label: "Scale (1.6, 0.6)", m: [1.6, 0, 0, 0.6] },
  shear: { label: "Shear x += 0.8y", m: [1, 0.8, 0, 1] },
  reflect: { label: "Reflect over y=x", m: [0, 1, 1, 0] },
};
export function VectorViz() {
  const [a, setA] = useState<[number, number]>([3, 1]);
  const [b, setB] = useState<[number, number]>([1, 2.5]);
  const [mat, setMat] = useState<keyof typeof MATRICES>("shear");
  const [t, setT] = useState(0);
  const dragRef = useRef<"a" | "b" | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const dot = a[0] * b[0] + a[1] * b[1];
  const normA = Math.hypot(a[0], a[1]); const normB = Math.hypot(b[0], b[1]);
  const cos = normA && normB ? dot / (normA * normB) : 0;
  const angle = Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI;
  const projScale = normB ? dot / (normB * normB) : 0;
  const proj: [number, number] = [b[0] * projScale, b[1] * projScale];
  const X = (v: number) => 150 + v * 34; const Y = (v: number) => 150 - v * 34;
  const M = MATRICES[mat]?.m ?? [1, 0, 0, 1];
  const mix = (x: number, y: number): [number, number] => {
    const tx = M[0] * x + M[1] * y; const ty = M[2] * x + M[3] * y;
    return [x + (tx - x) * t, y + (ty - y) * t];
  };
  const GX = (v: number) => 340 + v * 26; const GY = (v: number) => 150 - v * 26;
  const gridLines: [number, number, number, number][] = [];
  for (let i = -3; i <= 3; i++) {
    const [x1, y1] = mix(i, -3); const [x2, y2] = mix(i, 3);
    const [x3, y3] = mix(-3, i); const [x4, y4] = mix(3, i);
    gridLines.push([GX(x1), GY(y1), GX(x2), GY(y2)], [GX(x3), GY(y3), GX(x4), GY(y4)]);
  }
  const [e1x, e1y] = mix(1, 0); const [e2x, e2y] = mix(0, 1);
  const onMove = (e: React.PointerEvent) => {
    if (!dragRef.current || !svgRef.current) return;
    const r = svgRef.current.getBoundingClientRect();
    const px = (e.clientX - r.left) / r.width * 460; const py = (e.clientY - r.top) / r.height * 300;
    const v: [number, number] = [
      Math.max(-3.5, Math.min(3.5, Math.round(((px - 150) / 34) * 2) / 2)),
      Math.max(-3.5, Math.min(3.5, Math.round(((150 - py) / 34) * 2) / 2)),
    ];
    if (dragRef.current === "a") setA(v); else setB(v);
  };
  return (
    <div>
      <Stage label="Drag vectors a and b: dot product, angle and projection update live; a matrix morphs the grid on the right">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>drag the arrow tips (or use sliders) · right: matrix = a machine that moves every point</p>
        <svg ref={svgRef} viewBox="0 0 460 300" className="w-full h-auto mt-2 touch-none" aria-hidden
          onPointerMove={onMove} onPointerUp={() => { dragRef.current = null; }} onPointerLeave={() => { dragRef.current = null; }}>
          <line x1={20} x2={280} y1={150} y2={150} stroke={GRID} /><line x1={150} x2={150} y1={20} y2={280} stroke={GRID} />
          <line x1={X(0)} y1={Y(0)} x2={X(proj[0])} y2={Y(proj[1])} stroke={YELLOW} strokeWidth={5} opacity={0.55} strokeLinecap="round" />
          <line x1={X(a[0])} y1={Y(a[1])} x2={X(proj[0])} y2={Y(proj[1])} stroke={YELLOW} strokeDasharray="4 4" />
          <line x1={X(0)} y1={Y(0)} x2={X(b[0])} y2={Y(b[1])} stroke={INDIGO} strokeWidth={3.5} strokeLinecap="round" />
          <line x1={X(0)} y1={Y(0)} x2={X(a[0])} y2={Y(a[1])} stroke={TEAL} strokeWidth={3.5} strokeLinecap="round" />
          <circle cx={X(a[0])} cy={Y(a[1])} r={13} fill={TEAL} stroke="#101826" strokeWidth={2.5} style={{ cursor: "grab" }}
            onPointerDown={(e) => { dragRef.current = "a"; (e.target as Element).setPointerCapture?.(e.pointerId); }} />
          <circle cx={X(b[0])} cy={Y(b[1])} r={13} fill={INDIGO} stroke="#101826" strokeWidth={2.5} style={{ cursor: "grab" }}
            onPointerDown={(e) => { dragRef.current = "b"; (e.target as Element).setPointerCapture?.(e.pointerId); }} />
          <text x={X(a[0]) + 16} y={Y(a[1])} fill={TEAL} fontSize={14} fontFamily="monospace" fontWeight={700}>a=({a[0]},{a[1]})</text>
          <text x={X(b[0]) + 16} y={Y(b[1])} fill={INDIGO} fontSize={14} fontFamily="monospace" fontWeight={700}>b=({b[0]},{b[1]})</text>
          <text x={X(proj[0])} y={Y(proj[1]) + 22} fill={YELLOW} fontSize={11} fontFamily="monospace" textAnchor="middle">proj of a on b</text>
          {gridLines.map(([x1, y1, x2, y2], i) => <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke={GRID} />)}
          <line x1={GX(0)} y1={GY(0)} x2={GX(e1x)} y2={GY(e1y)} stroke={TEAL} strokeWidth={3.5} strokeLinecap="round" />
          <line x1={GX(0)} y1={GY(0)} x2={GX(e2x)} y2={GY(e2y)} stroke={PINK} strokeWidth={3.5} strokeLinecap="round" />
          <text x={GX(e1x) + 6} y={GY(e1y)} fill={TEAL} fontSize={12} fontFamily="monospace">î</text>
          <text x={GX(e2x) + 6} y={GY(e2y)} fill={PINK} fontSize={12} fontFamily="monospace">ĵ</text>
          <text x={340} y={292} fill={DIMT} fontSize={11} fontFamily="monospace" textAnchor="middle">columns of M = where î, ĵ land</text>
        </svg>
        <Readout items={[
          ["a·b", dot.toFixed(2)], ["|a|", normA.toFixed(2)], ["|b|", normB.toFixed(2)],
          ["cos θ", cos.toFixed(3)], ["θ", `${angle.toFixed(0)}°`],
          ["M", `[[${M[0]}, ${M[1]}],[${M[2]}, ${M[3]}]]`],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Vector a x" value={a[0]} min={-3.5} max={3.5} step={0.5} onChange={(v) => setA([v, a[1]])} />
        <Slider label="Vector a y" value={a[1]} min={-3.5} max={3.5} step={0.5} onChange={(v) => setA([a[0], v])} />
        <Slider label="Vector b x" value={b[0]} min={-3.5} max={3.5} step={0.5} onChange={(v) => setB([v, b[1]])} />
        <Slider label="Vector b y" value={b[1]} min={-3.5} max={3.5} step={0.5} onChange={(v) => setB([b[0], v])} />
        <Slider label="Apply matrix transform" value={t} min={0} max={1} step={0.05} onChange={setT} format={(v) => `${Math.round(v * 100)}%`} />
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        {(Object.keys(MATRICES) as (keyof typeof MATRICES)[]).map((k) => (
          <Btn key={k} pressed={mat === k} primary={mat === k} onClick={() => setMat(k)}>{MATRICES[k]?.label}</Btn>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Make a perpendicular to b and a·b hits exactly 0 — that is why attention scores, cosine similarity and projections all start with a dot product. Then slide the matrix transform: the whole grid (every possible vector) moves at once, and the columns of M are simply where î and ĵ land.</p>
    </div>
  );
}

/* ---------- 2. Probability & distributions ---------- */
type Dist = "normal" | "bernoulli" | "poisson";
export function DistributionViz() {
  const [dist, setDist] = useState<Dist>("normal");
  const [mu, setMu] = useState(0); const [sigma, setSigma] = useState(1);
  const [p, setP] = useState(0.3); const [lambda, setLambda] = useState(4);
  const [samples, setSamples] = useState<number[]>([]);
  const counter = useRef(0);
  const draw = (): number => {
    counter.current += 1; const i = counter.current;
    if (dist === "bernoulli") return seeded(i * 3 + 1) < p ? 1 : 0;
    if (dist === "poisson") {
      const L = Math.exp(-lambda); let k = 0; let prod = 1;
      do { k += 1; prod *= Math.max(0.0001, seeded(i * 97 + k * 13)); } while (prod > L && k < 30);
      return k - 1;
    }
    const u1 = Math.max(0.0001, seeded(i * 7 + 2)); const u2 = seeded(i * 7 + 5);
    return mu + sigma * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  const addSamples = (n: number) => setSamples((s) => [...s, ...Array.from({ length: n }, draw)].slice(-2000));
  const switchDist = (d: Dist) => { setDist(d); setSamples([]); };
  const theory = dist === "normal" ? { m: mu, v: sigma * sigma }
    : dist === "bernoulli" ? { m: p, v: p * (1 - p) } : { m: lambda, v: lambda };
  const sm = mean(samples);
  const sv = samples.length > 1 ? mean(samples.map((x) => (x - sm) ** 2)) : 0;
  const bins = useMemo(() => {
    if (dist === "bernoulli") return [0, 1].map((v) => ({ label: String(v), count: samples.filter((x) => x === v).length }));
    if (dist === "poisson") return Array.from({ length: 13 }, (_, v) => ({ label: String(v), count: samples.filter((x) => x === v).length }));
    return Array.from({ length: 17 }, (_, i) => {
      const lo = -4 + i * 0.5;
      return { label: lo.toFixed(1), count: samples.filter((x) => x >= lo && x < lo + 0.5).length };
    });
  }, [samples, dist]);
  const maxCount = Math.max(1, ...bins.map((b) => b.count));
  const curve = useMemo(() => {
    if (dist !== "normal") return "";
    return Array.from({ length: 49 }, (_, i) => {
      const x = -4 + i / 6;
      const pdf = Math.exp(-((x - mu) ** 2) / (2 * sigma * sigma)) / (sigma * Math.sqrt(2 * Math.PI));
      return `${i === 0 ? "M" : "L"}${30 + (x + 4) / 8 * 400},${170 - pdf * 320}`;
    }).join(" ");
  }, [dist, mu, sigma]);
  return (
    <div>
      <Stage label="Sampling histogram converging to the theoretical distribution as samples accumulate">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>
          {dist === "normal" ? `Normal(μ=${mu}, σ=${sigma}) — heights, marks, measurement noise`
            : dist === "bernoulli" ? `Bernoulli(p=${p}) — one coin flip / click / conversion`
            : `Poisson(λ=${lambda}) — events per interval: calls, arrivals, defects`}
        </p>
        <svg viewBox="0 0 460 200" className="w-full h-auto mt-2" aria-hidden>
          <line x1={30} x2={430} y1={170} y2={170} stroke={GRID} />
          {bins.map((b, i) => {
            const bw = 400 / bins.length; const h = b.count / maxCount * 140;
            return (
              <g key={i}>
                <rect x={32 + i * bw} y={170 - h} width={bw - 3} height={h} rx={3} fill={TEAL} opacity={0.85} className="viz-move" />
                {(dist !== "normal" || i % 2 === 0) && (
                  <text x={32 + i * bw + bw / 2} y={188} fill={DIMT} fontSize={10} textAnchor="middle" fontFamily="monospace">{b.label}</text>
                )}
              </g>
            );
          })}
          {curve && <path d={curve} fill="none" stroke={YELLOW} strokeWidth={2.5} />}
        </svg>
        <Readout items={[
          ["samples n", String(samples.length)],
          ["sample mean", samples.length ? sm.toFixed(3) : "—"],
          ["theory mean", theory.m.toFixed(3)],
          ["sample var", samples.length ? sv.toFixed(3) : "—"],
          ["theory var", theory.v.toFixed(3)],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        {(["normal", "bernoulli", "poisson"] as Dist[]).map((d) => (
          <Btn key={d} pressed={dist === d} primary={dist === d} onClick={() => switchDist(d)}>
            {d === "normal" ? "Normal" : d === "bernoulli" ? "Bernoulli" : "Poisson"}
          </Btn>
        ))}
        <Btn primary onClick={() => addSamples(50)}>Sample +50</Btn>
        <Btn onClick={() => addSamples(500)}>Sample +500</Btn>
        <Btn onClick={() => setSamples([])}>Reset samples</Btn>
      </div>
      <div className="mt-2 space-y-1">
        {dist === "normal" && <>
          <Slider label="Mean μ" value={mu} min={-2} max={2} step={0.25} onChange={(v) => { setMu(v); setSamples([]); }} />
          <Slider label="Std dev σ" value={sigma} min={0.3} max={2} step={0.1} onChange={(v) => { setSigma(v); setSamples([]); }} format={(v) => v.toFixed(1)} />
        </>}
        {dist === "bernoulli" && <Slider label="Success prob p" value={p} min={0.05} max={0.95} step={0.05} onChange={(v) => { setP(v); setSamples([]); }} format={(v) => v.toFixed(2)} />}
        {dist === "poisson" && <Slider label="Rate λ" value={lambda} min={0.5} max={10} step={0.5} onChange={(v) => { setLambda(v); setSamples([]); }} format={(v) => v.toFixed(1)} />}
      </div>
      <p className="text-sm text-[var(--dim)] mt-1">Sample +50 a few times: the histogram is jagged and the sample mean wanders. Sample +500 and it hugs the theory — the law of large numbers. Note Poisson's fingerprint: mean = variance = λ.</p>
    </div>
  );
}

/* ---------- 3. Hypothesis testing & p-value ---------- */
function erf(x: number) {
  const s = x < 0 ? -1 : 1; const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return s * y;
}
export function HypothesisViz() {
  const [n, setN] = useState(200);
  const [effect, setEffect] = useState(2); // percentage points over 10% baseline
  const base = 0.10;
  const se = Math.sqrt(base * (1 - base) * 2 / n);
  const z = (effect / 100) / se;
  const pVal = 2 * (1 - 0.5 * (1 + erf(Math.abs(z) / Math.SQRT2)));
  const power = 0.5 * (1 + erf((Math.abs(z) - 1.96) / Math.SQRT2));
  const X = (v: number) => 230 + v * 52; const pdf = (v: number) => Math.exp(-v * v / 2) / Math.sqrt(2 * Math.PI);
  const curve = Array.from({ length: 65 }, (_, i) => {
    const v = -4 + i / 8;
    return `${i === 0 ? "M" : "L"}${X(v)},${175 - pdf(v) * 330}`;
  }).join(" ");
  const tail = (from: number, to: number) => {
    const pts = Array.from({ length: 25 }, (_, i) => from + (to - from) * i / 24);
    return `M${X(from)},175 ` + pts.map((v) => `L${X(v)},${175 - pdf(v) * 330}`).join(" ") + ` L${X(to)},175 Z`;
  };
  const zc = Math.min(3.9, Math.abs(z));
  return (
    <div>
      <Stage label="Null distribution with the p-value tails shaded; sample size and effect size sliders move the observed z">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>A/B test · baseline conversion 10% · H₀: no difference · α = 0.05 (z = ±1.96)</p>
        <svg viewBox="0 0 460 205" className="w-full h-auto mt-2" aria-hidden>
          <path d={tail(zc, 4)} fill={PINK} opacity={0.75} />
          <path d={tail(-4, -zc)} fill={PINK} opacity={0.75} />
          <path d={curve} fill="none" stroke={SKY} strokeWidth={2.5} />
          <line x1={30} x2={430} y1={175} y2={175} stroke={GRID} />
          {[-1.96, 1.96].map((v) => (
            <g key={v}><line x1={X(v)} x2={X(v)} y1={60} y2={175} stroke={YELLOW} strokeDasharray="4 4" />
              <text x={X(v)} y={52} fill={YELLOW} fontSize={11} textAnchor="middle" fontFamily="monospace">{v > 0 ? "+1.96" : "−1.96"}</text></g>
          ))}
          <line x1={X(zc)} x2={X(zc)} y1={30} y2={175} stroke={PINK} strokeWidth={2.5} className="viz-move" />
          <text x={zc > 2.4 ? X(zc) - 8 : X(zc) + 8} y={26} fill={PINK} fontSize={12} fontFamily="monospace"
            textAnchor={zc > 2.4 ? "end" : "start"}>observed z={z.toFixed(2)}</text>
          <text x={230} y={196} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">pink area = p-value (both tails)</text>
        </svg>
        <Readout items={[
          ["n per group", String(n)], ["observed lift", `+${effect.toFixed(1)} pts`],
          ["std error", `${(se * 100).toFixed(2)} pts`], ["z", z.toFixed(2)],
          ["p-value", pVal < 0.001 ? pVal.toExponential(1) : pVal.toFixed(3)],
          ["power ≈", `${Math.round(power * 100)}%`],
        ]} />
        <p className="mt-2 font-medium" style={{ color: pVal < 0.05 ? GREEN : ORANGE }} aria-live="polite">
          {pVal < 0.05
            ? `p < 0.05 → reject H₀: a lift this big would be rare (${(pVal * 100).toFixed(1)}%) if B were truly no better.`
            : `p ≥ 0.05 → cannot reject H₀: noise alone plausibly explains +${effect.toFixed(1)} pts at n=${n}/group. That is not proof of no effect.`}
        </p>
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Sample size per group" value={n} min={50} max={5000} step={50} onChange={setN} />
        <Slider label="Observed lift (pts)" value={effect} min={0} max={6} step={0.2} onChange={setEffect} format={(v) => `+${v.toFixed(1)}`} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-1">Same +2-point lift: meaningless at n=200, decisive at n=5,000 — p-values measure evidence, not importance. Type I error (false alarm) is capped at α=5% by design; Type II (missing a real effect) shrinks as n and power grow.</p>
    </div>
  );
}

/* ---------- 4. Feature selection ---------- */
const FEATURES = ["income", "age", "clicks_7d", "zip_code", "session_min", "device_id", "past_purchases", "referral_src"];
const IMPORTANCE: Record<string, number[]> = {
  filter: [0.92, 0.55, 0.81, 0.12, 0.64, 0.05, 0.88, 0.31],
  wrapper: [0.95, 0.48, 0.86, 0.02, 0.59, 0.01, 0.90, 0.22],
  embedded: [0.90, 0.52, 0.79, 0.0, 0.61, 0.0, 0.85, 0.18],
};
const CV_SCORE: Record<string, number[]> = {
  filter: [0.71, 0.79, 0.84, 0.86, 0.865, 0.862, 0.858, 0.855],
  wrapper: [0.72, 0.81, 0.86, 0.878, 0.88, 0.877, 0.874, 0.872],
  embedded: [0.715, 0.80, 0.855, 0.872, 0.875, 0.873, 0.870, 0.868],
};
export function FeatureSelectionViz() {
  const [method, setMethod] = useState<"filter" | "wrapper" | "embedded">("filter");
  const [k, setK] = useState(4);
  const imp = IMPORTANCE[method] ?? [];
  const ranked = FEATURES.map((f, i) => ({ f, v: imp[i] ?? 0 })).sort((x, y) => y.v - x.v);
  const selected = new Set(ranked.slice(0, k).map((r) => r.f));
  const scores = CV_SCORE[method] ?? [];
  const score = scores[k - 1] ?? 0;
  const bestK = scores.indexOf(Math.max(...scores)) + 1;
  const X = (i: number) => 50 + i * 52; const Y = (v: number) => 175 - (v - 0.68) / 0.22 * 140;
  return (
    <div>
      <Stage label="Feature importance bars and cross-validation score as the number of kept features changes">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>
          {method === "filter" ? "Filter: score each feature alone (correlation / mutual information) — fast, ignores interactions"
            : method === "wrapper" ? "Wrapper: search subsets, score by CV (forward selection / RFE) — best score, expensive"
            : "Embedded: selection inside training (Lasso zeroes coefficients, tree importances) — fast and model-aware"}
        </p>
        <div className="space-y-1.5 mt-3">
          {ranked.map((r) => (
            <Bar key={r.f} label={`${selected.has(r.f) ? "✓" : "·"} ${r.f}`} v={r.v} max={1}
              color={selected.has(r.f) ? TEAL : "rgba(255,255,255,0.25)"} text={r.v.toFixed(2)} />
          ))}
        </div>
        <svg viewBox="0 0 460 195" className="w-full h-auto mt-3" aria-hidden>
          <line x1={40} x2={430} y1={175} y2={175} stroke={GRID} />
          <polyline points={scores.map((v, i) => `${X(i)},${Y(v)}`).join(" ")} fill="none" stroke={YELLOW} strokeWidth={2.5} />
          {scores.map((v, i) => (
            <g key={i}>
              <circle cx={X(i)} cy={Y(v)} r={i + 1 === k ? 8 : 4.5} fill={i + 1 === k ? PINK : YELLOW} className="viz-ball" />
              <text x={X(i)} y={192} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">k={i + 1}</text>
            </g>
          ))}
          <text x={X(k - 1)} y={Y(score) - 16} fill={PINK} fontSize={12} textAnchor="middle" fontFamily="monospace">
            CV {(score * 100).toFixed(1)}%
          </text>
        </svg>
        <Readout items={[
          ["method", method], ["kept features k", String(k)],
          ["CV score", `${(score * 100).toFixed(1)}%`], ["best k here", String(bestK)],
          ["dropped", FEATURES.filter((f) => !selected.has(f)).join(", ") || "none"],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        {(["filter", "wrapper", "embedded"] as const).map((m) => (
          <Btn key={m} pressed={method === m} primary={method === m} onClick={() => setMethod(m)}>
            {m === "filter" ? "Filter" : m === "wrapper" ? "Wrapper" : "Embedded"}
          </Btn>
        ))}
      </div>
      <div className="mt-2"><Slider label="Features kept (k)" value={k} min={1} max={8} step={1} onChange={setK} /></div>
      <p className="text-sm text-[var(--dim)] mt-1">Score rises, peaks, then sags as noise features (zip_code, device_id) sneak back in — more features is not more signal. Embedded Lasso sets useless coefficients to exactly 0.00. Always select features inside the CV loop, or selection leaks the test fold.</p>
    </div>
  );
}

/* ---------- 5. Recommender / collaborative filtering ---------- */
const MOVIES = ["Action", "Romance", "Sci-Fi", "Comedy", "Drama"];
const RATINGS: { user: string; r: (number | null)[] }[] = [
  { user: "You", r: [5, 1, 5, null, 2] },
  { user: "Asha", r: [5, 2, 4, 5, 2] },
  { user: "Ravi", r: [1, 5, 1, 2, 5] },
  { user: "Meera", r: [4, 1, 5, 4, 1] },
  { user: "Kabir", r: [2, 4, 2, 1, 4] },
];
export function RecommenderViz() {
  const [target, setTarget] = useState(3);
  const you = RATINGS[0]?.r ?? [];
  const sims = RATINGS.slice(1).map((u) => {
    const pairs = you.map((v, i) => [v, u.r[i]] as const).filter(([x, y]) => x !== null && y !== null && y !== undefined);
    const dot = pairs.reduce((s, [x, y]) => s + (x ?? 0) * (y ?? 0), 0);
    const nx = Math.sqrt(pairs.reduce((s, [x]) => s + (x ?? 0) ** 2, 0));
    const ny = Math.sqrt(pairs.reduce((s, [, y]) => s + (y ?? 0) ** 2, 0));
    return { user: u.user, sim: nx && ny ? dot / (nx * ny) : 0, rating: u.r[target] ?? null };
  }).sort((x, y) => y.sim - x.sim);
  const usable = sims.filter((s) => s.rating !== null);
  const pred = usable.length
    ? usable.reduce((s, u) => s + u.sim * (u.rating ?? 0), 0) / usable.reduce((s, u) => s + u.sim, 0)
    : 0;
  return (
    <div>
      <Stage label="User-item rating matrix; similar users predict your missing rating by similarity-weighted average">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>ratings 1–5 · “?” = missing · predict yours from taste-twins (cosine similarity)</p>
        <div className="overflow-x-auto mt-3">
          <table className="font-mono2 text-sm border-collapse min-w-[420px]">
            <thead><tr><th className="text-left pr-3 py-1" style={{ color: DIMT }}>user</th>
              {MOVIES.map((m, i) => (
                <th key={m} className="px-2 py-1" style={{ color: i === target ? YELLOW : DIMT }}>{m}</th>
              ))}</tr></thead>
            <tbody>
              {RATINGS.map((u) => (
                <tr key={u.user}>
                  <td className="pr-3 py-1 font-semibold" style={{ color: u.user === "You" ? TEAL : "#eef0f3" }}>{u.user}</td>
                  {u.r.map((v, i) => (
                    <td key={i} className="px-2 py-1 text-center rounded"
                      style={{
                        background: i === target ? "rgba(242,193,78,0.16)" : "transparent",
                        color: v === null ? PINK : "#eef0f3", fontWeight: v === null ? 700 : 400,
                      }}>{v === null ? "?" : v}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="space-y-1.5 mt-4">
          {sims.map((s) => (
            <Bar key={s.user} label={`${s.user} similarity`} v={s.sim} max={1}
              color={s.sim > 0.85 ? TEAL : INDIGO}
              text={`${s.sim.toFixed(2)} · rated ${s.rating ?? "—"}`} />
          ))}
        </div>
        <Readout items={[
          ["predicting", `You × ${MOVIES[target]}`],
          ["predicted rating", pred ? pred.toFixed(2) : "—"],
          ["closest taste-twin", sims[0]?.user ?? "—"],
        ]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>
          Latent-factor view: You ≈ [action-lover 0.95, romance 0.10], {MOVIES[target]} ≈ [0.85, 0.30] → dot ≈ {pred ? pred.toFixed(1) : "—"} after scaling. Matrix factorization learns such hidden factors for every user and item.
        </p>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Choose movie to predict">
        {MOVIES.map((m, i) => (
          <Btn key={m} pressed={target === i} primary={target === i} onClick={() => setTarget(i)}>Predict {m}</Btn>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Asha and Meera rate like you, so their Comedy scores dominate the weighted average; Ravi's opposite taste barely counts. Content-based filtering instead matches item features (genre, cast) — it works for brand-new users, where collaborative filtering has a cold-start problem.</p>
    </div>
  );
}

/* ---------- 6. GANs ---------- */
export function GanViz() {
  const [epoch, setEpoch] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [collapse, setCollapse] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setEpoch((e) => {
      if (e >= 100) { setPlaying(false); return 100; }
      return e + 2;
    }), 90);
    return () => clearInterval(id);
  }, [playing]);
  const t = epoch / 100;
  const real = Array.from({ length: 26 }, (_, i) => {
    const c: [number, number] = i % 2 === 0 ? [150, 105] : [310, 105];
    return [c[0] + (seeded(i * 3 + 1) - 0.5) * 90, c[1] + (seeded(i * 3 + 2) - 0.5) * 90] as const;
  });
  const fake = real.map(([rx, ry], i) => {
    const sx = 230 + (seeded(i * 5 + 3) - 0.5) * 60;
    const sy = 185 + (seeded(i * 5 + 4) - 0.5) * 30;
    const tx = collapse ? 150 + (seeded(i * 5 + 3) - 0.5) * 26 : rx + (seeded(i * 9 + 1) - 0.5) * 18;
    const ty = collapse ? 105 + (seeded(i * 5 + 4) - 0.5) * 26 : ry + (seeded(i * 9 + 2) - 0.5) * 18;
    return [sx + (tx - sx) * t, sy + (ty - sy) * t] as const;
  });
  const dReal = 0.98 - 0.46 * t;
  const dFake = collapse ? 0.04 + 0.62 * t : 0.03 + 0.47 * t;
  return (
    <div>
      <Stage label="GAN duel: fake samples migrate toward the real distribution while discriminator scores converge to one half">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>teal = real data (two clusters) · pink = generator fakes · D scores: P(real)</p>
        <svg viewBox="0 0 460 215" className="w-full h-auto mt-2" aria-hidden>
          {real.map(([x, y], i) => <circle key={`r${i}`} cx={x} cy={y} r={6} fill={TEAL} opacity={0.85} />)}
          {fake.map(([x, y], i) => <circle key={`f${i}`} cx={x} cy={y} r={6} fill={PINK} opacity={0.9} className="viz-ball" />)}
          <text x={150} y={28} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">real cluster A</text>
          <text x={310} y={28} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">real cluster B</text>
          {collapse && t > 0.4 && <text x={310} y={105} fill={ORANGE} fontSize={13} textAnchor="middle" fontFamily="monospace">cluster B never generated!</text>}
        </svg>
        <div className="space-y-1.5">
          <Bar label="D(real samples)" v={dReal} max={1} color={TEAL} text={dReal.toFixed(2)} />
          <Bar label="D(fake samples)" v={dFake} max={1} color={PINK} text={dFake.toFixed(2)} />
        </div>
        <Readout items={[
          ["epoch", String(epoch)],
          ["generator loss −log D(fake)", (-Math.log(Math.max(0.01, dFake))).toFixed(2)],
          ["state", collapse && t > 0.4 ? "MODE COLLAPSE" : t > 0.85 ? "equilibrium: D ≈ 0.5, guessing" : t < 0.15 ? "D wins easily" : "duel in progress"],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary onClick={() => { if (epoch >= 100) setEpoch(0); setPlaying(!playing); }}>
          {playing ? "Pause training" : "▶ Train the duel"}
        </Btn>
        <Btn pressed={collapse} primary={collapse} onClick={() => setCollapse(!collapse)}>Mode collapse</Btn>
        <Btn onClick={() => { setEpoch(0); setPlaying(false); }}>Reset</Btn>
      </div>
      <div className="mt-2"><Slider label="Training epoch" value={epoch} min={0} max={100} step={2} onChange={setEpoch} /></div>
      <p className="text-sm text-[var(--dim)] mt-1">The generator never sees real data — it only gets D's verdict as gradient signal, and improves by fooling D. Perfect equilibrium: fakes match the real distribution and D outputs 0.5 everywhere. Mode collapse is the classic failure: G finds one output D accepts and repeats it, ignoring whole clusters.</p>
    </div>
  );
}

/* ---------- 7. Vision Transformer ---------- */
export function VitViz() {
  const [patch, setPatch] = useState(16);
  const [sel, setSel] = useState(5);
  const grid = 64 / patch; // 8, 4 or 2
  const cell = 256 / grid;
  const colorAt = (r: number, c: number) => {
    const x = (c + 0.5) / grid; const y = (r + 0.5) / grid;
    if (Math.hypot(x - 0.78, y - 0.2) < 0.14) return YELLOW; // sun
    if (y > 0.95 - Math.abs(x - 0.35) * 0.9 && x < 0.7) return "#3f6212"; // mountain
    if (y > 0.78) return TEAL; // lake
    return SKY;
  };
  const patches = Array.from({ length: grid * grid }, (_, i) => ({
    r: Math.floor(i / grid), c: i % grid, color: colorAt(Math.floor(i / grid), i % grid),
  }));
  const selPatch = patches[Math.min(sel, patches.length - 1)];
  const attn = patches.map((p) => {
    if (!selPatch) return 0;
    const same = p.color === selPatch.color ? 1 : 0.12;
    const dist = Math.hypot(p.r - selPatch.r, p.c - selPatch.c);
    return same * Math.exp(-dist * 0.35);
  });
  const attnSum = attn.reduce((s, v) => s + v, 0) || 1;
  const topAttn = patches.map((p, i) => ({ i, w: (attn[i] ?? 0) / attnSum, color: p.color }))
    .sort((x, y) => y.w - x.w).slice(0, 5);
  return (
    <div>
      <Stage label="Image split into patches; each patch becomes a token with position, and attention links similar patches">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>64×64 image → {patch}×{patch} patches → {grid * grid} patch tokens + [CLS] · click a patch</p>
        <div className="grid sm:grid-cols-[auto_1fr] gap-5 mt-3 items-start">
          <svg viewBox="0 0 256 256" className="w-[256px] max-w-full h-auto rounded-xl" aria-hidden>
            {patches.map((p, i) => (
              <rect key={i} x={p.c * cell + 1} y={p.r * cell + 1} width={cell - 2} height={cell - 2} rx={4}
                fill={p.color} opacity={sel === i ? 1 : 0.55 + ((attn[i] ?? 0) / attnSum) * 2.2}
                stroke={sel === i ? "#fff" : "none"} strokeWidth={sel === i ? 3 : 0}
                style={{ cursor: "pointer" }} onClick={() => setSel(i)} />
            ))}
          </svg>
          <div>
            <p className="font-mono2 text-xs" style={{ color: DIMT }}>token sequence fed to the transformer:</p>
            <div className="flex flex-wrap gap-1.5 mt-2">
              <span className="font-mono2 text-xs px-2 py-1.5 rounded-md token-chip" style={{ background: YELLOW, color: "#101826", fontWeight: 700 }}>[CLS]</span>
              {patches.slice(0, 15).map((p, i) => (
                <button key={i} type="button" onClick={() => setSel(i)} aria-label={`Select patch ${i + 1}`}
                  aria-pressed={sel === i}
                  className="font-mono2 text-xs px-2 py-1.5 rounded-md border min-h-[32px]"
                  style={{ borderColor: sel === i ? "#fff" : GRID, color: p.color }}>
                  P{i + 1}+pos{i + 1}
                </button>
              ))}
              {patches.length > 15 && <span className="font-mono2 text-xs px-2 py-1.5" style={{ color: DIMT }}>… {patches.length} total</span>}
            </div>
            <p className="font-mono2 text-xs mt-4" style={{ color: DIMT }}>patch {Math.min(sel, patches.length - 1) + 1} attends most to:</p>
            <div className="space-y-1.5 mt-2">
              {topAttn.map((a) => (
                <Bar key={a.i} label={`patch ${a.i + 1}`} v={a.w} max={0.6} color={a.color} text={`${Math.round(a.w * 100)}%`} />
              ))}
            </div>
          </div>
        </div>
        <Readout items={[
          ["patch size", `${patch}×${patch}`], ["tokens", `${grid * grid} + [CLS]`],
          ["each patch flattened", `${patch * patch * 3} values → projected to d_model`],
          ["real ViT-B/16", "224×224 → 196 tokens"],
        ]} />
      </Stage>
      <div className="mt-3"><Slider label="Patch size (px)" value={patch} min={8} max={32} step={8}
        onChange={(v) => { setPatch(v); setSel(0); }} format={(v) => `${v}×${v}`} /></div>
      <p className="text-sm text-[var(--dim)] mt-1">No convolutions at all: chop, flatten, linearly project, add position embeddings, and let self-attention do the rest — exactly like word tokens. Smaller patches = more tokens = finer detail but attention cost grows quadratically. The [CLS] token's final vector feeds the classifier.</p>
    </div>
  );
}

/* ---------- 8. Speech AI: ASR & TTS ---------- */
const SPEECH_STAGES = [
  { name: "Waveform", asr: "Microphone samples air pressure 16,000×/second: “turn on the lights” as a 1-D signal.", tts: "Final step: a vocoder turns the spectrogram back into a pressure waveform your speaker plays." },
  { name: "Mel spectrogram", asr: "Short windows → FFT → mel filterbank: time × frequency image, frequencies warped to human pitch perception.", tts: "The acoustic model predicts a mel spectrogram frame by frame from the text encoding." },
  { name: "Encoder", asr: "Whisper's transformer encoder reads spectrogram frames; the decoder then emits text tokens, attending back to audio.", tts: "A text encoder (often transformer) turns characters/phonemes into hidden states with prosody." },
  { name: "Text tokens", asr: "Output: “Turn on the lights.” — with timestamps, language ID, even translation, from one multitask model.", tts: "Input: “Turn on the lights.” — normalized (numbers, abbreviations expanded) before encoding." },
];
export function SpeechViz() {
  const [dir, setDir] = useState<"asr" | "tts">("asr");
  const [step, setStep] = useState(0);
  const order = dir === "asr" ? [0, 1, 2, 3] : [3, 2, 1, 0];
  const stageIdx = order[step] ?? 0;
  const stage = SPEECH_STAGES[stageIdx];
  const wave = Array.from({ length: 56 }, (_, i) =>
    Math.abs(Math.sin(i * 0.55) * Math.sin(i * 0.13 + 1)) * (i > 8 && i < 48 ? 1 : 0.25));
  return (
    <div>
      <Stage label="Speech pipeline step-through: waveform, mel spectrogram, encoder, text tokens — and the reverse for TTS">
        <div className="flex flex-wrap items-center gap-2">
          {order.map((si, i) => (
            <span key={si} className="flex items-center gap-2">
              <button type="button" onClick={() => setStep(i)} aria-pressed={step === i}
                aria-label={`Go to stage ${SPEECH_STAGES[si]?.name}`}
                className="font-mono2 text-sm px-3 py-2 rounded-full border min-h-[40px]"
                style={step === i
                  ? { background: YELLOW, color: "#101826", borderColor: "transparent", fontWeight: 700 }
                  : { borderColor: GRID, color: DIMT }}>
                {SPEECH_STAGES[si]?.name}
              </button>
              {i < 3 && <span aria-hidden style={{ color: DIMT }}>→</span>}
            </span>
          ))}
        </div>
        <div className="mt-4 min-h-[150px]">
          {stageIdx === 0 && (
            <svg viewBox="0 0 460 140" className="w-full h-auto" aria-hidden>
              <line x1={10} x2={450} y1={70} y2={70} stroke={GRID} />
              {wave.map((v, i) => (
                <line key={i} x1={18 + i * 7.7} x2={18 + i * 7.7} y1={70 - v * 58} y2={70 + v * 58}
                  stroke={TEAL} strokeWidth={3.4} strokeLinecap="round" className="token-chip" style={{ animationDelay: `${i * 0.02}s` }} />
              ))}
              <text x={230} y={132} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">16 kHz waveform · ~2.1 s</text>
            </svg>
          )}
          {stageIdx === 1 && (
            <svg viewBox="0 0 460 150" className="w-full h-auto" aria-hidden>
              {Array.from({ length: 14 }, (_, r) => Array.from({ length: 36 }, (_, c) => {
                const v = Math.exp(-Math.abs(r - (4 + 5 * Math.sin(c * 0.32))) * 0.55) * (c > 4 && c < 32 ? 1 : 0.2);
                return <rect key={`${r}-${c}`} x={30 + c * 11.4} y={8 + r * 9.4} width={10} height={8.4} rx={2}
                  fill={v > 0.66 ? YELLOW : v > 0.4 ? ORANGE : v > 0.2 ? INDIGO : "rgba(255,255,255,0.08)"} opacity={0.35 + v * 0.65} />;
              }))}
              <text x={230} y={146} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">mel spectrogram: x = time, y = mel frequency, brightness = energy</text>
            </svg>
          )}
          {stageIdx === 2 && (
            <div className="flex flex-wrap gap-2 py-4" aria-hidden>
              {["audio frames", "→", "transformer encoder ×32", "→", "cross-attention", "→", "decoder"].map((s, i) => (
                <span key={i} className="font-mono2 text-sm px-3 py-2.5 rounded-xl border token-chip"
                  style={{ borderColor: s === "→" ? "transparent" : INDIGO, color: s === "→" ? DIMT : INDIGO, animationDelay: `${i * 0.15}s` }}>{s}</span>
              ))}
              <p className="w-full font-mono2 text-xs mt-2" style={{ color: DIMT }}>Whisper-large: 1.55B params, trained on 680k hours of weakly-supervised audio</p>
            </div>
          )}
          {stageIdx === 3 && (
            <div className="py-4" aria-hidden>
              <div className="flex flex-wrap gap-1.5">
                {["Turn", " on", " the", " lights", "."].map((t, i) => (
                  <span key={i} className="font-mono2 text-base px-3 py-2 rounded-lg border token-chip"
                    style={{ borderColor: TEAL, color: TEAL, animationDelay: `${i * 0.3}s` }}>{t.replace(/ /g, "␣")}</span>
                ))}
              </div>
              <p className="font-mono2 text-xs mt-3" style={{ color: DIMT }}>special tokens carry task: &lt;|transcribe|&gt; &lt;|en|&gt; &lt;|0.00|&gt; timestamps</p>
            </div>
          )}
        </div>
        <p className="leading-relaxed" aria-live="polite"><strong style={{ color: YELLOW }}>{stage?.name}.</strong> {dir === "asr" ? stage?.asr : stage?.tts}</p>
        <Readout items={[["direction", dir === "asr" ? "ASR: speech → text" : "TTS: text → speech"], ["step", `${step + 1} / 4`]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={dir === "asr"} primary={dir === "asr"} onClick={() => { setDir("asr"); setStep(0); }}>ASR (Whisper)</Btn>
        <Btn pressed={dir === "tts"} primary={dir === "tts"} onClick={() => { setDir("tts"); setStep(0); }}>TTS (reverse)</Btn>
        <Btn disabled={step === 0} onClick={() => setStep(step - 1)}>← Back</Btn>
        <Btn primary disabled={step === 3} onClick={() => setStep(step + 1)}>Next stage →</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">ASR and TTS are mirror pipelines sharing the mel spectrogram as the middle representation. Word error rate (WER) scores ASR; TTS is judged by naturalness (MOS) and intelligibility — increasingly by running ASR on its own output.</p>
    </div>
  );
}

/* ---------- 9. Instruction fine-tuning (SFT) ---------- */
const SFT_EXAMPLES = [
  {
    prompt: ["User:", "Explain", " gravity", " in", " one", " line", "."],
    response: ["Assistant:", " Gravity", " is", " mass", " bending", " spacetime", ",", " pulling", " objects", " together", "."],
    base: "Explain gravity in one line. Explain photosynthesis in one line. Explain entropy in one line. Explain…",
    sft: "Gravity is mass bending spacetime, pulling objects together.",
  },
  {
    prompt: ["User:", "Write", " a", " haiku", " about", " rain", "."],
    response: ["Assistant:", " Soft", " rain", " on", " rooftops", " —", " the", " city", " hums", " a", " grey", " lullaby", "."],
    base: "Write a haiku about rain. Write a haiku about snow. Write a haiku about wind. Write a…",
    sft: "Soft rain on rooftops — the city hums a grey lullaby.",
  },
];
export function SftViz() {
  const [ex, setEx] = useState(0);
  const [maskPrompt, setMaskPrompt] = useState(true);
  const [showSft, setShowSft] = useState(false);
  const e = SFT_EXAMPLES[ex] ?? SFT_EXAMPLES[0];
  const trainable = (e?.response.length ?? 0) + (maskPrompt ? 0 : (e?.prompt.length ?? 0));
  return (
    <div>
      <Stage label="SFT loss masking: prompt tokens labelled minus 100 and ignored, response tokens carry the loss">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>one SFT training example · labels: prompt = −100 (ignored) · response = token id (loss)</p>
        <div className="flex flex-wrap gap-1.5 mt-3">
          {e?.prompt.map((t, i) => (
            <span key={`p${i}`} className="font-mono2 text-sm px-2.5 py-2 rounded-lg border token-chip"
              style={{
                borderColor: maskPrompt ? GRID : ORANGE,
                color: maskPrompt ? DIMT : ORANGE,
                textDecoration: maskPrompt ? "line-through" : "none",
                animationDelay: `${i * 0.06}s`,
              }} title={maskPrompt ? "label −100" : "loss here"}>{t.replace(/ /g, "␣")}</span>
          ))}
          {e?.response.map((t, i) => (
            <span key={`r${i}`} className="font-mono2 text-sm px-2.5 py-2 rounded-lg border token-chip"
              style={{ borderColor: TEAL, color: TEAL, background: "rgba(45,212,191,0.1)", animationDelay: `${(i + 7) * 0.06}s` }}>
              {t.replace(/ /g, "␣")}
            </span>
          ))}
        </div>
        <Readout items={[
          ["prompt tokens", String(e?.prompt.length ?? 0)],
          ["response tokens", String(e?.response.length ?? 0)],
          ["tokens carrying loss", String(trainable)],
          ["masking", maskPrompt ? "ON (standard SFT)" : "OFF (trains on questions too)"],
        ]} />
        <div className="mt-4 rounded-2xl border p-4" style={{ borderColor: GRID }}>
          <p className="font-mono2 text-xs" style={{ color: DIMT }}>{showSft ? "AFTER SFT — assistant" : "BASE MODEL — raw next-token predictor"}</p>
          <p className="mt-1.5 leading-relaxed" aria-live="polite">{showSft ? e?.sft : e?.base}</p>
        </div>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={showSft} primary={showSft} onClick={() => setShowSft(!showSft)}>
          {showSft ? "Showing: after SFT" : "Show after SFT"}
        </Btn>
        <Btn pressed={!maskPrompt} primary={!maskPrompt} onClick={() => setMaskPrompt(!maskPrompt)}>
          Loss on prompt too
        </Btn>
        <Btn onClick={() => setEx((ex + 1) % SFT_EXAMPLES.length)}>Next example</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Pretraining taught the base model to continue text — so it continues your question with more questions. SFT trains on curated (instruction, response) pairs with loss only on response tokens: the model learns to answer, in format, then stop. Quality beats quantity — a few thousand excellent demonstrations can transform behavior.</p>
    </div>
  );
}

/* ---------- 10. LLM evaluation & hallucination ---------- */
const CLAIMS = [
  { text: "The Eiffel Tower was completed in 1889", ok: true, src: "Source doc: “…completed in 1889 for the World's Fair.”" },
  { text: "and stands 330 metres tall", ok: true, src: "Source doc: “…330 m including antennas.”" },
  { text: "It was designed by Gustave Eiffel personally as a wedding gift", ok: false, src: "No source support: designed by his company's engineers; not a wedding gift." },
  { text: "and receives 7 million visitors a year.", ok: true, src: "Source doc: “…around 7 million visitors annually.”" },
];
export function EvalViz() {
  const [checked, setChecked] = useState(false);
  const [strict, setStrict] = useState(50);
  const [mode, setMode] = useState<"bench" | "judge">("bench");
  const judgeScore = Math.round(92 - strict * 0.45);
  return (
    <div>
      <Stage label="Groundedness check highlighting unsupported claims; benchmark versus LLM-as-judge scoring">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>model answer, claim by claim, checked against retrieved source documents</p>
        <p className="text-lg leading-relaxed mt-3">
          {CLAIMS.map((c, i) => (
            <span key={i} className="rounded px-1 py-0.5 viz-move"
              style={checked ? {
                background: c.ok ? "rgba(52,211,153,0.18)" : "rgba(244,114,182,0.28)",
                color: c.ok ? GREEN : PINK,
                textDecoration: c.ok ? "none" : "underline wavy",
              } : {}}>
              {c.text}{i < CLAIMS.length - 1 ? " " : ""}
            </span>
          ))}
        </p>
        {checked && (
          <ul className="mt-3 space-y-1.5 text-sm">
            {CLAIMS.map((c, i) => (
              <li key={i} style={{ color: c.ok ? GREEN : PINK }}>
                {c.ok ? "✓ supported" : "✗ UNSUPPORTED (hallucination)"} — <span style={{ color: DIMT }}>{c.src}</span>
              </li>
            ))}
          </ul>
        )}
        <div className="space-y-1.5 mt-4">
          {mode === "bench" ? <>
            <Bar label="MMLU (knowledge)" v={86} max={100} color={SKY} text="86.0%" />
            <Bar label="HumanEval (code)" v={78} max={100} color={TEAL} text="78.2%" />
            <Bar label="GSM8K (maths)" v={91} max={100} color={INDIGO} text="91.4%" />
          </> : <>
            <Bar label="LLM judge: helpfulness" v={judgeScore} max={100} color={YELLOW} text={`${judgeScore}/100`} />
            <Bar label="LLM judge: groundedness" v={Math.max(5, judgeScore - 18)} max={100} color={PINK} text={`${Math.max(5, judgeScore - 18)}/100`} />
            <Bar label="Human rating (sample)" v={74} max={100} color={GREEN} text="74/100" />
          </>}
        </div>
        <Readout items={[
          ["claims supported", checked ? "3 / 4 (75% grounded)" : "not checked yet"],
          ["evaluation mode", mode === "bench" ? "fixed benchmarks" : "LLM-as-judge"],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary pressed={checked} onClick={() => setChecked(!checked)}>
          {checked ? "Hide groundedness check" : "Run groundedness check"}
        </Btn>
        <Btn pressed={mode === "bench"} primary={mode === "bench"} onClick={() => setMode("bench")}>Benchmarks</Btn>
        <Btn pressed={mode === "judge"} primary={mode === "judge"} onClick={() => setMode("judge")}>LLM-as-judge</Btn>
      </div>
      {mode === "judge" && (
        <div className="mt-2"><Slider label="Judge strictness" value={strict} min={0} max={100} step={5} onChange={setStrict} format={(v) => `${v}%`} /></div>
      )}
      <p className="text-sm text-[var(--dim)] mt-2">Fluent ≠ true: one invented claim hides inside three correct ones. Benchmarks are reproducible but saturate and leak into training data; LLM judges scale to open-ended answers but carry biases (verbosity, self-preference, position) — slide strictness and watch the same answer's score swing. Production eval combines both, plus groundedness checks against sources.</p>
    </div>
  );
}

export const VIZ6: Record<string, () => React.ReactElement> = {
  "ml-vector-matrix-basics": VectorViz,
  "ml-probability-basics": DistributionViz,
  "ml-hypothesis-testing": HypothesisViz,
  "ml-feature-selection-filter-methods": FeatureSelectionViz,
  "ml-recommender-systems": RecommenderViz,
  "ai-gan-generative-adversarial-network": GanViz,
  "ai-vision-transformer-vit-image-patches": VitViz,
  "ai-speech-recognition-asr-whisper": SpeechViz,
  "ai-instruction-tuning-sft": SftViz,
  "ai-llm-evaluation-benchmarks": EvalViz,
};
