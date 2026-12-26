"use client";

// Batch 11 interactive visualizations. Simulations compute real values
// (exact GP posterior via matrix inverse, Viterbi trellis, LDA mixtures,
// bandit regret race, genetic algorithm generations, FlashAttention IO
// accounting, PagedAttention block allocation, ZeRO memory sharding,
// GPU roofline/tiling, data-curation funnel).
import { useMemo, useState } from "react";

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

/* ---------- 1. Gaussian Processes ---------- */
function invert(m: number[][]): number[][] {
  const n = m.length;
  const a = m.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(a[r]?.[col] ?? 0) > Math.abs(a[piv]?.[col] ?? 0)) piv = r;
    const tmp = a[col]; a[col] = a[piv] ?? []; a[piv] = tmp ?? [];
    const d = a[col]?.[col] ?? 1;
    a[col] = (a[col] ?? []).map((v) => v / d);
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = a[r]?.[col] ?? 0;
      if (f !== 0) a[r] = (a[r] ?? []).map((v, j) => v - f * (a[col]?.[j] ?? 0));
    }
  }
  return a.map((row) => row.slice(n));
}
const GP_TRUE = (x: number) => Math.sin(1.6 * x) + 0.35 * Math.cos(3.1 * x);
export function GpViz() {
  const [pts, setPts] = useState<{ x: number; y: number }[]>([
    { x: -3.4, y: GP_TRUE(-3.4) }, { x: -1.2, y: GP_TRUE(-1.2) }, { x: 0.6, y: GP_TRUE(0.6) }, { x: 2.8, y: GP_TRUE(2.8) },
  ]);
  const [ell, setEll] = useState(1.0);
  const [noise, setNoise] = useState(0.08);
  const [qx, setQx] = useState(1.7);
  const k = (a: number, b: number) => Math.exp(-((a - b) ** 2) / (2 * ell * ell));
  const { curve, qMean, qSd } = useMemo(() => {
    const n = pts.length;
    const K = pts.map((p) => pts.map((q) => k(p.x, q.x) + (p === q ? noise * noise : 0)));
    const Kinv = n > 0 ? invert(K) : [];
    const alpha = pts.map((_, i) => pts.reduce((s, p, j) => s + (Kinv[i]?.[j] ?? 0) * p.y, 0));
    const pred = (x: number) => {
      const ks = pts.map((p) => k(x, p.x));
      const mean = ks.reduce((s, v, i) => s + v * (alpha[i] ?? 0), 0);
      const varr = Math.max(0, 1 - ks.reduce((s, v, i) => s + v * ks.reduce((s2, w, j) => s2 + (Kinv[i]?.[j] ?? 0) * w, 0), 0));
      return { mean, sd: Math.sqrt(varr) };
    };
    const curve = Array.from({ length: 81 }, (_, i) => {
      const x = -5 + (i / 80) * 10;
      const { mean, sd } = n > 0 ? pred(x) : { mean: 0, sd: 1 };
      return { x, mean, sd };
    });
    const q = n > 0 ? pred(qx) : { mean: 0, sd: 1 };
    return { curve, qMean: q.mean, qSd: q.sd };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pts, ell, noise, qx]);
  const W = 640, H = 300, px = (x: number) => ((x + 5) / 10) * W, py = (y: number) => H / 2 - y * 62;
  const band = curve.map((c) => `${px(c.x)},${py(c.mean + 2 * c.sd)}`).join(" ") + " " +
    [...curve].reverse().map((c) => `${px(c.x)},${py(c.mean - 2 * c.sd)}`).join(" ");
  const meanLine = curve.map((c) => `${px(c.x)},${py(c.mean)}`).join(" ");
  const trueLine = Array.from({ length: 81 }, (_, i) => { const x = -5 + (i / 80) * 10; return `${px(x)},${py(GP_TRUE(x))}`; }).join(" ");
  return (
    <div>
      <Stage label="Gaussian process posterior mean and uncertainty band conditioned on observed points">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden="true">
          {[0.25, 0.5, 0.75].map((f) => <line key={f} x1={0} x2={W} y1={H * f} y2={H * f} stroke={GRID} />)}
          <polygon points={band} fill="rgba(45,212,191,0.22)" />
          <polyline points={trueLine} fill="none" stroke={DIMT} strokeWidth={1.5} strokeDasharray="4 5" />
          <polyline points={meanLine} fill="none" stroke={TEAL} strokeWidth={3} />
          <line x1={px(qx)} x2={px(qx)} y1={10} y2={H - 10} stroke={YELLOW} strokeDasharray="3 4" />
          <circle cx={px(qx)} cy={py(qMean)} r={6} fill={YELLOW} />
          {pts.map((p, i) => <circle key={i} cx={px(p.x)} cy={py(p.y)} r={6} fill={PINK} stroke="#101826" strokeWidth={2} />)}
          <text x={10} y={20} fill={DIMT} fontSize={13} fontFamily="monospace">pink = observed · teal = posterior mean · band = ±2σ · dashed = hidden truth</text>
        </svg>
        <Readout items={[
          ["observations", String(pts.length)],
          [`prediction at x=${qx.toFixed(1)}`, `${qMean.toFixed(2)} ± ${(2 * qSd).toFixed(2)} (95%)`],
          ["σ there", qSd.toFixed(3)],
          ["length-scale ℓ", ell.toFixed(2)],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Kernel length-scale ℓ" value={ell} min={0.25} max={2.5} step={0.05} onChange={setEll} format={(v) => v.toFixed(2)} />
        <Slider label="Observation noise σₙ" value={noise} min={0.01} max={0.5} step={0.01} onChange={setNoise} format={(v) => v.toFixed(2)} />
        <Slider label="Query point x" value={qx} min={-5} max={5} step={0.1} onChange={setQx} format={(v) => v.toFixed(1)} />
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn primary disabled={pts.length >= 10} onClick={() => setPts((p) => [...p, { x: qx, y: GP_TRUE(qx) }])}>Observe truth at x = {qx.toFixed(1)}</Btn>
        <Btn disabled={pts.length === 0} onClick={() => setPts((p) => p.slice(0, -1))}>Remove last point</Btn>
        <Btn onClick={() => setPts([])}>Clear all (see the prior)</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Move the query into a gap between pink points — σ balloons. Observe there and the band collapses around the new point: that is conditioning. Small ℓ = wiggly functions, fast uncertainty regrowth; large ℓ = stiff, smooth extrapolation.</p>
    </div>
  );
}

/* ---------- 2. Hidden Markov Models / Viterbi ---------- */
const HMM_STATES = ["Sunny", "Rainy"];
const HMM_INIT = [0.6, 0.4];
const HMM_TRANS = [[0.7, 0.3], [0.4, 0.6]]; // from -> to
const HMM_EMIT: Record<string, number[]> = { "☂️ umbrella": [0.1, 0.8], "🕶️ no umbrella": [0.9, 0.2] };
const HMM_SEQS: Record<string, string[]> = {
  "Umbrella streak": ["☂️ umbrella", "☂️ umbrella", "🕶️ no umbrella", "☂️ umbrella", "☂️ umbrella"],
  "Mostly dry": ["🕶️ no umbrella", "🕶️ no umbrella", "☂️ umbrella", "🕶️ no umbrella", "🕶️ no umbrella"],
  "One surprise": ["🕶️ no umbrella", "🕶️ no umbrella", "🕶️ no umbrella", "☂️ umbrella", "🕶️ no umbrella"],
};
export function HmmViz() {
  const [seqName, setSeqName] = useState("Umbrella streak");
  const [step, setStep] = useState(0);
  const obs = HMM_SEQS[seqName] ?? [];
  const { delta, back, path, prob } = useMemo(() => {
    const T = obs.length;
    const delta: number[][] = []; const back: number[][] = [];
    for (let t = 0; t < T; t++) {
      const emit = HMM_EMIT[obs[t] ?? ""] ?? [1, 1];
      if (t === 0) {
        delta.push(HMM_INIT.map((p, s) => p * (emit[s] ?? 0)));
        back.push([-1, -1]);
      } else {
        const prev = delta[t - 1] ?? [0, 0];
        const row: number[] = []; const brow: number[] = [];
        for (let s = 0; s < 2; s++) {
          const cand = [0, 1].map((p) => (prev[p] ?? 0) * (HMM_TRANS[p]?.[s] ?? 0));
          const best = (cand[0] ?? 0) >= (cand[1] ?? 0) ? 0 : 1;
          row.push((cand[best] ?? 0) * (emit[s] ?? 0));
          brow.push(best);
        }
        delta.push(row); back.push(brow);
      }
    }
    const last = delta[T - 1] ?? [0, 0];
    let cur = (last[0] ?? 0) >= (last[1] ?? 0) ? 0 : 1;
    const prob = last[cur] ?? 0;
    const path: number[] = new Array(T).fill(0);
    for (let t = T - 1; t >= 0; t--) { path[t] = cur; cur = back[t]?.[cur] ?? 0; }
    return { delta, back, path, prob };
  }, [obs]);
  const done = step >= obs.length;
  return (
    <div>
      <Stage label="Viterbi trellis decoding hidden weather from umbrella observations">
        <div className="grid gap-2" style={{ gridTemplateColumns: `repeat(${obs.length}, minmax(0,1fr))` }}>
          {obs.map((o, t) => (
            <div key={t} className="text-center">
              <div className="font-mono2 text-xs" style={{ color: DIMT }}>day {t + 1}</div>
              <div className="text-sm font-medium my-1">{o}</div>
              {[0, 1].map((s) => {
                const revealed = t < step;
                const onPath = done && path[t] === s;
                return (
                  <div key={s} className="rounded-xl px-2 py-2 mb-2 border viz-move"
                    style={{
                      borderColor: onPath ? YELLOW : GRID,
                      background: onPath ? "rgba(242,193,78,0.18)" : s === 0 ? "rgba(242,193,78,0.07)" : "rgba(125,211,252,0.10)",
                      opacity: revealed ? 1 : 0.35,
                    }}>
                    <div className="font-medium text-sm">{s === 0 ? "☀️ Sunny" : "🌧️ Rainy"}</div>
                    <div className="font-mono2 text-xs" style={{ color: DIMT }}>
                      {revealed ? `δ ${(delta[t]?.[s] ?? 0).toFixed(4)}` : "δ ?"}
                    </div>
                    {revealed && t > 0 && <div className="font-mono2 text-[11px]" style={{ color: DIMT }}>← best from {HMM_STATES[back[t]?.[s] ?? 0]}</div>}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
        <Readout items={done
          ? [["most likely weather", path.map((s) => HMM_STATES[s]).join(" → ")], ["path probability", prob.toFixed(4)]]
          : [["revealed days", `${step} / ${obs.length}`], ["δ(s,t)", "best path prob. ending in state s at day t"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        {Object.keys(HMM_SEQS).map((name) => (
          <Btn key={name} pressed={seqName === name} onClick={() => { setSeqName(name); setStep(0); }}>{name}</Btn>
        ))}
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn primary disabled={done} onClick={() => setStep((s) => Math.min(obs.length, s + 1))}>{step === 0 ? "Start Viterbi →" : "Next day →"}</Btn>
        <Btn disabled={done} onClick={() => setStep(obs.length)}>Decode all (backtrack)</Btn>
        <Btn onClick={() => setStep(0)}>Reset</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">You never see the weather — only umbrellas. Transitions: Sunny→Sunny 0.7, Rainy→Rainy 0.6. Emissions: P(umbrella|Sunny)=0.1, P(umbrella|Rainy)=0.8. Viterbi keeps, per state per day, only the best path into it — the rest can never win later. That pruning is dynamic programming.</p>
    </div>
  );
}

/* ---------- 3. Topic Modeling (LDA) ---------- */
const LDA_TOPICS: { name: string; color: string; words: [string, number][] }[] = [
  { name: "Sports", color: TEAL, words: [["goal", 0.30], ["match", 0.25], ["team", 0.20], ["player", 0.15], ["league", 0.10]] },
  { name: "Tech", color: INDIGO, words: [["model", 0.30], ["data", 0.25], ["chip", 0.20], ["software", 0.15], ["startup", 0.10]] },
  { name: "Cooking", color: ORANGE, words: [["recipe", 0.30], ["oven", 0.25], ["spice", 0.20], ["sauce", 0.15], ["bake", 0.10]] },
];
export function LdaViz() {
  const [w0, setW0] = useState(0.6);
  const [w1, setW1] = useState(0.3);
  const w2 = Math.max(0, 1 - w0 - w1);
  const theta = [w0, w1, w2];
  const wordProb = LDA_TOPICS.flatMap((t, k) => t.words.map(([word, p]) => ({ word, p: p * (theta[k] ?? 0), color: t.color, topic: t.name })))
    .sort((a, b) => b.p - a.p);
  const sampleDoc = useMemo(() => {
    const rng = mulberry(7);
    const out: { word: string; color: string }[] = [];
    for (let i = 0; i < 18; i++) {
      const r = rng();
      const k = r < w0 ? 0 : r < w0 + w1 ? 1 : 2;
      const topic = LDA_TOPICS[k] ?? LDA_TOPICS[0];
      const r2 = rng(); let acc = 0; let chosen = topic?.words[0];
      for (const wd of topic?.words ?? []) { acc += wd[1]; if (r2 <= acc) { chosen = wd; break; } }
      out.push({ word: chosen?.[0] ?? "?", color: topic?.color ?? TEAL });
    }
    return out;
  }, [w0, w1]);
  return (
    <div>
      <Stage label="LDA document as a mixture of topics, each topic a distribution over words">
        <div className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>θ — this document's topic mixture (a point on the simplex, θ₁+θ₂+θ₃ = 1)</div>
        <div className="flex h-9 rounded-full overflow-hidden mb-4">
          {LDA_TOPICS.map((t, k) => (
            <div key={t.name} className="viz-move flex items-center justify-center font-mono2 text-xs font-semibold text-[#101826]"
              style={{ width: `${(theta[k] ?? 0) * 100}%`, background: t.color, minWidth: (theta[k] ?? 0) > 0.04 ? undefined : 0 }}>
              {(theta[k] ?? 0) > 0.09 ? `${t.name} ${Math.round((theta[k] ?? 0) * 100)}%` : ""}
            </div>
          ))}
        </div>
        <div className="font-mono2 text-xs mb-1" style={{ color: DIMT }}>P(word | document) = Σₖ θₖ · φₖ,word — top words this mixture generates</div>
        <div className="space-y-1.5">
          {wordProb.slice(0, 8).map((w) => (
            <Bar key={w.word} label={`${w.word} (${w.topic})`} v={w.p} max={0.3} color={w.color} text={`${(w.p * 100).toFixed(1)}%`} />
          ))}
        </div>
        <div className="font-mono2 text-xs mt-4 mb-1" style={{ color: DIMT }}>a document sampled from this θ (each word: pick topic ~ θ, then word ~ φ)</div>
        <div className="flex flex-wrap gap-1.5">
          {sampleDoc.map((w, i) => (
            <span key={i} className="font-mono2 text-sm px-2 py-1 rounded-md" style={{ border: `1px solid ${w.color}`, color: w.color }}>{w.word}</span>
          ))}
        </div>
        <Readout items={[["θ", theta.map((v) => v.toFixed(2)).join(" / ")], ["dominant topic", LDA_TOPICS[theta.indexOf(Math.max(...theta))]?.name ?? "—"]]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="θ Sports" value={w0} min={0} max={1} step={0.05} onChange={(v) => { setW0(v); if (v + w1 > 1) setW1(1 - v); }} format={(v) => v.toFixed(2)} />
        <Slider label="θ Tech" value={w1} min={0} max={1} step={0.05} onChange={(v) => { setW1(v); if (v + w0 > 1) setW0(1 - v); }} format={(v) => v.toFixed(2)} />
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn onClick={() => { setW0(0.9); setW1(0.05); }}>Match report</Btn>
        <Btn onClick={() => { setW0(0.1); setW1(0.85); }}>AI startup news</Btn>
        <Btn onClick={() => { setW0(0.34); setW1(0.33); }}>Mixed magazine</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">LDA learns both θ per document and φ per topic from word co-occurrence alone — no labels. Words that keep appearing together (goal, match, team) get claimed by one topic. Inference (Gibbs sampling / variational Bayes) reverses the generative story above.</p>
    </div>
  );
}

/* ---------- 4. Multi-Armed Bandits ---------- */
const BANDIT_ARMS = [0.25, 0.45, 0.62, 0.55, 0.35];
export function BanditViz() {
  const [eps, setEps] = useState(0.1);
  const [runs, setRuns] = useState(1);
  const T = 600;
  const result = useMemo(() => {
    const best = Math.max(...BANDIT_ARMS);
    const simulate = (strategy: "eps" | "ucb" | "ts", seed: number) => {
      const rng = mulberry(seed);
      const counts = BANDIT_ARMS.map(() => 0);
      const wins = BANDIT_ARMS.map(() => 0);
      let regret = 0;
      const curve: number[] = [];
      const gaussSample = () => (rng() + rng() + rng() + rng() - 2) * 1.2;
      for (let t = 1; t <= T; t++) {
        let arm = 0;
        if (strategy === "eps") {
          if (t <= BANDIT_ARMS.length) arm = t - 1;
          else if (rng() < eps) arm = Math.floor(rng() * BANDIT_ARMS.length);
          else { const means = counts.map((c, i) => (wins[i] ?? 0) / Math.max(1, c)); arm = means.indexOf(Math.max(...means)); }
        } else if (strategy === "ucb") {
          if (t <= BANDIT_ARMS.length) arm = t - 1;
          else {
            const scores = counts.map((c, i) => (wins[i] ?? 0) / c + Math.sqrt((2 * Math.log(t)) / c));
            arm = scores.indexOf(Math.max(...scores));
          }
        } else {
          // Thompson: normal approx to Beta posterior
          const samples = counts.map((c, i) => {
            const a = (wins[i] ?? 0) + 1, b = c - (wins[i] ?? 0) + 1;
            const mu = a / (a + b);
            const sd = Math.sqrt((a * b) / ((a + b) ** 2 * (a + b + 1)));
            return mu + sd * gaussSample();
          });
          arm = samples.indexOf(Math.max(...samples));
        }
        const reward = rng() < (BANDIT_ARMS[arm] ?? 0) ? 1 : 0;
        counts[arm] = (counts[arm] ?? 0) + 1;
        wins[arm] = (wins[arm] ?? 0) + reward;
        regret += best - (BANDIT_ARMS[arm] ?? 0);
        if (t % 10 === 0) curve.push(regret);
      }
      return { curve, regret, counts, wins };
    };
    return {
      eps: simulate("eps", 1000 + runs * 17),
      ucb: simulate("ucb", 2000 + runs * 17),
      ts: simulate("ts", 3000 + runs * 17),
    };
  }, [eps, runs]);
  const W = 640, H = 260;
  const maxR = Math.max(result.eps.regret, result.ucb.regret, result.ts.regret, 10) * 1.15;
  const line = (curve: number[]) => curve.map((v, i) => `${((i + 1) / curve.length) * W},${H - (v / maxR) * (H - 24)}`).join(" ");
  const series: [string, string, typeof result.eps][] = [
    [`ε-greedy (ε=${eps.toFixed(2)})`, ORANGE, result.eps],
    ["UCB", TEAL, result.ucb],
    ["Thompson sampling", INDIGO, result.ts],
  ];
  return (
    <div>
      <Stage label="Bandit strategy race: cumulative regret over 600 pulls">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden="true">
          {[0.25, 0.5, 0.75].map((f) => <line key={f} x1={0} x2={W} y1={H * f} y2={H * f} stroke={GRID} />)}
          {series.map(([name, color, r]) => <polyline key={name} points={line(r.curve)} fill="none" stroke={color} strokeWidth={2.5} />)}
          <text x={10} y={18} fill={DIMT} fontSize={13} fontFamily="monospace">cumulative regret over {T} pulls (lower = better) · arm payouts hidden: {BANDIT_ARMS.join(", ")}</text>
        </svg>
        <div className="space-y-1.5 mt-2">
          {series.map(([name, color, r]) => (
            <Bar key={name} label={name} v={r.regret} max={maxR} color={color} text={`regret ${r.regret.toFixed(1)}`} />
          ))}
        </div>
        <Readout items={[
          ["best arm", `#${BANDIT_ARMS.indexOf(Math.max(...BANDIT_ARMS)) + 1} (p=0.62)`],
          ["UCB pulls on best", `${result.ucb.counts[2] ?? 0}/${T}`],
          ["Thompson pulls on best", `${result.ts.counts[2] ?? 0}/${T}`],
          ["ε-greedy pulls on best", `${result.eps.counts[2] ?? 0}/${T}`],
        ]} />
      </Stage>
      <div className="mt-3">
        <Slider label="ε (exploration rate)" value={eps} min={0} max={0.5} step={0.01} onChange={setEps} format={(v) => v.toFixed(2)} />
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn primary onClick={() => setRuns((r) => r + 1)}>Re-run race (new randomness)</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Regret = reward lost vs always pulling the best arm. ε-greedy keeps wasting ε of pulls forever (regret grows linearly); UCB explores by optimism (bonus √(2 ln t / n)); Thompson samples from the posterior — exploration automatically shrinks as certainty grows. Try ε=0: it can lock onto a mediocre arm early and never recover.</p>
    </div>
  );
}

/* ---------- 5. Genetic Algorithms ---------- */
const GA_F = (x: number) => Math.sin(2.2 * x) + 0.6 * Math.sin(5.1 * x + 1) + x / 6;
const GA_BITS = 14;
function gaDecode(bits: number[]): number {
  const v = bits.reduce((s, b, i) => s + b * 2 ** (GA_BITS - 1 - i), 0);
  return (v / (2 ** GA_BITS - 1)) * 10;
}
export function GaViz() {
  const [mut, setMut] = useState(0.02);
  const [gen, setGen] = useState(0);
  const [seed, setSeed] = useState(1);
  const { pop, history } = useMemo(() => {
    const rng = mulberry(seed * 7919);
    const N = 28;
    let pop: number[][] = Array.from({ length: N }, () => Array.from({ length: GA_BITS }, () => (rng() < 0.5 ? 1 : 0)));
    const fitness = (b: number[]) => GA_F(gaDecode(b)) + 2; // shift positive
    const history: number[] = [];
    for (let g = 0; g <= gen; g++) {
      const fits = pop.map(fitness);
      history.push(Math.max(...fits) - 2);
      if (g === gen) break;
      const sorted = [...pop].sort((a, b) => fitness(b) - fitness(a));
      const next: number[][] = [sorted[0] ?? [], sorted[1] ?? []]; // elitism
      const tournament = () => {
        let best = pop[Math.floor(rng() * N)] ?? [];
        for (let i = 0; i < 2; i++) {
          const cand = pop[Math.floor(rng() * N)] ?? [];
          if (fitness(cand) > fitness(best)) best = cand;
        }
        return best;
      };
      while (next.length < N) {
        const p1 = tournament(); const p2 = tournament();
        const cut = 1 + Math.floor(rng() * (GA_BITS - 2));
        const child = [...p1.slice(0, cut), ...p2.slice(cut)].map((b) => (rng() < mut ? 1 - b : b));
        next.push(child);
      }
      pop = next;
    }
    return { pop, history };
  }, [gen, mut, seed]);
  const W = 640, H = 280;
  const px = (x: number) => (x / 10) * W;
  const py = (y: number) => H - ((y + 1.8) / 4.4) * H;
  const curve = Array.from({ length: 121 }, (_, i) => { const x = (i / 120) * 10; return `${px(x)},${py(GA_F(x))}`; }).join(" ");
  const bestX = pop.reduce((bx, b) => (GA_F(gaDecode(b)) > GA_F(bx) ? gaDecode(b) : bx), 0);
  return (
    <div>
      <Stage label="Genetic algorithm population evolving on a multimodal fitness landscape">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden="true">
          <polyline points={curve} fill="none" stroke={DIMT} strokeWidth={2} />
          {pop.map((b, i) => {
            const x = gaDecode(b);
            return <circle key={i} cx={px(x)} cy={py(GA_F(x))} r={5} fill={Math.abs(x - bestX) < 1e-9 ? YELLOW : TEAL} fillOpacity={0.85} />;
          })}
          <text x={10} y={18} fill={DIMT} fontSize={13} fontFamily="monospace">fitness f(x) — many local peaks, one global · dots = population of 28 genomes</text>
        </svg>
        <Readout items={[
          ["generation", String(gen)],
          ["best fitness", (history[history.length - 1] ?? 0).toFixed(3)],
          ["best x", bestX.toFixed(3)],
          ["population spread σ(x)", (() => { const xs = pop.map(gaDecode); const m = xs.reduce((a, b) => a + b, 0) / xs.length; return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length).toFixed(2); })()],
        ]} />
      </Stage>
      <div className="mt-3">
        <Slider label="Mutation rate per bit" value={mut} min={0} max={0.2} step={0.005} onChange={(v) => { setMut(v); }} format={(v) => v.toFixed(3)} />
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn primary disabled={gen >= 60} onClick={() => setGen((g) => Math.min(60, g + 1))}>Next generation →</Btn>
        <Btn disabled={gen >= 60} onClick={() => setGen((g) => Math.min(60, g + 10))}>+10 generations</Btn>
        <Btn onClick={() => { setGen(0); setSeed((s) => s + 1); }}>New random population</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Each genome is 14 bits encoding x ∈ [0,10]. Tournament selection picks parents, single-point crossover splices them, mutation flips bits, top-2 survive untouched (elitism). No gradients anywhere — only fitness. Crank mutation to 0.2 and evolution dissolves into random search; set it to 0 and the population can converge prematurely on a local peak.</p>
    </div>
  );
}

/* ---------- 6. FlashAttention ---------- */
export function FlashViz() {
  const [logN, setLogN] = useState(13); // N = 8192
  const [tile, setTile] = useState(128);
  const N = 2 ** logN;
  const d = 64; const bytes = 2; // fp16
  // Naive: write S (N x N), read S, write P, read P for PV -> ~4 N^2 element moves + QKV/O
  const naiveGB = (4 * N * N + 4 * N * d) * bytes / 1e9;
  // Flash: read Q,K,V once-ish, write O: ~4 N d (plus recomputation reads of K,V per Q block: (N/tile)*2*N*d)
  const flashGB = (2 * N * d + (N / tile) * 2 * N * d + 2 * N * d) * bytes / 1e9;
  const sMatrixGB = (N * N * bytes) / 1e9;
  const blocks = Math.ceil(N / tile);
  return (
    <div>
      <Stage label="FlashAttention tiling versus naive attention memory traffic">
        <div className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          attention score matrix S = QKᵀ is {N.toLocaleString()} × {N.toLocaleString()} — naive attention writes it to HBM; FlashAttention never materializes it
        </div>
        <div className="grid grid-cols-8 gap-1 max-w-[420px] mb-4" aria-hidden="true">
          {Array.from({ length: 64 }, (_, i) => {
            const r = Math.floor(i / 8), c = i % 8;
            const causal = c <= r;
            return (
              <div key={i} className="aspect-square rounded-sm viz-move"
                style={{ background: !causal ? "rgba(255,255,255,0.05)" : (r + c) % 3 === 0 ? INDIGO : "rgba(167,155,255,0.35)" }} />
            );
          })}
        </div>
        <div className="space-y-2">
          <Bar label="Naive HBM traffic" v={Math.log10(naiveGB * 1000 + 1)} max={Math.log10(naiveGB * 1000 + 1)} color={RED} text={`${naiveGB.toFixed(2)} GB`} />
          <Bar label="FlashAttention traffic" v={Math.log10(flashGB * 1000 + 1)} max={Math.log10(naiveGB * 1000 + 1)} color={TEAL} text={`${flashGB.toFixed(3)} GB`} />
          <Bar label="S matrix alone (fp16)" v={Math.log10(sMatrixGB * 1000 + 1)} max={Math.log10(naiveGB * 1000 + 1)} color={ORANGE} text={`${sMatrixGB.toFixed(2)} GB`} />
        </div>
        <Readout items={[
          ["sequence N", N.toLocaleString()],
          ["tile (block) size", `${tile} rows`],
          ["Q-blocks", blocks.toLocaleString()],
          ["traffic reduction", `${(naiveGB / flashGB).toFixed(1)}×`],
          ["exact same result?", "yes — online softmax"],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Sequence length N" value={logN} min={9} max={15} step={1} onChange={setLogN} format={(v) => (2 ** v).toLocaleString()} />
        <Slider label="SRAM tile rows" value={tile} min={16} max={256} step={16} onChange={setTile} format={(v) => String(v)} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">GPUs compute far faster than HBM feeds them, so attention is IO-bound, not FLOP-bound. FlashAttention loads a tile of Q and streams K/V tiles through fast on-chip SRAM, maintaining a running softmax (online softmax: rescale partial sums when a new max appears). Same FLOPs, same exact output, a fraction of the memory traffic — and O(N) memory instead of O(N²). Bars are log-scaled; traffic model counts S/P write+read for naive vs Q/K/V/O streaming for Flash.</p>
    </div>
  );
}

/* ---------- 7. PagedAttention & vLLM ---------- */
const PAGED_REQS = [
  { name: "Req A", tokens: 412 }, { name: "Req B", tokens: 96 }, { name: "Req C", tokens: 1020 },
  { name: "Req D", tokens: 230 }, { name: "Req E", tokens: 64 }, { name: "Req F", tokens: 780 },
];
export function PagedViz() {
  const [blockSize, setBlockSize] = useState(16);
  const [shared, setShared] = useState(true);
  const maxLen = 1024;
  const contiguousReserved = PAGED_REQS.length * maxLen;
  const contiguousUsed = PAGED_REQS.reduce((s, r) => s + r.tokens, 0);
  const pagedBlocks = PAGED_REQS.reduce((s, r) => s + Math.ceil(r.tokens / blockSize), 0);
  const pagedReserved = pagedBlocks * blockSize;
  const sharedSaved = shared ? 2 * Math.ceil(180 / blockSize) * blockSize : 0; // 3 requests, 1 physical copy: 2 copies saved // 3 reqs share 180-token system prompt
  return (
    <div>
      <Stage label="PagedAttention KV cache blocks versus contiguous preallocation">
        <div className="space-y-3">
          {PAGED_REQS.map((r) => {
            const nb = Math.ceil(r.tokens / blockSize);
            return (
              <div key={r.name} className="flex items-center gap-2">
                <span className="w-14 shrink-0 font-mono2 text-xs" style={{ color: DIMT }}>{r.name}</span>
                <div className="flex flex-wrap gap-[3px] flex-1">
                  {Array.from({ length: Math.min(nb, 40) }, (_, i) => (
                    <span key={i} className="inline-block w-3.5 h-3.5 rounded-[3px]"
                      style={{ background: shared && i < Math.ceil(180 / blockSize) && ["Req A", "Req C", "Req F"].includes(r.name) ? YELLOW : TEAL, opacity: i === nb - 1 ? 0.45 : 1 }} />
                  ))}
                  {nb > 40 && <span className="font-mono2 text-xs" style={{ color: DIMT }}>+{nb - 40} blocks</span>}
                </div>
                <span className="font-mono2 text-xs w-28 text-right">{r.tokens} tok · {nb} blk</span>
              </div>
        );
          })}
        </div>
        <div className="space-y-2 mt-4">
          <Bar label="Contiguous reserve (max-len)" v={contiguousReserved} max={contiguousReserved} color={RED} text={`${contiguousReserved.toLocaleString()} slots`} />
          <Bar label="Actually used tokens" v={contiguousUsed} max={contiguousReserved} color={ORANGE} text={`${contiguousUsed.toLocaleString()} (${Math.round((contiguousUsed / contiguousReserved) * 100)}%)`} />
          <Bar label={`Paged reserve (${blockSize}/block)`} v={pagedReserved - sharedSaved} max={contiguousReserved} color={TEAL} text={`${(pagedReserved - sharedSaved).toLocaleString()} slots`} />
        </div>
        <Readout items={[
          ["contiguous waste", `${Math.round((1 - contiguousUsed / contiguousReserved) * 100)}%`],
          ["paged internal waste", `${Math.round((1 - contiguousUsed / pagedReserved) * 100)}% (last block only)`],
          ["shared-prefix saving", shared ? `${sharedSaved} slots (yellow blocks)` : "off"],
          ["more requests fit", `≈${(contiguousReserved / Math.max(1, pagedReserved - sharedSaved)).toFixed(1)}×`],
        ]} />
      </Stage>
      <div className="mt-3">
        <Slider label="KV block size (tokens)" value={blockSize} min={4} max={64} step={4} onChange={setBlockSize} format={(v) => String(v)} />
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn pressed={shared} onClick={() => setShared((s) => !s)}>{shared ? "✓ Prefix sharing on" : "Prefix sharing off"}</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Old serving reserved max-length contiguous KV space per request — most of it empty. PagedAttention borrows virtual-memory paging: KV cache in fixed blocks, a per-request block table maps logical→physical blocks, blocks allocated on demand and shared copy-on-write (yellow = shared system-prompt prefix). vLLM reported 2–4× throughput from this plus continuous batching.</p>
    </div>
  );
}

/* ---------- 8. Distributed Training Parallelism / ZeRO ---------- */
export function DistributedViz() {
  const [params, setParams] = useState(70); // billions
  const [gpus, setGpus] = useState(64);
  const [stage, setStage] = useState(3); // 0=plain DP, 1,2,3 ZeRO
  // Adam mixed precision: fp16 params 2 + fp16 grads 2 + fp32 master 4 + m 4 + v 4 = 16 B/param
  const per = (bytesPerParam: number, shard: boolean) => (params * 1e9 * bytesPerParam) / (shard ? gpus : 1) / 1e9;
  const parts: [string, number, string][] = [
    ["Parameters (fp16)", per(2, stage >= 3), TEAL],
    ["Gradients (fp16)", per(2, stage >= 2), SKY],
    ["Optimizer: fp32 master + Adam m,v", per(12, stage >= 1), ORANGE],
  ];
  const total = parts.reduce((s, [, v]) => s + v, 0);
  const plainTotal = params * 16;
  const fits = total <= 80;
  return (
    <div>
      <Stage label="Per-GPU training memory under data parallelism and ZeRO stages">
        <div className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          Adam mixed-precision state = 16 bytes/param · {params}B model → {plainTotal.toLocaleString()} GB total state · H100 = 80 GB/GPU
        </div>
        <div className="flex h-10 rounded-full overflow-hidden mb-3" aria-hidden="true">
          {parts.map(([name, v, color]) => (
            <div key={name} className="viz-move" style={{ width: `${(v / Math.max(total, 80)) * 100}%`, background: color }} title={name} />
          ))}
          {total < 80 && <div style={{ width: `${((80 - total) / 80) * 100}%`, background: "rgba(255,255,255,0.08)" }} />}
        </div>
        <div className="space-y-2">
          {parts.map(([name, v, color]) => (
            <Bar key={name} label={name} v={v} max={Math.max(plainTotal, 80)} color={color} text={`${v.toFixed(1)} GB`} />
          ))}
          <Bar label="Total per GPU" v={total} max={Math.max(plainTotal, 80)} color={fits ? GREEN : RED} text={`${total.toFixed(1)} / 80 GB`} />
        </div>
        <Readout items={[
          ["strategy", stage === 0 ? "plain data parallel" : `ZeRO stage ${stage}`],
          ["GPUs", String(gpus)],
          ["fits on one H100?", fits ? "✓ yes (before activations)" : "✗ no — shard more / add TP+PP"],
          ["activations", "extra — gradient checkpointing trades compute for this"],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Model size (B params)" value={params} min={7} max={405} step={1} onChange={setParams} format={(v) => `${v}B`} />
        <Slider label="GPUs (data-parallel degree)" value={gpus} min={8} max={512} step={8} onChange={setGpus} format={(v) => String(v)} />
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        {[0, 1, 2, 3].map((s) => (
          <Btn key={s} pressed={stage === s} onClick={() => setStage(s)}>{s === 0 ? "Plain DP" : `ZeRO-${s}`}</Btn>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Plain data parallelism replicates all 16 B/param on every GPU — a 70B model needs 1,120 GB per GPU before activations. ZeRO shards state across DP ranks: stage 1 optimizer, stage 2 +gradients, stage 3 (FSDP) +parameters, gathering shards just-in-time per layer. Tensor parallelism splits layers across GPUs (needs fast NVLink), pipeline parallelism splits depth into stages (bubble overhead). Real runs combine all three: 3D parallelism.</p>
    </div>
  );
}

/* ---------- 9. GPU & CUDA Basics ---------- */
export function GpuViz() {
  const [logM, setLogM] = useState(12); // 4096
  const [op, setOp] = useState<"matmul" | "elementwise">("matmul");
  const M = 2 ** logM;
  const flops = op === "matmul" ? 2 * M ** 3 : M * M;
  const bytesMoved = op === "matmul" ? 3 * M * M * 2 : 3 * M * M * 2; // fp16 read A,B write C (ideal tiling)
  const intensity = flops / bytesMoved;
  const peakTflops = 989; // H100 fp16 tensor approx
  const bwTBs = 3.35; // H100 HBM
  const ridge = (peakTflops * 1e12) / (bwTBs * 1e12);
  const attainable = Math.min(peakTflops, intensity * bwTBs);
  const bound = intensity >= ridge ? "compute-bound" : "memory-bandwidth-bound";
  const tilesPerSide = Math.ceil(M / 128);
  return (
    <div>
      <Stage label="GPU roofline: arithmetic intensity decides compute versus bandwidth bound">
        <div className="grid grid-cols-8 gap-1 max-w-[360px] mb-4" aria-hidden="true">
          {Array.from({ length: 64 }, (_, i) => (
            <div key={i} className="aspect-square rounded-sm flex items-center justify-center font-mono2 text-[9px]"
              style={{ background: i % 9 === 0 ? YELLOW : "rgba(45,212,191,0.35)", color: "#101826" }}>
              {i % 9 === 0 ? "SM" : ""}
            </div>
          ))}
        </div>
        <div className="space-y-2">
          <Bar label="Arithmetic intensity" v={Math.log10(intensity + 1)} max={Math.log10(ridge * 4)} color={TEAL} text={`${intensity.toFixed(1)} FLOP/byte`} />
          <Bar label="Roofline ridge point" v={Math.log10(ridge + 1)} max={Math.log10(ridge * 4)} color={ORANGE} text={`${ridge.toFixed(0)} FLOP/byte`} />
          <Bar label="Attainable throughput" v={attainable} max={peakTflops} color={INDIGO} text={`${attainable.toFixed(0)} / ${peakTflops} TFLOPS`} />
        </div>
        <Readout items={[
          ["operation", op === "matmul" ? `${M.toLocaleString()}³ matmul` : `${M.toLocaleString()}² elementwise add`],
          ["verdict", bound],
          ["128×128 tiles (matmul)", op === "matmul" ? `${(tilesPerSide * tilesPerSide).toLocaleString()} blocks → SMs` : "—"],
          ["H100 reference", `${peakTflops} TFLOPS fp16 · ${bwTBs} TB/s HBM`],
        ]} />
      </Stage>
      <div className="mt-3">
        <Slider label="Matrix size M" value={logM} min={8} max={14} step={1} onChange={setLogM} format={(v) => (2 ** v).toLocaleString()} />
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn pressed={op === "matmul"} onClick={() => setOp("matmul")}>Matmul (attention / FFN)</Btn>
        <Btn pressed={op === "elementwise"} onClick={() => setOp("elementwise")}>Elementwise (norm / activation)</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">A GPU is ~100+ streaming multiprocessors (SMs), each running many thread blocks; threads in a warp (32) execute in lockstep; tensor cores do small matrix-multiply-accumulates per clock. Memory hierarchy: registers → shared memory/SRAM (fast, tiny) → L2 → HBM (huge, slow). Matmul reuses each loaded value M times (intensity grows with M) so it saturates compute; elementwise ops touch each byte once and starve on bandwidth — which is why kernel fusion and FlashAttention matter. Small matmuls are also bandwidth-bound: batching fixes that.</p>
    </div>
  );
}

/* ---------- 10. Training Data Curation ---------- */
export function CurationViz() {
  const [dedup, setDedup] = useState(0.7);
  const [quality, setQuality] = useState(0.6);
  const rawT = 15; // trillion tokens raw crawl
  const afterDedup = rawT * (1 - 0.55 * dedup);
  const afterQuality = afterDedup * (1 - 0.75 * quality);
  const afterDecontam = afterQuality * 0.985;
  // Illustrative quality score: rises with filtering, falls if data gets too scarce (repetition)
  const qScore = Math.min(97, 52 + 26 * dedup + 30 * quality - Math.max(0, (2.2 - afterDecontam)) * 9);
  const stages: [string, number, string][] = [
    ["Raw web crawl", rawT, DIMT],
    ["After dedup (MinHash/ exact)", afterDedup, SKY],
    ["After quality filter", afterQuality, TEAL],
    ["After decontamination", afterDecontam, GREEN],
  ];
  return (
    <div>
      <Stage label="Training data curation funnel: dedup, quality filtering, decontamination">
        <div className="space-y-2">
          {stages.map(([name, v, color]) => (
            <Bar key={name} label={name} v={v} max={rawT} color={color} text={`${v.toFixed(2)}T tokens`} />
          ))}
          <Bar label="Estimated data quality" v={qScore} max={100} color={YELLOW} text={`${qScore.toFixed(0)} / 100`} />
        </div>
        <Readout items={[
          ["kept", `${Math.round((afterDecontam / rawT) * 100)}% of raw crawl`],
          ["epochs over final set (1T-token run)", `${(1 / afterDecontam).toFixed(2)}×`],
          ["benchmark leakage removed", "n-gram overlap vs test sets"],
        ]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Dedup strictness" value={dedup} min={0} max={1} step={0.05} onChange={setDedup} format={(v) => v.toFixed(2)} />
        <Slider label="Quality filter strictness" value={quality} min={0} max={1} step={0.05} onChange={setQuality} format={(v) => v.toFixed(2)} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Illustrative funnel at web scale. Dedup (exact + MinHash near-dup) removes repeated boilerplate that wastes compute and causes memorization; quality classifiers (trained on curated-vs-crawl, e.g. fastText/LLM-scored) keep textbook-like text; decontamination strips benchmark test data so evals stay honest. Push both sliders to max: quality per token rises but the pool shrinks below one epoch — repetition then hurts. Data quality beats quantity, until scarcity bites.</p>
    </div>
  );
}

export const VIZ11: Record<string, () => React.ReactElement> = {
  "ml-gaussian-processes": GpViz,
  "ml-hidden-markov-models-hmm": HmmViz,
  "ml-topic-modeling-lda": LdaViz,
  "ml-multi-armed-bandits": BanditViz,
  "ml-genetic-algorithms": GaViz,
  "ai-flashattention": FlashViz,
  "ai-pagedattention-vllm": PagedViz,
  "ai-distributed-training-data-tensor-pipeline-parallel": DistributedViz,
  "ai-gpu-cuda-basics-for-ai": GpuViz,
  "ai-training-data-curation-deduplication": CurationViz,
};
