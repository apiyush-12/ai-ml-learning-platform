"use client";

// Batch 19 interactive visualizations. Real computation throughout:
// momentum/Nesterov ravine descent, LR schedules on noisy SGD, gradient
// clipping of spiking norms, inverted dropout Monte Carlo, Xavier/He
// variance propagation, sliding-window / linear / sparse (Longformer)
// attention masks and complexity, ring attention KV rotation, and
// encoder-decoder cross-attention alignment softmax.
import { useMemo, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";
const GREEN = "#34d399"; const SKY = "#7dd3fc"; const RED = "#f87171"; const ORANGE = "#fb923c";
const PALETTE = [TEAL, INDIGO, YELLOW, PINK, SKY, GREEN, ORANGE, "#e879f9"];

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
function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
function gauss(r: () => number) {
  const u = Math.max(1e-9, r()), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
const fmtSci = (v: number) => v >= 1000 || (v > 0 && v < 0.001) ? v.toExponential(1) : v.toFixed(v >= 100 ? 0 : 2);

/* ---------- 1. Momentum & Nesterov ---------- */
type Pt = [number, number];
function ravinePath(kind: "sgd" | "mom" | "nag", beta: number): Pt[] {
  const lr = 0.04, k = 18;
  let x = -4, y = 1, vx = 0, vy = 0;
  const path: Pt[] = [[x, y]];
  for (let t = 0; t < 80; t++) {
    if (kind === "sgd") { x -= lr * x; y -= lr * k * y; }
    else if (kind === "mom") { vx = beta * vx - lr * x; vy = beta * vy - lr * k * y; x += vx; y += vy; }
    else { vx = beta * vx - lr * (x + beta * vx); vy = beta * vy - lr * k * (y + beta * vy); x += vx; y += vy; }
    path.push([x, y]);
  }
  return path;
}
const ravineLoss = (p: Pt) => 0.5 * (p[0] * p[0] + 18 * p[1] * p[1]);
function MomentumViz() {
  const [beta, setBeta] = useState(0.9);
  const paths = useMemo(() => ({
    sgd: ravinePath("sgd", beta), mom: ravinePath("mom", beta), nag: ravinePath("nag", beta),
  }), [beta]);
  const stepsTo = (path: Pt[]) => { const i = path.findIndex((p) => ravineLoss(p) < 0.05); return i < 0 ? ">80" : String(i); };
  const W = 560, H = 300;
  const px = (x: number) => 40 + ((x + 4.6) / 7.2) * (W - 70);
  const py = (y: number) => H / 2 - y * 92;
  const line = (path: Pt[]) => path.filter((_, i) => i % 1 === 0).map(([x, y]) => `${px(clamp(x, -4.6, 2.6))},${py(clamp(y, -1.55, 1.55))}`).join(" ");
  return (
    <div>
      <Stage label={`Ravine descent paths at beta ${beta}: SGD needs ${stepsTo(paths.sgd)} steps, momentum ${stepsTo(paths.mom)}, Nesterov ${stepsTo(paths.nag)} to reach loss below 0.05`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[17, 8, 3.5, 1.2, 0.35].map((c) => (
            <ellipse key={c} cx={px(0)} cy={py(0)} rx={(Math.sqrt(2 * c) / 7.2) * (W - 70)} ry={Math.sqrt((2 * c) / 18) * 92}
              fill="none" stroke={GRID} strokeWidth={1.2} />
          ))}
          <circle cx={px(0)} cy={py(0)} r={5} fill={YELLOW} />
          <text x={px(0) + 10} y={py(0) - 8} fill={DIMT} fontSize={11}>minimum</text>
          <polyline points={line(paths.sgd)} fill="none" stroke={PINK} strokeWidth={2.5} strokeLinejoin="round" />
          <polyline points={line(paths.mom)} fill="none" stroke={SKY} strokeWidth={2.5} strokeLinejoin="round" />
          <polyline points={line(paths.nag)} fill="none" stroke={GREEN} strokeWidth={3} strokeLinejoin="round" />
          <circle cx={px(-4)} cy={py(1)} r={6} fill="#fff" stroke="#101826" strokeWidth={2} />
          <text x={px(-4)} y={py(1) - 12} fill={DIMT} fontSize={11} textAnchor="middle">start (−4, 1)</text>
          {([["SGD", PINK, paths.sgd], ["Momentum", SKY, paths.mom], ["Nesterov", GREEN, paths.nag]] as const).map(([name, color, path], i) => {
            const end = path[path.length - 1] ?? [0, 0];
            return <g key={name}><circle cx={px(clamp(end[0], -4.6, 2.6))} cy={py(clamp(end[1], -1.55, 1.55))} r={5} fill={color} />
              <text x={44 + i * 178} y={H - 8} fill={color} fontSize={12} fontFamily="monospace">{name}: {stepsTo(path)} steps</text></g>;
          })}
        </svg>
        <Readout items={[
          ["β", beta.toFixed(2)],
          ["SGD steps", stepsTo(paths.sgd)],
          ["momentum steps", stepsTo(paths.mom)],
          ["Nesterov steps", stepsTo(paths.nag)],
          ["loss @80 mom", fmtSci(ravineLoss(paths.mom[80] ?? [0, 0]))],
          ["loss @80 NAG", fmtSci(ravineLoss(paths.nag[80] ?? [0, 0]))],
        ]} />
      </Stage>
      <Slider label="Momentum β" value={beta} min={0} max={0.95} step={0.05} onChange={setBeta} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">Loss ½(x² + 18y²): a ravine 18× steeper across (y) than along (x), learning rate 0.04 for all three. Plain SGD (pink) crawls along the valley floor. Momentum (blue) builds velocity along x but oscillates across the walls. Nesterov (green) evaluates the gradient at the lookahead point θ + βv, so it brakes before overshooting — at β = 0.9 it reaches loss &lt; 0.05 in 9 steps vs 40 for momentum and 63 for SGD. Slide β to 0 and all three coincide; push β toward 0.95 and momentum&apos;s oscillation grows.</p>
    </div>
  );
}

/* ---------- 2. Learning rate schedules ---------- */
function lrAt(kind: "const" | "step" | "cos", t: number, warm: number): number {
  const T = 200, peak = 0.3, floor = 0.01;
  if (kind === "const") return peak;
  if (kind === "step") return peak * Math.pow(0.3, Math.floor(t / 70));
  if (t < warm) return peak * (t + 1) / Math.max(1, warm);
  const p = (t - warm) / Math.max(1, T - warm);
  return floor + 0.5 * (peak - floor) * (1 + Math.cos(Math.PI * p));
}
function trainSchedule(kind: "const" | "step" | "cos", warm: number): number[] {
  const r = rng(7);
  let w = 3; const losses: number[] = [];
  for (let t = 0; t < 200; t++) {
    const g = 2 * w + gauss(r) * 1.2;
    w -= lrAt(kind, t, warm) * g;
    losses.push(w * w);
  }
  return losses;
}
function ScheduleViz() {
  const [warm, setWarm] = useState(20);
  const runs = useMemo(() => ({
    const: trainSchedule("const", warm), step: trainSchedule("step", warm), cos: trainSchedule("cos", warm),
  }), [warm]);
  const tail = (a: number[]) => mean(a.slice(-20));
  const W = 560, H = 290;
  const px = (t: number) => 44 + (t / 199) * (W - 74);
  const pyLoss = (l: number) => 24 + (1 - clamp(Math.log10(l + 1e-4), -3, 1) / 4 - 0.25) * (H - 90);
  const pyLr = (lr: number) => 24 + (1 - lr / 0.34) * (H - 90);
  const lossLine = (a: number[]) => a.map((l, t) => `${px(t)},${pyLoss(l)}`).join(" ");
  const lrLine = (kind: "const" | "step" | "cos") => Array.from({ length: 200 }, (_, t) => `${px(t)},${pyLr(lrAt(kind, t, warm))}`).join(" ");
  return (
    <div>
      <Stage label={`Learning rate schedules with warmup ${warm} steps. Final average loss constant ${tail(runs.const).toFixed(3)}, step decay ${tail(runs.step).toFixed(3)}, warmup plus cosine ${tail(runs.cos).toFixed(3)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[-3, -2, -1, 0, 1].map((e) => (
            <g key={e}><line x1={44} x2={W - 30} y1={pyLoss(Math.pow(10, e))} y2={pyLoss(Math.pow(10, e))} stroke={GRID} />
              <text x={38} y={pyLoss(Math.pow(10, e)) + 4} fill={DIMT} fontSize={10} textAnchor="end">1e{e}</text></g>
          ))}
          <polyline points={lrLine("cos")} fill="none" stroke={YELLOW} strokeWidth={2} strokeDasharray="5 4" opacity={0.85} />
          <polyline points={lossLine(runs.const)} fill="none" stroke={PINK} strokeWidth={2} opacity={0.9} />
          <polyline points={lossLine(runs.step)} fill="none" stroke={SKY} strokeWidth={2} opacity={0.9} />
          <polyline points={lossLine(runs.cos)} fill="none" stroke={GREEN} strokeWidth={2.6} />
          <text x={52} y={22} fill={PINK} fontSize={12} fontFamily="monospace">constant 0.3 loss</text>
          <text x={52} y={40} fill={SKY} fontSize={12} fontFamily="monospace">step decay loss</text>
          <text x={52} y={58} fill={GREEN} fontSize={12} fontFamily="monospace">warmup+cosine loss</text>
          <text x={52} y={76} fill={YELLOW} fontSize={12} fontFamily="monospace">- - warmup+cosine LR</text>
          <text x={W - 30} y={H - 10} fill={DIMT} fontSize={11} textAnchor="end">step → 200</text>
          <text x={44} y={H - 10} fill={DIMT} fontSize={11}>log loss</text>
        </svg>
        <Readout items={[
          ["warmup", `${warm} steps`],
          ["cosine LR @0", lrAt("cos", 0, warm).toFixed(3)],
          ["cosine LR @100", lrAt("cos", 100, warm).toFixed(3)],
          ["cosine LR @199", lrAt("cos", 199, warm).toFixed(3)],
          ["final loss const", tail(runs.const).toFixed(3)],
          ["final loss step", tail(runs.step).toFixed(3)],
          ["final loss cosine", tail(runs.cos).toFixed(3)],
        ]} />
      </Stage>
      <Slider label="Warmup length" value={warm} min={0} max={80} step={5} onChange={setWarm} format={(v) => `${v} steps`} />
      <p className="text-sm text-[var(--dim)] mt-2">Same noisy quadratic (gradient 2w + noise σ=1.2, peak LR 0.3) trained three ways. Constant LR (pink) bounces around the minimum forever — its noise floor is set by the step size. Step decay (blue) drops LR ×0.3 every 70 steps. Warmup + cosine (green, LR dashed yellow) ramps up gently — protecting early training when gradients/statistics are unreliable — then anneals smoothly to 0.01, settling lowest. Lengthen warmup too far and peak-LR time is wasted; warmup 0 risks early instability in real nets (Adam second-moment estimates, large batches).</p>
    </div>
  );
}

/* ---------- 3. Gradient clipping ---------- */
const CLIP_NORMS: number[] = (() => {
  const r = rng(3); const out: number[] = [];
  for (let t = 0; t < 40; t++) {
    let base = Math.exp(gauss(r) * 0.45);
    if (t === 12) base *= 18; else if (t === 13) base *= 42; else if (t === 27) base *= 25;
    out.push(base);
  }
  return out;
})();
function ClipViz() {
  const [clip, setClip] = useState(1);
  const clipped = CLIP_NORMS.map((n) => Math.min(n, clip));
  const frac = CLIP_NORMS.filter((n) => n > clip).length / CLIP_NORMS.length;
  const maxNorm = Math.max(...CLIP_NORMS);
  const W = 560, H = 290;
  const bw = (W - 80) / 40;
  const py = (n: number) => 30 + (1 - clamp(Math.log10(n + 0.05), -0.6, 1.6) / 2.2 - 0.27) * (H - 100);
  return (
    <div>
      <Stage label={`Gradient norms over 40 steps, max ${maxNorm.toFixed(1)}. Clip threshold ${clip} clips ${(frac * 100).toFixed(0)} percent of steps, max update ${(0.1 * Math.max(...clipped)).toFixed(2)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[0.5, 1, 5, 10, 25].map((n) => (
            <g key={n}><line x1={44} x2={W - 30} y1={py(n)} y2={py(n)} stroke={GRID} />
              <text x={38} y={py(n) + 4} fill={DIMT} fontSize={10} textAnchor="end">{n}</text></g>
          ))}
          {CLIP_NORMS.map((n, t) => (
            <g key={t}>
              <rect x={46 + t * bw} y={py(n)} width={bw - 2} height={Math.max(2, py(0.2) - py(n))}
                fill={n > clip ? RED : TEAL} opacity={n > clip ? 0.45 : 0.9} rx={2} />
              {n > clip && <rect x={46 + t * bw} y={py(clip)} width={bw - 2} height={Math.max(2, py(0.2) - py(clip))} fill={YELLOW} rx={2} />}
            </g>
          ))}
          <line x1={44} x2={W - 30} y1={py(clip)} y2={py(clip)} stroke={YELLOW} strokeWidth={2.5} strokeDasharray="6 4" />
          <text x={W - 34} y={py(clip) - 8} fill={YELLOW} fontSize={12} fontFamily="monospace" textAnchor="end">clip c = {clip.toFixed(1)}</text>
          <text x={44} y={H - 12} fill={DIMT} fontSize={11}>training step → (log gradient norm; red = clipped away, yellow = kept)</text>
        </svg>
        <Readout items={[
          ["max norm", maxNorm.toFixed(1)],
          ["median norm", [...CLIP_NORMS].sort((a, b) => a - b)[20]?.toFixed(2) ?? ""],
          ["steps clipped", `${(frac * 100).toFixed(0)}%`],
          ["max update (η=0.1)", (0.1 * Math.max(...clipped)).toFixed(2)],
          ["unclipped max update", (0.1 * maxNorm).toFixed(2)],
          ["direction preserved", "cos = 1.00"],
        ]} />
      </Stage>
      <Slider label="Clip threshold c" value={clip} min={0.25} max={10} step={0.25} onChange={setClip} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">Gradient norms mostly hover near 1, then spike to {maxNorm.toFixed(0)}× median at steps 13–14 and 28 — the classic RNN/deep-net explosion when Jacobian products exceed 1. Global-norm clipping rescales the whole gradient vector by c/‖g‖ when ‖g‖ &gt; c: direction untouched (cosine = 1), magnitude capped. At c = 1 the worst update shrinks from {(0.1 * maxNorm).toFixed(1)} to 0.10. Too small a c (0.25) clips nearly every step and slows learning; too large and spikes pass through. Typical c = 1.0 for LLM/RNN training.</p>
    </div>
  );
}

/* ---------- 4. Dropout ---------- */
const DROP_ACTS: number[] = (() => {
  const r = rng(5);
  return Array.from({ length: 24 }, () => Math.max(0, 0.6 + gauss(r) * 0.8));
})();
function DropoutViz() {
  const [p, setP] = useState(0.5);
  const [seed, setSeed] = useState(11);
  const [test, setTest] = useState(false);
  const mask = useMemo(() => {
    const r = rng(seed);
    return DROP_ACTS.map(() => r() >= p);
  }, [p, seed]);
  const mc = useMemo(() => {
    const r = rng(99); const sums: number[] = [];
    for (let m = 0; m < 400; m++) {
      sums.push(DROP_ACTS.reduce((s, a) => s + (r() < p ? 0 : a / Math.max(0.01, 1 - p)), 0));
    }
    const mu = mean(sums);
    return { mu, sd: Math.sqrt(mean(sums.map((s) => (s - mu) ** 2))) };
  }, [p]);
  const testSum = DROP_ACTS.reduce((s, a) => s + a, 0);
  const trainSum = DROP_ACTS.reduce((s, a, i) => s + (mask[i] ? a / Math.max(0.01, 1 - p) : 0), 0);
  const active = test ? 24 : mask.filter(Boolean).length;
  return (
    <div>
      <Stage label={`Dropout p ${p}, ${test ? "test mode, all 24 units active" : `train mode, ${active} of 24 units active`}. Monte Carlo mean output sum ${mc.mu.toFixed(2)} versus test sum ${testSum.toFixed(2)}`}>
        <div className="grid grid-cols-6 sm:grid-cols-8 gap-2.5">
          {DROP_ACTS.map((a, i) => {
            const on = test || (mask[i] ?? false);
            const shown = test ? a : on ? a / Math.max(0.01, 1 - p) : 0;
            return (
              <div key={i} className="rounded-xl border p-2 text-center viz-move"
                style={{ borderColor: on ? TEAL : "rgba(255,255,255,0.15)", opacity: on ? 1 : 0.35, background: on ? `rgba(45,212,191,${0.08 + clamp(shown / 4, 0, 0.5)})` : "transparent" }}>
                <div className="font-mono2 text-sm" style={{ color: on ? "#fff" : DIMT }}>{on ? shown.toFixed(2) : "✕ 0"}</div>
                <div className="font-mono2 text-[10px]" style={{ color: DIMT }}>h{i + 1}</div>
              </div>
            );
          })}
        </div>
        <div className="mt-4 space-y-2">
          <Bar label="test output Σh" v={testSum} max={Math.max(testSum, mc.mu + mc.sd) * 1.15} color={SKY} text={testSum.toFixed(2)} />
          <Bar label="train mask Σh/(1−p)" v={test ? testSum : trainSum} max={Math.max(testSum, mc.mu + mc.sd) * 1.15} color={YELLOW} text={(test ? testSum : trainSum).toFixed(2)} />
          <Bar label="E[train] over 400 masks" v={mc.mu} max={Math.max(testSum, mc.mu + mc.sd) * 1.15} color={GREEN} text={`${mc.mu.toFixed(2)} ± ${mc.sd.toFixed(2)}`} />
        </div>
        <Readout items={[
          ["mode", test ? "TEST (no mask)" : "TRAIN (mask)"],
          ["p (drop)", p.toFixed(2)],
          ["active units", `${active}/24`],
          ["inverted scale", test ? "1.00" : (1 / Math.max(0.01, 1 - p)).toFixed(2)],
          ["E[train Σ] = test Σ", `${mc.mu.toFixed(2)} ≈ ${testSum.toFixed(2)}`],
          ["mask-to-mask σ", mc.sd.toFixed(2)],
        ]} />
      </Stage>
      <Slider label="Dropout probability p" value={p} min={0} max={0.9} step={0.05} onChange={setP} format={(v) => v.toFixed(2)} />
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn onClick={() => { setSeed((s) => s + 1); setTest(false); }} primary>↻ New random mask</Btn>
        <Btn onClick={() => setTest((t) => !t)} pressed={test}>{test ? "Switch to train mode" : "Switch to test mode"}</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Inverted dropout: during training each unit survives with probability 1−p and survivors scale by 1/(1−p), so the expected sum equals the test-time sum exactly — no test-time rescaling needed (verify: E[train Σ] ≈ test Σ at every p, while mask-to-mask σ grows with p). Each mask is a different thinned sub-network; training averages over 2²⁴ of them, an implicit ensemble that prevents co-adaptation. At test time the full network with unscaled weights approximates that ensemble average. p = 0.5 is classic for hidden layers; p ≈ 0.1–0.2 for transformers/inputs.</p>
    </div>
  );
}

/* ---------- 5. Weight initialization ---------- */
function initStds(scheme: "small" | "xavier" | "he" | "large", act: "tanh" | "relu", layers: number): { stds: number[]; dead: number } {
  const width = 128, samples = 192;
  const sd = scheme === "small" ? 0.01 : scheme === "xavier" ? Math.sqrt(1 / width) : scheme === "he" ? Math.sqrt(2 / width) : 0.3;
  const r = rng(42);
  let x: number[][] = Array.from({ length: samples }, () => Array.from({ length: width }, () => gauss(r)));
  const stds: number[] = [1];
  let dead = 0;
  for (let l = 0; l < layers; l++) {
    const Wm: number[][] = Array.from({ length: width }, () => Array.from({ length: width }, () => gauss(r) * sd));
    const y: number[][] = x.map((row) => {
      const out = new Array<number>(width).fill(0);
      for (let j = 0; j < width; j++) {
        let s = 0;
        for (let i2 = 0; i2 < width; i2++) s += (row[i2] ?? 0) * (Wm[i2]?.[j] ?? 0);
        out[j] = act === "tanh" ? Math.tanh(s) : Math.max(0, s);
      }
      return out;
    });
    x = y;
    const flat = x.flat();
    const mu = mean(flat);
    stds.push(Math.sqrt(mean(flat.map((v) => (v - mu) ** 2))));
    dead = flat.filter((v) => v === 0).length / flat.length;
  }
  return { stds, dead };
}
function InitViz() {
  const [scheme, setScheme] = useState<"small" | "xavier" | "he" | "large">("he");
  const [act, setAct] = useState<"tanh" | "relu">("relu");
  const [layers, setLayers] = useState(20);
  const res = useMemo(() => initStds(scheme, act, layers), [scheme, act, layers]);
  const finalStd = res.stds[res.stds.length - 1] ?? 0;
  const W = 560, H = 280;
  const px = (l: number) => 48 + (l / Math.max(1, layers)) * (W - 84);
  const py = (s: number) => 26 + (1 - (clamp(Math.log10(s + 1e-12), -6, 1.5) + 6) / 7.5) * (H - 84);
  const line = res.stds.map((s, l) => `${px(l)},${py(s)}`).join(" ");
  const schemes: ["small" | "xavier" | "he" | "large", string][] = [
    ["small", "σ=0.01"], ["xavier", "Xavier √(1/fan)"], ["he", "He √(2/fan)"], ["large", "σ=0.3"],
  ];
  return (
    <div>
      <Stage label={`Activation standard deviation through ${layers} layers, ${scheme} initialization with ${act}. Final std ${fmtSci(finalStd)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[-6, -4, -2, 0, 1].map((e) => (
            <g key={e}><line x1={48} x2={W - 36} y1={py(Math.pow(10, e))} y2={py(Math.pow(10, e))} stroke={e === 0 ? "rgba(242,193,78,0.55)" : GRID} strokeDasharray={e === 0 ? "6 4" : undefined} />
              <text x={42} y={py(Math.pow(10, e)) + 4} fill={DIMT} fontSize={10} textAnchor="end">1e{e}</text></g>
          ))}
          <text x={W - 40} y={py(1) - 8} fill={YELLOW} fontSize={11} fontFamily="monospace" textAnchor="end">healthy σ ≈ 1</text>
          <polyline points={line} fill="none" stroke={act === "relu" ? TEAL : INDIGO} strokeWidth={3} strokeLinejoin="round" />
          {res.stds.map((s, l) => <circle key={l} cx={px(l)} cy={py(s)} r={3.2} fill={act === "relu" ? TEAL : INDIGO} />)}
          <text x={48} y={H - 12} fill={DIMT} fontSize={11}>layer → {layers} (width 128, real forward pass, log σ)</text>
        </svg>
        <Readout items={[
          ["scheme", scheme],
          ["activation", act],
          ["σ layer 1", fmtSci(res.stds[1] ?? 0)],
          [`σ layer ${layers}`, fmtSci(finalStd)],
          ...(act === "relu" ? [["dead units", `${(res.dead * 100).toFixed(0)}%`] as [string, string]] : []),
          ["verdict", finalStd < 0.05 ? "vanishing signal" : finalStd > 3 ? "exploding / saturated" : "healthy signal"],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Initialization scheme">
        {schemes.map(([s, label]) => (
          <Btn key={s} onClick={() => setScheme(s)} primary={scheme === s} pressed={scheme === s}>{label}</Btn>
        ))}
        <Btn onClick={() => setAct(act === "relu" ? "tanh" : "relu")}>Activation: {act} ⇄</Btn>
      </div>
      <Slider label="Layers" value={layers} min={2} max={30} step={1} onChange={setLayers} format={(v) => `${v}`} />
      <p className="text-sm text-[var(--dim)] mt-2">Real forward pass: 192 samples through width-128 layers. Variance multiplies by fan_in·Var(W) each layer (×½ for ReLU, which zeroes half the signal). σ=0.01 shrinks σ by ~12× per layer — signal dead by layer 5. Xavier Var = 1/fan_in keeps tanh alive (σ₂₀ = 0.16) but halves ReLU variance per layer (σ₂₀ = 0.00057). He Var = 2/fan_in compensates ReLU&apos;s halving (σ₂₀ = 0.58, healthiest). σ=0.3 explodes/saturates tanh. Match the scheme to the activation: Xavier/Glorot for tanh/sigmoid, He/Kaiming for ReLU.</p>
    </div>
  );
}

/* ---------- shared attention mask grid ---------- */
function MaskGrid({ n, allowed, highlightRow, label }: {
  n: number; allowed: (i: number, j: number) => boolean; highlightRow?: number; label: string;
}) {
  const cell = Math.min(20, 440 / n);
  const size = cell * n;
  return (
    <svg viewBox={`0 0 ${size + 8} ${size + 8}`} className="w-full max-w-[460px] h-auto mx-auto" role="img" aria-label={label}>
      {Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (
        <rect key={`${i}-${j}`} x={4 + j * cell} y={4 + i * cell} width={cell - 1.5} height={cell - 1.5} rx={2}
          fill={allowed(i, j) ? (i === highlightRow ? YELLOW : TEAL) : "rgba(255,255,255,0.07)"}
          opacity={allowed(i, j) ? (i === highlightRow ? 1 : 0.75) : 1} />
      )))}
    </svg>
  );
}

/* ---------- 6. Sliding window attention ---------- */
function SlidingWindowViz() {
  const [w, setW] = useState(8);
  const [layers, setLayers] = useState(4);
  const N = 32;
  const radius = Math.floor(w / 2);
  const allowed = (i: number, j: number) => Math.abs(i - j) <= radius;
  let pairs = 0;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if (allowed(i, j)) pairs++;
  const receptive = Math.min(N, 1 + layers * (w - 1));
  return (
    <div>
      <Stage label={`Sliding window attention, sequence 32, window ${w}, ${layers} layers. Pairs ${pairs} of ${N * N} full, receptive field ${receptive} tokens`}>
        <MaskGrid n={N} allowed={allowed} highlightRow={16} label={`Attention mask: each token attends within window ${w}`} />
        <div className="mt-4 space-y-2">
          <Bar label="pairs computed" v={pairs} max={N * N} color={TEAL} text={`${pairs} / ${N * N}`} />
          <Bar label="receptive field" v={receptive} max={N} color={YELLOW} text={`${receptive} / ${N} tokens`} />
        </div>
        <Readout items={[
          ["window w", String(w)],
          ["layers", String(layers)],
          ["pairs", `${pairs} (${((pairs / (N * N)) * 100).toFixed(0)}% of full)`],
          ["complexity", `O(N·w) vs O(N²)`],
          ["receptive field", `${receptive} tokens`],
          ["full coverage at", `${Math.ceil((N - 1) / Math.max(1, w - 1))} layers`],
        ]} />
      </Stage>
      <Slider label="Window size w" value={w} min={2} max={32} step={1} onChange={setW} format={(v) => `${v} tokens`} />
      <Slider label="Layers" value={layers} min={1} max={12} step={1} onChange={setLayers} format={(v) => `${v}`} />
      <p className="text-sm text-[var(--dim)] mt-2">Each token attends only to w neighbours (yellow row = token 16). Cost drops from O(N²) to O(N·w) — at N = 32, w = 8 that is {pairs} pairs instead of 1024. Information still travels: after L layers a token&apos;s receptive field spans 1 + L(w−1) tokens, like a CNN&apos;s growing field — {layers} layers of w={w} already reach {receptive} tokens. Mistral uses w = 4096 with KV-cache rolling buffers; long-range links beyond the field need global tokens or interleaved full-attention layers.</p>
    </div>
  );
}

/* ---------- 7. Linear attention ---------- */
function linearQuality(scale: number): { cos: number; mse: number } {
  const N = 32, d = 16;
  const r = rng(4);
  const mat = (s: number) => Array.from({ length: N }, () => Array.from({ length: d }, () => gauss(r) * s));
  const Q = mat(scale), K = mat(scale), V = mat(1);
  const phi = (x: number) => (x > 0 ? x + 1 : Math.exp(x));
  const KV: number[][] = Array.from({ length: d }, (_, a) =>
    Array.from({ length: d }, (_, b) => K.reduce((s, krow, i) => s + phi(krow[a] ?? 0) * (V[i]?.[b] ?? 0), 0)));
  const ksum = Array.from({ length: d }, (_, a) => K.reduce((s, krow) => s + phi(krow[a] ?? 0), 0));
  let cosSum = 0, mseSum = 0;
  for (let i = 0; i < N; i++) {
    const scores = K.map((krow) => (Q[i] ?? []).reduce((s, q, a) => s + q * (krow[a] ?? 0), 0) / Math.sqrt(d));
    const m = Math.max(...scores);
    const ex = scores.map((s) => Math.exp(s - m));
    const Z = ex.reduce((s, v) => s + v, 0);
    const pq = (Q[i] ?? []).map(phi);
    const den = pq.reduce((s, v, a) => s + v * (ksum[a] ?? 0), 0);
    let dot = 0, nf = 0, nl = 0;
    for (let b = 0; b < d; b++) {
      const full = V.reduce((s, vrow, j) => s + ((ex[j] ?? 0) / Z) * (vrow[b] ?? 0), 0);
      const lin = pq.reduce((s, v, a) => s + v * (KV[a]?.[b] ?? 0), 0) / den;
      dot += full * lin; nf += full * full; nl += lin * lin; mseSum += (full - lin) ** 2;
    }
    cosSum += dot / Math.max(1e-12, Math.sqrt(nf * nl));
  }
  return { cos: cosSum / N, mse: mseSum / (N * d) };
}
function LinearAttentionViz() {
  const [logN, setLogN] = useState(11);
  const [scale, setScale] = useState(0.5);
  const N = Math.pow(2, logN);
  const d = 64;
  const full = N * N * d, lin = N * d * d;
  const q = useMemo(() => linearQuality(scale), [scale]);
  return (
    <div>
      <Stage label={`Linear attention at sequence length ${N}: full attention ${(full / 1e6).toFixed(1)} million multiply-adds versus linear ${(lin / 1e6).toFixed(1)} million, ${(full / lin).toFixed(0)} times less. Approximation cosine ${q.cos.toFixed(3)}`}>
        <div className="space-y-3 py-2">
          <Bar label={`full O(N²d) N=${N}`} v={Math.log10(full)} max={Math.log10(Math.pow(2, 15) ** 2 * d)} color={PINK} text={`${fmtSci(full / 1e6)}M ops`} />
          <Bar label={`linear O(Nd²) N=${N}`} v={Math.log10(lin)} max={Math.log10(Math.pow(2, 15) ** 2 * d)} color={TEAL} text={`${fmtSci(lin / 1e6)}M ops`} />
          <Bar label="approx. cosine (N=32,d=16)" v={q.cos} max={1} color={YELLOW} text={q.cos.toFixed(3)} />
        </div>
        <p className="font-mono2 text-sm mt-4 leading-relaxed">
          <span style={{ color: PINK }}>softmax(QKᵀ)V</span> <span style={{ color: DIMT }}>→ replace softmax kernel with φ(Q)φ(K)ᵀ, reassociate:</span>{" "}
          <span style={{ color: TEAL }}>φ(Q)·(φ(K)ᵀV)</span> <span style={{ color: DIMT }}>— the N×N matrix never exists; φ(K)ᵀV is only d×d.</span>
        </p>
        <Readout items={[
          ["N", String(N)],
          ["full ops", `${fmtSci(full / 1e6)}M`],
          ["linear ops", `${fmtSci(lin / 1e6)}M`],
          ["saving", `${(full / lin).toFixed(0)}× (= N/d)`],
          ["cosine vs softmax", q.cos.toFixed(3)],
          ["output MSE", q.mse.toFixed(4)],
        ]} />
      </Stage>
      <Slider label="Sequence length N (2^x)" value={logN} min={7} max={15} step={1} onChange={setLogN} format={(v) => `${Math.pow(2, v)}`} />
      <Slider label="Q/K scale (sharpness)" value={scale} min={0.2} max={1.2} step={0.05} onChange={setScale} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">Kernel trick: with φ(x) = ELU(x)+1, attention becomes φ(Q)(φ(K)ᵀV) — compute the d×d summary φ(K)ᵀV once, then each query reads it in O(d²). Total O(Nd²), linear in N: at N = 2048, d = 64 that is 32× fewer ops, and decoding keeps a fixed d×d state instead of a growing KV cache (the bridge to state-space models / Mamba). The price is approximation: raise Q/K scale (sharper softmax) and cosine vs true softmax attention falls — linear attention cannot do sharp, content-based retrieval as precisely, which is why hybrids keep some full-attention layers.</p>
    </div>
  );
}

/* ---------- 8. Sparse attention (Longformer) ---------- */
function SparseAttentionViz() {
  const [w, setW] = useState(5);
  const [globals, setGlobals] = useState(2);
  const N = 24;
  const radius = Math.floor(w / 2);
  const allowed = (i: number, j: number) =>
    Math.abs(i - j) <= radius || j < globals || i < globals;
  let pairs = 0;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if (allowed(i, j)) pairs++;
  return (
    <div>
      <Stage label={`Longformer sparse attention, 24 tokens, local window ${w}, ${globals} global tokens. Pairs ${pairs} of ${N * N}, ${((pairs / (N * N)) * 100).toFixed(0)} percent density`}>
        <MaskGrid n={N} allowed={allowed} highlightRow={12} label={`Sparse mask: local window ${w} plus ${globals} global tokens attending everywhere`} />
        <div className="mt-4 space-y-2">
          <Bar label="pairs computed" v={pairs} max={N * N} color={TEAL} text={`${pairs} / ${N * N}`} />
          <Bar label="density" v={pairs / (N * N)} max={1} color={YELLOW} text={`${((pairs / (N * N)) * 100).toFixed(0)}%`} />
        </div>
        <Readout items={[
          ["local window", String(w)],
          ["global tokens", String(globals)],
          ["pairs", `${pairs} (${((pairs / (N * N)) * 100).toFixed(0)}% of full)`],
          ["complexity", "O(N·w + N·g)"],
          ["any-token path", globals > 0 ? "≤2 hops via global" : "window hops only"],
        ]} />
      </Stage>
      <Slider label="Local window size" value={w} min={1} max={15} step={2} onChange={setW} format={(v) => `${v} tokens`} />
      <Slider label="Hub token count" value={globals} min={0} max={4} step={1} onChange={setGlobals} format={(v) => `${v}`} />
      <p className="text-sm text-[var(--dim)] mt-2">Longformer = sliding-window local attention + a few global tokens (the full first rows/columns, e.g. [CLS] or the question tokens). Globals attend to everything and everything attends to them, so any two tokens communicate in ≤ 2 hops through a global hub — global context at O(N·w + N·g) cost. Set globals to 0 and it degenerates to pure sliding window; each global token costs ~2N pairs. Dilated windows (gaps growing per layer) are Longformer&apos;s other trick for widening the field cheaply.</p>
    </div>
  );
}

/* ---------- 9. Ring attention ---------- */
function RingAttentionViz() {
  const [devices, setDevices] = useState(4);
  const [step, setStep] = useState(0);
  const s = Math.min(step, devices - 1);
  const coverage = (s + 1) / devices;
  const cx = 280, cy = 150, R = 105;
  return (
    <div>
      <Stage label={`Ring attention with ${devices} devices at rotation step ${s}. Each device has seen ${s + 1} of ${devices} KV blocks, ${(coverage * 100).toFixed(0)} percent coverage`}>
        <svg viewBox="0 0 560 300" className="w-full h-auto">
          <circle cx={cx} cy={cy} r={R} fill="none" stroke={GRID} strokeWidth={2} strokeDasharray="4 6" />
          {Array.from({ length: devices }, (_, dev) => {
            const ang = (dev / devices) * 2 * Math.PI - Math.PI / 2;
            const x = cx + R * Math.cos(ang), y = cy + R * Math.sin(ang);
            const visiting = ((dev - s) % devices + devices) % devices;
            const color = PALETTE[dev % PALETTE.length] ?? TEAL;
            const vColor = PALETTE[visiting % PALETTE.length] ?? TEAL;
            return (
              <g key={dev}>
                <rect x={x - 52} y={y - 34} width={104} height={68} rx={14} fill="rgba(255,255,255,0.06)" stroke={color} strokeWidth={2.5} />
                <text x={x} y={y - 14} fill="#fff" fontSize={12} fontFamily="monospace" textAnchor="middle">GPU {dev}</text>
                <text x={x} y={y + 4} fill={color} fontSize={11} fontFamily="monospace" textAnchor="middle">Q block {dev}</text>
                <rect x={x - 40} y={y + 12} width={80} height={16} rx={8} fill={vColor} opacity={0.9} />
                <text x={x} y={y + 24} fill="#101826" fontSize={10.5} fontWeight={700} fontFamily="monospace" textAnchor="middle">KV block {visiting}</text>
              </g>
            );
          })}
          <text x={cx} y={cy - 6} fill={YELLOW} fontSize={15} fontFamily="monospace" textAnchor="middle">step {s}/{devices - 1}</text>
          <text x={cx} y={cy + 16} fill={DIMT} fontSize={12} fontFamily="monospace" textAnchor="middle">{(coverage * 100).toFixed(0)}% covered</text>
        </svg>
        <div className="space-y-2">
          <Bar label="KV coverage per device" v={coverage} max={1} color={TEAL} text={`${s + 1}/${devices} blocks`} />
        </div>
        <Readout items={[
          ["devices", String(devices)],
          ["rotation step", `${s} of ${devices - 1}`],
          ["coverage", `${(coverage * 100).toFixed(0)}%`],
          ["sequence per device", `N/${devices}`],
          ["exact attention?", s === devices - 1 ? "complete ✓" : "partial (online softmax)"],
        ]} />
      </Stage>
      <Slider label="Devices in ring" value={devices} min={2} max={8} step={1} onChange={(v) => { setDevices(v); setStep(0); }} format={(v) => `${v} GPUs`} />
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn onClick={() => setStep((v) => Math.min(devices - 1, v + 1))} primary>↻ Rotate KV blocks (next step)</Btn>
        <Btn onClick={() => setStep(0)}>Reset to step 0</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Sequence parallelism for exact long-context attention: split the sequence across {devices} devices; each keeps its own Q block fixed while KV blocks rotate around the ring. At step {s} every device has attended to {s + 1} of {devices} KV blocks; after {devices - 1} rotations coverage is 100% and the result equals full attention (online softmax merges partial results exactly, FlashAttention-style). Communication overlaps compute — while computing on one KV block, the next is already in flight — so context scales with device count (Gemini / Llama long-context training) at near-linear speedup when compute per block exceeds transfer time.</p>
    </div>
  );
}

/* ---------- 10. Cross-attention ---------- */
const SRC = ["The", "cat", "sat", "on", "the", "mat"];
const TGT = ["Le", "chat", "était", "assis", "sur", "le", "tapis"];
const CROSS_LOGITS: number[][] = [
  [3, 0, -1, -1, 1, -2],
  [0, 3.2, -1, -1, -1, 0],
  [-1, 1, 2.2, 1, -1, -1],
  [-1, 0, 3, 0, -1, 0],
  [-1, -1, 0, 3.2, 0, 0],
  [1, -1, -1, 0, 3, 0],
  [-1, 0, -1, 0, 0, 3.4],
];
function CrossAttentionViz() {
  const [pos, setPos] = useState(1);
  const probs = CROSS_LOGITS.map((row) => {
    const m = Math.max(...row);
    const ex = row.map((v) => Math.exp(v - m));
    const Z = ex.reduce((s, v) => s + v, 0);
    return ex.map((v) => v / Z);
  });
  const row = probs[pos] ?? [];
  const top = row.indexOf(Math.max(...row));
  const entropy = -row.reduce((s, p) => s + (p > 0 ? p * Math.log(p) : 0), 0);
  return (
    <div>
      <Stage label={`Cross-attention alignment. Decoder token ${TGT[pos]} attends most to source token ${SRC[top]} with weight ${((row[top] ?? 0) * 100).toFixed(0)} percent`}>
        <div className="overflow-x-auto">
          <table className="mx-auto border-separate" style={{ borderSpacing: 3 }}>
            <thead>
              <tr>
                <th className="font-mono2 text-[11px] p-1" style={{ color: DIMT }}>decoder ↓ \ encoder →</th>
                {SRC.map((s2, j) => (
                  <th key={j} className="font-mono2 text-xs p-1" style={{ color: j === top ? YELLOW : SKY }}>{s2}<div className="text-[9px]" style={{ color: DIMT }}>K,V</div></th>
                ))}
              </tr>
            </thead>
            <tbody>
              {TGT.map((t, i) => (
                <tr key={i}>
                  <th className="font-mono2 text-xs p-1 text-right" style={{ color: i === pos ? YELLOW : GREEN }}>
                    {t} <span className="text-[9px]" style={{ color: DIMT }}>Q</span>
                  </th>
                  {(probs[i] ?? []).map((p, j) => (
                    <td key={j} className="rounded-lg text-center font-mono2 text-[11px] px-2 py-2 viz-move"
                      style={{
                        background: `rgba(167,155,255,${0.06 + p * 0.9})`,
                        color: p > 0.45 ? "#101826" : "#eef0f3",
                        outline: i === pos ? `2px solid ${YELLOW}` : "none",
                        fontWeight: i === pos && j === top ? 700 : 400,
                      }}>
                      {(p * 100).toFixed(0)}%
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-center font-mono2 text-sm mt-3">
          <span style={{ color: GREEN }}>“{TGT[pos]}”</span> <span style={{ color: DIMT }}>(decoder Q) → attends to</span>{" "}
          <span style={{ color: YELLOW }}>“{SRC[top]}”</span> <span style={{ color: DIMT }}>(encoder K,V) at {((row[top] ?? 0) * 100).toFixed(0)}%</span>
        </p>
        <Readout items={[
          ["decoder position", `${pos + 1} / ${TGT.length} (“${TGT[pos]}”)`],
          ["top source", `“${SRC[top]}” ${((row[top] ?? 0) * 100).toFixed(0)}%`],
          ["row entropy", `${entropy.toFixed(2)} nats`],
          ["Q from", "decoder"],
          ["K, V from", "encoder"],
          ["mask", "none (full source visible)"],
        ]} />
      </Stage>
      <Slider label="Decoder position" value={pos} min={0} max={TGT.length - 1} step={1} onChange={setPos} format={(v) => `“${TGT[v]}”`} />
      <p className="text-sm text-[var(--dim)] mt-2">Encoder–decoder cross-attention: queries come from the decoder state, keys/values from the encoder&apos;s representation of the source sentence — unlike self-attention, Q and K/V live in different sequences (even different lengths: 7 French tokens × 6 English). No causal mask over the source: every decoder step may look at the whole input, which is what makes alignment emerge — “chat” → “cat” at 89%, “tapis” → “mat” at 89%, while function words like “était” spread attention (entropy 1.19). T5, Whisper, and original Transformer translation all use this; decoder-only LLMs fold the source into the prompt instead.</p>
    </div>
  );
}

export const VIZ19: Record<string, () => React.ReactElement> = {
  "ml-momentum-nesterov-accelerated-gradient": MomentumViz,
  "ml-learning-rate-schedules-warmup-cosine-decay": ScheduleViz,
  "ml-gradient-clipping-exploding-gradients": ClipViz,
  "ml-dropout-regularization": DropoutViz,
  "ml-weight-initialization-xavier-he": InitViz,
  "ai-sliding-window-attention": SlidingWindowViz,
  "ai-linear-attention-kernel-feature-maps": LinearAttentionViz,
  "ai-sparse-attention-longformer": SparseAttentionViz,
  "ai-ring-attention": RingAttentionViz,
  "ai-cross-attention": CrossAttentionViz,
};
