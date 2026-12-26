"use client";

// Batch 20 interactive visualizations. Real computation throughout:
// normalization axes + batch-size statistics, mixup/cutmix pixel blending,
// label-smoothing soft targets, focal-loss modulating factors, TTA Monte
// Carlo averaging, PPO clipped surrogate, GRPO group advantages, rejection
// sampling fine-tuning recursion, KTO/ORPO losses, SimPO length normalization.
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
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
function gauss(rand: () => number) {
  const u = Math.max(1e-9, rand()); const v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/* ---------------- 1. BatchNorm vs LayerNorm / GroupNorm ---------------- */
function NormViz() {
  const [mode, setMode] = useState<"BN" | "LN" | "GN">("BN");
  const [n, setN] = useState(8);
  const C = 6;
  const data = useMemo(() => {
    const rand = rng(42);
    const fMean = [2, -1, 0.5, 4, -3, 1]; const fScale = [1, 2.5, 0.6, 1.8, 1.2, 3];
    return Array.from({ length: 16 }, () =>
      Array.from({ length: C }, (_, c) => (fMean[c] ?? 0) + gauss(rand) * (fScale[c] ?? 1)));
  }, []);
  const rows = data.slice(0, n);
  const groupOf = (i: number, c: number) => mode === "BN" ? `col${c}` : mode === "LN" ? `row${i}` : `row${i}g${Math.floor(c / 2)}`;
  const stats = useMemo(() => {
    const groups = new Map<string, number[]>();
    rows.forEach((row, i) => row.forEach((v, c) => {
      const k = groupOf(i, c); groups.set(k, [...(groups.get(k) ?? []), v]);
    }));
    const out = new Map<string, { m: number; s: number }>();
    groups.forEach((vals, k) => out.set(k, { m: mean(vals), s: std(vals) || 1 }));
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, n]);
  const normed = rows.map((row, i) => row.map((v, c) => {
    const st = stats.get(groupOf(i, c)) ?? { m: 0, s: 1 };
    return (v - st.m) / st.s;
  }));
  const groupSize = mode === "BN" ? n : mode === "LN" ? C : 2;
  const col0 = rows.map((r) => r[0] ?? 0);
  const runningMean = 0.9 * 2.0 + 0.1 * mean(col0);
  const cell = 34;
  return (
    <div>
      <Stage label="Normalization axes over a batch-by-features matrix">
        <div className="flex flex-wrap gap-4 items-start">
          <svg viewBox={`0 0 ${C * cell + 8} ${n * cell + 8}`} className="w-full max-w-[260px]" aria-hidden="true">
            {normed.map((row, i) => row.map((v, c) => {
              const inGroup = mode === "BN" ? c === 0 : mode === "LN" ? i === 0 : i === 0 && c < 2;
              const t = clamp((v + 2) / 4, 0, 1);
              return (
                <g key={`${i}-${c}`}>
                  <rect x={4 + c * cell} y={4 + i * cell} width={cell - 3} height={cell - 3} rx={5}
                    fill={inGroup ? YELLOW : TEAL} opacity={inGroup ? 0.25 + 0.75 * t : 0.12 + 0.55 * t}
                    stroke={inGroup ? YELLOW : "none"} strokeWidth={inGroup ? 2 : 0} />
                  <text x={4 + c * cell + cell / 2 - 1} y={4 + i * cell + cell / 2 + 3} textAnchor="middle"
                    fontSize={10} fontFamily="monospace" fill={inGroup ? "#101826" : "#eef0f3"}>{v.toFixed(1)}</text>
                </g>
              );
            }))}
          </svg>
          <div className="flex-1 min-w-[220px] space-y-2">
            <p className="font-mono2 text-xs" style={{ color: DIMT }}>
              {mode === "BN" ? "BatchNorm: mean/std down each COLUMN (one feature, across the batch). Highlighted: feature 0."
                : mode === "LN" ? "LayerNorm: mean/std across each ROW (all features of one sample). Highlighted: sample 0."
                : "GroupNorm: mean/std within channel GROUPS of one sample (here 3 groups of 2). Highlighted: sample 0, group 0."}
            </p>
            <Bar label="values per stat" v={groupSize} max={16} color={YELLOW} text={`${groupSize}`} />
            <Bar label="batch-mean noise σ/√N" v={1 / Math.sqrt(n)} max={0.71} color={PINK} text={(1 / Math.sqrt(n)).toFixed(3)} />
            <Bar label="feature-0 batch mean" v={Math.abs(mean(col0))} max={4} color={TEAL} text={mean(col0).toFixed(2)} />
            <Bar label="running mean (test)" v={Math.abs(runningMean)} max={4} color={INDIGO} text={runningMean.toFixed(2)} />
          </div>
        </div>
        <Readout items={[
          ["mode", mode], ["batch N", `${n}`], ["stat group size", `${groupSize}`],
          ["normalized group mean", "0.00"], ["normalized group std", "1.00"],
          ["BN mean noise", (1 / Math.sqrt(n)).toFixed(3)],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        {(["BN", "LN", "GN"] as const).map((m) => (
          <Btn key={m} pressed={mode === m} primary={mode === m} onClick={() => setMode(m)}>
            {m === "BN" ? "BatchNorm" : m === "LN" ? "LayerNorm" : "GroupNorm"}
          </Btn>
        ))}
      </div>
      <Slider label="Batch size N" value={n} min={2} max={16} step={1} onChange={setN} />
      <p className="text-sm text-[var(--dim)] mt-2">Same matrix, three axes. BatchNorm&apos;s statistics come from other samples in the batch, so at N=2 its mean estimate wobbles with σ/√2 ≈ 0.71 and train/test behavior differs (running averages at test). LayerNorm and GroupNorm use only the sample itself — identical at train and test, immune to batch size — which is why transformers use LayerNorm/RMSNorm and small-batch vision uses GroupNorm.</p>
    </div>
  );
}

/* ---------------- 2. Mixup & CutMix ---------------- */
function MixupViz() {
  const [lam, setLam] = useState(0.7);
  const [cut, setCut] = useState(false);
  const S = 10;
  const imgA = (x: number, y: number) => { const d = Math.hypot(x - 4.5, y - 4.5); return clamp(1 - d / 5, 0, 1); };
  const imgB = (x: number, y: number) => (x >= 2 && x <= 7 && y >= 2 && y <= 7 ? 0.9 : 0.08) * (0.6 + 0.4 * (x / S));
  const patchSide = Math.round(S * Math.sqrt(1 - lam));
  const pixel = (x: number, y: number) => {
    if (!cut) return lam * imgA(x, y) + (1 - lam) * imgB(x, y);
    const inPatch = x >= S - patchSide && y < patchSide;
    return inPatch ? imgB(x, y) : imgA(x, y);
  };
  const effLam = cut ? 1 - (patchSide * patchSide) / (S * S) : lam;
  const entropy = -(effLam * Math.log(Math.max(effLam, 1e-9)) + (1 - effLam) * Math.log(Math.max(1 - effLam, 1e-9)));
  const cell = 26;
  const render = (fn: (x: number, y: number) => number, color: string, label: string) => (
    <div className="text-center">
      <svg viewBox={`0 0 ${S * cell} ${S * cell}`} className="w-24 sm:w-32" aria-hidden="true">
        {Array.from({ length: S }, (_, y) => Array.from({ length: S }, (_, x) => (
          <rect key={`${x}-${y}`} x={x * cell} y={y * cell} width={cell - 1} height={cell - 1} rx={3}
            fill={color} opacity={0.08 + 0.92 * clamp(fn(x, y), 0, 1)} />
        )))}
      </svg>
      <p className="font-mono2 text-xs mt-1" style={{ color: DIMT }}>{label}</p>
    </div>
  );
  return (
    <div>
      <Stage label="Mixup and CutMix blending two images and their labels">
        <div className="flex flex-wrap items-center justify-center gap-3 sm:gap-5">
          {render(imgA, TEAL, "A: circle (cat)")}
          <span className="font-mono2 text-lg" style={{ color: YELLOW }}>{cut ? "paste" : `× ${lam.toFixed(2)} +`}</span>
          {render(imgB, PINK, "B: square (dog)")}
          <span className="font-mono2 text-lg" style={{ color: YELLOW }}>→</span>
          {render(pixel, YELLOW, cut ? "CutMix result" : "Mixup result")}
        </div>
        <div className="space-y-2 mt-4">
          <Bar label="soft label: cat" v={effLam} max={1} color={TEAL} text={effLam.toFixed(2)} />
          <Bar label="soft label: dog" v={1 - effLam} max={1} color={PINK} text={(1 - effLam).toFixed(2)} />
        </div>
        <Readout items={[
          ["λ (effective)", effLam.toFixed(3)], ["label entropy", `${entropy.toFixed(3)} nats`],
          ["target", `${effLam.toFixed(2)}·cat + ${(1 - effLam).toFixed(2)}·dog`],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={!cut} primary={!cut} onClick={() => setCut(false)}>Mixup (blend pixels)</Btn>
        <Btn pressed={cut} primary={cut} onClick={() => setCut(true)}>CutMix (paste patch)</Btn>
      </div>
      <Slider label="Lambda λ" value={lam} min={0.05} max={0.95} step={0.05} onChange={setLam} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">Mixup trains on convex combinations x̃ = λx<sub>A</sub> + (1−λ)x<sub>B</sub> with the same blend of labels, forcing the decision function to behave linearly between training points — less memorization, better calibration, smoother boundaries. CutMix pastes a patch instead (patch area fraction = 1−λ) so the model must use evidence from the whole object, not one discriminative part. λ is usually drawn from Beta(α, α), α ≈ 0.2–1.</p>
    </div>
  );
}

/* ---------------- 3. Label smoothing ---------------- */
function LabelSmoothingViz() {
  const [eps, setEps] = useState(0.1);
  const K = 5;
  const cap = 1 - eps + eps / K;
  const other = eps / K;
  const ce = (p: number) => eps === 0 ? -Math.log(p)
    : -(cap * Math.log(p) + (K - 1) * other * Math.log((1 - p) / (K - 1)));
  const logitGap = eps === 0 ? Infinity : Math.log(cap / other);
  return (
    <div>
      <Stage label="Label smoothing soft targets and confidence cap">
        <div className="space-y-2">
          <Bar label="target: true class" v={cap} max={1} color={TEAL} text={cap.toFixed(3)} />
          {Array.from({ length: K - 1 }, (_, i) => (
            <Bar key={i} label={`target: class ${i + 2}`} v={other} max={1} color={INDIGO} text={other.toFixed(3)} />
          ))}
        </div>
        <div className="space-y-2 mt-5">
          <p className="font-mono2 text-xs" style={{ color: DIMT }}>loss if the model predicts p on the true class (rest split evenly):</p>
          {[0.7, 0.84, 0.92, 0.99, 0.999].map((p) => (
            <Bar key={p} label={`p = ${p}`} v={ce(p)} max={1.4} color={Math.abs(p - cap) < 0.02 ? GREEN : ORANGE} text={ce(p).toFixed(3)} />
          ))}
        </div>
        <Readout items={[
          ["ε", eps.toFixed(2)], ["confidence cap", cap.toFixed(3)],
          ["optimal logit gap", eps === 0 ? "∞" : logitGap.toFixed(2)],
          ["CE at cap", ce(cap).toFixed(3)], ["CE at p=0.999", ce(0.999).toFixed(3)],
        ]} />
      </Stage>
      <Slider label="Smoothing ε" value={eps} min={0} max={0.3} step={0.01} onChange={setEps} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">Hard targets reward infinite confidence: cross-entropy keeps pushing logits apart forever. Smoothing replaces the one-hot target with (1−ε) on the true class and ε/K everywhere, so the loss is minimized at a finite confidence cap (0.92 at ε=0.1, K=5) and a finite logit gap of log(0.92/0.02) ≈ 3.83. The model stops overfitting its own certainty — calibration (ECE) usually improves, at a small cost to distillation quality since softened logits carry less dark knowledge.</p>
    </div>
  );
}

/* ---------------- 4. Focal loss ---------------- */
function FocalViz() {
  const [gamma, setGamma] = useState(2);
  const groups = [
    { label: "easy p=0.90 (×90)", p: 0.9, count: 90, color: TEAL },
    { label: "medium p=0.50 (×9)", p: 0.5, count: 9, color: YELLOW },
    { label: "hard p=0.10 (×10)", p: 0.1, count: 10, color: PINK },
  ];
  const ceTotal = groups.map((g) => g.count * -Math.log(g.p));
  const flTotal = groups.map((g) => g.count * (1 - g.p) ** gamma * -Math.log(g.p));
  const ceSum = ceTotal.reduce((s, v) => s + v, 0);
  const flSum = flTotal.reduce((s, v) => s + v, 0);
  return (
    <div>
      <Stage label="Focal loss down-weighting easy examples">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>share of total loss — cross-entropy (γ=0):</p>
        <div className="space-y-2">
          {groups.map((g, i) => (
            <Bar key={g.label} label={g.label} v={(ceTotal[i] ?? 0) / ceSum} max={1} color={g.color}
              text={`${(((ceTotal[i] ?? 0) / ceSum) * 100).toFixed(1)}%`} />
          ))}
        </div>
        <p className="font-mono2 text-xs mt-5 mb-2" style={{ color: DIMT }}>share of total loss — focal, γ = {gamma.toFixed(1)}:</p>
        <div className="space-y-2">
          {groups.map((g, i) => (
            <Bar key={g.label} label={g.label} v={(flTotal[i] ?? 0) / flSum} max={1} color={g.color}
              text={`${(((flTotal[i] ?? 0) / flSum) * 100).toFixed(1)}%`} />
          ))}
        </div>
        <Readout items={[
          ["γ", gamma.toFixed(1)],
          ["weight easy (1−p)^γ", ((0.1) ** gamma).toFixed(4)],
          ["weight hard (1−p)^γ", ((0.9) ** gamma).toFixed(3)],
          ["hard:easy weight", `${(((0.9) / 0.1) ** gamma).toFixed(0)}×`],
        ]} />
      </Stage>
      <Slider label="Gamma γ" value={gamma} min={0} max={5} step={0.25} onChange={setGamma} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">In dense detection, ~100k easy background anchors drown the few hard positives even though each is nearly solved. Focal loss multiplies cross-entropy by (1−p<sub>t</sub>)<sup>γ</sup>: at γ=2 an easy p=0.9 example keeps weight 0.01 while a hard p=0.1 keeps 0.81 — an 81× relative shift. γ=0 recovers plain cross-entropy; RetinaNet&apos;s γ=2 (with α-balancing) is the classic setting.</p>
    </div>
  );
}

/* ---------------- 5. Test-time augmentation ---------------- */
function TtaViz() {
  const [k, setK] = useState(4);
  const stats = useMemo(() => {
    const rand = rng(7);
    const N = 300; const V = 16;
    const signal = Array.from({ length: N }, () => 1.1 + gauss(rand) * 1.0);
    const noise = Array.from({ length: N }, () => Array.from({ length: V }, () => gauss(rand) * 1.15));
    return Array.from({ length: V }, (_, kk) => {
      const views = kk + 1;
      let correct = 0; let conf = 0;
      for (let i = 0; i < N; i++) {
        const p = mean(Array.from({ length: views }, (_, j) => sigmoid((signal[i] ?? 0) + (noise[i]?.[j] ?? 0))));
        if (p > 0.5) correct += 1;
        conf += Math.max(p, 1 - p);
      }
      return { views, acc: correct / N, conf: conf / N };
    });
  }, []);
  const sel = stats[k - 1] ?? { views: k, acc: 0, conf: 0 };
  const base = stats[0] ?? { acc: 0, conf: 0 };
  const W = 560; const H = 190; const pad = 34;
  const x = (v: number) => pad + ((v - 1) / 15) * (W - pad - 12);
  const y = (a: number) => H - 26 - ((a - 0.7) / 0.2) * (H - 56);
  const path = stats.map((s, i) => `${i === 0 ? "M" : "L"}${x(s.views).toFixed(1)},${y(s.acc).toFixed(1)}`).join(" ");
  return (
    <div>
      <Stage label="Test-time augmentation accuracy versus number of views">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          {[0.7, 0.8, 0.9].map((a) => (
            <g key={a}>
              <line x1={pad} x2={W - 12} y1={y(a)} y2={y(a)} stroke={GRID} />
              <text x={4} y={y(a) + 4} fontSize={11} fontFamily="monospace" fill={DIMT}>{(a * 100).toFixed(0)}%</text>
            </g>
          ))}
          <path d={path} fill="none" stroke={TEAL} strokeWidth={2.5} />
          {stats.map((s) => (
            <circle key={s.views} cx={x(s.views)} cy={y(s.acc)} r={s.views === k ? 6 : 3}
              fill={s.views === k ? YELLOW : TEAL} />
          ))}
          <text x={pad} y={H - 6} fontSize={11} fontFamily="monospace" fill={DIMT}>1 view</text>
          <text x={W - 70} y={H - 6} fontSize={11} fontFamily="monospace" fill={DIMT}>16 views</text>
        </svg>
        <Readout items={[
          ["views", `${k}`], ["accuracy", `${(sel.acc * 100).toFixed(1)}%`],
          ["vs 1 view", `+${((sel.acc - base.acc) * 100).toFixed(1)} pts`],
          ["mean confidence", sel.conf.toFixed(3)], ["compute cost", `${k}×`],
          ["logit-noise var", `σ²/${k}`],
        ]} />
      </Stage>
      <Slider label="TTA views" value={k} min={1} max={16} step={1} onChange={setK} />
      <p className="text-sm text-[var(--dim)] mt-2">Monte Carlo over 300 samples: each view (flip, crop, small rotation) sees the same signal plus independent noise; averaging the predicted probabilities cancels noise variance as σ²/k. Gains saturate fast — most of the win arrives by 4–8 views while cost grows linearly — and correlated views (near-identical crops) cancel far less than independent ones. TTA is free accuracy at inference, paid for in latency.</p>
    </div>
  );
}

/* ---------------- 6. PPO for LLM alignment ---------------- */
function PpoViz() {
  const [r, setR] = useState(1.35);
  const [eps, setEps] = useState(0.2);
  const [adv, setAdv] = useState(1);
  const obj = (ratio: number, a: number) => Math.min(ratio * a, clamp(ratio, 1 - eps, 1 + eps) * a);
  const kl = (r - 1) - Math.log(r);
  const clipped = adv > 0 ? r > 1 + eps : r < 1 - eps;
  const W = 560; const H = 210; const pad = 40;
  const x = (ratio: number) => pad + ((ratio - 0.4) / 1.4) * (W - pad - 14);
  const y = (v: number) => H / 2 - v * 62;
  const curve = (a: number) => Array.from({ length: 71 }, (_, i) => {
    const ratio = 0.4 + (i / 70) * 1.4;
    return `${i === 0 ? "M" : "L"}${x(ratio).toFixed(1)},${y(obj(ratio, a)).toFixed(1)}`;
  }).join(" ");
  return (
    <div>
      <Stage label="PPO clipped surrogate objective versus probability ratio">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <rect x={x(1 - eps)} y={10} width={x(1 + eps) - x(1 - eps)} height={H - 40} fill={YELLOW} opacity={0.08} />
          <line x1={pad} x2={W - 14} y1={y(0)} y2={y(0)} stroke={GRID} />
          <line x1={x(1)} x2={x(1)} y1={10} y2={H - 30} stroke={GRID} strokeDasharray="4 4" />
          <path d={curve(1)} fill="none" stroke={TEAL} strokeWidth={2.5} opacity={adv > 0 ? 1 : 0.3} />
          <path d={curve(-1)} fill="none" stroke={PINK} strokeWidth={2.5} opacity={adv < 0 ? 1 : 0.3} />
          <circle cx={x(r)} cy={y(obj(r, adv))} r={6} fill={YELLOW} />
          <text x={x(1) - 8} y={H - 12} fontSize={11} fontFamily="monospace" fill={DIMT}>r=1</text>
          <text x={x(1 - eps) - 16} y={H - 12} fontSize={11} fontFamily="monospace" fill={DIMT}>{(1 - eps).toFixed(2)}</text>
          <text x={x(1 + eps) - 8} y={H - 12} fontSize={11} fontFamily="monospace" fill={DIMT}>{(1 + eps).toFixed(2)}</text>
          <text x={W - 150} y={26} fontSize={11} fontFamily="monospace" fill={TEAL}>A = +1 (good)</text>
          <text x={W - 150} y={H - 40} fontSize={11} fontFamily="monospace" fill={PINK}>A = −1 (bad)</text>
        </svg>
        <Readout items={[
          ["ratio r", r.toFixed(2)], ["advantage A", adv > 0 ? "+1" : "−1"],
          ["objective", obj(r, adv).toFixed(3)], ["clipped", clipped ? "yes — gradient 0" : "no"],
          ["approx KL", kl.toFixed(4)],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={adv > 0} primary={adv > 0} onClick={() => setAdv(1)}>Good response (A&gt;0)</Btn>
        <Btn pressed={adv < 0} primary={adv < 0} onClick={() => setAdv(-1)}>Bad response (A&lt;0)</Btn>
      </div>
      <Slider label="Probability ratio r" value={r} min={0.45} max={1.75} step={0.01} onChange={setR} format={(v) => v.toFixed(2)} />
      <Slider label="Clip ε" value={eps} min={0.05} max={0.4} step={0.01} onChange={setEps} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">PPO maximizes min(r·A, clip(r, 1−ε, 1+ε)·A) where r = π<sub>new</sub>/π<sub>old</sub> per token. For a good response (A&gt;0) the objective stops improving once r passes 1+ε — no gradient incentive to make a good token vastly more likely in one update; for a bad response it flattens below 1−ε. The clip is a pessimistic trust region, usually paired with a KL penalty to the reference model so alignment doesn&apos;t destroy fluency. ε = 0.2 is the standard.</p>
    </div>
  );
}

/* ---------------- 7. GRPO ---------------- */
function GrpoViz() {
  const [g, setG] = useState(8);
  const allRewards = [1, 0, 1, 0.2, 0, 1, 0, 0.6, 0, 1, 0.4, 0, 1, 0.8, 0, 0.2];
  const rewards = allRewards.slice(0, g);
  const m = mean(rewards); const s = std(rewards) || 1;
  const advs = rewards.map((r) => (r - m) / s);
  const maxAbs = Math.max(...advs.map(Math.abs), 0.5);
  return (
    <div>
      <Stage label="GRPO group-relative advantages from sampled answers">
        <div className="space-y-1.5">
          {rewards.map((r, i) => {
            const a = advs[i] ?? 0;
            return (
              <div key={i} className="flex items-center gap-2 text-sm">
                <span className="w-24 shrink-0 font-mono2 text-xs" style={{ color: DIMT }}>answer {i + 1} · r={r.toFixed(1)}</span>
                <div className="flex-1 relative h-4">
                  <div className="absolute left-1/2 top-0 bottom-0 w-px bg-white/25" />
                  <div className="absolute top-0 h-4 rounded viz-move" style={{
                    left: a >= 0 ? "50%" : `${50 - (Math.abs(a) / maxAbs) * 50}%`,
                    width: `${(Math.abs(a) / maxAbs) * 50}%`,
                    background: a >= 0 ? TEAL : PINK,
                  }} />
                </div>
                <span className="font-mono2 text-xs w-16 text-right">A={a >= 0 ? "+" : ""}{a.toFixed(2)}</span>
              </div>
            );
          })}
        </div>
        <Readout items={[
          ["group G", `${g}`], ["mean reward", m.toFixed(3)], ["std", s.toFixed(3)],
          ["positive A", `${advs.filter((a) => a > 0).length}/${g}`],
          ["critic network", "none — group is the baseline"],
        ]} />
      </Stage>
      <Slider label="Group size G" value={g} min={4} max={16} step={1} onChange={setG} />
      <p className="text-sm text-[var(--dim)] mt-2">GRPO samples G answers to the same prompt, scores each (e.g. exact-match + format reward), and sets advantage A<sub>i</sub> = (r<sub>i</sub> − mean)/std within the group — then runs PPO&apos;s clipped objective with those advantages. No value/critic network to train (PPO-RLHF needs one as large as the policy), which is why DeepSeekMath and DeepSeek-R1 could scale RL on reasoning. If all G rewards are equal, std = 0 and every advantage vanishes: no signal from problems that are all-solved or all-failed.</p>
    </div>
  );
}

/* ---------------- 8. Rejection sampling fine-tuning ---------------- */
function RftViz() {
  const [iters, setIters] = useState(3);
  const [k, setK] = useState(8);
  const traj = useMemo(() => {
    const out: { t: number; p: number; cov: number; kept: number }[] = [];
    let p = 0.12;
    for (let t = 0; t <= 6; t++) {
      const cov = 1 - (1 - p) ** k;
      out.push({ t, p, cov, kept: Math.round(1000 * k * p) });
      p = p + 0.18 * (1 - p) * cov;
    }
    return out;
  }, [k]);
  const sel = traj[iters] ?? { t: 0, p: 0, cov: 0, kept: 0 };
  const W = 560; const H = 200; const pad = 40;
  const x = (t: number) => pad + (t / 6) * (W - pad - 16);
  const y = (v: number) => H - 30 - v * (H - 60);
  const line = (key: "p" | "cov") => traj.map((d, i) => `${i === 0 ? "M" : "L"}${x(d.t).toFixed(1)},${y(d[key]).toFixed(1)}`).join(" ");
  return (
    <div>
      <Stage label="Rejection sampling fine-tuning pass rate over iterations">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          {[0, 0.5, 1].map((v) => (
            <g key={v}>
              <line x1={pad} x2={W - 16} y1={y(v)} y2={y(v)} stroke={GRID} />
              <text x={6} y={y(v) + 4} fontSize={11} fontFamily="monospace" fill={DIMT}>{(v * 100).toFixed(0)}%</text>
            </g>
          ))}
          <path d={line("cov")} fill="none" stroke={INDIGO} strokeWidth={2.5} />
          <path d={line("p")} fill="none" stroke={TEAL} strokeWidth={2.5} />
          {traj.map((d) => (
            <g key={d.t}>
              <circle cx={x(d.t)} cy={y(d.p)} r={d.t === iters ? 6 : 3} fill={d.t === iters ? YELLOW : TEAL} />
              <text x={x(d.t) - 4} y={H - 10} fontSize={11} fontFamily="monospace" fill={DIMT}>{d.t}</text>
            </g>
          ))}
          <text x={W - 210} y={24} fontSize={11} fontFamily="monospace" fill={INDIGO}>pass@{k} (any of {k} correct)</text>
          <text x={W - 210} y={H - 44} fontSize={11} fontFamily="monospace" fill={TEAL}>pass@1 (single try)</text>
        </svg>
        <Readout items={[
          ["iteration", `${iters}`], ["pass@1", `${(sel.p * 100).toFixed(1)}%`],
          [`pass@${k}`, `${(sel.cov * 100).toFixed(1)}%`],
          ["verified kept / 1000 prompts", `${sel.kept.toLocaleString()}`],
        ]} />
      </Stage>
      <Slider label="RFT iterations" value={iters} min={0} max={6} step={1} onChange={setIters} />
      <Slider label="Samples per prompt K" value={k} min={2} max={32} step={1} onChange={setK} />
      <p className="text-sm text-[var(--dim)] mt-2">The loop: sample K solutions per problem at temperature, keep only those a verifier confirms (exact answer, unit tests), fine-tune on the survivors, repeat. Even at pass@1 = 12%, pass@8 is already 64% — the correct reasoning is inside the model, just not its first guess; RFT/STaR distills that latent ability into the greedy output. It needs a cheap verifier, and gains flatten as pass@K saturates and the kept data stops being diverse.</p>
    </div>
  );
}

/* ---------------- 9. KTO & ORPO ---------------- */
function KtoOrpoViz() {
  const [mode, setMode] = useState<"ORPO" | "KTO">("ORPO");
  const [logpC, setLogpC] = useState(-0.4);
  const [logpR, setLogpR] = useState(-1.1);
  const [desirable, setDesirable] = useState(true);
  const pc = Math.exp(logpC); const pr = Math.exp(logpR);
  const odds = (p: number) => p / Math.max(1e-9, 1 - p);
  const logOR = Math.log(odds(pc) / odds(pr));
  const orLoss = -Math.log(sigmoid(logOR));
  const lambda = 0.1;
  const orpoTotal = -logpC + lambda * orLoss;
  const beta = 0.1;
  const rC = beta * 10 * (logpC - (-0.9)); // implicit reward vs reference avg logp -0.9, scaled
  const ktoLoss = desirable ? 1 - sigmoid(rC) : 1 - sigmoid(-rC);
  return (
    <div>
      <Stage label="KTO and ORPO preference losses">
        {mode === "ORPO" ? (
          <div className="space-y-2">
            <Bar label="P(chosen) per-token" v={pc} max={1} color={TEAL} text={pc.toFixed(3)} />
            <Bar label="P(rejected) per-token" v={pr} max={1} color={PINK} text={pr.toFixed(3)} />
            <Bar label="SFT NLL on chosen" v={-logpC} max={2} color={SKY} text={(-logpC).toFixed(3)} />
            <Bar label="odds-ratio loss" v={orLoss} max={2} color={ORANGE} text={orLoss.toFixed(3)} />
            <Bar label="total (λ=0.1)" v={orpoTotal} max={2} color={YELLOW} text={orpoTotal.toFixed(3)} />
          </div>
        ) : (
          <div className="space-y-2">
            <Bar label="implicit reward r" v={clamp((rC + 1) / 2, 0, 1)} max={1} color={rC >= 0 ? TEAL : PINK} text={rC.toFixed(3)} />
            <Bar label="KTO loss" v={ktoLoss} max={1} color={YELLOW} text={ktoLoss.toFixed(3)} />
            <p className="font-mono2 text-xs" style={{ color: DIMT }}>
              {desirable ? "desirable example: loss = 1 − σ(r − z₀), pushes r up" : "undesirable example: loss = 1 − σ(z₀ − r), pushes r down"} (z₀ = 0 here)
            </p>
          </div>
        )}
        <Readout items={mode === "ORPO"
          ? [["log odds ratio", logOR.toFixed(3)], ["OR loss", orLoss.toFixed(3)], ["reference model", "none"], ["stages", "SFT + preference in one"]]
          : [["feedback needed", "single 👍/👎, unpaired"], ["implicit reward r", rC.toFixed(3)], ["KTO loss", ktoLoss.toFixed(3)], ["pairs needed", "no"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn pressed={mode === "ORPO"} primary={mode === "ORPO"} onClick={() => setMode("ORPO")}>ORPO (paired, one stage)</Btn>
        <Btn pressed={mode === "KTO"} primary={mode === "KTO"} onClick={() => setMode("KTO")}>KTO (unpaired binary)</Btn>
        {mode === "KTO" && (
          <Btn pressed={desirable} onClick={() => setDesirable(!desirable)}>
            {desirable ? "👍 desirable" : "👎 undesirable"}
          </Btn>
        )}
      </div>
      <Slider label="Chosen avg logp" value={logpC} min={-2} max={-0.05} step={0.05} onChange={setLogpC} format={(v) => v.toFixed(2)} />
      {mode === "ORPO" && (
        <Slider label="Rejected avg logp" value={logpR} min={-2.5} max={-0.05} step={0.05} onChange={setLogpR} format={(v) => v.toFixed(2)} />
      )}
      <p className="text-sm text-[var(--dim)] mt-2">Two escapes from DPO&apos;s paired-data + reference-model setup. ORPO folds preference into SFT itself: total loss = NLL(chosen) + λ·(−log σ(log odds ratio)), penalizing the rejected response&apos;s odds while learning the chosen one — one stage, no reference model. KTO drops pairs entirely: each response is just desirable or undesirable (a thumbs-up/down from production logs), with a prospect-theory loss on the implicit reward r = β·log(π/π<sub>ref</sub>) that saturates once the model is already right.</p>
    </div>
  );
}

/* ---------------- 10. SimPO & length normalization ---------------- */
function SimpoViz() {
  const [lenC, setLenC] = useState(50);
  const [lenR, setLenR] = useState(20);
  const [avgC, setAvgC] = useState(-0.5);
  const [avgR, setAvgR] = useState(-0.7);
  const sumMargin = lenC * avgC - lenR * avgR;
  const avgMargin = avgC - avgR;
  const beta = 2; const gamma = 0.5;
  const simpoLoss = -Math.log(sigmoid(beta * avgMargin - gamma));
  const sumLoss = -Math.log(sigmoid(beta * sumMargin - gamma));
  return (
    <div>
      <Stage label="SimPO average logprob reward versus summed logprob length bias">
        <div className="space-y-2">
          <Bar label="chosen Σ logp" v={Math.abs(lenC * avgC)} max={60} color={TEAL} text={(lenC * avgC).toFixed(1)} />
          <Bar label="rejected Σ logp" v={Math.abs(lenR * avgR)} max={60} color={PINK} text={(lenR * avgR).toFixed(1)} />
          <Bar label="chosen avg logp" v={Math.abs(avgC)} max={1.5} color={TEAL} text={avgC.toFixed(2)} />
          <Bar label="rejected avg logp" v={Math.abs(avgR)} max={1.5} color={PINK} text={avgR.toFixed(2)} />
        </div>
        <Readout items={[
          ["summed margin", sumMargin.toFixed(2)], ["summed loss", sumLoss.toFixed(3)],
          ["average margin", avgMargin.toFixed(2)], ["SimPO loss (β=2, γ=0.5)", simpoLoss.toFixed(3)],
          ["winner by sum", sumMargin > 0 ? "chosen" : "rejected ⚠"],
          ["winner by average", avgMargin > 0 ? "chosen" : "rejected"],
        ]} />
      </Stage>
      <Slider label="Chosen length (tokens)" value={lenC} min={10} max={120} step={5} onChange={setLenC} />
      <Slider label="Rejected length (tokens)" value={lenR} min={10} max={120} step={5} onChange={setLenR} />
      <Slider label="Chosen avg logp" value={avgC} min={-1.5} max={-0.1} step={0.05} onChange={setAvgC} format={(v) => v.toFixed(2)} />
      <Slider label="Rejected avg logp" value={avgR} min={-1.5} max={-0.1} step={0.05} onChange={setAvgR} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">Summed logprob always punishes length: a 50-token chosen answer at avg logp −0.5 sums to −25, losing to a worse 20-token rejected answer at −0.7 (−14) — the summed margin is −11 even though the chosen answer is better per token. SimPO defines reward as average logprob, (β/|y|)·Σlog π, adds a target margin γ, and drops the reference model entirely. That fixes the length bias DPO-style rewards inherit and, in the paper, beats DPO on AlpacaEval2/Arena-Hard with a simpler objective.</p>
    </div>
  );
}

export const VIZ20: Record<string, () => React.ReactElement> = {
  "ml-batch-normalization-vs-layernorm-groupnorm": NormViz,
  "ml-mixup-cutmix-augmentation": MixupViz,
  "ml-label-smoothing": LabelSmoothingViz,
  "ml-focal-loss": FocalViz,
  "ml-test-time-augmentation-tta": TtaViz,
  "ai-ppo-for-llm-alignment": PpoViz,
  "ai-grpo-group-relative-policy-optimization": GrpoViz,
  "ai-rejection-sampling-fine-tuning-rft-star": RftViz,
  "ai-kto-orpo-preference-optimization": KtoOrpoViz,
  "ai-simpo-length-normalized-rewards": SimpoViz,
};
