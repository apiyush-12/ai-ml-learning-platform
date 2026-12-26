"use client";

// Batch 22 interactive visualizations. Real computation throughout:
// SAM worst-case loss in a rho-ball over sharp/flat wells, flat-minima
// perturbation loss 0.5*k*delta^2, double-descent train/test error curves,
// lottery-ticket iterative pruning, gradient-noise / critical batch size,
// curriculum pacing curves, data pruning vs dataset distillation,
// self-distillation generations, test-time training recovery, WiSE-FT
// interpolation tradeoff.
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

/* ---------------- 1. Sharpness-Aware Minimization ---------------- */
// Two-well loss profile (y=0 slice): sharp deep well at x=-1 (width 0.18),
// flat shallower well at x=1.2 (width 0.7).
const samLoss = (x: number) =>
  1 - Math.exp(-((x + 1) ** 2) / (2 * 0.18 ** 2)) - 0.95 * Math.exp(-((x - 1.2) ** 2) / (2 * 0.7 ** 2));
function worstInBall(center: number, rho: number) {
  let worst = -Infinity; let at = center;
  for (let i = 0; i <= 60; i++) {
    const x = center - rho + (2 * rho * i) / 60;
    const v = samLoss(x);
    if (v > worst) { worst = v; at = x; }
  }
  return { worst, at };
}
function SamViz() {
  const [rho, setRho] = useState(0.15);
  const sharp = worstInBall(-1, rho);
  const flat = worstInBall(1.2, rho);
  const W = 520; const H = 200;
  const sx = (x: number) => 20 + ((x + 2) / 4.6) * (W - 40);
  const sy = (v: number) => H - 25 - clamp(v, -0.05, 1.05) * (H - 55);
  const curve: [number, number][] = [];
  for (let i = 0; i <= 120; i++) { const x = -2 + (4.6 * i) / 120; curve.push([sx(x), sy(samLoss(x))]); }
  return (
    <div>
      <Stage label="SAM: worst-case loss inside a rho ball around sharp and flat minima">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <line x1={20} x2={W - 20} y1={sy(0)} y2={sy(0)} stroke={GRID} />
          <rect x={sx(-1 - rho)} y={18} width={sx(-1 + rho) - sx(-1 - rho)} height={H - 43} fill={PINK} opacity={0.13} />
          <rect x={sx(1.2 - rho)} y={18} width={sx(1.2 + rho) - sx(1.2 - rho)} height={H - 43} fill={TEAL} opacity={0.13} />
          <path d={linePath(curve)} fill="none" stroke={YELLOW} strokeWidth={2.5} />
          <circle cx={sx(-1)} cy={sy(samLoss(-1))} r={6} fill={PINK} />
          <circle cx={sx(1.2)} cy={sy(samLoss(1.2))} r={6} fill={TEAL} />
          <circle cx={sx(sharp.at)} cy={sy(sharp.worst)} r={5} fill="none" stroke={PINK} strokeWidth={2} />
          <circle cx={sx(flat.at)} cy={sy(flat.worst)} r={5} fill="none" stroke={TEAL} strokeWidth={2} />
          <text x={sx(-1) - 52} y={16} fontSize={11} fontFamily="monospace" fill={PINK}>sharp min (SGD)</text>
          <text x={sx(1.2) - 40} y={16} fontSize={11} fontFamily="monospace" fill={TEAL}>flat min (SAM)</text>
          <text x={sx(-1) - 30} y={H - 6} fontSize={11} fontFamily="monospace" fill={DIMT}>x = −1</text>
          <text x={sx(1.2) - 24} y={H - 6} fontSize={11} fontFamily="monospace" fill={DIMT}>x = 1.2</text>
        </svg>
        <Readout items={[
          ["ρ", rho.toFixed(2)],
          ["sharp train", samLoss(-1).toFixed(3)], ["sharp worst-in-ball", sharp.worst.toFixed(3)],
          ["flat train", samLoss(1.2).toFixed(3)], ["flat worst-in-ball", flat.worst.toFixed(3)],
          ["SAM objective picks", flat.worst < sharp.worst ? "flat ✓" : "sharp"],
        ]} />
      </Stage>
      <Slider label="Neighborhood radius ρ" value={rho} min={0} max={0.3} step={0.01} onChange={setRho} format={(v) => v.toFixed(2)} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setRho(0)}>ρ = 0 (plain SGD)</Btn>
        <Btn primary onClick={() => setRho(0.15)}>ρ = 0.15 (SAM)</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Shaded bands are the ρ-neighborhoods; hollow circles mark the worst loss inside each. At ρ = 0 the sharp minimum wins on train loss (−0.007 vs 0.050). At ρ = 0.15 its worst neighbor is far worse than the flat minimum&apos;s — so SAM&apos;s objective, min over w of the max loss within ρ, prefers the flat basin. Each SAM step first climbs to w + ε (ε ≈ ρ·g/‖g‖), then descends using the gradient there.</p>
    </div>
  );
}

/* ---------------- 2. Loss Landscapes & Flat Minima ---------------- */
function FlatViz() {
  const [kFlat, setKFlat] = useState(2);
  const [delta, setDelta] = useState(0.4);
  const kSharp = 20;
  const testSharp = 0.5 * kSharp * delta ** 2;
  const testFlat = 0.5 * kFlat * delta ** 2;
  const W = 520; const H = 200;
  const sx = (x: number) => 20 + ((x + 2.4) / 4.8) * (W - 40);
  const sy = (v: number) => H - 25 - clamp(v, 0, 1.8) / 1.8 * (H - 55);
  const well = (center: number, k: number): [number, number][] => {
    const pts: [number, number][] = [];
    for (let i = 0; i <= 60; i++) {
      const x = center - 1.1 + (2.2 * i) / 60;
      pts.push([sx(x), sy(Math.min(1.8, 0.5 * k * (x - center) ** 2))]);
    }
    return pts;
  };
  return (
    <div>
      <Stage label="Sharp versus flat minima under a weight perturbation">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <line x1={20} x2={W - 20} y1={sy(0)} y2={sy(0)} stroke={GRID} />
          <path d={linePath(well(-1.2, kSharp))} fill="none" stroke={PINK} strokeWidth={2.5} />
          <path d={linePath(well(1.2, kFlat))} fill="none" stroke={TEAL} strokeWidth={2.5} />
          <circle cx={sx(-1.2)} cy={sy(0)} r={6} fill={PINK} />
          <circle cx={sx(1.2)} cy={sy(0)} r={6} fill={TEAL} />
          <circle cx={sx(-1.2 + delta)} cy={sy(testSharp)} r={6} fill="none" stroke={PINK} strokeWidth={2.5} />
          <circle cx={sx(1.2 + delta)} cy={sy(testFlat)} r={6} fill="none" stroke={TEAL} strokeWidth={2.5} />
          <line x1={sx(-1.2)} x2={sx(-1.2 + delta)} y1={sy(0) + 10} y2={sy(0) + 10} stroke={PINK} strokeDasharray="3 3" />
          <line x1={sx(1.2)} x2={sx(1.2 + delta)} y1={sy(0) + 10} y2={sy(0) + 10} stroke={TEAL} strokeDasharray="3 3" />
          <text x={sx(-1.2) - 58} y={16} fontSize={11} fontFamily="monospace" fill={PINK}>sharp k=20</text>
          <text x={sx(1.2) - 30} y={16} fontSize={11} fontFamily="monospace" fill={TEAL}>flat k={kFlat.toFixed(0)}</text>
        </svg>
        <Readout items={[
          ["train loss (both)", "0.00"], ["perturbation δ", delta.toFixed(2)],
          ["sharp test loss", testSharp.toFixed(2)], ["flat test loss", testFlat.toFixed(2)],
          ["ratio", testFlat > 0 ? `${(testSharp / testFlat).toFixed(1)}×` : "—"],
        ]} />
      </Stage>
      <Slider label="Flat-well curvature k" value={kFlat} min={1} max={20} step={1} onChange={setKFlat} format={(v) => v.toFixed(0)} />
      <Slider label="Weight perturbation δ" value={delta} min={0} max={0.6} step={0.05} onChange={setDelta} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">Both minima fit the training data equally (loss 0). A test-time shift — distribution change, quantization, pruning — effectively moves the weights by δ, and the loss rises as ½kδ². At δ = 0.4 the sharp well (k = 20) jumps to 1.60 while the flat well (k = 2) only reaches 0.16: a 10× difference from curvature alone. Drag k up to 20 and the flat well becomes the sharp one.</p>
    </div>
  );
}

/* ---------------- 3. Double Descent ---------------- */
const ddTest = (r: number) => 0.12 + 0.3 / (1 + 2 * r) + 0.55 * Math.exp(-(Math.log(r) ** 2) / (2 * 0.35 ** 2));
const ddTrain = (r: number) => 0.35 * Math.max(0, 1 - r) ** 1.5;
function DoubleDescentViz() {
  const [r, setR] = useState(0.5);
  const W = 520; const H = 210;
  const sx = (v: number) => 34 + ((Math.log10(v) + 1) / 2) * (W - 58);
  const sy = (v: number) => H - 28 - clamp(v, 0, 0.85) / 0.85 * (H - 58);
  const curve = (f: (v: number) => number): [number, number][] => {
    const pts: [number, number][] = [];
    for (let i = 0; i <= 100; i++) { const v = 10 ** (-1 + (2 * i) / 100); pts.push([sx(v), sy(f(v))]); }
    return pts;
  };
  const regime = r < 0.8 ? "under-parameterized" : r <= 1.4 ? "interpolation threshold ⚠" : "over-parameterized";
  return (
    <div>
      <Stage label="Double descent: test error peaks at the interpolation threshold">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <line x1={34} x2={W - 24} y1={sy(0)} y2={sy(0)} stroke={GRID} />
          <line x1={sx(1)} x2={sx(1)} y1={18} y2={sy(0)} stroke={ORANGE} strokeDasharray="4 4" />
          <path d={linePath(curve(ddTrain))} fill="none" stroke={SKY} strokeWidth={2.5} />
          <path d={linePath(curve(ddTest))} fill="none" stroke={YELLOW} strokeWidth={2.5} />
          <circle cx={sx(r)} cy={sy(ddTest(r))} r={7} fill={YELLOW} stroke="#101826" strokeWidth={2} />
          <circle cx={sx(r)} cy={sy(ddTrain(r))} r={5} fill={SKY} />
          <text x={sx(1) - 62} y={14} fontSize={11} fontFamily="monospace" fill={ORANGE}>p = n (interpolation)</text>
          <text x={40} y={30} fontSize={11} fontFamily="monospace" fill={YELLOW}>— test error</text>
          <text x={40} y={48} fontSize={11} fontFamily="monospace" fill={SKY}>— train error</text>
          {[0.1, 1, 10].map((v) => (
            <text key={v} x={sx(v) - 12} y={H - 8} fontSize={11} fontFamily="monospace" fill={DIMT}>p/n={v}</text>
          ))}
        </svg>
        <Readout items={[
          ["p/n", r.toFixed(1)], ["train error", `${(ddTrain(r) * 100).toFixed(1)}%`],
          ["test error", `${(ddTest(r) * 100).toFixed(1)}%`], ["regime", regime],
        ]} />
      </Stage>
      <Slider label="Model size p/n (× data)" value={r} min={0.1} max={10} step={0.1} onChange={setR} format={(v) => `${v.toFixed(1)}×`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setR(0.5)}>Classic regime p/n=0.5</Btn>
        <Btn onClick={() => setR(1)}>Threshold p/n=1</Btn>
        <Btn primary onClick={() => setR(5)}>Modern regime p/n=5</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Test error first falls (classic bias–variance), peaks at p/n = 1 where the model just barely fits the training labels — including their noise — then falls again as extra parameters let the optimizer pick smoother interpolating solutions. At p/n = 5 test error (14.7%) beats the classic minimum near p/n = 0.3 (30.9%), even though train error is exactly 0.</p>
    </div>
  );
}

/* ---------------- 4. Lottery Ticket Hypothesis ---------------- */
function LotteryViz() {
  const [rounds, setRounds] = useState(6);
  const remain = 0.8 ** rounds;
  const ticket = 92 - 1.5 * (1 - remain) - 14 * Math.max(0, 0.06 - remain) / 0.06;
  const reinit = 92 - 16 * (1 - remain) ** 1.5 - 10 * Math.max(0, 0.06 - remain) / 0.06;
  const cells = useMemo(() => {
    // deterministic pseudo-random magnitude ranks for 144 weights
    let s = 1234567;
    const rand = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
    return Array.from({ length: 144 }, () => rand());
  }, []);
  return (
    <div>
      <Stage label="Lottery ticket: iterative magnitude pruning keeping a winning subnetwork">
        <div className="grid grid-cols-12 gap-1 max-w-[420px] mx-auto" aria-hidden="true">
          {cells.map((rank, i) => (
            <span key={i} className="aspect-square rounded-[3px] viz-move"
              style={{ background: rank < remain ? TEAL : "rgba(255,255,255,0.08)", opacity: rank < remain ? 0.45 + rank * 0.55 : 1 }} />
          ))}
        </div>
        <div className="space-y-2 mt-4">
          <Bar label="dense network" v={92} max={100} color={DIMT} text="92.0%" />
          <Bar label="winning ticket (rewind)" v={ticket} max={100} color={TEAL} text={`${ticket.toFixed(1)}%`} />
          <Bar label="same mask, random re-init" v={reinit} max={100} color={PINK} text={`${reinit.toFixed(1)}%`} />
        </div>
        <Readout items={[
          ["pruning rounds", `${rounds}`], ["weights remaining", `${(remain * 100).toFixed(1)}%`],
          ["ticket accuracy", `${ticket.toFixed(1)}%`], ["re-init accuracy", `${reinit.toFixed(1)}%`],
        ]} />
      </Stage>
      <Slider label="Pruning rounds (20% each)" value={rounds} min={0} max={16} step={1} onChange={setRounds} format={(v) => `${v.toFixed(0)}`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setRounds(0)}>Dense (0 rounds)</Btn>
        <Btn primary onClick={() => setRounds(8)}>8 rounds · 16.8% left</Btn>
        <Btn onClick={() => setRounds(16)}>16 rounds · 2.8% left</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Each round prunes the smallest-magnitude 20% of remaining weights, then rewinds survivors to their original initialization and retrains. At 8 rounds only 16.8% of weights remain yet the ticket holds 90.8% vs 92.0% dense — while the identical mask with fresh random weights drops to 79.9%. The winning ticket is the mask <em>and</em> the original initialization together. Push past ~6% remaining and even the ticket collapses.</p>
    </div>
  );
}

/* ---------------- 5. Gradient Noise & Critical Batch Size ---------------- */
const B_CRIT = 512;
function GradNoiseViz() {
  const [exp, setExp] = useState(5); // batch = 2^exp
  const B = 2 ** exp;
  const stepsFactor = 1 + B_CRIT / B;
  const speedup = (1 + B_CRIT / 32) / stepsFactor;
  const gradSd = Math.sqrt(32 / B);
  const lr = 0.1 * Math.min(B, B_CRIT) / 32;
  const W = 520; const H = 200;
  const sx = (e: number) => 34 + ((e - 3) / 10) * (W - 58);
  const sy = (v: number) => H - 28 - clamp(Math.log10(v), 0, 1.85) / 1.85 * (H - 58);
  const curve: [number, number][] = [];
  for (let i = 0; i <= 60; i++) { const e = 3 + (10 * i) / 60; curve.push([sx(e), sy(1 + B_CRIT / 2 ** e)]); }
  return (
    <div>
      <Stage label="Gradient noise and steps to target versus batch size">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <line x1={34} x2={W - 24} y1={sy(1)} y2={sy(1)} stroke={GRID} />
          <line x1={sx(9)} x2={sx(9)} y1={18} y2={sy(1)} stroke={ORANGE} strokeDasharray="4 4" />
          <path d={linePath(curve)} fill="none" stroke={YELLOW} strokeWidth={2.5} />
          <circle cx={sx(exp)} cy={sy(stepsFactor)} r={7} fill={YELLOW} stroke="#101826" strokeWidth={2} />
          <text x={sx(9) - 88} y={14} fontSize={11} fontFamily="monospace" fill={ORANGE}>critical batch ≈ 512</text>
          <text x={40} y={30} fontSize={11} fontFamily="monospace" fill={YELLOW}>— steps-to-target factor (log)</text>
          {[3, 5, 7, 9, 11, 13].map((e) => (
            <text key={e} x={sx(e) - 14} y={H - 8} fontSize={11} fontFamily="monospace" fill={DIMT}>B={2 ** e}</text>
          ))}
        </svg>
        <Readout items={[
          ["batch B", `${B}`], ["gradient sd (rel. B=32)", gradSd.toFixed(2)],
          ["steps factor", stepsFactor.toFixed(2)], ["speedup vs B=32", `${speedup.toFixed(1)}×`],
          ["linear-scaled LR", lr.toFixed(2)],
        ]} />
      </Stage>
      <Slider label="Batch size (log₂ scale)" value={exp} min={3} max={13} step={1} onChange={setExp} format={(v) => `B=${2 ** v}`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setExp(5)}>B = 32</Btn>
        <Btn primary onClick={() => setExp(9)}>B = 512 (critical)</Btn>
        <Btn onClick={() => setExp(13)}>B = 8192</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Gradient variance falls as 1/B, so doubling B halves noise variance but only cuts gradient sd by √2. Steps-to-target follows (1 + B<sub>crit</sub>/B): from B = 32 to 512 you gain 8.5× fewer steps, but 512 → 8192 (16× the compute per step) buys only 1.9× more. Past the critical batch size, extra examples mostly re-measure a gradient you already know — and linear LR scaling must stop there too.</p>
    </div>
  );
}

/* ---------------- 6. Curriculum Learning ---------------- */
const currAcc = (e: number, pacing: number) => 90 - 38 * Math.exp(-e / (8 - 3.5 * pacing));
const randAcc = (e: number) => 88 - 38 * Math.exp(-e / 8);
const currLoss = (e: number, pacing: number) => 2.2 * Math.exp(-e / (9 - 4 * pacing)) + 0.25;
const randLoss = (e: number) => 2.2 * Math.exp(-e / 9) + 0.3;
function CurriculumViz() {
  const [mode, setMode] = useState<"curr" | "rand">("curr");
  const [pacing, setPacing] = useState(0.8);
  const [epoch, setEpoch] = useState(20);
  const W = 520; const H = 200;
  const sx = (e: number) => 34 + (e / 30) * (W - 58);
  const sy = (a: number) => H - 28 - clamp((a - 45) / 50, 0, 1) * (H - 58);
  const curve = (f: (e: number) => number): [number, number][] => {
    const pts: [number, number][] = [];
    for (let e = 0; e <= 30; e++) pts.push([sx(e), sy(f(e))]);
    return pts;
  };
  // difficulty mix at current epoch under curriculum pacing
  const fullAt = Math.max(1, pacing * 25);
  const t = clamp(epoch / fullAt, 0, 1);
  const easy = 0.8 - 0.47 * t; const hard = 0.05 + 0.28 * t; const medium = 1 - easy - hard;
  const acc = mode === "curr" ? currAcc(epoch, pacing) : randAcc(epoch);
  const loss = mode === "curr" ? currLoss(epoch, pacing) : randLoss(epoch);
  return (
    <div>
      <Stage label="Curriculum pacing chart: accuracy during training">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <line x1={34} x2={W - 24} y1={sy(45)} y2={sy(45)} stroke={GRID} />
          <path d={linePath(curve(randAcc))} fill="none" stroke={DIMT} strokeWidth={mode === "rand" ? 3 : 1.8} strokeDasharray="5 4" />
          <path d={linePath(curve((e) => currAcc(e, pacing)))} fill="none" stroke={INDIGO} strokeWidth={mode === "curr" ? 3 : 1.8} />
          <line x1={sx(epoch)} x2={sx(epoch)} y1={18} y2={sy(45)} stroke={YELLOW} strokeDasharray="3 3" />
          <circle cx={sx(epoch)} cy={sy(acc)} r={7} fill={YELLOW} stroke="#101826" strokeWidth={2} />
          <text x={40} y={28} fontSize={11} fontFamily="monospace" fill={INDIGO}>— curriculum (easy → hard)</text>
          <text x={40} y={46} fontSize={11} fontFamily="monospace" fill={DIMT}>- - random order</text>
          <text x={sx(30) - 52} y={H - 8} fontSize={11} fontFamily="monospace" fill={DIMT}>epoch 30</text>
        </svg>
        <div className="space-y-2 mt-3">
          <Bar label="easy examples" v={easy * 100} max={100} color={GREEN} text={`${(easy * 100).toFixed(0)}%`} />
          <Bar label="medium examples" v={medium * 100} max={100} color={YELLOW} text={`${(medium * 100).toFixed(0)}%`} />
          <Bar label="hard examples" v={hard * 100} max={100} color={PINK} text={`${(hard * 100).toFixed(0)}%`} />
        </div>
        <Readout items={[
          ["mode", mode === "curr" ? "curriculum" : "random"], ["epoch", `${epoch}`],
          ["accuracy", `${acc.toFixed(1)}%`], ["loss", loss.toFixed(2)],
          ["vs other ordering", `${(currAcc(epoch, pacing) - randAcc(epoch)).toFixed(1)} pts`],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn primary={mode === "curr"} pressed={mode === "curr"} onClick={() => setMode("curr")}>Curriculum ordering</Btn>
        <Btn primary={mode === "rand"} pressed={mode === "rand"} onClick={() => setMode("rand")}>Random ordering</Btn>
      </div>
      <Slider label="Pacing (epochs to full data)" value={pacing} min={0.1} max={1} step={0.1} onChange={setPacing} format={(v) => `${Math.round(v * 25)} ep`} />
      <Slider label="Training epoch" value={epoch} min={0} max={30} step={1} onChange={setEpoch} format={(v) => `${v.toFixed(0)}`} />
      <p className="text-sm text-[var(--dim)] mt-2">The difficulty mix bars show what the curriculum feeds at the selected epoch: mostly easy examples first, hard ones phased in by the pacing schedule. At epoch 20 with pacing 0.8, curriculum accuracy is 89.2% (loss 0.32) vs 84.9% (loss 0.54) for random order on identical data — ordering alone is worth ~4 points here. Pace too fast and the curriculum degenerates to random; too slow and hard examples arrive too late to learn from.</p>
    </div>
  );
}

/* ---------------- 7. Dataset Distillation & Data Pruning ---------------- */
const pruneAcc = (f: number) => 92 - 12 * Math.exp(-f / 0.08);
const distillAcc = (f: number) => 92 - 9 * Math.exp(-f / 0.02);
function DataPruningViz() {
  const [logF, setLogF] = useState(-1); // keep fraction = 10^logF
  const f = 10 ** logF;
  const W = 520; const H = 200;
  const sx = (lf: number) => 34 + ((lf + 2) / 2) * (W - 58);
  const sy = (a: number) => H - 28 - clamp((a - 78) / 16, 0, 1) * (H - 58);
  const curve = (fn: (v: number) => number): [number, number][] => {
    const pts: [number, number][] = [];
    for (let i = 0; i <= 60; i++) { const lf = -2 + (2 * i) / 60; pts.push([sx(lf), sy(fn(10 ** lf))]); }
    return pts;
  };
  return (
    <div>
      <Stage label="Accuracy retained versus fraction of data kept: pruning versus distillation">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <line x1={34} x2={W - 24} y1={sy(78)} y2={sy(78)} stroke={GRID} />
          <path d={linePath(curve(pruneAcc))} fill="none" stroke={SKY} strokeWidth={2.5} />
          <path d={linePath(curve(distillAcc))} fill="none" stroke={INDIGO} strokeWidth={2.5} />
          <line x1={sx(logF)} x2={sx(logF)} y1={18} y2={sy(78)} stroke={YELLOW} strokeDasharray="3 3" />
          <circle cx={sx(logF)} cy={sy(pruneAcc(f))} r={6} fill={SKY} stroke="#101826" strokeWidth={2} />
          <circle cx={sx(logF)} cy={sy(distillAcc(f))} r={6} fill={INDIGO} stroke="#101826" strokeWidth={2} />
          <text x={40} y={28} fontSize={11} fontFamily="monospace" fill={INDIGO}>— distilled synthetic set</text>
          <text x={40} y={46} fontSize={11} fontFamily="monospace" fill={SKY}>— pruned real subset (coreset)</text>
          {[-2, -1, 0].map((lf) => (
            <text key={lf} x={sx(lf) - 16} y={H - 8} fontSize={11} fontFamily="monospace" fill={DIMT}>{10 ** lf * 100}%</text>
          ))}
        </svg>
        <Readout items={[
          ["keep fraction", `${(f * 100).toFixed(f < 0.1 ? 1 : 0)}%`],
          ["dataset size", `${Math.round(50000 * f).toLocaleString()} / 50,000`],
          ["pruned accuracy", `${pruneAcc(f).toFixed(1)}%`],
          ["distilled accuracy", `${distillAcc(f).toFixed(1)}%`],
          ["full-data accuracy", "92.0%"],
        ]} />
      </Stage>
      <Slider label="Keep fraction (log scale)" value={logF} min={-2} max={0} step={0.05} onChange={setLogF} format={(v) => `${(10 ** v * 100).toFixed(10 ** v < 0.1 ? 1 : 0)}%`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setLogF(-2)}>Keep 1%</Btn>
        <Btn primary onClick={() => setLogF(-1)}>Keep 10%</Btn>
        <Btn onClick={() => setLogF(Math.log10(0.5))}>Keep 50%</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Keeping the hardest/most-informative real examples (forgetting-score pruning) at 10% of the data retains 88.6% of the 92.0% full-data accuracy; a distilled synthetic set of the same size reaches 91.9%, because synthetic examples are optimized to carry training signal rather than merely selected. At 1% the gap widens (81.4% vs 86.5%) — but distillation itself is expensive to compute, and pruned subsets stay real, auditable data.</p>
    </div>
  );
}

/* ---------------- 8. Self-Distillation (Born-Again Networks) ---------------- */
const sdAcc = (g: number) => 94 - 6 * 0.72 ** g;
function SelfDistillViz() {
  const [gen, setGen] = useState(2);
  return (
    <div>
      <Stage label="Self-distillation accuracy by generation">
        <div className="flex items-end gap-3 h-[150px] px-2" aria-hidden="true">
          {[0, 1, 2, 3, 4, 5].map((g) => (
            <div key={g} className="flex-1 flex flex-col items-center gap-2 h-full justify-end">
              <span className="font-mono2 text-xs" style={{ color: g === gen ? YELLOW : DIMT }}>{sdAcc(g).toFixed(1)}%</span>
              <div className="w-full rounded-t-lg viz-move"
                style={{ height: `${((sdAcc(g) - 84) / 12) * 100}%`, background: g === gen ? YELLOW : INDIGO, opacity: g <= gen ? 1 : 0.3 }} />
              <span className="font-mono2 text-xs" style={{ color: DIMT }}>gen {g}</span>
            </div>
          ))}
        </div>
        <Readout items={[
          ["generation", `${gen}`], ["accuracy", `${sdAcc(gen).toFixed(2)}%`],
          ["gain vs gen 0", `+${(sdAcc(gen) - sdAcc(0)).toFixed(2)} pts`],
          ["next-gen gain", gen < 5 ? `+${(sdAcc(gen + 1) - sdAcc(gen)).toFixed(2)} pts` : "—"],
          ["teacher→student KL", `${(0.85 * 0.72 ** gen).toFixed(2)} nats`],
        ]} />
      </Stage>
      <Slider label="Generation" value={gen} min={0} max={5} step={1} onChange={setGen} format={(v) => `gen ${v.toFixed(0)}`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setGen(0)}>Gen 0 (hard labels)</Btn>
        <Btn primary onClick={() => setGen(2)}>Gen 2</Btn>
        <Btn onClick={() => setGen(5)}>Gen 5</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Each generation is the <em>same size</em> network retrained on the previous generation&apos;s softened outputs (dark knowledge) plus the true labels. Gen 0 scores 88.0%; gen 1 reaches 89.7%, gen 2 90.9%, and gains shrink geometrically toward a ~94% ceiling as teacher and student converge (KL → 0). The student beats its teacher because soft targets regularize training and carry class-similarity information hard labels lack.</p>
    </div>
  );
}

/* ---------------- 9. Test-Time Training ---------------- */
function TttViz() {
  const [shift, setShift] = useState(0.8);
  const [steps, setSteps] = useState(20);
  const base = 92 - 35 * shift ** 1.2;
  const ceiling = 92 - 4 * shift;
  const accAt = (s: number) => base + (ceiling - base) * (1 - Math.exp(-s / 12)) * 0.9;
  const W = 520; const H = 190;
  const sx = (s: number) => 34 + (s / 50) * (W - 58);
  const sy = (a: number) => H - 28 - clamp((a - 50) / 45, 0, 1) * (H - 58);
  const curve: [number, number][] = [];
  for (let s = 0; s <= 50; s += 2) curve.push([sx(s), sy(accAt(s))]);
  return (
    <div>
      <Stage label="Test-time training accuracy recovery under distribution shift">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <line x1={34} x2={W - 24} y1={sy(50)} y2={sy(50)} stroke={GRID} />
          <line x1={34} x2={W - 24} y1={sy(92)} y2={sy(92)} stroke={GREEN} strokeDasharray="4 4" opacity={0.7} />
          <path d={linePath(curve)} fill="none" stroke={INDIGO} strokeWidth={2.5} />
          <circle cx={sx(steps)} cy={sy(accAt(steps))} r={7} fill={YELLOW} stroke="#101826" strokeWidth={2} />
          <circle cx={sx(0)} cy={sy(base)} r={6} fill={PINK} />
          <text x={40} y={sy(92) - 6} fontSize={11} fontFamily="monospace" fill={GREEN}>source accuracy 92%</text>
          <text x={sx(50) - 120} y={H - 8} fontSize={11} fontFamily="monospace" fill={DIMT}>adaptation steps → 50</text>
        </svg>
        <div className="space-y-2 mt-3">
          <Bar label="shifted, no adaptation" v={base} max={100} color={PINK} text={`${base.toFixed(1)}%`} />
          <Bar label="after TTT adaptation" v={accAt(steps)} max={100} color={INDIGO} text={`${accAt(steps).toFixed(1)}%`} />
        </div>
        <Readout items={[
          ["shift severity", shift.toFixed(2)], ["adaptation steps", `${steps}`],
          ["accuracy", `${accAt(steps).toFixed(1)}%`],
          ["recovered", `+${(accAt(steps) - base).toFixed(1)} pts`],
        ]} />
      </Stage>
      <Slider label="Distribution shift severity" value={shift} min={0} max={1} step={0.05} onChange={setShift} format={(v) => v.toFixed(2)} />
      <Slider label="Adaptation steps at test time" value={steps} min={0} max={50} step={1} onChange={setSteps} format={(v) => `${v.toFixed(0)}`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => { setShift(0.8); setSteps(0); }}>Shifted, no TTT</Btn>
        <Btn primary onClick={() => { setShift(0.8); setSteps(20); }}>Shift 0.8 + 20 steps</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">At shift severity 0.8 accuracy collapses from 92.0% to 65.2% with no adaptation. TTT fine-tunes on a self-supervised auxiliary task (e.g. rotation prediction) using the unlabeled test inputs themselves: 10 steps recover to 77.2%, 20 steps to 82.4%, with diminishing returns after that. No test labels are used — the auxiliary task forces features back into alignment with the shifted distribution.</p>
    </div>
  );
}

/* ---------------- 10. Model Soups & WiSE-FT ---------------- */
const wiseId = (a: number) => 70 + 22 * a - 2 * a * a;
const wiseOod = (a: number) => 80 - 20 * a * a;
function WiseViz() {
  const [alpha, setAlpha] = useState(0.5);
  const W = 520; const H = 200;
  const sx = (a: number) => 34 + a * (W - 58);
  const sy = (v: number) => H - 28 - clamp((v - 55) / 40, 0, 1) * (H - 58);
  const curve = (f: (a: number) => number): [number, number][] => {
    const pts: [number, number][] = [];
    for (let i = 0; i <= 50; i++) { const a = i / 50; pts.push([sx(a), sy(f(a))]); }
    return pts;
  };
  const avg = (wiseId(alpha) + wiseOod(alpha)) / 2;
  return (
    <div>
      <Stage label="WiSE-FT interpolation between zero-shot and fine-tuned weights">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden="true">
          <line x1={34} x2={W - 24} y1={sy(55)} y2={sy(55)} stroke={GRID} />
          <path d={linePath(curve(wiseId))} fill="none" stroke={TEAL} strokeWidth={2.5} />
          <path d={linePath(curve(wiseOod))} fill="none" stroke={PINK} strokeWidth={2.5} />
          <path d={linePath(curve((a) => (wiseId(a) + wiseOod(a)) / 2))} fill="none" stroke={YELLOW} strokeWidth={2.5} strokeDasharray="5 4" />
          <line x1={sx(alpha)} x2={sx(alpha)} y1={18} y2={sy(55)} stroke={YELLOW} strokeDasharray="3 3" />
          <circle cx={sx(alpha)} cy={sy(wiseId(alpha))} r={6} fill={TEAL} stroke="#101826" strokeWidth={2} />
          <circle cx={sx(alpha)} cy={sy(wiseOod(alpha))} r={6} fill={PINK} stroke="#101826" strokeWidth={2} />
          <circle cx={sx(alpha)} cy={sy(avg)} r={6} fill={YELLOW} stroke="#101826" strokeWidth={2} />
          <text x={40} y={26} fontSize={11} fontFamily="monospace" fill={TEAL}>— in-distribution</text>
          <text x={40} y={44} fontSize={11} fontFamily="monospace" fill={PINK}>— out-of-distribution</text>
          <text x={40} y={62} fontSize={11} fontFamily="monospace" fill={YELLOW}>- - average</text>
          <text x={34} y={H - 8} fontSize={11} fontFamily="monospace" fill={DIMT}>α=0 zero-shot</text>
          <text x={W - 130} y={H - 8} fontSize={11} fontFamily="monospace" fill={DIMT}>α=1 fine-tuned</text>
        </svg>
        <Readout items={[
          ["α (toward fine-tuned)", alpha.toFixed(2)],
          ["ID accuracy", `${wiseId(alpha).toFixed(1)}%`],
          ["OOD accuracy", `${wiseOod(alpha).toFixed(1)}%`],
          ["average", `${avg.toFixed(1)}%`],
        ]} />
      </Stage>
      <Slider label="Interpolation α" value={alpha} min={0} max={1} step={0.05} onChange={setAlpha} format={(v) => v.toFixed(2)} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setAlpha(0)}>α = 0 zero-shot</Btn>
        <Btn primary onClick={() => setAlpha(0.5)}>α = 0.5 WiSE-FT</Btn>
        <Btn onClick={() => setAlpha(1)}>α = 1 fine-tuned</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">θ(α) = (1−α)·θ<sub>zero-shot</sub> + α·θ<sub>fine-tuned</sub>. Fine-tuning alone (α = 1) maximizes in-distribution accuracy (90.0%) but destroys robustness (OOD 60.0%). The midpoint α = 0.5 keeps most of both: ID 80.5%, OOD 75.0%, and the best average (77.8% vs 75.0% at either end). Model soups generalize this: averaging several fine-tuned models&apos; weights improves both axes at once, no extra inference cost.</p>
    </div>
  );
}

export const VIZ22: Record<string, () => React.ReactElement> = {
  "ml-sharpness-aware-minimization-sam": SamViz,
  "ml-loss-landscapes-flat-minima": FlatViz,
  "ml-double-descent": DoubleDescentViz,
  "ml-lottery-ticket-hypothesis": LotteryViz,
  "ml-gradient-noise-critical-batch-size": GradNoiseViz,
  "ai-curriculum-learning": CurriculumViz,
  "ai-dataset-distillation-data-pruning": DataPruningViz,
  "ai-self-distillation-born-again-networks": SelfDistillViz,
  "ai-test-time-training-ttt": TttViz,
  "ai-model-soups-wise-ft": WiseViz,
};
