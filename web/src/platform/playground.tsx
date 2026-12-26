"use client";

// "How a Neural Network Learns" — an original in-browser MLP playground
// inspired by TensorFlow Playground (playground.tensorflow.org): pick a
// dataset, engineer features, shape hidden layers, and watch the decision
// boundary morph as a tiny hand-rolled network trains with backpropagation.
import { useEffect, useMemo, useRef, useState } from "react";

type DatasetId = "xor" | "circles" | "clusters";
type ActId = "tanh" | "relu" | "sigmoid";
interface Pt { x: number; y: number; label: number; test: boolean }

function rng(seed: number) {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => (s = (s * 16807) % 2147483647) / 2147483647;
}
function makeData(kind: DatasetId, noise: number, seed: number): Pt[] {
  const rand = rng(seed * 7919 + kind.length * 131);
  const pts: Pt[] = [];
  const gauss = () => (rand() + rand() + rand() - 1.5) / 1.5;
  for (let i = 0; i < 220; i++) {
    let x = 0, y = 0, label = 0;
    if (kind === "xor") {
      x = rand() * 2 - 1; y = rand() * 2 - 1;
      label = (x > 0) !== (y > 0) ? 1 : 0;
      x += gauss() * noise * 0.35; y += gauss() * noise * 0.35;
    } else if (kind === "circles") {
      const inner = rand() < 0.45;
      const a = rand() * Math.PI * 2;
      const r = inner ? rand() * 0.42 : 0.68 + rand() * 0.3;
      x = Math.cos(a) * r + gauss() * noise * 0.22;
      y = Math.sin(a) * r + gauss() * noise * 0.22;
      label = inner ? 1 : 0;
    } else {
      label = rand() < 0.5 ? 1 : 0;
      const cx = label ? 0.45 : -0.45, cy = label ? 0.4 : -0.4;
      x = cx + gauss() * (0.32 + noise * 0.3);
      y = cy + gauss() * (0.32 + noise * 0.3);
    }
    pts.push({ x: Math.max(-1.15, Math.min(1.15, x)), y: Math.max(-1.15, Math.min(1.15, y)), label, test: i % 5 === 0 });
  }
  return pts;
}

const FEATURES = [
  { id: "x", label: "x₁", f: (x: number, _y: number) => x },
  { id: "y", label: "x₂", f: (_x: number, y: number) => y },
  { id: "x2", label: "x₁²", f: (x: number, _y: number) => x * x },
  { id: "y2", label: "x₂²", f: (_x: number, y: number) => y * y },
  { id: "xy", label: "x₁x₂", f: (x: number, y: number) => x * y },
] as const;
type FeatureId = typeof FEATURES[number]["id"];

const ACT: Record<ActId, { f: (z: number) => number; d: (a: number) => number }> = {
  tanh: { f: Math.tanh, d: (a) => 1 - a * a },
  relu: { f: (z) => Math.max(0, z), d: (a) => (a > 0 ? 1 : 0) },
  sigmoid: { f: (z) => 1 / (1 + Math.exp(-z)), d: (a) => a * (1 - a) },
};

interface Net { sizes: number[]; W: number[][][]; B: number[][] }
function initNet(sizes: number[], seed: number): Net {
  const rand = rng(seed * 104729 + sizes.join("").length * 17 + sizes.reduce((s, v) => s + v, 0));
  const W: number[][][] = [], B: number[][] = [];
  for (let l = 1; l < sizes.length; l++) {
    const scale = Math.sqrt(2 / (sizes[l - 1] as number));
    W.push(Array.from({ length: sizes[l] as number }, () =>
      Array.from({ length: sizes[l - 1] as number }, () => (rand() * 2 - 1) * scale)));
    B.push(Array(sizes[l]).fill(0));
  }
  return { sizes, W, B };
}
function forward(net: Net, input: number[], act: ActId): number[][] {
  const acts: number[][] = [input];
  for (let l = 0; l < net.W.length; l++) {
    const prev = acts[l] as number[];
    const isOut = l === net.W.length - 1;
    acts.push((net.W[l] as number[][]).map((row, j) => {
      const z = row.reduce((s, w, i) => s + w * (prev[i] as number), net.B[l]?.[j] ?? 0);
      return isOut ? 1 / (1 + Math.exp(-z)) : ACT[act].f(z);
    }));
  }
  return acts;
}
function trainSteps(net: Net, data: Pt[], feats: FeatureId[], act: ActId, lr: number, steps: number) {
  const featFns = FEATURES.filter((f) => feats.includes(f.id));
  const train = data.filter((p) => !p.test);
  for (let s = 0; s < steps; s++) {
    const gW = net.W.map((layer) => layer.map((row) => row.map(() => 0)));
    const gB = net.B.map((layer) => layer.map(() => 0));
    for (const p of train) {
      const input = featFns.map((f) => f.f(p.x, p.y));
      const acts = forward(net, input, act);
      let delta = [(acts[acts.length - 1]?.[0] ?? 0) - p.label];
      for (let l = net.W.length - 1; l >= 0; l--) {
        const prev = acts[l] as number[];
        for (let j = 0; j < delta.length; j++) {
          (gB[l] as number[])[j] = ((gB[l] as number[])[j] ?? 0) + (delta[j] as number);
          for (let i = 0; i < prev.length; i++) {
            const row = (gW[l] as number[][])[j] as number[];
            row[i] = (row[i] ?? 0) + (delta[j] as number) * (prev[i] as number);
          }
        }
        if (l > 0) {
          const next: number[] = [];
          for (let i = 0; i < prev.length; i++) {
            let sum = 0;
            for (let j = 0; j < delta.length; j++) sum += (delta[j] as number) * ((net.W[l] as number[][])[j]?.[i] ?? 0);
            next.push(sum * ACT[act].d(prev[i] as number));
          }
          delta = next;
        }
      }
    }
    const n = train.length;
    for (let l = 0; l < net.W.length; l++) {
      for (let j = 0; j < (net.W[l] as number[][]).length; j++) {
        (net.B[l] as number[])[j] = ((net.B[l] as number[])[j] ?? 0) - lr * (((gB[l] as number[])[j] ?? 0) / n);
        const row = (net.W[l] as number[][])[j] as number[];
        for (let i = 0; i < row.length; i++) row[i] = (row[i] ?? 0) - lr * (((gW[l] as number[][])[j]?.[i] ?? 0) / n);
      }
    }
  }
}
function lossOf(net: Net, data: Pt[], feats: FeatureId[], act: ActId, test: boolean): number {
  const featFns = FEATURES.filter((f) => feats.includes(f.id));
  const pts = data.filter((p) => p.test === test);
  let sum = 0;
  for (const p of pts) {
    const out = forward(net, featFns.map((f) => f.f(p.x, p.y)), act);
    const yhat = Math.min(0.999, Math.max(0.001, out[out.length - 1]?.[0] ?? 0.5));
    sum += -(p.label * Math.log(yhat) + (1 - p.label) * Math.log(1 - yhat));
  }
  return sum / Math.max(1, pts.length);
}

export function NeuralPlayground({ goHash }: { goHash: (h: string) => void }) {
  const [dataset, setDataset] = useState<DatasetId>("xor");
  const [noise, setNoise] = useState(0.25);
  const [feats, setFeats] = useState<FeatureId[]>(["x", "y", "x2", "y2"]);
  const [hidden, setHidden] = useState<number[]>([5, 2]);
  const [act, setAct] = useState<ActId>("tanh");
  const [lr, setLr] = useState(0.6);
  const [epoch, setEpoch] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [seed, setSeed] = useState(7);
  const [hoverNeuron, setHoverNeuron] = useState<{ layer: number; idx: number } | null>(null);
  const [lossHist, setLossHist] = useState<{ train: number; test: number }[]>([]);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const miniRef = useRef<HTMLCanvasElement>(null);

  const data = useMemo(() => makeData(dataset, noise, seed), [dataset, noise, seed]);
  const sizes = useMemo(() => [Math.max(1, feats.length), ...hidden, 1], [feats, hidden]);
  const netRef = useRef<Net>(initNet(sizes, seed));
  const [, setTick] = useState(0);

  const reset = (nextSeed = seed) => {
    netRef.current = initNet(sizes, nextSeed);
    setEpoch(0); setLossHist([]); setPlaying(false); setTick((t) => t + 1);
  };
  // Re-init when architecture/features/dataset change.
  const archKey = `${dataset}|${feats.join(",")}|${hidden.join(",")}|${act}|${seed}`;
  const archRef = useRef(archKey);
  useEffect(() => {
    if (archRef.current !== archKey) { archRef.current = archKey; reset(); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [archKey]);

  const stepEpochs = (n: number) => {
    trainSteps(netRef.current, data, feats, act, lr, n * 14);
    setEpoch((e) => e + n);
    setLossHist((h) => [...h.slice(-119), {
      train: lossOf(netRef.current, data, feats, act, false),
      test: lossOf(netRef.current, data, feats, act, true),
    }]);
    setTick((t) => t + 1);
  };
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => stepEpochs(2), 60);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, data, feats, act, lr]);

  // Decision boundary canvas.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const G = 56, cell = canvas.width / G;
    const featFns = FEATURES.filter((f) => feats.includes(f.id));
    for (let gy = 0; gy < G; gy++) {
      for (let gx = 0; gx < G; gx++) {
        const x = (gx / (G - 1)) * 2.3 - 1.15;
        const y = 1.15 - (gy / (G - 1)) * 2.3;
        const out = forward(netRef.current, featFns.map((f) => f.f(x, y)), act);
        const p = out[out.length - 1]?.[0] ?? 0.5;
        const conf = Math.abs(p - 0.5) * 2;
        ctx.fillStyle = p >= 0.5
          ? `rgba(45,212,191,${0.12 + conf * 0.55})`
          : `rgba(244,114,182,${0.12 + conf * 0.55})`;
        ctx.fillRect(gx * cell, gy * cell, cell + 1, cell + 1);
      }
    }
    for (const pt of data) {
      const cx = ((pt.x + 1.15) / 2.3) * canvas.width;
      const cy = ((1.15 - pt.y) / 2.3) * canvas.height;
      ctx.beginPath();
      ctx.arc(cx, cy, pt.test ? 3.4 : 4.2, 0, Math.PI * 2);
      ctx.fillStyle = pt.label ? "#2dd4bf" : "#f472b6";
      ctx.fill();
      ctx.lineWidth = pt.test ? 1.6 : 1;
      ctx.strokeStyle = pt.test ? "#ffffff" : "rgba(16,24,38,0.8)";
      ctx.stroke();
    }
  });

  // Hovered neuron activation pattern.
  useEffect(() => {
    const canvas = miniRef.current;
    if (!canvas || !hoverNeuron) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const G = 28, cell = canvas.width / G;
    const featFns = FEATURES.filter((f) => feats.includes(f.id));
    for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++) {
      const x = (gx / (G - 1)) * 2.3 - 1.15, y = 1.15 - (gy / (G - 1)) * 2.3;
      const acts = forward(netRef.current, featFns.map((f) => f.f(x, y)), act);
      const v = acts[hoverNeuron.layer + 1]?.[hoverNeuron.idx] ?? 0;
      const norm = act === "tanh" ? (v + 1) / 2 : Math.min(1, Math.abs(v));
      ctx.fillStyle = `rgba(167,155,255,${0.08 + norm * 0.85})`;
      ctx.fillRect(gx * cell, gy * cell, cell + 1, cell + 1);
    }
  });

  const trainLoss = lossHist[lossHist.length - 1]?.train ?? lossOf(netRef.current, data, feats, act, false);
  const testLoss = lossHist[lossHist.length - 1]?.test ?? lossOf(netRef.current, data, feats, act, true);
  const caption =
    dataset === "xor" && hidden.length === 0
      ? "No hidden layer: a single neuron draws one straight boundary — XOR is impossible for it. Add a hidden layer."
      : dataset === "xor"
        ? "XOR needs non-linearity: hidden neurons (helped by x₁², x₂² features) carve the four quadrants apart. Watch the boundary bend as loss falls."
        : dataset === "circles"
          ? "Rings need a curved boundary — hidden units combine into a circle detector; x₁² + x₂² makes radius explicit."
          : "Two clusters are nearly linearly separable — even a small network fits quickly; too much capacity + noise starts memorizing.";

  const maxLoss = Math.max(0.8, ...lossHist.map((h) => Math.max(h.train, h.test)));
  const lossPath = (key: "train" | "test") => lossHist.map((h, i) =>
    `${(i / Math.max(1, lossHist.length - 1)) * 260},${64 - (h[key] / maxLoss) * 58}`).join(" ");

  // Network diagram geometry.
  const colX = sizes.map((_, i) => 60 + i * (420 / Math.max(1, sizes.length - 1)));
  const nodeY = (count: number, idx: number) => 150 + (idx - (count - 1) / 2) * Math.min(52, 240 / Math.max(1, count));

  return (
    <div>
      <nav aria-label="Breadcrumb" className="flex flex-wrap items-center gap-1.5 text-sm text-[var(--dim)]">
        <button type="button" className="underline-offset-2 hover:underline min-h-[36px] px-1 font-medium text-[var(--text)]" onClick={() => goHash("#/")}>Dashboard</button>
        <span aria-hidden>/</span>
        <button type="button" className="underline-offset-2 hover:underline min-h-[36px] px-1 font-medium text-[var(--text)]" onClick={() => goHash("#/how")}>How Things Work</button>
        <span aria-hidden>/</span><span aria-current="page" className="px-1 font-medium">How a Neural Network Learns</span>
      </nav>
      <header className="mt-4 max-w-[840px]">
        <p className="font-mono2 text-xs uppercase tracking-[0.18em] text-[var(--accent-ai)]">Interactive playground · trains live in your browser</p>
        <h1 className="font-display text-4xl sm:text-5xl font-semibold leading-[1.08] mt-2">How a Neural Network Learns</h1>
        <p className="text-[var(--dim)] leading-relaxed mt-3">
          Shape the network, engineer features, press play — and watch backpropagation bend the decision
          boundary until the classes separate. Inspired by{" "}
          <a href="https://playground.tensorflow.org" target="_blank" rel="noreferrer" className="underline underline-offset-2 font-medium text-[var(--accent-ai)]">
            TensorFlow Playground ↗
          </a>{" "}— this implementation is original, a tiny MLP trained in TypeScript on this page.
        </p>
      </header>

      <div className="grid lg:grid-cols-[1fr_1.15fr] gap-5 mt-7 items-start">
        <section aria-label="Decision boundary" className="rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-4 sm:p-5 shadow-xl">
          <div className="flex flex-wrap gap-x-5 gap-y-1 font-mono2 text-sm" aria-live="polite">
            <span>epoch <strong style={{ color: "#f2c14e" }}>{epoch}</strong></span>
            <span>train loss <strong style={{ color: "#2dd4bf" }}>{trainLoss.toFixed(3)}</strong></span>
            <span>test loss <strong style={{ color: "#f472b6" }}>{testLoss.toFixed(3)}</strong></span>
          </div>
          <canvas ref={canvasRef} width={448} height={448} className="w-full h-auto rounded-2xl mt-3"
            role="img" aria-label={`Decision boundary after ${epoch} epochs, train loss ${trainLoss.toFixed(3)}`} />
          <p className="font-mono2 text-xs text-white/55 mt-2">teal region → class 1 · pink region → class 0 · white-ringed dots = held-out test points</p>
          <div className="flex flex-wrap gap-2 mt-4">
            <button type="button" onClick={() => setPlaying((p) => !p)}
              className="px-6 py-3 rounded-full bg-[#f2c14e] text-[#101826] font-bold min-h-[48px] card-hover">
              {playing ? "⏸ Pause training" : "▶ Play training"}
            </button>
            <button type="button" onClick={() => stepEpochs(1)} className="px-5 py-3 rounded-full border border-white/25 font-medium min-h-[48px]">Step 1 epoch</button>
            <button type="button" onClick={() => reset()} className="px-5 py-3 rounded-full border border-white/25 font-medium min-h-[48px]">Reset weights</button>
            <button type="button" onClick={() => { const s = seed + 1; setSeed(s); }} className="px-5 py-3 rounded-full border border-white/25 font-medium min-h-[48px]">New data</button>
          </div>
          {lossHist.length > 1 && (
            <div className="mt-4">
              <p className="font-mono2 text-[11px] uppercase tracking-[0.14em] text-white/50">Loss curve — train (teal) vs test (pink)</p>
              <svg viewBox="0 0 260 70" className="w-full h-auto mt-1" aria-hidden>
                <polyline points={lossPath("train")} fill="none" stroke="#2dd4bf" strokeWidth={2.5} />
                <polyline points={lossPath("test")} fill="none" stroke="#f472b6" strokeWidth={2.5} />
              </svg>
            </div>
          )}
          <p className="leading-relaxed mt-3 text-white/80" aria-live="polite">{caption}</p>
        </section>

        <div className="space-y-4">
          <section aria-label="Network diagram" className="rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-4 sm:p-5 shadow-xl overflow-x-auto">
            <p className="font-mono2 text-[11px] uppercase tracking-[0.16em] text-white/50">
              Network {sizes.join(" → ")} · line thickness = |weight| · teal + / pink − · hover a neuron
            </p>
            <svg viewBox="0 0 540 300" className="w-full h-auto min-w-[420px]" role="group" aria-label="Neural network diagram">
              {netRef.current.W.map((layer, l) => layer.map((row, j) => row.map((w, i) => (
                <line key={`${l}-${j}-${i}`} x1={colX[l]} y1={nodeY(sizes[l] as number, i)}
                  x2={colX[l + 1]} y2={nodeY(sizes[l + 1] as number, j)}
                  stroke={w >= 0 ? "#2dd4bf" : "#f472b6"}
                  strokeWidth={Math.min(5, 0.6 + Math.abs(w) * 1.6)} opacity={0.35 + Math.min(0.6, Math.abs(w) * 0.35)} />
              ))))}
              {sizes.map((count, l) => Array.from({ length: count }, (_, idx) => {
                const isHover = hoverNeuron?.layer === l - 1 && hoverNeuron?.idx === idx;
                return (
                  <g key={`${l}-${idx}`}
                    onMouseEnter={() => l > 0 && setHoverNeuron({ layer: l - 1, idx })}
                    onMouseLeave={() => setHoverNeuron(null)}
                    style={{ cursor: l > 0 ? "pointer" : "default" }}>
                    <circle cx={colX[l]} cy={nodeY(count, idx)} r={isHover ? 17 : 14}
                      fill={l === 0 ? "#1e222b" : l === sizes.length - 1 ? "#f2c14e" : "#a79bff"}
                      stroke={isHover ? "#fff" : "#101826"} strokeWidth={2} style={{ transition: "r .2s" }} />
                    {l === 0 && <text x={colX[l]} y={nodeY(count, idx) + 4} fill="#eef0f3" fontSize={11} textAnchor="middle" fontFamily="monospace">
                      {FEATURES.filter((f) => feats.includes(f.id))[idx]?.label ?? ""}
                    </text>}
                  </g>
                );
              }))}
              {sizes.map((_, l) => (
                <text key={l} x={colX[l]} y={292} fill="rgba(238,240,243,0.55)" fontSize={11} textAnchor="middle" fontFamily="monospace">
                  {l === 0 ? "features" : l === sizes.length - 1 ? "output" : `hidden ${l}`}
                </text>
              ))}
            </svg>
            {hoverNeuron && (
              <div className="flex items-center gap-4 mt-2" aria-live="polite">
                <canvas ref={miniRef} width={112} height={112} className="rounded-xl shrink-0" role="img"
                  aria-label="Hovered neuron activation pattern" />
                <p className="text-sm text-white/75 leading-relaxed">
                  <strong className="text-white">Hidden layer {hoverNeuron.layer + 1}, neuron {hoverNeuron.idx + 1}</strong> —
                  its activation over the whole input space. Bright = strongly firing. Each neuron carves one
                  soft half-plane/curve; together they compose the boundary.
                </p>
              </div>
            )}
          </section>

          <section aria-label="Playground controls" className="rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-5 shadow-sm space-y-5">
            <div>
              <h2 className="font-mono2 text-xs uppercase tracking-[0.16em] text-[var(--dim)]">Dataset</h2>
              <div className="flex flex-wrap gap-2 mt-2" role="group" aria-label="Dataset">
                {([["xor", "XOR"], ["circles", "Circles / rings"], ["clusters", "Two clusters"]] as [DatasetId, string][]).map(([d, label]) => (
                  <button key={d} type="button" aria-pressed={dataset === d} onClick={() => setDataset(d)}
                    className={`px-4 py-2 rounded-full font-medium min-h-[40px] ${dataset === d ? "bg-[var(--accent-ai)] text-white" : "border border-[var(--border)]"}`}>{label}</button>
                ))}
              </div>
              <label className="flex items-center gap-3 text-sm mt-3 min-h-[40px]">
                <span className="w-24 shrink-0 text-[var(--dim)]">Noise</span>
                <input aria-label="Noise" type="range" className="flex-1" min={0} max={1} step={0.05} value={noise}
                  onChange={(e) => setNoise(Number(e.target.value))} />
                <span className="font-mono2 w-12 text-right">{noise.toFixed(2)}</span>
              </label>
            </div>
            <div>
              <h2 className="font-mono2 text-xs uppercase tracking-[0.16em] text-[var(--dim)]">Input features (feature engineering)</h2>
              <div className="flex flex-wrap gap-2 mt-2" role="group" aria-label="Input features">
                {FEATURES.map((f) => {
                  const on = feats.includes(f.id);
                  return (
                    <button key={f.id} type="button" aria-pressed={on}
                      onClick={() => setFeats((prev) => on ? (prev.length > 1 ? prev.filter((x) => x !== f.id) : prev) : [...prev, f.id])}
                      className={`px-4 py-2 rounded-full font-mono2 font-medium min-h-[40px] ${on ? "bg-[var(--accent)] text-[var(--on-accent)]" : "border border-[var(--border)] text-[var(--dim)]"}`}>
                      {f.label}
                    </button>
                  );
                })}
              </div>
            </div>
            <div>
              <h2 className="font-mono2 text-xs uppercase tracking-[0.16em] text-[var(--dim)]">Hidden layers</h2>
              <div className="flex flex-wrap items-center gap-3 mt-2">
                {hidden.map((count, li) => (
                  <span key={li} className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border)] px-2 py-1">
                    <button type="button" aria-label={`Remove neuron from hidden layer ${li + 1}`}
                      disabled={count <= 1} onClick={() => setHidden(hidden.map((c, i) => i === li ? c - 1 : c))}
                      className="w-9 h-9 rounded-full border border-[var(--border)] font-bold disabled:opacity-40">−</button>
                    <span className="font-mono2 text-sm min-w-[64px] text-center">{count} neurons</span>
                    <button type="button" aria-label={`Add neuron to hidden layer ${li + 1}`}
                      disabled={count >= 8} onClick={() => setHidden(hidden.map((c, i) => i === li ? c + 1 : c))}
                      className="w-9 h-9 rounded-full border border-[var(--border)] font-bold disabled:opacity-40">+</button>
                    <button type="button" aria-label={`Remove hidden layer ${li + 1}`}
                      onClick={() => setHidden(hidden.filter((_, i) => i !== li))}
                      className="w-9 h-9 rounded-full text-[#b42318] font-bold">✕</button>
                  </span>
                ))}
                {hidden.length < 4 && (
                  <button type="button" onClick={() => setHidden([...hidden, 3])}
                    className="px-4 py-2.5 rounded-full border-2 border-dashed border-[var(--border)] font-medium min-h-[44px]">
                    + Add hidden layer
                  </button>
                )}
                {hidden.length === 0 && <span className="text-sm text-[#b42318] font-medium">No hidden layer — try XOR now, then add one back.</span>}
              </div>
            </div>
            <div className="grid sm:grid-cols-2 gap-4">
              <div>
                <h2 className="font-mono2 text-xs uppercase tracking-[0.16em] text-[var(--dim)]">Activation</h2>
                <div className="flex flex-wrap gap-2 mt-2" role="group" aria-label="Activation function">
                  {(["tanh", "relu", "sigmoid"] as ActId[]).map((a) => (
                    <button key={a} type="button" aria-pressed={act === a} onClick={() => setAct(a)}
                      className={`px-4 py-2 rounded-full font-medium min-h-[40px] capitalize ${act === a ? "bg-[var(--accent-ai)] text-white" : "border border-[var(--border)]"}`}>{a}</button>
                  ))}
                </div>
              </div>
              <label className="block">
                <span className="font-mono2 text-xs uppercase tracking-[0.16em] text-[var(--dim)]">Learning rate</span>
                <span className="flex items-center gap-3 mt-2 min-h-[40px]">
                  <input aria-label="Learning rate" type="range" className="flex-1" min={0.03} max={1.5} step={0.01} value={lr}
                    onChange={(e) => setLr(Number(e.target.value))} />
                  <span className="font-mono2 w-12 text-right">{lr.toFixed(2)}</span>
                </span>
              </label>
            </div>
            <p className="text-sm text-[var(--dim)] leading-relaxed">
              Starting config mirrors the reference link: XOR · tanh · hidden layers 5,2 · features x₁, x₂, x₁², x₂².
              Changing dataset, features or architecture re-initializes weights — then press Play and watch loss fall.
              Related subtopics:{" "}
              <button type="button" className="underline underline-offset-2 font-medium min-h-[36px]" onClick={() => goHash("#/topic/ai-neuron")}>Neuron & Activations</button>,{" "}
              <button type="button" className="underline underline-offset-2 font-medium min-h-[36px]" onClick={() => goHash("#/topic/ai-backpropagation")}>Backpropagation</button>.
            </p>
          </section>
        </div>
      </div>
    </div>
  );
}
