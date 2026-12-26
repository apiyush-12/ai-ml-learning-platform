"use client";

// Batch 25 interactive visualizations (foundations). Real computation:
// threshold learning on spam data, rule-vs-learned accuracy under distribution
// shift, k-NN supervised classification, k-means unsupervised clustering,
// regression vs classification on the same data, a vacuum-agent simulation,
// nested AI/ML/DL/GenAI task classification, narrow-vs-general capability
// model, BFS/DFS graph search, and weighted A* on a grid.
import { useMemo, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";
const GREEN = "#34d399"; const SKY = "#7dd3fc"; const ORANGE = "#fb923c"; const RED = "#f87171";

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
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

/* 1 ─ What is Machine Learning: learn a spam threshold from examples */
const SPAM_TRAIN: [number, number][] = [[0,0],[5,1],[1,0],[4,1],[2,0],[6,1],[1,0],[3,1],[2,0],[7,1],[0,0],[4,0],[3,0],[5,1],[2,1],[6,1],[1,0],[4,1],[3,0],[8,1],[2,0],[5,1],[0,0],[7,1]];
const SPAM_TEST: [number, number][] = [[0,0],[1,0],[2,0],[3,0],[2,0],[1,0],[4,1],[5,1],[3,1],[6,1],[4,0],[7,1]];
function WhatIsMlViz() {
  const [t, setT] = useState(2.5);
  const acc = (d: [number, number][]) => d.filter(([x, y]) => (x > t ? 1 : 0) === y).length / d.length;
  const best = useMemo(() => {
    let bt = 0, ba = -1;
    for (let c = -0.5; c <= 8.5; c += 1) { // midpoints between integer counts
      const a = SPAM_TRAIN.filter(([x, y]) => (x > c ? 1 : 0) === y).length / SPAM_TRAIN.length;
      if (a > ba) { ba = a; bt = c; }
    }
    return { bt, ba };
  }, []);
  const X = (x: number) => 30 + x * 62;
  return (
    <div>
      <Stage label="Spam emails plotted by exclamation count, with a movable decision threshold">
        <svg viewBox="0 0 560 210" className="w-full h-auto">
          {[0,1,2,3,4,5,6,7,8].map((x) => (
            <g key={x}><line x1={X(x)} y1={20} x2={X(x)} y2={170} stroke={GRID} />
            <text x={X(x)} y={190} textAnchor="middle" fontSize="12" fill={DIMT}>{x}</text></g>
          ))}
          <text x={280} y={206} textAnchor="middle" fontSize="11" fill={DIMT}>exclamation marks in email →</text>
          {SPAM_TRAIN.map(([x, y], i) => (
            <circle key={i} cx={X(x) + ((i * 37) % 17) - 8} cy={y ? 55 + ((i * 23) % 40) : 120 + ((i * 29) % 40)}
              r={6} fill={y ? PINK : TEAL} opacity={0.9} />
          ))}
          <text x={36} y={40} fontSize="12" fill={PINK}>spam (label 1)</text>
          <text x={36} y={112} fontSize="12" fill={TEAL}>not spam (label 0)</text>
          <line x1={X(t)} y1={14} x2={X(t)} y2={172} stroke={YELLOW} strokeWidth={3} strokeDasharray="6 4" />
          <text x={X(t)} y={12} textAnchor="middle" fontSize="12" fill={YELLOW}>threshold {t.toFixed(1)}</text>
        </svg>
        <div className="space-y-2 mt-2">
          <Bar label="train accuracy" v={acc(SPAM_TRAIN)} max={1} color={TEAL} text={`${pct(acc(SPAM_TRAIN))} (24 emails)`} />
          <Bar label="test accuracy" v={acc(SPAM_TEST)} max={1} color={SKY} text={`${pct(acc(SPAM_TEST))} (12 unseen)`} />
        </div>
        <Readout items={[["rule", `spam if exclamations > ${t.toFixed(1)}`], ["best train threshold", `${best.bt.toFixed(1)} → ${pct(best.ba)}`]]} />
      </Stage>
      <Slider label="Decision threshold" value={t} min={-0.5} max={8.5} step={0.5} onChange={setT} format={(v) => v.toFixed(1)} />
      <p className="text-sm text-[var(--dim)]">Nobody wrote this rule by hand — training searches thresholds and keeps the one that best fits labelled examples. Drag it and watch train vs unseen-test accuracy.</p>
    </div>
  );
}

/* 2 ─ Traditional Programming vs ML: fixed rule vs retrained model under shift */
function bestThreshold(d: [number, number][]): number {
  const xs = [...new Set(d.map(([x]) => x))].sort((a, b) => a - b);
  const cand = [(xs[0] ?? 0) - 0.5, ...xs.slice(1).map((x, i) => ((xs[i] ?? 0) + x) / 2), (xs[xs.length - 1] ?? 0) + 0.5];
  let bt = cand[0] ?? 0, be = Infinity;
  for (const c of cand) {
    const e = d.filter(([x, y]) => (x > c ? 1 : 0) !== y).length;
    if (e < be) { be = e; bt = c; }
  }
  return bt;
}
function TraditionalVsMlViz() {
  const [shift, setShift] = useState(0);
  const legit = [0,1,1,2,2,3,1,0,2,3], spam = [3,4,5,4,6,5,7,4,3,6];
  const legitT = [0,2,1,3,2,1,0,2,3,1], spamT = [4,5,3,6,4,7,5,3,6,4];
  const train: [number, number][] = [...legit.map((x): [number, number] => [x + shift, 0]), ...spam.map((x): [number, number] => [x + shift, 1])];
  const test: [number, number][] = [...legitT.map((x): [number, number] => [x + shift, 0]), ...spamT.map((x): [number, number] => [x + shift, 1])];
  const learned = bestThreshold(train);
  const accAt = (t: number) => test.filter(([x, y]) => (x > t ? 1 : 0) === y).length / test.length;
  return (
    <div>
      <Stage label="Fixed hand-written rule versus retrained model as email style shifts">
        <div className="space-y-3 py-2">
          <Bar label="hand rule: > 3" v={accAt(3)} max={1} color={ORANGE} text={pct(accAt(3))} />
          <Bar label={`retrained: > ${learned.toFixed(1)}`} v={accAt(learned)} max={1} color={TEAL} text={pct(accAt(learned))} />
        </div>
        <Readout items={[["style shift", `+${shift} exclamations for everyone`], ["rule accuracy", pct(accAt(3))], ["retrained accuracy", pct(accAt(learned))]]} />
        <p className="text-sm mt-3" style={{ color: DIMT }}>Everyone starts writing more excited emails (+shift). The hand-written rule never changes; the ML model is retrained on fresh labelled examples and its threshold moves with the data.</p>
      </Stage>
      <Slider label="Distribution shift" value={shift} min={0} max={3} step={1} onChange={setShift} format={(v) => `+${v}`} />
    </div>
  );
}

/* 3 ─ Supervised Learning: k-NN on labelled points */
const SUP: [number, number, number][] = [
  [2,3,0],[3,2,0],[2,4,0],[4,3,0],[3,5,0],[1,3,0],[6,4,0],
  [7,8,1],[8,7,1],[6,8,1],[9,9,1],[7,6,1],[8,9,1],[4,7,1],
];
function SupervisedViz() {
  const [k, setK] = useState(3);
  const [qx, setQx] = useState(5);
  const q: [number, number] = [qx, 5];
  const sorted = SUP.map(([x, y, c]) => ({ x, y, c, d: Math.hypot(x - q[0], y - q[1]) })).sort((a, b) => a.d - b.d);
  const neigh = sorted.slice(0, k);
  const votes1 = neigh.filter((n) => n.c === 1).length;
  const pred = votes1 > k / 2 ? 1 : 0;
  const loo = SUP.filter(([x, y, c], i) => {
    const ds = SUP.filter((_, j) => j !== i).map(([a, b, cc]) => ({ cc, d: Math.hypot(a - x, b - y) })).sort((a, b) => a.d - b.d);
    const v = ds.slice(0, k).filter((n) => n.cc === 1).length;
    return (v > k / 2 ? 1 : 0) === c;
  }).length / SUP.length;
  const X = (x: number) => 40 + x * 52, Y = (y: number) => 250 - y * 24;
  return (
    <div>
      <Stage label="Labelled training points and a query point classified by its k nearest neighbours">
        <svg viewBox="0 0 560 270" className="w-full h-auto">
          {neigh.map((n, i) => <line key={i} x1={X(q[0])} y1={Y(q[1])} x2={X(n.x)} y2={Y(n.y)} stroke={YELLOW} strokeWidth={1.5} opacity={0.7} />)}
          {SUP.map(([x, y, c], i) => <circle key={i} cx={X(x)} cy={Y(y)} r={8} fill={c ? PINK : TEAL} />)}
          <circle cx={X(q[0])} cy={Y(q[1])} r={11} fill="none" stroke={YELLOW} strokeWidth={3} />
          <text x={X(q[0])} y={Y(q[1]) - 18} textAnchor="middle" fontSize="13" fill={YELLOW}>query ?</text>
          <text x={44} y={26} fontSize="12" fill={TEAL}>● class 0 (labelled)</text>
          <text x={44} y={46} fontSize="12" fill={PINK}>● class 1 (labelled)</text>
        </svg>
        <Readout items={[["k", `${k}`], ["votes", `${k - votes1} vs ${votes1}`], ["prediction", `class ${pred}`], ["leave-one-out acc", pct(loo)]]} />
      </Stage>
      <Slider label="Neighbours k" value={k} min={1} max={7} step={2} onChange={setK} />
      <Slider label="Query x position" value={qx} min={1} max={9} step={1} onChange={setQx} />
      <p className="text-sm text-[var(--dim)]">Every training point arrives with its answer (the label). The model generalises that supervision to a new, unlabelled query.</p>
    </div>
  );
}

/* 4 ─ Unsupervised Learning: k-means finds structure with no labels */
const UNSUP: [number, number][] = ([[2,2],[8,3],[5,8]] as [number, number][]).flatMap(([cx, cy]) =>
  ([[-1,0],[0,1],[1,0],[0,-1],[-0.5,0.5],[0.5,-0.5]] as [number, number][]).map(([dx, dy]): [number, number] => [cx + dx, cy + dy]));
const CLUSTER_COLORS = [TEAL, PINK, SKY, ORANGE, INDIGO];
function kmeans(k: number) {
  let cents: [number, number][] = Array.from({ length: k }, (_, i) => UNSUP[Math.floor((i * UNSUP.length) / k)] ?? [0, 0]);
  let assign: number[] = UNSUP.map(() => 0);
  for (let iter = 0; iter < 30; iter++) {
    assign = UNSUP.map(([x, y]) => {
      let bj = 0, bd = Infinity;
      cents.forEach(([cx, cy], j) => { const d = (x - cx) ** 2 + (y - cy) ** 2; if (d < bd) { bd = d; bj = j; } });
      return bj;
    });
    const next = cents.map((c, j) => {
      const g = UNSUP.filter((_, i) => assign[i] === j);
      return g.length ? [g.reduce((s, p) => s + p[0], 0) / g.length, g.reduce((s, p) => s + p[1], 0) / g.length] as [number, number] : c;
    });
    if (JSON.stringify(next) === JSON.stringify(cents)) { cents = next; break; }
    cents = next;
  }
  const inertia = UNSUP.reduce((s, [x, y], i) => { const c = cents[assign[i] ?? 0] ?? [0, 0]; return s + (x - c[0]) ** 2 + (y - c[1]) ** 2; }, 0);
  return { cents, assign, inertia };
}
function UnsupervisedViz() {
  const [k, setK] = useState(3);
  const { cents, assign, inertia } = useMemo(() => kmeans(k), [k]);
  const sizes = cents.map((_, j) => assign.filter((a) => a === j).length);
  const X = (x: number) => 40 + x * 52, Y = (y: number) => 250 - y * 24;
  return (
    <div>
      <Stage label="Unlabelled points grouped into clusters by k-means">
        <svg viewBox="0 0 560 270" className="w-full h-auto">
          {UNSUP.map(([x, y], i) => <circle key={i} cx={X(x)} cy={Y(y)} r={8} fill={CLUSTER_COLORS[(assign[i] ?? 0) % 5]} />)}
          {cents.map(([cx, cy], j) => (
            <g key={j} stroke={YELLOW} strokeWidth={3}>
              <line x1={X(cx) - 9} y1={Y(cy) - 9} x2={X(cx) + 9} y2={Y(cy) + 9} />
              <line x1={X(cx) - 9} y1={Y(cy) + 9} x2={X(cx) + 9} y2={Y(cy) - 9} />
            </g>
          ))}
          <text x={44} y={26} fontSize="12" fill={DIMT}>no labels given — colours are discovered, ✕ = centroid</text>
        </svg>
        <Readout items={[["k clusters", `${k}`], ["sizes", sizes.join(" / ")], ["inertia (within-cluster SS)", inertia.toFixed(1)]]} />
      </Stage>
      <Slider label="Clusters k" value={k} min={2} max={5} step={1} onChange={setK} />
      <p className="text-sm text-[var(--dim)]">Inertia always falls as k grows — that alone can't pick k. The elbow (big drop 2→3, small after) points at the real structure: 3 groups.</p>
    </div>
  );
}

/* 5 ─ Regression vs Classification on the same data */
const HOUSES: [number, number][] = [[1,22],[2,35],[3,41],[4,58],[5,63],[6,79],[7,84],[8,98]];
function RegVsClassViz() {
  const [mode, setMode] = useState<"reg" | "cls">("reg");
  const [t, setT] = useState(4.5);
  const mx = HOUSES.reduce((s, p) => s + p[0], 0) / HOUSES.length;
  const my = HOUSES.reduce((s, p) => s + p[1], 0) / HOUSES.length;
  const slope = HOUSES.reduce((s, [x, y]) => s + (x - mx) * (y - my), 0) / HOUSES.reduce((s, [x]) => s + (x - mx) ** 2, 0);
  const inter = my - slope * mx;
  const mse = HOUSES.reduce((s, [x, y]) => s + (y - (slope * x + inter)) ** 2, 0) / HOUSES.length;
  const labels = HOUSES.map(([, y]) => (y > 60 ? 1 : 0));
  const acc = HOUSES.filter(([x], i) => (x > t ? 1 : 0) === labels[i]).length / HOUSES.length;
  const X = (x: number) => 40 + x * 58, Y = (y: number) => 250 - y * 2.2;
  return (
    <div>
      <Stage label="Same house data as a regression problem and as a classification problem">
        <svg viewBox="0 0 560 270" className="w-full h-auto">
          {mode === "reg" && <line x1={X(0.5)} y1={Y(slope * 0.5 + inter)} x2={X(8.5)} y2={Y(slope * 8.5 + inter)} stroke={YELLOW} strokeWidth={3} />}
          {mode === "cls" && <line x1={X(t)} y1={20} x2={X(t)} y2={250} stroke={YELLOW} strokeWidth={3} strokeDasharray="6 4" />}
          {HOUSES.map(([x, y], i) => (
            <circle key={i} cx={X(x)} cy={Y(y)} r={8}
              fill={mode === "reg" ? SKY : labels[i] ? PINK : TEAL} />
          ))}
          <text x={44} y={26} fontSize="12" fill={DIMT}>{mode === "reg" ? "predict price (a number) — size → ₹ lakh" : "predict premium? price > 60 (a class)"}</text>
        </svg>
        {mode === "reg"
          ? <Readout items={[["fitted line", `price = ${slope.toFixed(2)}·size + ${inter.toFixed(1)}`], ["MSE", mse.toFixed(2)], ["size 9 →", `₹${(slope * 9 + inter).toFixed(0)} lakh`]]} />
          : <Readout items={[["rule", `premium if size > ${t.toFixed(1)}`], ["accuracy", pct(acc)], ["classes", "4 premium / 4 standard"]]} />}
      </Stage>
      <div className="flex gap-2 mt-3 flex-wrap">
        <Btn primary={mode === "reg"} pressed={mode === "reg"} onClick={() => setMode("reg")}>Regression: predict a number</Btn>
        <Btn primary={mode === "cls"} pressed={mode === "cls"} onClick={() => setMode("cls")}>Classification: predict a class</Btn>
      </div>
      {mode === "cls" && <Slider label="Size threshold" value={t} min={1.5} max={7.5} step={1} onChange={setT} format={(v) => v.toFixed(1)} />}
    </div>
  );
}

/* 6 ─ What is AI: a vacuum agent perceiving and acting */
const DIRT: [number, number][] = [[0,1],[1,3],[2,2],[3,0],[3,4],[4,2],[1,1],[4,4]];
function vacuumRun(maxSteps: number) {
  let pos: [number, number] = [0, 0];
  const remaining = new Set(DIRT.map(([x, y]) => `${x},${y}`));
  let steps = 0, cleaned = 0;
  const cleanHere = () => { if (remaining.delete(`${pos[0]},${pos[1]}`)) cleaned++; };
  cleanHere();
  while (remaining.size && steps < maxSteps) {
    const target = [...remaining].map((s) => s.split(",").map(Number) as [number, number])
      .sort((a, b) => (Math.abs(a[0] - pos[0]) + Math.abs(a[1] - pos[1])) - (Math.abs(b[0] - pos[0]) + Math.abs(b[1] - pos[1])) || a[1] - b[1] || a[0] - b[0])[0] ?? pos;
    if (target[0] !== pos[0]) pos = [pos[0] + Math.sign(target[0] - pos[0]), pos[1]];
    else pos = [pos[0], pos[1] + Math.sign(target[1] - pos[1])];
    steps++; cleanHere();
  }
  return { pos, remaining, steps, cleaned, score: cleaned - 0.1 * steps };
}
function WhatIsAiViz() {
  const [steps, setSteps] = useState(17);
  const r = vacuumRun(steps);
  return (
    <div>
      <Stage label="A vacuum agent cleaning dirt on a 5 by 5 grid">
        <svg viewBox="0 0 560 270" className="w-full h-auto">
          {Array.from({ length: 5 }, (_, y) => Array.from({ length: 5 }, (_, x) => (
            <g key={`${x}-${y}`}>
              <rect x={150 + x * 52} y={10 + y * 52} width={48} height={48} rx={8}
                fill={r.remaining.has(`${x},${y}`) ? "rgba(251,146,60,0.35)" : "rgba(255,255,255,0.06)"} stroke={GRID} />
              {r.remaining.has(`${x},${y}`) && <text x={174 + x * 52} y={42 + y * 52} textAnchor="middle" fontSize="18">•</text>}
            </g>
          )))}
          <circle cx={174 + r.pos[0] * 52} cy={34 + r.pos[1] * 52} r={16} fill={INDIGO} />
          <text x={174 + r.pos[0] * 52} y={40 + r.pos[1] * 52} textAnchor="middle" fontSize="14" fill="#fff">◉</text>
        </svg>
        <Readout items={[["steps taken", `${r.steps}`], ["dirt cleaned", `${r.cleaned}/8`], ["performance score", r.score.toFixed(1)], ["formula", "cleaned − 0.1·steps"]]} />
      </Stage>
      <Slider label="Agent steps allowed" value={steps} min={0} max={17} step={1} onChange={setSteps} />
      <p className="text-sm text-[var(--dim)]">The agent perceives dirt, chooses actions (move / suck), and is judged by a performance measure — the classic AI agent loop, no learning involved.</p>
    </div>
  );
}

/* 7 ─ AI vs ML vs DL vs GenAI: nested sets, classify tasks */
const TASKS: { name: string; layer: number; why: string }[] = [
  { name: "Chess engine (search)", layer: 0, why: "AI, but no learning — hand-built search over moves." },
  { name: "Spam filter (learned)", layer: 1, why: "ML: learns from labelled emails, but not a deep network." },
  { name: "Random-forest churn model", layer: 1, why: "ML with trees — no neural network, so not deep learning." },
  { name: "CNN image classifier", layer: 2, why: "Deep learning: many-layer neural net, but it classifies, not generates." },
  { name: "Whisper speech-to-text", layer: 2, why: "Deep learning (transformer) producing a transcript of given audio." },
  { name: "ChatGPT writing a poem", layer: 3, why: "Generative AI: a deep model creating new content." },
  { name: "Diffusion image generator", layer: 3, why: "Generative AI: synthesises new images from noise + prompt." },
];
const LAYERS = ["Artificial Intelligence", "Machine Learning", "Deep Learning", "Generative AI"];
function NestedAiViz() {
  const [sel, setSel] = useState(5);
  const task = TASKS[sel] ?? TASKS[0]!;
  return (
    <div>
      <Stage label="Nested sets: generative AI inside deep learning inside machine learning inside AI">
        <div className="space-y-0">
          {LAYERS.map((name, i) => (
            <div key={name} className="rounded-2xl border p-3 ml-0"
              style={{
                marginLeft: i * 18, marginRight: i * 6,
                borderColor: i <= task.layer ? [SKY, TEAL, INDIGO, PINK][i] : GRID,
                background: i === task.layer ? "rgba(242,193,78,0.14)" : "transparent",
              }}>
              <span className="font-mono2 text-sm" style={{ color: i <= task.layer ? YELLOW : DIMT }}>
                {name}{i === task.layer ? "  ← deepest layer for this task" : ""}
              </span>
            </div>
          ))}
        </div>
        <Readout items={[["task", task.name], ["belongs to", LAYERS.slice(0, task.layer + 1).join(" ⊃ ")]]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>{task.why}</p>
      </Stage>
      <div className="flex gap-2 mt-3 flex-wrap">
        {TASKS.map((t, i) => (
          <Btn key={t.name} primary={sel === i} pressed={sel === i} onClick={() => setSel(i)}>{t.name}</Btn>
        ))}
      </div>
    </div>
  );
}

/* 8 ─ Narrow vs General AI: specialization trade-off model */
function NarrowGeneralViz() {
  const [s, setS] = useState(0.5);
  const taskA = 70 + 28 * s;
  const other = 60 - 55 * s * s;
  const avg = (taskA + 9 * other) / 10;
  const generalist = 72;
  return (
    <div>
      <Stage label="Specialist accuracy on its task versus other tasks as specialization rises">
        <div className="space-y-3 py-2">
          <Bar label="its one task" v={taskA} max={100} color={PINK} text={`${taskA.toFixed(0)}%`} />
          <Bar label="each other task" v={other} max={100} color={ORANGE} text={`${other.toFixed(0)}%`} />
          <Bar label="average over 10 tasks" v={avg} max={100} color={SKY} text={`${avg.toFixed(1)}%`} />
          <Bar label="generalist (all tasks)" v={generalist} max={100} color={TEAL} text={`${generalist}%`} />
        </div>
        <Readout items={[["specialization", s.toFixed(2)], ["specialist avg", `${avg.toFixed(1)}%`], ["verdict", avg > generalist ? "specialist wins on average" : "generalist wins on average"]]} />
      </Stage>
      <Slider label="Specialization" value={s} min={0} max={1} step={0.05} onChange={setS} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)]">Today's systems sit near the right: superhuman at one task, helpless at the next. General AI would hold the teal bar across every task — it does not exist yet.</p>
    </div>
  );
}

/* 9 ─ BFS / DFS graph search */
const GRAPH: Record<string, string[]> = { A: ["B", "C"], B: ["D", "E"], C: ["F"], D: [], E: ["G"], F: ["G"], G: [] };
const NODE_POS: Record<string, [number, number]> = { A: [280, 36], B: [150, 105], C: [410, 105], D: [80, 180], E: [220, 180], F: [410, 180], G: [315, 245] };
function search(mode: "bfs" | "dfs") {
  const order: string[] = []; const parent: Record<string, string | null> = { A: null };
  const seen = new Set<string>(mode === "bfs" ? ["A"] : []);
  const frontier = ["A"];
  while (frontier.length) {
    const n = mode === "bfs" ? frontier.shift()! : frontier.pop()!;
    if (mode === "dfs") { if (seen.has(n)) continue; seen.add(n); }
    order.push(n);
    if (n === "G") break;
    const kids = GRAPH[n] ?? [];
    for (const m of mode === "dfs" ? [...kids].reverse() : kids) {
      if (!seen.has(m)) { if (mode === "bfs") seen.add(m); parent[m] = n; frontier.push(m); }
    }
  }
  const path: string[] = []; let cur: string | null = "G";
  while (cur) { path.unshift(cur); cur = parent[cur] ?? null; }
  return { order, path };
}
function BfsDfsViz() {
  const [mode, setMode] = useState<"bfs" | "dfs">("bfs");
  const { order, path } = useMemo(() => search(mode), [mode]);
  const [step, setStep] = useState(7);
  const shown = order.slice(0, Math.min(step, order.length));
  const found = shown.includes("G");
  return (
    <div>
      <Stage label="Graph search from A to goal G, breadth-first or depth-first">
        <svg viewBox="0 0 560 285" className="w-full h-auto">
          {Object.entries(GRAPH).flatMap(([a, kids]) => kids.map((b) => {
            const [x1, y1] = NODE_POS[a] ?? [0, 0]; const [x2, y2] = NODE_POS[b] ?? [0, 0];
            const onPath = found && path.includes(a) && path.includes(b) && path.indexOf(b) === path.indexOf(a) + 1;
            return <line key={`${a}${b}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke={onPath ? YELLOW : GRID} strokeWidth={onPath ? 4 : 2} />;
          }))}
          {Object.entries(NODE_POS).map(([n, [x, y]]) => (
            <g key={n}>
              <circle cx={x} cy={y} r={22} fill={shown.includes(n) ? (n === "G" ? GREEN : INDIGO) : "rgba(255,255,255,0.08)"} stroke={GRID} />
              <text x={x} y={y + 5} textAnchor="middle" fontSize="15" fill="#fff">{n}</text>
              {shown.includes(n) && <text x={x + 26} y={y - 14} fontSize="12" fill={YELLOW}>#{shown.indexOf(n) + 1}</text>}
            </g>
          ))}
        </svg>
        <Readout items={[["mode", mode.toUpperCase()], ["visit order", shown.join(" → ") || "—"], ["expanded", `${shown.length}`], ["path to G", found ? path.join(" → ") : "not reached yet"]]} />
      </Stage>
      <div className="flex gap-2 mt-3">
        <Btn primary={mode === "bfs"} pressed={mode === "bfs"} onClick={() => { setMode("bfs"); setStep(7); }}>Breadth-first (queue)</Btn>
        <Btn primary={mode === "dfs"} pressed={mode === "dfs"} onClick={() => { setMode("dfs"); setStep(5); }}>Depth-first (stack)</Btn>
      </div>
      <Slider label="Nodes expanded" value={Math.min(step, order.length)} min={1} max={order.length} step={1} onChange={setStep} />
    </div>
  );
}

/* 10 ─ A* Search & Heuristic: weighted A* on a grid */
const AW = 10, AH = 7;
const AOBS = new Set(["3,1", "3,2", "3,3", "6,3", "6,4", "6,5", "5,5"]);
function astar(w: number) {
  const start: [number, number] = [0, 3], goal: [number, number] = [9, 3];
  const h = (p: [number, number]) => Math.abs(p[0] - goal[0]) + Math.abs(p[1] - goal[1]);
  const g = new Map<string, number>([[`${start[0]},${start[1]}`, 0]]);
  const parent = new Map<string, string | null>([[`${start[0]},${start[1]}`, null]]);
  const closed = new Set<string>();
  const open: { f: number; gc: number; p: [number, number] }[] = [{ f: w * h(start), gc: 0, p: start }];
  let expanded = 0;
  while (open.length) {
    open.sort((a, b) => a.f - b.f || a.gc - b.gc || a.p[0] - b.p[0] || a.p[1] - b.p[1]);
    const cur = open.shift()!;
    const key = `${cur.p[0]},${cur.p[1]}`;
    if (closed.has(key)) continue;
    closed.add(key); expanded++;
    if (cur.p[0] === goal[0] && cur.p[1] === goal[1]) break;
    for (const [dx, dy] of [[1,0],[-1,0],[0,1],[0,-1]] as [number, number][]) {
      const q: [number, number] = [cur.p[0] + dx, cur.p[1] + dy];
      const qk = `${q[0]},${q[1]}`;
      if (q[0] < 0 || q[0] >= AW || q[1] < 0 || q[1] >= AH || AOBS.has(qk) || closed.has(qk)) continue;
      const ng = cur.gc + 1;
      if (ng < (g.get(qk) ?? Infinity)) {
        g.set(qk, ng); parent.set(qk, key);
        open.push({ f: ng + w * h(q), gc: ng, p: q });
      }
    }
  }
  const path: string[] = []; let cur: string | null = "9,3";
  while (cur) { path.unshift(cur); cur = parent.get(cur) ?? null; }
  return { expanded, cost: g.get("9,3") ?? -1, path: new Set(path), closed };
}
function AStarViz() {
  const [w, setW] = useState(1);
  const r = useMemo(() => astar(w), [w]);
  return (
    <div>
      <Stage label="A star search on a grid with obstacles, heuristic weight adjustable">
        <svg viewBox="0 0 560 265" className="w-full h-auto">
          {Array.from({ length: AH }, (_, y) => Array.from({ length: AW }, (_, x) => {
            const key = `${x},${y}`;
            const fill = AOBS.has(key) ? "#3a4152" : r.path.has(key) ? YELLOW : r.closed.has(key) ? "rgba(167,155,255,0.4)" : "rgba(255,255,255,0.05)";
            return <rect key={key} x={30 + x * 50} y={8 + y * 36} width={46} height={32} rx={6} fill={fill} />;
          }))}
          <text x={53} y={132} textAnchor="middle" fontSize="13" fill="#101826" fontWeight="bold">S</text>
          <text x={503} y={132} textAnchor="middle" fontSize="13" fill="#101826" fontWeight="bold">G</text>
        </svg>
        <Readout items={[["heuristic weight w", w.toFixed(1)], ["nodes expanded", `${r.expanded}`], ["path cost", `${r.cost} steps`], ["optimal cost", "13 steps"]]} />
        <p className="text-sm mt-2" style={{ color: DIMT }}>Purple = explored, yellow = final path. w=0 is Dijkstra (explores everywhere); w=1 is A* with an admissible Manhattan heuristic; w&gt;1 is greedier — fewer expansions, optimality no longer guaranteed in general.</p>
      </Stage>
      <Slider label="Heuristic weight w" value={w} min={0} max={2} step={0.5} onChange={setW} format={(v) => v.toFixed(1)} />
    </div>
  );
}

export const VIZ25: Record<string, () => React.ReactElement> = {
  "ml-what-is-machine-learning": WhatIsMlViz,
  "ml-traditional-programming-vs-ml": TraditionalVsMlViz,
  "ml-supervised-learning": SupervisedViz,
  "ml-unsupervised-learning": UnsupervisedViz,
  "ml-regression-vs-classification": RegVsClassViz,
  "ai-what-is-artificial-intelligence": WhatIsAiViz,
  "ai-ai-vs-ml-vs-deep-learning-vs-generative-ai": NestedAiViz,
  "ai-narrow-ai-vs-general-ai": NarrowGeneralViz,
  "ai-classical-ai-search-bfs-dfs": BfsDfsViz,
  "ai-a-search-heuristic": AStarViz,
};
