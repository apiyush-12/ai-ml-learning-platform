"use client";

// Batch 18 interactive visualizations. Real computation throughout:
// Extra Trees vs Random Forest split search, LightGBM leaf-wise vs level-wise
// histogram tree growth, CatBoost ordered target statistics vs naive encoding,
// oblivious (level-shared) decision trees, DART tree dropout, expert-choice
// routing, MoE auxiliary load-balancing loss dynamics, DeepSeekMoE shared +
// fine-grained experts, Switch Transformer capacity overflow, router z-loss.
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
      <span className="font-mono2 text-xs w-20 sm:w-28 text-right">{text}</span>
    </div>
  );
}
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
type Pt = [number, number];
function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
function gauss(r: () => number) {
  const u = Math.max(1e-9, r()), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function blob(seed: number, cx: number, cy: number, n: number, sd: number): Pt[] {
  const r = rng(seed); const out: Pt[] = [];
  for (let i = 0; i < n; i++) out.push([cx + gauss(r) * sd, cy + gauss(r) * sd]);
  return out;
}
const SX = (x: number) => 16 + (x / 100) * 328;
const SY = (y: number) => 196 - (y / 100) * 180;
const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);

/* ---------- shared classification tree ---------- */
interface CNode { prob: number; n: number; feature: number; thr: number; left?: CNode; right?: CNode }
function gini(labels: number[]) {
  if (!labels.length) return 0;
  const p = mean(labels); return 2 * p * (1 - p);
}
function buildCTree(pts: Pt[], labels: number[], idx: number[], depth: number, maxDepth: number,
  mode: "rf" | "et" | "best", r: () => number): CNode {
  const labs = idx.map((i) => labels[i] ?? 0);
  const node: CNode = { prob: mean(labs), n: idx.length, feature: -1, thr: 0 };
  if (depth >= maxDepth || idx.length < 6 || labs.every((v) => v === labs[0])) return node;
  let best: { score: number; f: number; thr: number; left: number[]; right: number[] } | null = null;
  for (let f = 0; f < 2; f++) {
    const vals = idx.map((i) => (pts[i] as Pt)[f] as number).sort((a, b) => a - b);
    const lo = vals[0] ?? 0, hi = vals[vals.length - 1] ?? 0;
    if (hi - lo < 1e-9) continue;
    const thresholds: number[] = [];
    if (mode === "et") {
      thresholds.push(lo + r() * (hi - lo)); // ONE random threshold per feature
    } else {
      for (let q = 1; q < 12; q++) thresholds.push(vals[Math.floor((q / 12) * vals.length)] ?? lo);
    }
    for (const thr of thresholds) {
      const left = idx.filter((i) => ((pts[i] as Pt)[f] as number) < thr);
      const right = idx.filter((i) => ((pts[i] as Pt)[f] as number) >= thr);
      if (left.length < 3 || right.length < 3) continue;
      const score = (left.length * gini(left.map((i) => labels[i] ?? 0)) +
        right.length * gini(right.map((i) => labels[i] ?? 0))) / idx.length;
      if (!best || score < best.score) best = { score, f, thr, left, right };
    }
  }
  if (!best) return node;
  node.feature = best.f; node.thr = best.thr;
  node.left = buildCTree(pts, labels, best.left, depth + 1, maxDepth, mode, r);
  node.right = buildCTree(pts, labels, best.right, depth + 1, maxDepth, mode, r);
  return node;
}
function predictC(node: CNode, p: Pt): number {
  let cur = node;
  while (cur.feature >= 0 && cur.left && cur.right) {
    cur = (p[cur.feature] as number) < cur.thr ? cur.left : cur.right;
  }
  return cur.prob;
}
function countLeaves(node: CNode): number {
  return node.feature < 0 || !node.left || !node.right ? 1 : countLeaves(node.left) + countLeaves(node.right);
}

/* ---------- 1. Extra Trees vs Random Forest ---------- */
const ET_TRAIN: { pts: Pt[]; labels: number[] } = (() => {
  const a = blob(11, 35, 60, 45, 13), b = blob(22, 65, 40, 45, 13);
  return { pts: [...a, ...b], labels: [...a.map(() => 1), ...b.map(() => 0)] };
})();
const ET_TEST: { pts: Pt[]; labels: number[] } = (() => {
  const a = blob(111, 35, 60, 150, 13), b = blob(222, 65, 40, 150, 13);
  return { pts: [...a, ...b], labels: [...a.map(() => 1), ...b.map(() => 0)] };
})();
function ExtraTreesViz() {
  const [mode, setMode] = useState<"et" | "rf">("et");
  const [trees, setTrees] = useState(25);
  const [depth, setDepth] = useState(5);
  const res = useMemo(() => {
    const forest: CNode[] = [];
    for (let t = 0; t < trees; t++) {
      const r = rng(1000 + t * 77);
      const idx = mode === "rf"
        ? Array.from({ length: ET_TRAIN.pts.length }, () => Math.floor(r() * ET_TRAIN.pts.length))
        : ET_TRAIN.pts.map((_, i) => i);
      forest.push(buildCTree(ET_TRAIN.pts, ET_TRAIN.labels, idx, 0, depth, mode, r));
    }
    const prob = (p: Pt) => mean(forest.map((tr) => predictC(tr, p)));
    const acc = (d: { pts: Pt[]; labels: number[] }) =>
      mean(d.pts.map((p, i) => ((prob(p) >= 0.5 ? 1 : 0) === d.labels[i] ? 1 : 0)));
    // mean per-tree disagreement (variance of tree probs) on test points
    const disagreement = mean(ET_TEST.pts.map((p) => {
      const ps = forest.map((tr) => predictC(tr, p)); const m = mean(ps);
      return mean(ps.map((v) => (v - m) ** 2));
    }));
    return {
      prob, trainAcc: acc(ET_TRAIN), testAcc: acc(ET_TEST), disagreement,
      leaves: mean(forest.map(countLeaves)),
    };
  }, [mode, trees, depth]);
  const cells: React.ReactNode[] = [];
  for (let gy = 0; gy < 14; gy++) for (let gx = 0; gx < 20; gx++) {
    const p = res.prob([(gx + 0.5) * 5, (gy + 0.5) * (100 / 14)]);
    cells.push(<rect key={`${gx}-${gy}`} x={SX(gx * 5)} y={SY((gy + 1) * (100 / 14))} width={328 / 20 + 0.5} height={180 / 14 + 0.5}
      fill={p >= 0.5 ? TEAL : INDIGO} opacity={0.08 + Math.abs(p - 0.5) * 0.55} />);
  }
  return (
    <div>
      <Stage label="Extra Trees versus Random Forest decision boundary">
        <svg viewBox="0 0 360 212" className="w-full" aria-hidden>
          {cells}
          {ET_TRAIN.pts.map((p, i) => (
            <circle key={i} cx={SX(clamp(p[0], 0, 100))} cy={SY(clamp(p[1], 0, 100))} r={3}
              fill={(ET_TRAIN.labels[i] ?? 0) === 1 ? TEAL : INDIGO} stroke="#101826" strokeWidth={0.8} />
          ))}
          <text x={16} y={210} fill={DIMT} fontSize={10} fontFamily="IBM Plex Mono">
            {mode === "et" ? "Extra Trees: random threshold per feature, all data, no bootstrap" : "Random Forest: bootstrap sample + best threshold search"}
          </text>
        </svg>
        <Readout items={[
          ["method", mode === "et" ? "Extra Trees" : "Random Forest"],
          ["train acc", `${(res.trainAcc * 100).toFixed(1)}%`],
          ["test acc", `${(res.testAcc * 100).toFixed(1)}%`],
          ["tree disagreement", res.disagreement.toFixed(3)],
          ["avg leaves/tree", res.leaves.toFixed(0)],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary={mode === "et"} pressed={mode === "et"} onClick={() => setMode("et")}>Extra Trees</Btn>
        <Btn primary={mode === "rf"} pressed={mode === "rf"} onClick={() => setMode("rf")}>Random Forest</Btn>
      </div>
      <Slider label="Number of trees" value={trees} min={1} max={60} step={1} onChange={setTrees} />
      <Slider label="Max depth" value={depth} min={2} max={8} step={1} onChange={setDepth} />
      <p className="text-sm text-[var(--dim)] mt-2">Random Forest searches for the <em>best</em> split threshold on a bootstrap sample. Extra Trees skips both: every tree sees all the data, and each split threshold is drawn <em>uniformly at random</em> between the feature&apos;s min and max — only the choice among those random candidates is scored. The extra randomness decorrelates trees further (watch disagreement) and trains much faster, at a small bias cost. Toggle the method and slide the tree count: both ensembles converge to similar test accuracy, Extra Trees with a smoother boundary.</p>
    </div>
  );
}

/* ---------- shared regression tree (histogram thresholds) ---------- */
interface RLeaf { idx: number[]; depth: number; value: number; feature: number; thr: number; gain: number; left?: RLeaf; right?: RLeaf }
interface RegData { X: Pt[]; y: number[] }
function makeRegData(n: number, seed: number): RegData {
  const r = rng(seed); const X: Pt[] = []; const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const x1 = r() * 100, x2 = r() * 100;
    X.push([x1, x2]);
    y.push((x1 > 50 ? 22 : 0) + (x2 > 60 ? 16 : 0) + 0.12 * x1 + 6 * Math.sin(x2 / 14) + gauss(r) * 3);
  }
  return { X, y };
}
const LGB_TRAIN = makeRegData(240, 55);
const LGB_TEST = makeRegData(500, 66);
function bestRegSplit(data: RegData, idx: number[], binEdges: number[][]): { feature: number; thr: number; gain: number; evals: number } {
  const ys = idx.map((i) => data.y[i] ?? 0); const m = mean(ys);
  const sse = ys.reduce((s, v) => s + (v - m) ** 2, 0);
  let best = { feature: -1, thr: 0, gain: 0, evals: 0 };
  for (let f = 0; f < 2; f++) {
    for (const thr of binEdges[f] ?? []) {
      best.evals++;
      const left = idx.filter((i) => ((data.X[i] as Pt)[f] as number) < thr);
      if (left.length < 5 || idx.length - left.length < 5) continue;
      const right = idx.filter((i) => ((data.X[i] as Pt)[f] as number) >= thr);
      const lm = mean(left.map((i) => data.y[i] ?? 0)), rm = mean(right.map((i) => data.y[i] ?? 0));
      const childSse = left.reduce((s, i) => s + ((data.y[i] ?? 0) - lm) ** 2, 0) +
        right.reduce((s, i) => s + ((data.y[i] ?? 0) - rm) ** 2, 0);
      const gain = sse - childSse;
      if (gain > best.gain) best = { ...best, feature: f, thr, gain };
    }
  }
  return best;
}
function growRegTree(data: RegData, maxLeaves: number, bins: number, strategy: "leaf" | "level") {
  const binEdges: number[][] = [0, 1].map((f) => {
    const vals = data.X.map((p) => p[f] as number).sort((a, b) => a - b);
    const edges: number[] = [];
    for (let b = 1; b < bins; b++) edges.push(vals[Math.floor((b / bins) * vals.length)] ?? 0);
    return [...new Set(edges)];
  });
  const mkLeaf = (idx: number[], depth: number): RLeaf => {
    const split = bestRegSplit(data, idx, binEdges);
    return { idx, depth, value: mean(idx.map((i) => data.y[i] ?? 0)), ...split };
  };
  let evals = 0;
  const root = mkLeaf(data.X.map((_, i) => i), 0);
  const leaves: RLeaf[] = [root];
  while (leaves.length < maxLeaves) {
    let pick = -1;
    if (strategy === "leaf") {
      let bestGain = 0;
      leaves.forEach((l, i) => { if (l.gain > bestGain) { bestGain = l.gain; pick = i; } });
    } else {
      const minDepth = Math.min(...leaves.map((l) => l.depth));
      pick = leaves.findIndex((l) => l.depth === minDepth && l.gain > 0);
    }
    if (pick < 0) break;
    const leaf = leaves[pick] as RLeaf;
    const leftIdx = leaf.idx.filter((i) => ((data.X[i] as Pt)[leaf.feature] as number) < leaf.thr);
    const rightIdx = leaf.idx.filter((i) => ((data.X[i] as Pt)[leaf.feature] as number) >= leaf.thr);
    leaf.left = mkLeaf(leftIdx, leaf.depth + 1);
    leaf.right = mkLeaf(rightIdx, leaf.depth + 1);
    evals += (leaf.left as RLeaf & { evals?: number }).evals ?? 0;
    leaves.splice(pick, 1, leaf.left, leaf.right);
  }
  const predict = (p: Pt) => {
    let cur = root;
    while (cur.left && cur.right) cur = (p[cur.feature] as number) < cur.thr ? cur.left : cur.right;
    return cur.value;
  };
  const mse = (d: RegData) => mean(d.X.map((p, i) => ((d.y[i] ?? 0) - predict(p)) ** 2));
  return { root, leaves, predict, trainMse: mse(data), testMse: mse(LGB_TEST), evals,
    maxDepth: Math.max(...leaves.map((l) => l.depth)) };
}

/* ---------- 2. LightGBM leaf-wise + histograms ---------- */
function LightGbmViz() {
  const [strategy, setStrategy] = useState<"leaf" | "level">("leaf");
  const [leaves, setLeaves] = useState(15);
  const [bins, setBins] = useState(32);
  const res = useMemo(() => growRegTree(LGB_TRAIN, leaves, bins, strategy), [strategy, leaves, bins]);
  const other = useMemo(() => growRegTree(LGB_TRAIN, leaves, bins, strategy === "leaf" ? "level" : "leaf"), [strategy, leaves, bins]);
  const cells: React.ReactNode[] = [];
  const vals: number[] = [];
  for (let gy = 0; gy < 14; gy++) for (let gx = 0; gx < 20; gx++) vals.push(res.predict([(gx + 0.5) * 5, (gy + 0.5) * (100 / 14)]));
  const vMin = Math.min(...vals), vMax = Math.max(...vals);
  vals.forEach((v, i) => {
    const gx = i % 20, gy = Math.floor(i / 20);
    cells.push(<rect key={i} x={SX(gx * 5)} y={SY((gy + 1) * (100 / 14))} width={328 / 20 + 0.5} height={180 / 14 + 0.5}
      fill={TEAL} opacity={0.06 + ((v - vMin) / Math.max(1e-9, vMax - vMin)) * 0.6} />);
  });
  return (
    <div>
      <Stage label="Leaf-wise versus level-wise tree growth partition">
        <svg viewBox="0 0 360 212" className="w-full" aria-hidden>
          {cells}
          <text x={16} y={210} fill={DIMT} fontSize={10} fontFamily="IBM Plex Mono">
            {strategy === "leaf" ? "leaf-wise: always split the leaf with max gain" : "level-wise: split every leaf level by level"}
          </text>
        </svg>
        <div className="space-y-1.5 mt-2">
          <Bar label={`${strategy === "leaf" ? "leaf-wise" : "level-wise"} test MSE`} v={res.testMse} max={Math.max(res.testMse, other.testMse)} color={TEAL} text={res.testMse.toFixed(1)} />
          <Bar label={`${strategy === "leaf" ? "level-wise" : "leaf-wise"} test MSE`} v={other.testMse} max={Math.max(res.testMse, other.testMse)} color={INDIGO} text={other.testMse.toFixed(1)} />
        </div>
        <Readout items={[
          ["leaves", `${res.leaves.length}`],
          ["max depth", `${res.maxDepth} (other ${other.maxDepth})`],
          ["train MSE", res.trainMse.toFixed(1)],
          ["histogram bins", `${bins}`],
          ["split candidates/feature", `≤ ${bins - 1}`],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary={strategy === "leaf"} pressed={strategy === "leaf"} onClick={() => setStrategy("leaf")}>Leaf-wise (LightGBM)</Btn>
        <Btn primary={strategy === "level"} pressed={strategy === "level"} onClick={() => setStrategy("level")}>Level-wise (XGBoost-style)</Btn>
      </div>
      <Slider label="Leaf budget (num_leaves)" value={leaves} min={2} max={31} step={1} onChange={setLeaves} />
      <div className="flex flex-wrap gap-2 mt-1" role="group" aria-label="Histogram bins">
        {[8, 32, 128, 255].map((b) => (
          <Btn key={b} primary={bins === b} pressed={bins === b} onClick={() => setBins(b)}>{b} bins</Btn>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Same leaf budget, different growth: level-wise splits every leaf at a depth before going deeper (balanced tree, wasted splits on low-gain leaves); leaf-wise always splits the single leaf with maximum gain (asymmetric, deeper where it pays). LightGBM pairs this with histograms: continuous features are binned into at most 255 buckets, so split search scans bin boundaries instead of every sorted value — try 8 vs 255 bins and watch test MSE barely move while candidate splits collapse.</p>
    </div>
  );
}

/* ---------- 3. CatBoost ordered target statistics ---------- */
function CatBoostViz() {
  const [perCat, setPerCat] = useState(6);
  const [prior, setPrior] = useState(1);
  const res = useMemo(() => {
    const K = 24;
    const trueP = Array.from({ length: K }, (_, k) => 0.08 + (k / (K - 1)) * 0.84);
    const r = rng(4242);
    const rows: { cat: number; y: number }[] = [];
    for (let k = 0; k < K; k++) for (let i = 0; i < perCat; i++) rows.push({ cat: k, y: r() < (trueP[k] ?? 0) ? 1 : 0 });
    const globalMean = mean(rows.map((x) => x.y));
    // naive encoding: full-data category mean (own label included = leakage)
    const naive = trueP.map((_, k) => {
      const catRows = rows.filter((x) => x.cat === k);
      return (catRows.reduce((s, x) => s + x.y, 0) + prior * globalMean) / (catRows.length + prior);
    });
    // ordered encoding: random permutation, each row encoded from previous rows only
    const perm = rows.map((_, i) => i);
    const rp = rng(777);
    for (let i = perm.length - 1; i > 0; i--) { const j = Math.floor(rp() * (i + 1)); const t = perm[i] as number; perm[i] = perm[j] as number; perm[j] = t; }
    const orderedRow = new Array(rows.length).fill(globalMean) as number[];
    const cumSum = new Array(K).fill(0) as number[]; const cumCnt = new Array(K).fill(0) as number[];
    for (const i of perm) {
      const row = rows[i] as { cat: number; y: number };
      orderedRow[i] = ((cumSum[row.cat] ?? 0) + prior * globalMean) / ((cumCnt[row.cat] ?? 0) + prior);
      cumSum[row.cat] = (cumSum[row.cat] ?? 0) + row.y;
      cumCnt[row.cat] = (cumCnt[row.cat] ?? 0) + 1;
    }
    const orderedCat = trueP.map((_, k) => mean(rows.map((x, i) => (x.cat === k ? orderedRow[i] ?? 0 : -1)).filter((v) => v >= 0)));
    // test set: fresh rows, encoding applied as prediction
    const rt = rng(999); const test: { cat: number; y: number }[] = [];
    for (let k = 0; k < K; k++) for (let i = 0; i < 60; i++) test.push({ cat: k, y: rt() < (trueP[k] ?? 0) ? 1 : 0 });
    const mse = (pred: (cat: number, i: number) => number, data: { cat: number; y: number }[]) =>
      mean(data.map((x, i) => (x.y - pred(x.cat, i)) ** 2));
    return {
      trueP, naive, orderedCat,
      naiveTrain: mse((c) => naive[c] ?? 0, rows),
      orderedTrain: mse((_c, i) => orderedRow[i] ?? 0, rows),
      naiveTest: mse((c) => naive[c] ?? 0, test),
      orderedTest: mse((c) => orderedCat[c] ?? 0, test),
    };
  }, [perCat, prior]);
  const maxMse = Math.max(res.naiveTrain, res.orderedTrain, res.naiveTest, res.orderedTest);
  return (
    <div>
      <Stage label="Naive versus ordered target encoding against true category rates">
        <svg viewBox="0 0 360 212" className="w-full" aria-hidden>
          <line x1={SX(0)} y1={SY(0)} x2={SX(100)} y2={SY(100)} stroke={GRID} strokeDasharray="4 4" />
          {res.trueP.map((p, k) => (
            <g key={k}>
              <circle cx={SX(p * 100)} cy={SY((res.naive[k] ?? 0) * 100)} r={4} fill={RED} opacity={0.85} />
              <circle cx={SX(p * 100)} cy={SY((res.orderedCat[k] ?? 0) * 100)} r={4} fill={TEAL} opacity={0.85} />
            </g>
          ))}
          <text x={16} y={210} fill={DIMT} fontSize={10} fontFamily="IBM Plex Mono">x = true rate · y = encoding · red naive · teal ordered · dashed = perfect</text>
        </svg>
        <div className="space-y-1.5 mt-2">
          <Bar label="naive train MSE" v={res.naiveTrain} max={maxMse} color={RED} text={res.naiveTrain.toFixed(3)} />
          <Bar label="ordered train MSE" v={res.orderedTrain} max={maxMse} color={TEAL} text={res.orderedTrain.toFixed(3)} />
          <Bar label="naive test MSE" v={res.naiveTest} max={maxMse} color={RED} text={res.naiveTest.toFixed(3)} />
          <Bar label="ordered test MSE" v={res.orderedTest} max={maxMse} color={TEAL} text={res.orderedTest.toFixed(3)} />
        </div>
        <Readout items={[
          ["categories", "24"],
          ["rows/category", `${perCat}`],
          ["naive optimism gap", (res.naiveTest - res.naiveTrain).toFixed(3)],
          ["ordered optimism gap", (res.orderedTest - res.orderedTrain).toFixed(3)],
        ]} />
      </Stage>
      <Slider label="Rows per category" value={perCat} min={2} max={40} step={1} onChange={setPerCat} />
      <Slider label="Prior weight (smoothing)" value={prior} min={0} max={10} step={0.5} onChange={setPrior} format={(v) => v.toFixed(1)} />
      <p className="text-sm text-[var(--dim)] mt-2">Naive target encoding replaces a category with its mean label — computed including the row&apos;s own label, so the feature partly <em>is</em> the target (leakage): train MSE looks great, test MSE exposes it. CatBoost&apos;s ordered target statistics permute the data and encode each row using only rows <em>before</em> it in the permutation (plus a prior), exactly like online learning. The ordered train score is honest — close to test. Few rows per category makes leakage worst; slide rows/category up and watch the gap shrink.</p>
    </div>
  );
}

/* ---------- 4. Oblivious decision trees ---------- */
const OB_DATA: { pts: Pt[]; labels: number[] } = (() => {
  const r = rng(314); const pts: Pt[] = []; const labels: number[] = [];
  for (let i = 0; i < 180; i++) {
    const x = r() * 100, y = r() * 100;
    let lab = (x > 50) !== (y > 50) ? 1 : 0;
    if (r() < 0.08) lab = 1 - lab;
    pts.push([x, y]); labels.push(lab);
  }
  return { pts, labels };
})();
const OB_TEST: { pts: Pt[]; labels: number[] } = (() => {
  const r = rng(271); const pts: Pt[] = []; const labels: number[] = [];
  for (let i = 0; i < 500; i++) {
    const x = r() * 100, y = r() * 100;
    let lab = (x > 50) !== (y > 50) ? 1 : 0;
    if (r() < 0.08) lab = 1 - lab;
    pts.push([x, y]); labels.push(lab);
  }
  return { pts, labels };
})();
function ObliviousViz() {
  const [mode, setMode] = useState<"oblivious" | "regular">("oblivious");
  const [depth, setDepth] = useState(3);
  const res = useMemo(() => {
    const { pts, labels } = OB_DATA;
    if (mode === "regular") {
      const tree = buildCTree(pts, labels, pts.map((_, i) => i), 0, depth, "best", rng(1));
      const prob = (p: Pt) => predictC(tree, p);
      const acc = (d: { pts: Pt[]; labels: number[] }) => mean(d.pts.map((p, i) => ((prob(p) >= 0.5 ? 1 : 0) === d.labels[i] ? 1 : 0)));
      const splitCount = (n: CNode): number => n.feature < 0 || !n.left || !n.right ? 0 : 1 + splitCount(n.left) + splitCount(n.right);
      return { prob, trainAcc: acc(OB_DATA), testAcc: acc(OB_TEST), splits: splitCount(tree), leaves: countLeaves(tree), levelSplits: [] as string[], leafProbs: [] as number[] };
    }
    // oblivious: one split per level, chosen to minimize total weighted Gini over all current cells
    const levelSplits: { f: number; thr: number }[] = [];
    let cells: number[][] = [pts.map((_, i) => i)];
    for (let level = 0; level < depth; level++) {
      let best: { score: number; f: number; thr: number } | null = null;
      for (let f = 0; f < 2; f++) {
        for (let q = 1; q < 20; q++) {
          const thr = q * 5;
          let score = 0;
          for (const cell of cells) {
            const left = cell.filter((i) => ((pts[i] as Pt)[f] as number) < thr);
            const right = cell.filter((i) => ((pts[i] as Pt)[f] as number) >= thr);
            score += left.length * gini(left.map((i) => labels[i] ?? 0)) + right.length * gini(right.map((i) => labels[i] ?? 0));
          }
          if (!best || score < best.score) best = { score, f, thr };
        }
      }
      const b = best as { f: number; thr: number };
      levelSplits.push(b);
      cells = cells.flatMap((cell) => [
        cell.filter((i) => ((pts[i] as Pt)[b.f] as number) < b.thr),
        cell.filter((i) => ((pts[i] as Pt)[b.f] as number) >= b.thr),
      ]);
    }
    const leafProbs = cells.map((cell) => (cell.length ? mean(cell.map((i) => labels[i] ?? 0)) : 0.5));
    const prob = (p: Pt) => {
      let idx = 0;
      for (const s of levelSplits) idx = idx * 2 + ((p[s.f] as number) >= s.thr ? 1 : 0);
      return leafProbs[idx] ?? 0.5;
    };
    const acc = (d: { pts: Pt[]; labels: number[] }) => mean(d.pts.map((p, i) => ((prob(p) >= 0.5 ? 1 : 0) === d.labels[i] ? 1 : 0)));
    return {
      prob, trainAcc: acc(OB_DATA), testAcc: acc(OB_TEST), splits: depth, leaves: 2 ** depth,
      levelSplits: levelSplits.map((s, i) => `L${i + 1}: ${s.f === 0 ? "x" : "y"} < ${s.thr}`), leafProbs,
    };
  }, [mode, depth]);
  const cellsSvg: React.ReactNode[] = [];
  for (let gy = 0; gy < 14; gy++) for (let gx = 0; gx < 20; gx++) {
    const p = res.prob([(gx + 0.5) * 5, (gy + 0.5) * (100 / 14)]);
    cellsSvg.push(<rect key={`${gx}-${gy}`} x={SX(gx * 5)} y={SY((gy + 1) * (100 / 14))} width={328 / 20 + 0.5} height={180 / 14 + 0.5}
      fill={p >= 0.5 ? TEAL : INDIGO} opacity={0.08 + Math.abs(p - 0.5) * 0.55} />);
  }
  return (
    <div>
      <Stage label="Oblivious versus regular decision tree on XOR data">
        <svg viewBox="0 0 360 212" className="w-full" aria-hidden>
          {cellsSvg}
          {OB_DATA.pts.slice(0, 90).map((p, i) => (
            <circle key={i} cx={SX(p[0])} cy={SY(p[1])} r={2.6} fill={(OB_DATA.labels[i] ?? 0) === 1 ? TEAL : INDIGO} stroke="#101826" strokeWidth={0.7} />
          ))}
          <text x={16} y={210} fill={DIMT} fontSize={10} fontFamily="IBM Plex Mono">XOR pattern: class flips across both midlines</text>
        </svg>
        {mode === "oblivious" && (
          <div className="mt-2">
            <div className="font-mono2 text-xs" style={{ color: DIMT }}>{res.levelSplits.join("  ·  ")}</div>
            <div className="flex flex-wrap gap-1 mt-1.5" aria-label="Leaf truth table">
              {res.leafProbs.map((p, i) => (
                <span key={i} className="font-mono2 text-[10px] px-1.5 py-0.5 rounded"
                  style={{ background: p >= 0.5 ? "rgba(45,212,191,0.25)" : "rgba(167,155,255,0.25)" }}>
                  {i.toString(2).padStart(depth, "0")}→{p.toFixed(2)}
                </span>
              ))}
            </div>
          </div>
        )}
        <Readout items={[
          ["tree type", mode],
          ["train acc", `${(res.trainAcc * 100).toFixed(1)}%`],
          ["test acc", `${(res.testAcc * 100).toFixed(1)}%`],
          ["distinct splits", `${res.splits}`],
          ["leaves", `${res.leaves}`],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary={mode === "oblivious"} pressed={mode === "oblivious"} onClick={() => setMode("oblivious")}>Oblivious tree</Btn>
        <Btn primary={mode === "regular"} pressed={mode === "regular"} onClick={() => setMode("regular")}>Regular tree</Btn>
      </div>
      <Slider label="Depth" value={depth} min={2} max={5} step={1} onChange={setDepth} />
      <p className="text-sm text-[var(--dim)] mt-2">An oblivious tree uses the <em>same</em> split (feature + threshold) for every node at a level — depth d means just d distinct splits and 2^d leaves forming a truth table: evaluate d conditions, read the bits as an index, look up the leaf. CatBoost builds oblivious trees by default: inference is a handful of vectorizable comparisons, and the constraint regularizes hard. On this XOR data depth 2 already nails the pattern; a regular tree needs up to 2^d − 1 different splits for the same depth.</p>
    </div>
  );
}

/* ---------- 5. DART ---------- */
interface DartData { x: number[]; y: number[] }
function makeDartData(n: number, seed: number): DartData {
  const r = rng(seed); const x: number[] = []; const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const xi = -3 + r() * 6; x.push(xi);
    y.push(Math.sin(2 * xi) + 0.3 * xi + gauss(r) * 0.35);
  }
  return { x, y };
}
const DART_TRAIN = makeDartData(120, 808);
const DART_TEST = makeDartData(400, 909);
interface Stump { f: number; thr: number; lv: number; rv: number; l2?: Stump; r2?: Stump }
function fitRegTree1D(x: number[], resid: number[], idx: number[], depth: number): Stump {
  const value = mean(idx.map((i) => resid[i] ?? 0));
  const node: Stump = { f: -1, thr: 0, lv: value, rv: value };
  if (depth >= 2 || idx.length < 10) return node;
  let best: { sse: number; thr: number; left: number[]; right: number[] } | null = null;
  const sorted = [...idx].sort((a, b) => (x[a] ?? 0) - (x[b] ?? 0));
  for (let q = 1; q < 16; q++) {
    const thr = x[sorted[Math.floor((q / 16) * sorted.length)] ?? 0] ?? 0;
    const left = idx.filter((i) => (x[i] ?? 0) < thr);
    const right = idx.filter((i) => (x[i] ?? 0) >= thr);
    if (left.length < 5 || right.length < 5) continue;
    const lm = mean(left.map((i) => resid[i] ?? 0)), rm = mean(right.map((i) => resid[i] ?? 0));
    const sse = left.reduce((s, i) => s + ((resid[i] ?? 0) - lm) ** 2, 0) + right.reduce((s, i) => s + ((resid[i] ?? 0) - rm) ** 2, 0);
    if (!best || sse < best.sse) best = { sse, thr, left, right };
  }
  if (!best) return node;
  node.f = 0; node.thr = best.thr;
  node.l2 = fitRegTree1D(x, resid, best.left, depth + 1);
  node.r2 = fitRegTree1D(x, resid, best.right, depth + 1);
  return node;
}
function predictStump(t: Stump, x: number): number {
  if (t.f < 0 || !t.l2 || !t.r2) return t.lv;
  return x < t.thr ? predictStump(t.l2, x) : predictStump(t.r2, x);
}
function runBoosting(rounds: number, dropRate: number) {
  const { x, y } = DART_TRAIN;
  const init = mean(y); const lr = 0.5;
  const trees: Stump[] = []; const weights: number[] = [];
  const r = rng(2024);
  const curve: number[] = [];
  let droppedTotal = 0;
  const predictAll = (data: DartData, skip: Set<number>) =>
    data.x.map((xi) => init + trees.reduce((s, t, i) => (skip.has(i) ? s : s + (weights[i] ?? 0) * predictStump(t, xi)), 0));
  for (let round = 0; round < rounds; round++) {
    const dropped = new Set<number>();
    if (dropRate > 0) trees.forEach((_, i) => { if (r() < dropRate) dropped.add(i); });
    droppedTotal += dropped.size;
    const preds = predictAll(DART_TRAIN, dropped);
    const resid = y.map((v, i) => v - (preds[i] ?? 0));
    const tree = fitRegTree1D(x, resid, x.map((_, i) => i), 0);
    const k = dropped.size;
    if (k > 0) dropped.forEach((i) => { weights[i] = (weights[i] ?? 0) * (k / (k + 1)); });
    trees.push(tree);
    weights.push(lr / (k + 1));
    const testPred = predictAll(DART_TEST, new Set());
    curve.push(mean(DART_TEST.y.map((v, i) => (v - (testPred[i] ?? 0)) ** 2)));
  }
  const trainPred = predictAll(DART_TRAIN, new Set());
  return {
    curve, weights,
    trainMse: mean(y.map((v, i) => (v - (trainPred[i] ?? 0)) ** 2)),
    testMse: curve[curve.length - 1] ?? 0,
    avgDropped: rounds ? droppedTotal / rounds : 0,
    firstShare: (weights[0] ?? 0) / Math.max(1e-9, weights.reduce((s, v) => s + v, 0)),
  };
}
function DartViz() {
  const [dropRate, setDropRate] = useState(0.1);
  const [rounds, setRounds] = useState(50);
  const dart = useMemo(() => runBoosting(rounds, dropRate), [rounds, dropRate]);
  const gbm = useMemo(() => runBoosting(rounds, 0), [rounds]);
  const maxMse = Math.max(...dart.curve, ...gbm.curve, 0.01);
  const line = (curve: number[]) => curve.map((v, i) =>
    `${16 + (i / Math.max(1, rounds - 1)) * 328},${180 - (v / maxMse) * 150}`).join(" ");
  const maxW = Math.max(...dart.weights, 0.001);
  return (
    <div>
      <Stage label="DART versus standard gradient boosting test MSE by round">
        <svg viewBox="0 0 360 212" className="w-full" aria-hidden>
          <polyline points={line(gbm.curve)} fill="none" stroke={INDIGO} strokeWidth={2} />
          <polyline points={line(dart.curve)} fill="none" stroke={TEAL} strokeWidth={2.5} />
          <text x={16} y={24} fill={TEAL} fontSize={11} fontFamily="IBM Plex Mono">DART test MSE</text>
          <text x={16} y={40} fill={INDIGO} fontSize={11} fontFamily="IBM Plex Mono">standard GBM test MSE</text>
          <text x={16} y={210} fill={DIMT} fontSize={10} fontFamily="IBM Plex Mono">x = boosting rounds · lower is better</text>
        </svg>
        <div className="flex items-end gap-[2px] h-12 mt-1" aria-label="DART tree weights">
          {dart.weights.map((w, i) => (
            <div key={i} className="flex-1 rounded-t" style={{ height: `${Math.max(6, (w / maxW) * 100)}%`, background: i === 0 ? YELLOW : TEAL, opacity: 0.85 }} />
          ))}
        </div>
        <div className="font-mono2 text-[10px]" style={{ color: DIMT }}>tree weights (first tree in yellow)</div>
        <Readout items={[
          ["DART test MSE", dart.testMse.toFixed(3)],
          ["GBM test MSE", gbm.testMse.toFixed(3)],
          ["DART train MSE", dart.trainMse.toFixed(3)],
          ["avg trees dropped/round", dart.avgDropped.toFixed(1)],
          ["first-tree weight share", `${(dart.firstShare * 100).toFixed(1)}% (GBM ${(gbm.firstShare * 100).toFixed(1)}%)`],
        ]} />
      </Stage>
      <Slider label="Drop rate" value={dropRate} min={0} max={0.5} step={0.05} onChange={setDropRate} format={(v) => v.toFixed(2)} />
      <Slider label="Boosting rounds" value={rounds} min={10} max={80} step={5} onChange={setRounds} />
      <p className="text-sm text-[var(--dim)] mt-2">In standard boosting the first trees grab most of the signal and later trees only polish residuals — the ensemble over-specializes to early trees. DART (Dropout Additive Regression Trees, XGBoost&apos;s <span className="font-mono2">dart</span> booster) randomly drops a fraction of existing trees each round, fits the new tree to the dropped ensemble&apos;s residuals, then rescales: dropped trees × k/(k+1), new tree × 1/(k+1) where k trees were dropped. Contributions spread across trees (watch the weight bars flatten as drop rate rises), which often improves generalization on noisy data.</p>
    </div>
  );
}

/* ---------- MoE shared: router scores with popularity skew ---------- */
function routerScores(nTokens: number, nExperts: number, skew: number, seed: number): number[][] {
  const r = rng(seed);
  // expert popularity: geometric decay controlled by skew
  const pop = Array.from({ length: nExperts }, (_, e) => Math.exp(-skew * e * 0.9));
  const popSum = pop.reduce((s, v) => s + v, 0);
  return Array.from({ length: nTokens }, () => {
    // token's preferred expert drawn from popularity
    let x = r() * popSum; let pref = 0;
    while (pref < nExperts - 1 && x > (pop[pref] ?? 0)) { x -= pop[pref] ?? 0; pref++; }
    return Array.from({ length: nExperts }, (_, e) => gauss(r) * 0.7 + (e === pref ? 1.6 : 0));
  });
}
function UtilBars({ util, capacity, label }: { util: number[]; capacity?: number; label: string }) {
  const max = Math.max(...util, capacity ?? 0, 1);
  return (
    <div className="space-y-1.5" aria-label={label}>
      {util.map((u, e) => (
        <div key={e} className="flex items-center gap-2 text-sm">
          <span className="w-20 shrink-0 font-mono2 text-xs" style={{ color: DIMT }}>expert {e + 1}</span>
          <div className="flex-1 h-3.5 rounded-full bg-white/10 overflow-hidden relative">
            <div className="h-3.5 rounded-full viz-move" style={{ width: `${(u / max) * 100}%`, background: PALETTE[e % PALETTE.length] }} />
            {capacity !== undefined && (
              <div className="absolute top-0 bottom-0 w-[2px] bg-white/80" style={{ left: `${(capacity / max) * 100}%` }} />
            )}
          </div>
          <span className="font-mono2 text-xs w-14 text-right">{u} tokens</span>
        </div>
      ))}
      {capacity !== undefined && <div className="font-mono2 text-[10px]" style={{ color: DIMT }}>white tick = capacity per expert</div>}
    </div>
  );
}

/* ---------- 6. Expert-Choice Routing ---------- */
function ExpertChoiceViz() {
  const [mode, setMode] = useState<"expert" | "token">("expert");
  const [nTokens, setNTokens] = useState(64);
  const [skew, setSkew] = useState(0.7);
  const E = 8, K = 2;
  const res = useMemo(() => {
    const scores = routerScores(nTokens, E, skew, 606);
    const capacity = Math.ceil((nTokens * K) / E);
    const assigned = new Array(nTokens).fill(0) as number[];
    const util = new Array(E).fill(0) as number[];
    let droppedAssignments = 0;
    if (mode === "expert") {
      // each expert picks its top-capacity tokens: perfect balance by construction
      for (let e = 0; e < E; e++) {
        const order = scores.map((s, t) => ({ t, v: s[e] ?? 0 })).sort((a, b) => b.v - a.v);
        order.slice(0, capacity).forEach(({ t }) => { assigned[t] = (assigned[t] ?? 0) + 1; util[e] = (util[e] ?? 0) + 1; });
      }
    } else {
      // token-choice top-k with capacity: overflow assignments dropped
      const order = scores.map((s, t) => ({ t, top: s.map((v, e) => ({ v, e })).sort((a, b) => b.v - a.v).slice(0, K) }));
      // process strongest preferences first
      order.sort((a, b) => ((b.top[0]?.v ?? 0) - (a.top[0]?.v ?? 0)));
      for (const { t, top } of order) {
        for (const { e } of top) {
          if ((util[e] ?? 0) < capacity) { util[e] = (util[e] ?? 0) + 1; assigned[t] = (assigned[t] ?? 0) + 1; }
          else droppedAssignments++;
        }
      }
    }
    return {
      util, capacity, droppedAssignments,
      zeroTokens: assigned.filter((a) => a === 0).length,
      multiTokens: assigned.filter((a) => a > K).length,
      avgPerToken: mean(assigned),
      imbalance: Math.max(...util) / Math.max(1, Math.min(...util)),
    };
  }, [mode, nTokens, skew]);
  return (
    <div>
      <Stage label="Expert-choice versus token-choice routing balance">
        <UtilBars util={res.util} capacity={res.capacity} label="Tokens per expert" />
        <Readout items={[
          ["routing", mode === "expert" ? "expert-choice" : "token-choice top-2"],
          ["capacity/expert", `${res.capacity}`],
          ["tokens with 0 experts", `${res.zeroTokens} (${((res.zeroTokens / nTokens) * 100).toFixed(0)}%)`],
          ["tokens with >2 experts", `${res.multiTokens}`],
          ["dropped assignments", `${res.droppedAssignments}`],
          ["max/min load", `${res.imbalance.toFixed(2)}×`],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary={mode === "expert"} pressed={mode === "expert"} onClick={() => setMode("expert")}>Expert-choice</Btn>
        <Btn primary={mode === "token"} pressed={mode === "token"} onClick={() => setMode("token")}>Token-choice (top-2)</Btn>
      </div>
      <Slider label="Tokens in batch" value={nTokens} min={32} max={128} step={8} onChange={setNTokens} />
      <Slider label="Expert popularity skew" value={skew} min={0} max={1.5} step={0.1} onChange={setSkew} format={(v) => v.toFixed(1)} />
      <p className="text-sm text-[var(--dim)] mt-2">Token-choice routing lets each token pick its top-k experts — popular experts overflow their capacity and assignments get dropped, unpopular ones idle. Expert-choice flips it: each expert picks its top-capacity tokens, so load is <em>perfectly balanced by construction</em> and nothing overflows. The price: a token may be picked by many experts or by none at all (it then passes through the residual). Raise the skew and compare dropped assignments vs zero-expert tokens.</p>
    </div>
  );
}

/* ---------- 7. MoE Load Balancing & Auxiliary Loss ---------- */
function LoadBalanceViz() {
  const [alpha, setAlpha] = useState(0.1);
  const [steps, setSteps] = useState(120);
  const E = 8;
  const quality = [1.0, 0.92, 0.85, 0.78, 0.7, 0.62, 0.55, 0.48];
  const res = useMemo(() => {
    // Router bias b trained by gradient descent on: -quality + alpha * E * sum(f_e^2)
    // where f = softmax(2*quality + b) is the fraction of tokens per expert.
    const bias = new Array(E).fill(0) as number[];
    const fractions = (b: number[]) => {
      const logits = quality.map((q, e) => 2 * q + (b[e] ?? 0));
      const m = Math.max(...logits);
      const ex = logits.map((v) => Math.exp(v - m));
      const s = ex.reduce((a, v) => a + v, 0);
      return ex.map((v) => v / s);
    };
    const objective = (b: number[]) => {
      const f = fractions(b);
      return -f.reduce((s, v, e) => s + v * (quality[e] ?? 0), 0) + alpha * E * f.reduce((s, v) => s + v * v, 0);
    };
    const lr = 0.6;
    for (let step = 0; step < steps; step++) {
      const grad = bias.map((_, e) => {
        const bp = [...bias]; bp[e] = (bp[e] ?? 0) + 1e-4;
        const bm = [...bias]; bm[e] = (bm[e] ?? 0) - 1e-4;
        return (objective(bp) - objective(bm)) / 2e-4;
      });
      for (let e = 0; e < E; e++) bias[e] = (bias[e] ?? 0) - lr * (grad[e] ?? 0);
    }
    const f = fractions(bias);
    const entropy = -f.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0);
    return {
      f, entropy,
      auxLoss: E * f.reduce((s, v) => s + v * v, 0),
      quality: f.reduce((s, v, e) => s + v * (quality[e] ?? 0), 0),
      maxShare: Math.max(...f),
    };
  }, [alpha, steps]);
  return (
    <div>
      <Stage label="Expert utilization under auxiliary load balancing loss">
        <div className="space-y-1.5">
          {res.f.map((v, e) => (
            <Bar key={e} label={`expert ${e + 1} (q=${(quality[e] ?? 0).toFixed(2)})`} v={v} max={1}
              color={PALETTE[e % PALETTE.length] as string} text={`${(v * 100).toFixed(1)}%`} />
          ))}
        </div>
        <Readout items={[
          ["aux loss E·Σf²", `${res.auxLoss.toFixed(2)} (min 1.00)`],
          ["routing entropy", `${res.entropy.toFixed(2)} / ${Math.log(E).toFixed(2)}`],
          ["max expert share", `${(res.maxShare * 100).toFixed(0)}%`],
          ["avg expert quality", res.quality.toFixed(3)],
        ]} />
      </Stage>
      <Slider label="Aux-loss coefficient α" value={alpha} min={0} max={1} step={0.02} onChange={setAlpha} format={(v) => v.toFixed(2)} />
      <Slider label="Router training steps" value={steps} min={0} max={300} step={10} onChange={setSteps} />
      <p className="text-sm text-[var(--dim)] mt-2">Left alone, routers collapse: the best expert gets picked more, trains more, gets picked even more — a rich-get-richer loop that starves the rest. The auxiliary load-balancing loss (Switch/GShard) penalizes uneven token fractions f: L_aux = E · Σ f_e · P_e, minimized at perfectly uniform routing. Here the router bias is trained by real gradient descent on quality vs α·L_aux. α = 0 collapses onto expert 1; too-large α forces uniform routing onto weak experts and quality drops. Production values are small (α ≈ 0.01) — just enough to prevent collapse.</p>
    </div>
  );
}

/* ---------- 8. Shared & Fine-Grained Experts (DeepSeekMoE) ---------- */
function comb(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  let res = 1;
  for (let i = 0; i < k; i++) res = (res * (n - i)) / (i + 1);
  return Math.round(res);
}
function DeepSeekMoeViz() {
  const [split, setSplit] = useState(4);
  const [shared, setShared] = useState(1);
  const [topK, setTopK] = useState(6);
  const baseExperts = 8;
  const routed = baseExperts * split;
  const k = Math.min(topK, routed);
  const totalParams = shared + baseExperts; // in units of one coarse expert
  const activeParams = shared + k / split;
  const combos = comb(routed, k);
  const coarseCombos = comb(baseExperts, Math.max(1, Math.ceil(k / split)));
  const r = rng(88);
  const scores = Array.from({ length: routed }, () => r());
  const chosen = new Set(scores.map((v, i) => ({ v, i })).sort((a, b) => b.v - a.v).slice(0, k).map((x) => x.i));
  return (
    <div>
      <Stage label="DeepSeekMoE shared and fine-grained expert layout">
        <div className="font-mono2 text-xs mb-1.5" style={{ color: DIMT }}>shared experts (always active, capture common knowledge)</div>
        <div className="flex gap-1.5 mb-3">
          {Array.from({ length: Math.max(shared, 0) }, (_, i) => (
            <span key={i} className="px-2.5 py-1.5 rounded-lg font-mono2 text-xs" style={{ background: YELLOW, color: "#101826" }}>shared {i + 1}</span>
          ))}
          {shared === 0 && <span className="font-mono2 text-xs" style={{ color: DIMT }}>none — common knowledge must be duplicated in routed experts</span>}
        </div>
        <div className="font-mono2 text-xs mb-1.5" style={{ color: DIMT }}>routed experts ({routed} fine-grained, top-{k} lit for one token)</div>
        <div className="flex flex-wrap gap-1">
          {Array.from({ length: routed }, (_, i) => (
            <span key={i} className="w-6 h-6 rounded-md inline-flex items-center justify-center font-mono2 text-[9px]"
              style={{ background: chosen.has(i) ? TEAL : "rgba(255,255,255,0.10)", color: chosen.has(i) ? "#101826" : DIMT }}>
              {i + 1}
            </span>
          ))}
        </div>
        <Readout items={[
          ["routed experts", `${routed} (= 8 × ${split})`],
          ["expert size", `1/${split} of coarse`],
          ["total params", `${totalParams} units`],
          ["active params/token", `${activeParams.toFixed(2)} units`],
          ["expert combinations C(n,k)", combos.toLocaleString("en-IN")],
          ["coarse equivalent", coarseCombos.toLocaleString("en-IN")],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Expert split factor">
        {[1, 2, 4, 8].map((m) => (
          <Btn key={m} primary={split === m} pressed={split === m} onClick={() => setSplit(m)}>split ×{m}</Btn>
        ))}
      </div>
      <Slider label="Shared experts" value={shared} min={0} max={2} step={1} onChange={setShared} />
      <Slider label="Activated routed experts (top-k)" value={topK} min={1} max={16} step={1} onChange={setTopK} />
      <p className="text-sm text-[var(--dim)] mt-2">DeepSeekMoE makes two changes at constant parameter and compute budget. <strong>Fine-grained segmentation:</strong> split each expert into m smaller ones and activate proportionally more — the number of possible expert combinations explodes (watch C(n,k)), so tokens find far more specialized mixtures. <strong>Shared expert isolation:</strong> one always-on expert absorbs common knowledge (grammar, formatting) so routed experts stop redundantly re-learning it and specialize properly. DeepSeek-V2/V3 use exactly this recipe.</p>
    </div>
  );
}

/* ---------- 9. Switch Transformer & Capacity Factor ---------- */
function SwitchViz() {
  const [capacityFactor, setCapacityFactor] = useState(1.25);
  const [skew, setSkew] = useState(0.4);
  const N = 128, E = 8;
  const res = useMemo(() => {
    const scores = routerScores(N, E, skew, 909);
    const capacity = Math.ceil(capacityFactor * (N / E));
    const util = new Array(E).fill(0) as number[];
    let dropped = 0;
    // top-1 routing; process in token order, overflow dropped (residual bypass)
    for (let t = 0; t < N; t++) {
      const s = scores[t] as number[];
      const best = s.indexOf(Math.max(...s));
      if ((util[best] ?? 0) < capacity) util[best] = (util[best] ?? 0) + 1;
      else dropped++;
    }
    const idle = util.reduce((sum, u) => sum + Math.max(0, capacity - u), 0);
    return { util, capacity, dropped, idle };
  }, [capacityFactor, skew]);
  return (
    <div>
      <Stage label="Switch Transformer expert capacity and dropped tokens">
        <UtilBars util={res.util} capacity={res.capacity} label="Tokens per expert with capacity" />
        <Readout items={[
          ["tokens", `${N}`],
          ["capacity/expert", `${res.capacity} (cf ${capacityFactor.toFixed(2)} × ${N / E})`],
          ["dropped tokens", `${res.dropped} (${((res.dropped / N) * 100).toFixed(1)}%)`],
          ["idle capacity slots", `${res.idle}`],
        ]} />
      </Stage>
      <Slider label="Capacity factor" value={capacityFactor} min={0.5} max={2.5} step={0.25} onChange={setCapacityFactor} format={(v) => v.toFixed(2)} />
      <Slider label="Expert popularity skew" value={skew} min={0} max={1.5} step={0.1} onChange={setSkew} format={(v) => v.toFixed(1)} />
      <p className="text-sm text-[var(--dim)] mt-2">Switch Transformer simplified MoE to top-1 routing — each token goes to exactly one expert — and made it train at trillion-parameter scale. Each expert has a fixed buffer: capacity = capacity_factor × (tokens / experts). Tokens beyond capacity are <em>dropped</em>: they skip the expert layer via the residual connection. Capacity factor 1.0 is compute-minimal but drops tokens under any imbalance; 1.25 is the usual training compromise, higher at eval. Raise the skew to see why load balancing matters.</p>
    </div>
  );
}

/* ---------- 10. Router Z-Loss ---------- */
function ZLossViz() {
  const [coeff, setCoeff] = useState(0.02);
  const [scale, setScale] = useState(6);
  const [steps, setSteps] = useState(60);
  const E = 8, T = 32;
  const res = useMemo(() => {
    const r = rng(1234);
    // token router logits: large scale = overconfident, saturated softmax
    let logits = Array.from({ length: T }, () => {
      const pref = Math.floor(r() * E);
      return Array.from({ length: E }, (_, e) => gauss(r) * scale + (e === pref ? scale * 0.8 : 0));
    });
    const targets = logits.map((z) => z.indexOf(Math.max(...z)));
    const stats = (L: number[][]) => {
      let lseSum = 0, entSum = 0, maxPSum = 0, absSum = 0;
      for (const z of L) {
        const m = Math.max(...z);
        const ex = z.map((v) => Math.exp(v - m));
        const s = ex.reduce((a, v) => a + v, 0);
        const lse = m + Math.log(s);
        lseSum += lse; absSum += mean(z.map(Math.abs));
        const p = ex.map((v) => v / s);
        entSum += -p.reduce((a, v) => a + (v > 0 ? v * Math.log(v) : 0), 0);
        maxPSum += Math.max(...p);
      }
      return { lse: lseSum / T, entropy: entSum / T, maxP: maxPSum / T, meanAbs: absSum / T, zloss: (lseSum / T) ** 2 };
    };
    const before = stats(logits);
    const lr = 0.15;
    for (let step = 0; step < steps; step++) {
      logits = logits.map((z, t) => {
        const m = Math.max(...z);
        const ex = z.map((v) => Math.exp(v - m));
        const s = ex.reduce((a, v) => a + v, 0);
        const lse = m + Math.log(s);
        return z.map((v, e) => {
          const p = (ex[e] ?? 0) / s;
          // gradient of coeff * lse^2  +  cross-entropy task gradient toward target expert
          const grad = coeff * 2 * lse * p + 0.3 * (p - (e === targets[t] ? 1 : 0));
          return v - lr * grad;
        });
      });
    }
    return { before, after: stats(logits) };
  }, [coeff, scale, steps]);
  const maxV = Math.max(res.before.meanAbs, res.after.meanAbs, 1);
  return (
    <div>
      <Stage label="Router logit magnitude before and after z-loss training">
        <div className="space-y-1.5">
          <Bar label="mean |logit| before" v={res.before.meanAbs} max={maxV} color={RED} text={res.before.meanAbs.toFixed(2)} />
          <Bar label="mean |logit| after" v={res.after.meanAbs} max={maxV} color={TEAL} text={res.after.meanAbs.toFixed(2)} />
          <Bar label="logsumexp before" v={res.before.lse} max={Math.max(res.before.lse, res.after.lse, 1)} color={RED} text={res.before.lse.toFixed(2)} />
          <Bar label="logsumexp after" v={res.after.lse} max={Math.max(res.before.lse, res.after.lse, 1)} color={TEAL} text={res.after.lse.toFixed(2)} />
        </div>
        <Readout items={[
          ["z-loss (LSE²)", `${res.before.zloss.toFixed(1)} → ${res.after.zloss.toFixed(1)}`],
          ["routing entropy", `${res.before.entropy.toFixed(2)} → ${res.after.entropy.toFixed(2)}`],
          ["max router prob", `${res.before.maxP.toFixed(2)} → ${res.after.maxP.toFixed(2)}`],
        ]} />
      </Stage>
      <Slider label="Z-loss coefficient" value={coeff} min={0} max={0.05} step={0.005} onChange={setCoeff} format={(v) => v.toFixed(3)} />
      <Slider label="Initial logit scale" value={scale} min={1} max={10} step={0.5} onChange={setScale} format={(v) => v.toFixed(1)} />
      <Slider label="Training steps" value={steps} min={0} max={150} step={10} onChange={setSteps} />
      <p className="text-sm text-[var(--dim)] mt-2">Router logits can grow huge during MoE training: softmax saturates, gradients vanish, and bf16 rounding turns routing decisions into noise — a known source of training instability and loss spikes. ST-MoE&apos;s router z-loss adds coeff · (log Σ exp(z))², penalizing large logsumexp and keeping logits small and well-conditioned. Here logits train under a task gradient plus z-loss: set the coefficient to 0 and watch magnitude stay large; raise it and logits shrink while routing stays decisive. ST-MoE used coeff ≈ 0.001.</p>
    </div>
  );
}

export const VIZ18: Record<string, () => React.ReactElement> = {
  "ml-extra-trees-extremely-randomized-trees": ExtraTreesViz,
  "ml-lightgbm-leaf-wise-growth-histograms": LightGbmViz,
  "ml-catboost-ordered-boosting-target-statistics": CatBoostViz,
  "ml-oblivious-decision-trees": ObliviousViz,
  "ml-dart-dropout-additive-regression-trees": DartViz,
  "ai-expert-choice-routing": ExpertChoiceViz,
  "ai-moe-load-balancing-auxiliary-loss": LoadBalanceViz,
  "ai-shared-fine-grained-experts-deepseekmoe": DeepSeekMoeViz,
  "ai-switch-transformer-capacity-factor": SwitchViz,
  "ai-router-z-loss-routing-stability": ZLossViz,
};
