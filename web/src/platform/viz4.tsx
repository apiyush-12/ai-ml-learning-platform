"use client";

// Batch 4 interactive visualizations. Simulations compute real values
// (stump boosting, DBSCAN, ROC/AUC, IVF recall) on small fixed datasets.
import { useEffect, useMemo, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";
const GREEN = "#34d399"; const ORANGE = "#fb923c";

function Stage({ children, label }: { children: React.ReactNode; label: string }) {
  return <div role="img" aria-label={label} className="rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-4 sm:p-6 overflow-hidden shadow-xl">{children}</div>;
}
function Slider({ label, value, min, max, step, onChange, format }: {
  label: string; value: number; min: number; max: number; step: number;
  onChange: (v: number) => void; format?: (v: number) => string;
}) {
  return (
    <label className="flex items-center gap-3 text-sm min-h-[40px]">
      <span className="w-36 shrink-0 text-[var(--dim)]">{label}</span>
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
    <div className="flex items-center gap-2.5 text-sm">
      <span className="w-28 shrink-0 font-mono2 text-xs" style={{ color: DIMT }}>{label}</span>
      <div className="flex-1 h-3.5 rounded-full" style={{ background: "rgba(255,255,255,0.08)" }}>
        <div className="h-3.5 rounded-full" style={{ width: `${Math.min(100, Math.abs(v) / max * 100)}%`, background: color, transition: "width .3s" }} />
      </div>
      <span className="font-mono2 w-16 text-right text-xs">{text}</span>
    </div>
  );
}
function usePlay(playing: boolean, tick: () => void, ms = 650) {
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(tick, ms);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing]);
}

/* ---------- Gradient Boosting & XGBoost ---------- */
const GB_TRAIN: [number, number][] = [[0, 2.1], [1, 3.4], [2, 5.2], [3, 4.4], [4, 6.1], [5, 7.6], [6, 7.0], [7, 8.6], [8, 9.4], [9, 9.0], [10, 10.3], [11, 10.0]];
const GB_TEST: [number, number][] = [[0.5, 2.9], [2.5, 4.6], [4.5, 6.4], [6.5, 7.9], [8.5, 8.8], [10.5, 10.6]];
type TreeNode = { leaf: number } | { split: number; left: TreeNode; right: TreeNode };
function fitTree(pts: [number, number][], depth: number): TreeNode {
  const mean = pts.reduce((s, p) => s + p[1], 0) / Math.max(1, pts.length);
  if (depth === 0 || pts.length < 4) return { leaf: mean };
  let best: { split: number; sse: number; l: [number, number][]; r: [number, number][] } | null = null;
  const xs = [...new Set(pts.map((p) => p[0]))].sort((a, b) => a - b);
  for (let i = 0; i < xs.length - 1; i++) {
    const split = ((xs[i] as number) + (xs[i + 1] as number)) / 2;
    const l = pts.filter((p) => p[0] <= split); const r = pts.filter((p) => p[0] > split);
    if (l.length < 2 || r.length < 2) continue;
    const sse = [l, r].reduce((s, g) => {
      const m = g.reduce((a, p) => a + p[1], 0) / g.length;
      return s + g.reduce((a, p) => a + (p[1] - m) ** 2, 0);
    }, 0);
    if (!best || sse < best.sse) best = { split, sse, l, r };
  }
  if (!best) return { leaf: mean };
  return { split: best.split, left: fitTree(best.l, depth - 1), right: fitTree(best.r, depth - 1) };
}
function treePredict(t: TreeNode, x: number): number {
  return "leaf" in t ? t.leaf : treePredict(x <= t.split ? t.left : t.right, x);
}
export function GradientBoostingViz() {
  const [eta, setEta] = useState(0.3);
  const [trees, setTrees] = useState(1);
  const [playing, setPlaying] = useState(false);
  const MAXT = 30;
  const stages = useMemo(() => {
    const mean = GB_TRAIN.reduce((s, p) => s + p[1], 0) / GB_TRAIN.length;
    let trainPred = GB_TRAIN.map(() => mean);
    let testPred = GB_TEST.map(() => mean);
    const out: { trainPred: number[]; trainErr: number; testErr: number }[] = [];
    const err = (data: [number, number][], pred: number[]) =>
      data.reduce((s, p, i) => s + (p[1] - (pred[i] as number)) ** 2, 0) / data.length;
    out.push({ trainPred: [...trainPred], trainErr: err(GB_TRAIN, trainPred), testErr: err(GB_TEST, testPred) });
    for (let m = 0; m < MAXT; m++) {
      const resid: [number, number][] = GB_TRAIN.map((p, i) => [p[0], p[1] - (trainPred[i] as number)]);
      const tree = fitTree(resid, 2);
      trainPred = trainPred.map((v, i) => v + eta * treePredict(tree, (GB_TRAIN[i] as [number, number])[0]));
      testPred = testPred.map((v, i) => v + eta * treePredict(tree, (GB_TEST[i] as [number, number])[0]));
      out.push({ trainPred: [...trainPred], trainErr: err(GB_TRAIN, trainPred), testErr: err(GB_TEST, testPred) });
    }
    return out;
  }, [eta]);
  const cur = stages[Math.min(trees, MAXT)] as typeof stages[number];
  const residuals = GB_TRAIN.map((p, i) => p[1] - (cur.trainPred[i] as number));
  const maxResid = Math.max(0.4, ...residuals.map(Math.abs));
  usePlay(playing, () => setTrees((t) => { if (t >= MAXT) { setPlaying(false); return t; } return t + 1; }), 420);
  const W = 560, H = 230, px = (x: number) => 34 + (x / 11) * (W - 52), py = (y: number) => H - 26 - (y / 12) * (H - 46);
  const errPath = (key: "trainErr" | "testErr") => stages.slice(0, trees + 1)
    .map((s, i) => `${i === 0 ? "M" : "L"}${(34 + (i / MAXT) * (W - 52)).toFixed(1)},${(196 - Math.min(4, s[key]) / 4 * 130).toFixed(1)}`).join(" ");
  return (
    <div>
      <Stage label={`Gradient boosting with ${trees} trees, learning rate ${eta}, train MSE ${cur.trainErr.toFixed(2)}, test MSE ${cur.testErr.toFixed(2)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden>
          {[0, 4, 8, 12].map((y) => <g key={y}><line x1={34} x2={W - 18} y1={py(y)} y2={py(y)} stroke={GRID} /><text x={4} y={py(y) + 4} fill={DIMT} fontSize={11} fontFamily="monospace">{y}</text></g>)}
          <polyline fill="none" stroke={YELLOW} strokeWidth={2.5} style={{ transition: "all .35s" }}
            points={GB_TRAIN.map((p, i) => `${px(p[0])},${py(cur.trainPred[i] as number)}`).join(" ")} />
          {GB_TRAIN.map((p, i) => (
            <g key={i}>
              <line x1={px(p[0])} x2={px(p[0])} y1={py(p[1])} y2={py(cur.trainPred[i] as number)} stroke={PINK} strokeWidth={1.4} strokeDasharray="3 3" style={{ transition: "all .35s" }} />
              <circle cx={px(p[0])} cy={py(p[1])} r={5} fill={TEAL} />
            </g>
          ))}
          {GB_TEST.map((p, i) => <circle key={`t${i}`} cx={px(p[0])} cy={py(p[1])} r={4.5} fill="none" stroke={INDIGO} strokeWidth={2} />)}
          <text x={40} y={20} fill={DIMT} fontSize={11} fontFamily="monospace">● train  ○ test  — ensemble prediction  ┊ residual</text>
        </svg>
        <p className="font-mono2 text-xs mt-2 mb-1.5" style={{ color: DIMT }}>RESIDUALS the next tree must fit (y − prediction)</p>
        <div className="flex items-end gap-1.5 h-16" aria-hidden>
          {residuals.map((r, i) => (
            <div key={i} className="flex-1 flex flex-col items-center justify-end h-full">
              <div className="w-full rounded-t" style={{ height: `${Math.abs(r) / maxResid * 78}%`, minHeight: 2, background: r >= 0 ? TEAL : PINK, transition: "height .35s" }} />
              <span className="font-mono2 text-[9px] mt-1" style={{ color: DIMT }}>{r.toFixed(1)}</span>
            </div>
          ))}
        </div>
        <svg viewBox={`0 0 ${W} 215`} className="w-full mt-3" aria-hidden>
          <line x1={34} x2={W - 18} y1={196} y2={196} stroke={GRID} />
          <path d={errPath("trainErr")} fill="none" stroke={TEAL} strokeWidth={2.5} />
          <path d={errPath("testErr")} fill="none" stroke={INDIGO} strokeWidth={2.5} />
          <text x={40} y={24} fill={TEAL} fontSize={12} fontFamily="monospace">train MSE {cur.trainErr.toFixed(2)}</text>
          <text x={190} y={24} fill={INDIGO} fontSize={12} fontFamily="monospace">test MSE {cur.testErr.toFixed(2)}</text>
          <text x={W - 170} y={212} fill={DIMT} fontSize={11} fontFamily="monospace">trees → {MAXT}</text>
        </svg>
        <Readout items={[["trees", String(trees)], ["learning rate η", eta.toFixed(2)], ["train MSE", cur.trainErr.toFixed(3)], ["test MSE", cur.testErr.toFixed(3)]]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Trees (n_estimators)" value={trees} min={0} max={MAXT} step={1} onChange={(v) => { setTrees(v); setPlaying(false); }} />
        <Slider label="Learning rate η" value={eta} min={0.05} max={1} step={0.05} onChange={setEta} format={(v) => v.toFixed(2)} />
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn primary disabled={trees >= MAXT} onClick={() => setTrees(Math.min(MAXT, trees + 1))}>Add one tree →</Btn>
        <Btn onClick={() => { if (trees >= MAXT) setTrees(0); setPlaying((p) => !p); }}>{playing ? "Pause" : "▶ Play boosting"}</Btn>
        <Btn onClick={() => { setTrees(0); setPlaying(false); }}>Reset</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Real depth-2 trees fit the residuals live. Small η needs more trees but generalizes better; η=1 chases noise and test error turns up — early stopping catches the bottom.</p>
    </div>
  );
}

/* ---------- ROC-AUC & Threshold Tuning ---------- */
const ROC_POS = [0.97, 0.93, 0.9, 0.87, 0.84, 0.8, 0.77, 0.73, 0.69, 0.65, 0.6, 0.55, 0.48, 0.42, 0.35, 0.28];
const ROC_NEG = [0.82, 0.74, 0.68, 0.62, 0.57, 0.52, 0.47, 0.43, 0.39, 0.35, 0.31, 0.27, 0.24, 0.2, 0.17, 0.14, 0.11, 0.08, 0.05, 0.03];
export function RocViz() {
  const [thr, setThr] = useState(0.5);
  const tp = ROC_POS.filter((s) => s >= thr).length, fn = ROC_POS.length - tp;
  const fp = ROC_NEG.filter((s) => s >= thr).length, tn = ROC_NEG.length - fp;
  const tpr = tp / ROC_POS.length, fpr = fp / ROC_NEG.length;
  const precision = tp + fp ? tp / (tp + fp) : 1, recall = tpr;
  const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;
  const auc = useMemo(() => {
    let wins = 0;
    for (const p of ROC_POS) for (const n of ROC_NEG) wins += p > n ? 1 : p === n ? 0.5 : 0;
    return wins / (ROC_POS.length * ROC_NEG.length);
  }, []);
  const curve = useMemo(() => {
    const ths = [1.01, ...[...ROC_POS, ...ROC_NEG].sort((a, b) => b - a), -0.01];
    return ths.map((t) => [
      ROC_NEG.filter((s) => s >= t).length / ROC_NEG.length,
      ROC_POS.filter((s) => s >= t).length / ROC_POS.length,
    ] as [number, number]);
  }, []);
  const W = 300, H = 260, px = (v: number) => 36 + v * (W - 52), py = (v: number) => H - 30 - v * (H - 52);
  const bins = Array.from({ length: 10 }, (_, i) => ({
    pos: ROC_POS.filter((s) => s >= i / 10 && s < (i + 1) / 10 + (i === 9 ? 0.01 : 0)).length,
    neg: ROC_NEG.filter((s) => s >= i / 10 && s < (i + 1) / 10 + (i === 9 ? 0.01 : 0)).length,
  }));
  const maxBin = Math.max(...bins.map((b) => Math.max(b.pos, b.neg)));
  return (
    <div>
      <Stage label={`ROC curve AUC ${auc.toFixed(2)}; threshold ${thr.toFixed(2)} gives TPR ${tpr.toFixed(2)}, FPR ${fpr.toFixed(2)}, precision ${precision.toFixed(2)}, recall ${recall.toFixed(2)}`}>
        <div className="grid sm:grid-cols-2 gap-4">
          <div>
            <p className="font-mono2 text-xs mb-1" style={{ color: DIMT }}>ROC CURVE · AUC = {auc.toFixed(3)} (shaded)</p>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden>
              <polygon fill="rgba(45,212,191,0.18)" points={`${px(0)},${py(0)} ${curve.map(([x, y]) => `${px(x)},${py(y)}`).join(" ")} ${px(1)},${py(0)}`} />
              <line x1={px(0)} y1={py(0)} x2={px(1)} y2={py(1)} stroke={DIMT} strokeDasharray="4 4" />
              <polyline fill="none" stroke={TEAL} strokeWidth={2.5} points={curve.map(([x, y]) => `${px(x)},${py(y)}`).join(" ")} />
              <line x1={px(fpr)} x2={px(fpr)} y1={py(0)} y2={py(tpr)} stroke={YELLOW} strokeDasharray="3 3" />
              <line x1={px(0)} x2={px(fpr)} y1={py(tpr)} y2={py(tpr)} stroke={YELLOW} strokeDasharray="3 3" />
              <circle cx={px(fpr)} cy={py(tpr)} r={7} fill={YELLOW} stroke="#101826" strokeWidth={2} style={{ transition: "all .2s" }} />
              <text x={px(0.55)} y={H - 8} fill={DIMT} fontSize={11} fontFamily="monospace">FPR →</text>
              <text x={2} y={py(0.95)} fill={DIMT} fontSize={11} fontFamily="monospace">TPR</text>
              <text x={px(0.62)} y={py(0.28)} fill={DIMT} fontSize={10} fontFamily="monospace">random</text>
            </svg>
          </div>
          <div>
            <p className="font-mono2 text-xs mb-1" style={{ color: DIMT }}>SCORE DISTRIBUTIONS · threshold line</p>
            <div className="relative h-[190px] flex items-end gap-1 pt-4" aria-hidden>
              {bins.map((b, i) => (
                <div key={i} className="flex-1 flex items-end justify-center gap-[2px] h-full">
                  <div className="w-[42%] rounded-t" style={{ height: `${b.pos / maxBin * 100}%`, background: TEAL, opacity: (i + 1) / 10 > thr ? 1 : 0.3, transition: "all .2s" }} />
                  <div className="w-[42%] rounded-t" style={{ height: `${b.neg / maxBin * 100}%`, background: PINK, opacity: (i + 1) / 10 > thr ? 1 : 0.3, transition: "all .2s" }} />
                </div>
              ))}
              <div className="absolute top-0 bottom-5 w-[2px]" style={{ left: `${thr * 100}%`, background: YELLOW, transition: "left .15s" }} />
            </div>
            <div className="flex justify-between font-mono2 text-[10px]" style={{ color: DIMT }}><span>0.0</span><span style={{ color: TEAL }}>■ positive</span><span style={{ color: PINK }}>■ negative</span><span>1.0</span></div>
            <div className="grid grid-cols-4 gap-2 mt-4 text-center font-mono2">
              {([["TP", tp, TEAL], ["FP", fp, PINK], ["FN", fn, ORANGE], ["TN", tn, DIMT]] as [string, number, string][]).map(([k, v, c]) => (
                <div key={k} className="rounded-xl py-2" style={{ background: "rgba(255,255,255,0.06)" }}>
                  <p className="text-lg" style={{ color: c }}>{v}</p><p className="text-[10px]" style={{ color: DIMT }}>{k}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
        <Readout items={[["threshold", thr.toFixed(2)], ["TPR/recall", recall.toFixed(2)], ["FPR", fpr.toFixed(2)], ["precision", precision.toFixed(2)], ["F1", f1.toFixed(2)], ["AUC", auc.toFixed(3)]]} />
      </Stage>
      <div className="mt-3">
        <Slider label="Decision threshold" value={thr} min={0} max={1} step={0.01} onChange={setThr} format={(v) => v.toFixed(2)} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-1">Slide left: recall climbs toward 1 but false alarms flood precision. The curve never changes — AUC grades the ranking; the threshold is your cost decision.</p>
    </div>
  );
}

/* ---------- Hyperparameter Tuning: Grid vs Random vs Bayesian ---------- */
function seeded(seed: number) {
  let s = seed;
  return () => { s = (s * 9301 + 49297) % 233280; return s / 233280; };
}
function tuneScore(x: number, y: number): number {
  const d1 = (x - 0.35) ** 2 + (y - 0.62) ** 2;
  const d2 = (x - 0.78) ** 2 + (y - 0.25) ** 2;
  return Math.min(0.99, 0.52 + 0.47 * Math.exp(-d1 / (2 * 0.17 ** 2)) + 0.14 * Math.exp(-d2 / (2 * 0.13 ** 2)));
}
type TuneStrategy = "grid" | "random" | "bayesian";
const TUNE_SEQUENCES: Record<TuneStrategy, [number, number][]> = (() => {
  const grid: [number, number][] = [];
  for (const y of [0.1, 0.3, 0.5, 0.7, 0.9]) for (const x of [0.1, 0.3, 0.5, 0.7, 0.9]) grid.push([x, y]);
  const rand = seeded(42);
  const random: [number, number][] = Array.from({ length: 25 }, () => [0.04 + rand() * 0.92, 0.04 + rand() * 0.92]);
  const brand = seeded(7);
  const bayesian: [number, number][] = Array.from({ length: 5 }, () => [0.04 + brand() * 0.92, 0.04 + brand() * 0.92]);
  while (bayesian.length < 25) {
    const best = bayesian.reduce((b, p) => (tuneScore(p[0], p[1]) > tuneScore(b[0], b[1]) ? p : b), bayesian[0] as [number, number]);
    const sigma = Math.max(0.035, 0.3 * Math.exp(-bayesian.length / 7));
    const explore = bayesian.length % 6 === 5;
    bayesian.push(explore
      ? [0.04 + brand() * 0.92, 0.04 + brand() * 0.92]
      : [Math.min(0.97, Math.max(0.03, best[0] + (brand() + brand() - 1) * sigma)),
         Math.min(0.97, Math.max(0.03, best[1] + (brand() + brand() - 1) * sigma))]);
  }
  return { grid, random, bayesian };
})();
export function TuningViz() {
  const [strategy, setStrategy] = useState<TuneStrategy>("bayesian");
  const [budget, setBudget] = useState(15);
  const trials = TUNE_SEQUENCES[strategy].slice(0, budget);
  const scores = trials.map(([x, y]) => tuneScore(x, y));
  const bestIdx = scores.indexOf(Math.max(...scores));
  const bestSoFar = scores.map((_, i) => Math.max(...scores.slice(0, i + 1)));
  const W = 560, H = 300, px = (v: number) => 44 + v * 300, py = (v: number) => H - 34 - v * (H - 58);
  const heat: React.ReactNode[] = [];
  for (let i = 0; i < 24; i++) for (let j = 0; j < 18; j++) {
    const s = tuneScore((i + 0.5) / 24, (j + 0.5) / 18);
    heat.push(<rect key={`${i}-${j}`} x={px(i / 24)} y={py((j + 1) / 18)} width={300 / 24 + 0.5} height={(H - 58) / 18 + 0.5}
      fill={TEAL} opacity={Math.max(0, (s - 0.52) / 0.47) * 0.5} />);
  }
  const curveX = (i: number) => 392 + (i / 24) * 140;
  const curveY = (s: number) => H - 34 - ((s - 0.5) / 0.5) * (H - 58);
  return (
    <div>
      <Stage label={`${strategy} search with ${budget} trials; best validation score ${(Math.max(...scores) * 100).toFixed(1)} percent`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden>
          {heat}
          <rect x={px(0)} y={py(1)} width={300} height={H - 58} fill="none" stroke={GRID} />
          {trials.map(([x, y], i) => (
            <g key={i}>
              <circle cx={px(x)} cy={py(y)} r={i === bestIdx ? 9 : 6}
                fill={i === bestIdx ? YELLOW : "rgba(16,24,38,0.75)"} stroke={i === bestIdx ? "#101826" : TEAL} strokeWidth={1.6} />
              <text x={px(x)} y={py(y) + 3.5} textAnchor="middle" fontSize={8.5} fontFamily="monospace" fill={i === bestIdx ? "#101826" : "#eef0f3"}>{i + 1}</text>
            </g>
          ))}
          <text x={px(0)} y={H - 12} fill={DIMT} fontSize={11} fontFamily="monospace">learning rate (log) →</text>
          <text x={6} y={py(0.92)} fill={DIMT} fontSize={11} fontFamily="monospace">depth ↑</text>
          <text x={392} y={30} fill={DIMT} fontSize={11} fontFamily="monospace">BEST SCORE SO FAR</text>
          <line x1={392} x2={532} y1={curveY(0.5)} y2={curveY(0.5)} stroke={GRID} />
          <polyline fill="none" stroke={YELLOW} strokeWidth={2.5}
            points={bestSoFar.map((s, i) => `${curveX(i)},${curveY(s)}`).join(" ")} />
          {bestSoFar.map((s, i) => <circle key={i} cx={curveX(i)} cy={curveY(s)} r={3} fill={YELLOW} />)}
          <text x={392} y={H - 12} fill={DIMT} fontSize={11} fontFamily="monospace">trial → {budget}</text>
        </svg>
        <Readout items={[["strategy", strategy], ["trials used", String(budget)], ["best CV score", `${(Math.max(...scores) * 100).toFixed(1)}%`], ["best trial", `#${bestIdx + 1}`]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Search strategy">
        {(["grid", "random", "bayesian"] as TuneStrategy[]).map((s) => (
          <Btn key={s} pressed={strategy === s} primary={strategy === s} onClick={() => setStrategy(s)}>
            {s === "grid" ? "Grid search" : s === "random" ? "Random search" : "Bayesian (Optuna)"}
          </Btn>
        ))}
      </div>
      <div className="mt-2">
        <Slider label="Trial budget" value={budget} min={3} max={25} step={1} onChange={setBudget} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-1">Same budget, three brains: grid marches in rows (only 5 distinct learning rates), random scatters, Bayesian learns from early trials and clusters near the peak. Bright region = high CV score.</p>
    </div>
  );
}

/* ---------- Naive Bayes ---------- */
const NB_WORDS: { word: string; spam: number; ham: number }[] = [
  { word: "free", spam: 0.6, ham: 0.05 },
  { word: "money", spam: 0.5, ham: 0.02 },
  { word: "winner", spam: 0.45, ham: 0.01 },
  { word: "offer", spam: 0.4, ham: 0.08 },
  { word: "meeting", spam: 0.03, ham: 0.4 },
  { word: "project", spam: 0.02, ham: 0.35 },
  { word: "report", spam: 0.04, ham: 0.38 },
  { word: "lunch", spam: 0.05, ham: 0.3 },
];
export function NaiveBayesViz() {
  const [selected, setSelected] = useState<Set<string>>(new Set(["free", "money"]));
  const [prior, setPrior] = useState(0.4);
  const chosen = NB_WORDS.filter((w) => selected.has(w.word));
  const logSpam = Math.log(prior) + chosen.reduce((s, w) => s + Math.log(w.spam), 0);
  const logHam = Math.log(1 - prior) + chosen.reduce((s, w) => s + Math.log(w.ham), 0);
  const postSpam = 1 / (1 + Math.exp(logHam - logSpam));
  const toggle = (word: string) => setSelected((prev) => {
    const next = new Set(prev);
    if (next.has(word)) next.delete(word); else next.add(word);
    return next;
  });
  return (
    <div>
      <Stage label={`Email with words ${[...selected].join(", ") || "none"}; posterior spam probability ${(postSpam * 100).toFixed(1)} percent`}>
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>EMAIL — tap words to add/remove them</p>
        <div className="flex flex-wrap gap-2">
          {NB_WORDS.map((w) => {
            const on = selected.has(w.word);
            return (
              <button key={w.word} type="button" aria-pressed={on} onClick={() => toggle(w.word)}
                className="font-mono2 text-sm px-3 py-2 rounded-full min-h-[40px]"
                style={{
                  background: on ? YELLOW : "rgba(255,255,255,0.07)",
                  color: on ? "#101826" : DIMT,
                  border: `1px solid ${on ? YELLOW : GRID}`, fontWeight: on ? 700 : 400,
                }}>
                {w.word}
              </button>
            );
          })}
        </div>
        <div className="space-y-2 mt-5">
          <Bar label="prior P(spam)" v={prior} max={1} color={INDIGO} text={prior.toFixed(2)} />
          {chosen.map((w) => (
            <Bar key={w.word} label={`"${w.word}" evidence`} v={Math.log(w.spam / w.ham)} max={4}
              color={w.spam > w.ham ? PINK : TEAL}
              text={`${w.spam > w.ham ? "spam" : "ham"} ×${(Math.max(w.spam, w.ham) / Math.min(w.spam, w.ham)).toFixed(0)}`} />
          ))}
          <Bar label="POSTERIOR spam" v={postSpam} max={1} color={PINK} text={`${(postSpam * 100).toFixed(1)}%`} />
          <Bar label="POSTERIOR ham" v={1 - postSpam} max={1} color={TEAL} text={`${((1 - postSpam) * 100).toFixed(1)}%`} />
        </div>
        <p className="mt-4 font-display text-xl" aria-live="polite">
          Verdict: <span style={{ color: postSpam >= 0.5 ? PINK : TEAL }}>{postSpam >= 0.5 ? "SPAM" : "HAM (real mail)"}</span>
          <span className="text-sm font-mono2" style={{ color: DIMT }}>  ·  log-scores spam {logSpam.toFixed(2)} vs ham {logHam.toFixed(2)}</span>
        </p>
        <Readout items={[["words", String(chosen.length)], ["prior spam", prior.toFixed(2)], ["posterior spam", `${(postSpam * 100).toFixed(1)}%`]]} />
      </Stage>
      <div className="mt-3">
        <Slider label="Prior P(spam)" value={prior} min={0.05} max={0.95} step={0.05} onChange={setPrior} format={(v) => v.toFixed(2)} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-1">Each word multiplies the odds by its likelihood ratio — the naive independence assumption in action. Unseen words get Laplace smoothing (add-α) so one new word can't zero a class.</p>
    </div>
  );
}

/* ---------- DBSCAN & Hierarchical Clustering ---------- */
const DB_POINTS: [number, number][] = (() => {
  const pts: [number, number][] = [];
  for (let i = 0; i < 34; i++) {
    const a = Math.PI * i / 33;
    pts.push([3.2 + 2.7 * Math.cos(a) + 0.12 * Math.sin(i * 7.3), 3.6 + 2.2 * Math.sin(a) + 0.1 * Math.cos(i * 5.1)]);
    pts.push([6.6 - 2.7 * Math.cos(a) + 0.12 * Math.cos(i * 6.1), 2.5 - 2.2 * Math.sin(a) + 0.1 * Math.sin(i * 4.3)]);
  }
  pts.push([0.7, 0.6], [9.3, 5.6], [5.0, 6.1], [9.5, 0.8], [0.5, 5.9], [5.1, 0.35]);
  return pts;
})();
function dbscan(pts: [number, number][], eps: number, minPts: number): { labels: number[]; core: boolean[] } {
  const n = pts.length;
  const neighbors = pts.map((p) => pts.map((q, j) => (Math.hypot(p[0] - q[0], p[1] - q[1]) <= eps ? j : -1)).filter((j) => j >= 0));
  const core = neighbors.map((nb) => nb.length >= minPts);
  const labels = new Array<number>(n).fill(-1);
  let cluster = 0;
  for (let i = 0; i < n; i++) {
    if (labels[i] !== -1 || !core[i]) continue;
    const queue = [i]; labels[i] = cluster;
    while (queue.length) {
      const cur = queue.pop() as number;
      for (const nb of neighbors[cur] as number[]) {
        if (labels[nb] === -1) { labels[nb] = cluster; if (core[nb]) queue.push(nb); }
      }
    }
    cluster++;
  }
  return { labels, core };
}
const CLUSTER_COLORS = [TEAL, INDIGO, YELLOW, PINK, GREEN, ORANGE];
const DENDRO_PTS: [number, number][] = [[0.5, 1], [1.1, 1.6], [1.7, 0.8], [3.4, 3.2], [4.0, 3.8], [4.6, 3.0], [6.8, 1.2], [7.4, 1.8], [8.0, 1.0], [8.6, 1.6], [5.6, 5.4], [6.2, 5.9]];
interface DNode { members: number[]; height: number; x: number; left?: DNode; right?: DNode }
function buildDendrogram(pts: [number, number][]): DNode {
  let nodes: DNode[] = pts.map((_, i) => ({ members: [i], height: 0, x: i }));
  const dist = (a: DNode, b: DNode) => Math.min(...a.members.flatMap((i) =>
    b.members.map((j) => Math.hypot((pts[i] as [number, number])[0] - (pts[j] as [number, number])[0], (pts[i] as [number, number])[1] - (pts[j] as [number, number])[1]))));
  while (nodes.length > 1) {
    let bi = 0, bj = 1, bd = Infinity;
    for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) {
      const d = dist(nodes[i] as DNode, nodes[j] as DNode);
      if (d < bd) { bd = d; bi = i; bj = j; }
    }
    const a = nodes[bi] as DNode, b = nodes[bj] as DNode;
    const merged: DNode = { members: [...a.members, ...b.members], height: bd, x: (a.x * a.members.length + b.x * b.members.length) / (a.members.length + b.members.length), left: a, right: b };
    nodes = nodes.filter((_, i) => i !== bi && i !== bj);
    nodes.push(merged);
  }
  return nodes[0] as DNode;
}
export function DbscanViz() {
  const [view, setView] = useState<"dbscan" | "dendro">("dbscan");
  const [eps, setEps] = useState(0.75);
  const [minPts, setMinPts] = useState(4);
  const [cut, setCut] = useState(1.6);
  const { labels, core } = useMemo(() => dbscan(DB_POINTS, eps, minPts), [eps, minPts]);
  const nClusters = new Set(labels.filter((l) => l >= 0)).size;
  const nNoise = labels.filter((l) => l === -1).length;
  const tree = useMemo(() => buildDendrogram(DENDRO_PTS), []);
  const maxH = tree.height;
  const leafCluster = useMemo(() => {
    const map = new Map<number, number>();
    let c = 0;
    const walk = (node: DNode) => {
      if (node.height <= cut || !node.left) { node.members.forEach((m) => map.set(m, c)); c++; return; }
      walk(node.left); if (node.right) walk(node.right);
    };
    walk(tree);
    return map;
  }, [tree, cut]);
  const W = 560, H = 300;
  const px = (x: number) => 30 + (x / 10) * (W - 60), py = (y: number) => H - 28 - (y / 6.8) * (H - 52);
  const dx = (leaf: number) => 44 + (leaf / (DENDRO_PTS.length - 1)) * (W - 88);
  const dy = (h: number) => H - 44 - (h / maxH) * (H - 90);
  const dendroLines: React.ReactNode[] = [];
  const drawNode = (node: DNode, key: string) => {
    if (!node.left || !node.right) return;
    const y = dy(node.height);
    for (const child of [node.left, node.right]) {
      dendroLines.push(<path key={`${key}-${child.x}`} d={`M${dx(child.x)},${dy(child.height)} V${y} H${dx(node.x)}`} fill="none"
        stroke={node.height <= cut ? TEAL : DIMT} strokeWidth={node.height <= cut ? 2.4 : 1.4} opacity={node.height <= cut ? 1 : 0.55} />);
      drawNode(child, `${key}-${child.x}`);
    }
  };
  drawNode(tree, "root");
  return (
    <div>
      <Stage label={view === "dbscan"
        ? `DBSCAN epsilon ${eps}, minPts ${minPts}: ${nClusters} clusters, ${nNoise} noise points`
        : `Dendrogram cut at height ${cut.toFixed(1)} gives ${new Set(leafCluster.values()).size} clusters`}>
        {view === "dbscan" ? (
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden>
            {DB_POINTS.map((p, i) => {
              const l = labels[i] as number;
              return l === -1
                ? <text key={i} x={px(p[0])} y={py(p[1]) + 4} textAnchor="middle" fill={DIMT} fontSize={13} fontFamily="monospace">×</text>
                : <circle key={i} cx={px(p[0])} cy={py(p[1])} r={core[i] ? 6 : 4.5}
                    fill={CLUSTER_COLORS[l % CLUSTER_COLORS.length]} opacity={core[i] ? 1 : 0.55}
                    stroke={core[i] ? "#101826" : "none"} strokeWidth={1} style={{ transition: "all .25s" }} />;
            })}
            <text x={34} y={22} fill={DIMT} fontSize={11} fontFamily="monospace">two moons + noise · ● core ○ border × noise (−1)</text>
          </svg>
        ) : (
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden>
            {dendroLines}
            <line x1={30} x2={W - 30} y1={dy(cut)} y2={dy(cut)} stroke={YELLOW} strokeWidth={2} strokeDasharray="6 4" style={{ transition: "all .2s" }} />
            <text x={W - 150} y={dy(cut) - 8} fill={YELLOW} fontSize={11} fontFamily="monospace">cut height {cut.toFixed(1)}</text>
            {DENDRO_PTS.map((_, i) => (
              <circle key={i} cx={dx(i)} cy={H - 36} r={7}
                fill={CLUSTER_COLORS[(leafCluster.get(i) ?? 0) % CLUSTER_COLORS.length]} stroke="#101826" style={{ transition: "fill .25s" }} />
            ))}
            <text x={34} y={22} fill={DIMT} fontSize={11} fontFamily="monospace">single-linkage dendrogram · merges below cut = clusters</text>
          </svg>
        )}
        <Readout items={view === "dbscan"
          ? [["ε", eps.toFixed(2)], ["MinPts", String(minPts)], ["clusters", String(nClusters)], ["noise", String(nNoise)], ["core points", String(core.filter(Boolean).length)]]
          : [["cut height", cut.toFixed(2)], ["clusters at cut", String(new Set(leafCluster.values()).size)], ["linkage", "single"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Clustering view">
        <Btn pressed={view === "dbscan"} primary={view === "dbscan"} onClick={() => setView("dbscan")}>DBSCAN density</Btn>
        <Btn pressed={view === "dendro"} primary={view === "dendro"} onClick={() => setView("dendro")}>Hierarchical dendrogram</Btn>
      </div>
      {view === "dbscan" ? (
        <div className="mt-2 space-y-1">
          <Slider label="Epsilon ε (radius)" value={eps} min={0.3} max={1.8} step={0.05} onChange={setEps} format={(v) => v.toFixed(2)} />
          <Slider label="MinPts (density)" value={minPts} min={2} max={9} step={1} onChange={setMinPts} />
        </div>
      ) : (
        <div className="mt-2">
          <Slider label="Dendrogram cut height" value={cut} min={0.2} max={Math.max(0.4, maxH)} step={0.05} onChange={setCut} format={(v) => v.toFixed(2)} />
        </div>
      )}
      <p className="text-sm text-[var(--dim)] mt-1">K-Means would slice each moon in half; DBSCAN follows the crescent. ε too small → everything is noise; ε too big → moons merge. In the dendrogram, raising the cut merges clusters.</p>
    </div>
  );
}

/* ---------- Cross-Entropy Loss & Perplexity ---------- */
export function CrossEntropyViz() {
  const [p, setP] = useState(0.7);
  const loss = -Math.log(p);
  const ppl = Math.exp(loss);
  const rest: [string, number][] = [["Lyon", 0.45], ["London", 0.25], ["the", 0.18], ["banana", 0.12]];
  const W = 560, H = 220;
  const cx = (v: number) => 44 + v * (W - 200), cy = (l: number) => H - 30 - (Math.min(l, 4.6) / 4.6) * (H - 56);
  const curvePts = Array.from({ length: 60 }, (_, i) => {
    const v = 0.01 + (i / 59) * 0.98;
    return `${cx(v)},${cy(-Math.log(v))}`;
  }).join(" ");
  return (
    <div>
      <Stage label={`Correct token probability ${p.toFixed(2)}; cross-entropy loss ${loss.toFixed(2)}; perplexity ${ppl.toFixed(1)}`}>
        <p className="font-mono2 text-sm" style={{ color: DIMT }}>“The capital of France is ___” — correct next token: <span style={{ color: TEAL }}>Paris</span></p>
        <div className="space-y-2 mt-4">
          <Bar label="Paris ✓ correct" v={p} max={1} color={TEAL} text={p.toFixed(2)} />
          {rest.map(([tok, share]) => (
            <Bar key={tok} label={tok} v={(1 - p) * share} max={1} color={INDIGO} text={((1 - p) * share).toFixed(2)} />
          ))}
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full mt-4" aria-hidden>
          <line x1={44} x2={W - 156} y1={H - 30} y2={H - 30} stroke={GRID} />
          <polyline fill="none" stroke={YELLOW} strokeWidth={2.5} points={curvePts} />
          <line x1={cx(p)} x2={cx(p)} y1={H - 30} y2={cy(loss)} stroke={PINK} strokeDasharray="3 3" />
          <circle cx={cx(p)} cy={cy(loss)} r={7} fill={PINK} stroke="#101826" strokeWidth={2} style={{ transition: "all .15s" }} />
          <text x={48} y={24} fill={DIMT} fontSize={11} fontFamily="monospace">loss = −log p(correct)</text>
          <text x={cx(0.78)} y={H - 10} fill={DIMT} fontSize={11} fontFamily="monospace">p(correct) →</text>
          <text x={W - 140} y={70} fill={DIMT} fontSize={11} fontFamily="monospace">LOSS</text>
          <text x={W - 140} y={96} fill={YELLOW} fontSize={26} fontFamily="monospace">{loss.toFixed(2)}</text>
          <text x={W - 140} y={130} fill={DIMT} fontSize={11} fontFamily="monospace">PERPLEXITY e^loss</text>
          <text x={W - 140} y={156} fill={TEAL} fontSize={26} fontFamily="monospace">{ppl.toFixed(1)}</text>
          <text x={W - 140} y={180} fill={DIMT} fontSize={10} fontFamily="monospace">≈ choosing among</text>
          <text x={W - 140} y={194} fill={DIMT} fontSize={10} fontFamily="monospace">{ppl.toFixed(0)} tokens</text>
        </svg>
        <Readout items={[["p(correct)", p.toFixed(2)], ["loss −log p", loss.toFixed(3)], ["perplexity", ppl.toFixed(1)]]} />
      </Stage>
      <div className="mt-3">
        <Slider label="p(correct token)" value={p} min={0.01} max={0.99} step={0.01} onChange={setP} format={(v) => v.toFixed(2)} />
      </div>
      <div className="flex flex-wrap gap-2 mt-1">
        {[0.9, 0.5, 0.1, 0.01].map((v) => <Btn key={v} onClick={() => setP(v)}>p = {v}</Btn>)}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">p=0.9 → loss 0.11 (barely a lesson). p=0.01 → loss 4.6 (huge gradient pressure). That asymmetry is the entire pretraining signal, averaged over trillions of tokens.</p>
    </div>
  );
}

/* ---------- AdamW Optimizer race ---------- */
function simulateOptimizers(lrScale: number, decay: boolean) {
  const grad = (x: number, y: number): [number, number] => [x, 20 * y];
  const loss = (x: number, y: number) => 0.5 * (x * x + 20 * y * y);
  const STEPS = 60;
  const run = (kind: "sgd" | "momentum" | "adam") => {
    let x = -3, y = 1.1, vx = 0, vy = 0, mx = 0, my = 0, sx = 0, sy = 0;
    const path: [number, number][] = [[x, y]];
    for (let t = 1; t <= STEPS; t++) {
      const [gx, gy] = grad(x, y);
      if (kind === "sgd") {
        const lr = 0.08 * lrScale; x -= lr * gx; y -= lr * gy;
      } else if (kind === "momentum") {
        const lr = 0.045 * lrScale;
        vx = 0.9 * vx - lr * gx; vy = 0.9 * vy - lr * gy; x += vx; y += vy;
      } else {
        const lr = 0.16 * lrScale * (1 - t / (STEPS + 25));
        mx = 0.9 * mx + 0.1 * gx; my = 0.9 * my + 0.1 * gy;
        sx = 0.999 * sx + 0.001 * gx * gx; sy = 0.999 * sy + 0.001 * gy * gy;
        const mhx = mx / (1 - 0.9 ** t), mhy = my / (1 - 0.9 ** t);
        const shx = sx / (1 - 0.999 ** t), shy = sy / (1 - 0.999 ** t);
        x -= lr * mhx / (Math.sqrt(shx) + 1e-8);
        y -= lr * mhy / (Math.sqrt(shy) + 1e-8);
        if (decay) { x -= lr * 0.6 * x; y -= lr * 0.6 * y; }
      }
      x = Math.max(-6, Math.min(6, x)); y = Math.max(-3, Math.min(3, y));
      path.push([x, y]);
    }
    return { path, losses: path.map(([a, b]) => loss(a, b)) };
  };
  return { sgd: run("sgd"), momentum: run("momentum"), adam: run("adam") };
}
export function AdamWViz() {
  const [lrScale, setLrScale] = useState(1);
  const [decay, setDecay] = useState(true);
  const [step, setStep] = useState(18);
  const [playing, setPlaying] = useState(false);
  const sims = useMemo(() => simulateOptimizers(lrScale, decay), [lrScale, decay]);
  usePlay(playing, () => setStep((s) => { if (s >= 60) { setPlaying(false); return s; } return s + 1; }), 140);
  const W = 560, H = 300, px = (x: number) => W / 2 + x * 72, py = (y: number) => H / 2 - y * 86;
  const series: { name: string; color: string; data: typeof sims.sgd }[] = [
    { name: "SGD", color: PINK, data: sims.sgd },
    { name: "Momentum", color: ORANGE, data: sims.momentum },
    { name: decay ? "AdamW" : "Adam (no decay)", color: TEAL, data: sims.adam },
  ];
  return (
    <div>
      <Stage label={`Optimizer race at step ${step}: ${series.map((s) => `${s.name} loss ${(s.data.losses[step] as number).toFixed(2)}`).join(", ")}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden>
          {[0.5, 2, 5, 10, 17].map((l) => (
            <ellipse key={l} cx={px(0)} cy={py(0)} rx={Math.sqrt(2 * l) * 72} ry={Math.sqrt(2 * l / 20) * 86}
              fill="none" stroke={GRID} />
          ))}
          <circle cx={px(0)} cy={py(0)} r={4} fill={YELLOW} />
          <text x={px(0) + 10} y={py(0) + 4} fill={DIMT} fontSize={11} fontFamily="monospace">minimum</text>
          {series.map((s) => (
            <g key={s.name}>
              <polyline fill="none" stroke={s.color} strokeWidth={2.2} opacity={0.9}
                points={s.data.path.slice(0, step + 1).map(([x, y]) => `${px(x)},${py(y)}`).join(" ")} />
              <circle cx={px((s.data.path[step] as [number, number])[0])} cy={py((s.data.path[step] as [number, number])[1])}
                r={6} fill={s.color} stroke="#101826" strokeWidth={1.5} />
            </g>
          ))}
          <text x={30} y={24} fill={DIMT} fontSize={11} fontFamily="monospace">ravine loss ½(x² + 20y²) — steep walls, shallow floor</text>
        </svg>
        <div className="flex flex-wrap gap-x-5 gap-y-1 font-mono2 text-sm" aria-live="polite">
          {series.map((s) => (
            <span key={s.name} style={{ color: s.color }}>
              ● {s.name} <span style={{ color: DIMT }}>loss</span> {(s.data.losses[step] as number) > 50 ? "diverged" : (s.data.losses[step] as number).toFixed(3)}
            </span>
          ))}
        </div>
        <Readout items={[["step", String(step)], ["lr ×", lrScale.toFixed(1)], ["weight decay", decay ? "on (AdamW)" : "off (Adam)"]]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="Step" value={step} min={0} max={60} step={1} onChange={(v) => { setStep(v); setPlaying(false); }} />
        <Slider label="Learning-rate scale" value={lrScale} min={0.4} max={2.2} step={0.1} onChange={setLrScale} format={(v) => `×${v.toFixed(1)}`} />
      </div>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn primary onClick={() => { if (step >= 60) setStep(0); setPlaying((p) => !p); }}>{playing ? "Pause race" : "▶ Race optimizers"}</Btn>
        <Btn pressed={decay} onClick={() => setDecay((d) => !d)}>{decay ? "Weight decay: ON" : "Weight decay: OFF"}</Btn>
        <Btn onClick={() => { setStep(0); setPlaying(false); }}>Reset</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">SGD zigzags across the ravine walls; momentum smooths but overshoots; Adam's per-parameter scaling beelines along the floor. Push LR ×2.2 and watch SGD diverge first. Decay pulls weights toward 0 independently of gradients.</p>
    </div>
  );
}

/* ---------- Vector Index: HNSW & IVF ---------- */
const HNSW_LAYERS: { label: string; y: number; nodes: number[] }[] = [
  { label: "Layer 2 · highways", y: 46, nodes: [70, 210, 360, 490] },
  { label: "Layer 1 · regions", y: 140, nodes: [50, 130, 215, 300, 385, 465, 520] },
  { label: "Layer 0 · all vectors", y: 234, nodes: [36, 82, 128, 174, 220, 266, 312, 358, 404, 450, 496, 532] },
];
const HNSW_PATH: { layer: number; node: number; caption: string }[] = [
  { layer: 0, node: 0, caption: "Enter at the top layer's entry point — sparse graph, long links." },
  { layer: 0, node: 1, caption: "Greedy hop: move to the neighbor closest to the query ★." },
  { layer: 0, node: 2, caption: "No neighbor is closer at this layer → local minimum. Drop down." },
  { layer: 1, node: 4, caption: "Layer 1: finer links, keep hopping toward the query." },
  { layer: 1, node: 5, caption: "Closer still. Drop to layer 0, where every vector lives." },
  { layer: 2, node: 9, caption: "Layer 0: scan the local neighborhood (ef candidates)." },
  { layer: 2, node: 10, caption: "Nearest neighbor found — in ~7 hops instead of scanning everything." },
];
const IVF_CENTROIDS: [number, number][] = [[1.6, 5.2], [4.2, 5.8], [7.2, 5.4], [9.2, 4.6], [2.2, 2.2], [5.0, 2.8], [7.8, 1.8], [4.6, 0.7]];
const IVF_POINTS: [number, number][] = (() => {
  const rand = seeded(99);
  return IVF_CENTROIDS.flatMap(([cx, cy]) =>
    Array.from({ length: 16 }, () => [cx + (rand() + rand() - 1) * 1.15, cy + (rand() + rand() - 1) * 0.95] as [number, number]));
})();
const IVF_QUERY: [number, number] = [7.6, 4.9];
export function VectorIndexViz() {
  const [mode, setMode] = useState<"hnsw" | "ivf">("hnsw");
  const [hop, setHop] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [nprobe, setNprobe] = useState(2);
  const [playing, setPlaying] = useState(false);
  usePlay(playing, () => setHop((h) => { if (h >= HNSW_PATH.length - 1) { setPlaying(false); return h; } return h + 1; }), 900);
  const cellOf = (p: [number, number]) => IVF_CENTROIDS.reduce((best, c, i) =>
    Math.hypot(p[0] - c[0], p[1] - c[1]) < Math.hypot(p[0] - (IVF_CENTROIDS[best] as [number, number])[0], p[1] - (IVF_CENTROIDS[best] as [number, number])[1]) ? i : best, 0);
  const probed = useMemo(() => new Set(
    IVF_CENTROIDS.map((c, i) => [Math.hypot(IVF_QUERY[0] - c[0], IVF_QUERY[1] - c[1]), i] as [number, number])
      .sort((a, b) => a[0] - b[0]).slice(0, nprobe).map(([, i]) => i),
  ), [nprobe]);
  const trueTop = useMemo(() => new Set(
    IVF_POINTS.map((p, i) => [Math.hypot(p[0] - IVF_QUERY[0], p[1] - IVF_QUERY[1]), i] as [number, number])
      .sort((a, b) => a[0] - b[0]).slice(0, 10).map(([, i]) => i),
  ), []);
  const found = [...trueTop].filter((i) => probed.has(cellOf(IVF_POINTS[i] as [number, number]))).length;
  const scanned = IVF_POINTS.filter((p) => probed.has(cellOf(p))).length;
  const W = 560, H = 290;
  const px = (x: number) => 30 + (x / 10.5) * (W - 60), py = (y: number) => H - 26 - (y / 7) * (H - 50);
  const visited = HNSW_PATH.slice(0, hop + 1);
  const current = HNSW_PATH[hop] as typeof HNSW_PATH[number];
  return (
    <div>
      <Stage label={mode === "hnsw"
        ? `HNSW search hop ${hop + 1} of ${HNSW_PATH.length}: ${current.caption}`
        : `IVF with nprobe ${nprobe}: scanned ${scanned} of ${IVF_POINTS.length} vectors, recall at 10 is ${found * 10} percent`}>
        {mode === "hnsw" ? (
          <>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden>
              <g transform={`translate(${W / 2} ${H / 2}) scale(${zoom}) translate(${-W / 2} ${-H / 2})`} style={{ transition: "transform .3s" }}>
                {HNSW_LAYERS.map((layer, li) => (
                  <g key={layer.label}>
                    <text x={24} y={layer.y - 20} fill={DIMT} fontSize={11} fontFamily="monospace">{layer.label}</text>
                    {layer.nodes.slice(0, -1).map((x, i) => (
                      <line key={i} x1={x} x2={layer.nodes[i + 1]} y1={layer.y} y2={layer.y} stroke={GRID} />
                    ))}
                    {layer.nodes.map((x, ni) => {
                      const isVisited = visited.some((v) => v.layer === li && v.node === ni);
                      const isCurrent = current.layer === li && current.node === ni;
                      return (
                        <circle key={ni} cx={x} cy={layer.y} r={isCurrent ? 11 : 8}
                          fill={isCurrent ? YELLOW : isVisited ? TEAL : "rgba(167,155,255,0.35)"}
                          stroke={isCurrent ? "#101826" : INDIGO} strokeWidth={1.5} style={{ transition: "all .3s" }} />
                      );
                    })}
                  </g>
                ))}
                {visited.slice(0, -1).map((v, i) => {
                  const next = visited[i + 1] as typeof v;
                  const a = HNSW_LAYERS[v.layer] as typeof HNSW_LAYERS[number];
                  const b = HNSW_LAYERS[next.layer] as typeof HNSW_LAYERS[number];
                  return <line key={i} x1={a.nodes[v.node]} y1={a.y} x2={b.nodes[next.node]} y2={b.y} stroke={YELLOW} strokeWidth={2.4} strokeDasharray="5 4" className="attn-line" />;
                })}
                <text x={508} y={196} fill={YELLOW} fontSize={22}>★</text>
                <text x={470} y={218} fill={DIMT} fontSize={10} fontFamily="monospace">query</text>
              </g>
            </svg>
            <p className="text-sm mt-1" aria-live="polite"><span className="font-mono2" style={{ color: YELLOW }}>Hop {hop + 1}/{HNSW_PATH.length}</span> — {current.caption}</p>
            <Readout items={[["hops", String(hop + 1)], ["vs exact scan", "1M+ comparisons"], ["recall@10", "~98% typical"]]} />
          </>
        ) : (
          <>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full" aria-hidden>
              {IVF_POINTS.map((p, i) => {
                const cell = cellOf(p);
                const active = probed.has(cell);
                return <circle key={i} cx={px(p[0])} cy={py(p[1])} r={trueTop.has(i) ? 5 : 3.6}
                  fill={CLUSTER_COLORS[cell % CLUSTER_COLORS.length]} opacity={active ? 1 : 0.16}
                  stroke={trueTop.has(i) ? "#fff" : "none"} strokeWidth={1.2} style={{ transition: "opacity .25s" }} />;
              })}
              {IVF_CENTROIDS.map((c, i) => (
                <g key={i}>
                  <rect x={px(c[0]) - 7} y={py(c[1]) - 7} width={14} height={14} transform={`rotate(45 ${px(c[0])} ${py(c[1])})`}
                    fill={probed.has(i) ? YELLOW : "rgba(255,255,255,0.15)"} stroke={DIMT} style={{ transition: "fill .25s" }} />
                </g>
              ))}
              <text x={px(IVF_QUERY[0]) - 8} y={py(IVF_QUERY[1]) + 6} fill={YELLOW} fontSize={22}>★</text>
              <text x={30} y={22} fill={DIMT} fontSize={11} fontFamily="monospace">◆ cell centroids · white ring = true top-10 · dim = not scanned</text>
            </svg>
            <Readout items={[["nprobe", `${nprobe} / ${IVF_CENTROIDS.length} cells`], ["scanned", `${scanned}/${IVF_POINTS.length} (${(scanned / IVF_POINTS.length * 100).toFixed(0)}%)`], ["recall@10", `${found * 10}%`]]} />
          </>
        )}
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="Index type">
        <Btn pressed={mode === "hnsw"} primary={mode === "hnsw"} onClick={() => setMode("hnsw")}>HNSW graph</Btn>
        <Btn pressed={mode === "ivf"} primary={mode === "ivf"} onClick={() => setMode("ivf")}>IVF cells</Btn>
      </div>
      {mode === "hnsw" ? (
        <>
          <div className="mt-2">
            <Slider label="Zoom graph" value={zoom} min={1} max={1.7} step={0.05} onChange={setZoom} format={(v) => `${v.toFixed(2)}×`} />
          </div>
          <div className="flex flex-wrap gap-2 mt-1">
            <Btn primary disabled={hop >= HNSW_PATH.length - 1} onClick={() => setHop(Math.min(HNSW_PATH.length - 1, hop + 1))}>Next hop →</Btn>
            <Btn onClick={() => { if (hop >= HNSW_PATH.length - 1) setHop(0); setPlaying((p) => !p); }}>{playing ? "Pause" : "▶ Play search"}</Btn>
            <Btn onClick={() => { setHop(0); setPlaying(false); }}>Reset</Btn>
          </div>
        </>
      ) : (
        <div className="mt-2">
          <Slider label="nprobe (cells scanned)" value={nprobe} min={1} max={8} step={1} onChange={setNprobe} />
        </div>
      )}
      <p className="text-sm text-[var(--dim)] mt-2">HNSW zooms through graph layers like a map; IVF only opens the nearest cells. Both sell a few percent of recall for orders-of-magnitude speed — efSearch/nprobe is the dial.</p>
    </div>
  );
}

/* ---------- AI Agents: ReAct & Tool Calling ---------- */
interface ReactStep { kind: "thought" | "action" | "observation" | "final"; title: string; body: string; tool?: string }
const REACT_BASE: ReactStep[] = [
  { kind: "thought", title: "Thought", body: "User wants the cheapest Bengaluru → Delhi flight tomorrow under ₹6,000, plus weather. I don't know live prices — I need the flights tool first." },
  { kind: "action", title: "Action · tool call", body: "search_flights({ from: \"BLR\", to: \"DEL\", date: \"tomorrow\", max_price: 6000 })", tool: "search_flights" },
];
const REACT_FAILURE: ReactStep[] = [
  { kind: "observation", title: "Observation · tool error", body: "search_flights → ERROR: timeout after 10s. (The error is fed back as an observation — the agent must recover, not hallucinate prices.)", tool: "search_flights" },
  { kind: "thought", title: "Thought", body: "Tool timed out. Retry once with a narrower window (morning departures) before giving up." },
  { kind: "action", title: "Action · tool call (retry)", body: "search_flights({ from: \"BLR\", to: \"DEL\", date: \"tomorrow\", depart_before: \"12:00\", max_price: 6000 })", tool: "search_flights" },
];
const REACT_REST: ReactStep[] = [
  { kind: "observation", title: "Observation", body: "3 flights found: 06:10 ₹5,499 · 07:45 ₹5,899 · 09:20 ₹6,450 (over budget). Cheapest valid: 06:10 at ₹5,499.", tool: "search_flights" },
  { kind: "thought", title: "Thought", body: "Flight sorted. Now Delhi weather tomorrow to advise on clothing." },
  { kind: "action", title: "Action · tool call", body: "get_weather({ city: \"Delhi\", date: \"tomorrow\" })", tool: "get_weather" },
  { kind: "observation", title: "Observation", body: "{ temp_c: 18, condition: \"clear\", rain_chance: 0.05 }", tool: "get_weather" },
  { kind: "thought", title: "Thought", body: "I have everything: cheapest in-budget flight + clear 18°C weather. Booking needs payment — that's irreversible, so I stop and ask for approval instead of booking silently." },
  { kind: "final", title: "Final answer (stop condition)", body: "Cheapest option: 06:10 BLR → DEL at ₹5,499 (under your ₹6,000 budget). Delhi tomorrow: clear, 18°C — light jacket, no umbrella. Shall I book it? (Human approval gate before payment.)" },
];
const REACT_COLORS: Record<ReactStep["kind"], string> = { thought: INDIGO, action: YELLOW, observation: TEAL, final: GREEN };
export function ReactViz() {
  const [fail, setFail] = useState(true);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const steps = useMemo(() => [...REACT_BASE, ...(fail ? REACT_FAILURE : []), ...REACT_REST], [fail]);
  const shown = steps.slice(0, step + 1);
  usePlay(playing, () => setStep((s) => { if (s >= steps.length - 1) { setPlaying(false); return s; } return s + 1; }), 1100);
  return (
    <div>
      <Stage label={`ReAct agent loop step ${step + 1} of ${steps.length}: ${(steps[step] as ReactStep).title}`}>
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>TASK</p>
        <p className="font-display text-lg mt-0.5">“Cheapest Bengaluru → Delhi flight tomorrow under ₹6,000 — and what's the weather there?”</p>
        <div className="flex gap-2 mt-3" aria-hidden>
          {["search_flights", "get_weather", "book_flight 🔒 approval"].map((t) => {
            const active = shown.some((s) => s.tool === t.split(" ")[0]);
            return (
              <span key={t} className="font-mono2 text-[11px] px-2.5 py-1.5 rounded-lg"
                style={{ background: active ? "rgba(242,193,78,0.16)" : "rgba(255,255,255,0.06)", color: active ? YELLOW : DIMT, border: `1px solid ${active ? YELLOW : GRID}` }}>
                🛠 {t}
              </span>
            );
          })}
        </div>
        <div className="space-y-2.5 mt-4" aria-live="polite">
          {shown.map((s, i) => (
            <div key={i} className="rounded-2xl p-3.5 token-chip" style={{
              background: "rgba(255,255,255,0.05)",
              border: `1px solid ${i === step ? REACT_COLORS[s.kind] : GRID}`,
              opacity: i === step ? 1 : 0.72,
            }}>
              <p className="font-mono2 text-[11px] font-semibold" style={{ color: REACT_COLORS[s.kind] }}>
                {s.kind === "thought" ? "💭" : s.kind === "action" ? "⚡" : s.kind === "observation" ? "👁" : "✅"} {s.title.toUpperCase()}
              </p>
              <p className={`text-sm mt-1 ${s.kind === "action" || s.kind === "observation" ? "font-mono2 text-[13px]" : ""}`}>{s.body}</p>
            </div>
          ))}
        </div>
        <Readout items={[["loop step", `${step + 1} / ${steps.length}`], ["step budget", "10 max"], ["tool failure", fail ? "simulated" : "off"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary disabled={step >= steps.length - 1} onClick={() => setStep(Math.min(steps.length - 1, step + 1))}>Next step →</Btn>
        <Btn onClick={() => { if (step >= steps.length - 1) setStep(0); setPlaying((p) => !p); }}>{playing ? "Pause loop" : "▶ Play loop"}</Btn>
        <Btn pressed={fail} onClick={() => { setFail((f) => !f); setStep(0); setPlaying(false); }}>{fail ? "Tool failure: ON" : "Tool failure: OFF"}</Btn>
        <Btn onClick={() => { setStep(0); setPlaying(false); }}>Reset</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Thought → Action (structured tool call) → Observation, repeated. Errors come back as observations to recover from; irreversible actions stop at a human approval gate.</p>
    </div>
  );
}

/* ---------- RLHF & DPO Alignment ---------- */
export function RlhfViz() {
  const [progress, setProgress] = useState(0.35);
  const [beta, setBeta] = useState(0.1);
  const margin = progress * 4;
  const pChosen = 0.45 + 0.47 / (1 + Math.exp(-(progress * 6 - 2.2)));
  const pRejected = Math.max(0.03, 0.4 - 0.36 / (1 + Math.exp(-(progress * 6 - 2.2))));
  const dpoLoss = -Math.log(1 / (1 + Math.exp(-beta * margin * 2.5)));
  const kl = progress * progress * (0.1 / beta) * 0.55;
  const driftRisk = kl > 0.45;
  return (
    <div>
      <Stage label={`DPO training progress ${Math.round(progress * 100)} percent; chosen probability ${pChosen.toFixed(2)}, rejected ${pRejected.toFixed(2)}, KL drift ${kl.toFixed(2)}`}>
        <div className="flex flex-wrap items-center gap-2 font-mono2 text-[11px]" aria-hidden>
          {["1 · Pretrain", "2 · SFT (instruction tuning)", "3 · Preference pairs → RLHF / DPO"].map((s, i) => (
            <span key={s} className="flex items-center gap-2">
              <span className="px-2.5 py-1.5 rounded-lg" style={{
                background: i === 2 ? "rgba(242,193,78,0.16)" : "rgba(255,255,255,0.06)",
                color: i === 2 ? YELLOW : DIMT, border: `1px solid ${i === 2 ? YELLOW : GRID}`,
              }}>{s}</span>
              {i < 2 && <span style={{ color: DIMT }}>→</span>}
            </span>
          ))}
        </div>
        <p className="font-mono2 text-xs mt-5" style={{ color: DIMT }}>PROMPT: “Explain gravity simply.”</p>
        <div className="grid sm:grid-cols-2 gap-3 mt-2">
          <div className="rounded-2xl p-3.5" style={{ background: "rgba(52,211,153,0.1)", border: `1px solid ${GREEN}` }}>
            <p className="font-mono2 text-[11px] font-semibold" style={{ color: GREEN }}>✓ CHOSEN · reward model score 2.1</p>
            <p className="text-sm mt-1.5">“Imagine a trampoline with a bowling ball in the middle — marbles roll toward it. Earth bends space the same way, so things fall toward it.”</p>
          </div>
          <div className="rounded-2xl p-3.5" style={{ background: "rgba(244,114,182,0.08)", border: `1px solid ${PINK}` }}>
            <p className="font-mono2 text-[11px] font-semibold" style={{ color: PINK }}>✗ REJECTED · reward model score 0.4</p>
            <p className="text-sm mt-1.5">“Gravity is described by Einstein's field equations Gμν + Λgμν = 8πTμν, wherein the stress-energy tensor…”</p>
          </div>
        </div>
        <div className="space-y-2 mt-5">
          <Bar label="π(chosen) policy" v={pChosen} max={1} color={GREEN} text={pChosen.toFixed(2)} />
          <Bar label="π(rejected) policy" v={pRejected} max={1} color={PINK} text={pRejected.toFixed(2)} />
          <Bar label="KL drift from SFT" v={kl} max={1} color={driftRisk ? PINK : YELLOW} text={kl.toFixed(2)} />
        </div>
        {driftRisk && (
          <p className="text-sm mt-3 rounded-xl px-3 py-2" style={{ background: "rgba(244,114,182,0.12)", color: "#fbcfe8" }} aria-live="polite">
            ⚠ Drift risk: β too small / training too long — policy is wandering from the SFT model (reward hacking, diversity collapse). Raise β or stop earlier.
          </p>
        )}
        <Readout items={[["DPO margin Δ", margin.toFixed(2)], ["DPO loss", dpoLoss.toFixed(3)], ["β", beta.toFixed(2)], ["KL drift", kl.toFixed(2)]]} />
      </Stage>
      <div className="mt-3 space-y-1">
        <Slider label="DPO training progress" value={progress} min={0} max={1} step={0.01} onChange={setProgress} format={(v) => `${Math.round(v * 100)}%`} />
        <Slider label="β (drift penalty)" value={beta} min={0.03} max={0.5} step={0.01} onChange={setBeta} format={(v) => v.toFixed(2)} />
      </div>
      <p className="text-sm text-[var(--dim)] mt-1">DPO widens the chosen–rejected margin directly — no reward model, no PPO loop. RLHF does it via reward model + PPO with a KL leash; β is that leash's strength in both.</p>
    </div>
  );
}

export const VIZ4: Record<string, () => React.ReactElement> = {
  "ml-gradient-boosting": GradientBoostingViz,
  "ml-roc-auc-curve": RocViz,
  "ml-hyperparameter-tuning": TuningViz,
  "ml-naive-bayes": NaiveBayesViz,
  "ml-dbscan-epsilon-minpts": DbscanViz,
  "ai-cross-entropy-loss-llm": CrossEntropyViz,
  "ai-adamw": AdamWViz,
  "ai-vector-index": VectorIndexViz,
  "ai-react-pattern-reason-act-observe": ReactViz,
  "ai-rlhf": RlhfViz,
};
