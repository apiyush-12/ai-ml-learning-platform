"use client";

// Batch 9 interactive visualizations. Simulations compute real values
// (blend log-loss on OOF predictions, self-training logistic regression,
// active vs random acquisition curves, FedAvg rounds, group fairness
// metrics, selective-scan state, GNN message passing, world-model
// divergence, VLA pipeline, synthetic-data collapse) on small data.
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
      <span className="w-32 sm:w-44 shrink-0 font-mono2 text-xs" style={{ color: DIMT }}>{label}</span>
      <div className="flex-1 h-3.5 rounded-full bg-white/10 overflow-hidden">
        <div className="h-3.5 rounded-full viz-move" style={{ width: `${Math.max(0, Math.min(100, (v / max) * 100))}%`, background: color }} />
      </div>
      <span className="font-mono2 text-xs w-16 sm:w-24 text-right">{text}</span>
    </div>
  );
}
function mulberry(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
function gauss(rng: () => number) { return (rng() + rng() + rng() + rng() - 2) * 1.4; }

type Pt = { x: number; y: number; label: number };
function makeBlobs(seed: number, n: number, sep = 1.15, spread = 0.85): Pt[] {
  const rng = mulberry(seed); const pts: Pt[] = [];
  for (let i = 0; i < n; i++) {
    const label = i % 2;
    const cx = label ? sep : -sep, cy = label ? sep * 0.7 : -sep * 0.7;
    pts.push({ x: cx + gauss(rng) * spread, y: cy + gauss(rng) * spread, label });
  }
  return pts;
}
function trainLogReg(pts: Pt[], iters = 400): { w: [number, number]; b: number } {
  let w: [number, number] = [0, 0]; let b = 0; const lr = 0.35;
  for (let it = 0; it < iters; it++) {
    let gw0 = 0, gw1 = 0, gb = 0;
    for (const p of pts) {
      const d = sigmoid(w[0] * p.x + w[1] * p.y + b) - p.label;
      gw0 += d * p.x; gw1 += d * p.y; gb += d;
    }
    const n = Math.max(1, pts.length);
    w = [w[0] - (lr * gw0) / n, w[1] - (lr * gw1) / n]; b -= (lr * gb) / n;
  }
  return { w, b };
}
const probOf = (m: { w: [number, number]; b: number }, p: Pt) => sigmoid(m.w[0] * p.x + m.w[1] * p.y + m.b);
function accuracy(m: { w: [number, number]; b: number }, pts: Pt[]) {
  return pts.filter((p) => (probOf(m, p) >= 0.5 ? 1 : 0) === p.label).length / Math.max(1, pts.length);
}

/* ---------- 1. Stacking & Blending ---------- */
export function StackingViz() {
  const data = useMemo(() => {
    const rng = mulberry(42);
    const rows: { y: number; p: [number, number, number] }[] = [];
    for (let i = 0; i < 160; i++) {
      const signal = gauss(rng) * 1.5;
      const y = rng() < sigmoid(signal) ? 1 : 0;
      rows.push({
        y,
        p: [
          sigmoid(signal * 0.85 + gauss(rng) * 0.55),
          sigmoid(signal * 0.95 + gauss(rng) * 0.8),
          sigmoid(signal * 1.1 + gauss(rng) * 0.65),
        ],
      });
    }
    return rows;
  }, []);
  const [weights, setWeights] = useState<[number, number, number]>([0.33, 0.33, 0.34]);
  const logloss = (probs: number[]) =>
    -probs.reduce((s, p, i) => { const y = data[i]?.y ?? 0; const q = Math.min(0.999, Math.max(0.001, p)); return s + y * Math.log(q) + (1 - y) * Math.log(1 - q); }, 0) / data.length;
  const baseLL = [0, 1, 2].map((m) => logloss(data.map((r) => r.p[m] ?? 0.5)));
  const sumW = weights[0] + weights[1] + weights[2] || 1;
  const norm = weights.map((w) => w / sumW) as [number, number, number];
  const blendLL = logloss(data.map((r) => norm[0] * r.p[0] + norm[1] * r.p[1] + norm[2] * r.p[2]));
  const learn = () => {
    let best: [number, number, number] = [1 / 3, 1 / 3, 1 / 3]; let bestLL = Infinity;
    for (let a = 0; a <= 10; a++) for (let b = 0; b <= 10 - a; b++) {
      const w: [number, number, number] = [a / 10, b / 10, (10 - a - b) / 10];
      const ll = logloss(data.map((r) => w[0] * r.p[0] + w[1] * r.p[1] + w[2] * r.p[2]));
      if (ll < bestLL) { bestLL = ll; best = w; }
    }
    setWeights(best);
  };
  const names = ["Logistic Regression", "Random Forest", "Gradient Boosting"];
  const colors = [SKY, TEAL, ORANGE];
  return (
    <div>
      <Stage label="Blending three base models' out-of-fold predictions with adjustable weights; blend log-loss beats each single model.">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>out-of-fold predictions → meta-learner weights → blended probability (log-loss, lower = better)</p>
        <div className="space-y-2.5 mt-4">
          {names.map((n, i) => (
            <Bar key={n} label={`${n} alone`} v={baseLL[i] ?? 0} max={0.75} color={colors[i] ?? TEAL} text={(baseLL[i] ?? 0).toFixed(3)} />
          ))}
          <Bar label="★ Blend (your weights)" v={blendLL} max={0.75} color={YELLOW} text={blendLL.toFixed(3)} />
        </div>
        <Readout items={[
          ["weights", norm.map((w) => w.toFixed(2)).join(" / ")],
          ["best single", Math.min(...baseLL).toFixed(3)],
          ["blend gain", `${(((Math.min(...baseLL) - blendLL) / Math.min(...baseLL)) * 100).toFixed(1)}%`],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        {names.map((n, i) => (
          <Slider key={n} label={`Weight: ${n}`} value={weights[i] ?? 0} min={0} max={1} step={0.05}
            onChange={(v) => setWeights((w) => { const c: [number, number, number] = [...w]; c[i] = v; return c; })}
            format={(v) => v.toFixed(2)} />
        ))}
        <div className="flex flex-wrap gap-2 pt-2">
          <Btn primary onClick={learn}>Learn weights (meta-learner search)</Btn>
          <Btn onClick={() => setWeights([1 / 3, 1 / 3, 1 / 3])}>Equal vote</Btn>
          <Btn onClick={() => setWeights([0, 1, 0])}>Forest only (overfit trap)</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 2. Semi-Supervised / Self-Training ---------- */
export function SelfTrainingViz() {
  const { labeled, pool, test } = useMemo(() => {
    const all = makeBlobs(7, 220);
    return { labeled: all.slice(0, 14), pool: all.slice(14, 170), test: all.slice(170) };
  }, []);
  const [round, setRound] = useState(0);
  const sim = useMemo(() => {
    let train = [...labeled];
    let remaining = [...pool];
    const pseudo: (Pt & { round: number })[] = [];
    const accs = [accuracy(trainLogReg(train), test)];
    for (let r = 1; r <= 5; r++) {
      const m = trainLogReg(train);
      const confident = remaining.filter((p) => { const q = probOf(m, p); return q > 0.92 || q < 0.08; });
      const picked = confident.slice(0, 40);
      for (const p of picked) pseudo.push({ ...p, label: probOf(m, p) >= 0.5 ? 1 : 0, round: r });
      train = [...train, ...picked.map((p) => ({ ...p, label: probOf(m, p) >= 0.5 ? 1 : 0 }))];
      remaining = remaining.filter((p) => !picked.includes(p));
      accs.push(accuracy(trainLogReg(train), test));
    }
    return { pseudo, accs, modelAt: (r: number) => trainLogReg([...labeled, ...pseudo.filter((p) => p.round <= r)]) };
  }, [labeled, pool, test]);
  const model = sim.modelAt(round);
  const shownPseudo = sim.pseudo.filter((p) => p.round <= round);
  const W = 520, H = 320, px = (x: number) => ((x + 3.4) / 6.8) * W, py = (y: number) => H - ((y + 3.2) / 6.4) * H;
  const [w0, w1] = model.w;
  const bx = (y: number) => (w0 !== 0 ? -(w1 * y + model.b) / w0 : 0);
  return (
    <div>
      <Stage label="Self-training: confident pseudo-labels expand from few labeled points into the unlabeled pool over rounds.">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden>
          {[-2, -1, 0, 1, 2].map((g) => <line key={g} x1={px(g)} x2={px(g)} y1={0} y2={H} stroke={GRID} />)}
          {pool.filter((p) => !shownPseudo.some((s) => s.x === p.x && s.y === p.y)).map((p, i) => (
            <circle key={`u${i}`} cx={px(p.x)} cy={py(p.y)} r={3.4} fill="rgba(255,255,255,0.28)" />
          ))}
          {shownPseudo.map((p, i) => (
            <circle key={`p${i}`} cx={px(p.x)} cy={py(p.y)} r={4.6} fill={p.label ? TEAL : PINK} opacity={0.55} className="token-chip" style={{ animationDelay: `${(i % 20) * 0.04}s` }} />
          ))}
          {labeled.map((p, i) => (
            <circle key={`l${i}`} cx={px(p.x)} cy={py(p.y)} r={6.5} fill={p.label ? TEAL : PINK} stroke="#101826" strokeWidth={2} />
          ))}
          <line x1={px(bx(-3.2))} y1={py(-3.2)} x2={px(bx(3.2))} y2={py(3.2)} stroke={YELLOW} strokeWidth={3} strokeLinecap="round" />
        </svg>
        <div className="flex flex-wrap gap-x-5 gap-y-1 font-mono2 text-xs" style={{ color: DIMT }}>
          <span><span style={{ color: TEAL }}>●</span> class 1</span>
          <span><span style={{ color: PINK }}>●</span> class 0</span>
          <span>big = human-labeled ({labeled.length})</span>
          <span>faded = pseudo-labeled ({shownPseudo.length})</span>
          <span>gray = unlabeled pool</span>
        </div>
        <Readout items={[
          ["round", `${round} / 5`],
          ["training size", `${labeled.length + shownPseudo.length}`],
          ["held-out accuracy", `${((sim.accs[round] ?? 0) * 100).toFixed(0)}%`],
        ]} />
      </Stage>
      <div className="mt-4">
        <Slider label="Self-training round" value={round} min={0} max={5} step={1} onChange={setRound} format={(v) => `round ${v}`} />
        <div className="flex flex-wrap gap-2 pt-2">
          <Btn primary disabled={round >= 5} onClick={() => setRound((r) => Math.min(5, r + 1))}>Pseudo-label confident points →</Btn>
          <Btn onClick={() => setRound(0)}>Reset</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 3. Active Learning ---------- */
export function ActiveLearningViz() {
  const sim = useMemo(() => {
    // Two-moons data + quadratic features: the boundary genuinely has to
    // be learned, so which points get labeled matters.
    const rng = mulberry(21);
    const moon = (label: number): Pt => {
      const th = rng() * Math.PI;
      const x = label ? 1 - Math.cos(th) : Math.cos(th);
      const y = label ? 0.55 - Math.sin(th) : Math.sin(th);
      return { x: (x - 0.5) * 2.4 + gauss(rng) * 0.16, y: (y - 0.28) * 2.4 + gauss(rng) * 0.16, label };
    };
    const all = Array.from({ length: 340 }, (_, i) => moon(i % 2));
    const seed = all.slice(0, 8), pool = all.slice(8, 240), test = all.slice(240);
    const feats = (p: Pt) => [p.x, p.y, p.x * p.x, p.y * p.y, p.x * p.y];
    const trainQ = (pts: Pt[]) => {
      let w = [0, 0, 0, 0, 0]; let b = 0;
      for (let it = 0; it < 500; it++) {
        const g = [0, 0, 0, 0, 0]; let gb = 0;
        for (const p of pts) {
          const f = feats(p);
          const d = sigmoid(f.reduce((sum, v, i) => sum + v * (w[i] ?? 0), b)) - p.label;
          f.forEach((v, i) => { g[i] = (g[i] ?? 0) + d * v; }); gb += d;
        }
        w = w.map((v, i) => v - (0.3 * (g[i] ?? 0)) / pts.length); b -= (0.3 * gb) / pts.length;
      }
      return { w, b };
    };
    const probQ = (m: { w: number[]; b: number }, p: Pt) =>
      sigmoid(feats(p).reduce((sum, v, i) => sum + v * (m.w[i] ?? 0), m.b));
    const accQ = (m: { w: number[]; b: number }) =>
      test.filter((p) => (probQ(m, p) >= 0.5 ? 1 : 0) === p.label).length / test.length;
    const run = (strategy: "uncertainty" | "random") => {
      const r2 = mulberry(99);
      let train = [...seed]; let remaining = [...pool];
      const picked: Pt[] = []; const curve: [number, number][] = [[train.length, accQ(trainQ(train))]];
      while (train.length < 90 && remaining.length > 0) {
        const m = trainQ(train);
        const scored = remaining.map((p) => ({ p, s: strategy === "uncertainty" ? -Math.abs(probQ(m, p) - 0.5) : r2() }));
        scored.sort((a, b) => b.s - a.s);
        const batch = scored.slice(0, 5).map((x) => x.p);
        picked.push(...batch); train = [...train, ...batch];
        remaining = remaining.filter((p) => !batch.includes(p));
        curve.push([train.length, accQ(trainQ(train))]);
      }
      return { curve, picked };
    };
    return { seed, pool, unc: run("uncertainty"), rnd: run("random") };
  }, []);
  const [budget, setBudget] = useState(40);
  const accAt = (curve: [number, number][]) => {
    let best = curve[0]?.[1] ?? 0;
    for (const [n, a] of curve) if (n <= budget) best = a;
    return best;
  };
  const W = 520, H = 240, px = (n: number) => 44 + ((n - 10) / 80) * (W - 70), py = (a: number) => H - 30 - ((a - 0.5) / 0.55) * (H - 60);
  const line = (curve: [number, number][]) => curve.map(([n, a]) => `${px(n)},${py(a)}`).join(" ");
  const pickedShown = sim.unc.picked.slice(0, Math.max(0, budget - sim.seed.length));
  const sx = (x: number) => ((x + 3.4) / 6.8) * 260, sy = (y: number) => 190 - ((y + 3.2) / 6.4) * 190;
  return (
    <div>
      <Stage label="Accuracy versus number of human labels: uncertainty sampling reaches high accuracy with far fewer labels than random.">
        <div className="grid sm:grid-cols-[1fr_260px] gap-4">
          <div>
            <p className="font-mono2 text-xs" style={{ color: DIMT }}>held-out accuracy vs labels spent</p>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden>
              {[0.6, 0.75, 0.9].map((a) => (
                <g key={a}><line x1={44} x2={W - 26} y1={py(a)} y2={py(a)} stroke={GRID} />
                  <text x={4} y={py(a) + 4} fill={DIMT} fontSize={11} fontFamily="monospace">{Math.round(a * 100)}%</text></g>
              ))}
              <polyline points={line(sim.rnd.curve)} fill="none" stroke={PINK} strokeWidth={2.5} />
              <polyline points={line(sim.unc.curve)} fill="none" stroke={TEAL} strokeWidth={3} />
              <line x1={px(budget)} x2={px(budget)} y1={16} y2={H - 30} stroke={YELLOW} strokeDasharray="4 4" />
              <circle cx={px(budget)} cy={py(accAt(sim.unc.curve))} r={6} fill={TEAL} stroke="#101826" strokeWidth={2} />
              <circle cx={px(budget)} cy={py(accAt(sim.rnd.curve))} r={6} fill={PINK} stroke="#101826" strokeWidth={2} />
              <text x={px(budget)} y={H - 8} fill={YELLOW} fontSize={12} fontFamily="monospace" textAnchor="middle">{budget} labels</text>
            </svg>
            <div className="flex gap-5 font-mono2 text-xs" style={{ color: DIMT }}>
              <span><span style={{ color: TEAL }}>—</span> uncertainty sampling</span>
              <span><span style={{ color: PINK }}>—</span> random labeling</span>
            </div>
          </div>
          <div>
            <p className="font-mono2 text-xs" style={{ color: DIMT }}>where uncertainty queries land</p>
            <svg viewBox="0 0 260 190" className="w-full h-auto" aria-hidden>
              {sim.pool.map((p, i) => <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={2.6} fill="rgba(255,255,255,0.25)" />)}
              {pickedShown.map((p, i) => (
                <circle key={`q${i}`} cx={sx(p.x)} cy={sy(p.y)} r={4.4} fill={YELLOW} stroke="#101826" strokeWidth={1.4} className="token-chip" style={{ animationDelay: `${(i % 16) * 0.05}s` }} />
              ))}
              {sim.seed.map((p, i) => <circle key={`s${i}`} cx={sx(p.x)} cy={sy(p.y)} r={4.4} fill={p.label ? TEAL : PINK} />)}
            </svg>
            <p className="font-mono2 text-xs" style={{ color: DIMT }}>yellow = queried (boundary-hugging)</p>
          </div>
        </div>
        <Readout items={[
          ["labels spent", `${budget}`],
          ["uncertainty acc", `${(accAt(sim.unc.curve) * 100).toFixed(0)}%`],
          ["random acc", `${(accAt(sim.rnd.curve) * 100).toFixed(0)}%`],
        ]} />
      </Stage>
      <div className="mt-4">
        <Slider label="Label budget" value={budget} min={10} max={90} step={5} onChange={setBudget} format={(v) => `${v} labels`} />
      </div>
    </div>
  );
}

/* ---------- 4. Federated Learning ---------- */
export function FederatedViz() {
  const [nonIid, setNonIid] = useState(0.55);
  const [round, setRound] = useState(4);
  const clients = useMemo(() => {
    const rng = mulberry(5);
    return Array.from({ length: 5 }, (_, k) => ({
      angle: (k / 5) * Math.PI * 2 + 0.5,
      dist: 1.4 + rng() * 0.9,
      n: [420, 260, 180, 90, 50][k] ?? 100,
      name: `Client ${k + 1}`,
    }));
  }, []);
  const optima = clients.map((c) => [Math.cos(c.angle) * c.dist * nonIid + 0.8, Math.sin(c.angle) * c.dist * nonIid + 0.4] as [number, number]);
  const totalN = clients.reduce((s, c) => s + c.n, 0);
  const popOpt: [number, number] = [
    optima.reduce((s, o, i) => s + o[0] * (clients[i]?.n ?? 0), 0) / totalN,
    optima.reduce((s, o, i) => s + o[1] * (clients[i]?.n ?? 0), 0) / totalN,
  ];
  const trajectory = useMemo(() => {
    let w: [number, number] = [-1.6, -1.2];
    const pts: [number, number][] = [w];
    for (let r = 0; r < 14; r++) {
      const locals = optima.map((o) => [w[0] + 0.55 * (o[0] - w[0]), w[1] + 0.55 * (o[1] - w[1])] as [number, number]);
      w = [
        locals.reduce((s, l, i) => s + l[0] * (clients[i]?.n ?? 0), 0) / totalN,
        locals.reduce((s, l, i) => s + l[1] * (clients[i]?.n ?? 0), 0) / totalN,
      ];
      pts.push(w);
    }
    return pts;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nonIid]);
  const global = trajectory[round] ?? trajectory[0] ?? [0, 0];
  const distToOpt = Math.hypot(global[0] - popOpt[0], global[1] - popOpt[1]);
  const W = 520, H = 300, px = (x: number) => ((x + 2.6) / 5.2) * W, py = (y: number) => H - ((y + 2.4) / 4.8) * H;
  const colors = [TEAL, SKY, INDIGO, PINK, ORANGE];
  return (
    <div>
      <Stage label="FedAvg rounds: five clients train locally toward their own optima, the server averages updates into a global model.">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden>
          {[-2, -1, 0, 1, 2].map((g) => <line key={g} x1={px(g)} x2={px(g)} y1={0} y2={H} stroke={GRID} />)}
          <polyline points={trajectory.slice(0, round + 1).map(([x, y]) => `${px(x)},${py(y)}`).join(" ")} fill="none" stroke={YELLOW} strokeWidth={2.5} strokeDasharray="5 4" />
          {optima.map((o, i) => (
            <g key={i}>
              <line x1={px(global[0])} y1={py(global[1])} x2={px(o[0])} y2={py(o[1])} stroke={colors[i]} strokeWidth={1.4} opacity={0.55} className="attn-line" />
              <circle cx={px(o[0])} cy={py(o[1])} r={9 + (clients[i]?.n ?? 0) / 90} fill={colors[i]} opacity={0.85} />
              <text x={px(o[0])} y={py(o[1]) - 16} fill={DIMT} fontSize={11} fontFamily="monospace" textAnchor="middle">
                {clients[i]?.name} · n={clients[i]?.n}
              </text>
            </g>
          ))}
          <circle cx={px(popOpt[0])} cy={py(popOpt[1])} r={7} fill="none" stroke={GREEN} strokeWidth={2.5} />
          <text x={px(popOpt[0]) + 12} y={py(popOpt[1]) + 4} fill={GREEN} fontSize={11} fontFamily="monospace">population optimum</text>
          <circle cx={px(global[0])} cy={py(global[1])} r={10} fill={YELLOW} stroke="#101826" strokeWidth={2.5} className="viz-ball" />
          <text x={px(global[0])} y={py(global[1]) + 26} fill={YELLOW} fontSize={12} fontFamily="monospace" textAnchor="middle">global model</text>
        </svg>
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>data stays on each client · only weight updates travel · FedAvg weights by dataset size</p>
        <Readout items={[
          ["round", `${round}`],
          ["distance to optimum", distToOpt.toFixed(2)],
          ["non-IID spread", nonIid < 0.3 ? "near-IID" : nonIid < 0.7 ? "moderate" : "severe client drift"],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="FedAvg round" value={round} min={0} max={14} step={1} onChange={setRound} format={(v) => `round ${v}`} />
        <Slider label="Non-IID-ness (client skew)" value={nonIid} min={0.05} max={1} step={0.05} onChange={setNonIid} format={(v) => v.toFixed(2)} />
        <div className="flex flex-wrap gap-2 pt-2">
          <Btn primary disabled={round >= 14} onClick={() => setRound((r) => Math.min(14, r + 1))}>Run one FedAvg round →</Btn>
          <Btn onClick={() => setRound(0)}>Reset</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 5. Fairness & Bias ---------- */
export function FairnessViz() {
  const groups = useMemo(() => {
    const mk = (seed: number, qualifiedRate: number, scoreShift: number) => {
      const rng = mulberry(seed);
      return Array.from({ length: 500 }, () => {
        const qualified = rng() < qualifiedRate ? 1 : 0;
        const score = sigmoid((qualified ? 1.15 : -1.15) + scoreShift + gauss(rng) * 0.95);
        return { qualified, score };
      });
    };
    return { A: mk(11, 0.6, 0.15), B: mk(13, 0.4, -0.25) };
  }, []);
  const [tA, setTA] = useState(0.5);
  const [tB, setTB] = useState(0.5);
  const metrics = (rows: { qualified: number; score: number }[], t: number) => {
    const sel = rows.filter((r) => r.score >= t);
    const qual = rows.filter((r) => r.qualified === 1);
    const unqual = rows.filter((r) => r.qualified === 0);
    return {
      selection: sel.length / rows.length,
      tpr: qual.filter((r) => r.score >= t).length / Math.max(1, qual.length),
      fpr: unqual.filter((r) => r.score >= t).length / Math.max(1, unqual.length),
    };
  };
  const mA = metrics(groups.A, tA), mB = metrics(groups.B, tB);
  const solveTB = (target: "tpr" | "selection") => {
    let best = 0.5, bestGap = Infinity;
    for (let t = 0.05; t <= 0.95; t += 0.01) {
      const gap = Math.abs(metrics(groups.B, t)[target] - (target === "tpr" ? mA.tpr : mA.selection));
      if (gap < bestGap) { bestGap = gap; best = t; }
    }
    setTB(Math.round(best * 100) / 100);
  };
  const rows: [string, number, number][] = [
    ["Selection rate (parity)", mA.selection, mB.selection],
    ["True-positive rate (equal opp.)", mA.tpr, mB.tpr],
    ["False-positive rate", mA.fpr, mB.fpr],
  ];
  return (
    <div>
      <Stage label="Group fairness metrics under adjustable per-group thresholds; parity and equal opportunity cannot both hold.">
        <div className="space-y-3">
          {rows.map(([label, a, b]) => (
            <div key={label}>
              <p className="font-mono2 text-xs mb-1" style={{ color: DIMT }}>{label} · gap {Math.abs(a - b).toFixed(2)}</p>
              <div className="space-y-1">
                <Bar label="Group A (60% qualified)" v={a} max={1} color={TEAL} text={`${(a * 100).toFixed(0)}%`} />
                <Bar label="Group B (40% qualified)" v={b} max={1} color={PINK} text={`${(b * 100).toFixed(0)}%`} />
              </div>
            </div>
          ))}
        </div>
        <Readout items={[
          ["threshold A / B", `${tA.toFixed(2)} / ${tB.toFixed(2)}`],
          ["parity gap", Math.abs(mA.selection - mB.selection).toFixed(2)],
          ["equal-opp. gap", Math.abs(mA.tpr - mB.tpr).toFixed(2)],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Threshold: Group A" value={tA} min={0.1} max={0.9} step={0.01} onChange={setTA} format={(v) => v.toFixed(2)} />
        <Slider label="Threshold: Group B" value={tB} min={0.1} max={0.9} step={0.01} onChange={setTB} format={(v) => v.toFixed(2)} />
        <div className="flex flex-wrap gap-2 pt-2">
          <Btn onClick={() => { setTA(0.5); setTB(0.5); }}>One shared threshold</Btn>
          <Btn primary onClick={() => solveTB("tpr")}>Equalize opportunity (match TPR)</Btn>
          <Btn onClick={() => solveTB("selection")}>Equalize parity (match selection)</Btn>
        </div>
        <p className="text-sm text-[var(--dim)] pt-2">Try each preset: fixing one gap moves the other. With different base rates, no thresholds satisfy all criteria at once — choosing is a policy decision.</p>
      </div>
    </div>
  );
}

/* ---------- 6. State Space Models & Mamba ---------- */
export function MambaViz() {
  const tokens = useMemo(() => [
    { t: "The", delta: 0.08, v: [0.2, 0.1, 0, 0.1] },
    { t: "cat", delta: 0.9, v: [1, 0.2, 0.1, 0] },
    { t: "sat", delta: 0.55, v: [0.3, 0.9, 0.1, 0.2] },
    { t: "because", delta: 0.12, v: [0.1, 0.1, 0.3, 0.1] },
    { t: "it", delta: 0.35, v: [0.6, 0.1, 0.2, 0.4] },
    { t: "was", delta: 0.1, v: [0, 0.2, 0.1, 0.1] },
    { t: "tired", delta: 0.85, v: [0.2, 0.3, 1, 0.2] },
  ], []);
  const [step, setStep] = useState(4);
  const [ctxIdx, setCtxIdx] = useState(3);
  const state = useMemo(() => {
    let h = [0, 0, 0, 0];
    for (let i = 0; i < step && i < tokens.length; i++) {
      const tk = tokens[i]; if (!tk) break;
      h = h.map((hv, d) => (1 - tk.delta * 0.75) * hv + tk.delta * (tk.v[d] ?? 0));
    }
    return h;
  }, [step, tokens]);
  const contexts = [1024, 4096, 16384, 65536, 262144, 1048576];
  const n = contexts[ctxIdx] ?? 65536;
  const attnOps = n * n, ssmOps = n * 512;
  const fmt = (x: number) => x >= 1e12 ? `${(x / 1e12).toFixed(1)}T` : x >= 1e9 ? `${(x / 1e9).toFixed(1)}B` : x >= 1e6 ? `${(x / 1e6).toFixed(1)}M` : `${Math.round(x / 1024)}k`;
  const dims = ["'cat' memory", "'sat' memory", "'tired' memory", "syntax trace"];
  return (
    <div>
      <Stage label="Mamba selective scan: content tokens write strongly into a fixed-size state; filler tokens barely move it. Scaling is linear versus attention quadratic.">
        <div className="flex flex-wrap gap-1.5">
          {tokens.map((tk, i) => (
            <span key={tk.t} className="font-mono2 text-sm px-2.5 py-1.5 rounded-lg border token-chip"
              style={{
                animationDelay: `${i * 0.12}s`,
                borderColor: i < step ? YELLOW : "rgba(255,255,255,0.25)",
                color: i < step ? YELLOW : DIMT,
                background: i === step - 1 ? "rgba(242,193,78,0.16)" : "transparent",
                opacity: i < step ? 1 : 0.55,
              }}>
              {tk.t} <span style={{ color: DIMT }}>Δ={tk.delta.toFixed(2)}</span>
            </span>
          ))}
        </div>
        <p className="font-mono2 text-xs mt-4 mb-2" style={{ color: DIMT }}>fixed-size state h after {step} token{step === 1 ? "" : "s"} (large Δ = write, small Δ = retain)</p>
        <div className="space-y-2">
          {dims.map((d, i) => (
            <Bar key={d} label={d} v={state[i] ?? 0} max={1} color={[TEAL, SKY, PINK, INDIGO][i] ?? TEAL} text={(state[i] ?? 0).toFixed(2)} />
          ))}
        </div>
        <p className="font-mono2 text-xs mt-5 mb-2" style={{ color: DIMT }}>compute at context {n.toLocaleString()} tokens (log scale)</p>
        <div className="space-y-2">
          <Bar label="Attention O(n²)" v={Math.log10(attnOps)} max={13} color={PINK} text={fmt(attnOps)} />
          <Bar label="Mamba SSM O(n)" v={Math.log10(ssmOps)} max={13} color={TEAL} text={fmt(ssmOps)} />
        </div>
        <Readout items={[
          ["context", n.toLocaleString()],
          ["attention / SSM ops", `${Math.round(attnOps / ssmOps).toLocaleString()}×`],
          ["inference memory", "KV cache grows vs fixed state"],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Selective-scan step" value={step} min={0} max={tokens.length} step={1} onChange={setStep} format={(v) => `${v} tokens`} />
        <Slider label="Context length" value={ctxIdx} min={0} max={contexts.length - 1} step={1} onChange={setCtxIdx} format={() => n.toLocaleString()} />
        <div className="flex flex-wrap gap-2 pt-2">
          <Btn primary disabled={step >= tokens.length} onClick={() => setStep((s) => Math.min(tokens.length, s + 1))}>Scan next token →</Btn>
          <Btn onClick={() => setStep(0)}>Reset state</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 7. Graph Neural Networks ---------- */
export function GnnViz() {
  const graph = useMemo(() => {
    const nodes = [
      { x: 70, y: 60, label: 1, known: true }, { x: 150, y: 40, label: 1, known: false },
      { x: 130, y: 120, label: 1, known: false }, { x: 220, y: 80, label: 1, known: true },
      { x: 210, y: 160, label: 0, known: false }, { x: 300, y: 60, label: 0, known: false },
      { x: 320, y: 140, label: 0, known: true }, { x: 400, y: 90, label: 0, known: false },
      { x: 420, y: 180, label: 0, known: true }, { x: 260, y: 220, label: 1, known: false },
      { x: 90, y: 200, label: 1, known: true }, { x: 380, y: 230, label: 0, known: false },
    ];
    const edges: [number, number][] = [[0, 1], [0, 2], [1, 3], [2, 3], [2, 10], [3, 4], [3, 5], [4, 6], [4, 9], [5, 6], [5, 7], [6, 7], [6, 8], [7, 8], [8, 11], [9, 10], [6, 11], [4, 5]];
    return { nodes, edges };
  }, []);
  const [round, setRound] = useState(2);
  const [selected, setSelected] = useState(4);
  const scores = useMemo(() => {
    const rng = mulberry(3);
    let s = graph.nodes.map((nd) => nd.known ? (nd.label ? 0.92 : 0.08) : 0.5 + (rng() - 0.5) * 0.16);
    const history = [s];
    for (let r = 0; r < 8; r++) {
      s = s.map((v, i) => {
        const nbrs = graph.edges.filter(([a, b]) => a === i || b === i).map(([a, b]) => (a === i ? b : a));
        const mean = nbrs.reduce((sum, j) => sum + (s[j] ?? 0.5), 0) / Math.max(1, nbrs.length);
        return 0.45 * v + 0.55 * mean;
      });
      history.push(s);
    }
    return history;
  }, [graph]);
  const cur = scores[round] ?? scores[0] ?? [];
  const acc = graph.nodes.filter((nd, i) => ((cur[i] ?? 0.5) >= 0.5 ? 1 : 0) === nd.label).length / graph.nodes.length;
  const spread = Math.max(...cur) - Math.min(...cur);
  const selNbrs = graph.edges.filter(([a, b]) => a === selected || b === selected).map(([a, b]) => (a === selected ? b : a));
  return (
    <div>
      <Stage label="GNN message passing: node embeddings absorb neighbor messages each round; labels propagate through the graph.">
        <svg viewBox="0 0 490 270" className="w-full h-auto" aria-hidden>
          {graph.edges.map(([a, b], i) => {
            const na = graph.nodes[a], nb = graph.nodes[b];
            if (!na || !nb) return null;
            const hot = a === selected || b === selected;
            return <line key={i} x1={na.x} y1={na.y} x2={nb.x} y2={nb.y} stroke={hot ? YELLOW : "rgba(255,255,255,0.3)"} strokeWidth={hot ? 2.6 : 1.4} className={hot ? "attn-line" : undefined} />;
          })}
          {graph.nodes.map((nd, i) => {
            const s = cur[i] ?? 0.5;
            return (
              <g key={i} onClick={() => setSelected(i)} style={{ cursor: "pointer" }}>
                <circle cx={nd.x} cy={nd.y} r={i === selected ? 19 : 15}
                  fill={s >= 0.5 ? TEAL : PINK} opacity={0.35 + Math.abs(s - 0.5) * 1.3}
                  stroke={i === selected ? YELLOW : nd.known ? "#fff" : "transparent"} strokeWidth={i === selected ? 3 : 2} />
                <text x={nd.x} y={nd.y + 4} fill="#101826" fontSize={11} fontFamily="monospace" fontWeight={700} textAnchor="middle">
                  {nd.known ? (nd.label ? "ML" : "PH") : "?"}
                </text>
              </g>
            );
          })}
        </svg>
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>papers citing papers · white ring = labeled · tap a node to see its message sources · color = predicted topic</p>
        <Readout items={[
          ["message round", `${round}`],
          ["node accuracy", `${(acc * 100).toFixed(0)}%`],
          ["embedding spread", spread.toFixed(2)],
          ["selected node", `#${selected} p(ML)=${(cur[selected] ?? 0.5).toFixed(2)} ← ${selNbrs.length} neighbors`],
        ]} />
        {round >= 6 && <p className="font-mono2 text-xs mt-2" style={{ color: RED }}>over-smoothing: embeddings converge, node identity fades — real GNNs stop at 2–3 layers</p>}
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Message-passing round" value={round} min={0} max={8} step={1} onChange={setRound} format={(v) => `round ${v}`} />
        <div className="flex flex-wrap gap-2 pt-2">
          <Btn primary disabled={round >= 8} onClick={() => setRound((r) => Math.min(8, r + 1))}>Pass messages →</Btn>
          <Btn onClick={() => setRound(0)}>Reset</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 8. World Models ---------- */
export function WorldModelViz() {
  const [horizon, setHorizon] = useState(15);
  const [eps, setEps] = useState(0.03);
  const fidelity = Math.pow(1 - eps, horizon);
  const W = 520, H = 260;
  const path = (diverge: boolean) => {
    const pts: string[] = [];
    for (let t = 0; t <= 40; t++) {
      const x = 30 + (t / 40) * (W - 60);
      const base = 190 - t * 3.4 + Math.sin(t / 5) * 14;
      const off = diverge ? Math.min(95, t * t * eps * 1.15) : 0;
      pts.push(`${x},${base + off}`);
    }
    return pts.join(" ");
  };
  const hx = 30 + (Math.min(horizon, 40) / 40) * (W - 60);
  return (
    <div>
      <Stage label="Imagined rollout versus reality diverging as model error compounds over the planning horizon.">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" aria-hidden>
          {[60, 120, 180].map((y) => <line key={y} x1={30} x2={W - 30} y1={y} y2={y} stroke={GRID} />)}
          <polyline points={path(false)} fill="none" stroke={TEAL} strokeWidth={3} />
          <polyline points={path(true)} fill="none" stroke={PINK} strokeWidth={3} strokeDasharray="6 4" />
          <line x1={hx} x2={hx} y1={24} y2={H - 34} stroke={YELLOW} strokeDasharray="4 4" />
          <text x={hx} y={16} fill={YELLOW} fontSize={12} fontFamily="monospace" textAnchor="middle">horizon {horizon}</text>
          <circle cx={30} cy={190} r={8} fill={YELLOW} stroke="#101826" strokeWidth={2} />
          <text x={30} y={216} fill={DIMT} fontSize={11} fontFamily="monospace" textAnchor="middle">now</text>
          <text x={W - 70} y={44} fill={TEAL} fontSize={12} fontFamily="monospace">imagined (model)</text>
          <text x={W - 150} y={H - 44} fill={PINK} fontSize={12} fontFamily="monospace">real trajectory</text>
        </svg>
        <div className="space-y-2 mt-2">
          <Bar label="Rollout fidelity (1−ε)^h" v={fidelity} max={1} color={fidelity > 0.6 ? GREEN : fidelity > 0.35 ? YELLOW : RED} text={`${(fidelity * 100).toFixed(0)}%`} />
          <Bar label="Imagined return" v={1} max={1} color={TEAL} text="100" />
          <Bar label="Expected real return" v={fidelity} max={1} color={PINK} text={`${Math.round(fidelity * 100)}`} />
        </div>
        <Readout items={[
          ["horizon", `${horizon} steps`],
          ["per-step model error ε", `${(eps * 100).toFixed(0)}%`],
          ["fidelity", `${(fidelity * 100).toFixed(0)}%`],
          ["strategy", horizon <= 15 ? "plan + re-plan each step ✓" : "long imagination = fiction"],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Planning horizon" value={horizon} min={1} max={40} step={1} onChange={setHorizon} format={(v) => `${v} steps`} />
        <Slider label="Per-step model error" value={eps} min={0.005} max={0.12} step={0.005} onChange={setEps} format={(v) => `${(v * 100).toFixed(1)}%`} />
      </div>
    </div>
  );
}

/* ---------- 9. Embodied AI & VLA ---------- */
export function VlaViz() {
  const stages = [
    { name: "1 · See", desc: "Camera frame → vision encoder → ~256 vision tokens. The apple, bowl, table, and arm become tokens.", color: SKY },
    { name: "2 · Understand", desc: "Instruction tokens ('put the apple in the bowl') fuse with vision in the VLM backbone — web-scale semantics locate apple and bowl.", color: INDIGO },
    { name: "3 · Plan actions", desc: "Action head emits a chunk: 25 future steps of (Δx, Δy, Δz, Δroll, Δpitch, Δyaw, gripper).", color: YELLOW },
    { name: "4 · Act + re-observe", desc: "Robot executes the chunk (~0.5s), new frame arrives, model replans. Closed loop corrects small errors.", color: TEAL },
  ];
  const [stage, setStage] = useState(2);
  const [gap, setGap] = useState(0.35);
  const success = Math.max(4, 96 - 62 * Math.pow(gap, 1.25));
  const chunk = useMemo(() => {
    const rng = mulberry(8);
    return Array.from({ length: 25 }, (_, t) => Math.sin(t / 4.2) * 0.7 + (rng() - 0.5) * 0.24);
  }, []);
  const cur = stages[stage] ?? stages[0];
  return (
    <div>
      <Stage label="Vision-Language-Action pipeline from camera and instruction to robot action chunk, with sim-to-real gap effect.">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {stages.map((s, i) => (
            <button key={s.name} type="button" onClick={() => setStage(i)} aria-pressed={stage === i}
              aria-label={`Pipeline stage ${s.name}`}
              className="rounded-2xl border p-3 text-left min-h-[64px] card-hover"
              style={{
                borderColor: stage === i ? s.color : "rgba(255,255,255,0.18)",
                background: stage === i ? "rgba(255,255,255,0.09)" : "transparent",
                color: "inherit",
              }}>
              <span className="font-mono2 text-xs font-semibold block" style={{ color: s.color }}>{s.name}</span>
              <span className="text-xs block mt-1" style={{ color: DIMT }}>
                {["👁 camera → tokens", "💬 instruction + sight", "🎯 action chunk ×25", "🦾 execute, re-observe"][i]}
              </span>
            </button>
          ))}
        </div>
        <p className="mt-4 leading-relaxed min-h-[52px]" aria-live="polite">
          <strong style={{ color: cur?.color }}>{cur?.name}.</strong> {cur?.desc}
        </p>
        <p className="font-mono2 text-xs mt-3 mb-1.5" style={{ color: DIMT }}>action chunk — Δx over next 25 steps</p>
        <div className="flex items-end gap-[3px] h-[64px]" aria-hidden>
          {chunk.map((v, i) => (
            <span key={i} className="flex-1 rounded-t token-chip"
              style={{
                height: `${26 + Math.abs(v) * 52}%`,
                background: stage >= 2 ? YELLOW : "rgba(255,255,255,0.22)",
                animationDelay: `${i * 0.045}s`,
              }} />
          ))}
        </div>
        <div className="space-y-2 mt-4">
          <Bar label="Success in simulation" v={96} max={100} color={SKY} text="96%" />
          <Bar label="Success in real world" v={success} max={100} color={success > 70 ? GREEN : success > 45 ? YELLOW : RED} text={`${success.toFixed(0)}%`} />
        </div>
        <Readout items={[
          ["sim-to-real gap", gap < 0.25 ? "small (randomized sim)" : gap < 0.6 ? "moderate" : "severe mismatch"],
          ["real success", `${success.toFixed(0)}%`],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Pipeline stage" value={stage} min={0} max={3} step={1} onChange={setStage} format={(v) => stages[v]?.name ?? ""} />
        <Slider label="Sim-to-real gap" value={gap} min={0} max={1} step={0.05} onChange={setGap} format={(v) => v.toFixed(2)} />
        <div className="flex flex-wrap gap-2 pt-2">
          <Btn primary disabled={stage >= 3} onClick={() => setStage((s) => Math.min(3, s + 1))}>Next stage →</Btn>
          <Btn onClick={() => setStage(0)}>Restart pipeline</Btn>
        </div>
      </div>
    </div>
  );
}

/* ---------- 10. Synthetic Data & Model Collapse ---------- */
export function SyntheticViz() {
  const [gen, setGen] = useState(3);
  const [realMix, setRealMix] = useState(0.1);
  const sim = useMemo(() => {
    let variance = 1; let tail = 1;
    const history = [{ variance, tail }];
    for (let g = 1; g <= 8; g++) {
      const shrink = 1 - 0.22 * (1 - realMix);
      variance = variance * shrink + realMix * 0.55;
      tail = tail * (1 - 0.3 * (1 - realMix)) + realMix * 0.28;
      history.push({ variance, tail: Math.min(1, tail) });
    }
    return history;
  }, [realMix]);
  const cur = sim[gen] ?? sim[0] ?? { variance: 1, tail: 1 };
  const sigma = Math.sqrt(cur.variance);
  const bins = Array.from({ length: 21 }, (_, i) => {
    const x = (i - 10) / 3.2;
    return Math.exp(-(x * x) / (2 * sigma * sigma)) / sigma;
  });
  const maxBin = Math.max(...bins);
  return (
    <div>
      <Stage label="Model collapse: training generation after generation on synthetic data narrows the distribution and kills the tails; mixing real data anchors it.">
        <p className="font-mono2 text-xs" style={{ color: DIMT }}>learned distribution at generation {gen} — watch the tails (rare cases) vanish</p>
        <div className="flex items-end gap-[3px] h-[150px] mt-3" aria-hidden>
          {bins.map((b, i) => {
            const isTail = i <= 3 || i >= 17;
            return (
              <span key={i} className="flex-1 rounded-t viz-move"
                style={{
                  height: `${Math.max(1.5, (b / maxBin) * 100)}%`,
                  background: isTail ? PINK : TEAL,
                  opacity: isTail ? 0.35 + cur.tail * 0.65 : 0.92,
                }} />
            );
          })}
        </div>
        <div className="flex justify-between font-mono2 text-xs" style={{ color: DIMT }}>
          <span style={{ color: PINK }}>rare / tail cases</span><span>common cases</span><span style={{ color: PINK }}>rare / tail cases</span>
        </div>
        <div className="space-y-2 mt-4">
          <Bar label="Distribution variance" v={cur.variance} max={1.15} color={TEAL} text={cur.variance.toFixed(2)} />
          <Bar label="Tail coverage retained" v={cur.tail} max={1} color={cur.tail > 0.6 ? GREEN : cur.tail > 0.35 ? YELLOW : RED} text={`${(cur.tail * 100).toFixed(0)}%`} />
        </div>
        <Readout items={[
          ["generation", `${gen}`],
          ["real data in mix", `${Math.round(realMix * 100)}%`],
          ["verdict", cur.tail > 0.65 ? "anchored ✓" : cur.tail > 0.4 ? "narrowing…" : "model collapse"],
        ]} />
      </Stage>
      <div className="mt-4 space-y-1">
        <Slider label="Synthetic generation" value={gen} min={0} max={8} step={1} onChange={setGen} format={(v) => `gen ${v}`} />
        <Slider label="Real data mixed in" value={realMix} min={0} max={0.6} step={0.05} onChange={setRealMix} format={(v) => `${Math.round(v * 100)}%`} />
        <div className="flex flex-wrap gap-2 pt-2">
          <Btn onClick={() => { setRealMix(0); setGen(6); }}>Pure synthetic loop (collapse)</Btn>
          <Btn primary onClick={() => { setRealMix(0.3); setGen(6); }}>30% real anchor</Btn>
        </div>
      </div>
    </div>
  );
}

export const VIZ9: Record<string, () => React.ReactElement> = {
  "ml-stacking-blending": StackingViz,
  "ml-semi-supervised-learning": SelfTrainingViz,
  "ml-active-learning": ActiveLearningViz,
  "ml-federated-learning": FederatedViz,
  "ml-fairness-bias-in-ml": FairnessViz,
  "ai-state-space-models-mamba": MambaViz,
  "ai-graph-neural-networks-gnn": GnnViz,
  "ai-world-models": WorldModelViz,
  "ai-embodied-ai-vla-models": VlaViz,
  "ai-synthetic-data-generation": SyntheticViz,
};
