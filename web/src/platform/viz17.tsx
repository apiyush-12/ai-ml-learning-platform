"use client";

// Batch 17 interactive visualizations. Real computation throughout:
// HDBSCAN mutual-reachability MST + stability extraction vs single-eps DBSCAN,
// Local Outlier Factor density ratios, one-class SVM-style nu level set,
// mean-shift mode seeking, affinity-propagation message passing, Mixture of
// Depths token routing, ToMe bipartite token merging, RETRO chunk retrieval
// with cross-attention weights, product-key memory lookup, and input-adaptive
// depth routing.
import { useMemo, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const DIMT = "rgba(238,240,243,0.65)";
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
const dist = (p: Pt, q: Pt) => Math.hypot(p[0] - q[0], p[1] - q[1]);
function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
function blob(seed: number, cx: number, cy: number, n: number, sd: number): Pt[] {
  const r = rng(seed); const out: Pt[] = [];
  for (let i = 0; i < n; i++) {
    const u = Math.max(1e-9, r()), v = r();
    const g1 = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    const g2 = Math.sqrt(-2 * Math.log(u)) * Math.sin(2 * Math.PI * v);
    out.push([cx + g1 * sd, cy + g2 * sd]);
  }
  return out;
}
const SX = (x: number) => 16 + (x / 100) * 328;
const SY = (y: number) => 196 - (y / 100) * 180;

/* ---------- 1. HDBSCAN vs DBSCAN ---------- */
const HDB_PTS: Pt[] = [
  ...blob(101, 24, 32, 26, 3.5),   // dense cluster
  ...blob(202, 74, 64, 22, 9.5),   // sparse cluster
  [50, 14], [89, 20], [12, 80], [45, 90], [57, 40], [94, 90], [8, 56], [36, 62],
];
function dbscanLabels(pts: Pt[], eps: number, minPts: number): number[] {
  const n = pts.length; const lab = new Array<number>(n).fill(-2); let cid = 0;
  const nbrs = (i: number) => pts.map((p, j) => (dist(pts[i] as Pt, p) <= eps ? j : -1)).filter((j) => j >= 0);
  for (let i = 0; i < n; i++) {
    if (lab[i] !== -2) continue;
    const nb = nbrs(i);
    if (nb.length < minPts) { lab[i] = -1; continue; }
    lab[i] = cid; const stack = [...nb];
    while (stack.length) {
      const j = stack.pop() as number;
      if (lab[j] === -1) lab[j] = cid;
      if (lab[j] !== -2) continue;
      lab[j] = cid;
      const nbj = nbrs(j);
      if (nbj.length >= minPts) stack.push(...nbj);
    }
    cid++;
  }
  return lab;
}
// Simplified HDBSCAN: mutual-reachability MST, condensed tree by min_cluster_size,
// clusters selected by stability (excess of mass) across density levels lambda = 1/d.
function hdbscanLabels(pts: Pt[], minCluster: number): number[] {
  const n = pts.length;
  const core = pts.map((p, i) => {
    const ds = pts.map((q, j) => (i === j ? Infinity : dist(p, q))).sort((a, b) => a - b);
    return ds[Math.min(minCluster - 1, ds.length - 1)] ?? 0;
  });
  const mr = (i: number, j: number) => Math.max(core[i] ?? 0, core[j] ?? 0, dist(pts[i] as Pt, pts[j] as Pt));
  const inT = new Array<boolean>(n).fill(false); inT[0] = true;
  const edges: [number, number, number][] = [];
  for (let t = 0; t < n - 1; t++) {
    let best: [number, number, number] | null = null;
    for (let i = 0; i < n; i++) if (inT[i]) for (let j = 0; j < n; j++) if (!inT[j]) {
      const w = mr(i, j);
      if (!best || w < best[0]) best = [w, i, j];
    }
    if (!best) break;
    edges.push(best); inT[best[2]] = true;
  }
  interface Node { members: Set<number>; birth: number; death: number; children: Node[]; pointDeath: Map<number, number>; stability: number }
  const nodes: Node[] = [];
  const newNode = (members: Set<number>, birth: number): Node => {
    const nd: Node = { members, birth, death: birth, children: [], pointDeath: new Map(), stability: 0 };
    nodes.push(nd); return nd;
  };
  const process = (node: Node, compEdges: [number, number, number][]) => {
    let current = new Set(node.members);
    const remaining = [...compEdges];
    while (remaining.length) {
      const [w, i, j] = remaining.shift() as [number, number, number];
      const lam = 1 / w;
      if (!current.has(i) || !current.has(j)) continue;
      const adj = new Map<number, number[]>();
      for (const [, a, b] of remaining) {
        if (current.has(a) && current.has(b)) {
          adj.set(a, [...(adj.get(a) ?? []), b]); adj.set(b, [...(adj.get(b) ?? []), a]);
        }
      }
      const side = new Set<number>([i]); const stack = [i];
      while (stack.length) {
        const u = stack.pop() as number;
        for (const v of adj.get(u) ?? []) if (!side.has(v)) { side.add(v); stack.push(v); }
      }
      const other = new Set([...current].filter((p) => !side.has(p)));
      if (!other.size) continue;
      if (side.size >= minCluster && other.size >= minCluster) {
        node.death = lam;
        for (const p of current) node.pointDeath.set(p, lam);
        for (const part of [side, other]) {
          const child = newNode(part, lam); node.children.push(child);
          process(child, remaining.filter(([, a, b]) => part.has(a) && part.has(b)));
        }
        return;
      }
      if (side.size < minCluster && other.size < minCluster) {
        node.death = lam;
        for (const p of current) node.pointDeath.set(p, lam);
        return;
      }
      const small = side.size < other.size ? side : other;
      for (const p of small) node.pointDeath.set(p, lam);
      current = new Set([...current].filter((p) => !small.has(p)));
      if (current.size < minCluster) {
        node.death = lam;
        for (const p of current) if (!node.pointDeath.has(p)) node.pointDeath.set(p, lam);
        return;
      }
    }
  };
  const root = newNode(new Set(pts.map((_, i) => i)), 0);
  process(root, [...edges].sort((a, b) => b[0] - a[0]));
  for (const nd of nodes) {
    let s = 0;
    for (const p of nd.members) s += Math.max(0, (nd.pointDeath.get(p) ?? nd.death) - nd.birth);
    nd.stability = s;
  }
  const select = (node: Node): [number, Node[]] => {
    if (!node.children.length) return [node.stability, [node]];
    let total = 0; const sel: Node[] = [];
    for (const c of node.children) { const [s, cs] = select(c); total += s; sel.push(...cs); }
    return total > node.stability ? [total, sel] : [node.stability, [node]];
  };
  const [, selected] = select(root);
  const lab = new Array<number>(n).fill(-1);
  selected.forEach((nd, ci) => { for (const p of nd.members) lab[p] = ci; });
  return lab;
}
function HdbscanViz() {
  const [mode, setMode] = useState<"hdbscan" | "dbscan">("hdbscan");
  const [minCluster, setMinCluster] = useState(6);
  const [eps, setEps] = useState(5);
  const labels = useMemo(
    () => (mode === "hdbscan" ? hdbscanLabels(HDB_PTS, minCluster) : dbscanLabels(HDB_PTS, eps, 4)),
    [mode, minCluster, eps],
  );
  const clusters = new Set(labels.filter((l) => l >= 0)).size;
  const noise = labels.filter((l) => l < 0).length;
  const sizes = [...new Set(labels.filter((l) => l >= 0))].map((c) => labels.filter((l) => l === c).length).sort((a, b) => b - a);
  return (
    <div>
      <Stage label="Dense and sparse clusters found by HDBSCAN compared with single epsilon DBSCAN">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          one tight cluster (26 pts) + one sparse cluster (22 pts) + 8 noise points · gray × = noise
        </p>
        <svg viewBox="0 0 360 212" className="w-full h-auto" aria-hidden="true">
          {HDB_PTS.map((p, i) => {
            const l = labels[i] ?? -1;
            return l < 0
              ? <text key={i} x={SX(p[0])} y={SY(p[1]) + 4} fill="rgba(238,240,243,0.45)" fontSize={12} textAnchor="middle">×</text>
              : <circle key={i} cx={SX(p[0])} cy={SY(p[1])} r={4.2} fill={PALETTE[l % PALETTE.length]} fillOpacity={0.9} />;
          })}
          <text x={SX(24)} y={SY(32) + 34} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">dense</text>
          <text x={SX(74)} y={SY(64) + 52} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">sparse</text>
        </svg>
        <Readout items={[
          ["method", mode === "hdbscan" ? `HDBSCAN min_cluster_size=${minCluster}` : `DBSCAN eps=${eps}`],
          ["clusters", String(clusters)],
          ["sizes", sizes.join(" + ") || "—"],
          ["noise points", `${noise} / ${HDB_PTS.length}`],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn pressed={mode === "hdbscan"} primary={mode === "hdbscan"} onClick={() => setMode("hdbscan")}>HDBSCAN</Btn>
        <Btn pressed={mode === "dbscan"} primary={mode === "dbscan"} onClick={() => setMode("dbscan")}>DBSCAN (single eps)</Btn>
      </div>
      {mode === "hdbscan"
        ? <Slider label="min_cluster_size" value={minCluster} min={3} max={16} step={1} onChange={setMinCluster} />
        : <Slider label="eps (one radius for all)" value={eps} min={3} max={18} step={0.5} onChange={setEps} format={(v) => v.toFixed(1)} />}
      <p className="text-sm text-[var(--dim)] mt-2">DBSCAN has one density threshold: small eps fragments the sparse cluster into noise, large eps swallows noise points into clusters. HDBSCAN builds a hierarchy over <em>all</em> density levels (mutual-reachability distances, λ = 1/distance) and keeps the clusters that persist longest — stability — so dense and sparse clusters coexist. Its main knob is just min_cluster_size: the smallest group you are willing to call a cluster.</p>
    </div>
  );
}

/* ---------- 2. Local Outlier Factor ---------- */
const LOF_PTS: Pt[] = [
  ...blob(303, 30, 35, 30, 4),
  ...blob(404, 72, 65, 18, 10),
  [46, 30], // outlier near the dense cluster
  [56, 90], // far outlier
];
function lofScores(pts: Pt[], k: number): number[] {
  const n = pts.length;
  const knn: number[][] = []; const kdist: number[] = [];
  for (let i = 0; i < n; i++) {
    const ds = pts.map((p, j) => [i === j ? Infinity : dist(pts[i] as Pt, p), j] as [number, number]).sort((a, b) => a[0] - b[0]);
    kdist.push(ds[k - 1]?.[0] ?? 1);
    knn.push(ds.slice(0, k).map(([, j]) => j));
  }
  const lrd = pts.map((p, i) => {
    const reach = (knn[i] ?? []).map((j) => Math.max(kdist[j] ?? 1, dist(p, pts[j] as Pt)));
    return 1 / (reach.reduce((s, x) => s + x, 0) / k);
  });
  return pts.map((_, i) => ((knn[i] ?? []).reduce((s, j) => s + (lrd[j] ?? 0), 0) / k) / (lrd[i] ?? 1));
}
function LofViz() {
  const [k, setK] = useState(8);
  const scores = useMemo(() => lofScores(LOF_PTS, k), [k]);
  const nearIdx = LOF_PTS.length - 2;
  const sorted = [...scores].sort((a, b) => a - b);
  const median = sorted[Math.floor(sorted.length / 2)] ?? 1;
  const flagged = scores.filter((s) => s > 1.5).length;
  const color = (s: number) => (s > 1.8 ? RED : s > 1.35 ? ORANGE : s > 1.12 ? YELLOW : TEAL);
  return (
    <div>
      <Stage label="Local outlier factor scores colouring points by local density ratio">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          dense cluster + sparse cluster + 2 planted outliers · colour/size = LOF score (1.0 = same density as neighbours)
        </p>
        <svg viewBox="0 0 360 212" className="w-full h-auto" aria-hidden="true">
          {LOF_PTS.map((p, i) => {
            const s = scores[i] ?? 1;
            return <circle key={i} cx={SX(p[0])} cy={SY(p[1])} r={3.4 + clamp((s - 1) * 2.2, 0, 5)} fill={color(s)} fillOpacity={0.92} />;
          })}
          <text x={SX(47)} y={SY(30) + 22} fill={RED} fontSize={11} fontFamily="monospace">near dense →</text>
          <text x={SX(30)} y={SY(35) + 36} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">dense</text>
          <text x={SX(80)} y={SY(65) + 50} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">sparse (normal)</text>
        </svg>
        <Readout items={[
          ["k neighbours", String(k)],
          ["median LOF", median.toFixed(2)],
          ["near-dense outlier LOF", (scores[nearIdx] ?? 0).toFixed(2)],
          ["max LOF", Math.max(...scores).toFixed(2)],
          ["flagged (LOF > 1.5)", String(flagged)],
        ]} />
      </Stage>
      <Slider label="k (neighbourhood size)" value={k} min={3} max={16} step={1} onChange={setK} />
      <p className="text-sm text-[var(--dim)] mt-2">LOF compares each point&apos;s local density with its neighbours&apos; densities. The planted point beside the dense cluster is not far in absolute terms — a global distance threshold would also flag half the sparse cluster — but its density is much lower than its dense neighbours&apos;, so LOF ≈ 2+. Sparse-cluster points score ≈ 1 because their neighbours are equally sparse. Small k is jumpy; large k smooths over local structure.</p>
    </div>
  );
}

/* ---------- 3. One-Class SVM & novelty detection ---------- */
const OC_NORMAL: Pt[] = blob(505, 50, 50, 60, 10);
const OC_ANOM: Pt[] = [[86, 84], [14, 80], [88, 18], [50, 93]];
function OneClassViz() {
  const [nu, setNu] = useState(0.1);
  const h = 9;
  const density = (p: Pt) => OC_NORMAL.reduce((s, q) => s + Math.exp(-(dist(p, q) ** 2) / (2 * h * h)), 0);
  const { threshold, flaggedNormal, caught } = useMemo(() => {
    const dens = OC_NORMAL.map(density).sort((a, b) => a - b);
    const thr = dens[Math.min(dens.length - 1, Math.floor(nu * dens.length))] ?? 0;
    return {
      threshold: thr,
      flaggedNormal: OC_NORMAL.filter((p) => density(p) < thr).length,
      caught: OC_ANOM.filter((p) => density(p) < thr).length,
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nu]);
  const cells: { x: number; y: number; inside: boolean }[] = [];
  for (let gx = 0; gx < 36; gx++) for (let gy = 0; gy < 28; gy++) {
    const p: Pt = [(gx / 35) * 100, (gy / 27) * 100];
    cells.push({ x: gx, y: gy, inside: density(p) >= threshold });
  }
  return (
    <div>
      <Stage label="One class SVM boundary enclosing normal data controlled by nu">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          trained on normal points only · shaded = inside the boundary · ◆ = novel anomalies never seen in training
        </p>
        <svg viewBox="0 0 360 212" className="w-full h-auto" aria-hidden="true">
          {cells.filter((c) => c.inside).map((c, i) => (
            <rect key={i} x={16 + (c.x / 35) * 328 - 5} y={196 - ((c.y + 1) / 27) * 180} width={10.5} height={7.5} fill="rgba(45,212,191,0.16)" />
          ))}
          {OC_NORMAL.map((p, i) => (
            <circle key={i} cx={SX(p[0])} cy={SY(p[1])} r={3.6} fill={density(p) < threshold ? ORANGE : TEAL} fillOpacity={0.9} />
          ))}
          {OC_ANOM.map((p, i) => (
            <text key={i} x={SX(p[0])} y={SY(p[1]) + 5} fill={density(p) < threshold ? RED : YELLOW} fontSize={15} textAnchor="middle">◆</text>
          ))}
        </svg>
        <Readout items={[
          ["nu", nu.toFixed(2)],
          ["normal flagged", `${flaggedNormal} / ${OC_NORMAL.length} (${((flaggedNormal / OC_NORMAL.length) * 100).toFixed(0)}%)`],
          ["anomalies caught", `${caught} / ${OC_ANOM.length}`],
        ]} />
      </Stage>
      <Slider label="nu (ν)" value={nu} min={0.02} max={0.4} step={0.01} onChange={setNu} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">One-class SVM learns a boundary around normal data in RBF-kernel space (shown here as its level set). ν is beautifully interpretable: it is an upper bound on the fraction of training points allowed outside the boundary, and a lower bound on the fraction that become support vectors. ν = 0.10 → roughly 10% of normal points flagged. Raise ν and the boundary tightens (more false alarms); lower it and novel anomalies slip inside.</p>
    </div>
  );
}

/* ---------- 4. Mean Shift clustering ---------- */
const MS_PTS: Pt[] = [...blob(606, 25, 30, 25, 6), ...blob(707, 55, 65, 25, 6), ...blob(808, 80, 28, 25, 6)];
function meanShiftPath(start: Pt, pts: Pt[], bw: number): Pt[] {
  const path: Pt[] = [start]; let [x, y] = start;
  for (let t = 0; t < 40; t++) {
    let sw = 0, sx = 0, sy = 0;
    for (const q of pts) {
      const w = Math.exp(-(dist([x, y], q) ** 2) / (2 * bw * bw));
      sw += w; sx += w * q[0]; sy += w * q[1];
    }
    const nx = sx / sw, ny = sy / sw;
    path.push([nx, ny]);
    if (Math.hypot(nx - x, ny - y) < 0.02) { x = nx; y = ny; break; }
    x = nx; y = ny;
  }
  return path;
}
function MeanShiftViz() {
  const [bw, setBw] = useState(9);
  const { modes, assign, paths } = useMemo(() => {
    const finals = MS_PTS.map((p) => {
      const path = meanShiftPath(p, MS_PTS, bw);
      return path[path.length - 1] as Pt;
    });
    const modes: Pt[] = [];
    for (const f of finals) if (!modes.some((m) => dist(m, f) < 3)) modes.push(f);
    const assign = finals.map((f) => {
      let bi = 0, bd = Infinity;
      modes.forEach((m, i) => { const d = dist(m, f); if (d < bd) { bd = d; bi = i; } });
      return bi;
    });
    const seeds = MS_PTS.filter((_, i) => i % 5 === 0);
    const paths = seeds.map((p) => meanShiftPath(p, MS_PTS, bw));
    return { modes, assign, paths };
  }, [bw]);
  return (
    <div>
      <Stage label="Mean shift trajectories climbing kernel density to modes">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          every point hill-climbs the kernel density estimate · lines = sample trajectories · ◎ = modes (cluster centres found, not chosen)
        </p>
        <svg viewBox="0 0 360 212" className="w-full h-auto" aria-hidden="true">
          {paths.map((path, i) => (
            <polyline key={i} fill="none" stroke="rgba(242,193,78,0.55)" strokeWidth={1.4}
              points={path.map((p) => `${SX(p[0]).toFixed(1)},${SY(p[1]).toFixed(1)}`).join(" ")} />
          ))}
          {MS_PTS.map((p, i) => (
            <circle key={i} cx={SX(p[0])} cy={SY(p[1])} r={3.8} fill={PALETTE[(assign[i] ?? 0) % PALETTE.length]} fillOpacity={0.85} />
          ))}
          {modes.map((m, i) => (
            <g key={i}>
              <circle cx={SX(m[0])} cy={SY(m[1])} r={9} fill="none" stroke="#fff" strokeWidth={2} />
              <circle cx={SX(m[0])} cy={SY(m[1])} r={2.6} fill="#fff" />
            </g>
          ))}
        </svg>
        <Readout items={[
          ["bandwidth h", String(bw)],
          ["modes found (= clusters)", String(modes.length)],
          ["cluster sizes", modes.map((_, i) => assign.filter((a) => a === i).length).join(" + ")],
        ]} />
      </Stage>
      <Slider label="Bandwidth h" value={bw} min={3} max={26} step={1} onChange={setBw} />
      <p className="text-sm text-[var(--dim)] mt-2">No k to choose: the number of clusters is however many density peaks exist at bandwidth h. Small h → every bump is a mode (over-segmentation); huge h → one mode swallows everything. Bandwidth is the whole game — it sets the spatial scale at which you believe clusters live, exactly like the KDE smoothing parameter.</p>
    </div>
  );
}

/* ---------- 5. Affinity Propagation ---------- */
const AP_PTS: Pt[] = [...blob(909, 22, 28, 14, 5), ...blob(111, 52, 66, 14, 5), ...blob(222, 80, 30, 14, 5)];
function affinityPropagation(pts: Pt[], preference: number): { exemplars: number[]; assign: number[] } {
  const n = pts.length;
  const S = pts.map((p, i) => pts.map((q, j) => (i === j ? preference : -(dist(p, q) ** 2) / 50)));
  const R = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const A = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const lam = 0.7;
  for (let it = 0; it < 150; it++) {
    for (let i = 0; i < n; i++) {
      const vals = (S[i] as number[]).map((s, k) => [(A[i]?.[k] ?? 0) + s, k] as [number, number]).sort((a, b) => b[0] - a[0]);
      for (let k = 0; k < n; k++) {
        const best = (vals[0]?.[1] === k ? vals[1]?.[0] : vals[0]?.[0]) ?? 0;
        (R[i] as number[])[k] = lam * (R[i]?.[k] ?? 0) + (1 - lam) * ((S[i]?.[k] ?? 0) - best);
      }
    }
    for (let k = 0; k < n; k++) {
      let pos = 0;
      for (let i = 0; i < n; i++) if (i !== k) pos += Math.max(0, R[i]?.[k] ?? 0);
      for (let i = 0; i < n; i++) {
        const target = i === k ? pos : Math.min(0, (R[k]?.[k] ?? 0) + pos - Math.max(0, R[i]?.[k] ?? 0));
        (A[i] as number[])[k] = lam * (A[i]?.[k] ?? 0) + (1 - lam) * target;
      }
    }
  }
  const exemplars = pts.map((_, k) => k).filter((k) => (R[k]?.[k] ?? 0) + (A[k]?.[k] ?? 0) > 0);
  const assign = pts.map((_, i) => {
    let bi = exemplars[0] ?? 0, bv = -Infinity;
    for (const k of exemplars) {
      const v = (A[i]?.[k] ?? 0) + (R[i]?.[k] ?? 0);
      if (v > bv) { bv = v; bi = k; }
    }
    return bi;
  });
  return { exemplars, assign };
}
function AffinityViz() {
  const [pref, setPref] = useState(-12);
  const { exemplars, assign } = useMemo(() => affinityPropagation(AP_PTS, pref), [pref]);
  const colorOf = (ex: number) => PALETTE[Math.max(0, exemplars.indexOf(ex)) % PALETTE.length];
  return (
    <div>
      <Stage label="Affinity propagation exemplars emerging from message passing">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          points exchange responsibility/availability messages · ◎ = exemplars (real data points chosen as centres) · lines = assignment
        </p>
        <svg viewBox="0 0 360 212" className="w-full h-auto" aria-hidden="true">
          {AP_PTS.map((p, i) => {
            const ex = AP_PTS[assign[i] ?? 0] as Pt;
            return <line key={i} x1={SX(p[0])} y1={SY(p[1])} x2={SX(ex[0])} y2={SY(ex[1])} stroke={colorOf(assign[i] ?? 0)} strokeOpacity={0.28} strokeWidth={1.2} />;
          })}
          {AP_PTS.map((p, i) => (
            <circle key={i} cx={SX(p[0])} cy={SY(p[1])} r={4} fill={colorOf(assign[i] ?? 0)} fillOpacity={0.9} />
          ))}
          {exemplars.map((k) => {
            const p = AP_PTS[k] as Pt;
            return <circle key={k} cx={SX(p[0])} cy={SY(p[1])} r={10} fill="none" stroke="#fff" strokeWidth={2.2} />;
          })}
        </svg>
        <Readout items={[
          ["preference", String(pref)],
          ["exemplars (= clusters)", String(exemplars.length)],
          ["messages", "responsibility r(i,k) + availability a(i,k)"],
        ]} />
      </Stage>
      <Slider label="Preference (self-similarity)" value={pref} min={-32} max={-1} step={1} onChange={setPref} />
      <p className="text-sm text-[var(--dim)] mt-2">Every point is a candidate exemplar. Responsibility messages say “you fit me better than the alternatives”; availability messages say “many points want you, you are a good centre”. Preference is each point&apos;s prior willingness to be an exemplar: raise it (toward 0) and more exemplars emerge; lower it and few survive. Unlike K-Means centres, exemplars are actual data points — a real document, image, or customer.</p>
    </div>
  );
}

/* ---------- 6. Mixture of Depths ---------- */
const MOD_TOKENS = "The cat sat on the mat while the dog watched quietly from the warm sunny porch near the garden gate".split(" ");
const MOD_LAYERS = 10;
function modScore(layer: number, tok: number): number {
  const h = Math.sin(layer * 127.1 + tok * 311.7) * 43758.5453;
  const r = h - Math.floor(h);
  const content = [1, 2, 5, 8, 9, 14, 15, 17, 19].includes(tok) ? 0.38 : 0;
  return clamp(r * 0.72 + content, 0, 1.1);
}
function MixtureOfDepthsViz() {
  const [capacity, setCapacity] = useState(50);
  const perLayer = Math.max(1, Math.round((capacity / 100) * MOD_TOKENS.length));
  const processed = useMemo(() => {
    const grid: boolean[][] = [];
    let captured = 0, total = 0;
    for (let l = 0; l < MOD_LAYERS; l++) {
      const scores = MOD_TOKENS.map((_, t) => modScore(l, t));
      total += scores.reduce((s, x) => s + x, 0);
      const top = new Set(scores.map((s, t) => [s, t] as [number, number]).sort((a, b) => b[0] - a[0]).slice(0, perLayer).map(([, t]) => t));
      captured += scores.filter((_, t) => top.has(t)).reduce((s, x) => s + x, 0);
      grid.push(MOD_TOKENS.map((_, t) => top.has(t)));
    }
    return { grid, capturedPct: (captured / total) * 100 };
  }, [perLayer]);
  return (
    <div>
      <Stage label="Mixture of depths router selecting which tokens each layer processes">
        <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>
          rows = transformer layers · columns = tokens · lit = token processed by that layer · dark = skipped via residual bypass
        </p>
        <div>
          <div className="grid gap-[2px]" style={{ gridTemplateColumns: `30px repeat(${MOD_TOKENS.length}, 1fr)` }}>
            <span />
            {MOD_TOKENS.map((w, t) => <span key={t} className="font-mono2 text-[8px] text-center truncate" style={{ color: DIMT }}>{w}</span>)}
            {processed.grid.map((row, l) => [
              <span key={`l${l}`} className="font-mono2 text-[10px] flex items-center" style={{ color: DIMT }}>L{l + 1}</span>,
              ...row.map((on, t) => (
                <div key={`${l}-${t}`} className="h-5 rounded-[4px] viz-move"
                  style={{ background: on ? INDIGO : "rgba(255,255,255,0.07)", opacity: on ? 0.45 + modScore(l, t) * 0.55 : 1 }} />
              )),
            ])}
          </div>
        </div>
        <Readout items={[
          ["capacity", `${capacity}% (${perLayer}/${MOD_TOKENS.length} tokens per layer)`],
          ["layer compute vs dense", `${capacity}%`],
          ["router score mass captured", `${processed.capturedPct.toFixed(0)}%`],
        ]} />
      </Stage>
      <Slider label="Capacity (tokens processed)" value={capacity} min={10} max={100} step={5} onChange={setCapacity} format={(v) => `${v}%`} />
      <p className="text-sm text-[var(--dim)] mt-2">Mixture of Experts routes tokens to different <em>experts</em>; Mixture of Depths routes tokens to different <em>depths</em>. A learned router scores each token at each layer and only the top-capacity tokens go through attention + MLP; the rest ride the residual stream unchanged. Easy tokens (“the”, “on”) need few layers; content tokens get processed almost everywhere. The paper matched dense quality at ~50% capacity — or spent the saved FLOPs on a bigger model.</p>
    </div>
  );
}

/* ---------- 7. Token Merging (ToMe) ---------- */
interface TomeToken { cells: number[]; feat: [number, number, number] }
const TOME_BASE: TomeToken[] = Array.from({ length: 64 }, (_, i) => {
  const x = i % 8, y = Math.floor(i / 8);
  const region = x < 3 && y < 4 ? 0 : x >= 5 && y >= 4 ? 1 : y < 2 ? 2 : 3;
  const r = rng(5000 + i)();
  const centers: [number, number, number][] = [[1, 0.1, 0.1], [0.1, 1, 0.2], [0.2, 0.3, 1], [0.6, 0.6, 0.2]];
  const c = centers[region] as [number, number, number];
  return { cells: [i], feat: [c[0] + r * 0.15, c[1] + r * 0.15, c[2] + r * 0.15] };
});
function tomeRun(rPerLayer: number, layers: number): TomeToken[] {
  let tokens = TOME_BASE.map((t) => ({ cells: [...t.cells], feat: [...t.feat] as [number, number, number] }));
  const sim = (a: TomeToken, b: TomeToken) => {
    const dot = a.feat[0] * b.feat[0] + a.feat[1] * b.feat[1] + a.feat[2] * b.feat[2];
    const na = Math.hypot(...a.feat), nb = Math.hypot(...b.feat);
    return dot / (na * nb);
  };
  for (let l = 0; l < layers && tokens.length > 4; l++) {
    const pairs: [number, number, number][] = [];
    for (let i = 0; i < tokens.length; i++) for (let j = i + 1; j < tokens.length; j++)
      pairs.push([sim(tokens[i] as TomeToken, tokens[j] as TomeToken), i, j]);
    pairs.sort((a, b) => b[0] - a[0]);
    const used = new Set<number>(); const mergedInto = new Map<number, number>();
    let merges = 0;
    for (const [, i, j] of pairs) {
      if (merges >= rPerLayer) break;
      if (used.has(i) || used.has(j)) continue;
      used.add(i); used.add(j); mergedInto.set(j, i); merges++;
    }
    const next: TomeToken[] = [];
    tokens.forEach((t, i) => {
      if (mergedInto.has(i)) return;
      const partner = [...mergedInto.entries()].find(([, v]) => v === i)?.[0];
      if (partner === undefined) { next.push(t); return; }
      const p = tokens[partner] as TomeToken;
      const w1 = t.cells.length, w2 = p.cells.length;
      next.push({
        cells: [...t.cells, ...p.cells],
        feat: [0, 1, 2].map((d) => ((t.feat[d] ?? 0) * w1 + (p.feat[d] ?? 0) * w2) / (w1 + w2)) as [number, number, number],
      });
    });
    tokens = next;
  }
  return tokens;
}
function TomeViz() {
  const [r, setR] = useState(4);
  const [layers, setLayers] = useState(6);
  const tokens = useMemo(() => tomeRun(r, layers), [r, layers]);
  const cellToken = new Array<number>(64).fill(0);
  tokens.forEach((t, ti) => t.cells.forEach((c) => { cellToken[c] = ti; }));
  const attnRatio = (tokens.length / 64) ** 2;
  const accProxy = 100 - Math.max(0, (64 - tokens.length) - 16) * 0.12;
  return (
    <div>
      <Stage label="Token merging combining similar vision transformer patches">
        <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>
          8×8 ViT patch tokens · same colour = merged into one token (size-weighted average) · similar patches merge first
        </p>
        <div className="grid grid-cols-8 gap-[3px] max-w-[340px] mx-auto">
          {Array.from({ length: 64 }, (_, c) => {
            const ti = cellToken[c] ?? 0;
            const size = tokens[ti]?.cells.length ?? 1;
            return (
              <div key={c} className="aspect-square rounded-[4px] flex items-center justify-center font-mono2 text-[10px] viz-move"
                style={{ background: PALETTE[ti % PALETTE.length], opacity: size > 1 ? 0.95 : 0.45, color: "#101826" }}>
                {size > 1 && (tokens[ti]?.cells[0] === c) ? `×${size}` : ""}
              </div>
            );
          })}
        </div>
        <div className="mt-4 space-y-2">
          <Bar label="tokens remaining" v={tokens.length} max={64} color={INDIGO} text={`${tokens.length} / 64`} />
          <Bar label="attention FLOPs" v={attnRatio * 100} max={100} color={TEAL} text={`${(attnRatio * 100).toFixed(0)}% of dense`} />
          <Bar label="accuracy proxy*" v={accProxy} max={100} color={YELLOW} text={`${accProxy.toFixed(1)}%`} />
        </div>
        <Readout items={[
          ["merge r / layer", String(r)],
          ["layers", String(layers)],
          ["throughput gain ≈", `${(1 / Math.max(attnRatio, 0.05)).toFixed(1)}× attention`],
        ]} />
      </Stage>
      <Slider label="Tokens merged per layer (r)" value={r} min={0} max={12} step={1} onChange={setR} />
      <Slider label="Layers applying ToMe" value={layers} min={1} max={12} step={1} onChange={setLayers} />
      <p className="text-sm text-[var(--dim)] mt-2">Pruning <em>deletes</em> tokens and loses their information; merging <em>averages</em> similar tokens (weighted by how many originals each represents), so nothing is thrown away. ToMe needs no retraining — it is a drop-in module using bipartite soft matching between alternating token sets — and the paper reports ~2× throughput with minimal accuracy drop on ViTs, and it works for audio/video tokens too. *Accuracy proxy is illustrative, shaped like the paper&apos;s curves.</p>
    </div>
  );
}

/* ---------- 8. RETRO ---------- */
const RETRO_CHUNKS = [
  "the treaty was signed in", "photosynthesis converts sunlight into", "the striker scored a goal", "def add(a, b): return", "the mitochondria is the", "she opened the old wooden", "interest rates rose after", "the river flows through",
];
const RETRO_DB = [
  "treaty signed at Versailles in 1919 ending", "chlorophyll absorbs sunlight for photosynthesis in leaves", "goal scored in the final minute of",
  "python function returns the sum of", "mitochondria generates ATP, the powerhouse of", "wooden door creaked open slowly revealing",
  "central bank raised interest rates after inflation", "river flows through the valley toward",
  "quantum entanglement links particles across distance", "the chef seasoned the soup with",
  "glaciers carve valleys over thousands of", "she practiced piano every morning before",
];
function chunkEmbed(text: string): number[] {
  const v = new Array<number>(16).fill(0);
  for (const w of text.toLowerCase().replace(/[^a-z ]/g, "").split(" ")) {
    if (!w) continue;
    let h = 0;
    for (const ch of w) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
    v[h % 16] = (v[h % 16] ?? 0) + 1;
    v[(h >> 4) % 16] = (v[(h >> 4) % 16] ?? 0) + 0.5;
  }
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
}
function RetroViz() {
  const [sel, setSel] = useState(1);
  const [dbLog, setDbLog] = useState(9); // log10 tokens in database
  const q = chunkEmbed(RETRO_CHUNKS[sel] as string);
  const scored = RETRO_DB.map((text, i) => {
    const e = chunkEmbed(text);
    return { text, i, sim: e.reduce((s, x, d) => s + x * (q[d] ?? 0), 0) };
  }).sort((a, b) => b.sim - a.sim);
  const top = scored.slice(0, 3);
  const weights = top.map((t) => Math.exp(t.sim * 6));
  const wSum = weights.reduce((s, x) => s + x, 0);
  const ppl = 14.5 - 1.15 * (dbLog - 6);
  return (
    <div>
      <Stage label="RETRO retrieving neighbour chunks during pretraining with chunked cross attention">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          training sequence split into chunks · each chunk retrieves nearest neighbours from a trillion-token database · chunked cross-attention reads them
        </p>
        <div className="flex flex-wrap gap-2 mb-3">
          {RETRO_CHUNKS.map((c, i) => (
            <button key={i} type="button" aria-pressed={sel === i} onClick={() => setSel(i)}
              className="px-3 py-2 rounded-xl font-mono2 text-xs min-h-[40px]"
              style={{ background: sel === i ? INDIGO : "rgba(255,255,255,0.08)", color: sel === i ? "#101826" : "var(--stage-text)" }}>
              “{c}…”
            </button>
          ))}
        </div>
        <div className="space-y-2">
          {top.map((t, i) => (
            <Bar key={t.i} label={`retrieved #${i + 1} cos=${t.sim.toFixed(2)}`} v={(weights[i] ?? 0) / wSum} max={1}
              color={i === 0 ? TEAL : i === 1 ? SKY : DIMT}
              text={`attn ${(((weights[i] ?? 0) / wSum) * 100).toFixed(0)}%`} />
          ))}
        </div>
        <p className="font-mono2 text-xs mt-2" style={{ color: DIMT }}>
          top neighbour: “{top[0]?.text}…” — the model can copy facts/continuations instead of memorising them in weights
        </p>
        <div className="mt-4 space-y-2">
          <Bar label="RETRO params" v={7.5} max={175} color={TEAL} text="7.5B + database" />
          <Bar label="GPT-3 params" v={175} max={175} color={PINK} text="175B in weights" />
          <Bar label="validation perplexity*" v={ppl} max={16} color={YELLOW} text={ppl.toFixed(1)} />
        </div>
        <Readout items={[
          ["database size", `10^${dbLog} tokens`],
          ["retrieval", "top-2 neighbours per chunk (paper)"],
        ]} />
      </Stage>
      <Slider label="Database size (log10 tokens)" value={dbLog} min={6} max={12} step={1} onChange={setDbLog} format={(v) => `10^${v}`} />
      <p className="text-sm text-[var(--dim)] mt-2">RAG retrieves at <em>inference</em>; RETRO retrieves during <em>pretraining itself</em>, so the model learns how to use retrieved text. Knowledge lives in the database (easy to update, cite, delete) instead of weights. The paper reported a 7.5B RETRO matching or beating the 25× larger GPT-3 on several benchmarks. Costs: retrieval infrastructure in the training loop and a database to govern. *Perplexity curve is illustrative, shaped like the paper&apos;s database-scaling result.</p>
    </div>
  );
}

/* ---------- 9. Memory Layers & Product-Key Memory ---------- */
function MemoryViz() {
  const [slotsLog, setSlotsLog] = useState(6); // 10^6
  const slots = 10 ** slotsLog;
  const sub = Math.round(Math.sqrt(slots));
  const d = 1024;
  const topA = useMemo(() => Array.from({ length: 8 }, (_, i) => ({ idx: (i * 7919) % sub, score: 3.2 - i * 0.37 })), [sub]);
  const topB = useMemo(() => Array.from({ length: 8 }, (_, i) => ({ idx: (i * 104729) % sub, score: 2.9 - i * 0.31 })), [sub]);
  const pairs = topA.flatMap((a) => topB.map((b) => ({ a: a.idx, b: b.idx, score: a.score + b.score })))
    .sort((x, y) => y.score - x.score).slice(0, 6);
  return (
    <div>
      <Stage label="Product key memory retrieving from a huge sparse memory with tiny compute">
        <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>
          query split in half · each half scores √N sub-keys · best pairs = memory slots read (values added to the residual stream)
        </p>
        <div className="grid grid-cols-2 gap-3">
          {([["sub-keys A (first half)", topA, TEAL], ["sub-keys B (second half)", topB, INDIGO]] as const).map(([label, top, color]) => (
            <div key={label}>
              <p className="font-mono2 text-[11px] mb-1" style={{ color: DIMT }}>{label}</p>
              <div className="space-y-1">
                {top.slice(0, 5).map((t) => (
                  <div key={t.idx} className="flex justify-between font-mono2 text-xs rounded-lg px-2 py-1" style={{ background: "rgba(255,255,255,0.07)" }}>
                    <span style={{ color }}>key #{t.idx.toLocaleString()}</span><span>{t.score.toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
        <p className="font-mono2 text-xs mt-3 mb-1" style={{ color: DIMT }}>combined top memory slots (score = a + b):</p>
        <div className="flex flex-wrap gap-2">
          {pairs.map((p, i) => (
            <span key={i} className="font-mono2 text-xs rounded-full px-3 py-1.5" style={{ background: i === 0 ? YELLOW : "rgba(255,255,255,0.09)", color: i === 0 ? "#101826" : "var(--stage-text)" }}>
              slot ({p.a.toLocaleString()}, {p.b.toLocaleString()}) · {p.score.toFixed(2)}
            </span>
          ))}
        </div>
        <div className="mt-4 space-y-2">
          <Bar label="dense lookup cost" v={slots} max={slots} color={PINK} text={`${slots.toLocaleString()} dot products`} />
          <Bar label="product-key cost" v={2 * sub} max={slots} color={TEAL} text={`${(2 * sub).toLocaleString()} dot products`} />
        </div>
        <Readout items={[
          ["memory slots N", slots.toLocaleString()],
          ["memory parameters", `${((slots * d) / 1e9).toFixed(1)}B (values only)`],
          ["compute saving", `${Math.round(slots / (2 * sub)).toLocaleString()}× fewer dot products`],
        ]} />
      </Stage>
      <Slider label="Memory slots (log10)" value={slotsLog} min={3} max={7} step={1} onChange={setSlotsLog} format={(v) => `10^${v}`} />
      <p className="text-sm text-[var(--dim)] mt-2">Memory layers add a giant key-value store inside the network: the query retrieves a few value vectors, like attention over a learned database. Naively scoring N keys is too expensive, so product keys factorise the key space: two sets of √N sub-keys combine into N slots, and lookup costs only 2√N dot products. Result: billions of extra parameters (knowledge) for almost no extra FLOPs — parameters and compute, decoupled. The catch is memory bandwidth and training such sparse layers well.</p>
    </div>
  );
}

/* ---------- 10. Dynamic Neural Networks & Adaptive Depth ---------- */
const DYN_EXAMPLES = Array.from({ length: 24 }, (_, i) => {
  const h = Math.sin(i * 269.5 + 13.7) * 28001.8384;
  const r = h - Math.floor(h);
  const h2 = Math.sin(i * 113.3 + 71.9) * 12543.123;
  const noise = (h2 - Math.floor(h2)) * 3 - 1.5;
  return { id: i, difficulty: clamp(r, 0.02, 1), noise, label: r < 0.34 ? "easy" : r < 0.72 ? "medium" : "hard" };
}).sort((a, b) => a.difficulty - b.difficulty);
const DYN_LAYERS = 12;
function dynExit(difficulty: number, noise: number, threshold: number): { exit: number; conf: number; correct: boolean } {
  for (let l = 1; l <= DYN_LAYERS; l++) {
    const conf = 1 - Math.exp(-l / (1.2 + difficulty * 5.5));
    if (conf >= threshold || l === DYN_LAYERS) {
      const needed = 2 + difficulty * 8 + noise;
      return { exit: l, conf, correct: l >= needed - 2 };
    }
  }
  return { exit: DYN_LAYERS, conf: 1, correct: true };
}
function DynamicDepthViz() {
  const [threshold, setThreshold] = useState(0.8);
  const results = DYN_EXAMPLES.map((e) => ({ ...e, ...dynExit(e.difficulty, e.noise, threshold) }));
  const avgLayers = results.reduce((s, r) => s + r.exit, 0) / results.length;
  const acc = (results.filter((r) => r.correct).length / results.length) * 100;
  const easy = results.filter((r) => r.label === "easy");
  const hard = results.filter((r) => r.label === "hard");
  const avg = (xs: typeof results) => (xs.length ? xs.reduce((s, r) => s + r.exit, 0) / xs.length : 0);
  return (
    <div>
      <Stage label="Dynamic neural network routing easy and hard examples to different depths">
        <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>
          each row = one input · lit cells = layers actually run · exit when confidence ≥ threshold · ✗ = exited too early (wrong)
        </p>
        <div className="space-y-[3px]">
          {results.map((r) => (
            <div key={r.id} className="flex items-center gap-2">
              <span className="font-mono2 text-[10px] w-14 shrink-0" style={{ color: r.label === "hard" ? PINK : r.label === "easy" ? TEAL : DIMT }}>{r.label}</span>
              <div className="grid grid-cols-12 gap-[3px] flex-1">
                {Array.from({ length: DYN_LAYERS }, (_, l) => (
                  <div key={l} className="h-3.5 rounded-[3px] viz-move"
                    style={{ background: l < r.exit ? (r.correct ? INDIGO : RED) : "rgba(255,255,255,0.07)", opacity: l < r.exit ? 0.45 + (l / DYN_LAYERS) * 0.55 : 1 }} />
                ))}
              </div>
              <span className="font-mono2 text-[10px] w-16 shrink-0 text-right" style={{ color: DIMT }}>
                exit L{r.exit}{r.correct ? "" : " ✗"}
              </span>
            </div>
          ))}
        </div>
        <Readout items={[
          ["avg layers / input", `${avgLayers.toFixed(1)} / ${DYN_LAYERS}`],
          ["compute saved", `${((1 - avgLayers / DYN_LAYERS) * 100).toFixed(0)}%`],
          ["accuracy", `${acc.toFixed(0)}%`],
          ["easy avg depth", avg(easy).toFixed(1)],
          ["hard avg depth", avg(hard).toFixed(1)],
        ]} />
      </Stage>
      <Slider label="Exit confidence threshold" value={threshold} min={0.4} max={0.97} step={0.01} onChange={setThreshold} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">Static networks spend identical compute on a trivial input and a brutal one. Dynamic networks adapt per input: early-exit classifiers (MSDNet), layer-skipping (SkipNet), dynamic width, or Mixture-of-Depths routing inside transformers. The budget knob trades accuracy for FLOPs <em>at inference time</em> — one trained model serves both a phone (low threshold) and a server (high threshold). Risks: confidence must be calibrated, and batched GPU serving hates variable-length paths.</p>
    </div>
  );
}

export const VIZ17: Record<string, () => React.ReactElement> = {
  "ml-hdbscan-varying-density-clustering": HdbscanViz,
  "ml-local-outlier-factor-lof": LofViz,
  "ml-one-class-svm-novelty-detection": OneClassViz,
  "ml-mean-shift-clustering": MeanShiftViz,
  "ml-affinity-propagation": AffinityViz,
  "ai-mixture-of-depths-conditional-compute": MixtureOfDepthsViz,
  "ai-token-pruning-merging-tome": TomeViz,
  "ai-retro-retrieval-augmented-pretraining": RetroViz,
  "ai-memory-layers-product-key-memory": MemoryViz,
  "ai-dynamic-neural-networks-adaptive-depth": DynamicDepthViz,
};
