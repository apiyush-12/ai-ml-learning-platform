"use client";

// Batch 3 interactive visualizations.
import { useEffect, useMemo, useRef, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";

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
      <span className="w-24 shrink-0 font-mono2 text-xs" style={{ color: DIMT }}>{label}</span>
      <div className="flex-1 h-3.5 rounded-full" style={{ background: "rgba(255,255,255,0.08)" }}>
        <div className="h-3.5 rounded-full" style={{ width: `${Math.min(100, Math.abs(v) / max * 100)}%`, background: color, transition: "width .3s" }} />
      </div>
      <span className="font-mono2 w-14 text-right text-xs">{text}</span>
    </div>
  );
}

/* ---------- Regularization L1 vs L2 ---------- */
const REG_W: [string, number][] = [["area", 2.4], ["rooms", 1.6], ["age", -0.9], ["floor", 0.7], ["noise feat.", 0.25]];
export function RegularizationViz() {
  const [lambda, setLambda] = useState(0.3);
  const l2 = REG_W.map(([, w]) => w / (1 + lambda * 1.4));
  const l1 = REG_W.map(([, w]) => Math.sign(w) * Math.max(0, Math.abs(w) - lambda * 0.85));
  const zeros = l1.filter((v) => v === 0).length;
  return (
    <div>
      <Stage label={`Regularization lambda ${lambda.toFixed(2)}; Lasso zeroed ${zeros} of 5 coefficients, Ridge zeroed none`}>
        <div className="grid sm:grid-cols-2 gap-6">
          <div>
            <p className="font-mono2 text-xs mb-2.5" style={{ color: TEAL }}>L2 · RIDGE — shrinks smoothly, never zero</p>
            <div className="space-y-2">{REG_W.map(([n], i) => <Bar key={n} label={n} v={l2[i] ?? 0} max={2.4} color={TEAL} text={(l2[i] ?? 0).toFixed(2)} />)}</div>
          </div>
          <div>
            <p className="font-mono2 text-xs mb-2.5" style={{ color: PINK }}>L1 · LASSO — snaps weak features to exactly 0</p>
            <div className="space-y-2">{REG_W.map(([n], i) => (
              <Bar key={n} label={n} v={l1[i] ?? 0} max={2.4} color={(l1[i] ?? 0) === 0 ? "#555" : PINK}
                text={(l1[i] ?? 0) === 0 ? "0 ✕ dropped" : (l1[i] ?? 0).toFixed(2)} />
            ))}</div>
          </div>
        </div>
        <div className="flex items-center gap-5 mt-5" aria-hidden>
          <svg viewBox="0 0 110 80" className="w-24 h-auto shrink-0">
            <polygon points="55,6 96,40 55,74 14,40" fill="none" stroke={PINK} strokeWidth={2} />
            <ellipse cx={72} cy={26} rx={30} ry={16} fill="none" stroke={DIMT} strokeDasharray="4 3" />
            <circle cx={55} cy={6} r={4} fill={YELLOW} />
            <text x={55} y={79} fill={DIMT} fontSize={9} textAnchor="middle">L1 diamond → corner = zero</text>
          </svg>
          <svg viewBox="0 0 110 80" className="w-24 h-auto shrink-0">
            <circle cx={55} cy={40} r={30} fill="none" stroke={TEAL} strokeWidth={2} />
            <ellipse cx={72} cy={26} rx={30} ry={16} fill="none" stroke={DIMT} strokeDasharray="4 3" />
            <circle cx={76} cy={20} r={4} fill={YELLOW} />
            <text x={55} y={79} fill={DIMT} fontSize={9} textAnchor="middle">L2 circle → smooth shrink</text>
          </svg>
          <p className="text-sm flex-1" style={{ color: DIMT }}>Loss contours (dashed) touch the L1 diamond at a corner on an axis — that corner is a zero coefficient. The L2 circle has no corners.</p>
        </div>
        <Readout items={[["λ", lambda.toFixed(2)], ["Lasso features kept", `${5 - zeros}/5`], ["Ridge features kept", "5/5"]]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Lambda λ strength" value={lambda} min={0} max={2} step={0.05} onChange={setLambda} format={(v) => v.toFixed(2)} />
        <p className="text-sm text-[var(--dim)] mt-1">Push λ up: Lasso deletes 'noise feat.' first, then 'floor'. Ridge only shrinks. Too much λ underfits both.</p>
      </div>
    </div>
  );
}

/* ---------- SVM & Kernel ---------- */
const SVM_PTS: [number, number, number][] = [
  [1.5, 4.2, 0], [2.4, 5.2, 0], [3.2, 3.4, 0], [2.8, 6, 0], [4.2, 4.2, 0], [1.8, 6.4, 0],
  [6, 4.9, 1], [6.8, 6.2, 1], [7.6, 4.6, 1], [6.4, 7.6, 1], [8.4, 6.4, 1], [5.6, 6.2, 1],
];
export function SvmViz() {
  const [kernel, setKernel] = useState<"linear" | "rbf">("linear");
  const [C, setC] = useState(1);
  const margin = Math.max(0.35, Math.min(2.2, 1.5 / Math.sqrt(C)));
  // distance from boundary line x+y=9.2 (linear) — support vectors are closest per class
  const dists = SVM_PTS.map(([x, y]) => Math.abs(x + y - 9.7) / Math.SQRT2);
  const svIdx = new Set<number>();
  [0, 1].forEach((cls) => {
    SVM_PTS.map((p, i) => ({ i, d: dists[i] ?? 9, cls: p[2] })).filter((o) => o.cls === cls)
      .sort((a, b) => a.d - b.d).slice(0, 2).forEach((o) => svIdx.add(o.i));
  });
  const violations = dists.filter((d) => d < margin * 0.55).length;
  const W = 520, H = 320, px = (x: number) => 35 + (x / 10) * (W - 70), py = (y: number) => H - 30 - (y / 10) * (H - 60);
  const off = margin * 0.55 * Math.SQRT2;
  const curve = Array.from({ length: 41 }, (_, i) => {
    const x = i * 0.25;
    const y = 9.7 - x + Math.sin(x * 1.15) * 0.7;
    return `${px(x)},${py(Math.max(0, Math.min(10, y)))}`;
  }).join(" ");
  return (
    <div>
      <Stage label={`SVM ${kernel} kernel, C ${C.toFixed(1)}, ${svIdx.size} support vectors, margin ${margin.toFixed(2)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[2.5, 5, 7.5].map((v) => <g key={v}><line x1={px(v)} x2={px(v)} y1={py(0)} y2={py(10)} stroke={GRID} /><line x1={px(0)} x2={px(10)} y1={py(v)} y2={py(v)} stroke={GRID} /></g>)}
          {kernel === "linear" ? (
            <g style={{ transition: "all .3s" }}>
              <line x1={px(0)} y1={py(9.7 + off)} x2={px(9.7 + off)} y2={py(0)} stroke={TEAL} strokeDasharray="6 5" strokeWidth={1.8} opacity={0.75} />
              <line x1={px(0)} y1={py(9.7 - off)} x2={px(9.7 - off)} y2={py(0)} stroke={PINK} strokeDasharray="6 5" strokeWidth={1.8} opacity={0.75} />
              <line x1={px(0)} y1={py(9.7)} x2={px(9.7)} y2={py(0)} stroke={YELLOW} strokeWidth={3.5} strokeLinecap="round" />
            </g>
          ) : (
            <g>
              <polyline points={curve} fill="none" stroke={YELLOW} strokeWidth={3.5} strokeLinejoin="round" />
              <text x={px(5)} y={py(8.6)} fill={YELLOW} fontSize={12} textAnchor="middle">curved RBF boundary</text>
            </g>
          )}
          {SVM_PTS.map(([x, y, cls], i) => (
            <g key={i}>
              {svIdx.has(i) && <circle cx={px(x)} cy={py(y)} r={15} fill="none" stroke={YELLOW} strokeWidth={2.5} className="pulse-node" />}
              <circle cx={px(x)} cy={py(y)} r={8} fill={cls === 0 ? TEAL : PINK} stroke="#101826" strokeWidth={2} />
            </g>
          ))}
          <text x={px(2)} y={py(8.8)} fill={TEAL} fontSize={13}>class A</text>
          <text x={px(7.6)} y={py(2.2)} fill={PINK} fontSize={13}>class B</text>
          <text x={px(5)} y={H - 8} fill={DIMT} fontSize={11} textAnchor="middle">○ ringed = support vectors (only they define the boundary)</text>
        </svg>
        <Readout items={[["kernel", kernel === "linear" ? "linear" : "RBF"], ["C", C.toFixed(1)], ["margin width", margin.toFixed(2)], ["support vectors", String(svIdx.size)], ["points in margin", String(violations)]]} />
      </Stage>
      <div className="mt-2">
        <div className="flex flex-wrap gap-2 mb-1" role="group" aria-label="SVM kernel">
          <Btn pressed={kernel === "linear"} primary={kernel === "linear"} onClick={() => setKernel("linear")}>Linear kernel</Btn>
          <Btn pressed={kernel === "rbf"} primary={kernel === "rbf"} onClick={() => setKernel("rbf")}>RBF kernel</Btn>
        </div>
        <Slider label="C penalty" value={C} min={0.1} max={10} step={0.1} onChange={setC} format={(v) => v.toFixed(1)} />
        <p className="text-sm text-[var(--dim)] mt-1">Small C: wide street, tolerate violations. Large C: narrow street, fit every point. RBF bends the boundary around class regions.</p>
      </div>
    </div>
  );
}

/* ---------- KNN ---------- */
const KNN_PTS: [number, number, number][] = [
  [1.5, 7.5, 0], [2.4, 8.4, 0], [3.2, 7, 0], [2, 6, 0], [3.8, 8.6, 0], [4.4, 6.8, 0], [1.2, 5.2, 0],
  [6.4, 3.4, 1], [7.4, 2.4, 1], [8.2, 3.8, 1], [7, 4.6, 1], [8.6, 1.8, 1], [5.8, 2.2, 1], [8.8, 5.2, 1],
  [5.2, 5.4, 0], [5.6, 4.4, 1],
];
export function KnnViz() {
  const [q, setQ] = useState<[number, number]>([5, 5.6]);
  const [K, setK] = useState(5);
  const [metric, setMetric] = useState<"euclidean" | "manhattan">("euclidean");
  const svgRef = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const ranked = KNN_PTS.map(([x, y, cls], i) => ({
    i, x, y, cls,
    d: metric === "euclidean" ? Math.hypot(x - q[0], y - q[1]) : Math.abs(x - q[0]) + Math.abs(y - q[1]),
  })).sort((a, b) => a.d - b.d);
  const neighbors = ranked.slice(0, K);
  const votes0 = neighbors.filter((n) => n.cls === 0).length;
  const votes1 = K - votes0;
  const pred = votes0 === votes1 ? "tie" : votes0 > votes1 ? "class A (teal)" : "class B (pink)";
  const radius = neighbors[neighbors.length - 1]?.d ?? 0;
  const W = 520, H = 330, px = (x: number) => 35 + (x / 10) * (W - 70), py = (y: number) => H - 28 - (y / 10) * (H - 56);
  const scaleX = (W - 70) / 10;
  const onPointer = (e: React.PointerEvent) => {
    if (!dragging.current || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const x = (((e.clientX - rect.left) / rect.width) * W - 35) / scaleX;
    const y = (H - 28 - ((e.clientY - rect.top) / rect.height) * H) / ((H - 56) / 10);
    setQ([Math.max(0.3, Math.min(9.7, +x.toFixed(2))), Math.max(0.3, Math.min(9.7, +y.toFixed(2)))]);
  };
  return (
    <div>
      <Stage label={`KNN query at ${q[0]}, ${q[1]}; K ${K}; votes teal ${votes0} pink ${votes1}; prediction ${pred}`}>
        <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full h-auto touch-none select-none"
          onPointerMove={onPointer} onPointerUp={() => { dragging.current = false; }} onPointerLeave={() => { dragging.current = false; }}>
          {metric === "euclidean"
            ? <circle cx={px(q[0])} cy={py(q[1])} r={radius * scaleX} fill="rgba(242,193,78,0.07)" stroke={YELLOW} strokeDasharray="6 5" strokeWidth={1.8} style={{ transition: "all .25s" }} />
            : <polygon fill="rgba(242,193,78,0.07)" stroke={YELLOW} strokeDasharray="6 5" strokeWidth={1.8}
                points={`${px(q[0])},${py(q[1] + radius)} ${px(q[0] + radius)},${py(q[1])} ${px(q[0])},${py(q[1] - radius)} ${px(q[0] - radius)},${py(q[1])}`} />}
          {neighbors.map((n) => <line key={n.i} x1={px(q[0])} y1={py(q[1])} x2={px(n.x)} y2={py(n.y)} stroke={YELLOW} strokeWidth={1.4} opacity={0.55} className="attn-line" />)}
          {KNN_PTS.map(([x, y, cls], i) => {
            const isN = neighbors.some((n) => n.i === i);
            return <circle key={i} cx={px(x)} cy={py(y)} r={isN ? 9 : 6.5} fill={cls === 0 ? TEAL : PINK}
              stroke={isN ? "#fff" : "#101826"} strokeWidth={isN ? 2.5 : 2} opacity={isN ? 1 : 0.45} style={{ transition: "all .25s" }} />;
          })}
          <circle cx={px(q[0])} cy={py(q[1])} r={13} fill={YELLOW} stroke="#101826" strokeWidth={2.5} style={{ cursor: "grab" }}
            role="slider" aria-label="Drag query point" aria-valuenow={Math.round(q[0] * 10)}
            onPointerDown={(e) => { dragging.current = true; (e.target as Element).setPointerCapture?.(e.pointerId); }} />
          <text x={px(q[0])} y={py(q[1]) - 20} fill={YELLOW} fontSize={13} textAnchor="middle" fontWeight={700}>query ⟳ drag me</text>
        </svg>
        <div className="space-y-2 mt-2" aria-live="polite">
          <Bar label="votes A teal" v={votes0} max={K} color={TEAL} text={`${votes0}/${K}`} />
          <Bar label="votes B pink" v={votes1} max={K} color={PINK} text={`${votes1}/${K}`} />
        </div>
        <Readout items={[["K", String(K)], ["metric", metric], ["neighborhood radius", radius.toFixed(2)], ["prediction", pred]]} />
      </Stage>
      <div className="mt-2">
        <Slider label="K neighbors" value={K} min={1} max={11} step={1} onChange={setK} />
        <Slider label="Query X" value={q[0]} min={0.3} max={9.7} step={0.1} onChange={(v) => setQ([v, q[1]])} format={(v) => v.toFixed(1)} />
        <Slider label="Query Y" value={q[1]} min={0.3} max={9.7} step={0.1} onChange={(v) => setQ([q[0], v])} format={(v) => v.toFixed(1)} />
        <div className="flex flex-wrap gap-2 mt-1" role="group" aria-label="Distance metric">
          <Btn pressed={metric === "euclidean"} primary={metric === "euclidean"} onClick={() => setMetric("euclidean")}>Euclidean distance</Btn>
          <Btn pressed={metric === "manhattan"} primary={metric === "manhattan"} onClick={() => setMetric("manhattan")}>Manhattan distance</Btn>
        </div>
        <p className="text-sm text-[var(--dim)] mt-2">Drag the query between the clusters. K=1 flips with one noisy point; larger K smooths the vote.</p>
      </div>
    </div>
  );
}

/* ---------- Random Forest ---------- */
export function RandomForestViz() {
  const [trees, setTrees] = useState(9);
  const [seed, setSeed] = useState(1);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setTrees((t) => { if (t >= 25) { setPlaying(false); return t; } return t + 1; }), 320);
    return () => clearInterval(id);
  }, [playing]);
  const vote = (i: number) => {
    const v = Math.abs(Math.sin((i + 1) * 12.9898 + seed * 78.233)) % 1;
    return v < 0.68 ? 0 : 1; // most trees say class A for this query
  };
  const votes = Array.from({ length: trees }, (_, i) => vote(i));
  const a = votes.filter((v) => v === 0).length, b = trees - a;
  const shown = Math.min(trees, 15);
  return (
    <div>
      <Stage label={`Random forest with ${trees} trees; votes A ${a}, B ${b}`}>
        <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>
          EACH TREE: bootstrap sample (~63% unique rows) + random features per split → one vote
        </p>
        <div className="grid grid-cols-5 gap-2" aria-hidden>
          {Array.from({ length: shown }, (_, i) => {
            const v = vote(i);
            return (
              <div key={`${seed}-${i}`} className="token-chip rounded-2xl p-2.5 text-center" style={{
                animationDelay: `${i * 0.06}s`,
                background: v === 0 ? "rgba(45,212,191,0.13)" : "rgba(244,114,182,0.13)",
                border: `1px solid ${v === 0 ? TEAL : PINK}`,
              }}>
                <svg viewBox="0 0 40 34" className="w-9 h-auto mx-auto">
                  <circle cx={20} cy={7} r={5} fill={v === 0 ? TEAL : PINK} />
                  <line x1={20} y1={12} x2={10} y2={22} stroke={DIMT} /><line x1={20} y1={12} x2={30} y2={22} stroke={DIMT} />
                  <circle cx={10} cy={26} r={4.5} fill={TEAL} opacity={0.8} /><circle cx={30} cy={26} r={4.5} fill={PINK} opacity={0.8} />
                </svg>
                <p className="font-mono2 text-[11px] mt-1" style={{ color: v === 0 ? TEAL : PINK }}>tree {i + 1}: {v === 0 ? "A" : "B"}</p>
              </div>
            );
          })}
          {trees > shown && <div className="rounded-2xl p-2.5 grid place-items-center font-mono2 text-sm" style={{ border: `1px dashed ${DIMT}`, color: DIMT }}>+{trees - shown} more</div>}
        </div>
        <div className="space-y-2 mt-5" aria-live="polite">
          <Bar label="votes A" v={a} max={trees} color={TEAL} text={`${a} (${Math.round(a / trees * 100)}%)`} />
          <Bar label="votes B" v={b} max={trees} color={PINK} text={`${b} (${Math.round(b / trees * 100)}%)`} />
        </div>
        <Readout items={[["trees", String(trees)], ["prediction", a >= b ? "class A" : "class B"], ["vote share A", `${Math.round(a / trees * 100)}%`]]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Number of trees" value={trees} min={1} max={25} step={1} onChange={setTrees} />
        <div className="flex flex-wrap gap-2 mt-1">
          <Btn primary onClick={() => { if (trees >= 25) setTrees(1); setPlaying((p) => !p); }}>{playing ? "Pause growing" : "▶ Grow the forest"}</Btn>
          <Btn onClick={() => setSeed(seed + 1)}>New bootstrap samples</Btn>
        </div>
        <p className="text-sm text-[var(--dim)] mt-2">One tree is one noisy opinion. As trees accumulate, the vote share stabilizes — variance cancelling in public. New bootstrap samples reshuffle which trees dissent.</p>
      </div>
    </div>
  );
}

/* ---------- PCA ---------- */
const PCA_PTS: [number, number][] = Array.from({ length: 26 }, (_, i) => {
  const t = -4 + i * 0.32;
  const noise = Math.sin(i * 12.9898) * 0.85;
  return [5 + t * 0.85, 5 + t * 0.62 + noise] as [number, number];
});
export function PcaViz() {
  const [angle, setAngle] = useState(36);
  const [components, setComponents] = useState(1);
  const [projected, setProjected] = useState(false);
  const stats = useMemo(() => {
    const mx = PCA_PTS.reduce((s, p) => s + p[0], 0) / PCA_PTS.length;
    const my = PCA_PTS.reduce((s, p) => s + p[1], 0) / PCA_PTS.length;
    const total = PCA_PTS.reduce((s, p) => s + (p[0] - mx) ** 2 + (p[1] - my) ** 2, 0) / PCA_PTS.length;
    return { mx, my, total };
  }, []);
  const rad = angle * Math.PI / 180;
  const dir: [number, number] = [Math.cos(rad), Math.sin(rad)];
  const projVar = PCA_PTS.reduce((s, p) => s + ((p[0] - stats.mx) * dir[0] + (p[1] - stats.my) * dir[1]) ** 2, 0) / PCA_PTS.length;
  const captured = Math.min(100, projVar / stats.total * 100);
  const reconErr = components === 2 ? 0 : Math.max(0, stats.total - projVar);
  const W = 520, H = 320, px = (x: number) => 35 + (x / 10) * (W - 70), py = (y: number) => H - 28 - (y / 10) * (H - 56);
  const axisPt = (s: number): [number, number] => [stats.mx + dir[0] * s, stats.my + dir[1] * s];
  const [ax1, ay1] = axisPt(-4.6), [ax2, ay2] = axisPt(4.6);
  const perp: [number, number] = [-dir[1], dir[0]];
  const [bx1, by1] = [stats.mx + perp[0] * -2, stats.my + perp[1] * -2] as [number, number];
  const [bx2, by2] = [stats.mx + perp[0] * 2, stats.my + perp[1] * 2] as [number, number];
  return (
    <div>
      <Stage label={`PCA axis angle ${angle} degrees captures ${captured.toFixed(0)} percent variance; components ${components}; reconstruction error ${reconErr.toFixed(2)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[2.5, 5, 7.5].map((v) => <g key={v}><line x1={px(v)} x2={px(v)} y1={py(0)} y2={py(10)} stroke={GRID} /><line x1={px(0)} x2={px(10)} y1={py(v)} y2={py(v)} stroke={GRID} /></g>)}
          <line x1={px(bx1)} y1={py(by1)} x2={px(bx2)} y2={py(by2)} stroke={INDIGO} strokeWidth={2} strokeDasharray="5 4" opacity={components === 2 ? 1 : 0.4} />
          <line x1={px(ax1)} y1={py(ay1)} x2={px(ax2)} y2={py(ay2)} stroke={YELLOW} strokeWidth={3.5} strokeLinecap="round" style={{ transition: "all .2s" }} />
          <text x={px(ax2)} y={py(ay2) - 8} fill={YELLOW} fontSize={13} fontWeight={700}>PC1 axis</text>
          <text x={px(bx2)} y={py(by2) - 8} fill={INDIGO} fontSize={12}>PC2</text>
          {PCA_PTS.map(([x, y], i) => {
            const t = (x - stats.mx) * dir[0] + (y - stats.my) * dir[1];
            const [rx, ry] = axisPt(t);
            const showX = projected && components === 1 ? rx : x;
            const showY = projected && components === 1 ? ry : y;
            return (
              <g key={i}>
                {projected && components === 1 && <line x1={px(x)} y1={py(y)} x2={px(rx)} y2={py(ry)} stroke={PINK} strokeDasharray="3 3" opacity={0.6} />}
                <circle className="viz-ball" cx={px(showX)} cy={py(showY)} r={6} fill={TEAL} stroke="#101826" strokeWidth={2} />
              </g>
            );
          })}
        </svg>
        <div className="space-y-2 mt-2" aria-live="polite">
          <Bar label="PC1 variance" v={captured} max={100} color={YELLOW} text={`${captured.toFixed(0)}%`} />
          <Bar label="PC2 variance" v={100 - captured} max={100} color={INDIGO} text={`${(100 - captured).toFixed(0)}%`} />
        </div>
        <Readout items={[["axis angle", `${angle}°`], ["variance captured", `${captured.toFixed(1)}%`], ["components kept", String(components)], ["reconstruction error", reconErr.toFixed(2)]]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Axis angle °" value={angle} min={0} max={90} step={1} onChange={setAngle} format={(v) => `${v}°`} />
        <Slider label="Components kept" value={components} min={1} max={2} step={1} onChange={setComponents} />
        <div className="flex flex-wrap gap-2 mt-1">
          <Btn primary pressed={projected} onClick={() => setProjected((p) => !p)}>{projected ? "Show original points" : "▶ Project onto PC1"}</Btn>
          <Btn onClick={() => setAngle(36)}>Snap to true PC1 (≈36°)</Btn>
        </div>
        <p className="text-sm text-[var(--dim)] mt-2">Rotate the axis: captured variance peaks at PC1. Project with 1 component and 2D collapses to a line; keep 2 and reconstruction is exact.</p>
      </div>
    </div>
  );
}

/* ---------- Transformer Block ---------- */
const BLOCK_STEPS = [
  { title: "Input stream x", shape: "[seq × 4096]", body: "Token vectors enter the block. Everything in the block preserves this shape so blocks can stack." },
  { title: "RMSNorm", shape: "[seq × 4096]", body: "Each token vector is rescaled by its root-mean-square — stable magnitude before attention, whatever the stream has grown to." },
  { title: "Multi-Head Attention", shape: "Q,K,V [32 heads × seq × 128]", body: "Tokens communicate: each gathers context from the others. Output is a correction Δ₁, not a replacement." },
  { title: "Residual Add", shape: "x + Δ₁", body: "The skip connection adds the correction back to the untouched stream. Gradients later flow straight through this +." },
  { title: "RMSNorm → FFN (SwiGLU)", shape: "4096 → 14336 → 4096", body: "Per-token computation: expand wide, gate with SwiGLU, contract back. No token mixing here — this is where knowledge is applied." },
  { title: "Residual Add → output", shape: "x₁ + Δ₂  [seq × 4096]", body: "Second correction added. Same shape out as in — repeat this block 32× (LLaMA-3 8B) and you have the model." },
];
export function TransformerBlockViz() {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setStep((s) => { if (s >= BLOCK_STEPS.length - 1) { setPlaying(false); return s; } return s + 1; }), 1500);
    return () => clearInterval(id);
  }, [playing]);
  const cur = BLOCK_STEPS[step] as typeof BLOCK_STEPS[number];
  const normVals = step === 0 ? [2.8, -1.9, 3.4, 0.6, -2.6] : [1.1, -0.75, 1.34, 0.24, -1.02];
  return (
    <div>
      <Stage label={`Transformer block step ${step + 1}: ${cur.title}`}>
        <div className="flex flex-wrap items-stretch gap-1.5" aria-hidden>
          {BLOCK_STEPS.map((s, i) => (
            <div key={s.title} className="flex items-center gap-1.5 flex-1 min-w-[92px]">
              <div className="rounded-2xl p-3 flex-1 h-full" style={{
                background: i === step ? YELLOW : i < step ? "rgba(45,212,191,0.18)" : "rgba(255,255,255,0.05)",
                color: i === step ? "#101826" : "#eef0f3",
                border: `1px solid ${i === step ? YELLOW : "rgba(255,255,255,0.16)"}`,
                transform: i === step ? "translateY(-5px)" : "none", transition: "all .35s",
              }}>
                <p className="font-mono2 text-[10px] uppercase tracking-wide" style={{ opacity: 0.7 }}>step {i + 1}</p>
                <p className="font-semibold text-[13px] leading-tight mt-0.5">{s.title}</p>
                <p className="font-mono2 text-[10px] mt-1" style={{ opacity: 0.75 }}>{s.shape}</p>
              </div>
              {i < BLOCK_STEPS.length - 1 && <span style={{ color: DIMT }}>→</span>}
            </div>
          ))}
        </div>
        <svg viewBox="0 0 520 64" className="w-full h-auto mt-3" aria-hidden>
          <path d="M30,52 C150,4 370,4 490,52" fill="none" stroke={step >= 3 ? TEAL : "rgba(255,255,255,0.25)"}
            strokeWidth={3} className="attn-line" style={{ transition: "stroke .4s" }} />
          <text x={260} y={16} fill={step >= 3 ? TEAL : DIMT} fontSize={15} textAnchor="middle" fontWeight={700}>
            residual skip connection
          </text>
          <circle cx={30} cy={52} r={5} fill={TEAL} /><circle cx={490} cy={52} r={5} fill={TEAL} />
        </svg>
        <div aria-live="polite">
          <p className="font-semibold text-lg">{step + 1}. {cur.title} <span className="font-mono2 text-sm" style={{ color: YELLOW }}>{cur.shape}</span></p>
          <p className="mt-1 leading-relaxed" style={{ color: DIMT }}>{cur.body}</p>
        </div>
        <div className="flex items-end gap-2 mt-4 h-20" aria-hidden>
          {normVals.map((v, i) => (
            <div key={i} className="flex-1 flex flex-col justify-end h-full">
              <div className="rounded-t-md" style={{ height: `${Math.abs(v) / 3.4 * 100}%`, background: v >= 0 ? INDIGO : PINK, transition: "height .45s" }} />
              <span className="font-mono2 text-[10px] text-center mt-1" style={{ color: DIMT }}>{v.toFixed(1)}</span>
            </div>
          ))}
          <p className="font-mono2 text-[11px] w-32 shrink-0" style={{ color: DIMT }}>
            {step === 0 ? "raw stream values (large, uneven)" : "after RMSNorm (stable scale)"}
          </p>
        </div>
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary onClick={() => { if (step >= BLOCK_STEPS.length - 1) setStep(0); setPlaying((p) => !p); }}>{playing ? "Pause block flow" : "▶ Play block flow"}</Btn>
        <Btn disabled={step >= BLOCK_STEPS.length - 1} onClick={() => setStep(step + 1)}>Next step →</Btn>
        <Btn onClick={() => { setStep(0); setPlaying(false); }}>Reset</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Pre-norm block, as in LLaMA: Norm → sub-layer → residual add, twice. Attention communicates; FFN computes; residuals keep it trainable.</p>
    </div>
  );
}

/* ---------- KV Cache ---------- */
const KV_WORDS = ["The", "animal", "crossed", "the", "street", "because", "it", "was", "tired", "."];
export function KvCacheViz() {
  const [n, setN] = useState(3);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setN((v) => { if (v >= KV_WORDS.length) { setPlaying(false); return v; } return v + 1; }), 750);
    return () => clearInterval(id);
  }, [playing]);
  const withCache = n;
  const without = n * (n + 1) / 2;
  const saved = without ? Math.round((1 - withCache / without) * 100) : 0;
  return (
    <div>
      <Stage label={`KV cache with ${n} tokens; projections with cache ${withCache}, without ${without}, saving ${saved} percent`}>
        <div className="flex flex-wrap gap-1.5" aria-live="polite">
          {KV_WORDS.slice(0, n).map((w, i) => (
            <span key={i} className="token-chip font-mono2 text-sm px-2.5 py-1.5 rounded-md" style={{
              animationDelay: "0s",
              background: i === n - 1 ? YELLOW : "rgba(167,155,255,0.16)",
              color: i === n - 1 ? "#101826" : "#e6e2ff",
              border: `1px solid ${i === n - 1 ? YELLOW : INDIGO}`, fontWeight: i === n - 1 ? 700 : 400,
            }}>{w}{i === n - 1 ? " ← new" : ""}</span>
          ))}
        </div>
        <p className="font-mono2 text-xs mt-5 mb-2" style={{ color: DIMT }}>KV CACHE — one K row + one V row stored per token, per layer, per head</p>
        <div className="space-y-1" aria-hidden>
          {KV_WORDS.slice(0, n).map((w, i) => (
            <div key={i} className="flex items-center gap-2">
              <span className="font-mono2 text-[11px] w-16 text-right" style={{ color: i === n - 1 ? YELLOW : DIMT }}>{w}</span>
              <div className="flex gap-[3px] flex-1">
                {Array.from({ length: 12 }, (_, j) => (
                  <span key={j} className="h-3.5 flex-1 rounded-[3px]" style={{
                    background: i === n - 1 ? YELLOW : j < 6 ? "rgba(45,212,191,0.55)" : "rgba(167,155,255,0.55)",
                    opacity: 0.45 + Math.abs(Math.sin(i * 7 + j * 3)) * 0.55, transition: "all .3s",
                  }} />
                ))}
              </div>
              <span className="font-mono2 text-[10px] w-14" style={{ color: DIMT }}>{i === n - 1 ? "computed" : "cached ✓"}</span>
            </div>
          ))}
        </div>
        <div className="grid grid-cols-3 gap-3 mt-5 text-center">
          <div className="rounded-2xl p-3" style={{ background: "rgba(45,212,191,0.12)", border: `1px solid ${TEAL}` }}>
            <p className="font-mono2 text-2xl" style={{ color: TEAL }}>{withCache}</p>
            <p className="text-xs" style={{ color: DIMT }}>K/V projections WITH cache</p>
          </div>
          <div className="rounded-2xl p-3" style={{ background: "rgba(244,114,182,0.12)", border: `1px solid ${PINK}` }}>
            <p className="font-mono2 text-2xl" style={{ color: PINK }}>{without}</p>
            <p className="text-xs" style={{ color: DIMT }}>WITHOUT cache (recompute past)</p>
          </div>
          <div className="rounded-2xl p-3" style={{ background: "rgba(242,193,78,0.12)", border: `1px solid ${YELLOW}` }}>
            <p className="font-mono2 text-2xl" style={{ color: YELLOW }}>{saved}%</p>
            <p className="text-xs" style={{ color: DIMT }}>compute saved</p>
          </div>
        </div>
        <Readout items={[["tokens generated", String(n)], ["cache rows", `${n} K + ${n} V`], ["next step computes", "1 token only"]]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-3">
        <Btn primary disabled={n >= KV_WORDS.length} onClick={() => setN(n + 1)}>Generate next token →</Btn>
        <Btn onClick={() => { if (n >= KV_WORDS.length) setN(1); setPlaying((p) => !p); }}>{playing ? "Pause generation" : "▶ Play generation"}</Btn>
        <Btn onClick={() => { setN(1); setPlaying(false); }}>Reset</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Each new token computes only its own K,V and appends them. Without the cache, every step redoes the whole past — quadratic waste.</p>
    </div>
  );
}

/* ---------- Chunking / Hybrid / Reranking ---------- */
const HYBRID_DOCS = [
  { name: "Manual §4.2 — ERR-4021 refund steps", bm25: 0.95, vec: 0.62, cross: 0.94 },
  { name: "Blog: 'refund policy explained'", bm25: 0.55, vec: 0.88, cross: 0.71 },
  { name: "FAQ: returns & exchanges", bm25: 0.48, vec: 0.81, cross: 0.66 },
  { name: "Changelog: billing v2.1 notes", bm25: 0.72, vec: 0.40, cross: 0.38 },
  { name: "Policy PDF p.12 — dispute window", bm25: 0.60, vec: 0.74, cross: 0.83 },
];
export function ChunkHybridViz() {
  const [chunkSize, setChunkSize] = useState(300);
  const [overlap, setOverlap] = useState(30);
  const [reranked, setReranked] = useState(false);
  const docLen = 1200;
  const step = Math.max(50, chunkSize - overlap);
  const chunks = Math.max(1, Math.ceil((docLen - overlap) / step));
  const fused = HYBRID_DOCS.map((d) => ({ ...d, fused: 0.5 * d.bm25 + 0.5 * d.vec }));
  const ordered = [...fused].sort((a, b) => (reranked ? b.cross - a.cross : b.fused - a.fused));
  const chunkColors = [TEAL, INDIGO, YELLOW, PINK, "#7dd3fc", "#a3e635", "#fb923c", "#e879f9"];
  return (
    <div>
      <Stage label={`Chunking 1200 token document into ${chunks} chunks of ${chunkSize} with overlap ${overlap}; reranking ${reranked ? "applied" : "not applied"}; top result ${ordered[0]?.name}`}>
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>DOCUMENT (1200 tokens) → CHUNKS — overlap shown as shared stripes</p>
        <div className="flex h-12 rounded-xl overflow-hidden" aria-hidden>
          {Array.from({ length: chunks }, (_, i) => (
            <div key={i} className="grid place-items-center font-mono2 text-[11px] font-semibold text-[#101826]"
              style={{ flex: 1, background: chunkColors[i % chunkColors.length], opacity: 0.55 + (i % 2) * 0.35, transition: "all .3s", borderRight: "2px solid #101826" }}>
              {chunks <= 8 ? `chunk ${i + 1}` : i + 1}
            </div>
          ))}
        </div>
        <p className="font-mono2 text-xs mt-5 mb-2" style={{ color: DIMT }}>
          QUERY: “ERR-4021 refund policy” — BM25 (exact code) + vector (meaning) fused{reranked ? " → cross-encoder reranked" : ""}
        </p>
        <ol className="space-y-2" aria-live="polite">
          {ordered.map((d, i) => (
            <li key={d.name} className="rounded-2xl px-4 py-3 token-chip" style={{
              animationDelay: `${i * 0.1}s`,
              background: i === 0 ? "rgba(45,212,191,0.12)" : "rgba(255,255,255,0.04)",
              border: `1px solid ${i === 0 ? TEAL : "rgba(255,255,255,0.12)"}`,
            }}>
              <div className="flex items-center gap-3">
                <span className="font-mono2 font-bold">#{i + 1}</span>
                <span className="flex-1 text-sm font-medium leading-snug">{d.name}</span>
                <span className="font-mono2 text-sm" style={{ color: YELLOW }}>{(reranked ? d.cross : d.fused).toFixed(2)}</span>
              </div>
              <div className="grid grid-cols-2 gap-x-4 gap-y-1 mt-2">
                <Bar label="BM25" v={d.bm25} max={1} color={TEAL} text={d.bm25.toFixed(2)} />
                <Bar label="vector" v={d.vec} max={1} color={INDIGO} text={d.vec.toFixed(2)} />
              </div>
            </li>
          ))}
        </ol>
        <Readout items={[["chunks", String(chunks)], ["chunk size", `${chunkSize} tok`], ["overlap", `${overlap} tok`], ["top result", `#1 ${ordered[0]?.name.split("—")[0]?.trim()}`]]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Chunk size tokens" value={chunkSize} min={100} max={800} step={50} onChange={setChunkSize} />
        <Slider label="Chunk overlap tokens" value={overlap} min={0} max={150} step={10} onChange={setOverlap} />
        <div className="flex flex-wrap gap-2 mt-1">
          <Btn primary pressed={reranked} onClick={() => setReranked((r) => !r)}>
            {reranked ? "↩ Back to hybrid order" : "▶ Apply cross-encoder reranking"}
          </Btn>
        </div>
        <p className="text-sm text-[var(--dim)] mt-2">BM25 alone loves the changelog (exact code, wrong doc); vectors alone love the blog. Fusion balances them; the reranker reads query+chunk together and promotes the true manual section.</p>
      </div>
    </div>
  );
}

/* ---------- LoRA / QLoRA ---------- */
export function LoraViz() {
  const [rank, setRank] = useState(16);
  const [qlora, setQlora] = useState(false);
  const d = 4096;
  const full = d * d;
  const trainable = 2 * d * rank;
  const pct = trainable / full * 100;
  const baseGB = qlora ? 3.5 : 14;
  const fmt = (n: number) => n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : `${Math.round(n / 1000)}k`;
  const grid = (rows: number, cols: number, color: string, label: string, frozen?: boolean) => (
    <div className="text-center">
      <div className="grid gap-[2px] mx-auto" style={{ gridTemplateColumns: `repeat(${cols}, 1fr)`, width: cols * 11 }} aria-hidden>
        {Array.from({ length: rows * cols }, (_, i) => (
          <span key={i} className="block h-[9px] rounded-[2px]" style={{
            background: color, opacity: frozen ? 0.28 : 0.45 + Math.abs(Math.sin(i * 3.7)) * 0.55,
          }} />
        ))}
      </div>
      <p className="font-mono2 text-[11px] mt-2" style={{ color: DIMT }}>{label}</p>
    </div>
  );
  const rCols = Math.max(1, Math.round(Math.log2(rank)));
  return (
    <div>
      <Stage label={`LoRA rank ${rank}; trainable ${fmt(trainable)} of ${fmt(full)} per matrix, ${pct.toFixed(2)} percent; base model ${baseGB} gigabytes${qlora ? " with QLoRA 4-bit" : ""}`}>
        <div className="flex flex-wrap items-center justify-center gap-4 sm:gap-6" aria-hidden>
          {grid(10, 10, "#8b93a3", `W frozen\n4096×4096`, true)}
          <span className="font-display text-3xl" style={{ color: DIMT }}>+</span>
          {grid(10, rCols, TEAL, `B trainable\n4096×${rank}`)}
          <span className="font-display text-2xl" style={{ color: DIMT }}>×</span>
          {grid(rCols, 10, PINK, `A trainable\n${rank}×4096`)}
        </div>
        <div className="space-y-2 mt-6" aria-live="polite">
          <Bar label="full fine-tune" v={100} max={100} color="#8b93a3" text="16.7M / matrix" />
          <Bar label={`LoRA r=${rank}`} v={Math.max(pct, 0.6)} max={100} color={TEAL} text={`${fmt(trainable)} (${pct.toFixed(2)}%)`} />
        </div>
        <Readout items={[["rank r", String(rank)], ["trainable / matrix", fmt(trainable)], ["% of full", `${pct.toFixed(2)}%`],
          ["7B base memory", qlora ? "≈3.5GB (4-bit QLoRA)" : "≈14GB (bf16)"]]} />
      </Stage>
      <div className="mt-2">
        <Slider label="LoRA rank r" value={rank} min={1} max={64} step={1} onChange={setRank} />
        <div className="flex flex-wrap gap-2 mt-1" role="group" aria-label="LoRA rank presets">
          {[4, 8, 16, 32, 64].map((r) => (
            <Btn key={r} pressed={rank === r} primary={rank === r} onClick={() => setRank(r)}>r = {r}</Btn>
          ))}
          <Btn pressed={qlora} primary={qlora} onClick={() => setQlora((q) => !q)}>
            {qlora ? "QLoRA 4-bit base: ON" : "QLoRA 4-bit base: OFF"}
          </Btn>
        </div>
        <p className="text-sm text-[var(--dim)] mt-2">Rank is the width of the skinny matrices. Even r=64 trains under 3.2% per matrix. QLoRA additionally squeezes the frozen base to 4-bit so a 7B model fine-tunes on one GPU.</p>
      </div>
    </div>
  );
}

/* ---------- Quantization ---------- */
const QUANT_W = [0.437, -0.812, 0.123, 0.965, -0.34, 0.678, -0.055, 0.29, -0.57, 0.84, 0.02, -0.19];
export function QuantizationViz() {
  const [bits, setBits] = useState(8);
  const levels = 2 ** bits;
  const stepSize = 2 / (levels - 1);
  const quantized = QUANT_W.map((w) => Math.round((w + 1) / stepSize) * stepSize - 1);
  const maxErr = Math.max(...QUANT_W.map((w, i) => Math.abs(w - (quantized[i] ?? 0))));
  const mse = QUANT_W.reduce((s, w, i) => s + (w - (quantized[i] ?? 0)) ** 2, 0) / QUANT_W.length;
  const sizeGB = 7 * bits / 8;
  return (
    <div>
      <Stage label={`Quantization ${bits} bits, ${levels} levels, 7B model size ${sizeGB.toFixed(1)} gigabytes, max error ${maxErr.toFixed(3)}`}>
        <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>
          WEIGHTS SNAP TO THE {bits}-BIT GRID — {levels.toLocaleString()} LEVELS {bits <= 4 ? "(grid lines visible)" : ""}
        </p>
        <div className="relative" aria-hidden>
          {bits <= 5 && Array.from({ length: levels }, (_, i) => (
            <div key={i} className="absolute top-0 bottom-0 w-px" style={{ left: `${i / (levels - 1) * 100}%`, background: "rgba(255,255,255,0.14)" }} />
          ))}
          <div className="space-y-1.5 relative">
            {QUANT_W.map((w, i) => {
              const qv = quantized[i] ?? 0;
              return (
                <div key={i} className="relative h-5">
                  <span className="absolute top-1/2 -translate-y-1/2 w-3 h-3 rounded-full border-2" title="original"
                    style={{ left: `calc(${(w + 1) / 2 * 100}% - 6px)`, borderColor: DIMT, background: "transparent" }} />
                  <span className="absolute top-1/2 -translate-y-1/2 w-3.5 h-3.5 rounded-full viz-ball"
                    style={{ left: `calc(${(qv + 1) / 2 * 100}% - 7px)`, background: Math.abs(w - qv) > 0.05 ? PINK : TEAL }} />
                  <span className="absolute top-1/2 h-px" style={{
                    left: `${Math.min(w, qv) / 2 * 100 + 50}%`, width: `${Math.abs(w - qv) / 2 * 100}%`, background: PINK, opacity: 0.7,
                  }} />
                </div>
              );
            })}
          </div>
          <div className="flex justify-between font-mono2 text-[11px] mt-1" style={{ color: DIMT }}>
            <span>−1.0</span><span>○ original · ● quantized</span><span>+1.0</span>
          </div>
        </div>
        <div className="grid grid-cols-3 gap-3 mt-5 text-center">
          <div className="rounded-2xl p-3" style={{ background: "rgba(45,212,191,0.12)", border: `1px solid ${TEAL}` }}>
            <p className="font-mono2 text-2xl" style={{ color: TEAL }}>{sizeGB.toFixed(1)}GB</p>
            <p className="text-xs" style={{ color: DIMT }}>7B model size</p>
          </div>
          <div className="rounded-2xl p-3" style={{ background: "rgba(167,155,255,0.12)", border: `1px solid ${INDIGO}` }}>
            <p className="font-mono2 text-2xl" style={{ color: INDIGO }}>{levels.toLocaleString()}</p>
            <p className="text-xs" style={{ color: DIMT }}>grid levels</p>
          </div>
          <div className="rounded-2xl p-3" style={{ background: "rgba(244,114,182,0.12)", border: `1px solid ${PINK}` }}>
            <p className="font-mono2 text-2xl" style={{ color: PINK }}>{maxErr.toFixed(3)}</p>
            <p className="text-xs" style={{ color: DIMT }}>max snap error</p>
          </div>
        </div>
        <Readout items={[["bits", String(bits)], ["format", bits === 16 ? "FP16" : bits === 8 ? "INT8 / FP8" : bits === 4 ? "INT4 / NF4" : `${bits}-bit`],
          ["MSE", mse.toExponential(1)], ["vs FP16", `${(16 / bits).toFixed(1)}× smaller`]]} />
      </Stage>
      <div className="mt-2">
        <Slider label="Bits per weight" value={bits} min={2} max={16} step={1} onChange={setBits} format={(v) => `${v}-bit`} />
        <div className="flex flex-wrap gap-2 mt-1" role="group" aria-label="Quantization presets">
          {[16, 8, 4, 2].map((b) => (
            <Btn key={b} pressed={bits === b} primary={bits === b} onClick={() => setBits(b)}>{b}-bit</Btn>
          ))}
        </div>
        <p className="text-sm text-[var(--dim)] mt-2">16→8→4 bits: model halves each time, error stays tiny until 4-bit, then bites at 2-bit. Group-wise scales and GPTQ/AWQ push the safe point lower.</p>
      </div>
    </div>
  );
}

export const VIZ3: Record<string, () => React.ReactElement> = {
  "ml-regularization": RegularizationViz,
  "ml-support-vector-machine-svm": SvmViz,
  "ml-k-nearest-neighbors-knn": KnnViz,
  "ml-random-forest": RandomForestViz,
  "ml-principal-component-analysis-pca": PcaViz,
  "ai-transformer-block-full": TransformerBlockViz,
  "ai-kv-cache": KvCacheViz,
  "ai-chunking": ChunkHybridViz,
  "ai-lora": LoraViz,
  "ai-quantization": QuantizationViz,
};
