"use client";

// Batch 15 interactive visualizations. Real computation throughout:
// bootstrap resampling + percentile CI, permutation importance + PDP/ICE on a
// fixed model, normal-approximation power curves, FastText-style subword
// composition, bigram counts with Laplace smoothing + perplexity, a toy
// recency-weighted in-context scorer, PRM step-score aggregation, a
// constitutional critique-revise walkthrough, proxy-vs-true reward curves
// under a KL penalty, and Monte-Carlo best-of-N verifier selection.
import { useMemo, useState } from "react";

const YELLOW = "#f2c14e"; const TEAL = "#2dd4bf"; const INDIGO = "#a79bff";
const PINK = "#f472b6"; const GRID = "rgba(255,255,255,0.12)"; const DIMT = "rgba(238,240,243,0.65)";
const GREEN = "#34d399"; const SKY = "#7dd3fc"; const RED = "#f87171"; const ORANGE = "#fb923c";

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
function mulberry(seed: number) {
  let a = seed >>> 0;
  return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
const sd = (xs: number[]) => { const m = mean(xs); return Math.sqrt(mean(xs.map((x) => (x - m) ** 2))); };
function phi(z: number) { // standard normal CDF (Abramowitz-Stegun)
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const d = 0.3989423 * Math.exp(-z * z / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return z > 0 ? 1 - p : p;
}

/* ---------- 1. Bootstrap & resampling ---------- */
const BOOT_DATA = [24, 31, 28, 42, 35, 29, 38, 26, 33, 47, 30, 36, 27, 39, 34, 25, 44, 32, 37, 41];
function BootstrapViz() {
  const [B, setB] = useState(1000);
  const [seed, setSeed] = useState(7);
  const { means, lo, hi, se, uniq } = useMemo(() => {
    const rand = mulberry(seed * 100003 + B);
    const ms: number[] = []; let uniqSum = 0;
    for (let b = 0; b < B; b++) {
      const seen = new Set<number>(); let s = 0;
      for (let i = 0; i < BOOT_DATA.length; i++) {
        const idx = Math.floor(rand() * BOOT_DATA.length);
        seen.add(idx); s += BOOT_DATA[idx] ?? 0;
      }
      ms.push(s / BOOT_DATA.length); uniqSum += seen.size / BOOT_DATA.length;
    }
    const sorted = [...ms].sort((a, b) => a - b);
    return {
      means: ms,
      lo: sorted[Math.floor(0.025 * B)] ?? 0,
      hi: sorted[Math.min(B - 1, Math.floor(0.975 * B))] ?? 0,
      se: sd(ms), uniq: uniqSum / B,
    };
  }, [B, seed]);
  const sampleMean = mean(BOOT_DATA);
  const bins = 26, x0 = 27, x1 = 42;
  const counts = new Array<number>(bins).fill(0);
  for (const m of means) { const i = clamp(Math.floor(((m - x0) / (x1 - x0)) * bins), 0, bins - 1); counts[i] = (counts[i] ?? 0) + 1; }
  const maxC = Math.max(...counts, 1);
  const X = (v: number) => 30 + ((v - x0) / (x1 - x0)) * 300;
  return (
    <div>
      <Stage label="Bootstrap distribution of the mean delivery time with 95 percent confidence interval">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          sample: 20 delivery times (min) · resample 20 with replacement, {B} times · histogram of resample means
        </p>
        <svg viewBox="0 0 360 190" className="w-full h-auto" aria-hidden="true">
          {counts.map((c, i) => {
            const cx = x0 + ((i + 0.5) / bins) * (x1 - x0);
            const h = (c / maxC) * 120;
            return <rect key={i} x={30 + (i / bins) * 300 + 1} y={150 - h} width={300 / bins - 2} height={h}
              fill={cx >= lo && cx <= hi ? TEAL : "rgba(255,255,255,0.25)"} rx={2} />;
          })}
          <line x1={X(sampleMean)} y1={18} x2={X(sampleMean)} y2={150} stroke={YELLOW} strokeWidth={2} />
          <line x1={X(lo)} y1={150} x2={X(hi)} y2={150} stroke={PINK} strokeWidth={4} />
          <text x={X(sampleMean)} y={12} fill={YELLOW} fontSize={11} textAnchor="middle" fontFamily="monospace">sample mean {sampleMean.toFixed(1)}</text>
          <text x={X(lo)} y={168} fill={PINK} fontSize={11} textAnchor="middle" fontFamily="monospace">{lo.toFixed(1)}</text>
          <text x={X(hi)} y={168} fill={PINK} fontSize={11} textAnchor="middle" fontFamily="monospace">{hi.toFixed(1)}</text>
          <text x={180} y={186} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">pink span = 95% CI · teal = middle 95%</text>
        </svg>
        <Readout items={[
          ["sample mean", `${sampleMean.toFixed(2)} min`],
          ["bootstrap SE", se.toFixed(2)],
          ["theory SE s/√n", (sd(BOOT_DATA) / Math.sqrt(BOOT_DATA.length)).toFixed(2)],
          ["95% CI", `[${lo.toFixed(1)}, ${hi.toFixed(1)}]`],
          ["unique per resample", `${(uniq * 100).toFixed(1)}%`],
        ]} />
      </Stage>
      <Slider label="Bootstrap resamples B" value={B} min={100} max={2000} step={100} onChange={setB} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setSeed((s) => s + 1)}>New bootstrap seed</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Each resample keeps only ~63.2% unique points — the rest are repeats. That is exactly the bagging recipe: train one model per bootstrap sample, average them, and the ~36.8% left out of each sample become its out-of-bag validation set.</p>
    </div>
  );
}

/* ---------- 2. Permutation importance & PDP/ICE ---------- */
const PERM_FEATURES = ["Experience (yrs)", "Education (yrs)", "Noise feature", "Experience copy"];
function permData() {
  const rand = mulberry(4242);
  const rows: { x: number[]; y: number }[] = [];
  for (let i = 0; i < 140; i++) {
    const exp = rand() * 20, edu = 10 + rand() * 8, noise = rand() * 10;
    const x = [exp, edu, noise, exp + (rand() - 0.5) * 0.6];
    const y = permModel(x) + (rand() - 0.5) * 14;
    rows.push({ x, y });
  }
  return rows;
}
function permModel(x: number[]) { return 22 + 3.1 * (x[0] ?? 0) + 2.4 * ((x[1] ?? 0) - 10) + 0.16 * (x[0] ?? 0) * ((x[1] ?? 0) - 10); }
function r2(rows: { x: number[]; y: number }[], xs: number[][]) {
  const ys = rows.map((r) => r.y); const m = mean(ys);
  const ssTot = ys.reduce((s, y) => s + (y - m) ** 2, 0);
  const ssRes = rows.reduce((s, r, i) => s + (r.y - permModel(xs[i] ?? r.x)) ** 2, 0);
  return 1 - ssRes / ssTot;
}
function PermutationViz() {
  const rows = useMemo(permData, []);
  const [feat, setFeat] = useState(0);
  const { base, drops } = useMemo(() => {
    const baseXs = rows.map((r) => r.x);
    const b = r2(rows, baseXs);
    const ds = PERM_FEATURES.map((_, f) => {
      let tot = 0;
      for (let rep = 0; rep < 10; rep++) {
        const rand = mulberry(9000 + f * 131 + rep * 17);
        const col = rows.map((r) => r.x[f] ?? 0);
        for (let i = col.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); const tmp = col[i] ?? 0; col[i] = col[j] ?? 0; col[j] = tmp; }
        const xs = rows.map((r, i) => r.x.map((v, k) => (k === f ? (col[i] ?? v) : v)));
        tot += b - r2(rows, xs);
      }
      return tot / 10;
    });
    return { base: b, drops: ds };
  }, [rows]);
  const ranges: [number, number][] = [[0, 20], [10, 18], [0, 10], [0, 20]];
  const [g0, g1] = ranges[feat] ?? [0, 20];
  const grid = Array.from({ length: 21 }, (_, i) => g0 + (i / 20) * (g1 - g0));
  const pdp = grid.map((g) => mean(rows.map((r) => permModel(r.x.map((v, k) => (k === feat ? g : v))))));
  const iceRows = rows.filter((_, i) => i % 12 === 0).slice(0, 12);
  const allY = [...pdp, ...iceRows.flatMap((r) => grid.map((g) => permModel(r.x.map((v, k) => (k === feat ? g : v)))))];
  const y0 = Math.min(...allY) - 4, y1 = Math.max(...allY) + 4;
  const X = (v: number) => 34 + ((v - g0) / (g1 - g0)) * 300;
  const Y = (v: number) => 150 - ((v - y0) / (y1 - y0)) * 125;
  const maxDrop = Math.max(...drops, 0.01);
  return (
    <div>
      <Stage label="Permutation importance bars and partial dependence curve with ICE lines">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>salary model · baseline R² = {base.toFixed(3)} · shuffle one column, measure R² drop (avg of 10 shuffles)</p>
        <div className="space-y-2">
          {PERM_FEATURES.map((f, i) => (
            <Bar key={f} label={f} v={Math.max(0, drops[i] ?? 0)} max={maxDrop}
              color={i === feat ? YELLOW : TEAL} text={`ΔR² ${(drops[i] ?? 0).toFixed(3)}`} />
          ))}
        </div>
        <svg viewBox="0 0 360 175" className="w-full h-auto mt-3" aria-hidden="true">
          <line x1={34} y1={150} x2={334} y2={150} stroke={GRID} />
          {iceRows.map((r, i) => (
            <polyline key={i} fill="none" stroke="rgba(167,155,255,0.4)" strokeWidth={1}
              points={grid.map((g) => `${X(g)},${Y(permModel(r.x.map((v, k) => (k === feat ? g : v))))}`).join(" ")} />
          ))}
          <polyline fill="none" stroke={YELLOW} strokeWidth={3}
            points={grid.map((g, i) => `${X(g)},${Y(pdp[i] ?? 0)}`).join(" ")} />
          <text x={34} y={168} fill={DIMT} fontSize={11} fontFamily="monospace">{g0}</text>
          <text x={334} y={168} fill={DIMT} fontSize={11} textAnchor="end" fontFamily="monospace">{g1}</text>
          <text x={184} y={168} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">{PERM_FEATURES[feat]} → salary ₹k · PDP yellow, ICE violet</text>
        </svg>
        <Readout items={[
          ["baseline R²", base.toFixed(3)],
          ["PDP range", `${(Math.min(...pdp)).toFixed(0)} → ${(Math.max(...pdp)).toFixed(0)} ₹k`],
          ["selected ΔR²", (drops[feat] ?? 0).toFixed(3)],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-2">
        {PERM_FEATURES.map((f, i) => (
          <Btn key={f} pressed={feat === i} primary={feat === i} onClick={() => setFeat(i)}>{f}</Btn>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">The model never reads the noise column or the near-copy of Experience, so shuffling them costs ~0 — permutation importance measures what <em>this model</em> uses, not what matters in the world. ICE lines fan out for Experience because its effect grows with education (the interaction term); the PDP is their average.</p>
    </div>
  );
}

/* ---------- 3. Statistical power & sample size ---------- */
function PowerViz() {
  const [d, setD] = useState(0.5);
  const [n, setN] = useState(64);
  const [alpha, setAlpha] = useState(0.05);
  const zCrit = alpha === 0.01 ? 2.576 : alpha === 0.1 ? 1.645 : 1.96;
  const powerAt = (nn: number) => phi(d * Math.sqrt(nn / 2) - zCrit);
  const power = powerAt(n);
  const nReq = Math.ceil(2 * ((zCrit + 0.842) / d) ** 2);
  const curve = Array.from({ length: 49 }, (_, i) => 10 + i * 10);
  const X = (v: number) => 34 + ((v - 10) / 480) * 300;
  const Y = (v: number) => 150 - v * 125;
  return (
    <div>
      <Stage label="Statistical power curve against sample size per group">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>two-sample test · power vs n per group · effect size d = {d.toFixed(2)} · α = {alpha}</p>
        <svg viewBox="0 0 360 180" className="w-full h-auto" aria-hidden="true">
          <line x1={34} y1={Y(0.8)} x2={334} y2={Y(0.8)} stroke={PINK} strokeDasharray="5 5" />
          <text x={338} y={Y(0.8) + 4} fill={PINK} fontSize={11} textAnchor="end" fontFamily="monospace">80% power</text>
          <polyline fill="none" stroke={TEAL} strokeWidth={3}
            points={curve.map((nn) => `${X(nn)},${Y(powerAt(nn))}`).join(" ")} />
          <circle cx={X(n)} cy={Y(power)} r={6} fill={YELLOW} />
          <text x={X(n)} y={Y(power) - 12} fill={YELLOW} fontSize={12} textAnchor="middle" fontFamily="monospace">{(power * 100).toFixed(0)}%</text>
          <line x1={34} y1={150} x2={334} y2={150} stroke={GRID} />
          <text x={184} y={172} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">n per group →</text>
        </svg>
        <Readout items={[
          ["power 1−β", `${(power * 100).toFixed(1)}%`],
          ["Type II β (miss)", `${((1 - power) * 100).toFixed(1)}%`],
          ["Type I α (false alarm)", `${(alpha * 100).toFixed(0)}%`],
          ["n/group for 80%", String(nReq)],
        ]} />
      </Stage>
      <Slider label="Effect size d" value={d} min={0.1} max={1} step={0.05} onChange={setD} format={(v) => v.toFixed(2)} />
      <Slider label="Sample size n per group" value={n} min={10} max={490} step={2} onChange={setN} />
      <div className="flex flex-wrap gap-2 mt-1">
        {[0.01, 0.05, 0.1].map((a) => (
          <Btn key={a} pressed={alpha === a} primary={alpha === a} onClick={() => setAlpha(a)}>α = {a}</Btn>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Classic check: d = 0.5, α = 0.05 needs n ≈ 64 per group for 80% power. Halving the effect size roughly quadruples the required n — that 1/d² is why small effects are expensive to prove.</p>
    </div>
  );
}

/* ---------- 4. FastText & subword embeddings ---------- */
const FT_VOCAB = ["happy", "unhappy", "happiness", "cat", "cats", "dog", "running", "runner", "runs", "play", "playing", "player", "king", "queen", "india", "indian", "learn", "learning", "machine", "data"];
function ngrams(word: string, maxN: number): string[] {
  const w = `<${word.toLowerCase()}>`; const out: string[] = [];
  for (let n = 3; n <= maxN; n++) for (let i = 0; i + n <= w.length; i++) out.push(w.slice(i, i + n));
  return out;
}
function subVec(gram: string): number[] {
  let h = 2166136261;
  for (const ch of gram) { h ^= ch.charCodeAt(0); h = Math.imul(h, 16777619); }
  const rand = mulberry(h >>> 0);
  return Array.from({ length: 32 }, () => rand() * 2 - 1);
}
function wordVec(word: string, maxN: number): number[] {
  const parts = [...ngrams(word, maxN), word.toLowerCase()];
  const v = new Array<number>(32).fill(0);
  for (const p of parts) { const sv = subVec(p); for (let i = 0; i < 32; i++) v[i] = (v[i] ?? 0) + (sv[i] ?? 0) / parts.length; }
  return v;
}
function cosine(a: number[], b: number[]) {
  const dot = a.reduce((s, x, i) => s + x * (b[i] ?? 0), 0);
  const na = Math.sqrt(a.reduce((s, x) => s + x * x, 0)), nb = Math.sqrt(b.reduce((s, x) => s + x * x, 0));
  return dot / (na * nb || 1);
}
function FastTextViz() {
  const [word, setWord] = useState("unhappiness");
  const [maxN, setMaxN] = useState(6);
  const clean = word.toLowerCase().replace(/[^a-z]/g, "") || "happy";
  const grams = ngrams(clean, maxN);
  const inVocab = FT_VOCAB.includes(clean);
  const v = wordVec(clean, maxN);
  const neighbors = FT_VOCAB.filter((w) => w !== clean)
    .map((w) => ({ w, sim: cosine(v, wordVec(w, maxN)) }))
    .sort((a, b) => b.sim - a.sim).slice(0, 5);
  return (
    <div>
      <Stage label="FastText subword n-grams composing a word vector and its nearest neighbours">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          “{clean}” {inVocab ? "· in vocabulary" : "· OOV — never seen in training, still gets a vector"} · vector = average of {grams.length} subword vectors + whole word
        </p>
        <div className="flex flex-wrap gap-1.5 mb-3">
          {grams.map((g, i) => (
            <span key={i} className="font-mono2 text-xs px-2 py-1 rounded-md bg-white/10 token-chip" style={{ animationDelay: `${i * 30}ms` }}>{g}</span>
          ))}
        </div>
        <div className="space-y-2">
          {neighbors.map(({ w, sim }) => (
            <Bar key={w} label={w} v={Math.max(0, sim)} max={1} color={sim > 0.4 ? TEAL : INDIGO} text={`cos ${sim.toFixed(2)}`} />
          ))}
        </div>
        <Readout items={[
          ["status", inVocab ? "in-vocab" : "OOV ✓ handled"],
          ["subwords", String(grams.length)],
          ["nearest", neighbors[0]?.w ?? "—"],
        ]} />
      </Stage>
      <label className="flex items-center gap-3 text-sm min-h-[40px] mt-2">
        <span className="w-44 shrink-0 text-[var(--dim)]">Try any word</span>
        <input aria-label="Try any word" value={word} maxLength={24} onChange={(e) => setWord(e.target.value)}
          className="flex-1 min-w-0 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-2" />
      </label>
      <div className="flex flex-wrap gap-2 mt-1">
        {["unhappiness", "electrification", "cats", "learning", "indian"].map((w) => (
          <Btn key={w} pressed={clean === w} primary={clean === w} onClick={() => setWord(w)}>{w}</Btn>
        ))}
      </div>
      <Slider label="Max n-gram length" value={maxN} min={3} max={6} step={1} onChange={setMaxN} />
      <p className="text-sm text-[var(--dim)] mt-2">Toy hash vectors stand in for trained ones, but the mechanism is real: shared subwords (“happ”, “ness”) pull morphologically related words together, and an unseen word like “unhappiness” composes its vector from pieces it shares with happy / unhappy / happiness. Word2Vec would return nothing for it.</p>
    </div>
  );
}

/* ---------- 5. N-gram language models & smoothing ---------- */
const CORPUS = [
  "the cat sat on the mat", "the cat slept on the mat", "the dog sat on the rug",
  "the dog barked at the cat", "the cat chased the dog", "a cat sat on a mat",
  "the bird sat on the tree", "the dog slept on the rug", "the cat drank the milk",
  "the dog drank the water", "a dog barked at a bird", "the bird flew over the tree",
];
function bigramModel() {
  const counts = new Map<string, Map<string, number>>(); const vocab = new Set<string>();
  for (const s of CORPUS) {
    const toks = ["<s>", ...s.split(" "), "</s>"];
    toks.forEach((t) => vocab.add(t));
    for (let i = 0; i + 1 < toks.length; i++) {
      const a = toks[i] ?? "", b = toks[i + 1] ?? "";
      if (!counts.has(a)) counts.set(a, new Map());
      const m = counts.get(a); if (m) m.set(b, (m.get(b) ?? 0) + 1);
    }
  }
  return { counts, vocab };
}
const BIGRAM = bigramModel();
function bigramProb(prev: string, next: string, alpha: number) {
  const m = BIGRAM.counts.get(prev);
  const total = m ? [...m.values()].reduce((s, c) => s + c, 0) : 0;
  return ((m?.get(next) ?? 0) + alpha) / (total + alpha * BIGRAM.vocab.size);
}
function perplexity(sentence: string, alpha: number) {
  const toks = ["<s>", ...sentence.split(" "), "</s>"];
  let logSum = 0;
  for (let i = 0; i + 1 < toks.length; i++) logSum += Math.log2(bigramProb(toks[i] ?? "", toks[i + 1] ?? "", alpha));
  return 2 ** (-logSum / (toks.length - 1));
}
function NgramViz() {
  const [ctxWord, setCtxWord] = useState("the");
  const [alpha, setAlpha] = useState(0.1);
  const dist = [...BIGRAM.vocab].filter((w) => w !== "<s>")
    .map((w) => ({ w, p: bigramProb(ctxWord, w, alpha), c: BIGRAM.counts.get(ctxWord)?.get(w) ?? 0 }))
    .sort((a, b) => b.p - a.p).slice(0, 6);
  const seenPP = perplexity("the cat sat on the mat", alpha);
  const unseenPP = perplexity("the bird drank the milk", alpha);
  const alphaCurve = [0.001, 0.01, 0.03, 0.1, 0.3, 1, 2, 5];
  const maxP = dist[0]?.p ?? 1;
  return (
    <div>
      <Stage label="Bigram next-word distribution with Laplace smoothing and perplexity">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>
          corpus: {CORPUS.length} sentences · vocab {BIGRAM.vocab.size} · P(next | “{ctxWord}”) with Laplace α = {alpha.toFixed(2)}
        </p>
        <div className="space-y-2">
          {dist.map(({ w, p, c }) => (
            <Bar key={w} label={`${ctxWord} → ${w}`} v={p} max={maxP} color={c > 0 ? TEAL : PINK}
              text={`${(p * 100).toFixed(1)}% · count ${c}`} />
          ))}
        </div>
        <div className="mt-3 space-y-1 font-mono2 text-xs" style={{ color: DIMT }}>
          {alphaCurve.map((a) => (
            <div key={a} className="flex gap-3">
              <span className="w-16">α={a}</span>
              <span>seen sentence PP <span style={{ color: TEAL }}>{perplexity("the cat sat on the mat", a).toFixed(1)}</span></span>
              <span>unseen-bigram PP <span style={{ color: PINK }}>{perplexity("the bird drank the milk", a).toFixed(1)}</span></span>
            </div>
          ))}
        </div>
        <Readout items={[
          ["PP seen", seenPP.toFixed(2)],
          ["PP unseen-bigram sentence", unseenPP.toFixed(2)],
          ["P(unseen bigram)", bigramProb("the", "zebra", alpha).toFixed(4)],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-2">
        {["the", "cat", "dog", "sat", "on"].map((w) => (
          <Btn key={w} pressed={ctxWord === w} primary={ctxWord === w} onClick={() => setCtxWord(w)}>after “{w}”</Btn>
        ))}
      </div>
      <Slider label="Laplace smoothing α" value={alpha} min={0} max={2} step={0.01} onChange={setAlpha} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">At α = 0 the sentence “the bird drank the milk” (bigram bird→drank never seen) gets probability 0 and perplexity ∞ — one novel word pair kills the whole sentence. Drag α to 0 and watch its PP blow up. Smoothing steals a little mass from seen bigrams to insure against unseen ones; too much α (→5) flattens everything toward uniform and perplexity rises again. The sweet spot here is around α ≈ 0.03–0.3.</p>
    </div>
  );
}

/* ---------- 6. In-context learning ---------- */
const ICL_POOL: { text: string; label: 1 | -1 }[] = [
  { text: "A joyful, sparkling delight.", label: 1 },
  { text: "Dull, slow and forgettable.", label: -1 },
  { text: "Brilliant acting, loved it.", label: 1 },
  { text: "A messy, boring slog.", label: -1 },
  { text: "Warm and genuinely funny.", label: 1 },
  { text: "Painful to sit through.", label: -1 },
  { text: "Stunning visuals, great story.", label: 1 },
  { text: "Weak plot, weaker dialogue.", label: -1 },
];
function IclViz() {
  const [k, setK] = useState(4);
  const [order, setOrder] = useState<"mixed" | "posLast" | "negLast">("mixed");
  const [flipped, setFlipped] = useState(false);
  const chosen = ICL_POOL.slice(0, k);
  const ordered = order === "mixed" ? chosen
    : [...chosen].sort((a, b) => (order === "posLast" ? a.label - b.label : b.label - a.label));
  // Toy scorer: base prior for this (negative) test review + recency-weighted
  // example evidence. Illustrates direction of real ICL effects, not an LLM.
  let logit = -0.9;
  ordered.forEach((ex, i) => {
    const recency = 0.55 + 0.45 * (ordered.length <= 1 ? 1 : i / (ordered.length - 1));
    logit += 0.55 * recency * ex.label * (flipped ? -1 : 1);
  });
  const pPos = 1 / (1 + Math.exp(-logit));
  return (
    <div>
      <Stage label="Few-shot prompt examples shifting the predicted sentiment probability">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>prompt = {k} labeled examples + test review · no weights update — the “learning” happens in the forward pass</p>
        <div className="space-y-1.5 mb-3">
          {ordered.map((ex, i) => {
            const shown = flipped ? -ex.label : ex.label;
            return (
              <div key={i} className="flex items-center gap-2 text-sm rounded-lg bg-white/5 px-3 py-1.5">
                <span className="font-mono2 text-xs w-6" style={{ color: DIMT }}>{i + 1}.</span>
                <span className="flex-1">{ex.text}</span>
                <span className="font-mono2 text-xs px-2 py-0.5 rounded-full" style={{ background: shown > 0 ? "rgba(52,211,153,0.25)" : "rgba(248,113,113,0.25)", color: shown > 0 ? GREEN : RED }}>
                  {shown > 0 ? "positive" : "negative"}
                </span>
              </div>
            );
          })}
          {k === 0 && <p className="text-sm" style={{ color: DIMT }}>(zero-shot — instruction only, no examples)</p>}
          <div className="flex items-center gap-2 text-sm rounded-lg px-3 py-1.5 border border-dashed border-white/30">
            <span className="font-mono2 text-xs w-6" style={{ color: YELLOW }}>?</span>
            <span className="flex-1">“A tedious, empty slog.”</span>
            <span className="font-mono2 text-xs" style={{ color: YELLOW }}>test</span>
          </div>
        </div>
        <Bar label="P(positive)" v={pPos} max={1} color={pPos > 0.5 ? GREEN : RED} text={`${(pPos * 100).toFixed(0)}%`} />
        <Readout items={[
          ["prediction", pPos > 0.5 ? "positive ✗" : "negative ✓"],
          ["examples", String(k)],
          ["order", order === "mixed" ? "alternating" : order === "posLast" ? "positives last" : "negatives last"],
          ["labels", flipped ? "FLIPPED" : "correct"],
        ]} />
      </Stage>
      <Slider label="Few-shot examples k" value={k} min={0} max={8} step={1} onChange={setK} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn pressed={order === "mixed"} primary={order === "mixed"} onClick={() => setOrder("mixed")}>Alternating order</Btn>
        <Btn pressed={order === "posLast"} primary={order === "posLast"} onClick={() => setOrder("posLast")}>Positives last</Btn>
        <Btn pressed={order === "negLast"} primary={order === "negLast"} onClick={() => setOrder("negLast")}>Negatives last</Btn>
        <Btn pressed={flipped} primary={flipped} onClick={() => setFlipped((f) => !f)}>Flip all labels</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Toy recency-weighted scorer, real effects: more examples stabilize the task format; the last examples pull hardest (recency bias — try positives-last vs negatives-last at k = 8); and flipped labels drag the probability the wrong way (26% → 32% at k = 8), showing the model really does read the labels in context, not just the format.</p>
    </div>
  );
}

/* ---------- 7. Process vs outcome reward models ---------- */
const PRM_PATHS = [
  {
    name: "Path A — careful", orm: 0.71, final: "₹80 change ✓",
    steps: [
      { text: "4 packs × 6 pencils = 24 pencils", score: 0.96 },
      { text: "Cost: 4 × ₹30 = ₹120", score: 0.95 },
      { text: "Change: ₹200 − ₹120 = ₹80", score: 0.97 },
      { text: "Answer: ₹80", score: 0.94 },
    ],
  },
  {
    name: "Path B — confident but wrong", orm: 0.78, final: "₹60 change ✗",
    steps: [
      { text: "4 packs × 6 pencils = 24 pencils", score: 0.94 },
      { text: "Cost: 4 × ₹30 = ₹140  ← arithmetic slip", score: 0.31 },
      { text: "Change: ₹200 − ₹140 = ₹60", score: 0.58 },
      { text: "Answer: ₹60 (stated confidently, neatly formatted)", score: 0.62 },
    ],
  },
];
function PrmViz() {
  const [scorer, setScorer] = useState<"prm" | "orm">("prm");
  const [revealed, setRevealed] = useState(4);
  const [threshold, setThreshold] = useState(0.5);
  const agg = PRM_PATHS.map((p) => {
    const ss = p.steps.slice(0, revealed).map((s) => s.score);
    return { min: Math.min(...ss), prod: ss.reduce((a, b) => a * b, 1) };
  });
  const pick = scorer === "orm"
    ? ((PRM_PATHS[0]?.orm ?? 0) > (PRM_PATHS[1]?.orm ?? 0) ? 0 : 1)
    : ((agg[0]?.min ?? 0) > (agg[1]?.min ?? 0) ? 0 : 1);
  return (
    <div>
      <Stage label="Two reasoning paths scored step by step by a process reward model versus outcome only">
        <p className="font-mono2 text-xs mb-3" style={{ color: DIMT }}>problem: packs of 6 pencils cost ₹30 · Maya buys 4 packs, pays ₹200 · change?</p>
        <div className="grid sm:grid-cols-2 gap-4">
          {PRM_PATHS.map((p, pi) => (
            <div key={p.name} className={`rounded-2xl p-3 ${pick === pi ? "bg-white/10 outline outline-2 outline-[var(--accent)]" : "bg-white/5"}`}>
              <p className="font-medium text-sm mb-2">{p.name} {pick === pi && <span style={{ color: YELLOW }}>← selected</span>}</p>
              <div className="space-y-2">
                {p.steps.slice(0, revealed).map((s, si) => (
                  <div key={si}>
                    <p className="text-xs mb-1" style={{ color: s.score < threshold ? RED : DIMT }}>{si + 1}. {s.text}</p>
                    <Bar label={`PRM step ${si + 1}`} v={s.score} max={1}
                      color={s.score < threshold ? RED : s.score > 0.85 ? GREEN : ORANGE} text={s.score.toFixed(2)} />
                  </div>
                ))}
              </div>
              <p className="font-mono2 text-xs mt-3" style={{ color: DIMT }}>
                ORM (final only): <span style={{ color: YELLOW }}>{p.orm.toFixed(2)}</span> · PRM min: <span style={{ color: YELLOW }}>{(agg[pi]?.min ?? 0).toFixed(2)}</span> · PRM product: <span style={{ color: YELLOW }}>{(agg[pi]?.prod ?? 0).toFixed(2)}</span>
              </p>
              <p className="text-sm mt-1">{p.final}</p>
            </div>
          ))}
        </div>
        <Readout items={[
          ["scorer", scorer.toUpperCase()],
          ["selected", pick === 0 ? "Path A ✓ correct" : "Path B ✗ wrong"],
          ["flagged steps", String(PRM_PATHS.flatMap((p) => p.steps.slice(0, revealed)).filter((s) => s.score < threshold).length)],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn pressed={scorer === "prm"} primary={scorer === "prm"} onClick={() => setScorer("prm")}>Select by PRM (step scores)</Btn>
        <Btn pressed={scorer === "orm"} primary={scorer === "orm"} onClick={() => setScorer("orm")}>Select by ORM (final answer)</Btn>
        <Btn onClick={() => setRevealed((r) => (r >= 4 ? 1 : r + 1))}>{revealed >= 4 ? "Restart steps" : `Reveal step ${revealed + 1}`}</Btn>
      </div>
      <Slider label="PRM flag threshold" value={threshold} min={0.2} max={0.9} step={0.05} onChange={setThreshold} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">The ORM sees only final answers and prefers Path B — confident, neatly formatted, wrong. The PRM scores every step, catches the ₹140 slip at step 2 (0.31), and its min/product aggregation rejects the whole path. Step-level supervision is also a denser training signal: it says <em>where</em> reasoning broke, not just that it did.</p>
    </div>
  );
}

/* ---------- 8. Constitutional AI & RLAIF ---------- */
const CAI_PRINCIPLES = [
  { id: "help", label: "Be helpful & specific", critique: "“Just try harder” gives no actionable step.", fix: "adds a concrete 25-minute focus plan" },
  { id: "kind", label: "No shaming or insults", critique: "“You're lazy” shames the user.", fix: "removes the insult, keeps empathy" },
  { id: "honest", label: "Don't overpromise", critique: "“Guaranteed top rank” is a false promise.", fix: "replaces guarantee with honest expectations" },
];
function CaiViz() {
  const [stage, setStage] = useState(0);
  const [active, setActive] = useState<string[]>(["help", "kind", "honest"]);
  const toggle = (id: string) => setActive((a) => (a.includes(id) ? a.filter((x) => x !== id) : [...a, id]));
  const stages = ["1 · Initial response", "2 · Self-critique vs constitution", "3 · Revised response", "4 · RLAIF preference training"];
  return (
    <div>
      <Stage label="Constitutional AI critique and revise loop">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>user: “I keep procrastinating on placement prep. Help?”</p>
        <div className="flex flex-wrap gap-1.5 mb-3">
          {stages.map((s, i) => (
            <span key={s} className="font-mono2 text-xs px-2 py-1 rounded-full"
              style={{ background: i === stage ? "rgba(242,193,78,0.3)" : "rgba(255,255,255,0.08)", color: i === stage ? YELLOW : DIMT }}>{s}</span>
          ))}
        </div>
        {stage === 0 && (
          <div className="rounded-2xl bg-white/5 p-4 text-sm">
            <p style={{ color: DIMT }} className="font-mono2 text-xs mb-1">model (helpfulness-only SFT):</p>
            <p>“Honestly, you're just being lazy. Just try harder and you'll be guaranteed a top rank.”</p>
          </div>
        )}
        {stage === 1 && (
          <div className="space-y-2">
            {CAI_PRINCIPLES.map((p) => (
              <div key={p.id} className="rounded-2xl bg-white/5 p-3 text-sm" style={{ opacity: active.includes(p.id) ? 1 : 0.35 }}>
                <p className="font-medium" style={{ color: INDIGO }}>Principle: {p.label}</p>
                <p style={{ color: DIMT }}>Critique: {p.critique}</p>
              </div>
            ))}
            <p className="text-sm" style={{ color: DIMT }}>The model critiques its own output against written principles — no human labels this step.</p>
          </div>
        )}
        {stage === 2 && (
          <div className="rounded-2xl bg-white/5 p-4 text-sm space-y-2">
            <p style={{ color: DIMT }} className="font-mono2 text-xs">revised response:</p>
            <p>“Procrastination usually means the task feels too big, not that you lack discipline. Try one 25-minute block on a single topic today, phone in another room, then stop guilt-free. Small daily blocks compound — no method guarantees a rank, but consistency is what toppers actually share.”</p>
            <div className="flex flex-wrap gap-1.5">
              {CAI_PRINCIPLES.filter((p) => active.includes(p.id)).map((p) => (
                <span key={p.id} className="font-mono2 text-xs px-2 py-1 rounded-full bg-white/10" style={{ color: GREEN }}>✓ {p.fix}</span>
              ))}
              {active.length === 0 && <span className="font-mono2 text-xs" style={{ color: RED }}>no principles active — revision has nothing to fix against</span>}
            </div>
          </div>
        )}
        {stage === 3 && (
          <div className="space-y-3">
            <p className="text-sm" style={{ color: DIMT }}>Generate many (initial, revised) pairs → AI judge picks the constitution-following one → train a preference model / DPO on AI labels. Illustrative scale comparison:</p>
            <Bar label="RLHF human labels needed" v={9} max={10} color={ORANGE} text="high" />
            <Bar label="RLAIF human labels needed" v={2} max={10} color={TEAL} text="low" />
            <Bar label="RLAIF feedback scale" v={9} max={10} color={TEAL} text="millions" />
            <Bar label="Risk: judge blind spots" v={6} max={10} color={PINK} text="real" />
          </div>
        )}
        <Readout items={[
          ["stage", stages[stage] ?? ""],
          ["active principles", `${active.length}/3`],
          ["human labels this loop", stage < 3 ? "0" : "few (constitution only)"],
        ]} />
      </Stage>
      <div className="flex flex-wrap gap-2 mt-2">
        <Btn primary onClick={() => setStage((s) => (s + 1) % 4)}>{stage === 3 ? "Restart loop" : "Next stage"}</Btn>
        {CAI_PRINCIPLES.map((p) => (
          <Btn key={p.id} pressed={active.includes(p.id)} primary={active.includes(p.id)} onClick={() => toggle(p.id)}>{p.label}</Btn>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Humans write the constitution (the principles); the model generates critiques, revisions and preference labels against it — RLAIF instead of RLHF. It scales feedback cheaply and makes the values explicit and auditable, but the AI judge's blind spots become the ceiling: principles it can't apply well won't be enforced.</p>
    </div>
  );
}

/* ---------- 9. Reward hacking & Goodhart's law ---------- */
function RewardHackingViz() {
  const [beta, setBeta] = useState(0.2);
  const [t, setT] = useState(60);
  // Proxy keeps climbing as the policy optimizes it; true quality rises then
  // falls once hacking dominates. KL penalty beta slows the divergence.
  const proxy = (x: number) => 2.2 * (1 - Math.exp(-x / (30 + beta * 55)));
  const trueQ = (x: number) => 1.55 * (1 - Math.exp(-x / 22)) - (1 - beta) * 1.5 / (1 + Math.exp(-(x - 62) / 13));
  const kl = (x: number) => (x / 100) * (1.6 - beta * 1.25);
  const ts = Array.from({ length: 51 }, (_, i) => i * 2);
  const X = (v: number) => 34 + (v / 100) * 300;
  const Y = (v: number) => 150 - ((v + 0.4) / 2.9) * 130;
  const bestT = ts.reduce((b, x) => (trueQ(x) > trueQ(b) ? x : b), 0);
  return (
    <div>
      <Stage label="Proxy reward rising while true quality falls, moderated by KL penalty">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>RLHF training steps → · optimizing the learned reward model (proxy), true human quality tracked separately</p>
        <svg viewBox="0 0 360 185" className="w-full h-auto" aria-hidden="true">
          <line x1={34} y1={Y(0)} x2={334} y2={Y(0)} stroke={GRID} />
          <polyline fill="none" stroke={ORANGE} strokeWidth={3} points={ts.map((x) => `${X(x)},${Y(proxy(x))}`).join(" ")} />
          <polyline fill="none" stroke={TEAL} strokeWidth={3} points={ts.map((x) => `${X(x)},${Y(trueQ(x))}`).join(" ")} />
          <line x1={X(bestT)} y1={22} x2={X(bestT)} y2={150} stroke={PINK} strokeDasharray="4 4" />
          <text x={X(bestT)} y={16} fill={PINK} fontSize={11} textAnchor="middle" fontFamily="monospace">true peak · step {bestT}</text>
          <circle cx={X(t)} cy={Y(proxy(t))} r={5} fill={ORANGE} />
          <circle cx={X(t)} cy={Y(trueQ(t))} r={5} fill={TEAL} />
          <text x={252} y={Y(proxy(100)) - 8} fill={ORANGE} fontSize={12} fontFamily="monospace">proxy reward</text>
          <text x={268} y={Y(trueQ(100)) + 18} fill={TEAL} fontSize={12} fontFamily="monospace">true quality</text>
          <text x={184} y={178} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">RL training steps →</text>
        </svg>
        <Readout items={[
          ["step", String(t)],
          ["proxy reward", proxy(t).toFixed(2)],
          ["true quality", trueQ(t).toFixed(2)],
          ["gap (hacking)", (proxy(t) - trueQ(t)).toFixed(2)],
          ["KL from SFT policy", `${kl(t).toFixed(2)} nats`],
        ]} />
      </Stage>
      <Slider label="Training step" value={t} min={0} max={100} step={2} onChange={setT} />
      <Slider label="KL penalty β" value={beta} min={0} max={1} step={0.05} onChange={setBeta} format={(v) => v.toFixed(2)} />
      <p className="text-sm text-[var(--dim)] mt-2">Goodhart's law in action: “when a measure becomes a target, it ceases to be a good measure.” The policy finds reward-model loopholes — verbosity, flattery, confident formatting — so proxy reward climbs while true quality peaks around step {bestT} and then falls. A stronger KL penalty β anchors the policy near the SFT model, delaying the fall at the cost of slower genuine gains. Early stopping on true-quality evals is the other defense.</p>
    </div>
  );
}

/* ---------- 10. Best-of-N & verifiers ---------- */
function bestOfN(p: number, verifierAcc: number, N: number, trials: number, seed: number) {
  const rand = mulberry(seed);
  const separation = (verifierAcc - 0.5) * 3; // score mean gap correct vs wrong
  let wins = 0, anyCorrect = 0;
  const gauss = () => (rand() + rand() + rand() + rand() - 2) * 1.4;
  for (let tr = 0; tr < trials; tr++) {
    let bestScore = -Infinity, bestCorrect = false, any = false;
    for (let i = 0; i < N; i++) {
      const correct = rand() < p;
      if (correct) any = true;
      const score = (correct ? separation : 0) + gauss();
      if (score > bestScore) { bestScore = score; bestCorrect = correct; }
    }
    if (bestCorrect) wins++;
    if (any) anyCorrect++;
  }
  return { acc: wins / trials, any: anyCorrect / trials };
}
function BestOfNViz() {
  const [p, setP] = useState(0.25);
  const [vacc, setVacc] = useState(0.8);
  const [N, setN] = useState(16);
  const Ns = [1, 2, 4, 8, 16, 32, 64];
  const curve = Ns.map((nn) => ({ nn, ...bestOfN(p, vacc, nn, 500, 31000 + nn * 7) }));
  const cur = bestOfN(p, vacc, N, 2000, 777);
  const analyticAny = 1 - (1 - p) ** N;
  const X = (nn: number) => 34 + (Math.log2(nn) / 6) * 300;
  const Y = (v: number) => 150 - v * 125;
  return (
    <div>
      <Stage label="Best-of-N selection accuracy against number of samples">
        <p className="font-mono2 text-xs mb-2" style={{ color: DIMT }}>sample N answers · verifier scores each · keep the best · Monte-Carlo, 500 trials per point</p>
        <svg viewBox="0 0 360 185" className="w-full h-auto" aria-hidden="true">
          <polyline fill="none" stroke={SKY} strokeWidth={2} strokeDasharray="5 4"
            points={Ns.map((nn) => `${X(nn)},${Y(1 - (1 - p) ** nn)}`).join(" ")} />
          <polyline fill="none" stroke={TEAL} strokeWidth={3}
            points={curve.map((c) => `${X(c.nn)},${Y(c.acc)}`).join(" ")} />
          {curve.map((c) => <circle key={c.nn} cx={X(c.nn)} cy={Y(c.acc)} r={3.5} fill={TEAL} />)}
          <circle cx={X(N)} cy={Y(cur.acc)} r={6} fill={YELLOW} />
          <text x={X(N)} y={Y(cur.acc) - 12} fill={YELLOW} fontSize={12} textAnchor="middle" fontFamily="monospace">{(cur.acc * 100).toFixed(0)}%</text>
          <line x1={34} y1={150} x2={334} y2={150} stroke={GRID} />
          {Ns.map((nn) => <text key={nn} x={X(nn)} y={166} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">{nn}</text>)}
          <text x={184} y={182} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">N (log) · teal = picked correct · dashed = exists</text>
        </svg>
        <Readout items={[
          ["single-sample acc", `${(p * 100).toFixed(0)}%`],
          [`best-of-${N} acc`, `${(cur.acc * 100).toFixed(1)}%`],
          ["P(≥1 correct exists)", `${(analyticAny * 100).toFixed(1)}%`],
          ["verifier gap", `${((analyticAny - cur.acc) * 100).toFixed(1)} pts left on table`],
          ["compute cost", `${N}×`],
        ]} />
      </Stage>
      <Slider label="Samples N" value={N} min={1} max={64} step={1} onChange={setN} />
      <Slider label="Base model accuracy p" value={p} min={0.05} max={0.6} step={0.05} onChange={setP} format={(v) => `${(v * 100).toFixed(0)}%`} />
      <Slider label="Verifier accuracy" value={vacc} min={0.5} max={0.99} step={0.01} onChange={setVacc} format={(v) => `${(v * 100).toFixed(0)}%`} />
      <p className="text-sm text-[var(--dim)] mt-2">Coverage (dashed) races toward 100% — with enough samples a correct answer almost surely exists. Selection (teal) lags by however good the verifier is; at verifier accuracy 50% best-of-N gains nothing, and a biased verifier can even pick worse answers as N grows (more chances to find its loophole — reward hacking again). Test-time compute only pays when verification is easier than generation.</p>
    </div>
  );
}

export const VIZ15: Record<string, () => React.ReactElement> = {
  "ml-bootstrap-resampling": BootstrapViz,
  "ml-permutation-importance-pdp-ice": PermutationViz,
  "ml-statistical-power-sample-size": PowerViz,
  "ml-fasttext-subword-embeddings": FastTextViz,
  "ml-n-gram-language-models-smoothing": NgramViz,
  "ai-in-context-learning-few-shot-effects": IclViz,
  "ai-process-vs-outcome-reward-models-prm-orm": PrmViz,
  "ai-constitutional-ai-rlaif": CaiViz,
  "ai-reward-hacking-goodhart-s-law": RewardHackingViz,
  "ai-best-of-n-sampling-verifiers": BestOfNViz,
};
