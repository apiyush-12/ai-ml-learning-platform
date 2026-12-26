"use client";

// Batch 24 interactive visualizations. Real computation throughout:
// REINFORCE softmax-policy training + Monte-Carlo gradient variance, A2C on a
// chain MDP, DQN with linear function approximation (replay/target toggles),
// cliff-walking SARSA vs Q-learning, bandit exploration strategies, Reflexion
// retry success over seeded tasks, agent-memory recall/token model, debate
// majority-vote accuracy with correlation, Toolformer threshold precision/
// recall from score distributions, pass@k vs cost.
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
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const mean = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
const variance = (a: number[]) => { const m = mean(a); return mean(a.map((v) => (v - m) ** 2)); };
function linePath(pts: [number, number][]) {
  return pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
}
function mulberry(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function softmax(t: number[]): number[] {
  const m = Math.max(...t);
  const e = t.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
function phiNorm(z: number): number {
  return 0.5 * (1 + Math.tanh(z * Math.sqrt(2 / Math.PI) * (1 + 0.044715 * z * z)));
}

/* ---------------- 1. REINFORCE policy gradient ---------------- */
const RF_MEANS = [0.2, 0.6, 1.0];
function reinforceTrain(useBaseline: boolean, lr: number, episodes = 600) {
  const rnd = mulberry(42);
  let theta = [0, 0, 0];
  let baseline = 0;
  const rewards: number[] = [];
  for (let i = 0; i < episodes; i++) {
    const pi = softmax(theta);
    const u = rnd();
    let a = 2; let c = 0;
    for (let j = 0; j < 3; j++) { c += pi[j] ?? 0; if (u < c) { a = j; break; } }
    const noise = (rnd() + rnd() + rnd() - 1.5) * 1.2;
    const g = (RF_MEANS[a] ?? 0) + noise;
    const coef = g - (useBaseline ? baseline : 0);
    theta = theta.map((v, j) => v + lr * coef * ((j === a ? 1 : 0) - (pi[j] ?? 0)));
    baseline += (g - baseline) / (i + 1);
    rewards.push(g);
  }
  const blocks: number[] = [];
  for (let i = 0; i < rewards.length; i += 50) blocks.push(mean(rewards.slice(i, i + 50)));
  return { pi: softmax(theta), blocks, avgLast100: mean(rewards.slice(-100)), baseline };
}
// Gradient-estimator variance at the uniform start policy, common MC samples.
function reinforceGradVar(useBaseline: boolean): number {
  const rnd = mulberry(99);
  const grads: number[][] = [];
  for (let i = 0; i < 4000; i++) {
    const a = Math.floor(rnd() * 3);
    const g = (RF_MEANS[a] ?? 0) + (rnd() + rnd() + rnd() - 1.5) * 1.2;
    const coef = g - (useBaseline ? 0.6 : 0);
    grads.push([0, 1, 2].map((j) => coef * ((j === a ? 1 : 0) - 1 / 3)));
  }
  return [0, 1, 2].reduce((s, j) => s + variance(grads.map((g) => g[j] ?? 0)), 0);
}
function ReinforceViz() {
  const [baseline, setBaseline] = useState(true);
  const [lr, setLr] = useState(0.1);
  const r = useMemo(() => reinforceTrain(baseline, lr), [baseline, lr]);
  const gvar = useMemo(() => reinforceGradVar(baseline), [baseline]);
  const W = 520, H = 230, px = (t: number) => 40 + (t / 11) * (W - 70), py = (v: number) => H - 34 - (v / 1.2) * (H - 64);
  return (
    <div>
      <Stage label={`REINFORCE on a 3-arm bandit, baseline ${baseline ? "on" : "off"}, learning rate ${lr.toFixed(2)}, final policy ${(r.pi.map((p) => p.toFixed(2)).join(", "))}, gradient variance ${gvar.toFixed(3)}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[0, 0.5, 1.0].map((v) => (
            <g key={v}><line x1={40} x2={W - 30} y1={py(v)} y2={py(v)} stroke={GRID} /><text x={34} y={py(v) + 4} fill={DIMT} fontSize={11} textAnchor="end">{v.toFixed(1)}</text></g>
          ))}
          <line x1={40} x2={W - 30} y1={py(1.0)} y2={py(1.0)} stroke={GREEN} strokeDasharray="4 4" />
          <text x={W - 34} y={py(1.0) - 6} fill={GREEN} fontSize={11} textAnchor="end">best arm mean 1.0</text>
          <path d={linePath(r.blocks.map((v, t) => [px(t), py(clamp(v, -0.1, 1.15))]))} fill="none" stroke={TEAL} strokeWidth={3} />
          {r.blocks.map((v, t) => <circle key={t} cx={px(t)} cy={py(clamp(v, -0.1, 1.15))} r={3.5} fill={TEAL} />)}
          <text x={40} y={H - 10} fill={DIMT} fontSize={11}>mean reward per 50 episodes (600 total, seeded) · arm means 0.2 / 0.6 / 1.0</text>
        </svg>
        <div className="grid gap-1.5 mt-2">
          {r.pi.map((p, j) => <Bar key={j} label={`π(arm ${j + 1}) mean ${RF_MEANS[j]}`} v={p} max={1} color={[PINK, SKY, GREEN][j] ?? TEAL} text={p.toFixed(3)} />)}
        </div>
        <Readout items={[
          ["baseline", baseline ? "on (running mean)" : "off"],
          ["learning rate", lr.toFixed(2)],
          ["avg reward last 100", r.avgLast100.toFixed(3)],
          ["gradient variance (MC)", gvar.toFixed(3)],
        ]} />
      </Stage>
      <Slider label="Learning rate α" value={lr} min={0.02} max={0.3} step={0.02} onChange={setLr} format={(v) => v.toFixed(2)} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn primary={baseline} pressed={baseline} onClick={() => setBaseline(true)}>Baseline on</Btn>
        <Btn primary={!baseline} pressed={!baseline} onClick={() => setBaseline(false)}>Baseline off</Btn>
        <Btn onClick={() => { setBaseline(true); setLr(0.1); }}>Reset α=0.10, baseline on</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Softmax policy over 3 arms, updated by θ ← θ + α(G−b)∇log π(a). Both settings eventually find arm 3 (π≈0.97–0.98 at α=0.10) — the baseline's gift is variance, not direction: at the uniform start, Monte-Carlo gradient variance (4,000 samples, same draws) is 0.524 without a baseline vs 0.280 with b=0.6, a 47% cut, while the expected gradient is unchanged. Drop α to 0.02 and 600 episodes only reach π(arm 3)≈0.80.</p>
    </div>
  );
}

/* ---------------- 2. Actor-Critic (A2C) ---------------- */
function actorCritic(episodes: number) {
  const rnd = mulberry(7);
  const gamma = 0.95;
  const theta = [0, 0, 0, 0];
  const V = [0, 0, 0, 0];
  const returns: number[] = [];
  const tdErrs: number[] = [];
  for (let ep = 0; ep < episodes; ep++) {
    let s = 0; let ret = 0; let disc = 1;
    for (let step = 0; step < 50; step++) {
      const piR = 1 / (1 + Math.exp(-(theta[s] ?? 0)));
      const right = rnd() < piR;
      const ns = right ? s + 1 : Math.max(0, s - 1);
      let rew = -0.01; let done = false;
      if (ns === 4) { rew = 1; done = true; }
      const target = rew + (done ? 0 : gamma * (V[ns] ?? 0));
      const adv = target - (V[s] ?? 0);
      tdErrs.push(Math.abs(adv));
      V[s] = (V[s] ?? 0) + 0.1 * adv;
      theta[s] = (theta[s] ?? 0) + 0.1 * adv * (right ? 1 - piR : -piR);
      ret += disc * rew; disc *= gamma;
      if (done) break;
      s = ns;
    }
    returns.push(ret);
  }
  const piR = theta.map((t) => 1 / (1 + Math.exp(-t)));
  const advR = V.map((v, s) => ((s === 3 ? 1 : -0.01) + (s === 3 ? 0 : gamma * (V[s + 1] ?? 0))) - v);
  return {
    piR, V, advR,
    avgRet: returns.length ? mean(returns.slice(-50)) : 0,
    meanAbsTD: tdErrs.length ? mean(tdErrs.slice(-200)) : 0,
  };
}
function ActorCriticViz() {
  const [episodes, setEpisodes] = useState(200);
  const r = useMemo(() => actorCritic(episodes), [episodes]);
  return (
    <div>
      <Stage label={`Actor-critic on a 4-state chain after ${episodes} episodes, policy right probabilities ${r.piR.map((p) => p.toFixed(2)).join(", ")}, critic values ${r.V.map((v) => v.toFixed(2)).join(", ")}`}>
        <svg viewBox="0 0 520 150" className="w-full h-auto">
          {[0, 1, 2, 3].map((s) => (
            <g key={s}>
              <circle cx={70 + s * 105} cy={62} r={34} fill="rgba(255,255,255,0.06)" stroke={TEAL} strokeWidth={2} />
              <text x={70 + s * 105} y={58} fill="#eef0f3" fontSize={14} textAnchor="middle" fontFamily="monospace">s{s}</text>
              <text x={70 + s * 105} y={76} fill={DIMT} fontSize={11} textAnchor="middle" fontFamily="monospace">V={(r.V[s] ?? 0).toFixed(2)}</text>
              <text x={70 + s * 105} y={118} fill={SKY} fontSize={12} textAnchor="middle" fontFamily="monospace">π(→)={((r.piR[s] ?? 0) * 100).toFixed(0)}%</text>
              <text x={70 + s * 105} y={136} fill={(r.advR[s] ?? 0) >= 0 ? GREEN : RED} fontSize={12} textAnchor="middle" fontFamily="monospace">A(→)={(r.advR[s] ?? 0) >= 0 ? "+" : ""}{(r.advR[s] ?? 0).toFixed(3)}</text>
              {s < 3 && <text x={122 + s * 105} y={67} fill={DIMT} fontSize={16} textAnchor="middle">→</text>}
            </g>
          ))}
          <text x={70 + 3 * 105 + 58} y={67} fill={DIMT} fontSize={16}>→</text>
          <text x={500} y={58} fill={YELLOW} fontSize={13} textAnchor="end" fontFamily="monospace">goal</text>
          <text x={500} y={76} fill={DIMT} fontSize={11} textAnchor="end" fontFamily="monospace">r=+1</text>
          <text x={40} y={22} fill={DIMT} fontSize={11}>chain MDP · step r=−0.01 · γ=0.95 · actor α=critic α=0.1</text>
        </svg>
        <Readout items={[
          ["episodes", String(episodes)],
          ["avg return (last 50)", episodes ? r.avgRet.toFixed(3) : "—"],
          ["mean |TD error|", episodes ? r.meanAbsTD.toFixed(3) : "—"],
          ["V(s0)", (r.V[0] ?? 0).toFixed(3)],
        ]} />
      </Stage>
      <Slider label="Training episodes" value={episodes} min={0} max={800} step={50} onChange={(v) => setEpisodes(Math.round(v))} format={(v) => `${Math.round(v)} ep`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setEpisodes(0)}>Reset (0 ep)</Btn>
        <Btn primary onClick={() => setEpisodes((e) => Math.min(800, e + 50))}>Train +50 episodes</Btn>
        <Btn onClick={() => setEpisodes(800)}>Train 800 episodes</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">The critic V(s) bootstraps a one-step target r+γV(s′); the advantage A = target − V(s) tells the actor how much better that action was than expected. At 0 episodes π(→)=50% everywhere and A(→) at s3 is +1.000 (the goal is undiscovered value). By 200 episodes π(→) is 72–84%, V(s0)=0.769, mean |TD error| has fallen to 0.032, and advantages shrink toward 0 — the critic now predicts what the actor achieves, so there is little left to learn from.</p>
    </div>
  );
}

/* ---------------- 3. DQN & experience replay ---------------- */
function dqnSim(useReplay: boolean, useTarget: boolean, eps0: number) {
  const N = 8, steps = 600, alpha = 0.05, sync = 20, gamma = 0.95;
  const rnd = mulberry(11);
  const phi = (s: number, a: number) => { const x = s / (N - 1); return [1, x, a, a * x]; };
  let w = [0, 0, 0, 0];
  let wt = [...w];
  const Q = (ww: number[], s: number, a: number) => phi(s, a).reduce((sum, f, i) => sum + f * (ww[i] ?? 0), 0);
  const buffer: [number, number, number, number, boolean][] = [];
  let s = 0; let goals = 0;
  const td: number[] = [];
  const update = (tr: [number, number, number, number, boolean]) => {
    const [st, a, rew, ns, done] = tr;
    const tw = useTarget ? wt : w;
    const target = rew + (done ? 0 : gamma * Math.max(Q(tw, ns, 0), Q(tw, ns, 1)));
    const err = target - Q(w, st, a);
    td.push(Math.abs(err));
    const f = phi(st, a);
    w = w.map((v, i) => v + alpha * err * (f[i] ?? 0));
  };
  for (let t = 0; t < steps; t++) {
    const eps = eps0 * Math.pow(0.995, t);
    const a = rnd() < eps ? (rnd() < 0.5 ? 0 : 1) : (Q(w, s, 1) >= Q(w, s, 0) ? 1 : 0);
    const ns = a === 1 ? s + 1 : Math.max(0, s - 1);
    let rew = 0; let done = false;
    if (ns === N) { rew = 1; done = true; goals++; }
    buffer.push([s, a, rew, ns, done]);
    if (buffer.length > 1000) buffer.shift();
    if (useReplay) {
      for (let k = 0; k < 4; k++) { const tr = buffer[Math.floor(rnd() * buffer.length)]; if (tr) update(tr); }
    } else {
      for (let k = Math.max(0, buffer.length - 4); k < buffer.length; k++) { const tr = buffer[k]; if (tr) update(tr); }
    }
    if (useTarget && t % sync === sync - 1) wt = [...w];
    s = done ? 0 : ns;
  }
  let se = 0;
  const qRight: number[] = []; const qStar: number[] = [];
  for (let i = 0; i < N; i++) {
    const qr = Math.pow(gamma, N - 1 - i);
    const ql = i === 0 ? Math.pow(gamma, N) : Math.pow(gamma, N - i);
    se += (Q(w, i, 1) - qr) ** 2 + (Q(w, i, 0) - ql) ** 2;
    qRight.push(Q(w, i, 1)); qStar.push(qr);
  }
  return { rmse: Math.sqrt(se / (2 * N)), td: mean(td.slice(-200)), goals, qRight, qStar, epsEnd: eps0 * Math.pow(0.995, steps) };
}
function DqnViz() {
  const [replay, setReplay] = useState(true);
  const [target, setTarget] = useState(true);
  const [eps0, setEps0] = useState(0.3);
  const r = useMemo(() => dqnSim(replay, target, eps0), [replay, target, eps0]);
  const W = 520, H = 230, px = (s: number) => 50 + (s / 7) * (W - 90), py = (v: number) => H - 36 - (v / 1.1) * (H - 66);
  return (
    <div>
      <Stage label={`DQN linear approximation on 8-state chain, replay ${replay ? "on" : "off"}, target network ${target ? "on" : "off"}, Q RMSE versus optimal ${r.rmse.toFixed(3)}, goals reached ${r.goals}`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[0, 0.5, 1.0].map((v) => (
            <g key={v}><line x1={50} x2={W - 40} y1={py(v)} y2={py(v)} stroke={GRID} /><text x={44} y={py(v) + 4} fill={DIMT} fontSize={11} textAnchor="end">{v.toFixed(1)}</text></g>
          ))}
          <path d={linePath(r.qStar.map((v, s) => [px(s), py(v)]))} fill="none" stroke={GREEN} strokeWidth={2.5} strokeDasharray="5 4" />
          <path d={linePath(r.qRight.map((v, s) => [px(s), py(clamp(v, -0.05, 1.08))]))} fill="none" stroke={YELLOW} strokeWidth={3} />
          {r.qRight.map((v, s) => <circle key={s} cx={px(s)} cy={py(clamp(v, -0.05, 1.08))} r={3.5} fill={YELLOW} />)}
          <text x={px(0)} y={py(1.02)} fill={GREEN} fontSize={12}>Q*(s, →) optimal</text>
          <text x={px(0)} y={py(0.9)} fill={YELLOW} fontSize={12}>learned Q(s, →)</text>
          <text x={50} y={H - 10} fill={DIMT} fontSize={11}>8-state chain · goal r=+1 after s7 · γ=0.95 · 600 steps · linear Q (shared weights)</text>
        </svg>
        <Readout items={[
          ["replay", replay ? "on" : "off"],
          ["target net", target ? "on (sync 20)" : "off"],
          ["Q RMSE vs Q*", r.rmse.toFixed(3)],
          ["mean |TD error|", r.td.toFixed(3)],
          ["goals", String(r.goals)],
          ["ε end", r.epsEnd.toFixed(3)],
        ]} />
      </Stage>
      <Slider label="Initial ε (decays ×0.995/step)" value={eps0} min={0.05} max={0.6} step={0.05} onChange={setEps0} format={(v) => v.toFixed(2)} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn primary={replay} pressed={replay} onClick={() => setReplay((v) => !v)}>Replay {replay ? "on" : "off"}</Btn>
        <Btn primary={target} pressed={target} onClick={() => setTarget((v) => !v)}>Target network {target ? "on" : "off"}</Btn>
        <Btn onClick={() => { setReplay(true); setTarget(true); setEps0(0.3); }}>Reset both on, ε₀=0.30</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">A linear Q-function (shared weights, like a tiny neural net) learns the chain from 600 ε-greedy steps, 4 updates per step either way. Both tricks on: Q RMSE vs the true Q* is 0.019. Replay off (updates only on the last 4 correlated transitions): 0.037. Target off: 0.023 but with a moving bootstrap target. Drop ε₀ to 0.05 and RMSE balloons to 0.219 — the agent barely explores, so early states never learn the goal exists. ε decays to ≈0.015 by step 600.</p>
    </div>
  );
}

/* ---------------- 4. TD learning & SARSA (cliff walking) ---------------- */
function cliffSim(algo: "sarsa" | "q", alpha: number) {
  const R = 4, C = 12, episodes = 500, eps = 0.1;
  const rnd = mulberry(3);
  const Q: number[][] = Array.from({ length: R * C }, () => [0, 0, 0, 0]);
  const start = 3 * C, goal = 3 * C + 11;
  const stepFn = (s: number, a: number) => {
    let row = Math.floor(s / C), col = s % C;
    if (a === 0) row = Math.max(0, row - 1);
    if (a === 1) col = Math.min(C - 1, col + 1);
    if (a === 2) row = Math.min(R - 1, row + 1);
    if (a === 3) col = Math.max(0, col - 1);
    const ns = row * C + col;
    if (row === 3 && col > 0 && col < 11) return { ns: start, rew: -100, done: false, fell: true };
    return { ns, rew: -1, done: ns === goal, fell: false };
  };
  const choose = (s: number) => (rnd() < eps ? Math.floor(rnd() * 4) : (Q[s] ?? [0]).indexOf(Math.max(...(Q[s] ?? [0]))));
  const returns: number[] = [];
  let falls = 0;
  for (let ep = 0; ep < episodes; ep++) {
    let s = start, a = choose(s), ret = 0;
    for (let t = 0; t < 200; t++) {
      const { ns, rew, done, fell } = stepFn(s, a);
      if (fell) falls++;
      const na = choose(ns);
      const target = rew + (done ? 0 : algo === "sarsa" ? ((Q[ns] ?? [])[na] ?? 0) : Math.max(...(Q[ns] ?? [0])));
      const row = Q[s] ?? [0, 0, 0, 0];
      row[a] = (row[a] ?? 0) + alpha * (target - (row[a] ?? 0));
      ret += rew; s = ns; a = na;
      if (done) break;
    }
    returns.push(ret);
  }
  let s = start;
  const path = [s];
  for (let t = 0; t < 60 && s !== goal; t++) {
    const a = (Q[s] ?? [0]).indexOf(Math.max(...(Q[s] ?? [0])));
    const { ns, fell } = stepFn(s, a);
    if (fell) break;
    s = ns; path.push(s);
  }
  return { avgLast100: mean(returns.slice(-100)), falls, path };
}
function CliffViz() {
  const [algo, setAlgo] = useState<"sarsa" | "q">("sarsa");
  const [alpha, setAlpha] = useState(0.5);
  const r = useMemo(() => cliffSim(algo, alpha), [algo, alpha]);
  const cell = 40;
  const pathSet = new Set(r.path);
  return (
    <div>
      <Stage label={`Cliff walking with ${algo === "sarsa" ? "SARSA" : "Q-learning"}, alpha ${alpha.toFixed(2)}, average return last 100 episodes ${r.avgLast100.toFixed(1)}, cliff falls ${r.falls}, greedy path length ${r.path.length - 1} steps`}>
        <svg viewBox="0 0 520 210" className="w-full h-auto">
          {Array.from({ length: 48 }, (_, i) => {
            const row = Math.floor(i / 12), col = i % 12;
            const isCliff = row === 3 && col > 0 && col < 11;
            const onPath = pathSet.has(i);
            return (
              <g key={i}>
                <rect x={20 + col * cell} y={16 + row * cell} width={cell - 3} height={cell - 3} rx={6}
                  fill={isCliff ? "rgba(248,113,113,0.35)" : onPath ? "rgba(242,193,78,0.85)" : "rgba(255,255,255,0.06)"}
                  stroke={onPath ? YELLOW : GRID} />
                {i === 36 && <text x={20 + col * cell + 18} y={16 + row * cell + 24} fill="#101826" fontSize={12} textAnchor="middle" fontFamily="monospace">S</text>}
                {i === 47 && <text x={20 + col * cell + 18} y={16 + row * cell + 24} fill="#101826" fontSize={12} textAnchor="middle" fontFamily="monospace">G</text>}
                {isCliff && col === 5 && <text x={20 + col * cell + 18} y={16 + row * cell + 24} fill={RED} fontSize={11} textAnchor="middle" fontFamily="monospace">cliff −100</text>}
              </g>
            );
          })}
          <text x={20} y={198} fill={DIMT} fontSize={11}>yellow = greedy path after 500 episodes (ε=0.1 during training) · −1 per step</text>
        </svg>
        <Readout items={[
          ["algorithm", algo === "sarsa" ? "SARSA (on-policy)" : "Q-learning (off-policy)"],
          ["α", alpha.toFixed(2)],
          ["avg return last 100", r.avgLast100.toFixed(1)],
          ["cliff falls (500 ep)", String(r.falls)],
          ["greedy path", `${r.path.length - 1} steps`],
        ]} />
      </Stage>
      <Slider label="Step size α" value={alpha} min={0.1} max={0.9} step={0.1} onChange={setAlpha} format={(v) => v.toFixed(1)} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn primary={algo === "sarsa"} pressed={algo === "sarsa"} onClick={() => setAlgo("sarsa")}>SARSA</Btn>
        <Btn primary={algo === "q"} pressed={algo === "q"} onClick={() => setAlgo("q")}>Q-learning</Btn>
        <Btn onClick={() => { setAlgo("sarsa"); setAlpha(0.5); }}>Reset SARSA, α=0.5</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Same grid, same ε=0.1 exploration, one-line difference in the TD target. SARSA (target uses the action actually taken next) learns the safe top-row route: 17 greedy steps, avg return −22.3 over the last 100 training episodes, 48 cliff falls total. Q-learning (target uses max over next actions) learns the optimal cliff-edge route: 13 steps — but while exploring it falls 192 times and its online avg return is −59.4. Off-policy learns the better final policy; on-policy earns more while learning.</p>
    </div>
  );
}

/* ---------------- 5. Exploration strategies ---------------- */
type ExploreStrategy = "eps" | "softmax" | "optimistic" | "ucb";
const BANDIT_MEANS = [0.1, 0.3, 0.5, 0.4, 0.9, 0.6, 0.2, 0.7, 0.45, 0.55];
function exploreSim(strategy: ExploreStrategy, param: number, steps = 1000) {
  const rnd = mulberry(19);
  const counts = Array(10).fill(0) as number[];
  const Q = Array(10).fill(strategy === "optimistic" ? param : 0) as number[];
  let cum = 0, regret = 0, bestPulls = 0;
  const cumCurve: number[] = [];
  for (let t = 0; t < steps; t++) {
    let a: number;
    if (strategy === "eps") a = rnd() < param ? Math.floor(rnd() * 10) : Q.indexOf(Math.max(...Q));
    else if (strategy === "softmax") {
      const pi = softmax(Q.map((v) => v / Math.max(param, 0.01)));
      const u = rnd(); let c = 0; a = 9;
      for (let j = 0; j < 10; j++) { c += pi[j] ?? 0; if (u < c) { a = j; break; } }
    } else if (strategy === "ucb") {
      const bonus = Q.map((q, j) => ((counts[j] ?? 0) === 0 ? 1e9 : q + param * Math.sqrt(Math.log(t + 1) / (counts[j] ?? 1))));
      a = bonus.indexOf(Math.max(...bonus));
    } else a = Q.indexOf(Math.max(...Q));
    const rew = (BANDIT_MEANS[a] ?? 0) + (rnd() + rnd() - 1) * 0.6;
    counts[a] = (counts[a] ?? 0) + 1;
    Q[a] = (Q[a] ?? 0) + (rew - (Q[a] ?? 0)) / (counts[a] ?? 1);
    cum += rew; regret += 0.9 - (BANDIT_MEANS[a] ?? 0);
    if (a === 4) bestPulls++;
    if ((t + 1) % 100 === 0) cumCurve.push(cum);
  }
  return { cum, regret, bestPct: (bestPulls / steps) * 100, counts, cumCurve };
}
const EXPLORE_META: Record<ExploreStrategy, { label: string; paramLabel: string; min: number; max: number; step: number; def: number }> = {
  eps: { label: "ε-greedy", paramLabel: "Epsilon ε", min: 0, max: 0.5, step: 0.01, def: 0.1 },
  softmax: { label: "Softmax (Boltzmann)", paramLabel: "Temperature τ", min: 0.02, max: 0.5, step: 0.02, def: 0.1 },
  optimistic: { label: "Optimistic init", paramLabel: "Initial Q₀", min: 0, max: 5, step: 0.5, def: 2 },
  ucb: { label: "UCB (count bonus)", paramLabel: "Bonus weight c", min: 0.1, max: 2, step: 0.1, def: 0.5 },
};
function ExplorationViz() {
  const [strategy, setStrategy] = useState<ExploreStrategy>("eps");
  const [param, setParam] = useState(0.1);
  const meta = EXPLORE_META[strategy];
  const r = useMemo(() => exploreSim(strategy, param), [strategy, param]);
  const pick = (s: ExploreStrategy) => { setStrategy(s); setParam(EXPLORE_META[s].def); };
  const W = 520, H = 220, px = (t: number) => 46 + (t / 9) * (W - 80), py = (v: number) => H - 36 - (v / 950) * (H - 66);
  return (
    <div>
      <Stage label={`Bandit exploration with ${meta.label}, parameter ${param}, cumulative reward ${r.cum.toFixed(1)} over 1000 pulls, regret ${r.regret.toFixed(1)}, best arm pulled ${r.bestPct.toFixed(1)} percent`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[0, 450, 900].map((v) => (
            <g key={v}><line x1={46} x2={W - 34} y1={py(v)} y2={py(v)} stroke={GRID} /><text x={40} y={py(v) + 4} fill={DIMT} fontSize={11} textAnchor="end">{v}</text></g>
          ))}
          <line x1={46} x2={W - 34} y1={py(900)} y2={py(900)} stroke={GREEN} strokeDasharray="4 4" />
          <text x={W - 38} y={py(900) - 6} fill={GREEN} fontSize={11} textAnchor="end">oracle (always best arm, mean 0.9)</text>
          <path d={linePath(r.cumCurve.map((v, t) => [px(t), py(v)]))} fill="none" stroke={TEAL} strokeWidth={3} />
          {r.cumCurve.map((v, t) => <circle key={t} cx={px(t)} cy={py(v)} r={3.5} fill={TEAL} />)}
          <text x={46} y={H - 10} fill={DIMT} fontSize={11}>cumulative reward, 10 arms, 1,000 pulls (seeded) · best arm mean 0.9</text>
        </svg>
        <Readout items={[
          ["strategy", meta.label],
          ["cumulative reward", r.cum.toFixed(1)],
          ["regret vs oracle", r.regret.toFixed(1)],
          ["best-arm pulls", `${r.bestPct.toFixed(1)}%`],
        ]} />
      </Stage>
      <Slider label={meta.paramLabel} value={param} min={meta.min} max={meta.max} step={meta.step} onChange={setParam} format={(v) => v.toFixed(2)} />
      <div className="flex flex-wrap gap-2 mt-1">
        {(Object.keys(EXPLORE_META) as ExploreStrategy[]).map((s) => (
          <Btn key={s} primary={strategy === s} pressed={strategy === s} onClick={() => pick(s)}>{EXPLORE_META[s].label}</Btn>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Defaults on this seeded 10-armed bandit: ε-greedy (ε=0.1) regret 85.2; softmax (τ=0.1) regret 178.0 — it locks onto the 0.7 arm early; UCB (c=0.5) regret 32.8; optimistic init (Q₀=2) regret just 4.7, because every arm looks great until tried once, forcing a full sweep before exploiting. Directed exploration (UCB, optimism) beats undirected randomness here — but optimism fades in non-stationary or huge state spaces, where ε-greedy's dumb persistence wins. Push ε to 0.3 and regret grows to 141.5: exploration you no longer need is pure cost.</p>
    </div>
  );
}

/* ---------------- 6. Reflexion & self-reflection ---------------- */
function reflexionSim(maxTrials: number) {
  const N = 200;
  const rnd = mulberry(23);
  const U: number[][] = Array.from({ length: N }, () => Array.from({ length: 5 }, () => rnd()));
  const byTrial: { reflex: number; plain: number }[] = [];
  for (let t = 0; t < 5; t++) {
    let sR = 0, sN = 0;
    for (let i = 0; i < N; i++) {
      let okR = false, okN = false;
      for (let j = 0; j <= t; j++) {
        const u = U[i]?.[j] ?? 1;
        if (u < Math.min(0.82, 0.35 + 0.12 * j)) okR = true;
        if (u < 0.35) okN = true;
      }
      if (okR) sR++;
      if (okN) sN++;
    }
    byTrial.push({ reflex: (sR / N) * 100, plain: (sN / N) * 100 });
  }
  let trialsUsed = 0;
  for (let i = 0; i < N; i++) {
    let used = maxTrials;
    for (let j = 0; j < maxTrials; j++) {
      if ((U[i]?.[j] ?? 1) < Math.min(0.82, 0.35 + 0.12 * j)) { used = j + 1; break; }
    }
    trialsUsed += used;
  }
  return { byTrial, avgTrials: trialsUsed / N };
}
const REFLEX_STEPS = [
  "Trial 1 — attempt: agent writes code, tests fail (2/5 pass).",
  "Reflect: “I parsed dates as MM/DD but the spec is ISO; also missing empty-input guard.” Stored in episodic memory.",
  "Trial 2 — retry with reflection in context: date parsing fixed, tests 4/5 pass.",
  "Reflect: “Off-by-one on the last row when input ends with a newline.” Appended to memory.",
  "Trial 3 — retry with both reflections: tests 5/5 pass. Stop.",
];
function ReflexionViz() {
  const [maxTrials, setMaxTrials] = useState(3);
  const [step, setStep] = useState(0);
  const r = useMemo(() => reflexionSim(maxTrials), [maxTrials]);
  const cur = r.byTrial[maxTrials - 1] ?? { reflex: 0, plain: 0 };
  return (
    <div>
      <Stage label={`Reflexion over 200 seeded tasks, up to ${maxTrials} trials, success with reflection ${cur.reflex.toFixed(1)} percent versus plain retry ${cur.plain.toFixed(1)} percent`}>
        <div className="grid gap-2">
          {r.byTrial.map((b, t) => (
            <div key={t} className={t < maxTrials ? "" : "opacity-35"}>
              <Bar label={`≤${t + 1} trial${t ? "s" : ""} + reflection`} v={b.reflex} max={100} color={TEAL} text={`${b.reflex.toFixed(1)}%`} />
              <Bar label={`≤${t + 1} trial${t ? "s" : ""} plain retry`} v={b.plain} max={100} color={ORANGE} text={`${b.plain.toFixed(1)}%`} />
            </div>
          ))}
        </div>
        <div className="mt-4 rounded-2xl bg-white/5 p-3 font-mono2 text-sm min-h-[64px]" aria-live="polite">
          {REFLEX_STEPS.slice(0, step + 1).map((s, i) => <p key={i} className={i === step ? "text-[var(--stage-text)]" : ""} style={i === step ? undefined : { color: DIMT }}>{s}</p>)}
        </div>
        <Readout items={[
          ["max trials", String(maxTrials)],
          ["success + reflection", `${cur.reflex.toFixed(1)}%`],
          ["success plain retry", `${cur.plain.toFixed(1)}%`],
          ["avg trials used", r.avgTrials.toFixed(2)],
        ]} />
      </Stage>
      <Slider label="Max trials" value={maxTrials} min={1} max={5} step={1} onChange={(v) => setMaxTrials(Math.round(v))} format={(v) => `${Math.round(v)}`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn primary onClick={() => setStep((s) => Math.min(REFLEX_STEPS.length - 1, s + 1))}>Next step of example trial</Btn>
        <Btn onClick={() => setStep(0)}>Restart example</Btn>
        <Btn onClick={() => setMaxTrials(3)}>Reset max trials = 3</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Modelled over 200 seeded tasks: first-attempt success 35%; each stored verbal reflection raises the next attempt's success probability (0.35 → 0.47 → 0.59 → … capped 0.82), while plain retry resamples at 0.35 forever. Within 3 trials: 87.5% solved with reflection vs 76.0% without — same number of attempts, the difference is memory of what went wrong. Step through the example to see the loop: attempt → reflect → store → retry.</p>
    </div>
  );
}

/* ---------------- 7. Agent memory architectures ---------------- */
type MemoryType = "working" | "episodic" | "semantic" | "procedural" | "hybrid";
const MEMORY_META: Record<MemoryType, { label: string; recallCap: number; tau: number; precision: number; tokPer: number; base: number; blurb: string }> = {
  working: { label: "Working only", recallCap: 0.55, tau: 2, precision: 0.95, tokPer: 120, base: 800, blurb: "Everything lives in the context window: precise, but capped and lost when the session ends." },
  episodic: { label: "Episodic", recallCap: 0.92, tau: 4, precision: 0.82, tokPer: 180, base: 800, blurb: "Stored past episodes retrieved by similarity: high recall, chunky tokens, some irrelevant memories." },
  semantic: { label: "Semantic", recallCap: 0.88, tau: 3, precision: 0.9, tokPer: 90, base: 800, blurb: "Distilled facts in a vector store: compact and precise, but loses the story around each fact." },
  procedural: { label: "Procedural", recallCap: 0.7, tau: 2.5, precision: 0.93, tokPer: 60, base: 800, blurb: "Learned routines/skills: cheap to invoke, great for repeated task shapes, weak on novel facts." },
  hybrid: { label: "Hybrid", recallCap: 0.96, tau: 3.5, precision: 0.88, tokPer: 150, base: 1000, blurb: "Working + episodic + semantic + procedural with a router: best recall, most tokens and moving parts." },
};
function memoryModel(type: MemoryType, k: number) {
  const m = MEMORY_META[type];
  const recall = m.recallCap * (1 - Math.exp(-k / m.tau));
  const distraction = Math.max(0, k - 5) * 0.012;
  const success = 0.35 + 0.55 * recall * m.precision - distraction;
  return { recall, success, tokens: m.base + k * m.tokPer, precision: m.precision };
}
function MemoryViz() {
  const [type, setType] = useState<MemoryType>("semantic");
  const [k, setK] = useState(5);
  const r = memoryModel(type, k);
  return (
    <div>
      <Stage label={`Agent memory architecture ${MEMORY_META[type].label}, retrieving top ${k}, recall ${(r.recall * 100).toFixed(1)} percent, modelled task success ${(r.success * 100).toFixed(1)} percent, context ${r.tokens} tokens`}>
        <div className="grid gap-2">
          <Bar label="Recall of needed facts" v={r.recall * 100} max={100} color={TEAL} text={`${(r.recall * 100).toFixed(1)}%`} />
          <Bar label="Retrieval precision" v={r.precision * 100} max={100} color={SKY} text={`${(r.precision * 100).toFixed(0)}%`} />
          <Bar label="Task success (modelled)" v={r.success * 100} max={100} color={GREEN} text={`${(r.success * 100).toFixed(1)}%`} />
          <Bar label="Context tokens" v={r.tokens} max={3000} color={YELLOW} text={`${r.tokens} tok`} />
        </div>
        <Readout items={[
          ["architecture", MEMORY_META[type].label],
          ["top-k retrieved", String(k)],
          ["recall", `${(r.recall * 100).toFixed(1)}%`],
          ["success", `${(r.success * 100).toFixed(1)}%`],
          ["context", `${r.tokens} tokens`],
        ]} />
      </Stage>
      <Slider label="Retrieval top-k" value={k} min={0} max={10} step={1} onChange={(v) => setK(Math.round(v))} format={(v) => `k=${Math.round(v)}`} />
      <div className="flex flex-wrap gap-2 mt-1">
        {(Object.keys(MEMORY_META) as MemoryType[]).map((t) => (
          <Btn key={t} primary={type === t} pressed={type === t} onClick={() => setType(t)}>{MEMORY_META[t].label}</Btn>
        ))}
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">{MEMORY_META[type].blurb} Modelled trade-off at k=5: semantic memory reaches 70.3% success on 1,250 tokens; hybrid matches it (70.3%) but spends 1,750; working-only caps at 61.4% because the window forgets. Push k to 10 and distraction bites — working-only success falls to 57.5% despite higher recall. More memory retrieved is not more memory used well.</p>
    </div>
  );
}

/* ---------------- 8. Multi-agent debate ---------------- */
function binomMajority(n: number, p: number): number {
  const comb = (nn: number, kk: number) => { let r = 1; for (let i = 0; i < kk; i++) r = (r * (nn - i)) / (i + 1); return r; };
  let s = 0;
  for (let k = Math.floor(n / 2) + 1; k <= n; k++) s += comb(n, k) * p ** k * (1 - p) ** (n - k);
  return s;
}
function debateModel(n: number, rounds: number) {
  const p0 = 0.62;
  const p = p0 + (0.86 - p0) * (1 - Math.exp(-0.65 * rounds));
  const rho = Math.min(0.75, 0.1 + 0.15 * rounds);
  const majority = n === 1 ? p : binomMajority(n, p);
  const accuracy = p + (majority - p) * (1 - rho);
  const agreement = Math.min(0.97, 0.42 + 0.12 * rounds + 0.025 * n);
  return { p, rho, majority, accuracy, agreement, tokens: n * (rounds + 1) * 800 };
}
function DebateViz() {
  const [agents, setAgents] = useState(5);
  const [rounds, setRounds] = useState(2);
  const r = debateModel(agents, rounds);
  const curve = [0, 1, 2, 3, 4].map((rd) => debateModel(agents, rd).accuracy * 100);
  const W = 520, H = 220, px = (t: number) => 50 + (t / 4) * (W - 90), py = (v: number) => H - 36 - ((v - 50) / 50) * (H - 66);
  return (
    <div>
      <Stage label={`Multi-agent debate with ${agents} agents and ${rounds} critique rounds, modelled accuracy ${(r.accuracy * 100).toFixed(1)} percent, agreement ${(r.agreement * 100).toFixed(0)} percent, cost ${r.tokens} tokens`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[50, 70, 90].map((v) => (
            <g key={v}><line x1={50} x2={W - 40} y1={py(v)} y2={py(v)} stroke={GRID} /><text x={44} y={py(v) + 4} fill={DIMT} fontSize={11} textAnchor="end">{v}%</text></g>
          ))}
          <path d={linePath(curve.map((v, t) => [px(t), py(v)]))} fill="none" stroke={INDIGO} strokeWidth={3} />
          {curve.map((v, t) => <circle key={t} cx={px(t)} cy={py(v)} r={t === rounds ? 6 : 3.5} fill={t === rounds ? YELLOW : INDIGO} stroke="#101826" strokeWidth={1.5} />)}
          <text x={px(rounds)} y={py(curve[rounds] ?? 0) - 14} fill={YELLOW} fontSize={12} textAnchor="middle" fontFamily="monospace">{(r.accuracy * 100).toFixed(1)}%</text>
          <text x={50} y={H - 10} fill={DIMT} fontSize={11}>accuracy vs critique rounds ({agents} agents, modelled) · single agent starts at 62%</text>
        </svg>
        <div className="grid gap-1.5 mt-1">
          <Bar label="Agreement between agents" v={r.agreement * 100} max={100} color={PINK} text={`${(r.agreement * 100).toFixed(0)}%`} />
          <Bar label="Token cost" v={r.tokens} max={28000} color={YELLOW} text={`${r.tokens.toLocaleString()} tok`} />
        </div>
        <Readout items={[
          ["agents", String(agents)],
          ["rounds", String(rounds)],
          ["individual accuracy", `${(r.p * 100).toFixed(1)}%`],
          ["debate accuracy", `${(r.accuracy * 100).toFixed(1)}%`],
          ["agreement", `${(r.agreement * 100).toFixed(0)}%`],
        ]} />
      </Stage>
      <Slider label="Agents" value={agents} min={1} max={7} step={2} onChange={(v) => setAgents(Math.round(v))} format={(v) => `${Math.round(v)}`} />
      <Slider label="Critique rounds" value={rounds} min={0} max={4} step={1} onChange={(v) => setRounds(Math.round(v))} format={(v) => `${Math.round(v)}`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => { setAgents(1); setRounds(0); }}>Single agent</Btn>
        <Btn primary onClick={() => { setAgents(5); setRounds(2); }}>5 agents, 2 rounds</Btn>
        <Btn onClick={() => { setAgents(5); setRounds(4); }}>5 agents, 4 rounds</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Modelled: independent answers at 62% each, majority vote lifts 5 agents to 70.7% before any debate. Critique rounds improve individuals but correlate their errors (groupthink), so accuracy saturates: 88.1% at 2 rounds, 88.6% at 3, 88.0% at 4 — while agreement climbs to 97% and cost hits 20,000 tokens. Convergence is not correctness; the sweet spot is usually 2–3 rounds with genuinely diverse agents.</p>
    </div>
  );
}

/* ---------------- 9. Tool learning (Toolformer) ---------------- */
function toolformerModel(threshold: number) {
  const need = 0.4;
  const tp = need * (1 - phiNorm((threshold - 0.75) / 0.15));
  const fn = need - tp;
  const fp = (1 - need) * (1 - phiNorm((threshold - 0.35) / 0.15));
  const tn = 1 - need - fp;
  const precision = tp / Math.max(tp + fp, 1e-9);
  const recall = tp / need;
  const f1 = (2 * precision * recall) / Math.max(precision + recall, 1e-9);
  const accuracy = tp * 0.92 + fn * 0.45 + tn * 0.88 + fp * 0.7;
  return { precision, recall, f1, accuracy, calls: (tp + fp) * 100 };
}
function ToolformerViz() {
  const [threshold, setThreshold] = useState(0.55);
  const r = toolformerModel(threshold);
  const W = 520, H = 220;
  const px = (x: number) => 46 + x * (W - 80);
  const pdf = (x: number, mu: number) => Math.exp(-((x - mu) ** 2) / (2 * 0.15 ** 2));
  const curve = (mu: number): [number, number][] => Array.from({ length: 51 }, (_, i) => { const x = i / 50; return [px(x), H - 36 - pdf(x, mu) * (H - 80)]; });
  return (
    <div>
      <Stage label={`Tool-call threshold ${threshold.toFixed(2)}, precision ${(r.precision * 100).toFixed(1)} percent, recall ${(r.recall * 100).toFixed(1)} percent, task accuracy ${(r.accuracy * 100).toFixed(1)} percent`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          <path d={`${linePath(curve(0.35))} L${px(1)},${H - 36} L${px(0)},${H - 36} Z`} fill="rgba(125,211,252,0.25)" stroke={SKY} strokeWidth={2} />
          <path d={`${linePath(curve(0.75))} L${px(1)},${H - 36} L${px(0)},${H - 36} Z`} fill="rgba(52,211,153,0.25)" stroke={GREEN} strokeWidth={2} />
          <line x1={px(threshold)} x2={px(threshold)} y1={18} y2={H - 36} stroke={YELLOW} strokeWidth={3} />
          <text x={px(0.35)} y={52} fill={SKY} fontSize={12} textAnchor="middle">no tool needed (60%)</text>
          <text x={px(0.75)} y={52} fill={GREEN} fontSize={12} textAnchor="middle">tool needed (40%)</text>
          <text x={px(threshold)} y={H - 18} fill={YELLOW} fontSize={12} textAnchor="middle" fontFamily="monospace">call if score ≥ {threshold.toFixed(2)}</text>
          <text x={46} y={H - 4} fill={DIMT} fontSize={11}>model's tool-call score distribution (modelled, σ=0.15)</text>
        </svg>
        <div className="grid gap-1.5 mt-1">
          <Bar label="Call precision" v={r.precision * 100} max={100} color={SKY} text={`${(r.precision * 100).toFixed(1)}%`} />
          <Bar label="Call recall" v={r.recall * 100} max={100} color={GREEN} text={`${(r.recall * 100).toFixed(1)}%`} />
          <Bar label="Task accuracy" v={r.accuracy * 100} max={100} color={TEAL} text={`${(r.accuracy * 100).toFixed(1)}%`} />
        </div>
        <Readout items={[
          ["threshold", threshold.toFixed(2)],
          ["precision", `${(r.precision * 100).toFixed(1)}%`],
          ["recall", `${(r.recall * 100).toFixed(1)}%`],
          ["F1", `${(r.f1 * 100).toFixed(1)}%`],
          ["calls / 100 tasks", r.calls.toFixed(1)],
        ]} />
      </Stage>
      <Slider label="Tool-call threshold" value={threshold} min={0.2} max={0.9} step={0.05} onChange={setThreshold} format={(v) => v.toFixed(2)} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => setThreshold(0.3)}>τ=0.30 call eagerly</Btn>
        <Btn primary onClick={() => setThreshold(0.55)}>τ=0.55 balanced</Btn>
        <Btn onClick={() => setThreshold(0.8)}>τ=0.80 call rarely</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">Toolformer-style self-supervision teaches when a call helps; at inference a threshold on the call score trades precision against recall. Modelled distributions (40% of tasks need a tool): τ=0.30 calls on 77.8% of tasks, precision 51.4%, accuracy 82.8%. τ=0.55: precision 86.9%, recall 90.9%, accuracy 86.9% — near the peak. τ=0.80: precision 99.5% but recall collapses to 36.9% and accuracy to 77.7%. The best tool user is not the one that calls most, nor least.</p>
    </div>
  );
}

/* ---------------- 10. Agent evaluation & benchmarks ---------------- */
function AgentEvalViz() {
  const [k, setK] = useState(4);
  const [p, setP] = useState(0.3);
  const passAtK = 1 - Math.pow(1 - p, k);
  const costPerTask = k * 0.4;
  const curve = Array.from({ length: 20 }, (_, i) => (1 - Math.pow(1 - p, i + 1)) * 100);
  const W = 520, H = 230, px = (t: number) => 50 + (t / 19) * (W - 90), py = (v: number) => H - 36 - (v / 100) * (H - 66);
  return (
    <div>
      <Stage label={`Agent evaluation pass at k, single attempt success ${(p * 100).toFixed(0)} percent, k equals ${k}, pass at k ${(passAtK * 100).toFixed(1)} percent, cost per task ${costPerTask.toFixed(2)} dollars`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[0, 50, 100].map((v) => (
            <g key={v}><line x1={50} x2={W - 40} y1={py(v)} y2={py(v)} stroke={GRID} /><text x={44} y={py(v) + 4} fill={DIMT} fontSize={11} textAnchor="end">{v}%</text></g>
          ))}
          <path d={linePath(curve.map((v, t) => [px(t), py(v)]))} fill="none" stroke={TEAL} strokeWidth={3} />
          {curve.map((v, t) => <circle key={t} cx={px(t)} cy={py(v)} r={t + 1 === k ? 6 : 3} fill={t + 1 === k ? YELLOW : TEAL} stroke="#101826" strokeWidth={1.5} />)}
          <text x={px(k - 1)} y={py(passAtK * 100) - 14} fill={YELLOW} fontSize={12} textAnchor="middle" fontFamily="monospace">pass@{k} = {(passAtK * 100).toFixed(1)}%</text>
          <text x={50} y={H - 10} fill={DIMT} fontSize={11}>attempts k → · pass@k = 1−(1−p)^k for independent attempts</text>
        </svg>
        <div className="grid gap-1.5 mt-1">
          <Bar label="pass@1 (single attempt)" v={p * 100} max={100} color={SKY} text={`${(p * 100).toFixed(1)}%`} />
          <Bar label={`pass@${k}`} v={passAtK * 100} max={100} color={GREEN} text={`${(passAtK * 100).toFixed(1)}%`} />
          <Bar label="Cost per task" v={costPerTask} max={8} color={YELLOW} text={`$${costPerTask.toFixed(2)}`} />
        </div>
        <Readout items={[
          ["p (pass@1)", `${(p * 100).toFixed(0)}%`],
          ["k attempts", String(k)],
          [`pass@${k}`, `${(passAtK * 100).toFixed(1)}%`],
          ["cost / task", `$${costPerTask.toFixed(2)}`],
          ["cost / success", `$${(costPerTask / Math.max(passAtK, 0.01)).toFixed(2)}`],
        ]} />
      </Stage>
      <Slider label="Attempts k" value={k} min={1} max={20} step={1} onChange={(v) => setK(Math.round(v))} format={(v) => `k=${Math.round(v)}`} />
      <Slider label="Single-attempt success p" value={p} min={0.05} max={0.8} step={0.05} onChange={setP} format={(v) => `${(v * 100).toFixed(0)}%`} />
      <div className="flex flex-wrap gap-2 mt-1">
        <Btn onClick={() => { setK(1); setP(0.3); }}>pass@1, p=30%</Btn>
        <Btn primary onClick={() => { setK(4); setP(0.3); }}>pass@4, p=30%</Btn>
        <Btn onClick={() => { setK(16); setP(0.3); }}>pass@16, p=30%</Btn>
      </div>
      <p className="text-sm text-[var(--dim)] mt-2">At p=30% per attempt: pass@1 = 30.0%, pass@4 = 76.0% ($1.60/task at $0.40/attempt), pass@8 = 94.2% ($3.20), pass@16 = 99.7% ($6.40). The same agent looks mediocre or near-perfect depending on k — which is why honest benchmarks report pass@1, the k, cost and latency together, grade trajectories (not just final answers), and guard against contamination. pass@k also assumes independent attempts; correlated failures flatten the curve.</p>
    </div>
  );
}

export const VIZ24: Record<string, () => React.ReactElement> = {
  "ml-reinforce-policy-gradient": ReinforceViz,
  "ml-actor-critic-a2c": ActorCriticViz,
  "ml-dqn-experience-replay": DqnViz,
  "ml-td-learning-sarsa": CliffViz,
  "ml-exploration-strategies-in-rl": ExplorationViz,
  "ai-reflexion-self-reflection": ReflexionViz,
  "ai-agent-memory-architectures": MemoryViz,
  "ai-multi-agent-debate": DebateViz,
  "ai-tool-learning-toolformer": ToolformerViz,
  "ai-agent-evaluation-benchmarks": AgentEvalViz,
};
