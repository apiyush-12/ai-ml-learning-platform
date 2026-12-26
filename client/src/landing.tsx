// Landing page + login/signup screens (hosted-prototype auth).
// Honesty rule: real Google OAuth and verified email cannot run inside this
// hosted space, so the UI labels sign-in as prototype, stores only local
// profiles with hashed passwords, and never fakes verification. The
// production Next.js version gets real Google OAuth + email verification.
import { useState, type FormEvent } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "./api";
import { actionFields } from "@hatch/space-sdk/fields" with { type: "macro" };
import type { Actions } from "../../server/src/actions";

const FIELDS = actionFields<typeof Actions>();
import { ALL_CONCEPTS, CONCEPT_BY_ID, MODULES, type TrackId } from "./data/concepts";
import { BUILT_IDS, CONTENT } from "./data/content";
import { EXPLORERS } from "./how";
import { questionBank } from "./quiz";

export interface SessionUser { id: string; name: string; email: string; provider: string }

const ML = ALL_CONCEPTS.filter((c) => c.track === "ML");
const AI = ALL_CONCEPTS.filter((c) => c.track === "AI");
const ML_LIVE = ML.filter((c) => BUILT_IDS.has(c.id)).length;
const AI_LIVE = AI.filter((c) => BUILT_IDS.has(c.id)).length;
const ML_QUIZ = questionBank("ML").length;
const AI_QUIZ = questionBank("AI").length;

const CHIP_COLORS = ["#2dd4bf", "#f2c14e", "#a79bff", "#f472b6", "#7dd3fc", "#a3e635"];

function LandingVisual() {
  const tokens = ["Token", "ization", " turns", " text", " into", " numbers"];
  const nodes: [number, number][] = [[70, 130], [150, 60], [230, 110], [310, 45], [390, 95]];
  return (
    <div role="img" aria-label="Animated illustration: a sentence splitting into tokens, embedding as points, and attending to each other"
      className="rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-5 sm:p-6 overflow-hidden shadow-xl">
      <p className="font-mono2 text-[11px] uppercase tracking-[0.18em] text-white/50">Watch a concept move</p>
      <div className="flex flex-wrap gap-1.5 mt-4">
        {tokens.map((t, i) => (
          <span key={t} className="token-chip font-mono2 text-sm px-2.5 py-1.5 rounded-lg border"
            style={{ animationDelay: `${i * 0.45}s`, borderColor: CHIP_COLORS[i], color: CHIP_COLORS[i] }}>
            {t.replace(/ /g, "␣")}
          </span>
        ))}
      </div>
      <svg viewBox="0 0 460 170" className="w-full h-auto mt-5" aria-hidden>
        {nodes.map(([x, y], i) => nodes.slice(i + 1).map(([x2, y2], j) => (
          <line key={`${i}-${j}`} x1={x} y1={y} x2={x2} y2={y2} stroke="#a79bff" strokeWidth={1.4}
            className="attn-line" style={{ animationDelay: `${(i + j) * 0.35}s` }} opacity={0.55} />
        )))}
        <polyline points="30,150 130,118 230,86 330,54 430,22" fill="none" stroke="#f2c14e" strokeWidth={3} strokeLinecap="round" className="draw-line" />
        {nodes.map(([x, y], i) => (
          <circle key={i} cx={x} cy={y} r={9} fill={CHIP_COLORS[i]} className="pulse-node" style={{ animationDelay: `${i * 0.4}s` }} />
        ))}
      </svg>
      <div className="flex flex-wrap gap-x-5 gap-y-1 font-mono2 text-xs text-white/60">
        <span><span className="text-[#2dd4bf]">●</span> tokens</span>
        <span><span className="text-[#a79bff]">●</span> attention</span>
        <span><span className="text-[#f2c14e]">—</span> best-fit line</span>
      </div>
    </div>
  );
}

function Stat({ value, label }: { value: string; label: string }) {
  return (
    <div className="text-center px-2">
      <p className="font-display text-3xl sm:text-4xl font-semibold">{value}</p>
      <p className="font-mono2 text-[11px] uppercase tracking-[0.14em] text-[var(--dim)] mt-1">{label}</p>
    </div>
  );
}

const SAMPLE_TITLES = ["Token", "Gradient Descent", "Self-Attention", "Confusion Matrix", "Temperature", "K-Means Clustering"];

export function LandingPage({ onLogin, onSignup, onGuest, guestBusy, onSampleTopic }: {
  onLogin: () => void; onSignup: () => void; onGuest: () => void;
  guestBusy: boolean; onSampleTopic: (id: string) => void;
}) {
  const samples = SAMPLE_TITLES
    .map((t) => ALL_CONCEPTS.find((c) => c.title === t && BUILT_IDS.has(c.id)))
    .filter(Boolean) as typeof ALL_CONCEPTS;
  const trackCard = (t: TrackId) => {
    const concepts = t === "ML" ? ML : AI;
    const live = t === "ML" ? ML_LIVE : AI_LIVE;
    const mods = MODULES.filter((m) => m.track === t);
    const accent = t === "ML" ? "var(--accent)" : "var(--accent-ai)";
    return (
      <article key={t} className="track-card rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-6 sm:p-7 shadow-sm"
        style={{ boxShadow: `inset 0 4px 0 ${accent}` }}>
        <p className="font-mono2 text-[11px] uppercase tracking-[0.18em]" style={{ color: accent }}>
          {t} track · {mods[0]?.id} → {mods[mods.length - 1]?.id}
        </p>
        <h3 className="font-display text-3xl font-semibold mt-1.5">
          {t === "ML" ? "Machine Learning" : "Artificial Intelligence"}
        </h3>
        <p className="text-[var(--dim)] leading-relaxed mt-2">
          {t === "ML"
            ? "Data, maths, regression, classification, trees, ensembles, clustering, forecasting, RL and production — models that learn patterns from data."
            : "Neural networks, tokens, embeddings, attention, transformers, LLMs, RAG, agents, diffusion and responsible AI — the modern stack, piece by piece."}
        </p>
        <div className="flex flex-wrap gap-x-5 gap-y-1 mt-4 font-mono2 text-sm">
          <span><strong>{concepts.length}</strong> <span className="text-[var(--dim)]">concepts</span></span>
          <span><strong>{live}</strong> <span className="text-[var(--dim)]">interactive now</span></span>
          <span><strong>{mods.length}</strong> <span className="text-[var(--dim)]">sections</span></span>
          <span><strong>{t === "ML" ? ML_QUIZ : AI_QUIZ}</strong> <span className="text-[var(--dim)]">quiz questions</span></span>
        </div>
        <p className="text-sm text-[var(--dim)] mt-4 leading-relaxed">
          {mods.slice(0, 4).map((m) => m.title).join(" · ")} · …
        </p>
      </article>
    );
  };

  return (
    <div>
      <div className="grid lg:grid-cols-2 gap-8 lg:gap-12 items-center">
        <div>
          <p className="font-mono2 text-xs uppercase tracking-[0.18em] text-[var(--accent)]">
            Concept Atlas · AI &amp; ML, visualized
          </p>
          <h1 className="font-display text-[42px] sm:text-6xl font-semibold leading-[1.05] mt-3">
            Every AI &amp; ML concept, one visual at a time.
          </h1>
          <p className="text-lg text-[var(--dim)] leading-relaxed mt-4 max-w-[540px]">
            {BUILT_IDS.size} interactive subtopics today, within a frozen {ALL_CONCEPTS.length}-concept map
            across two structured tracks — each interactive page with a playable visualization, a
            step-by-step dry run with real numbers, the math, Python, interview Q&amp;A and a quiz. Sign in and your progress, quiz scores, tutor history and weak topics are
            tracked for <strong className="text-[var(--text)]">you</strong>, separately from every other learner.
          </p>
          <div className="flex flex-wrap gap-3 mt-7">
            <button type="button" onClick={onSignup}
              className="px-7 py-4 rounded-full bg-[var(--stage)] text-white font-semibold text-base min-h-[56px] card-hover">
              Create free account →
            </button>
            <button type="button" onClick={onLogin}
              className="px-7 py-4 rounded-full border-2 font-semibold text-base min-h-[56px] card-hover bg-[var(--surface)]"
              style={{ borderColor: "var(--accent)", color: "var(--accent)" }}>
              Log in
            </button>
            <button type="button" onClick={onGuest} disabled={guestBusy}
              className="px-6 py-4 rounded-full font-medium min-h-[56px] text-[var(--dim)] underline underline-offset-4 disabled:opacity-50">
              {guestBusy ? "Opening guest…" : "Explore as guest"}
            </button>
          </div>
          <p className="text-sm text-[var(--dim)] mt-4 max-w-[520px]">
            Prototype sign-in: accounts are stored locally in this workspace with hashed passwords.
            Real Google sign-in and verified email arrive with the production version.
          </p>
        </div>
        <LandingVisual />
      </div>

      <section aria-label="Platform statistics"
        className="mt-12 rounded-3xl border border-[var(--border)] bg-[var(--surface)] px-4 py-6 shadow-sm grid grid-cols-2 md:grid-cols-4 gap-y-6">
        <Stat value={`${BUILT_IDS.size}/${ALL_CONCEPTS.length}`} label="interactive concepts" />
        <Stat value={`${ML_QUIZ + AI_QUIZ}`} label={`quiz questions (${ML_QUIZ} ML + ${AI_QUIZ} AI)`} />
        <Stat value={`${EXPLORERS.length + 1}`} label="How Things Work explorers" />
        <Stat value={`${MODULES.length}`} label="sections, prerequisite order" />
      </section>

      <h2 className="font-display text-3xl font-semibold mt-14">Two tracks, kept separate</h2>
      <p className="text-[var(--dim)] mt-1">Dashboard → Track → Section → Subtopic. One screen at a time, never one long scroll of everything.</p>
      <div className="grid md:grid-cols-2 gap-5 mt-6">{trackCard("ML")}{trackCard("AI")}</div>

      <section className="mt-14">
        <p className="font-mono2 text-xs uppercase tracking-[0.18em] text-[var(--accent-ai)]">Dynamic architecture diagrams</p>
        <h2 className="font-display text-3xl font-semibold mt-1.5">How Things Work, in layered 3D</h2>
        <p className="text-[var(--dim)] mt-1 max-w-[640px]">
          Whole systems — training pipelines, gradient boosting, recommenders, transformers, diffusion,
          LLM serving — as explorable layers. Zoom, rotate, explode the stack, click any layer.
        </p>
        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4 mt-6">
          {EXPLORERS.filter((e) => ["ml-lifecycle", "transformer", "rag"].includes(e.id)).map((e) => (
            <article key={e.id} className="topic-card rounded-3xl border border-[var(--border)] bg-[var(--surface)] overflow-hidden shadow-sm">
              <div className="bg-[var(--stage)] px-5 pt-5 pb-4" aria-hidden>
                <div className="flex flex-col-reverse gap-1">
                  {e.layers.slice(0, 6).map((l, i) => (
                    <span key={l.name} className="block h-3.5 rounded-md token-chip"
                      style={{ background: l.color, opacity: 0.35 + (i / 6) * 0.65, width: `${100 - i * 7}%`, animationDelay: `${i * 0.18}s` }} />
                  ))}
                </div>
                <p className="font-mono2 text-[11px] uppercase tracking-[0.16em] mt-3" style={{ color: e.accent }}>
                  {e.track} · {e.layers.length} layers · 3D explorer
                </p>
              </div>
              <div className="p-5">
                <h3 className="font-display text-[21px] font-semibold leading-snug">{e.title}</h3>
                <p className="text-sm text-[var(--dim)] leading-snug mt-1.5">{e.tagline}</p>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="mt-14 grid md:grid-cols-2 gap-5">
        <article className="rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-6 sm:p-8 shadow-xl">
          <p className="font-mono2 text-xs uppercase tracking-[0.18em] text-[#f2c14e]">✦ Interactive AI tutor</p>
          <h2 className="font-display text-3xl font-semibold mt-2">Stuck? Ask the tutor.</h2>
          <p className="text-white/70 leading-relaxed mt-2">
            The tutor knows which track, section and subtopic you're on, answers only from this
            platform's course content, links the exact topic pages, and remembers your doubts —
            per learner, in your own history.
          </p>
        </article>
        <article className="rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-6 sm:p-8 shadow-sm">
          <p className="font-mono2 text-xs uppercase tracking-[0.18em] text-[var(--accent)]">Quizzes + weak-topic tracking</p>
          <h2 className="font-display text-3xl font-semibold mt-2">Know exactly what to revise.</h2>
          <p className="text-[var(--dim)] leading-relaxed mt-2">
            {ML_QUIZ} ML and {AI_QUIZ} AI questions, mixed or section by section. Miss a question or
            ask the tutor twice about a topic and it lands on your personal weak-topics list,
            with the reason and a one-tap revision path.
          </p>
        </article>
      </section>

      <section className="mt-14">
        <h2 className="font-display text-3xl font-semibold">Start with one subtopic</h2>
        <p className="text-[var(--dim)] mt-1">Tap a topic — you'll sign in (or continue as guest) and land straight on its page.</p>
        <div className="flex flex-wrap gap-2.5 mt-5">
          {samples.map((c) => (
            <button key={c.id} type="button" onClick={() => onSampleTopic(c.id)}
              aria-label={`Preview subtopic ${c.title} after sign-in`}
              className="px-5 py-3 rounded-full border border-[var(--border)] bg-[var(--surface)] font-medium min-h-[48px] card-hover">
              <span className="font-mono2 text-xs mr-2" style={{ color: c.track === "ML" ? "var(--accent)" : "var(--accent-ai)" }}>{c.moduleId}</span>
              {c.title} →
            </button>
          ))}
        </div>
        {samples[0] && CONTENT[samples[0].id] && (
          <p className="text-sm text-[var(--dim)] mt-4">
            e.g. <strong className="text-[var(--text)]">{CONCEPT_BY_ID.get(samples[0].id)?.title}</strong> — {CONTENT[samples[0].id]?.tagline}
          </p>
        )}
      </section>

      <section className="mt-14 rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-6 sm:p-8 shadow-sm text-center">
        <h2 className="font-display text-3xl font-semibold">Your learning, tracked per learner.</h2>
        <p className="text-[var(--dim)] leading-relaxed mt-2 max-w-[560px] mx-auto">
          Progress %, quiz bests, tutor history and weak topics are stored separately for every
          profile — switch users anytime from the dashboard header.
        </p>
        <div className="flex flex-wrap justify-center gap-3 mt-6">
          <button type="button" onClick={onSignup}
            className="px-7 py-4 rounded-full bg-[var(--stage)] text-white font-semibold min-h-[56px] card-hover">
            Create free account →
          </button>
          <button type="button" onClick={onGuest} disabled={guestBusy}
            className="px-7 py-4 rounded-full border-2 font-semibold min-h-[56px] card-hover bg-[var(--surface)] disabled:opacity-50"
            style={{ borderColor: "var(--accent-ai)", color: "var(--accent-ai)" }}>
            {guestBusy ? "Opening guest…" : "Explore as guest"}
          </button>
        </div>
      </section>
    </div>
  );
}

/* ---------------- login / signup ---------------- */

export function AuthScreen({ mode, onMode, onSuccess, onGuest, guestBusy, onBack }: {
  mode: "login" | "signup";
  onMode: (m: "login" | "signup") => void;
  onSuccess: (user: SessionUser, sessionToken: string, message: string) => void;
  onGuest: () => void; guestBusy: boolean; onBack: () => void;
}) {
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [showPw, setShowPw] = useState(false);
  const [error, setError] = useState("");
  const [googleOpen, setGoogleOpen] = useState(false);
  const [gName, setGName] = useState("");
  const [gEmail, setGEmail] = useState("");
  const [gPassword, setGPassword] = useState("");

  const handle = (res: { status: string; message: string; user: SessionUser | null; sessionToken: string | null }) => {
    if (res.status === "ok" && res.user && res.sessionToken) onSuccess(res.user, res.sessionToken, res.message);
    else setError(res.message);
  };
  const fail = () => setError("Something went wrong reaching the platform database. Please try again.");

  const submitAuth = useMutation({
    mutationFn: async () => (mode === "signup"
      ? await api.signUp({ name: name.trim(), email: email.trim(), password })
      : await api.logIn({ email: email.trim(), password })),
    onSuccess: handle, onError: fail,
  });
  const submitGoogle = useMutation({
    mutationFn: () => api.googlePrototype({ name: gName.trim(), email: gEmail.trim(), password: gPassword }),
    onSuccess: handle, onError: fail,
  });

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    setError("");
    if (mode === "signup") {
      if (name.trim().length < 2) { setError("Enter your name (at least 2 characters)."); return; }
      if (password.length < 8) { setError("Choose a password of at least 8 characters."); return; }
      if (password !== confirm) { setError("Passwords don't match. Re-enter the same password twice."); return; }
    } else if (!password) { setError("Enter your password."); return; }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) { setError("Enter a valid email address."); return; }
    submitAuth.mutate();
  };

  const onGoogleSubmit = (e: FormEvent) => {
    e.preventDefault();
    setError("");
    if (gName.trim().length < 2) { setError("Enter the name on your Google account."); return; }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(gEmail.trim())) { setError("Enter a valid Google email address."); return; }
    if (gPassword.length < 8) { setError("Choose a profile password of at least 8 characters."); return; }
    submitGoogle.mutate();
  };

  const inputCls = "w-full rounded-xl border border-[var(--border)] bg-[var(--bg)] px-4 py-3 text-base min-h-[52px]";
  const busy = submitAuth.isPending || submitGoogle.isPending;

  return (
    <div className="max-w-[460px] mx-auto">
      <button type="button" onClick={onBack} className="text-sm font-medium text-[var(--dim)] underline underline-offset-4 min-h-[40px]">
        ← Back to landing page
      </button>
      <section className="rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-6 sm:p-8 shadow-sm mt-3"
        style={{ boxShadow: "inset 0 4px 0 var(--accent)" }}>
        <p className="font-mono2 text-xs uppercase tracking-[0.18em] text-[var(--accent)]">Concept Atlas</p>
        <h1 className="font-display text-4xl font-semibold mt-2">
          {mode === "signup" ? "Create your account" : "Welcome back"}
        </h1>
        <p className="text-[var(--dim)] leading-relaxed mt-2">
          {mode === "signup"
            ? "Your own profile: progress, quiz scores, tutor history and weak topics, tracked separately."
            : "Log in to your profile and continue exactly where you left off."}
        </p>

        <div className="grid grid-cols-2 gap-2 mt-6" role="group" aria-label="Login or sign up">
          {(["login", "signup"] as const).map((m) => (
            <button key={m} type="button" aria-pressed={mode === m}
              onClick={() => { onMode(m); setError(""); }}
              className="px-4 py-3 rounded-full border font-semibold min-h-[48px]"
              style={mode === m
                ? { background: "var(--stage)", color: "#fff", borderColor: "transparent" }
                : { borderColor: "var(--border)", color: "var(--dim)" }}>
              {m === "login" ? "Log in" : "Sign up"}
            </button>
          ))}
        </div>

        <button type="button" onClick={() => { setGoogleOpen((v) => !v); setError(""); }}
          aria-expanded={googleOpen}
          className="mt-5 w-full flex items-center justify-center gap-3 px-5 py-3.5 rounded-full border-2 border-[var(--border)] bg-[var(--surface)] font-semibold min-h-[54px] card-hover">
          <span aria-hidden className="font-display font-bold text-xl leading-none">
            <span className="text-[#4285f4]">G</span>
          </span>
          Continue with Google
          <span className="badge border-[var(--border)] text-[var(--dim)]">prototype</span>
        </button>
        {googleOpen && (
          <form onSubmit={onGoogleSubmit} className="mt-3 rounded-2xl bg-[var(--surface2)] p-4">
            <p className="text-sm leading-relaxed">
              <strong>Prototype Google sign-in.</strong> No Google window opens in this hosted
              version — enter the name and email you'd use with Google plus a profile password,
              and a local profile is created (or continued, if the password matches).
              Real Google OAuth arrives with the production version.
            </p>
            <label className="block mt-4">
              <span className="text-sm font-medium">Name on your Google account</span>
              <input {...FIELDS.googlePrototype.name} value={gName} onChange={(e) => setGName(e.target.value)}
                placeholder="e.g. Piyush Kumar" autoComplete="name" className={`${inputCls} mt-1.5`} />
            </label>
            <label className="block mt-3">
              <span className="text-sm font-medium">Google email</span>
              <input {...FIELDS.googlePrototype.email} value={gEmail} onChange={(e) => setGEmail(e.target.value)}
                placeholder="you@gmail.com" autoComplete="email" className={`${inputCls} mt-1.5`} />
            </label>
            <label className="block mt-3">
              <span className="text-sm font-medium">Profile password</span>
              <input {...FIELDS.googlePrototype.password} type={showPw ? "text" : "password"}
                value={gPassword} onChange={(e) => setGPassword(e.target.value)}
                placeholder="At least 8 characters" autoComplete="current-password" aria-label="Profile password"
                className={`${inputCls} mt-1.5`} />
            </label>
            <button type="submit" disabled={busy}
              className="mt-4 w-full px-5 py-3.5 rounded-full text-white font-semibold min-h-[52px] card-hover disabled:opacity-50"
              style={{ background: "var(--accent-ai)" }}>
              {submitGoogle.isPending ? "Continuing…" : "Continue with this Google profile →"}
            </button>
          </form>
        )}

        <div className="flex items-center gap-3 my-6" aria-hidden>
          <span className="flex-1 h-px bg-[var(--border)]" />
          <span className="font-mono2 text-xs text-[var(--dim)]">or with email</span>
          <span className="flex-1 h-px bg-[var(--border)]" />
        </div>

        <form onSubmit={onSubmit} noValidate>
          {mode === "signup" && (
            <label className="block">
              <span className="text-sm font-medium">Your name</span>
              <input {...FIELDS.signUp.name} value={name} onChange={(e) => setName(e.target.value)}
                placeholder="e.g. Piyush Kumar" autoComplete="name" className={`${inputCls} mt-1.5`} />
            </label>
          )}
          <label className="block mt-4">
            <span className="text-sm font-medium">Email</span>
            {mode === "signup" ? (
              <input {...FIELDS.signUp.email} value={email} onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com" autoComplete="email" className={`${inputCls} mt-1.5`} />
            ) : (
              <input {...FIELDS.logIn.email} value={email} onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com" autoComplete="email" className={`${inputCls} mt-1.5`} />
            )}
          </label>
          <label className="block mt-4">
            <span className="text-sm font-medium">Password</span>
            <span className="relative block mt-1.5">
              {mode === "signup" ? (
                <input {...FIELDS.signUp.password} type={showPw ? "text" : "password"}
                  value={password} onChange={(e) => setPassword(e.target.value)}
                  placeholder="At least 8 characters" autoComplete="new-password" aria-label="Password"
                  className={`${inputCls} pr-20`} />
              ) : (
                <input {...FIELDS.logIn.password} type={showPw ? "text" : "password"}
                  value={password} onChange={(e) => setPassword(e.target.value)}
                  placeholder="Your password" autoComplete="current-password" aria-label="Password"
                  className={`${inputCls} pr-20`} />
              )}
              <button type="button" onClick={() => setShowPw((v) => !v)}
                aria-label={showPw ? "Hide password" : "Show password"}
                className="absolute right-2 top-1/2 -translate-y-1/2 px-3 py-2 rounded-full text-sm font-medium text-[var(--dim)] min-h-[40px]">
                {showPw ? "Hide" : "Show"}
              </button>
            </span>
          </label>
          {mode === "signup" && (
            <label className="block mt-4">
              <span className="text-sm font-medium">Confirm password</span>
              <input type={showPw ? "text" : "password"} value={confirm}
                onChange={(e) => setConfirm(e.target.value)}
                placeholder="Same password again" autoComplete="new-password" aria-label="Confirm password"
                maxLength={72} className={`${inputCls} mt-1.5`} />
            </label>
          )}

          {error && (
            <p role="alert" className="mt-4 rounded-xl px-4 py-3 text-sm font-medium"
              style={{ background: "rgba(180,35,24,0.08)", color: "#b42318" }}>{error}</p>
          )}

          <button type="submit" disabled={busy}
            className="mt-6 w-full px-5 py-4 rounded-full bg-[var(--stage)] text-white font-semibold text-base min-h-[56px] card-hover disabled:opacity-50">
            {submitAuth.isPending
              ? (mode === "signup" ? "Creating account…" : "Logging in…")
              : (mode === "signup" ? "Create account → dashboard" : "Log in → dashboard")}
          </button>
        </form>

        {mode === "login" && (
          <p className="text-sm text-[var(--dim)] leading-relaxed mt-4">
            Existing learner? Your progress, quiz scores and tutor history were migrated to the
            owner profile — log in with <strong className="text-[var(--text)]">piyush@concept-atlas.local</strong>;
            your first sign-in as workspace owner sets its password.
          </p>
        )}

        <button type="button" onClick={onGuest} disabled={guestBusy}
          className="mt-5 w-full px-5 py-3.5 rounded-full border-2 font-semibold min-h-[52px] card-hover bg-[var(--surface)] disabled:opacity-50"
          style={{ borderColor: "var(--accent-ai)", color: "var(--accent-ai)" }}>
          {guestBusy ? "Opening guest…" : "Explore as guest instead"}
        </button>
        <p className="text-xs text-[var(--dim)] leading-relaxed mt-3">
          Guest progress is kept in a shared guest profile, separate from registered learners.
        </p>
      </section>

      <p className="text-sm text-[var(--dim)] leading-relaxed mt-5 rounded-2xl border border-dashed border-[var(--border)] bg-[var(--surface)] p-4">
        <strong className="text-[var(--text)]">Prototype sign-in — honest note.</strong> Accounts are
        stored locally in this workspace's database; passwords are kept only as hashes, never in
        plain text. Email is not verified and no real Google sign-in runs yet — both arrive with
        the production version. Don't reuse an important password here.
      </p>
    </div>
  );
}
