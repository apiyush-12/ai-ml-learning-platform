"use client";

// Landing page + login/signup screens (production auth).
// Sign-in is Auth.js: Google OAuth (works with only AUTH_SECRET +
// AUTH_GOOGLE_ID + AUTH_GOOGLE_SECRET, JWT sessions), or — when MongoDB +
// Resend are also configured — a verified-email magic link. No passwords
// are collected here; learner data is per user (MongoDB when configured,
// otherwise localStorage namespaced by the signed-in email).
import { useState, type FormEvent } from "react";
import { signIn } from "next-auth/react";
import { ALL_CONCEPTS, CONCEPT_BY_ID, MODULES, type TrackId } from "./data/concepts";
import { BUILT_IDS, CONTENT } from "./data/content";
import { EXPLORERS } from "./how";
import { questionBank } from "./quiz";

export interface SessionUser { id: string; name: string; email: string; image?: string | null }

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

export function LandingPage({ onLogin, onSignup, onSampleTopic, guestMode = false, onGuest }: {
  onLogin: () => void; onSignup: () => void;
  onSampleTopic: (id: string) => void;
  guestMode?: boolean; onGuest?: () => void;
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
            {guestMode && onGuest && (
              <button type="button" onClick={onGuest}
                className="px-6 py-4 rounded-full font-medium min-h-[56px] text-[var(--dim)] underline underline-offset-4">
                Explore as guest
              </button>
            )}
          </div>
          <p className="text-sm text-[var(--dim)] mt-4 max-w-[520px]">
            {guestMode
              ? "Guest mode is on: explore everything now — progress is saved in this browser. Real Google sign-in activates once AUTH_SECRET, AUTH_GOOGLE_ID and AUTH_GOOGLE_SECRET are set."
              : "Sign in with Google — no password to create or remember. Your progress, quiz scores, tutor history and weak topics are tracked per user."}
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
        <p className="text-[var(--dim)] mt-1">Tap a topic — you'll sign in first, then land straight on its page.</p>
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
          account — switch users anytime from the dashboard header.
        </p>
        <div className="flex flex-wrap justify-center gap-3 mt-6">
          <button type="button" onClick={onSignup}
            className="px-7 py-4 rounded-full bg-[var(--stage)] text-white font-semibold min-h-[56px] card-hover">
            Create free account →
          </button>
          <button type="button" onClick={onLogin}
            className="px-7 py-4 rounded-full border-2 font-semibold min-h-[56px] card-hover bg-[var(--surface)]"
            style={{ borderColor: "var(--accent-ai)", color: "var(--accent-ai)" }}>
            Log in
          </button>
        </div>
      </section>
    </div>
  );
}

/* ---------------- login / signup ---------------- */

export function AuthScreen({ mode, callbackUrl, onMode, onBack, guestMode = false, googleConfigured = false, emailConfigured = false, mongoConfigured = false, missingAuthEnv = [], onGuest }: {
  mode: "login" | "signup";
  callbackUrl?: string;
  onMode: (m: "login" | "signup") => void;
  onBack: () => void;
  guestMode?: boolean;
  googleConfigured?: boolean;
  emailConfigured?: boolean;
  mongoConfigured?: boolean;
  missingAuthEnv?: string[];
  onGuest?: () => void;
}) {
  const [email, setEmail] = useState("");
  const [error, setError] = useState("");
  const [sentTo, setSentTo] = useState("");
  const [busy, setBusy] = useState<"google" | "email" | null>(null);
  const dest = callbackUrl ?? "/dashboard";
  const inputCls = "w-full rounded-xl border border-[var(--border)] bg-[var(--bg)] px-4 py-3 text-base min-h-[52px]";

  const onGoogle = () => {
    setError("");
    setBusy("google");
    void signIn("google", { callbackUrl: dest });
  };

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    const value = email.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value)) {
      setError("Enter a valid email address.");
      return;
    }
    setBusy("email");
    try {
      const res = await signIn("resend", { email: value, callbackUrl: dest, redirect: false });
      if (res?.error) {
        setError("We couldn't send the sign-in link. Check the email address and try again.");
      } else {
        setSentTo(value);
      }
    } catch {
      setError("Something went wrong sending the sign-in link. Please try again.");
    } finally {
      setBusy(null);
    }
  };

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
            ? "Your own account: progress, quiz scores, tutor history and weak topics, tracked separately for you."
            : "Log in to your account and continue exactly where you left off."}
        </p>

        {guestMode && (
          <div role="status" className="mt-5 rounded-2xl border border-dashed border-[var(--border)] bg-[var(--surface2)] p-4">
            <p className="font-semibold">Google sign-in is not configured on this deployment yet.</p>
            <p className="text-sm text-[var(--dim)] leading-relaxed mt-1">
              It needs exactly three environment variables in Vercel — no
              database required:{" "}
              <span className="font-mono2 text-[13px] text-[var(--text)]">{missingAuthEnv.join(", ")}</span>.
              Until then, explore as guest — your progress, quiz scores, tutor
              history and weak topics are saved in this browser.
            </p>
            {onGuest && (
              <button type="button" onClick={onGuest}
                className="mt-3 w-full px-5 py-3.5 rounded-full bg-[var(--stage)] text-white font-semibold min-h-[52px] card-hover">
                Continue as guest →
              </button>
            )}
          </div>
        )}

        <div className="grid grid-cols-2 gap-2 mt-6" role="group" aria-label="Login or sign up">
          {(["login", "signup"] as const).map((m) => (
            <button key={m} type="button" aria-pressed={mode === m}
              onClick={() => { onMode(m); setError(""); setSentTo(""); }}
              className="px-4 py-3 rounded-full border font-semibold min-h-[48px]"
              style={mode === m
                ? { background: "var(--stage)", color: "#fff", borderColor: "transparent" }
                : { borderColor: "var(--border)", color: "var(--dim)" }}>
              {m === "login" ? "Log in" : "Sign up"}
            </button>
          ))}
        </div>

        <button type="button" onClick={onGoogle} disabled={busy !== null || !googleConfigured}
          className="mt-5 w-full flex items-center justify-center gap-3 px-5 py-3.5 rounded-full border-2 font-semibold min-h-[54px] card-hover disabled:opacity-50"
          style={googleConfigured
            ? { borderColor: "var(--stage)", background: "var(--stage)", color: "#fff" }
            : { borderColor: "var(--border)", background: "var(--surface)" }}>
          <span aria-hidden className="font-display font-bold text-xl leading-none">
            <span className="text-[#4285f4]">G</span>
          </span>
          {busy === "google" ? "Opening Google…" : "Continue with Google"}
        </button>

        {emailConfigured ? (<>
        <div className="flex items-center gap-3 my-6" aria-hidden>
          <span className="flex-1 h-px bg-[var(--border)]" />
          <span className="font-mono2 text-xs text-[var(--dim)]">or with verified email</span>
          <span className="flex-1 h-px bg-[var(--border)]" />
        </div>

        {sentTo ? (
          <div role="status" className="rounded-2xl bg-[var(--surface2)] p-5">
            <p className="font-display text-2xl font-semibold">Check your email</p>
            <p className="text-[var(--dim)] leading-relaxed mt-2">
              We sent a sign-in link to <strong className="text-[var(--text)]">{sentTo}</strong>.
              Open it to {mode === "signup" ? "create your account" : "log in"} — the link
              verifies your email, so no password is needed. It expires soon; if it
              doesn&apos;t arrive, check your spam folder or send another.
            </p>
            <button type="button" onClick={() => setSentTo("")}
              className="mt-3 text-sm font-medium underline underline-offset-4 min-h-[40px]">
              Use a different email
            </button>
          </div>
        ) : (
          <form onSubmit={onSubmit} noValidate>
            <label className="block">
              <span className="text-sm font-medium">Email</span>
              <input name="email" type="email" maxLength={160}
                value={email} onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com" autoComplete="email" className={`${inputCls} mt-1.5`} />
            </label>
            <p className="text-sm text-[var(--dim)] leading-relaxed mt-3">
              We&apos;ll email you a one-time sign-in link — opening it verifies your email,
              so there&apos;s no password to create or remember.
            </p>

            {error && (
              <p role="alert" className="mt-4 rounded-xl px-4 py-3 text-sm font-medium"
                style={{ background: "rgba(180,35,24,0.08)", color: "#b42318" }}>{error}</p>
            )}

            <button type="submit" disabled={busy !== null}
              className="mt-6 w-full px-5 py-4 rounded-full bg-[var(--stage)] text-white font-semibold text-base min-h-[56px] card-hover disabled:opacity-50">
              {busy === "email"
                ? "Sending sign-in link…"
                : mode === "signup" ? "Email me a sign-up link →" : "Email me a sign-in link →"}
            </button>
          </form>
        )}
        </>) : (
          <p className="text-sm text-[var(--dim)] leading-relaxed mt-5 rounded-xl bg-[var(--surface2)] px-4 py-3">
            Email magic-link sign-in is an optional upgrade — it activates when
            MongoDB and Resend are configured on this deployment. Google
            sign-in above needs no database.
          </p>
        )}

        <p className="text-sm text-[var(--dim)] leading-relaxed mt-5">
          {mode === "signup"
            ? "Your account is created automatically the first time you sign in with Google."
            : "No account yet? Your first Google sign-in creates one automatically."}
        </p>
      </section>

      <p className="text-sm text-[var(--dim)] leading-relaxed mt-5 rounded-2xl border border-dashed border-[var(--border)] bg-[var(--surface)] p-4">
        <strong className="text-[var(--text)]">How sign-in works.</strong> Google sign-in uses
        your Google account — no password is created or stored here.
        {emailConfigured
          ? " The email option sends a one-time magic link that verifies your email address."
          : ""}{" "}
        {mongoConfigured
          ? "Your progress, quiz bests, tutor history and weak topics are tracked per user in MongoDB."
          : "Your progress, quiz bests, tutor history and weak topics are saved in this browser under your Google account, separate from other users on this device."}
      </p>
    </div>
  );
}
