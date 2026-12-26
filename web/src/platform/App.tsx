"use client";

import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { signOut } from "next-auth/react";
import { api, setLocalDataNamespace } from "./api";
import { ALL_CONCEPTS, CONCEPT_BY_ID, MODULES, MODULE_BY_ID, type Concept, type TrackId } from "./data/concepts";
import { BUILT_IDS, CANONICAL, CONTENT, type ConceptContent } from "./data/content";
import { VIZ } from "./viz";
import { QuizPage } from "./quiz";
import { TutorPanel, type TutorContext } from "./tutor";
import { EXPLORERS, HowExplorer, HowIndex } from "./how";
import { NeuralPlayground } from "./playground";
import { AuthScreen, LandingPage } from "./landing";

/* Page-based structure, one screen per level, mirrored in real URL paths:
   / landing · /login · /signup · /dashboard · /ml|/ai track ·
   /ai/AI-3 module · /quiz/ml[/ML-3] quiz · /how[/<explorer>] ·
   /topic/ai-token topic. Internal navigation uses history.pushState so
   the shell stays mounted; a refresh or deep link is served by the
   matching Next.js route, which renders PlatformApp with that path. */
type Route =
  | { kind: "landing" }
  | { kind: "login" }
  | { kind: "signup" }
  | { kind: "home" }
  | { kind: "track"; track: TrackId }
  | { kind: "module"; track: TrackId; moduleId: string }
  | { kind: "quiz"; track: TrackId; section?: string }
  | { kind: "how" }
  | { kind: "howExplorer"; id: string }
  | { kind: "topic"; id: string };

function routeToPath(r: Route): string {
  if (r.kind === "landing") return "/";
  if (r.kind === "login") return "/login";
  if (r.kind === "signup") return "/signup";
  if (r.kind === "home") return "/dashboard";
  if (r.kind === "track") return `/${r.track.toLowerCase()}`;
  if (r.kind === "module") return `/${r.track.toLowerCase()}/${r.moduleId}`;
  if (r.kind === "quiz") return `/quiz/${r.track.toLowerCase()}${r.section ? `/${r.section}` : ""}`;
  if (r.kind === "how") return "/how";
  if (r.kind === "howExplorer") return `/how/${r.id}`;
  return `/topic/${r.id}`;
}
function pathToRoute(path: string): Route {
  const parts = path.split(/[?#]/)[0]?.split("/").filter(Boolean)
    .map((s) => { try { return decodeURIComponent(s); } catch { return s; } }) ?? [];
  if (parts.length === 0 || parts[0] === "welcome") return { kind: "landing" };
  if (parts[0] === "login") return { kind: "login" };
  if (parts[0] === "signup") return { kind: "signup" };
  if (parts[0] === "dashboard") return { kind: "home" };
  if (parts[0] === "topic" && parts[1] && CONCEPT_BY_ID.has(parts[1])) return { kind: "topic", id: parts[1] };
  if (parts[0] === "how" && parts[1] && (parts[1] === "neural-playground" || EXPLORERS.some((e) => e.id === parts[1]))) return { kind: "howExplorer", id: parts[1] };
  if (parts[0] === "how") return { kind: "how" };
  if (parts[0] === "quiz" && (parts[1] === "ml" || parts[1] === "ai")) {
    const track: TrackId = parts[1] === "ml" ? "ML" : "AI";
    const section = parts[2] && MODULE_BY_ID.get(parts[2])?.track === track ? parts[2] : undefined;
    return { kind: "quiz", track, section };
  }
  const track: TrackId | null = parts[0] === "ml" ? "ML" : parts[0] === "ai" ? "AI" : null;
  if (track && parts[1] && MODULE_BY_ID.get(parts[1])?.track === track)
    return { kind: "module", track, moduleId: parts[1] };
  if (track) return { kind: "track", track };
  return { kind: "home" };
}

const TRACK_LABEL: Record<TrackId, string> = { ML: "Machine Learning", AI: "Artificial Intelligence" };
const accent = (t: TrackId) => (t === "ML" ? "var(--accent)" : "var(--accent-ai)");

const TRACK_INTRO: Record<TrackId, { tagline: string; intro: string; outcomes: string[] }> = {
  ML: {
    tagline: "Models that learn patterns from data",
    intro:
      "Machine Learning is where a program improves from examples instead of hand-written rules. Go from data and maths, through regression and classification, to trees, ensembles, clustering and production — one atomic concept at a time, in the order each idea needs the previous one.",
    outcomes: ["Prepare & engineer features", "Train regression & classification models", "Evaluate honestly (precision, recall, ROC)", "Cluster, tune & ship models"],
  },
  AI: {
    tagline: "Neural networks, transformers, LLMs & agents",
    intro:
      "Artificial Intelligence here is the modern stack: how neural networks learn, how text becomes tokens and embeddings, how attention and transformers work inside an LLM, and how generation, RAG and agents are built on top. Every atomic piece — Token, Q/K/V, KV Cache, LoRA — gets its own animated page.",
    outcomes: ["Understand tokens, embeddings & attention", "Read a transformer block end to end", "Control generation (temperature, top-p)", "Build RAG & agent systems"],
  },
};

const MODULE_INTRO: Record<string, string> = {
  "ML-0": "What ML is, the kinds of data, and the vocabulary every later module uses.",
  "ML-1": "The statistics and linear algebra underneath every model — mean to gradient.",
  "ML-2": "Cleaning, encoding, scaling and engineering features so models can learn.",
  "ML-3": "How learning actually happens: loss, gradient descent, bias–variance, regularization.",
  "ML-4": "Predicting numbers: linear & polynomial regression, residuals, R².",
  "ML-5": "Predicting classes with probabilities: logistic regression, sigmoid, Naive Bayes.",
  "ML-6": "Distance and margin methods: KNN, SVM, kernels and the geometry of separation.",
  "ML-7": "Decision trees and ensembles — bagging, boosting, Random Forest, XGBoost.",
  "ML-8": "Measuring models honestly: confusion matrix, precision/recall, ROC-AUC.",
  "ML-9": "Finding structure without labels: clustering, PCA, anomaly detection.",
  "ML-10": "Choosing hyperparameters and models: grid, random and Bayesian search.",
  "ML-11": "Forecasting over time and recommending items to users.",
  "ML-12": "Shipping ML: APIs, Docker, experiment tracking, drift and monitoring.",
  "ML-13": "Learning from rewards, classically: policy gradients, actor-critic, DQN, TD learning and exploration.",
  "AI-0": "What AI is, classical search, and where ML, deep learning and GenAI fit.",
  "AI-1": "Neurons, activations, backpropagation and optimizers — the deep learning base.",
  "AI-2": "CNNs for images and RNN/LSTM for sequences, before transformers took over.",
  "AI-3": "How language enters a model: tokens, tokenization, embeddings, position.",
  "AI-4": "Inside the transformer: Q/K/V, attention, masking, FFN, KV cache.",
  "AI-5": "How LLMs are trained: pretraining, SFT, RLHF/DPO, perplexity, scaling.",
  "AI-6": "Generating text well: temperature, top-k/top-p, quantization, LoRA, prompting.",
  "AI-7": "Embeddings, vector search and RAG — grounding LLMs in your documents.",
  "AI-8": "Agents that reason and act: tools, ReAct, memory, LangGraph, MCP.",
  "AI-9": "Vision, multimodal, diffusion, speech and document AI.",
  "AI-10": "Learning from rewards: MDPs, Q-learning, policy gradients, PPO.",
  "AI-11": "Bias, explainability, privacy, safety and red-teaming AI systems.",
};

export function PlatformApp({ user: sessionUser, initialPath, callbackUrl, authConfigured = true, googleConfigured = false, emailConfigured = false, mongoConfigured = false, missingAuthEnv = [] }: {
  user: { id: string; name: string; email: string; image?: string | null } | null;
  initialPath: string;
  callbackUrl?: string;
  authConfigured?: boolean;
  googleConfigured?: boolean;
  emailConfigured?: boolean;
  mongoConfigured?: boolean;
  missingAuthEnv?: string[];
}) {
  // Guest mode (no auth env vars on the deployment): everyone is a guest
  // learner; data lives in localStorage via platform/api.ts fallback.
  // Google-only mode (no MongoDB): real session, but learner data still
  // lives in localStorage — namespaced by the signed-in email so users
  // sharing a browser stay isolated. Set it before any data query runs.
  const guestMode = !authConfigured;
  setLocalDataNamespace(sessionUser?.email);
  const user = sessionUser ?? (guestMode
    ? { id: "guest", name: "Guest", email: "Guest mode — progress saved in this browser", image: null }
    : null);
  const queryClient = useQueryClient();
  const [route, setRoute] = useState<Route>(() => pathToRoute(initialPath));
  const [cbUrl, setCbUrl] = useState<string | undefined>(callbackUrl);
  const [notice, setNotice] = useState("");
  const [tutorOpen, setTutorOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  // Auth is the server session (Auth.js); the API derives the learner from
  // its cookie, so components keep receiving a placeholder token that the
  // fetch client in ./api strips before sending.
  const sessionToken = "next-auth";

  const navigatePath = (path: string) => {
    if (window.location.pathname + window.location.search !== path)
      window.history.pushState(null, "", path);
    setCbUrl(new URLSearchParams(path.split("?")[1] ?? "").get("callbackUrl") ?? undefined);
    setRoute(pathToRoute(path));
    window.scrollTo({ top: 0 });
  };
  const go = (r: Route) => navigatePath(routeToPath(r));
  // Adapter for components that still emit prototype hash links
  // ("#/topic/x", "#/ml", "#/" for the dashboard).
  const goHash = (h: string) => {
    const path = h.replace(/^#/, "") || "/";
    go(pathToRoute(path === "/" ? "/dashboard" : path));
  };

  useEffect(() => {
    const onPop = () => {
      setCbUrl(new URLSearchParams(window.location.search).get("callbackUrl") ?? undefined);
      setRoute(pathToRoute(window.location.pathname));
      window.scrollTo({ top: 0 });
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const handleSignOut = (dest: string) => {
    setProfileOpen(false);
    setTutorOpen(false);
    if (guestMode) { navigatePath(dest); return; }
    void signOut({ callbackUrl: dest });
  };

  const progress = useQuery({
    queryKey: ["progress", user?.id],
    queryFn: () => api.getProgress({ sessionToken }),
    enabled: !!user,
  });
  const done = useMemo(() => new Set(progress.data?.doneIds ?? []), [progress.data]);

  const toggle = useMutation({
    mutationFn: (args: { conceptId: string; done: boolean }) =>
      api.setProgress({ sessionToken, ...args }),
    onMutate: async (args) => {
      await queryClient.cancelQueries({ queryKey: ["progress", user?.id] });
      const prev = queryClient.getQueryData<{ doneIds: string[] }>(["progress", user?.id]);
      queryClient.setQueryData<{ doneIds: string[] }>(["progress", user?.id], (old) => {
        const ids = new Set(old?.doneIds ?? []);
        if (args.done) ids.add(args.conceptId); else ids.delete(args.conceptId);
        return { doneIds: [...ids] };
      });
      return { prev };
    },
    onError: (_e, _args, context) => {
      if (context?.prev) queryClient.setQueryData(["progress", user?.id], context.prev);
      setNotice("Couldn't save your progress. Please try again.");
    },
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["progress", user?.id] }),
  });

  // Redirect flow: logged out -> landing/login; logged in -> dashboard.
  // A deep link opened while logged out is carried through sign-in as the
  // callbackUrl (see authPath), so the learner lands where they aimed.
  const publicRoute = route.kind === "landing" || route.kind === "login" || route.kind === "signup";
  const authPath = (mode: "login" | "signup") => {
    const dest = cbUrl ?? (!publicRoute ? routeToPath(route) : undefined);
    return `/${mode}${dest ? `?callbackUrl=${encodeURIComponent(dest)}` : ""}`;
  };
  const screen: Route = guestMode
    ? route
    : user
      ? (publicRoute ? { kind: "home" } : route)
      : (publicRoute ? route : { kind: "landing" });

  const activeTrack: TrackId | null =
    route.kind === "track" || route.kind === "module" || route.kind === "quiz" ? route.track
    : route.kind === "topic" ? (CONCEPT_BY_ID.get(route.id)?.track ?? null)
    : null;

  return (
    <div className={`min-h-screen bg-[var(--bg)] text-[var(--text)] ${activeTrack === "AI" ? "track-ai" : ""}`}>
      <div aria-hidden className="pt-safe" />
      <header className="sticky top-0 z-30 bg-[var(--bg)]/92 backdrop-blur border-b border-[var(--border)] pt-safe">
        <div className="max-w-[1240px] mx-auto px-4 sm:px-6 py-3 flex items-center gap-3">
          <button type="button" aria-label={user ? "Go to dashboard home" : "Go to landing page"}
            className="flex items-center gap-2.5 min-h-[44px] text-left"
            onClick={() => go(user ? { kind: "home" } : { kind: "landing" })}>
            <span aria-hidden className="grid place-items-center w-9 h-9 rounded-[10px] bg-[var(--stage)] text-[var(--viz-line)] font-mono2 font-semibold text-sm">∑</span>
            <span className="leading-none">
              <span className="font-display font-semibold text-base sm:text-lg block whitespace-nowrap">Concept Atlas</span>
              <span className="hidden sm:block text-[11px] font-mono2 uppercase tracking-[0.14em] text-[var(--dim)]">AI &amp; ML, visualized</span>
            </span>
          </button>
          {user ? (
          <nav aria-label="Tracks" className="ml-auto flex items-center gap-2">
            <button type="button" aria-current={screen.kind === "home" ? "page" : undefined}
              className="hidden sm:block px-4 py-2 rounded-full font-medium min-h-[40px] border"
              style={screen.kind === "home"
                ? { background: "var(--stage)", color: "#fff", borderColor: "transparent" }
                : { borderColor: "var(--border)", color: "var(--dim)" }}
              onClick={() => go({ kind: "home" })}>Dashboard</button>
            {(["ML", "AI"] as TrackId[]).map((t) => (
              <button key={t} type="button" aria-current={activeTrack === t ? "page" : undefined}
                className="px-3 sm:px-4 py-2 rounded-full font-medium min-h-[40px] border"
                style={activeTrack === t
                  ? { background: accent(t), color: "#fff", borderColor: "transparent" }
                  : { borderColor: "var(--border)", color: "var(--dim)" }}
                onClick={() => go({ kind: "track", track: t })}>
                {t}<span className="hidden md:inline"> · {TRACK_LABEL[t]}</span>
              </button>
            ))}
            <button type="button" onClick={() => setTutorOpen(true)}
              className="hidden sm:block px-3 sm:px-4 py-2 rounded-full font-semibold min-h-[40px] text-white card-hover"
              style={{ background: "var(--stage)" }}>
              ✦ AI Tutor
            </button>
            <div className="relative">
              <button type="button" aria-haspopup="menu" aria-expanded={profileOpen}
                aria-label={`Profile menu for ${user.name}`}
                onClick={() => setProfileOpen((v) => !v)}
                className="flex items-center gap-2 pl-1.5 pr-3 py-1.5 rounded-full border border-[var(--border)] bg-[var(--surface)] min-h-[44px] card-hover">
                {user.image ? (
                  // Google profile photo from the session.
                  // eslint-disable-next-line @next/next/no-img-element
                  <img src={user.image} alt="" width={32} height={32}
                    className="w-8 h-8 rounded-full object-cover" referrerPolicy="no-referrer" />
                ) : (
                  <span aria-hidden className="grid place-items-center w-8 h-8 rounded-full text-white font-semibold text-sm"
                    style={{ background: "var(--accent-ai)" }}>
                    {user.name.trim().charAt(0).toUpperCase() || "?"}
                  </span>
                )}
                <span className="hidden md:block font-medium max-w-[140px] truncate">{user.name}</span>
                <span aria-hidden className="text-[var(--dim)] text-xs">▾</span>
              </button>
              {profileOpen && (
                <div role="menu" aria-label="Profile"
                  className="absolute right-0 mt-2 w-[260px] rounded-2xl border border-[var(--border)] bg-[var(--surface)] shadow-xl p-4 z-40">
                  <p className="font-semibold leading-snug">{user.name}</p>
                  <p className="text-sm text-[var(--dim)] break-all">{user.email}</p>
                  <p className="font-mono2 text-[11px] uppercase tracking-[0.12em] text-[var(--dim)] mt-2">
                    {guestMode ? "Guest mode" : emailConfigured ? "Google / verified email account" : "Google account"}
                  </p>
                  <p className="text-xs text-[var(--dim)] leading-relaxed mt-2">
                    {guestMode
                      ? "Real Google sign-in activates once AUTH_SECRET, AUTH_GOOGLE_ID and AUTH_GOOGLE_SECRET are set. Until then, progress, quiz bests, tutor history and weak topics are saved in this browser only."
                      : mongoConfigured
                        ? "Progress, quiz bests, tutor history and weak topics are tracked for this profile only."
                        : "Progress, quiz bests, tutor history and weak topics are saved in this browser under your Google account, separate from other users on this device."}
                  </p>
                  <button type="button" role="menuitem" onClick={() => handleSignOut("/login")}
                    className="mt-4 w-full px-4 py-3 rounded-full border-2 font-semibold min-h-[48px] card-hover bg-[var(--surface)]"
                    style={{ borderColor: "var(--accent)", color: "var(--accent)" }}>
                    Switch user
                  </button>
                  <button type="button" role="menuitem" onClick={() => handleSignOut("/")}
                    className="mt-2 w-full px-4 py-3 rounded-full bg-[var(--stage)] text-white font-semibold min-h-[48px] card-hover">
                    Log out
                  </button>
                </div>
              )}
            </div>
          </nav>
          ) : (
          <nav aria-label="Account" className="ml-auto flex items-center gap-2">
            <button type="button" onClick={() => navigatePath(authPath("login"))}
              className="px-4 py-2.5 rounded-full font-semibold min-h-[44px] border border-[var(--border)] bg-[var(--surface)]">
              Log in
            </button>
            <button type="button" onClick={() => navigatePath(authPath("signup"))}
              className="px-4 py-2.5 rounded-full font-semibold min-h-[44px] text-white card-hover"
              style={{ background: "var(--accent)" }}>
              Sign up
            </button>
          </nav>
          )}
        </div>
      </header>

      <main key={routeToPath(screen) + (user?.id ?? "anon")} className="page-enter max-w-[1240px] mx-auto px-4 sm:px-6 py-6 sm:py-10 pb-20">
        {notice && (
          <p role="status" className="mb-5 rounded-2xl border border-[var(--border)] bg-[var(--surface)] px-5 py-3.5 font-medium shadow-sm">
            {notice}{" "}
            <button type="button" onClick={() => setNotice("")} aria-label="Dismiss message"
              className="underline underline-offset-2 text-[var(--dim)] font-normal ml-1">Dismiss</button>
          </p>
        )}
        {screen.kind === "landing" && (
          <LandingPage
            guestMode={guestMode}
            onLogin={() => navigatePath(authPath("login"))}
            onSignup={() => navigatePath(authPath("signup"))}
            onGuest={() => go({ kind: "home" })}
            onSampleTopic={(id) => guestMode
              ? navigatePath(`/topic/${id}`)
              : navigatePath(`/login?callbackUrl=${encodeURIComponent(`/topic/${id}`)}`)} />
        )}
        {(screen.kind === "login" || screen.kind === "signup") && (
          <AuthScreen mode={screen.kind}
            callbackUrl={cbUrl}
            guestMode={guestMode}
            googleConfigured={googleConfigured}
            emailConfigured={emailConfigured}
            mongoConfigured={mongoConfigured}
            missingAuthEnv={missingAuthEnv}
            onGuest={() => navigatePath(cbUrl ?? "/dashboard")}
            onMode={(m) => navigatePath(authPath(m))}
            onBack={() => go({ kind: "landing" })} />
        )}
        {user && screen.kind === "home" && <Dashboard sessionToken={sessionToken} done={done} go={go} onTutor={() => setTutorOpen(true)} />}
        {user && screen.kind === "track" && <TrackPage track={screen.track} done={done} go={go} onTutor={() => setTutorOpen(true)} />}
        {user && screen.kind === "quiz" && <QuizPage key={routeToPath(screen)} sessionToken={sessionToken} track={screen.track} initialSection={screen.section} goHash={goHash} />}
        {user && screen.kind === "how" && <HowIndex goHash={goHash} />}
        {user && screen.kind === "howExplorer" && screen.id === "neural-playground" && (
          <NeuralPlayground goHash={goHash} />
        )}
        {user && screen.kind === "howExplorer" && screen.id !== "neural-playground" && (() => {
          const explorer = EXPLORERS.find((e) => e.id === screen.id);
          return explorer ? <HowExplorer explorer={explorer} goHash={goHash} /> : <p>Explorer not found.</p>;
        })()}
        {user && screen.kind === "module" && <ModulePage track={screen.track} moduleId={screen.moduleId} done={done} go={go} />}
        {user && screen.kind === "topic" && (() => {
          const concept = CONCEPT_BY_ID.get(screen.id);
          if (!concept) return <p>Subtopic not found.</p>;
          return <TopicPage sessionToken={sessionToken} concept={concept} done={done.has(concept.id)} go={go}
            onToggle={(d) => toggle.mutate({ conceptId: concept.id, done: d })} />;
        })()}
      </main>

      {user && <button type="button" onClick={() => setTutorOpen(true)} aria-label="Open AI tutor"
        className="fixed right-4 bottom-safe-offset-4 z-40 px-5 py-3.5 rounded-full text-white font-semibold shadow-2xl min-h-[52px] card-hover"
        style={{ background: activeTrack === "AI" ? "var(--accent-ai)" : "var(--accent)" }}>
        ✦ Ask AI Tutor
      </button>}
      {user && <TutorPanel sessionToken={sessionToken} open={tutorOpen} onClose={() => setTutorOpen(false)} done={done}
        goHash={goHash}
        context={tutorContext(screen)} />}
    </div>
  );
}

function tutorContext(route: Route): TutorContext {
  if (route.kind === "topic") {
    const c = CONCEPT_BY_ID.get(route.id);
    const mod = c ? MODULE_BY_ID.get(c.moduleId) : undefined;
    return { track: c?.track ?? null, topicId: route.id, sectionId: c?.moduleId ?? null,
      screenLabel: c ? `${c.track} · Section ${c.moduleId} ${mod?.title ?? ""} · ${c.title}` : "Topic" };
  }
  if (route.kind === "module") {
    const mod = MODULE_BY_ID.get(route.moduleId);
    return { track: route.track, topicId: null, sectionId: route.moduleId,
      screenLabel: `${route.track} · Section ${route.moduleId} ${mod?.title ?? ""}` };
  }
  if (route.kind === "track") return { track: route.track, topicId: null, sectionId: null, screenLabel: TRACK_LABEL[route.track] };
  if (route.kind === "quiz") return { track: route.track, topicId: null, sectionId: null, screenLabel: `${route.track} Quiz` };
  if (route.kind === "how") return { track: null, topicId: null, sectionId: null, screenLabel: "How Things Work" };
  if (route.kind === "howExplorer") { const ex = EXPLORERS.find((e) => e.id === route.id); return { track: ex?.track ?? "AI", topicId: null, sectionId: null, screenLabel: ex?.title ?? "How Things Work" }; }
  return { track: null, topicId: null, sectionId: null, screenLabel: "Dashboard" };
}

/* ---------------- shared ---------------- */

function ProgressBar({ doneCount, total, track, label }: { doneCount: number; total: number; track: TrackId; label?: string }) {
  const pct = total ? Math.round((doneCount / total) * 100) : 0;
  return (
    <div>
      <div className="flex justify-between text-xs text-[var(--dim)] font-mono2">
        <span>{label ?? `${doneCount}/${total} concepts done`}</span><span>{pct}%</span>
      </div>
      <div className="h-2 rounded-full bg-[var(--surface2)] mt-1.5 overflow-hidden" role="progressbar"
        aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100} aria-label={`${TRACK_LABEL[track]} progress`}>
        <div className="h-2 rounded-full progress-fill" style={{ width: `${pct}%`, background: accent(track) }} />
      </div>
    </div>
  );
}

function StatusBadge({ concept, done }: { concept: Concept; done: Set<string> }) {
  if (done.has(concept.id))
    return <span className="badge" style={{ color: accent(concept.track), borderColor: accent(concept.track) }}>✓ Done</span>;
  if (BUILT_IDS.has(concept.id))
    return <span className="badge badge-live" style={{ background: accent(concept.track) }}>● Interactive</span>;
  return <span className="badge text-[var(--dim)] border-[var(--border)]">○ Upcoming</span>;
}

function Breadcrumb({ items }: { items: { label: string; onClick?: () => void }[] }) {
  return (
    <nav aria-label="Breadcrumb" className="flex flex-wrap items-center gap-1.5 text-sm text-[var(--dim)]">
      {items.map((it, i) => (
        <span key={i} className="flex items-center gap-1.5">
          {i > 0 && <span aria-hidden>/</span>}
          {it.onClick ? (
            <button type="button" onClick={it.onClick} className="underline-offset-2 hover:underline min-h-[36px] px-1 font-medium text-[var(--text)]">{it.label}</button>
          ) : <span aria-current="page" className="px-1 font-medium">{it.label}</span>}
        </span>
      ))}
    </nav>
  );
}

function SearchBox({ scope, go }: { scope: TrackId | "ALL"; go: (r: Route) => void }) {
  const [query, setQuery] = useState("");
  const q = query.trim().toLowerCase();
  const pool = scope === "ALL" ? ALL_CONCEPTS : ALL_CONCEPTS.filter((c) => c.track === scope);
  const results = q ? pool.filter((c) => c.title.toLowerCase().includes(q)).slice(0, 8) : [];
  return (
    <div className="relative">
      <label className="block">
        <span className="sr-only">{scope === "ALL" ? `Search all ${ALL_CONCEPTS.length} concepts` : `Search ${TRACK_LABEL[scope]} concepts`}</span>
        <input type="search" value={query} onChange={(e) => setQuery(e.target.value)}
          placeholder={scope === "ALL" ? `Search ${ALL_CONCEPTS.length} concepts — “attention”, “token”, “k-means”…` : `Search ${scope} subtopics…`}
          className="w-full rounded-full border border-[var(--border)] bg-[var(--surface)] px-5 py-3 text-base min-h-[52px] shadow-sm" />
      </label>
      {q && (
        <div className="absolute z-20 left-0 right-0 mt-2 rounded-2xl border border-[var(--border)] bg-[var(--surface)] shadow-xl overflow-hidden">
          {results.length === 0 ? (
            <p className="px-5 py-4 text-sm text-[var(--dim)]">No concept matches “{query.trim()}”. Try a shorter word.</p>
          ) : (
            <ul className="divide-y divide-[var(--border)]">
              {results.map((c) => (
                <li key={c.id}>
                  <button type="button" onClick={() => go({ kind: "topic", id: c.id })}
                    className="w-full text-left px-5 py-3 flex items-center gap-3 min-h-[48px] hover:bg-[var(--surface2)]">
                    <span className="font-mono2 text-xs shrink-0 px-2 py-0.5 rounded-full text-white" style={{ background: accent(c.track) }}>{c.moduleId}</span>
                    <span className="flex-1 min-w-0 font-medium">{c.title}</span>
                    <span className="text-xs text-[var(--dim)] font-mono2 shrink-0">{BUILT_IDS.has(c.id) ? "● interactive" : "upcoming"}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}

/* ---------------- animated mini-visuals ---------------- */

const CHIP_COLORS = ["#2dd4bf", "#f2c14e", "#a79bff", "#f472b6", "#7dd3fc", "#a3e635"];

function HeroVisual() {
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

function TrackMiniViz({ track }: { track: TrackId }) {
  if (track === "ML") {
    const pts: [number, number][] = [[40, 105], [85, 88], [130, 92], [175, 62], [220, 55], [265, 34], [310, 28]];
    return (
      <svg viewBox="0 0 350 130" className="w-full h-auto" aria-hidden>
        {[25, 60, 95].map((y) => <line key={y} x1={15} x2={335} y1={y} y2={y} stroke="rgba(255,255,255,0.12)" />)}
        {pts.map(([x, y], i) => (
          <line key={`r${i}`} x1={x} x2={x} y1={y} y2={118 - x * 0.28} stroke="#f472b6" strokeDasharray="3 3" opacity={0.8} />
        ))}
        <line x1={20} y1={112} x2={330} y2={26} stroke="#f2c14e" strokeWidth={3.5} strokeLinecap="round" className="fit-line" />
        {pts.map(([x, y], i) => (
          <circle key={i} cx={x} cy={y} r={6.5} fill="#2dd4bf" stroke="#101826" strokeWidth={2} className="pulse-node" style={{ animationDelay: `${i * 0.3}s` }} />
        ))}
      </svg>
    );
  }
  const words = ["The", "animal", "crossed", "because", "it", "was", "tired"];
  const weights = [8, 55, 10, 6, 4, 7, 10];
  return (
    <div aria-hidden className="py-1">
      <div className="flex flex-wrap gap-1.5">
        {words.map((w, i) => (
          <span key={w} className="font-mono2 text-[13px] px-2 py-1 rounded-md token-chip"
            style={{
              animationDelay: `${i * 0.4}s`,
              background: w === "it" ? "#f2c14e" : `rgba(167,155,255,${0.1 + (weights[i] ?? 0) / 70})`,
              color: w === "it" ? "#101826" : "#eef0f3",
              fontWeight: w === "it" ? 700 : 400,
            }}>{w}</span>
        ))}
      </div>
      <div className="mt-3.5 space-y-1.5">
        {words.slice(0, 4).map((w, i) => (
          <div key={w} className="flex items-center gap-2">
            <span className="font-mono2 text-[11px] w-16 text-right text-white/60">{w}</span>
            <div className="flex-1 h-2.5 rounded-full bg-white/10 overflow-hidden">
              <div className="h-2.5 rounded-full attn-bar" style={{ width: `${weights[i]}%`, background: i === 1 ? "#f2c14e" : "#a79bff", animationDelay: `${i * 0.35}s` }} />
            </div>
            <span className="font-mono2 text-[11px] w-9 text-white/70">{weights[i]}%</span>
          </div>
        ))}
      </div>
      <p className="font-mono2 text-[11px] text-white/50 mt-2.5">“it” attends to “animal” → 55%</p>
    </div>
  );
}

/* ---------------- SCREEN 1: dashboard (intro + ML card + AI card only) ---------------- */

function Dashboard({ sessionToken, done, go, onTutor }: { sessionToken: string; done: Set<string>; go: (r: Route) => void; onTutor: () => void }) {
  const totalDone = ALL_CONCEPTS.filter((c) => done.has(c.id)).length;
  const nextUp = Object.values(CONTENT).map((c) => CONCEPT_BY_ID.get(c.id)).find((c) => c && !done.has(c.id));
  return (
    <div>
      <div className="grid lg:grid-cols-2 gap-8 lg:gap-12 items-center">
        <div>
          <p className="font-mono2 text-xs uppercase tracking-[0.18em] text-[var(--accent)]">
            {ALL_CONCEPTS.length} atomic subtopics · 2 tracks · {MODULES.length} sections
          </p>
          <h1 className="font-display text-[42px] sm:text-6xl font-semibold leading-[1.05] mt-3">
            Every AI &amp; ML concept, one visual at a time.
          </h1>
          <p className="text-lg text-[var(--dim)] leading-relaxed mt-4 max-w-[540px]">
            A structured platform, screen by screen: pick a track below, open a section of topics, then enter a single
            subtopic like <strong className="text-[var(--text)]">Token</strong> or{" "}
            <strong className="text-[var(--text)]">Gradient Descent</strong> and learn it by playing with an
            animated visualization, a step-by-step dry run, code, and a quiz.
          </p>
          <div className="mt-6 max-w-[540px]"><SearchBox scope="ALL" go={go} /></div>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-3 mt-6">
            <span className="font-mono2 text-sm"><strong className="text-xl font-display">{ALL_CONCEPTS.length}</strong> <span className="text-[var(--dim)]">concepts</span></span>
            <span className="font-mono2 text-sm"><strong className="text-xl font-display">{BUILT_IDS.size}</strong> <span className="text-[var(--dim)]">interactive now</span></span>
            <span className="font-mono2 text-sm"><strong className="text-xl font-display">{totalDone}</strong> <span className="text-[var(--dim)]">done by you</span></span>
            {nextUp && (
              <button type="button" onClick={() => go({ kind: "topic", id: nextUp.id })}
                className="inline-flex items-center gap-2 px-5 py-3 rounded-full bg-[var(--stage)] text-white font-medium min-h-[48px] card-hover">
                {totalDone > 0 ? "Continue learning" : "Start learning"}: {nextUp.title} <span aria-hidden>→</span>
              </button>
            )}
          </div>
        </div>
        <HeroVisual />
      </div>

      <h2 className="font-display text-3xl font-semibold mt-14">Choose your track</h2>
      <p className="text-[var(--dim)] mt-1">Two separate, structured paths. Open one to explore its sections, each holding its subtopics.</p>
      <div className="grid md:grid-cols-2 gap-5 mt-6">
        {(["ML", "AI"] as TrackId[]).map((t) => {
          const concepts = ALL_CONCEPTS.filter((c) => c.track === t);
          const mods = MODULES.filter((m) => m.track === t);
          const doneCount = concepts.filter((c) => done.has(c.id)).length;
          const live = concepts.filter((c) => BUILT_IDS.has(c.id)).length;
          return (
            <article key={t} className="track-card rounded-3xl border border-[var(--border)] bg-[var(--surface)] overflow-hidden shadow-sm">
              <div className="bg-[var(--stage)] text-[var(--stage-text)] px-6 pt-6 pb-5">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <p className="font-mono2 text-[11px] uppercase tracking-[0.18em]" style={{ color: t === "ML" ? "#2dd4bf" : "#a79bff" }}>
                      {t} track · {mods[0]?.id} → {mods[mods.length - 1]?.id}
                    </p>
                    <h3 className="font-display text-[32px] font-semibold leading-tight mt-1">{TRACK_LABEL[t]}</h3>
                    <p className="text-white/65 mt-0.5">{TRACK_INTRO[t].tagline}</p>
                  </div>
                  <span aria-hidden className="font-display text-5xl font-semibold opacity-25 leading-none">{t}</span>
                </div>
                <div className="mt-4"><TrackMiniViz track={t} /></div>
              </div>
              <div className="p-6">
                <p className="leading-relaxed text-[15px] text-[var(--dim)]">{TRACK_INTRO[t].intro}</p>
                <ul className="mt-4 grid sm:grid-cols-2 gap-x-4 gap-y-1.5 text-sm">
                  {TRACK_INTRO[t].outcomes.map((o) => (
                    <li key={o} className="flex gap-2"><span aria-hidden style={{ color: accent(t) }}>✓</span><span>{o}</span></li>
                  ))}
                </ul>
                <div className="flex flex-wrap gap-x-5 gap-y-1 mt-5 font-mono2 text-sm">
                  <span><strong>{concepts.length}</strong> <span className="text-[var(--dim)]">concepts</span></span>
                  <span><strong>{mods.length}</strong> <span className="text-[var(--dim)]">sections</span></span>
                  <span><strong>{live}</strong> <span className="text-[var(--dim)]">interactive now</span></span>
                </div>
                <div className="mt-4"><ProgressBar doneCount={doneCount} total={concepts.length} track={t} /></div>
                <button type="button" aria-label={`Explore ${TRACK_LABEL[t]}`}
                  onClick={() => go({ kind: "track", track: t })}
                  className="mt-5 w-full px-5 py-3.5 rounded-full text-white font-semibold text-base min-h-[52px] card-hover"
                  style={{ background: accent(t) }}>
                  Explore {TRACK_LABEL[t]} →
                </button>
                <button type="button" aria-label={`Open ${t} Quiz page`}
                  onClick={() => go({ kind: "quiz", track: t })}
                  className="mt-3 w-full px-5 py-3 rounded-full font-semibold min-h-[48px] border-2 card-hover bg-[var(--surface)]"
                  style={{ borderColor: accent(t), color: accent(t) }}>
                  📝 {t} Quiz — test yourself →
                </button>
              </div>
            </article>
          );
        })}
      </div>

      <WeakTopicsSection sessionToken={sessionToken} go={go} onTutor={onTutor} />

      <section className="mt-12">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="font-mono2 text-xs uppercase tracking-[0.18em] text-[var(--accent-ai)]">Dynamic architecture diagrams</p>
            <h2 className="font-display text-3xl font-semibold mt-1.5">How Things Work</h2>
            <p className="text-[var(--dim)] mt-1 max-w-[620px]">Whole ML and AI systems in layered 3D — training pipelines, boosting, recommenders, transformers, diffusion, LLM serving. Zoom, rotate, click each layer, play the data flow.</p>
          </div>
          <button type="button" onClick={() => go({ kind: "how" })}
            className="px-6 py-3.5 rounded-full text-white font-semibold min-h-[52px] card-hover" style={{ background: "var(--accent-ai)" }}>
            Open all {EXPLORERS.length + 1} explorers →
          </button>
        </div>
        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4 mt-6">
          <button type="button" onClick={() => go({ kind: "howExplorer", id: "neural-playground" })}
            aria-label="Open explorer: How a Neural Network Learns (playground)"
            className="topic-card text-left rounded-3xl border border-[var(--border)] bg-[var(--surface)] overflow-hidden shadow-sm">
            <span className="block bg-[var(--stage)] px-5 pt-5 pb-4" aria-hidden>
              <span className="flex items-end gap-1.5 h-[72px]">
                {[0.25, 0.4, 0.35, 0.6, 0.55, 0.8, 0.7, 0.95].map((h, i) => (
                  <span key={i} className="flex-1 rounded-t-md token-chip"
                    style={{ height: `${h * 100}%`, background: i % 2 ? "#f472b6" : "#2dd4bf", animationDelay: `${i * 0.15}s` }} />
                ))}
              </span>
              <span className="font-mono2 text-[11px] uppercase tracking-[0.16em] block mt-3 text-[#f2c14e]">Live training playground</span>
            </span>
            <span className="block p-5">
              <span className="font-display text-[21px] font-semibold leading-snug block">How a Neural Network Learns</span>
              <span className="text-sm text-[var(--dim)] leading-snug block mt-1.5">Train a real MLP in-browser: XOR, features x₁²/x₂², hidden layers 5,2, live decision boundary.</span>
              <span className="font-medium text-sm block mt-3 text-[var(--accent-ai)]">Open playground →</span>
            </span>
          </button>
          {EXPLORERS.filter((e) => ["ml-lifecycle", "transformer", "gradient-boosting", "rag", "diffusion"].includes(e.id)).map((e) => (
            <button key={e.id} type="button" onClick={() => go({ kind: "howExplorer", id: e.id })}
              aria-label={`Open explorer: ${e.title}`}
              className="topic-card text-left rounded-3xl border border-[var(--border)] bg-[var(--surface)] overflow-hidden shadow-sm">
              <span className="block bg-[var(--stage)] px-5 pt-5 pb-4" aria-hidden>
                <span className="flex flex-col-reverse gap-1">
                  {e.layers.slice(0, 6).map((l, i) => (
                    <span key={l.name} className="block h-3.5 rounded-md token-chip"
                      style={{ background: l.color, opacity: 0.35 + (i / 6) * 0.65, width: `${100 - i * 7}%`, animationDelay: `${i * 0.18}s` }} />
                  ))}
                </span>
                <span className="font-mono2 text-[11px] uppercase tracking-[0.16em] block mt-3" style={{ color: e.accent }}>
                  {e.track} · {e.layers.length} layers · 3D explorer
                </span>
              </span>
              <span className="block p-5">
                <span className="font-display text-[21px] font-semibold leading-snug block">{e.title}</span>
                <span className="text-sm text-[var(--dim)] leading-snug block mt-1.5">{e.tagline}</span>
                <span className="font-medium text-sm block mt-3" style={{ color: e.accent }}>Explore layers →</span>
              </span>
            </button>
          ))}
        </div>
      </section>

      <section className="mt-12 rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-6 sm:p-8 shadow-xl">
        <div className="grid md:grid-cols-[1fr_auto] gap-6 items-center">
          <div>
            <p className="font-mono2 text-xs uppercase tracking-[0.18em] text-[#f2c14e]">✦ Interactive AI tutor</p>
            <h2 className="font-display text-3xl font-semibold mt-2">Stuck on a concept? Ask the tutor.</h2>
            <p className="text-white/70 leading-relaxed mt-2 max-w-[600px]">
              The platform AI tutor knows which track, section and subtopic you're on. Ask a doubt,
              get a simpler explanation or a real example, take an interview question, or get quizzed —
              every answer grounded in this platform's course content, with links to the exact topic pages.
            </p>
          </div>
          <button type="button" onClick={onTutor}
            className="px-7 py-4 rounded-full bg-[#f2c14e] text-[#101826] font-bold text-base min-h-[56px] card-hover">
            ✦ Open AI Tutor
          </button>
        </div>
        <div className="grid sm:grid-cols-2 gap-3 mt-6">
          {(["ML", "AI"] as TrackId[]).map((t) => (
            <button key={t} type="button" onClick={() => go({ kind: "quiz", track: t })}
              aria-label={`Open dedicated ${t} quiz page`}
              className="text-left rounded-2xl border border-white/20 p-5 card-hover min-h-[88px]">
              <span className="font-mono2 text-xs uppercase tracking-[0.16em]" style={{ color: t === "ML" ? "#2dd4bf" : "#a79bff" }}>
                Dedicated quiz page
              </span>
              <span className="font-display text-2xl font-semibold block mt-1">{t} Quiz →</span>
              <span className="text-white/60 text-sm">Mixed {t} quiz or section-by-section, with instant feedback.</span>
            </button>
          ))}
        </div>
      </section>

      <p className="text-center text-sm text-[var(--dim)] mt-10 font-mono2">
        Dashboard → Track → Section → Subtopic · one screen at a time, in prerequisite order
      </p>
    </div>
  );
}

/* ---------------- weak topics (quiz mistakes + repeated tutor doubts) ---------------- */

function WeakTopicsSection({ sessionToken, go, onTutor }: { sessionToken: string; go: (r: Route) => void; onTutor: () => void }) {
  const weakQuery = useQuery({ queryKey: ["weak-topics", sessionToken], queryFn: () => api.getWeakTopics({ sessionToken }) });
  const items = (weakQuery.data?.items ?? [])
    .map((w) => ({ ...w, concept: CONCEPT_BY_ID.get(w.topicId) }))
    .filter((w) => w.concept);
  return (
    <section className="mt-12" aria-label="Revise your weak topics">
      <p className="font-mono2 text-xs uppercase tracking-[0.18em] text-[#b42318]">Personalized revision</p>
      <h2 className="font-display text-3xl font-semibold mt-1.5">Revise your weak topics</h2>
      {weakQuery.isLoading ? (
        <p className="text-[var(--dim)] mt-3">Checking your quiz answers and tutor doubts…</p>
      ) : items.length === 0 ? (
        <div className="mt-4 rounded-3xl border border-dashed border-[var(--border)] bg-[var(--surface)] p-6">
          <p className="leading-relaxed">
            <strong>No weak topics yet.</strong> Answer quiz questions or ask the AI tutor doubts —
            topics you miss in quizzes, or ask about repeatedly, will appear here with the reason,
            so you know exactly what to revise. Your history is stored only in this platform's
            database and can be cleared anytime from the tutor panel.
          </p>
          <div className="flex flex-wrap gap-3 mt-4">
            <button type="button" onClick={() => go({ kind: "quiz", track: "ML" })}
              className="px-5 py-3 rounded-full text-white font-semibold min-h-[48px] card-hover" style={{ background: "var(--accent)" }}>
              Take the ML Quiz
            </button>
            <button type="button" onClick={onTutor}
              className="px-5 py-3 rounded-full border-2 font-semibold min-h-[48px] card-hover bg-[var(--surface)]"
              style={{ borderColor: "var(--accent-ai)", color: "var(--accent-ai)" }}>
              ✦ Ask the AI Tutor
            </button>
          </div>
        </div>
      ) : (
        <>
          <p className="text-[var(--dim)] mt-1">
            Spotted from your quiz mistakes and repeated tutor doubts, strongest signal first.
            Stored only in this platform's database — clear tutor history anytime from the tutor panel.
          </p>
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4 mt-5">
            {items.map((w) => {
              const c = w.concept as Concept;
              const reasons = [
                w.wrong > 0 ? `${w.wrong} quiz mistake${w.wrong > 1 ? "s" : ""}` : null,
                w.doubts >= 2 ? `asked tutor ${w.doubts} times` : w.doubts === 1 ? "asked tutor once" : null,
                w.correct > 0 ? `${w.correct} correct since` : null,
              ].filter(Boolean) as string[];
              return (
                <article key={w.topicId} className="topic-card rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-5 shadow-sm flex flex-col"
                  style={{ boxShadow: `inset 0 4px 0 ${accent(c.track)}` }}>
                  <p className="font-mono2 text-xs" style={{ color: accent(c.track) }}>
                    {c.track} · {c.moduleId} {MODULE_BY_ID.get(c.moduleId)?.title}
                  </p>
                  <h3 className="font-display text-[22px] font-semibold leading-snug mt-1.5">{c.title}</h3>
                  <div className="flex flex-wrap gap-1.5 mt-3">
                    {reasons.map((r) => (
                      <span key={r} className="badge border-[var(--border)] text-[var(--dim)]">{r}</span>
                    ))}
                    <span className="badge" style={{ color: "#b42318", borderColor: "#b42318" }}>weakness {w.score}</span>
                  </div>
                  <p className="text-xs text-[var(--dim)] font-mono2 mt-3">
                    last seen {new Date(w.lastSeen).toLocaleDateString(undefined, { day: "numeric", month: "short" })}
                  </p>
                  <div className="flex flex-wrap gap-2 pt-4 mt-auto">
                    <button type="button" onClick={() => go({ kind: "topic", id: c.id })}
                      aria-label={`Revise weak topic ${c.title}`}
                      className="px-4 py-2.5 rounded-full text-white font-semibold text-sm min-h-[44px] card-hover"
                      style={{ background: accent(c.track) }}>
                      Revise topic →
                    </button>
                    <button type="button" onClick={() => go({ kind: "quiz", track: c.track, section: c.moduleId })}
                      aria-label={`Take ${c.moduleId} section quiz to retest ${c.title}`}
                      className="px-4 py-2.5 rounded-full border-2 font-semibold text-sm min-h-[44px] card-hover bg-[var(--surface)]"
                      style={{ borderColor: accent(c.track), color: accent(c.track) }}>
                      Section quiz
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </>
      )}
    </section>
  );
}

/* ---------------- SCREEN 2: track (only this track's modules) ---------------- */

function TrackPage({ track, done, go, onTutor }: { track: TrackId; done: Set<string>; go: (r: Route) => void; onTutor: () => void }) {
  const concepts = ALL_CONCEPTS.filter((c) => c.track === track);
  const mods = MODULES.filter((m) => m.track === track);
  const doneCount = concepts.filter((c) => done.has(c.id)).length;
  const firstLive = concepts.find((c) => CANONICAL[c.id] === c.id && !done.has(c.id));
  return (
    <div>
      <Breadcrumb items={[{ label: "Dashboard", onClick: () => go({ kind: "home" }) }, { label: TRACK_LABEL[track] }]} />
      <div className="grid lg:grid-cols-[1fr_380px] gap-6 mt-4 items-stretch">
        <section className="rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-6 sm:p-8 shadow-sm"
          style={{ boxShadow: `inset 0 4px 0 ${accent(track)}` }}>
          <p className="font-mono2 text-xs uppercase tracking-[0.18em]" style={{ color: accent(track) }}>
            {track} track · {concepts.length} concepts · {mods.length} sections
          </p>
          <h1 className="font-display text-4xl sm:text-5xl font-semibold leading-[1.08] mt-2">{TRACK_LABEL[track]}</h1>
          <p className="text-[var(--dim)] leading-relaxed mt-3 max-w-[620px]">{TRACK_INTRO[track].intro}</p>
          <div className="max-w-[460px] mt-6"><ProgressBar doneCount={doneCount} total={concepts.length} track={track} /></div>
          {firstLive && (
            <button type="button" onClick={() => go({ kind: "topic", id: firstLive.id })}
              className="mt-5 px-5 py-3 rounded-full text-white font-medium min-h-[48px] card-hover" style={{ background: accent(track) }}>
              {doneCount > 0 ? "Continue" : "Start"} with {firstLive.title} →
            </button>
          )}
        </section>
        <div className="rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-6 flex flex-col justify-center shadow-sm">
          <p className="font-mono2 text-[11px] uppercase tracking-[0.18em] text-white/50 mb-3">
            {track === "ML" ? "Fitting a line to data" : "Attention inside a sentence"}
          </p>
          <TrackMiniViz track={track} />
        </div>
      </div>

      <div className="mt-8 flex flex-wrap items-center gap-3">
        <div className="flex-1 min-w-[240px] max-w-[560px]"><SearchBox scope={track} go={go} /></div>
        <button type="button" onClick={() => go({ kind: "quiz", track })}
          aria-label={`Open ${track} Quiz page`}
          className="px-6 py-3.5 rounded-full text-white font-semibold min-h-[52px] card-hover" style={{ background: accent(track) }}>
          📝 {track} Quiz →
        </button>
        <button type="button" onClick={onTutor}
          className="px-6 py-3.5 rounded-full font-semibold min-h-[52px] border-2 card-hover bg-[var(--surface)]"
          style={{ borderColor: accent(track), color: accent(track) }}>
          ✦ Ask AI Tutor
        </button>
      </div>

      <h2 className="font-display text-3xl font-semibold mt-10">{track} sections, in learning order</h2>
      <p className="text-[var(--dim)] mt-1">Each section groups related subtopics. Open a section to see only its subtopics; each subtopic then opens its own dedicated topic page.</p>
      <ol className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4 mt-6 list-none p-0">
        {mods.map((m, i) => {
          const mDone = m.concepts.filter((c) => done.has(c.id)).length;
          const mLive = m.concepts.filter((c) => BUILT_IDS.has(c.id)).length;
          return (
            <li key={m.id}>
              <button type="button" aria-label={`Open section ${m.id} ${m.title}`}
                onClick={() => go({ kind: "module", track, moduleId: m.id })}
                className="topic-card w-full h-full text-left rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 flex flex-col min-h-[190px]">
                <span className="flex items-center justify-between">
                  <span className="font-mono2 text-sm font-semibold" style={{ color: accent(track) }}>{m.id}</span>
                  <span className="font-mono2 text-xs text-[var(--dim)]">step {i + 1} of {mods.length}</span>
                </span>
                <span className="font-display text-[22px] font-semibold leading-snug mt-2">{m.title}</span>
                <span className="text-sm text-[var(--dim)] leading-snug mt-1.5 flex-1">{MODULE_INTRO[m.id]}</span>
                <span className="flex flex-wrap gap-x-4 gap-y-1 font-mono2 text-xs mt-4">
                  <span>{m.concepts.length} subtopics</span>
                  {mLive > 0 && <span style={{ color: accent(track) }}>● {mLive} interactive</span>}
                  <span className="text-[var(--dim)]">{mDone} done</span>
                </span>
                <span className="block mt-3"><ProgressBar doneCount={mDone} total={m.concepts.length} track={track} label="" /></span>
                <span className="font-medium text-sm mt-3" style={{ color: accent(track) }}>Open section →</span>
              </button>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

/* ---------------- SCREEN 3: module (only this module's topics) ---------------- */

function ModulePage({ track, moduleId, done, go }: { track: TrackId; moduleId: string; done: Set<string>; go: (r: Route) => void }) {
  const mod = MODULE_BY_ID.get(moduleId);
  const [filter, setFilter] = useState<"all" | "live" | "upcoming" | "done">("all");
  if (!mod) return <p>Section not found.</p>;
  const mods = MODULES.filter((m) => m.track === track);
  const pos = mods.findIndex((m) => m.id === moduleId);
  const prevMod = pos > 0 ? mods[pos - 1] : undefined;
  const nextMod = pos < mods.length - 1 ? mods[pos + 1] : undefined;
  const doneCount = mod.concepts.filter((c) => done.has(c.id)).length;
  const shown = mod.concepts.filter((c) =>
    filter === "all" ? true
    : filter === "live" ? BUILT_IDS.has(c.id)
    : filter === "done" ? done.has(c.id)
    : !BUILT_IDS.has(c.id));

  return (
    <div>
      <Breadcrumb items={[
        { label: "Dashboard", onClick: () => go({ kind: "home" }) },
        { label: TRACK_LABEL[track], onClick: () => go({ kind: "track", track }) },
        { label: `Section: ${mod.title} (${mod.id})` },
      ]} />
      <section className="rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-6 sm:p-8 mt-4 shadow-sm"
        style={{ boxShadow: `inset 0 4px 0 ${accent(track)}` }}>
        <p className="font-mono2 text-xs uppercase tracking-[0.18em]" style={{ color: accent(track) }}>
          {track} · Section {pos + 1} of {mods.length} · {mod.id}
        </p>
        <h1 className="font-display text-4xl sm:text-[44px] font-semibold leading-[1.1] mt-2">{mod.title}</h1>
        <p className="text-[var(--dim)] leading-relaxed mt-3 max-w-[640px]">{MODULE_INTRO[mod.id]}</p>
        <div className="max-w-[460px] mt-5"><ProgressBar doneCount={doneCount} total={mod.concepts.length} track={track} /></div>
      </section>

      <div className="flex flex-wrap gap-2 mt-7" role="group" aria-label="Filter subtopics">
        {([["all", `All ${mod.concepts.length}`], ["live", "● Interactive"], ["upcoming", "○ Upcoming"], ["done", "✓ Done"]] as const).map(([f, label]) => (
          <button key={f} type="button" aria-pressed={filter === f} onClick={() => setFilter(f)}
            className="px-4 py-2 rounded-full border font-medium min-h-[40px]"
            style={filter === f
              ? { background: accent(track), color: "#fff", borderColor: "transparent" }
              : { borderColor: "var(--border)", color: "var(--dim)" }}>{label}</button>
        ))}
      </div>

      {shown.length === 0 ? (
        <p className="text-[var(--dim)] mt-8">No subtopics in this filter yet{filter === "done" ? " — mark a subtopic done and it will appear here." : "."}</p>
      ) : (
        <ol className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4 mt-5 list-none p-0">
          {shown.map((c) => {
            const canonical = CANONICAL[c.id];
            const tagline = canonical ? CONTENT[canonical]?.tagline : undefined;
            return (
              <li key={c.id}>
                <button type="button" aria-label={`Enter subtopic ${c.title}`}
                  onClick={() => go({ kind: "topic", id: c.id })}
                  className="topic-card w-full h-full text-left rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 flex flex-col min-h-[150px]">
                  <span className="flex items-center justify-between gap-2">
                    <span className="font-mono2 text-xs text-[var(--dim)]">subtopic {c.index + 1}</span>
                    <StatusBadge concept={c} done={done} />
                  </span>
                  <span className="font-display text-xl font-semibold leading-snug mt-2.5">{c.title}</span>
                  {tagline && <span className="text-sm text-[var(--dim)] leading-snug mt-1 flex-1">{tagline}</span>}
                  <span className="font-medium text-sm mt-3" style={{ color: accent(track) }}>
                    {BUILT_IDS.has(c.id) ? "Enter subtopic — play the visualization →" : "View subtopic →"}
                  </span>
                </button>
              </li>
            );
          })}
        </ol>
      )}

      <nav aria-label="Previous and next section" className="mt-10 grid grid-cols-2 gap-3">
        {prevMod ? (
          <button type="button" onClick={() => go({ kind: "module", track, moduleId: prevMod.id })}
            className="text-left rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 min-h-[64px] topic-card">
            <span className="block text-xs text-[var(--dim)] font-mono2">← Previous section · {prevMod.id}</span>
            <span className="block font-medium mt-1">{prevMod.title}</span>
          </button>
        ) : <span />}
        {nextMod && (
          <button type="button" onClick={() => go({ kind: "module", track, moduleId: nextMod.id })}
            className="text-right rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 min-h-[64px] topic-card">
            <span className="block text-xs text-[var(--dim)] font-mono2">Next section · {nextMod.id} →</span>
            <span className="block font-medium mt-1">{nextMod.title}</span>
          </button>
        )}
      </nav>
    </div>
  );
}

/* ---------------- SCREEN 4: topic (only this one topic) ---------------- */

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="mt-6 rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-5 sm:p-7 shadow-sm">
      <h2 className="font-mono2 text-xs uppercase tracking-[0.18em] text-[var(--dim)]">{title}</h2>
      <div className="mt-3.5">{children}</div>
    </section>
  );
}

function QuizBlock({ sessionToken, content }: { sessionToken: string; content: ConceptContent }) {
  const [picked, setPicked] = useState<number | null>(null);
  const queryClient = useQueryClient();
  const { quiz } = content;
  const pick = (i: number) => {
    if (picked !== null) return;
    setPicked(i);
    const concept = CONCEPT_BY_ID.get(content.id);
    if (concept) {
      api.recordQuizAnswer({ sessionToken, topicId: concept.id, track: concept.track, correct: i === quiz.answer })
        .then(() => queryClient.invalidateQueries({ queryKey: ["weak-topics"] }))
        .catch(() => { /* tracking is best-effort */ });
    }
  };
  return (
    <div>
      <p className="font-medium text-[17px]">{quiz.q}</p>
      <div className="mt-3.5 space-y-2" role="group" aria-label="Quiz options">
        {quiz.options.map((opt, i) => {
          const state = picked === null ? "" : i === quiz.answer ? "correct" : i === picked ? "wrong" : "";
          return (
            <button key={i} type="button" aria-pressed={picked === i} onClick={() => pick(i)}
              className="w-full text-left px-4 py-3 rounded-xl border min-h-[48px] card-hover"
              style={{
                borderColor: state === "correct" ? "#177245" : state === "wrong" ? "#b42318" : "var(--border)",
                background: state === "correct" ? "rgba(23,114,69,0.1)" : state === "wrong" ? "rgba(180,35,24,0.08)" : "var(--bg)",
              }}>
              <span className="font-mono2 text-sm mr-2">{String.fromCharCode(65 + i)}.</span>{opt}
              {state === "correct" && <span className="ml-2 font-medium">✓</span>}
              {state === "wrong" && <span className="ml-2 font-medium">✗</span>}
            </button>
          );
        })}
      </div>
      {picked !== null && (
        <p role="status" className="mt-3.5 leading-relaxed">
          <strong>{picked === quiz.answer ? "Correct. " : "Not quite. "}</strong>{quiz.why}
        </p>
      )}
    </div>
  );
}

function TopicPage({ sessionToken, concept, done, onToggle, go }: {
  sessionToken: string; concept: Concept; done: boolean; onToggle: (d: boolean) => void; go: (r: Route) => void;
}) {
  const canonical = CANONICAL[concept.id];
  const content = canonical ? CONTENT[canonical] : undefined;
  const Viz = canonical ? VIZ[canonical] : undefined;
  const mod = MODULE_BY_ID.get(concept.moduleId);
  const trackList = ALL_CONCEPTS.filter((c) => c.track === concept.track);
  const pos = trackList.findIndex((c) => c.id === concept.id);
  const prev = pos > 0 ? trackList[pos - 1] : undefined;
  const next = pos < trackList.length - 1 ? trackList[pos + 1] : undefined;
  const alsoCovers = content
    ? [content.id, ...content.aliases].filter((id) => id !== concept.id)
        .map((id) => CONCEPT_BY_ID.get(id)).filter(Boolean) as Concept[]
    : [];

  return (
    <article className="max-w-[880px] mx-auto">
      <Breadcrumb items={[
        { label: "Dashboard", onClick: () => go({ kind: "home" }) },
        { label: TRACK_LABEL[concept.track], onClick: () => go({ kind: "track", track: concept.track }) },
        { label: `Section: ${mod?.title ?? ""} (${concept.moduleId})`, onClick: () => go({ kind: "module", track: concept.track, moduleId: concept.moduleId }) },
        { label: concept.title },
      ]} />
      <header className="mt-5">
        <p className="font-mono2 text-xs uppercase tracking-[0.18em]" style={{ color: accent(concept.track) }}>
          {concept.track} · {concept.moduleId} {mod?.title} · subtopic {pos + 1} of {trackList.length} in {concept.track}
          {content ? " · ● interactive" : " · ○ upcoming"}
        </p>
        <h1 className="font-display text-[40px] sm:text-[54px] font-semibold leading-[1.06] mt-2">{concept.title}</h1>
        {content && <p className="text-xl text-[var(--dim)] leading-relaxed mt-3">{content.tagline}</p>}
        {alsoCovers.length > 0 && (
          <p className="text-sm text-[var(--dim)] mt-3">
            This page also covers: {alsoCovers.map((c, i) => (
              <span key={c.id}>{i > 0 ? ", " : ""}
                <button type="button" className="underline underline-offset-2 min-h-[32px] font-medium text-[var(--text)]"
                  onClick={() => go({ kind: "topic", id: c.id })}>{c.title}</button>
              </span>
            ))}
          </p>
        )}
      </header>

      {content && Viz ? (
        <>
          <section aria-label="Interactive visualization" className="mt-7">
            <h2 className="font-mono2 text-xs uppercase tracking-[0.18em] text-[var(--dim)] mb-3">
              ▶ Play with it — animated visualization
            </h2>
            <Viz key={content.id} />
          </section>

          <Section title="Intuition">
            {content.intuition.map((p, i) => <p key={i} className="leading-[1.7] mb-3 text-[16.5px] last:mb-0">{p}</p>)}
          </Section>

          <Section title="Step-by-step dry run">
            <ol className="space-y-3">
              {content.dryRun.map((s, i) => (
                <li key={i} className="flex gap-3 leading-[1.65]">
                  <span className="font-mono2 text-sm shrink-0 w-7 h-7 rounded-full text-center leading-7 text-white font-semibold"
                    style={{ background: accent(concept.track) }}>{i + 1}</span>
                  <span className="pt-0.5">{s}</span>
                </li>
              ))}
            </ol>
          </Section>

          <Section title="The math you need">
            <div className="rounded-2xl bg-[var(--stage)] text-[var(--stage-text)] p-5 font-mono2 text-[15px] space-y-2 overflow-x-auto">
              {content.math.map((m, i) => <div key={i} className="whitespace-nowrap">{m}</div>)}
            </div>
          </Section>

          <Section title="Python">
            <pre className="rounded-2xl bg-[var(--stage)] text-[var(--stage-text)] p-5 font-mono2 text-sm leading-relaxed overflow-x-auto"><code>{content.code}</code></pre>
          </Section>

          <Section title="Real example"><p className="leading-[1.7]">{content.example}</p></Section>

          <Section title="Common mistakes">
            <ul className="space-y-2.5">
              {content.mistakes.map((m, i) => (
                <li key={i} className="flex gap-3 leading-[1.65]"><span aria-hidden className="text-[#b42318] shrink-0 font-semibold">✗</span><span>{m}</span></li>
              ))}
            </ul>
          </Section>

          <Section title="Interview Q&A">
            <div className="space-y-5">
              {content.interview.map((qa, i) => (
                <div key={i} className="border-l-[3px] pl-4" style={{ borderColor: accent(concept.track) }}>
                  <p className="font-semibold">{qa.q}</p>
                  <p className="text-[var(--dim)] leading-[1.65] mt-1">{qa.a}</p>
                </div>
              ))}
            </div>
          </Section>

          <Section title="Mini quiz"><QuizBlock key={content.id} sessionToken={sessionToken} content={content} /></Section>
        </>
      ) : (
        <div className="mt-7 rounded-3xl border border-dashed border-[var(--border)] bg-[var(--surface)] p-6 sm:p-8">
          <p className="font-mono2 text-xs uppercase tracking-[0.18em] text-[var(--dim)]">○ Upcoming batch</p>
          <p className="leading-[1.7] mt-3 text-[16.5px]">
            <strong>{concept.title}</strong> is subtopic {concept.index + 1} of {mod?.concepts.length} in{" "}
            <strong>{concept.moduleId} · {mod?.title}</strong> ({pos + 1} of {trackList.length} in the {concept.track} track).
            Its dedicated screen — animated visualization, dry run, math, code, interview Q&amp;A and quiz — arrives
            in a later batch, built module by module in map order.
          </p>
          <p className="leading-[1.7] mt-3 text-[var(--dim)]">Already know this concept? Mark it done below and your progress still counts.</p>
          <NearbyBuilt concept={concept} go={go} />
        </div>
      )}

      <div className="mt-8 flex flex-wrap items-center gap-3">
        <button type="button" aria-pressed={done} onClick={() => onToggle(!done)}
          className="px-6 py-3.5 rounded-full font-semibold min-h-[52px] border-2 card-hover"
          style={done
            ? { background: accent(concept.track), color: "#fff", borderColor: "transparent" }
            : { borderColor: accent(concept.track), color: accent(concept.track), background: "var(--surface)" }}>
          {done ? "✓ Marked done — tap to undo" : "Mark this subtopic done"}
        </button>
        <button type="button" onClick={() => go({ kind: "module", track: concept.track, moduleId: concept.moduleId })}
          className="px-5 py-3.5 rounded-full border border-[var(--border)] bg-[var(--surface)] font-medium min-h-[52px]">
          ← Back to Section {concept.moduleId} subtopics
        </button>
        <button type="button" onClick={() => go({ kind: "how" })}
          className="px-5 py-3.5 rounded-full border-2 font-semibold min-h-[52px] card-hover bg-[var(--surface)]"
          style={{ borderColor: "var(--accent-ai)", color: "var(--accent-ai)" }}>
          ◈ See it in How Things Work (3D)
        </button>
      </div>

      <nav aria-label="Previous and next subtopic" className="mt-8 grid grid-cols-2 gap-3">
        {prev ? (
          <button type="button" onClick={() => go({ kind: "topic", id: prev.id })}
            className="text-left rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 min-h-[68px] topic-card">
            <span className="block text-xs text-[var(--dim)] font-mono2">← Previous subtopic · {prev.moduleId}</span>
            <span className="block font-semibold mt-1 leading-snug">{prev.title}</span>
          </button>
        ) : <span />}
        {next && (
          <button type="button" onClick={() => go({ kind: "topic", id: next.id })}
            className="text-right rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 min-h-[68px] topic-card">
            <span className="block text-xs text-[var(--dim)] font-mono2">Next subtopic · {next.moduleId} →</span>
            <span className="block font-semibold mt-1 leading-snug">{next.title}</span>
          </button>
        )}
      </nav>
    </article>
  );
}

function NearbyBuilt({ concept, go }: { concept: Concept; go: (r: Route) => void }) {
  const trackList = ALL_CONCEPTS.filter((c) => c.track === concept.track);
  const pos = trackList.findIndex((c) => c.id === concept.id);
  const nearby = trackList
    .map((c, i) => ({ c, d: Math.abs(i - pos) }))
    .filter(({ c }) => BUILT_IDS.has(c.id) && CANONICAL[c.id] === c.id)
    .sort((a, b) => a.d - b.d).slice(0, 3);
  if (!nearby.length) return null;
  return (
    <div className="mt-6">
      <p className="font-semibold">Interactive subtopics nearest to this one:</p>
      <div className="flex flex-wrap gap-2 mt-2.5">
        {nearby.map(({ c }) => (
          <button key={c.id} type="button" onClick={() => go({ kind: "topic", id: c.id })}
            className="px-4 py-2.5 rounded-full border border-[var(--border)] bg-[var(--bg)] font-medium min-h-[44px] card-hover">
            ● {c.title}
          </button>
        ))}
      </div>
    </div>
  );
}

export const App = PlatformApp;
