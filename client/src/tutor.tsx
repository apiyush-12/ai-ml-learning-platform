// Platform AI Tutor: answers doubts grounded in this platform's own course
// content. Retrieval searches the concept registry + built topic content;
// the answer is generated server-side (ctx.inference) from those snippets
// only, with a local grounded fallback if generation is unavailable.
import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./api";
import { actionFields } from "@hatch/space-sdk/fields" with { type: "macro" };
import type { Actions } from "../../server/src/actions";

const FIELDS = actionFields<typeof Actions>();
import { ALL_CONCEPTS, CONCEPT_BY_ID, MODULE_BY_ID, type TrackId } from "./data/concepts";
import { CANONICAL, CONTENT } from "./data/content";

export interface TutorContext {
  track: TrackId | null;
  topicId: string | null;
  sectionId: string | null;
  screenLabel: string;
}

interface Msg {
  role: "user" | "tutor";
  text: string;
  links?: { id: string; title: string }[];
  reveal?: string; // hidden answer (interview mode)
  quiz?: { q: string; options: string[]; answer: number; why: string; topicId: string };
}

const STOP = new Set(["what", "is", "the", "a", "an", "how", "why", "does", "do", "in", "of", "to", "and", "or", "explain", "tell", "me", "about", "difference", "between", "vs", "with", "for", "on", "it", "this", "that", "can", "you", "i", "am", "are"]);

function retrieve(question: string, ctxTopicId: string | null) {
  const words = question.toLowerCase().replace(/[^a-z0-9\s-]/g, " ").split(/\s+/)
    .filter((w) => w.length > 2 && !STOP.has(w));
  const scored = Object.values(CONTENT).map((c) => {
    const concept = CONCEPT_BY_ID.get(c.id);
    const hay = `${concept?.title ?? ""} ${c.tagline} ${c.intuition.join(" ")} ${c.mistakes.join(" ")}`.toLowerCase();
    let score = words.reduce((s, w) => s + (hay.includes(w) ? (concept?.title.toLowerCase().includes(w) ? 5 : 1) : 0), 0);
    if (ctxTopicId && CANONICAL[ctxTopicId] === c.id) score += 3;
    return { c, concept, score };
  }).filter((x) => x.score > 0).sort((a, b) => b.score - a.score).slice(0, 3);

  const upcoming = ALL_CONCEPTS
    .filter((c) => !CANONICAL[c.id])
    .map((c) => ({ c, score: words.reduce((s, w) => s + (c.title.toLowerCase().includes(w) ? 3 : 0), 0) }))
    .filter((x) => x.score > 0).sort((a, b) => b.score - a.score).slice(0, 2);

  return { scored, upcoming };
}

function contextText(scored: ReturnType<typeof retrieve>["scored"]): string {
  return scored.map(({ c, concept }) => [
    `TOPIC: ${concept?.title} (${concept?.moduleId})`,
    `Summary: ${c.tagline}`,
    ...c.intuition,
    `Dry run: ${c.dryRun.join(" ")}`,
    `Math: ${c.math.join(" ; ")}`,
    `Example: ${c.example}`,
    `Common mistakes: ${c.mistakes.join(" ")}`,
  ].join("\n")).join("\n\n---\n\n").slice(0, 5800);
}

// Panel size is remembered across pages and sessions so the chat opens at
// the size the learner chose, everywhere the tutor appears.
const TUTOR_SIZE_KEY = "tutor-panel-size-v1";
interface TutorSize { w: number; h: number }
function loadStoredSize(): { size: TutorSize | null; expanded: boolean } {
  try {
    const raw = localStorage.getItem(TUTOR_SIZE_KEY);
    if (raw) {
      const p = JSON.parse(raw) as { w?: unknown; h?: unknown; expanded?: unknown };
      return {
        size: typeof p.w === "number" && typeof p.h === "number" ? { w: p.w, h: p.h } : null,
        expanded: p.expanded === true,
      };
    }
  } catch { /* storage unavailable — fall back to defaults */ }
  return { size: null, expanded: false };
}

export function TutorPanel({ sessionToken, open, onClose, context, done, goHash }: {
  sessionToken: string; open: boolean; onClose: () => void; context: TutorContext;
  done: Set<string>; goHash: (h: string) => void;
}) {
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [revealed, setRevealed] = useState<Set<number>>(new Set());
  const [quizPicked, setQuizPicked] = useState<Map<number, number>>(new Map());
  const [showHistory, setShowHistory] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [stored] = useState(loadStoredSize);
  const [panelSize, setPanelSize] = useState<TutorSize | null>(stored.size);
  const [expanded, setExpanded] = useState(stored.expanded);
  // Track the visual viewport so the panel (and its input) stay on screen
  // when the phone keyboard opens or the window is resized.
  const [vp, setVp] = useState(() => ({
    w: typeof window !== "undefined" ? window.innerWidth : 1024,
    h: typeof window !== "undefined" ? window.visualViewport?.height ?? window.innerHeight : 800,
  }));
  useEffect(() => {
    const update = () => setVp({ w: window.innerWidth, h: window.visualViewport?.height ?? window.innerHeight });
    window.addEventListener("resize", update);
    window.visualViewport?.addEventListener("resize", update);
    return () => {
      window.removeEventListener("resize", update);
      window.visualViewport?.removeEventListener("resize", update);
    };
  }, []);
  useEffect(() => {
    try {
      localStorage.setItem(TUTOR_SIZE_KEY, JSON.stringify({
        w: panelSize?.w ?? null, h: panelSize?.h ?? null, expanded,
      }));
    } catch { /* best-effort */ }
  }, [panelSize, expanded]);
  const queryClient = useQueryClient();
  const historyQuery = useQuery({ queryKey: ["tutor-history", sessionToken], queryFn: () => api.getTutorHistory({ sessionToken }), enabled: open });
  const weakQuery = useQuery({ queryKey: ["weak-topics", sessionToken], queryFn: () => api.getWeakTopics({ sessionToken }), enabled: open });
  const history = historyQuery.data?.items ?? [];
  const clearHistory = useMutation({
    mutationFn: () => api.clearTutorHistory({ sessionToken }),
    onSuccess: () => {
      setConfirmClear(false);
      queryClient.invalidateQueries({ queryKey: ["tutor-history"] });
      queryClient.invalidateQueries({ queryKey: ["weak-topics"] });
    },
  });
  const saveHistory = (question: string, answer: string, topicId: string | null) => {
    const t = topicId ? CONCEPT_BY_ID.get(topicId)?.track ?? context.track : context.track;
    api.saveTutorHistory({ sessionToken, question, answer: answer.slice(0, 4000), topicId, track: t })
      .then(() => {
        queryClient.invalidateQueries({ queryKey: ["tutor-history"] });
        queryClient.invalidateQueries({ queryKey: ["weak-topics"] });
      })
      .catch(() => { /* history is best-effort; the answer already showed */ });
  };
  const scrollRef = useRef<HTMLDivElement>(null);
  const topic = context.topicId ? CONCEPT_BY_ID.get(context.topicId) : undefined;
  const canonical = context.topicId ? CANONICAL[context.topicId] : undefined;
  const content = canonical ? CONTENT[canonical] : undefined;
  const accent = context.track === "AI" ? "var(--accent-ai)" : "var(--accent)";

  // ---- adjustable panel size ----
  const isPhone = vp.w < 640;
  const clampSize = (s: TutorSize): TutorSize => {
    const minH = Math.min(440, vp.h * 0.85);
    const maxH = Math.max(minH, vp.h - (isPhone ? 0 : 32));
    return {
      w: isPhone ? vp.w : Math.min(Math.max(s.w, 340), Math.max(340, vp.w - 32)),
      h: Math.min(Math.max(s.h, minH), maxH),
    };
  };
  const defaultSize: TutorSize = isPhone
    ? { w: vp.w, h: Math.round(vp.h * 0.92) }
    : { w: Math.min(600, vp.w - 32), h: Math.min(860, vp.h - 32) };
  const effective: TutorSize = expanded ? { w: vp.w, h: vp.h } : clampSize(panelSize ?? defaultSize);

  const startDrag = (mode: "w" | "h" | "both") => (e: ReactPointerEvent) => {
    if (expanded) return;
    e.preventDefault();
    const startX = e.clientX, startY = e.clientY, start = effective;
    const move = (ev: PointerEvent) => {
      setPanelSize(clampSize({
        w: mode !== "h" ? start.w + (startX - ev.clientX) : start.w,
        h: mode !== "w" ? start.h + (startY - ev.clientY) : start.h,
      }));
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  };
  const resizeKeys = (mode: "w" | "h") => (e: ReactKeyboardEvent) => {
    const step = e.shiftKey ? 64 : 24;
    let dw = 0, dh = 0;
    if (mode === "h" && e.key === "ArrowUp") dh = step;
    else if (mode === "h" && e.key === "ArrowDown") dh = -step;
    else if (mode === "w" && e.key === "ArrowLeft") dw = step;
    else if (mode === "w" && e.key === "ArrowRight") dw = -step;
    else return;
    e.preventDefault();
    setExpanded(false);
    setPanelSize(clampSize({ w: effective.w + dw, h: effective.h + dh }));
  };
  const applyPreset = (name: "S" | "M" | "L") => {
    setExpanded(false);
    if (isPhone) {
      setPanelSize({ w: vp.w, h: Math.round(vp.h * (name === "S" ? 0.62 : name === "M" ? 0.82 : 0.96)) });
    } else {
      setPanelSize(clampSize(name === "S" ? { w: 420, h: 600 } : name === "M" ? { w: 600, h: 820 } : { w: 840, h: vp.h - 32 }));
    }
  };
  const activePreset: "S" | "M" | "L" | null = expanded ? null
    : isPhone
      ? effective.h <= vp.h * 0.72 ? "S" : effective.h <= vp.h * 0.89 ? "M" : "L"
      : effective.w <= 510 ? "S" : effective.w <= 720 ? "M" : "L";

  useEffect(() => {
    if (open && msgs.length === 0) {
      setMsgs([{
        role: "tutor",
        text: topic
          ? `Hi! I'm your platform AI tutor. You're on “${topic.title}” (${topic.moduleId}). Ask me a doubt about it, or tap a suggestion below — my answers are grounded in this platform's course content and I'll link the exact topic pages.`
          : "Hi! I'm your platform AI tutor, grounded in this platform's course content. Ask me any AI/ML doubt, or tap a suggestion below — I'll answer from the built topics and link the exact pages.",
      }]);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  useEffect(() => { scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" }); }, [msgs, busy]);

  if (!open) return null;

  const push = (m: Msg) => setMsgs((prev) => [...prev, m]);

  const askDoubt = async (question: string) => {
    push({ role: "user", text: question });
    setBusy(true);
    const { scored, upcoming } = retrieve(question, context.topicId);
    const links = scored.map(({ c, concept }) => ({ id: c.id, title: concept?.title ?? c.id }));
    const doubtTopicId = scored[0]?.c.id ?? (context.topicId ? CANONICAL[context.topicId] ?? context.topicId : null);
    let answerText = "";
    let answerLinks = links;
    try {
      const res = await api.askTutor({
        question,
        context: contextText(scored),
        topicTitle: topic?.title,
      });
      answerText = res.answer;
      if (scored.length === 0 && upcoming.length > 0) {
        answerText += `\n\nThat exact subtopic isn't built yet — it's in the map as an upcoming page: ${upcoming.map((u) => u.c.title).join(", ")}. Open it below to see where it sits in the learning order.`;
      }
      answerLinks = [...links, ...upcoming.map((u) => ({ id: u.c.id, title: `${u.c.title} (upcoming)` }))];
    } catch {
      // Local grounded fallback straight from course content.
      if (scored.length > 0) {
        const top = scored[0] as typeof scored[number];
        answerText = `From the “${top.concept?.title}” topic: ${top.c.tagline} ${top.c.intuition[0] ?? ""}`;
      } else if (upcoming.length > 0) {
        answerText = `That subtopic (${upcoming.map((u) => u.c.title).join(", ")}) is in the concept map but its interactive page is still upcoming, so I don't have course content to answer from yet. Open it below to see its place in the order.`;
        answerLinks = upcoming.map((u) => ({ id: u.c.id, title: `${u.c.title} (upcoming)` }));
      } else {
        answerText = "I couldn't match that to any built topic in the platform yet. Try naming the concept (e.g. “temperature”, “entropy”, “backpropagation”) or open a topic page and ask from there.";
        answerLinks = [];
      }
    } finally { setBusy(false); }
    push({ role: "tutor", text: answerText, links: answerLinks });
    saveHistory(question, answerText, doubtTopicId);
  };

  const chips: { label: string; run: () => void }[] = [];
  if (content && topic) {
    chips.push({
      label: "Explain simpler",
      run: () => {
        push({ role: "user", text: `Explain ${topic.title} simpler` });
        push({ role: "tutor", text: `In one line: ${content.tagline}\n\n${content.intuition[0] ?? ""}`, links: [{ id: content.id, title: topic.title }] });
      },
    });
    chips.push({
      label: "Give an example",
      run: () => {
        push({ role: "user", text: `Give a real example of ${topic.title}` });
        push({ role: "tutor", text: content.example, links: [{ id: content.id, title: topic.title }] });
      },
    });
    chips.push({
      label: "Ask me an interview question",
      run: () => {
        const qa = content.interview[Math.floor(Math.random() * content.interview.length)] ?? content.interview[0];
        if (!qa) return;
        push({ role: "user", text: "Ask me an interview question" });
        push({ role: "tutor", text: `Interview question on ${topic.title}:\n\n“${qa.q}”\n\nThink of your answer, then reveal the model answer.`, reveal: qa.a });
      },
    });
    chips.push({
      label: "Quiz me on this topic",
      run: () => {
        push({ role: "user", text: `Quiz me on ${topic.title}` });
        push({ role: "tutor", text: content.quiz.q, quiz: { ...content.quiz, topicId: content.id } });
      },
    });
  }
  chips.push({
    label: "What should I learn next?",
    run: () => {
      push({ role: "user", text: "What should I learn next?" });
      const track = context.track ?? "ML";
      const weak = (weakQuery.data?.items ?? [])
        .map((w) => ({ ...w, concept: CONCEPT_BY_ID.get(w.topicId) }))
        .filter((w) => w.concept)
        .sort((a, b) => Number(b.concept?.track === track) - Number(a.concept?.track === track) || b.score - a.score);
      const topWeak = weak[0];
      if (topWeak?.concept) {
        const reasons = [
          topWeak.wrong > 0 ? `${topWeak.wrong} quiz mistake${topWeak.wrong > 1 ? "s" : ""}` : null,
          topWeak.doubts >= 2 ? `you asked me about it ${topWeak.doubts} times` : null,
        ].filter(Boolean).join(" and ");
        push({
          role: "tutor",
          text: `First, revise your weak topic “${topWeak.concept.title}” (${topWeak.concept.moduleId}) — ${reasons}. Reopen its visualization, then take the ${topWeak.concept.track} section quiz. After that, continue in map order below.`,
          links: [{ id: topWeak.concept.id, title: topWeak.concept.title }],
        });
        return;
      }
      const nextBuilt = ALL_CONCEPTS.find((c) => c.track === track && CANONICAL[c.id] === c.id && !done.has(c.id));
      const nextAny = ALL_CONCEPTS.find((c) => c.track === track && !done.has(c.id));
      if (nextBuilt) {
        const mod = MODULE_BY_ID.get(nextBuilt.moduleId);
        push({
          role: "tutor",
          text: `Based on your ${track} progress and the map order, learn “${nextBuilt.title}” next — it's in Section ${nextBuilt.moduleId} · ${mod?.title}, and its interactive page is ready. ${nextAny && nextAny.id !== nextBuilt.id ? `In strict map order, “${nextAny.title}” comes first (upcoming page).` : ""}`,
          links: [{ id: nextBuilt.id, title: nextBuilt.title }],
        });
      } else {
        push({ role: "tutor", text: `You've marked every built ${track} topic done — excellent. Try the ${track} Quiz page to test yourself, or explore the other track.` });
      }
    },
  });
  if (!content) {
    chips.push({ label: "What is a token?", run: () => void askDoubt("What is a token and tokenization?") });
    chips.push({ label: "Entropy vs Gini?", run: () => void askDoubt("What is entropy and information gain in a decision tree?") });
    chips.push({ label: "How does RAG work?", run: () => void askDoubt("How does RAG retrieval work with cosine similarity?") });
    chips.push({ label: "LoRA vs QLoRA?", run: () => void askDoubt("What is LoRA and QLoRA rank and quantization?") });
    chips.push({ label: "L1 vs L2 regularization?", run: () => void askDoubt("Lasso L1 vs Ridge L2 regularization lambda coefficients zero?") });
  }

  const submit = () => {
    const q = input.trim();
    if (!q || busy) return;
    setInput("");
    void askDoubt(q);
  };

  return (
    <div className={`fixed inset-0 z-50 flex items-end justify-end ${expanded ? "" : "sm:p-4"}`} role="dialog" aria-modal="true" aria-label="Platform AI tutor">
      <button type="button" aria-label="Close AI tutor" className="absolute inset-0 bg-black/45" onClick={onClose} />
      <section
        style={{ width: effective.w, height: effective.h }}
        className={`relative bg-[var(--surface)] text-[var(--text)] shadow-2xl flex flex-col overflow-hidden page-enter ${expanded ? "rounded-none" : isPhone ? "rounded-t-3xl" : "rounded-3xl border border-[var(--border)]"}`}>
        {!expanded && (
          <>
            <div role="separator" aria-label="Drag to resize tutor height" aria-orientation="horizontal" tabIndex={0}
              onPointerDown={startDrag("h")} onKeyDown={resizeKeys("h")}
              className="absolute top-0 left-0 right-0 h-6 z-30 cursor-ns-resize touch-none grid place-items-center">
              <span aria-hidden className="w-14 h-1.5 rounded-full bg-[var(--dim)] opacity-50" />
            </div>
            {!isPhone && (
              <>
                <div role="separator" aria-label="Drag to resize tutor width" aria-orientation="vertical" tabIndex={0}
                  onPointerDown={startDrag("w")} onKeyDown={resizeKeys("w")}
                  className="absolute left-0 top-0 bottom-0 w-3.5 z-30 cursor-ew-resize touch-none grid place-items-center">
                  <span aria-hidden className="w-1.5 h-14 rounded-full bg-[var(--dim)] opacity-40" />
                </div>
                <div aria-hidden onPointerDown={startDrag("both")}
                  className="absolute left-0 top-0 w-7 h-7 z-40 cursor-nwse-resize touch-none" />
              </>
            )}
          </>
        )}
        <header className="px-4 sm:px-5 pb-3.5 border-b border-[var(--border)] flex items-start gap-3 shrink-0"
          style={{ paddingTop: expanded ? "max(1.75rem, env(safe-area-inset-top))" : "1.75rem" }}>
          <span aria-hidden className="grid place-items-center w-11 h-11 rounded-2xl text-white font-display font-bold text-lg shrink-0" style={{ background: accent }}>AI</span>
          <div className="flex-1 min-w-0">
            <h2 className="font-display text-xl font-semibold leading-tight">Platform AI Tutor</h2>
            <p className="text-xs text-[var(--dim)] leading-snug mt-0.5">
              Grounded in this platform's course content · context: {context.screenLabel}
            </p>
          </div>
          <button type="button" aria-label={expanded ? "Restore tutor size" : "Expand tutor chat to full screen"}
            aria-pressed={expanded} title={expanded ? "Restore size" : "Expand to full screen"}
            onClick={() => setExpanded(!expanded)}
            className="px-3 py-2 rounded-full border border-[var(--border)] min-h-[40px] min-w-[44px] grid place-items-center shrink-0">
            {expanded ? (
              <svg aria-hidden width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M8 3v5H3M16 3v5h5M8 21v-5H3M16 21v-5h5" /></svg>
            ) : (
              <svg aria-hidden width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7" /></svg>
            )}
          </button>
          <button type="button" aria-label="Close tutor panel" onClick={onClose}
            className="px-3 py-2 rounded-full border border-[var(--border)] min-h-[40px] font-medium shrink-0">✕</button>
        </header>

        <div className="border-b border-[var(--border)] px-4 py-2.5 shrink-0">
          <div className="flex items-center gap-2 flex-wrap">
            <button type="button" aria-expanded={showHistory} onClick={() => setShowHistory(!showHistory)}
              className="px-3.5 py-2 rounded-full border font-medium text-sm min-h-[40px]"
              style={{ borderColor: accent, color: accent }}>
              🕘 Recent doubts{history.length > 0 ? ` (${history.length})` : ""} {showHistory ? "▴" : "▾"}
            </button>
            {history.length > 0 && !confirmClear && (
              <button type="button" onClick={() => setConfirmClear(true)}
                className="px-3.5 py-2 rounded-full border border-[var(--border)] text-sm font-medium min-h-[40px] text-[var(--dim)]">
                Clear history
              </button>
            )}
            {confirmClear && (
              <>
                <span className="text-sm font-medium">Delete all saved doubts?</span>
                <button type="button" disabled={clearHistory.isPending} onClick={() => clearHistory.mutate()}
                  className="px-3.5 py-2 rounded-full bg-[#b42318] text-white text-sm font-semibold min-h-[40px] disabled:opacity-40">
                  Yes, clear
                </button>
                <button type="button" onClick={() => setConfirmClear(false)}
                  className="px-3.5 py-2 rounded-full border border-[var(--border)] text-sm font-medium min-h-[40px]">
                  Keep
                </button>
              </>
            )}
            <div className="ml-auto flex items-center gap-1" role="group" aria-label="Tutor chat size">
              <span className="text-xs text-[var(--dim)] font-medium mr-0.5">Size</span>
              {(["S", "M", "L"] as const).map((name) => (
                <button key={name} type="button" aria-label={`Tutor size ${name === "S" ? "small" : name === "M" ? "medium" : "large"}`}
                  aria-pressed={activePreset === name} onClick={() => applyPreset(name)}
                  className="w-10 rounded-full border text-sm font-semibold min-h-[40px]"
                  style={activePreset === name
                    ? { background: accent, borderColor: accent, color: "#fff" }
                    : { borderColor: "var(--border)", color: "var(--dim)" }}>
                  {name}
                </button>
              ))}
            </div>
          </div>
          {showHistory && (
            <div className="mt-2.5 max-h-[180px] overflow-y-auto space-y-1.5">
              {historyQuery.isLoading ? (
                <p className="text-sm text-[var(--dim)] py-2">Loading your saved doubts…</p>
              ) : history.length === 0 ? (
                <p className="text-sm text-[var(--dim)] py-2 leading-relaxed">
                  No saved doubts yet. Ask a question below and it will be saved here so you can reopen it
                  in your next session — and repeated doubts help spot your weak topics.
                </p>
              ) : history.map((h) => {
                const hc = h.topicId ? CONCEPT_BY_ID.get(h.topicId) : undefined;
                return (
                  <button key={h.id} type="button"
                    aria-label={`Reopen saved doubt: ${h.question}`}
                    onClick={() => {
                      setShowHistory(false);
                      push({ role: "user", text: h.question });
                      push({ role: "tutor", text: h.answer, links: hc ? [{ id: hc.id, title: hc.title }] : [] });
                    }}
                    className="w-full text-left rounded-xl border border-[var(--border)] bg-[var(--bg)] px-3.5 py-2.5 min-h-[48px] card-hover">
                    <span className="block font-medium text-sm leading-snug">{h.question}</span>
                    <span className="block text-xs text-[var(--dim)] font-mono2 mt-0.5">
                      {new Date(h.createdAt).toLocaleDateString(undefined, { day: "numeric", month: "short" })}
                      {hc ? ` · ${hc.moduleId} ${hc.title}` : ""} · tap to reopen answer
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div ref={scrollRef} className="flex-1 min-h-0 overflow-y-auto p-4 sm:p-5 space-y-3">
          {msgs.map((m, i) => (
            <div key={i} className={m.role === "user" ? "flex justify-end" : "flex justify-start"}>
              <div className="max-w-[88%] sm:max-w-[78%] rounded-2xl px-4 py-3 leading-relaxed text-[15px] whitespace-pre-wrap"
                style={m.role === "user"
                  ? { background: accent, color: "#fff", borderBottomRightRadius: 6 }
                  : { background: "var(--surface2)", borderBottomLeftRadius: 6 }}>
                {m.text}
                {m.reveal && (
                  revealed.has(i)
                    ? <p className="mt-3 pt-3 border-t border-[var(--border)]"><strong>Model answer:</strong> {m.reveal}</p>
                    : <button type="button" className="block mt-3 px-4 py-2 rounded-full text-white font-medium min-h-[40px]"
                        style={{ background: accent }}
                        onClick={() => setRevealed((s) => new Set(s).add(i))}>Reveal model answer</button>
                )}
                {m.quiz && (
                  <div className="mt-3 space-y-2">
                    {m.quiz.options.map((opt, oi) => {
                      const pickedQ = quizPicked.get(i);
                      const state = pickedQ === undefined ? "" : oi === m.quiz!.answer ? "correct" : oi === pickedQ ? "wrong" : "";
                      return (
                        <button key={oi} type="button" disabled={pickedQ !== undefined}
                          onClick={() => {
                            setQuizPicked((prev) => new Map(prev).set(i, oi));
                            const qc = CONCEPT_BY_ID.get(m.quiz!.topicId);
                            if (qc) api.recordQuizAnswer({ sessionToken, topicId: qc.id, track: qc.track, correct: oi === m.quiz!.answer })
                              .then(() => queryClient.invalidateQueries({ queryKey: ["weak-topics"] }))
                              .catch(() => { /* tracking is best-effort */ });
                          }}
                          className="w-full text-left px-3 py-2.5 rounded-xl border min-h-[44px] bg-[var(--surface)]"
                          style={{ borderColor: state === "correct" ? "#177245" : state === "wrong" ? "#b42318" : "var(--border)" }}>
                          <span className="font-mono2 text-sm mr-2">{String.fromCharCode(65 + oi)}.</span>{opt}
                          {state === "correct" && " ✓"}{state === "wrong" && " ✗"}
                        </button>
                      );
                    })}
                    {quizPicked.has(i) && (
                      <p role="status"><strong>{quizPicked.get(i) === m.quiz.answer ? "Correct. " : "Not quite. "}</strong>{m.quiz.why}</p>
                    )}
                  </div>
                )}
                {m.links && m.links.length > 0 && (
                  <div className="flex flex-wrap gap-2 mt-3">
                    {m.links.map((l) => (
                      <button key={l.id} type="button"
                        onClick={() => { onClose(); goHash(`#/topic/${l.id}`); }}
                        className="px-3 py-2 rounded-full border font-medium text-sm min-h-[40px] bg-[var(--surface)]"
                        style={{ borderColor: accent, color: accent }}>
                        Open: {l.title} →
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}
          {busy && (
            <div className="flex justify-start" aria-live="polite">
              <div className="rounded-2xl px-4 py-3 bg-[var(--surface2)] font-mono2 text-sm">
                <span className="token-chip inline-block">●</span>{" "}
                <span className="token-chip inline-block" style={{ animationDelay: "0.2s" }}>●</span>{" "}
                <span className="token-chip inline-block" style={{ animationDelay: "0.4s" }}>●</span>
                <span className="text-[var(--dim)]"> searching course content…</span>
              </div>
            </div>
          )}
        </div>

        <div className="px-4 pt-3 border-t border-[var(--border)] pb-safe shrink-0">
          <div className="flex flex-nowrap overflow-x-auto gap-2 mb-3 pb-0.5" role="group" aria-label="Suggested tutor prompts">
            {chips.map((chip) => (
              <button key={chip.label} type="button" disabled={busy} onClick={chip.run}
                className="px-3.5 py-2 rounded-full border font-medium text-sm min-h-[40px] disabled:opacity-40 shrink-0 whitespace-nowrap"
                style={{ borderColor: accent, color: accent }}>
                {chip.label}
              </button>
            ))}
          </div>
          <form onSubmit={(e) => { e.preventDefault(); submit(); }} className="flex gap-2">
            <label className="flex-1">
              <span className="sr-only">Ask the AI tutor a doubt</span>
              <input {...FIELDS.askTutor.question} value={input} onChange={(e) => setInput(e.target.value.slice(0, 500))}
                placeholder={topic ? `Ask a doubt about ${topic.title}…` : "Ask any AI/ML doubt…"}
                className="w-full rounded-full border border-[var(--border)] bg-[var(--bg)] px-4 py-3 text-base min-h-[52px]" />
            </label>
            <button type="submit" disabled={busy || !input.trim()}
              className="px-5 rounded-full text-white font-semibold min-h-[52px] disabled:opacity-40" style={{ background: accent }}>
              Ask
            </button>
          </form>
          <p className="text-[11px] text-[var(--dim)] mt-2 leading-snug">
            Grounded only in built topic content, with links to the exact pages · doubts saved in
            this platform's database — clear anytime above. Drag the top{isPhone ? "" : " or left"} edge to resize.
          </p>
        </div>
      </section>
    </div>
  );
}
