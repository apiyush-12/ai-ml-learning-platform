// Fetch client for the production platform API.
//
// Same call signatures the components used against the hosted prototype's
// typed RPC client, so call sites are unchanged. Each call POSTs
// `{ action, args }` as JSON to `/api/platform`; the server derives the
// learner from the Auth.js session cookie, so the legacy `sessionToken`
// argument (kept in the signatures for compatibility) is stripped before
// sending and never reaches the wire.

export type TrackId = "ML" | "AI";

export interface ProgressResponse { doneIds: string[] }
export interface SetProgressResponse { conceptId: string; done: boolean }
export interface QuizBestResponse {
  best: { track: string; best: number; total: number }[];
}
export interface SetQuizBestResponse {
  track: string; best: number; total: number; isNewBest: boolean;
}
export interface SaveTutorHistoryResponse { id: string }
export interface TutorHistoryItem {
  id: string;
  question: string;
  answer: string;
  topicId: string | null;
  track: string | null;
  createdAt: number;
}
export interface TutorHistoryResponse { items: TutorHistoryItem[] }
export interface ClearTutorHistoryResponse { cleared: number }
export interface RecordQuizAnswerResponse { ok: boolean }
export interface WeakTopicItem {
  topicId: string;
  wrong: number;
  correct: number;
  doubts: number;
  lastSeen: number;
  score: number;
}
export interface WeakTopicsResponse { items: WeakTopicItem[] }
export interface AskTutorResponse {
  answer: string;
  links?: { id: string; title: string }[];
}

// ---------------------------------------------------------------------------
// Local store. When the deployment has no MongoDB (server answers 503) —
// guest mode, or Google-only sign-in with JWT sessions — learner data is
// kept in localStorage, namespaced by the signed-in email so different
// Google users on the same browser never see each other's progress. The
// guest namespace is separate again. askTutor is excluded: it always goes
// to the server (which answers from bundled course content, no API key
// needed); if the request itself fails, the tutor's local extractive
// engine answers instead.
// ---------------------------------------------------------------------------

const GUEST_KEY = "concept-atlas-guest-v1";

let localNamespaceEmail: string | null = null;
let namespaceResolved = false;

/** Called by the app shell with the server session's email (null = guest). */
export function setLocalDataNamespace(email: string | null | undefined) {
  localNamespaceEmail = email?.trim().toLowerCase() || null;
  namespaceResolved = true;
}

function localKey(): string {
  return localNamespaceEmail
    ? `concept-atlas-user-v1:${encodeURIComponent(localNamespaceEmail)}`
    : GUEST_KEY;
}

/**
 * Fallback discovery if the shell never set the namespace: ask the Auth.js
 * session endpoint who is signed in. Guest mode answers 503 -> guest key.
 */
async function resolveNamespaceFromSession(): Promise<void> {
  if (namespaceResolved) return;
  namespaceResolved = true;
  try {
    const res = await fetch("/api/auth/session");
    if (!res.ok) return;
    const data: unknown = await res.json().catch(() => null);
    const email =
      data && typeof data === "object" && "user" in data &&
      data.user && typeof data.user === "object" && "email" in data.user &&
      typeof data.user.email === "string"
        ? data.user.email
        : null;
    if (email) localNamespaceEmail = email.trim().toLowerCase() || null;
  } catch { /* offline / guest: keep guest namespace */ }
}

interface LocalStore {
  doneIds: string[];
  quizBest: { track: string; best: number; total: number }[];
  tutorHistory: TutorHistoryItem[];
  attempts: { topicId: string; track: string; correct: boolean; createdAt: number }[];
}

function loadLocal(): LocalStore {
  try {
    const raw = localStorage.getItem(localKey());
    if (raw) return { doneIds: [], quizBest: [], tutorHistory: [], attempts: [], ...JSON.parse(raw) };
  } catch { /* storage unavailable */ }
  return { doneIds: [], quizBest: [], tutorHistory: [], attempts: [] };
}

function saveLocal(store: LocalStore) {
  try { localStorage.setItem(localKey(), JSON.stringify(store)); } catch { /* ignore */ }
}

function localCall<T>(action: string, args: Record<string, unknown>): T {
  const store = loadLocal();
  switch (action) {
    case "getProgress":
      return { doneIds: store.doneIds } as T;
    case "setProgress": {
      const id = String(args.conceptId); const done = Boolean(args.done);
      store.doneIds = done
        ? [...new Set([...store.doneIds, id])]
        : store.doneIds.filter((x) => x !== id);
      saveLocal(store);
      return { conceptId: id, done } as T;
    }
    case "getQuizBest":
      return { best: store.quizBest } as T;
    case "setQuizBest": {
      const track = String(args.track); const score = Number(args.score); const total = Number(args.total);
      const existing = store.quizBest.find((b) => b.track === track);
      const isNewBest = !existing || score / total > existing.best / existing.total;
      if (isNewBest) {
        store.quizBest = [...store.quizBest.filter((b) => b.track !== track), { track, best: score, total }];
        saveLocal(store);
        return { track, best: score, total, isNewBest: true } as T;
      }
      return { track, best: existing.best, total: existing.total, isNewBest: false } as T;
    }
    case "saveTutorHistory": {
      const item: TutorHistoryItem = {
        id: `local-${Date.now()}`,
        question: String(args.question), answer: String(args.answer),
        topicId: (args.topicId as string | null) ?? null,
        track: (args.track as string | null) ?? null,
        createdAt: Date.now(),
      };
      store.tutorHistory = [item, ...store.tutorHistory].slice(0, 100);
      saveLocal(store);
      return { id: item.id } as T;
    }
    case "getTutorHistory":
      return { items: store.tutorHistory.slice(0, 30) } as T;
    case "clearTutorHistory": {
      const cleared = store.tutorHistory.length;
      store.tutorHistory = []; saveLocal(store);
      return { cleared } as T;
    }
    case "recordQuizAnswer":
      store.attempts.push({
        topicId: String(args.topicId), track: String(args.track),
        correct: Boolean(args.correct), createdAt: Date.now(),
      });
      saveLocal(store);
      return { ok: true } as T;
    case "getWeakTopics": {
      const byTopic = new Map<string, WeakTopicItem>();
      const entry = (topicId: string) => {
        let e = byTopic.get(topicId);
        if (!e) { e = { topicId, wrong: 0, correct: 0, doubts: 0, lastSeen: 0, score: 0 }; byTopic.set(topicId, e); }
        return e;
      };
      for (const a of store.attempts) {
        const e = entry(a.topicId);
        if (a.correct) e.correct += 1; else e.wrong += 1;
        e.lastSeen = Math.max(e.lastSeen, a.createdAt);
      }
      for (const h of store.tutorHistory) {
        if (!h.topicId) continue;
        const e = entry(h.topicId);
        e.doubts += 1; e.lastSeen = Math.max(e.lastSeen, h.createdAt);
      }
      const items = [...byTopic.values()]
        .filter((t) => t.wrong >= 1 || t.doubts >= 2)
        .map((t) => ({ ...t, score: Math.max(1, t.wrong * 2 + t.doubts - Math.floor(t.correct / 2)) }))
        .sort((a, b) => b.score - a.score || b.lastSeen - a.lastSeen)
        .slice(0, 8);
      return { items } as T;
    }
    default:
      throw new Error(`Unknown action: ${action}`);
  }
}

async function call<T>(action: string, args: Record<string, unknown>): Promise<T> {
  const rest = { ...args };
  delete rest.sessionToken;
  let res: Response;
  try {
    res = await fetch("/api/platform", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, args: rest }),
    });
  } catch (err) {
    if (action !== "askTutor") {
      await resolveNamespaceFromSession();
      return localCall<T>(action, rest);
    }
    throw err;
  }
  const data: unknown = await res.json().catch(() => null);
  if (!res.ok) {
    if ((res.status === 401 || res.status === 503) && action !== "askTutor") {
      await resolveNamespaceFromSession();
      return localCall<T>(action, rest);
    }
    const message =
      data && typeof data === "object" && "error" in data && typeof data.error === "string"
        ? data.error
        : `Platform request failed (${res.status}).`;
    throw new Error(message);
  }
  return data as T;
}

export const api = {
  getProgress: (args: { sessionToken: string }): Promise<ProgressResponse> =>
    call("getProgress", args),

  setProgress: (args: {
    sessionToken: string; conceptId: string; done: boolean;
  }): Promise<SetProgressResponse> => call("setProgress", args),

  getQuizBest: (args: { sessionToken: string }): Promise<QuizBestResponse> =>
    call("getQuizBest", args),

  setQuizBest: (args: {
    sessionToken: string; track: TrackId; score: number; total: number;
  }): Promise<SetQuizBestResponse> => call("setQuizBest", args),

  saveTutorHistory: (args: {
    sessionToken: string;
    question: string;
    answer: string;
    topicId?: string | null;
    track?: TrackId | null;
  }): Promise<SaveTutorHistoryResponse> => call("saveTutorHistory", args),

  getTutorHistory: (args: { sessionToken: string }): Promise<TutorHistoryResponse> =>
    call("getTutorHistory", args),

  clearTutorHistory: (args: { sessionToken: string }): Promise<ClearTutorHistoryResponse> =>
    call("clearTutorHistory", args),

  recordQuizAnswer: (args: {
    sessionToken: string; topicId: string; track: TrackId; correct: boolean;
  }): Promise<RecordQuizAnswerResponse> => call("recordQuizAnswer", args),

  getWeakTopics: (args: { sessionToken: string }): Promise<WeakTopicsResponse> =>
    call("getWeakTopics", args),

  askTutor: (args: {
    question: string; context?: string; topicTitle?: string; topicId?: string | null;
  }): Promise<AskTutorResponse> => call("askTutor", args),
};
