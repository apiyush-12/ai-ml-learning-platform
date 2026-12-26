// Single POST endpoint for all per-user platform data + the AI tutor.
//
// Request:  { action: string, args?: object }
// Response: the action's result object (see each case), or { error: string }.
//
// Security: every action requires a logged-in session. The user id always
// comes from the server-side session — any userId/sessionToken a client sends
// is stripped by the zod schemas below and never trusted. Args are validated
// (and length-capped) per action before touching MongoDB.
import { NextResponse } from "next/server";
import { z } from "zod";
import type { Db, ObjectId } from "mongodb";
import { auth } from "@/auth";
import { getDb } from "@/lib/mongodb";
import { authConfigured, mongoConfigured } from "@/lib/env";
import { answerFromContent, type TutorAnswer } from "@/platform/tutor-engine";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

// ---------------------------------------------------------------------------
// Validation schemas (unknown keys, e.g. a forged userId, are stripped)
// ---------------------------------------------------------------------------

const conceptId = z.string().min(1).max(120);
const topicId = z.string().min(1).max(120);
const track = z.enum(["ML", "AI"]);

const schemas = {
  getProgress: z.object({}),
  setProgress: z.object({ conceptId, done: z.boolean() }),
  getQuizBest: z.object({}),
  setQuizBest: z
    .object({
      track,
      score: z.number().int().min(0),
      total: z.number().int().min(1),
    })
    .refine((v) => v.score <= v.total, { message: "score cannot exceed total" }),
  saveTutorHistory: z.object({
    question: z.string().min(1).max(500),
    answer: z.string().min(1).max(4000),
    topicId: topicId.nullish(),
    track: track.nullish(),
  }),
  getTutorHistory: z.object({}),
  clearTutorHistory: z.object({}),
  recordQuizAnswer: z.object({ topicId, track, correct: z.boolean() }),
  getWeakTopics: z.object({}),
  askTutor: z.object({
    question: z.string().min(1).max(500),
    // Legacy client-supplied context: accepted for compatibility but not
    // trusted — retrieval runs server-side over the bundled course content.
    context: z.string().max(6000).optional(),
    topicTitle: z.string().max(200).nullish(),
    topicId: topicId.nullish(),
  }),
} as const;

type Action = keyof typeof schemas;

const requestSchema = z.object({
  action: z.string().min(1).max(60),
  args: z.unknown().optional(),
});

// ---------------------------------------------------------------------------
// Document shapes
// ---------------------------------------------------------------------------

interface ProgressDoc {
  userId: string;
  conceptId: string;
  done: boolean;
  updatedAt: Date;
}

interface QuizBestDoc {
  userId: string;
  track: "ML" | "AI";
  best: number;
  total: number;
  updatedAt: Date;
}

interface TutorHistoryDoc {
  _id?: ObjectId;
  userId: string;
  question: string;
  answer: string;
  topicId: string | null;
  track: "ML" | "AI" | null;
  createdAt: Date;
}

interface QuizAttemptDoc {
  userId: string;
  topicId: string;
  track: "ML" | "AI";
  correct: boolean;
  createdAt: Date;
}

// ---------------------------------------------------------------------------
// Indexes, created lazily once per process
// ---------------------------------------------------------------------------

let indexesPromise: Promise<void> | undefined;

function ensureIndexes(db: Db): Promise<void> {
  if (!indexesPromise) {
    indexesPromise = (async () => {
      await Promise.all([
        db.collection("progress").createIndex({ userId: 1, conceptId: 1 }, { unique: true }),
        db.collection("quiz_best").createIndex({ userId: 1, track: 1 }, { unique: true }),
        db.collection("quiz_attempts").createIndex({ userId: 1, createdAt: -1 }),
        db.collection("tutor_history").createIndex({ userId: 1, createdAt: -1 }),
      ]);
    })().catch((err) => {
      indexesPromise = undefined; // allow a later request to retry
      throw err;
    });
  }
  return indexesPromise;
}

// ---------------------------------------------------------------------------
// AI tutor
// ---------------------------------------------------------------------------

// The tutor answers from platform course content with NO API key required
// (extractive engine in platform/tutor-engine.ts). If GEMINI_API_KEY and/or
// OPENAI_API_KEY is set, an LLM may generate instead, grounded on the same
// retrieved snippets.
//
// Multi-model routing: candidates are tried in order and the request
// re-routes to the next model whenever one fails or hits its limit —
// HTTP 429 (rate limit / quota), 404 (model retired), 400 (model-related),
// 5xx, network error, per-attempt timeout, or an empty/blocked response.
// On 401/403 the key itself is bad, so remaining models of that provider
// are skipped (same key would fail again) and routing moves to the next
// provider. If every candidate fails, the extractive answer is used, so
// the tutor never breaks. Attempts are capped to bound worst-case latency.
//
// Order: the full Gemini chain first, then the full OpenAI chain (Gemini's
// free tier is the primary; OpenAI is the paid safety net). Override the
// whole chain with TUTOR_MODELS, e.g.
//   TUTOR_MODELS=gemini:gemini-2.5-flash,openai:gpt-4o-mini,gemini:gemini-2.5-flash-lite
type Provider = "gemini" | "openai";
type LlmResult = { text: string; source: Provider; model: string };
interface Candidate { provider: Provider; model: string; key: string }

const MAX_ATTEMPTS = 8;
const ATTEMPT_TIMEOUT_MS = 12_000;

function envKey(name: string): string | undefined {
  const value = process.env[name]?.trim();
  return value ? value : undefined;
}

function dedupe(models: string[]): string[] {
  return [...new Set(models)];
}

function tutorCandidates(): Candidate[] {
  const keys: Record<Provider, string | undefined> = {
    gemini: envKey("GEMINI_API_KEY"),
    openai: envKey("OPENAI_API_KEY"),
  };
  const override = envKey("TUTOR_MODELS");
  if (override) {
    const parsed: Candidate[] = [];
    for (const entry of override.split(",")) {
      const [provider, ...rest] = entry.trim().split(":");
      const model = rest.join(":").trim();
      if ((provider === "gemini" || provider === "openai") && model && keys[provider]) {
        parsed.push({ provider, model, key: keys[provider] });
      }
    }
    if (parsed.length > 0) return parsed.slice(0, MAX_ATTEMPTS);
    console.error("askTutor: TUTOR_MODELS set but no usable entries (check provider names and API keys); using defaults");
  }
  const candidates: Candidate[] = [];
  if (keys.gemini) {
    const configured = envKey("GEMINI_MODEL");
    const models = dedupe([
      ...(configured ? [configured] : []),
      "gemini-2.5-flash",
      "gemini-2.5-flash-lite",
      "gemini-flash-latest",
      "gemini-2.0-flash",
      "gemini-2.0-flash-lite",
    ]);
    for (const model of models) candidates.push({ provider: "gemini", model, key: keys.gemini });
  }
  if (keys.openai) {
    const configured = envKey("OPENAI_MODEL");
    const models = dedupe([
      ...(configured ? [configured] : []),
      "gpt-4o-mini",
      "gpt-4.1-mini",
      "gpt-4o",
    ]);
    for (const model of models) candidates.push({ provider: "openai", model, key: keys.openai });
  }
  return candidates.slice(0, MAX_ATTEMPTS);
}

type AttemptOutcome =
  | { ok: true; text: string }
  | { ok: false; status?: number; skipProvider: boolean };

async function attemptModel(
  candidate: Candidate,
  system: string,
  user: string,
): Promise<AttemptOutcome> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), ATTEMPT_TIMEOUT_MS);
  try {
    const res =
      candidate.provider === "gemini"
        ? await fetch(
            `https://generativelanguage.googleapis.com/v1beta/models/${candidate.model}:generateContent`,
            {
              method: "POST",
              signal: controller.signal,
              headers: { "Content-Type": "application/json", "x-goog-api-key": candidate.key },
              body: JSON.stringify({
                systemInstruction: { parts: [{ text: system }] },
                contents: [{ role: "user", parts: [{ text: user }] }],
                generationConfig: { temperature: 0.2, maxOutputTokens: 500 },
              }),
            },
          )
        : await fetch("https://api.openai.com/v1/chat/completions", {
            method: "POST",
            signal: controller.signal,
            headers: {
              "Content-Type": "application/json",
              Authorization: `Bearer ${candidate.key}`,
            },
            body: JSON.stringify({
              model: candidate.model,
              temperature: 0.2,
              max_tokens: 500,
              messages: [
                { role: "system", content: system },
                { role: "user", content: user },
              ],
            }),
          });
    if (!res.ok) {
      const detail = (await res.text().catch(() => "")).slice(0, 300);
      console.error(
        `askTutor: ${candidate.provider}/${candidate.model} responded ${res.status}: ${detail}`,
      );
      // 401/403 = bad/revoked key: every model of this provider would fail.
      return { ok: false, status: res.status, skipProvider: res.status === 401 || res.status === 403 };
    }
    const data = (await res.json()) as {
      candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
      choices?: Array<{ message?: { content?: string } }>;
    };
    const text =
      candidate.provider === "gemini"
        ? data.candidates?.[0]?.content?.parts?.map((part) => part.text ?? "").join("").trim()
        : data.choices?.[0]?.message?.content?.trim();
    if (text) return { ok: true, text };
    console.error(`askTutor: ${candidate.provider}/${candidate.model} returned empty/blocked response`);
    return { ok: false, skipProvider: false };
  } catch (err) {
    // Network error or per-attempt timeout: re-route to the next model.
    console.error(
      `askTutor: ${candidate.provider}/${candidate.model} failed:`,
      err instanceof Error ? err.message : err,
    );
    return { ok: false, skipProvider: false };
  } finally {
    clearTimeout(timeout);
  }
}

async function llmAnswer(
  question: string,
  topicTitle: string | null | undefined,
  grounded: TutorAnswer,
): Promise<LlmResult | null> {
  const system =
    "You are the tutor inside Concept Atlas, an AI & ML learning platform. " +
    "Answer ONLY from the course content supplied by the user. If the content does not cover the question, " +
    "say so plainly instead of guessing or using outside knowledge. Structure: direct answer first, then " +
    "step-by-step points, then one concrete example or number. Under 220 words, plain text " +
    "(no markdown headings or tables). Be concrete and encouraging.";
  const user =
    (topicTitle ? `Topic: ${topicTitle}\n\n` : "") +
    `Course content:\n${grounded.context}\n\nQuestion: ${question}`;

  const deadProviders = new Set<Provider>();
  for (const candidate of tutorCandidates()) {
    if (deadProviders.has(candidate.provider)) continue;
    const outcome = await attemptModel(candidate, system, user);
    if (outcome.ok) return { text: outcome.text, source: candidate.provider, model: candidate.model };
    if (outcome.skipProvider) deadProviders.add(candidate.provider);
  }
  console.error("askTutor: all tutor models failed; using extractive answer");
  return null;
}

async function askTutor(
  args: z.infer<(typeof schemas)["askTutor"]>,
): Promise<{
  answer: string;
  links: TutorAnswer["links"];
  source: "gemini" | "openai" | "content";
  model?: string;
}> {
  const grounded = answerFromContent(args.question, args.topicId ?? null);
  // Only spend an LLM call when retrieval actually found course content.
  if (grounded.context && (envKey("OPENAI_API_KEY") || envKey("GEMINI_API_KEY"))) {
    const generated = await llmAnswer(args.question, args.topicTitle, grounded);
    if (generated) {
      return {
        answer: generated.text,
        links: grounded.links,
        source: generated.source,
        model: generated.model,
      };
    }
  }
  return { answer: grounded.answer, links: grounded.links, source: "content" };
}

// ---------------------------------------------------------------------------
// Handler
// ---------------------------------------------------------------------------

function badRequest(message: string) {
  return NextResponse.json({ error: message }, { status: 400 });
}

export async function POST(request: Request) {
  // Without MongoDB (guest mode or Google-only sign-in) there is no
  // per-user server data: 503 tells the client fetch layer to use its
  // localStorage implementation instead (see platform/api.ts).
  // askTutor is handled below without a session so the tutor still answers
  // from bundled course content (no API key needed) for guests.
  const session = authConfigured ? await auth() : null;
  const userId = session?.user?.id;

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return badRequest("Request body must be JSON");
  }
  const parsed = requestSchema.safeParse(body);
  if (!parsed.success) return badRequest("Expected { action, args }");

  const { action, args: rawArgs } = parsed.data;
  if (!(action in schemas)) return badRequest(`Unknown action: ${action}`);
  const actionName = action as Action;

  const argsResult = schemas[actionName].safeParse(rawArgs ?? {});
  if (!argsResult.success) {
    return badRequest(`Invalid args for ${actionName}`);
  }
  // Each case re-narrows via the schema type; the union is safe because the
  // parse above used this action's own schema.
  const args = argsResult.data;

  if (actionName !== "askTutor" && !mongoConfigured) {
    // No database on this deployment (guest mode, or Google-only sign-in):
    // 503 tells the client to use localStorage, namespaced by the
    // signed-in email when there is a session (see platform/api.ts).
    return NextResponse.json(
      { error: "No database configured: data is stored in your browser" },
      { status: 503 },
    );
  }

  if (!userId && actionName !== "askTutor") {
    return NextResponse.json({ error: "Not signed in" }, { status: 401 });
  }

  try {
    // askTutor needs no database.
    if (actionName === "askTutor") {
      return NextResponse.json(await askTutor(args as z.infer<(typeof schemas)["askTutor"]>));
    }

    if (!userId) {
      return NextResponse.json({ error: "Not signed in" }, { status: 401 });
    }

    const db = await getDb();
    await ensureIndexes(db);

    switch (actionName) {
      case "getProgress": {
        const docs = await db
          .collection<ProgressDoc>("progress")
          .find({ userId, done: true }, { projection: { conceptId: 1, _id: 0 } })
          .toArray();
        return NextResponse.json({ doneIds: docs.map((d) => d.conceptId) });
      }

      case "setProgress": {
        const { conceptId: id, done } = args as z.infer<(typeof schemas)["setProgress"]>;
        await db.collection<ProgressDoc>("progress").updateOne(
          { userId, conceptId: id },
          { $set: { done, updatedAt: new Date() }, $setOnInsert: { userId, conceptId: id } },
          { upsert: true },
        );
        return NextResponse.json({ conceptId: id, done });
      }

      case "getQuizBest": {
        const docs = await db
          .collection<QuizBestDoc>("quiz_best")
          .find({ userId }, { projection: { track: 1, best: 1, total: 1, _id: 0 } })
          .toArray();
        return NextResponse.json({
          best: docs.map((d) => ({ track: d.track, best: d.best, total: d.total })),
        });
      }

      case "setQuizBest": {
        const { track: t, score, total } = args as z.infer<(typeof schemas)["setQuizBest"]>;
        const coll = db.collection<QuizBestDoc>("quiz_best");
        const existing = await coll.findOne({ userId, track: t });
        const isNewBest = !existing || score / total > existing.best / existing.total;
        if (isNewBest) {
          await coll.updateOne(
            { userId, track: t },
            {
              $set: { best: score, total, updatedAt: new Date() },
              $setOnInsert: { userId, track: t },
            },
            { upsert: true },
          );
          return NextResponse.json({ track: t, best: score, total, isNewBest: true });
        }
        return NextResponse.json({
          track: t,
          best: existing.best,
          total: existing.total,
          isNewBest: false,
        });
      }

      case "saveTutorHistory": {
        const a = args as z.infer<(typeof schemas)["saveTutorHistory"]>;
        const coll = db.collection<TutorHistoryDoc>("tutor_history");
        const { insertedId } = await coll.insertOne({
          userId,
          question: a.question,
          answer: a.answer,
          topicId: a.topicId ?? null,
          track: a.track ?? null,
          createdAt: new Date(),
        });
        // Prune to the latest 100 entries per user.
        const stale = await coll
          .find({ userId }, { projection: { _id: 1 } })
          .sort({ createdAt: -1 })
          .skip(100)
          .toArray();
        if (stale.length > 0) {
          await coll.deleteMany({
            _id: { $in: stale.flatMap((d) => (d._id ? [d._id] : [])) },
          });
        }
        return NextResponse.json({ id: insertedId.toString() });
      }

      case "getTutorHistory": {
        const docs = await db
          .collection<TutorHistoryDoc>("tutor_history")
          .find({ userId })
          .sort({ createdAt: -1 })
          .limit(30)
          .toArray();
        return NextResponse.json({
          items: docs.map((d) => ({
            id: d._id?.toString() ?? "",
            question: d.question,
            answer: d.answer,
            topicId: d.topicId,
            track: d.track,
            createdAt: d.createdAt instanceof Date ? d.createdAt.getTime() : Number(d.createdAt),
          })),
        });
      }

      case "clearTutorHistory": {
        const { deletedCount } = await db
          .collection<TutorHistoryDoc>("tutor_history")
          .deleteMany({ userId });
        return NextResponse.json({ cleared: deletedCount });
      }

      case "recordQuizAnswer": {
        const a = args as z.infer<(typeof schemas)["recordQuizAnswer"]>;
        await db.collection<QuizAttemptDoc>("quiz_attempts").insertOne({
          userId,
          topicId: a.topicId,
          track: a.track,
          correct: a.correct,
          createdAt: new Date(),
        });
        return NextResponse.json({ ok: true });
      }

      case "getWeakTopics": {
        const [attempts, doubts] = await Promise.all([
          db
            .collection<QuizAttemptDoc>("quiz_attempts")
            .aggregate<{
              _id: string;
              wrong: number;
              correct: number;
              lastSeen: Date;
            }>([
              { $match: { userId } },
              {
                $group: {
                  _id: "$topicId",
                  wrong: { $sum: { $cond: [{ $eq: ["$correct", false] }, 1, 0] } },
                  correct: { $sum: { $cond: [{ $eq: ["$correct", true] }, 1, 0] } },
                  lastSeen: { $max: "$createdAt" },
                },
              },
            ])
            .toArray(),
          db
            .collection<TutorHistoryDoc>("tutor_history")
            .aggregate<{ _id: string; doubts: number; lastSeen: Date }>([
              { $match: { userId, topicId: { $ne: null } } },
              {
                $group: {
                  _id: "$topicId",
                  doubts: { $sum: 1 },
                  lastSeen: { $max: "$createdAt" },
                },
              },
            ])
            .toArray(),
        ]);

        const byTopic = new Map<
          string,
          { topicId: string; wrong: number; correct: number; doubts: number; lastSeen: number }
        >();
        for (const a of attempts) {
          byTopic.set(a._id, {
            topicId: a._id,
            wrong: a.wrong,
            correct: a.correct,
            doubts: 0,
            lastSeen: new Date(a.lastSeen).getTime(),
          });
        }
        for (const d of doubts) {
          const entry = byTopic.get(d._id) ?? {
            topicId: d._id,
            wrong: 0,
            correct: 0,
            doubts: 0,
            lastSeen: 0,
          };
          entry.doubts = d.doubts;
          entry.lastSeen = Math.max(entry.lastSeen, new Date(d.lastSeen).getTime());
          byTopic.set(d._id, entry);
        }

        const items = [...byTopic.values()]
          .filter((t) => t.wrong >= 1 || t.doubts >= 2)
          .map((t) => ({
            ...t,
            score: Math.max(1, t.wrong * 2 + t.doubts - Math.floor(t.correct / 2)),
          }))
          .sort((a, b) => b.score - a.score || b.lastSeen - a.lastSeen)
          .slice(0, 8);
        return NextResponse.json({ items });
      }

      default:
        return badRequest(`Unknown action: ${actionName}`);
    }
  } catch (err) {
    // Log server-side only; never leak internals (or secrets) to the client.
    console.error(`platform API action ${actionName} failed`, err);
    return NextResponse.json({ error: "Something went wrong" }, { status: 500 });
  }
}
