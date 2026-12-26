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
    context: z.string().max(6000),
    topicTitle: z.string().max(200).nullish(),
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

const TUTOR_FALLBACK =
  "The AI tutor is not configured in this deployment, so I can't generate an answer right now. " +
  "Everything you need is in the topic content on this page — re-read the explanation and try the visualization, " +
  "and check the quiz for this section to test yourself.";

async function askTutor(args: z.infer<(typeof schemas)["askTutor"]>): Promise<{ answer: string }> {
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) return { answer: TUTOR_FALLBACK };

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 30_000);
  try {
    const res = await fetch("https://api.openai.com/v1/chat/completions", {
      method: "POST",
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: process.env.OPENAI_MODEL || "gpt-4o-mini",
        temperature: 0.2,
        max_tokens: 400,
        messages: [
          {
            role: "system",
            content:
              "You are the tutor inside Concept Atlas, an AI & ML learning platform. " +
              "Answer ONLY from the course content supplied by the user. If the content does not cover the question, " +
              "say so plainly instead of guessing or using outside knowledge. Keep the answer under 160 words, " +
              "in plain text (no markdown headings or tables). Be concrete and encouraging.",
          },
          {
            role: "user",
            content:
              (args.topicTitle ? `Topic: ${args.topicTitle}\n\n` : "") +
              `Course content:\n${args.context}\n\nQuestion: ${args.question}`,
          },
        ],
      }),
    });
    if (!res.ok) {
      console.error(`askTutor: OpenAI responded ${res.status}`);
      return { answer: TUTOR_FALLBACK };
    }
    const data = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
    };
    const answer = data.choices?.[0]?.message?.content?.trim();
    return { answer: answer || TUTOR_FALLBACK };
  } catch (err) {
    console.error("askTutor: OpenAI call failed", err instanceof Error ? err.message : err);
    return { answer: TUTOR_FALLBACK };
  } finally {
    clearTimeout(timeout);
  }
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
  // (or returns its honest not-configured fallback) for guests.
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
