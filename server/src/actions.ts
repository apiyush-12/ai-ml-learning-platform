import { defineAction, z, type ActionsModule } from "@hatch/space-sdk";
import { desc, eq, sql } from "drizzle-orm";
import * as schema from "./schema";

export const Actions = {
  getProgress: defineAction({
    description: "Returns the ids of concepts the learner has marked done.",
    request: z.object({}),
    response: z.object({ doneIds: z.array(z.string()) }),
    async handler(ctx) {
      const db = ctx.db<typeof schema>();
      const rows = await db.select().from(schema.progress);
      return { doneIds: rows.filter((r) => r.done === 1).map((r) => r.conceptId) };
    },
  }),

  setProgress: defineAction({
    description: "Marks one concept done or not done and persists it.",
    request: z.object({
      conceptId: z.string().trim().min(1).max(120),
      done: z.boolean(),
    }),
    response: z.object({ conceptId: z.string(), done: z.boolean() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const existing = await db
        .select()
        .from(schema.progress)
        .where(eq(schema.progress.conceptId, args.conceptId));
      if (existing.length > 0) {
        await db
          .update(schema.progress)
          .set({ done: args.done ? 1 : 0, updatedAt: new Date() })
          .where(eq(schema.progress.conceptId, args.conceptId));
      } else {
        await db.insert(schema.progress).values({
          conceptId: args.conceptId,
          done: args.done ? 1 : 0,
        });
      }
      ctx.invalidateQueries();
      return { conceptId: args.conceptId, done: args.done };
    },
  }),

  getQuizBest: defineAction({
    description: "Returns the learner's best quiz score per track (ML and AI).",
    request: z.object({}),
    response: z.object({
      best: z.array(z.object({ track: z.string(), best: z.number(), total: z.number() })),
    }),
    async handler(ctx) {
      const db = ctx.db<typeof schema>();
      const rows = await db.select().from(schema.quizBest);
      return { best: rows.map((r) => ({ track: r.track, best: r.best, total: r.total })) };
    },
  }),

  setQuizBest: defineAction({
    description: "Records a finished quiz score, keeping it only if it beats the stored best for that track.",
    request: z.object({
      track: z.enum(["ML", "AI"]),
      score: z.number().int().min(0).max(100),
      total: z.number().int().min(1).max(100),
    }),
    response: z.object({ track: z.string(), best: z.number(), total: z.number(), isNewBest: z.boolean() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const existing = await db.select().from(schema.quizBest).where(eq(schema.quizBest.track, args.track));
      const prev = existing[0];
      const prevPct = prev && prev.total > 0 ? prev.best / prev.total : -1;
      const isNewBest = args.score / args.total > prevPct;
      if (isNewBest) {
        if (prev) {
          await db.update(schema.quizBest)
            .set({ best: args.score, total: args.total, updatedAt: new Date() })
            .where(eq(schema.quizBest.track, args.track));
        } else {
          await db.insert(schema.quizBest).values({ track: args.track, best: args.score, total: args.total });
        }
        ctx.invalidateQueries();
        return { track: args.track, best: args.score, total: args.total, isNewBest };
      }
      return { track: args.track, best: prev?.best ?? args.score, total: prev?.total ?? args.total, isNewBest };
    },
  }),

  saveTutorHistory: defineAction({
    description: "Saves one tutor question and answer to the learner's history in this platform's database.",
    request: z.object({
      question: z.string().trim().min(1).max(500),
      answer: z.string().trim().min(1).max(4000),
      topicId: z.string().trim().min(1).max(120).nullable().optional(),
      track: z.enum(["ML", "AI"]).nullable().optional(),
    }),
    response: z.object({ id: z.number() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const inserted = await db.insert(schema.tutorHistory).values({
        question: args.question,
        answer: args.answer,
        topicId: args.topicId ?? null,
        track: args.track ?? null,
      }).returning({ id: schema.tutorHistory.id });
      // Keep only the most recent 100 doubts.
      await db.run(sql`DELETE FROM tutor_history WHERE id NOT IN (SELECT id FROM tutor_history ORDER BY created_at DESC, id DESC LIMIT 100)`);
      ctx.invalidateQueries();
      return { id: inserted[0]?.id ?? 0 };
    },
  }),

  getTutorHistory: defineAction({
    description: "Returns the learner's recent tutor doubts, newest first (capped at 30).",
    request: z.object({}),
    response: z.object({
      items: z.array(z.object({
        id: z.number(), question: z.string(), answer: z.string(),
        topicId: z.string().nullable(), track: z.string().nullable(), createdAt: z.number(),
      })),
    }),
    async handler(ctx) {
      const db = ctx.db<typeof schema>();
      const rows = await db.select().from(schema.tutorHistory)
        .orderBy(desc(schema.tutorHistory.createdAt), desc(schema.tutorHistory.id)).limit(30);
      return {
        items: rows.map((r) => ({
          id: r.id, question: r.question, answer: r.answer,
          topicId: r.topicId, track: r.track, createdAt: r.createdAt.getTime(),
        })),
      };
    },
  }),

  clearTutorHistory: defineAction({
    description: "Deletes all saved tutor history for this learner.",
    request: z.object({}),
    response: z.object({ cleared: z.number() }),
    async handler(ctx) {
      const db = ctx.db<typeof schema>();
      const rows = await db.select({ id: schema.tutorHistory.id }).from(schema.tutorHistory);
      await db.delete(schema.tutorHistory);
      ctx.invalidateQueries();
      return { cleared: rows.length };
    },
  }),

  recordQuizAnswer: defineAction({
    description: "Records one quiz answer (topic and correct/incorrect) for weak-topic tracking.",
    request: z.object({
      topicId: z.string().trim().min(1).max(120),
      track: z.enum(["ML", "AI"]),
      correct: z.boolean(),
    }),
    response: z.object({ ok: z.boolean() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      await db.insert(schema.quizAttempts).values({
        topicId: args.topicId, track: args.track, correct: args.correct ? 1 : 0,
      });
      ctx.invalidateQueries();
      return { ok: true };
    },
  }),

  getWeakTopics: defineAction({
    description: "Returns weak topics aggregated from quiz mistakes and repeated tutor doubts, strongest signal first.",
    request: z.object({}),
    response: z.object({
      items: z.array(z.object({
        topicId: z.string(), wrong: z.number(), correct: z.number(),
        doubts: z.number(), lastSeen: z.number(), score: z.number(),
      })),
    }),
    async handler(ctx) {
      const db = ctx.db<typeof schema>();
      const attempts = await db.select().from(schema.quizAttempts);
      const doubts = await db.select().from(schema.tutorHistory);
      const byTopic = new Map<string, { topicId: string; wrong: number; correct: number; doubts: number; lastSeen: number }>();
      const entry = (topicId: string) => {
        let e = byTopic.get(topicId);
        if (!e) { e = { topicId, wrong: 0, correct: 0, doubts: 0, lastSeen: 0 }; byTopic.set(topicId, e); }
        return e;
      };
      for (const a of attempts) {
        const e = entry(a.topicId);
        if (a.correct === 1) e.correct += 1; else e.wrong += 1;
        e.lastSeen = Math.max(e.lastSeen, a.createdAt.getTime());
      }
      for (const d of doubts) {
        if (!d.topicId) continue;
        const e = entry(d.topicId);
        e.doubts += 1;
        e.lastSeen = Math.max(e.lastSeen, d.createdAt.getTime());
      }
      // A topic is "weak" after a quiz mistake, or after asking the tutor about it 2+ times.
      // Score weights a mistake double a doubt; recent correct answers soften it.
      const items = [...byTopic.values()]
        .filter((e) => e.wrong >= 1 || e.doubts >= 2)
        .map((e) => ({ ...e, score: Math.max(1, e.wrong * 2 + e.doubts - Math.floor(e.correct / 2)) }))
        .sort((a, b) => b.score - a.score || b.lastSeen - a.lastSeen)
        .slice(0, 8);
      return { items };
    },
  }),

  askTutor: defineAction({
    description: "Answers a learner doubt using only the platform course content snippets supplied as context.",
    request: z.object({
      question: z.string().trim().min(1).max(500),
      context: z.string().max(6000),
      topicTitle: z.string().max(160).optional(),
    }),
    response: z.object({ answer: z.string() }),
    async handler(ctx, args) {
      const prompt = [
        "You are the AI tutor inside an AI & ML learning platform. Answer the learner's doubt using ONLY the course content below.",
        "Rules: stay strictly within the supplied content; if it does not cover the question, say so plainly and suggest the closest topic named in the content. Be concise (under 160 words), concrete, and use a small numeric example when the content supports one. Do not invent facts, formulas, or citations beyond the content. Plain text, no markdown headings.",
        args.topicTitle ? `The learner is currently on the topic page: ${args.topicTitle}.` : "",
        "",
        "COURSE CONTENT:",
        args.context || "(no matching built topic content found)",
        "",
        `LEARNER QUESTION: ${args.question}`,
      ].join("\n");
      const answer = await ctx.inference.complete(prompt, { schema: z.string(), timeout_secs: 60 });
      return { answer: answer.trim() };
    },
  }),
} satisfies ActionsModule;
