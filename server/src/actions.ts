import { defineAction, z, type ActionsModule, type Ctx } from "@hatch/space-sdk";
import { and, desc, eq, sql } from "drizzle-orm";
import * as schema from "./schema";

/* Hosted-prototype auth: local learner profiles in this platform's SQLite
   database. Passwords are stored only as SHA-256 hashes. Real Google OAuth
   and verified email arrive with the production Next.js version — the UI
   labels this clearly and never fakes verification.
   Pre-auth data (progress, quiz, tutor history) was migrated to the legacy
   profile id "piyush" by migration 0005; ensureLegacyProfile materialises
   that profile row on first use so the existing learner keeps everything. */

const LEGACY_ID = "piyush";
const GUEST_ID = "guest";

const userShape = z.object({
  id: z.string(), name: z.string(), email: z.string(), provider: z.string(),
});
const authResponse = z.object({
  status: z.enum(["ok", "error"]),
  message: z.string(),
  user: userShape.nullable(),
  sessionToken: z.string().nullable(),
});
type AuthResult = z.infer<typeof authResponse>;
const authErr = (message: string): AuthResult =>
  ({ status: "error", message, user: null, sessionToken: null });

const emailField = z.string().trim().toLowerCase().min(3).max(160)
  .regex(/^[^\s@]+@[^\s@]+\.[^\s@]+$/, "Enter a valid email address.");
const sessionTokenField = z.string().trim().min(16).max(200);

async function sha256Hex(text: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}
// PBKDF2-HMAC-SHA256 with a unique random salt per account (WebCrypto).
// Stored as pbkdf2$<iterations>$<saltHex>$<hashHex>. The legacy single
// SHA-256 format is still verified so earlier prototype accounts keep
// working, and is upgraded on next successful login.
const PBKDF2_ITERATIONS = 120_000;
const toHex = (bytes: Uint8Array) =>
  [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");
const fromHex = (hex: string) =>
  new Uint8Array((hex.match(/../g) ?? []).map((h) => parseInt(h, 16)));

async function pbkdf2Hex(password: string, salt: Uint8Array, iterations: number): Promise<string> {
  const key = await crypto.subtle.importKey(
    "raw", new TextEncoder().encode(password), "PBKDF2", false, ["deriveBits"]);
  const bits = await crypto.subtle.deriveBits(
    { name: "PBKDF2", hash: "SHA-256", salt: salt.buffer as ArrayBuffer, iterations }, key, 256);
  return toHex(new Uint8Array(bits));
}

async function hashPassword(_email: string, password: string): Promise<string> {
  const salt = crypto.getRandomValues(new Uint8Array(16));
  return `pbkdf2$${PBKDF2_ITERATIONS}$${toHex(salt)}$${await pbkdf2Hex(password, salt, PBKDF2_ITERATIONS)}`;
}

async function verifyPassword(email: string, password: string, stored: string): Promise<boolean> {
  if (stored.startsWith("pbkdf2$")) {
    const [, iter, saltHex, hashHex] = stored.split("$");
    if (!iter || !saltHex || !hashHex) return false;
    return (await pbkdf2Hex(password, fromHex(saltHex), Number(iter))) === hashHex;
  }
  return stored === (await sha256Hex(`concept-atlas:${email}:${password}`));
}

// Login throttling: 10 failures per email per 15 minutes, then a pause.
const LOGIN_WINDOW_MS = 15 * 60 * 1000;
const LOGIN_MAX_FAILURES = 10;

async function loginThrottled(ctx: Ctx, email: string): Promise<boolean> {
  const db = ctx.db<typeof schema>();
  const rows = await db.select().from(schema.loginAttempts)
    .where(eq(schema.loginAttempts.email, email));
  const row = rows[0];
  if (!row) return false;
  if (Date.now() - row.windowStart.getTime() > LOGIN_WINDOW_MS) return false;
  return row.failures >= LOGIN_MAX_FAILURES;
}

async function recordLoginFailure(ctx: Ctx, email: string) {
  const db = ctx.db<typeof schema>();
  const rows = await db.select().from(schema.loginAttempts)
    .where(eq(schema.loginAttempts.email, email));
  const row = rows[0];
  const now = new Date();
  if (!row || now.getTime() - row.windowStart.getTime() > LOGIN_WINDOW_MS) {
    await db.insert(schema.loginAttempts)
      .values({ email, failures: 1, windowStart: now })
      .onConflictDoUpdate({ target: schema.loginAttempts.email, set: { failures: 1, windowStart: now } });
  } else {
    await db.update(schema.loginAttempts)
      .set({ failures: row.failures + 1 })
      .where(eq(schema.loginAttempts.email, email));
  }
}

async function clearLoginFailures(ctx: Ctx, email: string) {
  const db = ctx.db<typeof schema>();
  await db.delete(schema.loginAttempts).where(eq(schema.loginAttempts.email, email));
}

const SESSION_MS = 30 * 24 * 60 * 60 * 1000;

async function authOk(ctx: Ctx, user: z.infer<typeof userShape>, message: string): Promise<AuthResult> {
  const db = ctx.db<typeof schema>();
  const token = `${crypto.randomUUID()}.${crypto.randomUUID()}`;
  await db.insert(schema.sessions).values({
    tokenHash: await sha256Hex(token),
    userId: user.id,
    expiresAt: new Date(Date.now() + SESSION_MS),
  });
  return { status: "ok", message, user, sessionToken: token };
}

/** Derives the learner from a server-issued session token. Throws a
    readable error for missing/expired sessions; never trusts a user id. */
async function requireUserId(ctx: Ctx, sessionToken: string): Promise<string> {
  const db = ctx.db<typeof schema>();
  const rows = await db.select().from(schema.sessions)
    .where(eq(schema.sessions.tokenHash, await sha256Hex(sessionToken)));
  const session = rows[0];
  if (!session || session.expiresAt.getTime() < Date.now())
    throw new Error("Your session has expired — log in again.");
  return session.userId;
}

async function ensureLegacyProfile(ctx: Ctx) {
  const db = ctx.db<typeof schema>();
  const rows = await db.select().from(schema.users).where(eq(schema.users.id, LEGACY_ID));
  const legacy = rows[0];
  if (legacy && legacy.provider === "legacy" && !legacy.passwordHash
      && legacy.email !== "piyush@concept-atlas.local") {
    await db.update(schema.users).set({ email: "piyush@concept-atlas.local" })
      .where(eq(schema.users.id, LEGACY_ID));
  }
  if (rows.length === 0) {
    await db.insert(schema.users).values({
      id: LEGACY_ID, name: "Piyush Kumar",
      email: "piyush@concept-atlas.local", provider: "legacy",
    }).onConflictDoNothing();
  }
}

async function ensureGuestProfile(ctx: Ctx) {
  const db = ctx.db<typeof schema>();
  const rows = await db.select().from(schema.users).where(eq(schema.users.id, GUEST_ID));
  if (rows.length === 0) {
    await db.insert(schema.users).values({
      id: GUEST_ID, name: "Guest learner",
      email: "guest@concept-atlas.local", provider: "guest",
    }).onConflictDoNothing();
  }
}

const publicUser = (u: typeof schema.users.$inferSelect) =>
  ({ id: u.id, name: u.name, email: u.email, provider: u.provider });

export const Actions = {
  signUp: defineAction({
    description: "Creates a new local learner profile with a hashed password (prototype auth).",
    request: z.object({
      name: z.string().trim().min(2).max(80),
      email: emailField,
      password: z.string().min(8).max(72),
    }),
    response: authResponse,
    async handler(ctx, args): Promise<AuthResult> {
      const db = ctx.db<typeof schema>();
      await ensureLegacyProfile(ctx);
      const existing = await db.select().from(schema.users).where(eq(schema.users.email, args.email));
      if (existing.length > 0)
        return authErr("An account with this email already exists. Log in instead.");
      const id = crypto.randomUUID();
      await db.insert(schema.users).values({
        id, name: args.name, email: args.email,
        passwordHash: await hashPassword(args.email, args.password),
        provider: "email",
      });
      ctx.invalidateQueries();
      return authOk(ctx, { id, name: args.name, email: args.email, provider: "email" },
        "Account created — welcome to Concept Atlas.");
    },
  }),

  logIn: defineAction({
    description: "Logs in to a local learner profile by email and password (prototype auth).",
    request: z.object({
      email: emailField,
      password: z.string().min(1).max(72),
    }),
    response: authResponse,
    async handler(ctx, args): Promise<AuthResult> {
      const db = ctx.db<typeof schema>();
      await ensureLegacyProfile(ctx);
      if (await loginThrottled(ctx, args.email))
        return authErr("Too many failed attempts for this email. Wait 15 minutes and try again.");
      const rows = await db.select().from(schema.users).where(eq(schema.users.email, args.email));
      const user = rows[0];
      if (!user) { await recordLoginFailure(ctx, args.email); return authErr("No account found for this email. Create an account first."); }
      if (!user.passwordHash) {
        if (user.provider === "legacy") {
          // First sign-in claims the migrated profile and sets its password.
          // Owner-only: the verified platform identity must be the owner, so
          // no other viewer can take over the migrated data.
          if (ctx.viewer?.isOwner !== true)
            return authErr("This migrated profile can only be claimed by the workspace owner. Create your own account instead.");
          if (args.password.length < 8)
            return authErr("First sign-in sets your password — choose at least 8 characters.");
          await db.update(schema.users)
            .set({ passwordHash: await hashPassword(args.email, args.password), provider: "email" })
            .where(eq(schema.users.id, user.id));
          ctx.invalidateQueries();
          return authOk(ctx, publicUser(user),
            "Welcome back — your existing progress, quiz scores and tutor history are here. Password set for next time.");
        }
        return authErr(user.provider === "guest"
          ? "That is the shared guest profile — use “Explore as guest” instead."
          : "This profile was created with the Google prototype button — use that to continue.");
      }
      if (!(await verifyPassword(args.email, args.password, user.passwordHash))) {
        await recordLoginFailure(ctx, args.email);
        return authErr("Incorrect password for this email. Try again.");
      }
      await clearLoginFailures(ctx, args.email);
      if (!user.passwordHash.startsWith("pbkdf2$")) {
        await db.update(schema.users)
          .set({ passwordHash: await hashPassword(args.email, args.password) })
          .where(eq(schema.users.id, user.id));
      }
      return authOk(ctx, publicUser(user), `Welcome back, ${user.name.split(" ")[0]}.`);
    },
  }),

  googlePrototype: defineAction({
    description: "Prototype Google sign-in: creates or continues a local profile by name, email and a profile password. No real Google OAuth runs in the hosted version.",
    request: z.object({
      name: z.string().trim().min(2).max(80),
      email: emailField,
      password: z.string().min(8).max(72),
    }),
    response: authResponse,
    async handler(ctx, args): Promise<AuthResult> {
      const db = ctx.db<typeof schema>();
      await ensureLegacyProfile(ctx);
      const rows = await db.select().from(schema.users).where(eq(schema.users.email, args.email));
      const existing = rows[0];
      if (existing) {
        if (existing.provider !== "google-prototype" || !existing.passwordHash)
          return authErr("This email already has an account — log in with email and password.");
        if (await loginThrottled(ctx, args.email))
          return authErr("Too many failed attempts for this email. Wait 15 minutes and try again.");
        if (!(await verifyPassword(args.email, args.password, existing.passwordHash))) {
          await recordLoginFailure(ctx, args.email);
          return authErr("Incorrect password for this Google prototype profile. Try again.");
        }
        await clearLoginFailures(ctx, args.email);
        return authOk(ctx, publicUser(existing), `Welcome back, ${existing.name.split(" ")[0]}.`);
      }
      const id = crypto.randomUUID();
      await db.insert(schema.users).values({
        id, name: args.name, email: args.email, provider: "google-prototype",
        passwordHash: await hashPassword(args.email, args.password),
      });
      ctx.invalidateQueries();
      return authOk(ctx, { id, name: args.name, email: args.email, provider: "google-prototype" },
        "Prototype Google profile created — welcome to Concept Atlas.");
    },
  }),

  guestLogin: defineAction({
    description: "Enters the shared guest learner profile, which keeps its own separate progress.",
    request: z.object({}),
    response: authResponse,
    async handler(ctx): Promise<AuthResult> {
      const db = ctx.db<typeof schema>();
      await ensureGuestProfile(ctx);
      const rows = await db.select().from(schema.users).where(eq(schema.users.id, GUEST_ID));
      const guest = rows[0];
      if (!guest) return authErr("Guest profile unavailable. Try creating an account.");
      return authOk(ctx, publicUser(guest), "Exploring as guest — progress is kept in the guest profile.");
    },
  }),

  getProfile: defineAction({
    description: "Returns the learner profile for a server-issued session token, or null if the session is invalid or expired.",
    request: z.object({ sessionToken: sessionTokenField }),
    response: z.object({ user: userShape.nullable() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      await ensureLegacyProfile(ctx);
      let userId: string;
      try { userId = await requireUserId(ctx, args.sessionToken); }
      catch { return { user: null }; }
      const rows = await db.select().from(schema.users).where(eq(schema.users.id, userId));
      const user = rows[0];
      return { user: user ? publicUser(user) : null };
    },
  }),

  logOut: defineAction({
    description: "Revokes the current session token server-side.",
    request: z.object({ sessionToken: sessionTokenField }),
    response: z.object({ ok: z.boolean() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      await db.delete(schema.sessions)
        .where(eq(schema.sessions.tokenHash, await sha256Hex(args.sessionToken)));
      ctx.invalidateQueries();
      return { ok: true };
    },
  }),

  getProgress: defineAction({
    description: "Returns the ids of concepts this learner has marked done.",
    request: z.object({ sessionToken: sessionTokenField }),
    response: z.object({ doneIds: z.array(z.string()) }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const userId = await requireUserId(ctx, args.sessionToken);
      const rows = await db.select().from(schema.progress)
        .where(eq(schema.progress.userId, userId));
      return { doneIds: rows.filter((r) => r.done === 1).map((r) => r.conceptId) };
    },
  }),

  setProgress: defineAction({
    description: "Marks one concept done or not done for this learner and persists it.",
    request: z.object({
      sessionToken: sessionTokenField,
      conceptId: z.string().trim().min(1).max(120),
      done: z.boolean(),
    }),
    response: z.object({ conceptId: z.string(), done: z.boolean() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const userId = await requireUserId(ctx, args.sessionToken);
      const existing = await db.select().from(schema.progress)
        .where(and(eq(schema.progress.userId, userId), eq(schema.progress.conceptId, args.conceptId)));
      if (existing.length > 0) {
        await db.update(schema.progress)
          .set({ done: args.done ? 1 : 0, updatedAt: new Date() })
          .where(and(eq(schema.progress.userId, userId), eq(schema.progress.conceptId, args.conceptId)));
      } else {
        await db.insert(schema.progress).values({
          userId: userId, conceptId: args.conceptId, done: args.done ? 1 : 0,
        });
      }
      ctx.invalidateQueries();
      return { conceptId: args.conceptId, done: args.done };
    },
  }),

  getQuizBest: defineAction({
    description: "Returns this learner's best quiz score per track (ML and AI).",
    request: z.object({ sessionToken: sessionTokenField }),
    response: z.object({
      best: z.array(z.object({ track: z.string(), best: z.number(), total: z.number() })),
    }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const userId = await requireUserId(ctx, args.sessionToken);
      const rows = await db.select().from(schema.quizBest)
        .where(eq(schema.quizBest.userId, userId));
      return { best: rows.map((r) => ({ track: r.track, best: r.best, total: r.total })) };
    },
  }),

  setQuizBest: defineAction({
    description: "Records a finished quiz score for this learner, keeping it only if it beats their stored best for that track.",
    request: z.object({
      sessionToken: sessionTokenField,
      track: z.enum(["ML", "AI"]),
      score: z.number().int().min(0).max(100),
      total: z.number().int().min(1).max(100),
    }),
    response: z.object({ track: z.string(), best: z.number(), total: z.number(), isNewBest: z.boolean() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const userId = await requireUserId(ctx, args.sessionToken);
      const existing = await db.select().from(schema.quizBest)
        .where(and(eq(schema.quizBest.userId, userId), eq(schema.quizBest.track, args.track)));
      const prev = existing[0];
      const prevPct = prev && prev.total > 0 ? prev.best / prev.total : -1;
      const isNewBest = args.score / args.total > prevPct;
      if (isNewBest) {
        if (prev) {
          await db.update(schema.quizBest)
            .set({ best: args.score, total: args.total, updatedAt: new Date() })
            .where(and(eq(schema.quizBest.userId, userId), eq(schema.quizBest.track, args.track)));
        } else {
          await db.insert(schema.quizBest).values({
            userId: userId, track: args.track, best: args.score, total: args.total,
          });
        }
        ctx.invalidateQueries();
        return { track: args.track, best: args.score, total: args.total, isNewBest };
      }
      return { track: args.track, best: prev?.best ?? args.score, total: prev?.total ?? args.total, isNewBest };
    },
  }),

  saveTutorHistory: defineAction({
    description: "Saves one tutor question and answer to this learner's history.",
    request: z.object({
      sessionToken: sessionTokenField,
      question: z.string().trim().min(1).max(500),
      answer: z.string().trim().min(1).max(4000),
      topicId: z.string().trim().min(1).max(120).nullable().optional(),
      track: z.enum(["ML", "AI"]).nullable().optional(),
    }),
    response: z.object({ id: z.number() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const userId = await requireUserId(ctx, args.sessionToken);
      const inserted = await db.insert(schema.tutorHistory).values({
        userId: userId,
        question: args.question,
        answer: args.answer,
        topicId: args.topicId ?? null,
        track: args.track ?? null,
      }).returning({ id: schema.tutorHistory.id });
      // Keep only this learner's most recent 100 doubts.
      await db.run(sql`DELETE FROM tutor_history WHERE user_id = ${userId} AND id NOT IN (SELECT id FROM tutor_history WHERE user_id = ${userId} ORDER BY created_at DESC, id DESC LIMIT 100)`);
      ctx.invalidateQueries();
      return { id: inserted[0]?.id ?? 0 };
    },
  }),

  getTutorHistory: defineAction({
    description: "Returns this learner's recent tutor doubts, newest first (capped at 30).",
    request: z.object({ sessionToken: sessionTokenField }),
    response: z.object({
      items: z.array(z.object({
        id: z.number(), question: z.string(), answer: z.string(),
        topicId: z.string().nullable(), track: z.string().nullable(), createdAt: z.number(),
      })),
    }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const userId = await requireUserId(ctx, args.sessionToken);
      const rows = await db.select().from(schema.tutorHistory)
        .where(eq(schema.tutorHistory.userId, userId))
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
    request: z.object({ sessionToken: sessionTokenField }),
    response: z.object({ cleared: z.number() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const userId = await requireUserId(ctx, args.sessionToken);
      const rows = await db.select({ id: schema.tutorHistory.id }).from(schema.tutorHistory)
        .where(eq(schema.tutorHistory.userId, userId));
      await db.delete(schema.tutorHistory).where(eq(schema.tutorHistory.userId, userId));
      ctx.invalidateQueries();
      return { cleared: rows.length };
    },
  }),

  recordQuizAnswer: defineAction({
    description: "Records one quiz answer (topic and correct/incorrect) for this learner's weak-topic tracking.",
    request: z.object({
      sessionToken: sessionTokenField,
      topicId: z.string().trim().min(1).max(120),
      track: z.enum(["ML", "AI"]),
      correct: z.boolean(),
    }),
    response: z.object({ ok: z.boolean() }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const userId = await requireUserId(ctx, args.sessionToken);
      await db.insert(schema.quizAttempts).values({
        userId: userId, topicId: args.topicId, track: args.track,
        correct: args.correct ? 1 : 0,
      });
      ctx.invalidateQueries();
      return { ok: true };
    },
  }),

  getWeakTopics: defineAction({
    description: "Returns this learner's weak topics from quiz mistakes and repeated tutor doubts, strongest signal first.",
    request: z.object({ sessionToken: sessionTokenField }),
    response: z.object({
      items: z.array(z.object({
        topicId: z.string(), wrong: z.number(), correct: z.number(),
        doubts: z.number(), lastSeen: z.number(), score: z.number(),
      })),
    }),
    async handler(ctx, args) {
      const db = ctx.db<typeof schema>();
      const userId = await requireUserId(ctx, args.sessionToken);
      const attempts = await db.select().from(schema.quizAttempts)
        .where(eq(schema.quizAttempts.userId, userId));
      const doubts = await db.select().from(schema.tutorHistory)
        .where(eq(schema.tutorHistory.userId, userId));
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
