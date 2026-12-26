import { integer, primaryKey, sqliteTable, text } from "drizzle-orm/sqlite-core";

// Local learner profiles (hosted-prototype auth). Passwords are stored only
// as SHA-256 hashes, never plaintext. Real Google OAuth / email verification
// arrives with the production version; see the in-app prototype note.
export const users = sqliteTable("users", {
  id: text("id").primaryKey(),
  name: text("name").notNull(),
  email: text("email").notNull().unique(),
  passwordHash: text("password_hash"),
  provider: text("provider").notNull().default("email"),
  createdAt: integer("created_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
});

export const progress = sqliteTable("progress", {
  userId: text("user_id").notNull().default("piyush"),
  conceptId: text("concept_id").notNull(),
  done: integer("done").notNull().default(0),
  updatedAt: integer("updated_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
}, (t) => [primaryKey({ columns: [t.userId, t.conceptId] })]);

export const tutorHistory = sqliteTable("tutor_history", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  userId: text("user_id").notNull().default("piyush"),
  question: text("question").notNull(),
  answer: text("answer").notNull(),
  topicId: text("topic_id"),
  track: text("track"),
  createdAt: integer("created_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
});

export const quizAttempts = sqliteTable("quiz_attempts", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  userId: text("user_id").notNull().default("piyush"),
  topicId: text("topic_id").notNull(),
  track: text("track").notNull(),
  correct: integer("correct").notNull().default(0),
  createdAt: integer("created_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
});

export const quizBest = sqliteTable("quiz_best", {
  userId: text("user_id").notNull().default("piyush"),
  track: text("track").notNull(),
  best: integer("best").notNull().default(0),
  total: integer("total").notNull().default(0),
  updatedAt: integer("updated_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
}, (t) => [primaryKey({ columns: [t.userId, t.track] })]);

// Server-issued sessions: the client holds an unguessable token; only its
// SHA-256 hash is stored. Every data action derives the learner from the
// session, never from a caller-supplied user id.
export const sessions = sqliteTable("sessions", {
  tokenHash: text("token_hash").primaryKey(),
  userId: text("user_id").notNull(),
  createdAt: integer("created_at", { mode: "timestamp_ms" })
    .notNull()
    .$defaultFn(() => new Date()),
  expiresAt: integer("expires_at", { mode: "timestamp_ms" }).notNull(),
});

export const loginAttempts = sqliteTable("login_attempts", {
  email: text("email").primaryKey(),
  failures: integer("failures").notNull().default(0),
  windowStart: integer("window_start", { mode: "timestamp_ms" }).notNull(),
});
