CREATE TABLE tutor_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  question TEXT NOT NULL,
  answer TEXT NOT NULL,
  topic_id TEXT,
  track TEXT,
  created_at INTEGER NOT NULL
);
--> statement-breakpoint
CREATE TABLE quiz_attempts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  topic_id TEXT NOT NULL,
  track TEXT NOT NULL,
  correct INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL
);
