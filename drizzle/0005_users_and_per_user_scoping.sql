CREATE TABLE users (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  email TEXT NOT NULL UNIQUE,
  password_hash TEXT,
  provider TEXT NOT NULL DEFAULT 'email',
  created_at INTEGER NOT NULL
);
--> statement-breakpoint
CREATE TABLE progress_new (
  user_id TEXT NOT NULL DEFAULT 'piyush',
  concept_id TEXT NOT NULL,
  done INTEGER NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (user_id, concept_id)
);
--> statement-breakpoint
INSERT INTO progress_new (user_id, concept_id, done, updated_at)
  SELECT 'piyush', concept_id, done, updated_at FROM progress;
--> statement-breakpoint
DROP TABLE progress;
--> statement-breakpoint
ALTER TABLE progress_new RENAME TO progress;
--> statement-breakpoint
CREATE TABLE quiz_best_new (
  user_id TEXT NOT NULL DEFAULT 'piyush',
  track TEXT NOT NULL,
  best INTEGER NOT NULL DEFAULT 0,
  total INTEGER NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (user_id, track)
);
--> statement-breakpoint
INSERT INTO quiz_best_new (user_id, track, best, total, updated_at)
  SELECT 'piyush', track, best, total, updated_at FROM quiz_best;
--> statement-breakpoint
DROP TABLE quiz_best;
--> statement-breakpoint
ALTER TABLE quiz_best_new RENAME TO quiz_best;
--> statement-breakpoint
ALTER TABLE tutor_history ADD COLUMN user_id TEXT NOT NULL DEFAULT 'piyush';
--> statement-breakpoint
ALTER TABLE quiz_attempts ADD COLUMN user_id TEXT NOT NULL DEFAULT 'piyush';
