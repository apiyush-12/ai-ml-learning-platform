DROP TABLE IF EXISTS entry_details;
--> statement-breakpoint
DROP TABLE IF EXISTS entries;
--> statement-breakpoint
CREATE TABLE progress (
  concept_id TEXT PRIMARY KEY,
  done INTEGER NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL
);
