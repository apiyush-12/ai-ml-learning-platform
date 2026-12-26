// Which production services are configured, derived from env presence only
// (never values). Edge-safe: no Node APIs, no secrets leave this module.
//
// Deploy-now contract: with NO env vars set the app still runs fully in
// guest mode (landing, all topics/quizzes/explorers, progress in
// localStorage). Real Google / verified-email sign-in + MongoDB per-user
// data activate automatically once the vars below are set in Vercel.

const has = (name: string) => Boolean(process.env[name]?.trim());

export const googleConfigured = has("AUTH_GOOGLE_ID") && has("AUTH_GOOGLE_SECRET");
export const resendConfigured = has("AUTH_RESEND_KEY") && has("EMAIL_FROM");
export const mongoConfigured = has("MONGODB_URI");

/** Real Auth.js sign-in can work: secret + database + at least one provider. */
export const authConfigured =
  has("AUTH_SECRET") && mongoConfigured && (googleConfigured || resendConfigured);

/** Env var names still needed for full real auth (for the login page). */
export const missingAuthEnv: string[] = [
  ...(!has("AUTH_SECRET") ? ["AUTH_SECRET"] : []),
  ...(!mongoConfigured ? ["MONGODB_URI"] : []),
  ...(!googleConfigured ? ["AUTH_GOOGLE_ID", "AUTH_GOOGLE_SECRET"] : []),
  ...(!resendConfigured ? ["AUTH_RESEND_KEY", "EMAIL_FROM"] : []),
];
