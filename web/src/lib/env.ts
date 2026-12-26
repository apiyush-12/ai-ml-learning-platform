// Which production services are configured, derived from env presence only
// (never values). Edge-safe: no Node APIs, no secrets leave this module.
//
// Deploy-now contract: with NO env vars set the app still runs fully in
// guest mode (landing, all topics/quizzes/explorers, progress in
// localStorage).
//
// Google-only contract: AUTH_SECRET + AUTH_GOOGLE_ID + AUTH_GOOGLE_SECRET
// is enough for real Google sign-in (JWT sessions, no database). Learner
// data then lives in localStorage namespaced by the signed-in email.
// Adding MONGODB_URI upgrades to the MongoDB adapter + database sessions +
// per-user MongoDB data; adding AUTH_RESEND_KEY + EMAIL_FROM (with Mongo)
// additionally enables verified-email magic links.

const has = (name: string) => Boolean(process.env[name]?.trim());

export const secretConfigured = has("AUTH_SECRET");
export const googleConfigured = has("AUTH_GOOGLE_ID") && has("AUTH_GOOGLE_SECRET");
export const resendConfigured = has("AUTH_RESEND_KEY") && has("EMAIL_FROM");
export const mongoConfigured = has("MONGODB_URI");

/** Real Google sign-in works: secret + Google client. No database needed. */
export const googleAuthConfigured = secretConfigured && googleConfigured;

/** Magic links need the adapter (verification tokens), so Resend requires Mongo. */
export const emailAuthConfigured = secretConfigured && mongoConfigured && resendConfigured;

/** Any real Auth.js sign-in can work (Google-only, email-only, or both). */
export const authConfigured = googleAuthConfigured || emailAuthConfigured;

/** The only vars needed for Google sign-in, minus the ones already set. */
export const missingGoogleEnv: string[] = [
  ...(!secretConfigured ? ["AUTH_SECRET"] : []),
  ...(!has("AUTH_GOOGLE_ID") ? ["AUTH_GOOGLE_ID"] : []),
  ...(!has("AUTH_GOOGLE_SECRET") ? ["AUTH_GOOGLE_SECRET"] : []),
];

/** Back-compat name: what the login page lists when sign-in is not configured. */
export const missingAuthEnv: string[] = missingGoogleEnv;
