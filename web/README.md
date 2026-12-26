# Concept Atlas — AI & ML, visualized

A structured learning platform for AI and ML: a dashboard splits into ML and
AI tracks, each track into sections and subtopics, and every concept gets its
own page with an explanation, an interactive visualization/animation, and
worked examples.

Current state:

- **498 of 628 concepts** on the frozen concept map are interactive
  (257 ML + 241 AI). The map is frozen — remaining concepts get finished,
  not expanded.
- **Quizzes:** 250 questions per track (ML and AI), with per-user best scores
  and weak-topic tracking from wrong answers and tutor doubts.
- **How Things Work:** 14 explorers (6 ML + 8 AI) with layered, zoomable
  diagrams.
- **AI tutor:** answers only from the supplied course content (under 160
  words), says plainly when a question is not covered, and keeps per-user
  history. Without an OpenAI key it returns an honest "not configured"
  fallback instead of a made-up answer.
- **Accounts:** real Google sign-in with **only three env vars**
  (`AUTH_SECRET`, `AUTH_GOOGLE_ID`, `AUTH_GOOGLE_SECRET`) — JWT sessions, no
  database needed; learner data lives in localStorage namespaced by the
  signed-in email. Optional upgrades: `MONGODB_URI` moves sessions + per-user
  data into MongoDB, and Resend vars (with Mongo) add verified-email magic
  links.
- **Guest mode (deploy before keys):** with no env vars set, the app still
  deploys and runs fully — landing, all topics/quizzes/explorers, and
  progress/quiz/tutor data in the browser's localStorage. The login page
  lists the env vars still needed; real sign-in activates automatically
  once they are set in Vercel and redeployed.

## Stack

- Next.js 16.5.3 (App Router) + React 19.2.5, TypeScript (strict)
- Auth.js v5 (`next-auth` 5.0.0-beta.32), Google provider with JWT sessions
  by default; MongoDB adapter + database sessions + Resend magic links when
  the optional vars are set
- MongoDB (`mongodb` ^6 driver, optional) — Atlas in production
- TanStack React Query 5, Zod 4 for API validation
- Tailwind CSS 4 (PostCSS), fonts via a runtime Google Fonts stylesheet
  (Newsreader + IBM Plex Mono) so builds never fetch fonts at build time
- Bun 1.3.10 as package manager; deploy target is Vercel

Layout:

- `src/platform/` — the interactive UI (tracks, topics, quizzes, explorers, tutor)
- `src/app/` — thin server routes that resolve the session and hand the UI its
  starting path; `src/app/api/platform/route.ts` is the per-user data API
  (`POST { action, args }`, session-authenticated, zod-validated)
- `src/auth.ts` / `src/auth.config.ts` / `src/middleware.ts` — Auth.js setup
- `src/lib/mongodb.ts` — lazy, server-only MongoDB client

## Local development

```bash
bun install
cp .env.example .env.local   # then fill in the values — see setup below
bun dev                      # http://localhost:3000
bun run typecheck            # tsc --noEmit
bun run build                # production build
```

The app builds and runs with no env vars set (MongoDB connects lazily, pages
that read the session are `force-dynamic`): it serves guest mode, with learner
data in localStorage. **Google sign-in needs only `AUTH_SECRET` +
`AUTH_GOOGLE_ID` + `AUTH_GOOGLE_SECRET`** (setup steps a+b below) — add them and
redeploy, no code change and no database required.

## Setup

For **Google sign-in you need only two things**: a Google OAuth client and an
`AUTH_SECRET` (steps a+b). MongoDB (step c) and Resend (step d) are optional
upgrades. Put local values in `.env.local`, production values in Vercel
(step e). **Never commit `.env.local` or paste real secrets into code,
issues, or chat** — `.gitignore` already excludes `.env*` except
`.env.example`.

### a) Google OAuth → `AUTH_GOOGLE_ID`, `AUTH_GOOGLE_SECRET`

1. In the [Google Cloud Console](https://console.cloud.google.com), create a
   project (or pick an existing one).
2. **APIs & Services → OAuth consent screen**: choose **External**, set the
   app name (e.g. *Concept Atlas*) and a support email, and add the
   `email` and `profile` scopes. While the app is in *Testing* status, only
   accounts you list as test users can sign in — publish it when ready for
   everyone.
3. **APIs & Services → Credentials → Create credentials → OAuth client ID**,
   application type **Web application**.
4. Add **Authorized JavaScript origins**:

   ```
   http://localhost:3000
   https://YOUR-DOMAIN
   ```

5. Add **Authorized redirect URIs** (exact — no trailing slash):

   ```
   http://localhost:3000/api/auth/callback/google
   https://YOUR-DOMAIN/api/auth/callback/google
   ```

   Add the production URI once you know the domain (step e), and add a
   matching pair for any preview domain you want Google sign-in on.
6. Copy the client ID and client secret into `AUTH_GOOGLE_ID` and
   `AUTH_GOOGLE_SECRET`.

Note: Google accounts are **not** auto-linked to an existing magic-link
account with the same email (`allowDangerousEmailAccountLinking` stays off),
so a user who first signs up by email and later clicks "Continue with
Google" with the same address will get an account-linking error rather than
a silent merge. That is the safe default.

### b) Auth secret → `AUTH_SECRET` (that's all Google sign-in needs)

Generate a secret (use a different one in production):

```bash
openssl rand -base64 32
# or
bunx auth secret
```

`AUTH_URL` is optional: Auth.js infers the URL on Vercel. Set it only for a
custom domain or local dev (`http://localhost:3000`), no trailing slash.
`NEXTAUTH_URL` is the legacy NextAuth v4 name for the same thing — Auth.js v5
reads `AUTH_URL`; set `NEXTAUTH_URL` to the same value only if some other
tooling asks for it.

The AI tutor answers from the platform's own course content with **no API
key required** (extractive engine over the bundled topics). Optionally set
`GEMINI_API_KEY` (from [Google AI Studio](https://aistudio.google.com/apikey))
and/or `OPENAI_API_KEY` (from [platform.openai.com](https://platform.openai.com) →
API keys) to have an LLM generate the answer instead, grounded on the same
retrieved content. **Multi-model routing:** candidates are tried in order —
Gemini chain (`gemini-2.5-flash` → `gemini-2.5-flash-lite` →
`gemini-flash-latest` → `gemini-2.0-flash` → `gemini-2.0-flash-lite`), then
OpenAI chain (`gpt-4o-mini` → `gpt-4.1-mini` → `gpt-4o`) — re-routing to the
next model on rate limit/quota (429), retired model (404), 5xx, timeout, or
empty response; a bad key (401/403) skips that provider. If every model
fails, the extractive answer is used. `GEMINI_MODEL` / `OPENAI_MODEL` set the
preferred first model per provider; `TUTOR_MODELS` overrides the whole chain
(e.g. `gemini:gemini-2.5-flash,openai:gpt-4o-mini`).

### c) Optional upgrade: MongoDB Atlas → `MONGODB_URI`

1. Create a free account at [mongodb.com/atlas](https://www.mongodb.com/atlas)
   and create a **free (M0) cluster**.
2. **Database Access** → add a database user with a strong password
   (role: *Read and write to any database* is fine for this app, or scope it
   to the `concept-atlas` database).
3. **Network Access** → add an IP access entry. For Vercel, whose functions
   run from changing IPs, add `0.0.0.0/0` (allow from anywhere) and rely on
   the database user's credentials — that is the standard Vercel + Atlas
   setup. If you later move to fixed-IP hosting, tighten this to those IPs.
   For local-only development you can instead allow just your current IP.
4. **Database → Connect → Drivers** → copy the connection string and put the
   database name in the path:

   ```
   mongodb+srv://<db-user>:<db-password>@<cluster>.mongodb.net/concept-atlas?retryWrites=true&w=majority
   ```

   URL-encode any special characters in the password. This is `MONGODB_URI`.
   Auth.js collections (`users`, `accounts`, `sessions`,
   `verification_tokens`) and app collections (`progress`, `quiz_best`,
   `quiz_attempts`, `tutor_history`) are created automatically on first use,
   indexes included.

### d) Optional upgrade: Resend (magic-link email) → `AUTH_RESEND_KEY`, `EMAIL_FROM`

1. Create an account at [resend.com](https://resend.com).
2. **API Keys → Create API Key** (sending access is enough). This is
   `AUTH_RESEND_KEY`.
3. **Domains → Add Domain** and add the DNS records Resend gives you
   (SPF/DKIM) at your DNS provider, then wait for verification. Once verified,
   set `EMAIL_FROM` to an address on that domain, e.g.
   `Concept Atlas <login@yourdomain.com>`.
4. Testing shortcut: `EMAIL_FROM=onboarding@resend.dev` works without a
   domain, but Resend only delivers those emails to the Resend account
   owner's own address. Fine for checking the flow yourself; not usable for
   real users.

Magic links expire and are single-use; Auth.js stores the verification
tokens in MongoDB.

### e) Deploy to Vercel

1. In [Vercel](https://vercel.com): **Add New → Project → Import**
   `apiyush-12/ai-ml-learning-platform`. Framework preset: Next.js.
   **Set Root Directory to `web`** — this app lives in the repo's `web/`
   folder. (The repo root is the hosted-prototype export; it depends on a
   local `@hatch/space-sdk` file package and will fail `bun install` on
   Vercel. Do not deploy the root.)
   You can deploy immediately with **no env vars**: the site comes up in
   guest mode. Then add the vars below and redeploy to enable real sign-in.
2. For Google sign-in add just the first two rows under
   **Settings → Environment Variables** (Production, and Preview if you want
   sign-in on preview deployments — previews also need their domain added to
   the Google redirect URIs):

   | Variable | Value |
   | --- | --- |
   | `AUTH_SECRET` | fresh production secret from step (b) |
   | `AUTH_GOOGLE_ID` / `AUTH_GOOGLE_SECRET` | from step (a) |
   | `AUTH_RESEND_KEY` | optional, from step (d) |
   | `EMAIL_FROM` | optional, verified-domain sender from step (d) |
   | `MONGODB_URI` | optional, Atlas string from step (c) |
   | `AUTH_URL` | optional — Auth.js infers it on Vercel; set for custom domains |
   | `NEXTAUTH_URL` | optional, same as `AUTH_URL` |
   | `OPENAI_API_KEY` / `OPENAI_MODEL` | optional, tutor generation only |
   | `GEMINI_API_KEY` / `GEMINI_MODEL` | optional alternative to OpenAI for tutor generation |

3. Deploy. Then, with the real production domain:
   - add `https://YOUR-DOMAIN/api/auth/callback/google` to the Google OAuth
     client's redirect URIs and `https://YOUR-DOMAIN` to its JavaScript
     origins (step a);
   - if you attach a custom domain later, repeat both updates for it.
4. Test checklist:
   - [ ] Landing page loads signed out; `/dashboard` redirects to
         `/login?callbackUrl=%2Fdashboard`.
   - [ ] **Google login** completes and lands on the dashboard.
   - [ ] **Magic link** (only if Mongo+Resend configured): request one from
         `/login`, open the email, and confirm the link signs you in.
   - [ ] Mark a concept done, take a quiz, ask the tutor a question; sign
         out and back in — **progress, quiz best, and tutor history persist**.
   - [ ] Sign in as a **second user** (different Google account or email) and
         confirm they see none of the first user's progress or history.
   - [ ] With no LLM key set, the tutor still answers from course content
         (try “How does RAG retrieval work with cosine similarity?”).

## Security notes

- Secrets live only in `.env.local` (local) and Vercel env vars (production).
  `.env*` is git-ignored except `.env.example`, which contains no real values.
- The platform API derives the user id from the server session on every
  request and strips any client-sent `userId`/`sessionToken`; all args are
  zod-validated with length caps.
- Middleware gates protected routes from the session cookie (JWT verified on
  the edge in Google-only mode; database sessions are re-verified server-side
  when MongoDB is configured).
- Rotate `AUTH_SECRET`, the Google client secret, the Resend key, and the
  Atlas password if any of them ever leak; rotating `AUTH_SECRET` signs
  everyone out.
