# AI and ML Learning Platform

An interactive learning platform that teaches Artificial Intelligence and Machine Learning as **atomic concepts** — one idea at a time, each with a plain-language explanation, a worked example, the key formula or rule, common pitfalls, and a **playable, animated visualization** you can manipulate with sliders and buttons instead of just reading about it.

Built by **Piyush Kumar** ([@apiyush-12](https://github.com/apiyush-12)).

## Highlights

- **498 of 628 concepts are fully interactive** so far — **257 Machine Learning** + **241 Artificial Intelligence** — each with details, examples, and its own visualization. The concept map is **frozen at 628**: the remaining 130 mapped concepts (56 ML + 74 AI) will be built in batches with no further expansion of the map.
- **Two separate tracks:** Machine Learning and Artificial Intelligence are kept apart end to end — separate dashboards, sections, topic pages, and quizzes — so classical ML never gets mixed up with LLMs and agents.
- **Structured navigation:** Dashboard → Track (ML / AI) → Section → Subtopics → a single focused topic page, with breadcrumbs so you always know where you are in the map.
- **Animated, hand-rolled SVG visualizations:** every built topic renders its mechanism live — gradient descent rolling downhill, attention weights lighting up, a Kalman filter tracking a noisy signal, MoE routers balancing experts, PPO clipping its objective — driven by real computed values, not canned animations.
- **Separate quizzes per track:** a 250-question bank for ML and a 250-question bank for AI, with best-score tracking per track.
- **AI tutor:** ask doubts from anywhere in the app (resizable/expandable panel). Answers are grounded in the platform's own course content. Your doubt history is saved, and topics you repeatedly ask about — or get wrong in quizzes — surface as **weak topics** on the dashboard for revision.
- **How Things Work:** 14 architecture explorers (6 ML + 8 AI) with 3D-style layered diagrams — zoom, rotate, hover/click a layer to pop it out, and an explode slider to pull the whole stack apart.
- **Landing page + login/signup:** logged-out visitors land on a marketing page (live 498/628 stats, track cards, How Things Work preview, sample topics) and sign in before the dashboard — email/password, a clearly-labeled Google-prototype profile, or a shared guest profile. Successful sign-in redirects to the dashboard; deep links opened while logged out continue after sign-in.
- **Per-user tracking:** every learner profile keeps its own progress %, quiz bests/attempts, tutor history, and weak topics, isolated server-side by session. Switch user or log out from the dashboard header; the session is remembered across reloads. Pre-auth data was migrated to the owner's profile.
- **Progress tracking:** mark concepts done and watch per-section and per-track progress fill up; progress, quiz bests, tutor history, and quiz attempts persist in SQLite, scoped per user.

> **Honest note on auth (hosted prototype):** real Google OAuth and verified email cannot run inside the hosted runtime, so sign-in is a working prototype, labeled as such in-app: local profiles in SQLite, passwords stored only as PBKDF2-HMAC-SHA256 hashes with per-account random salts (never plaintext), server-issued session tokens (only their hashes stored), login throttling, and an owner-only claim for the migrated profile. No verification is faked. The production Next.js version replaces this with real Google OAuth + email verification (Clerk/Auth.js/Supabase Auth) and MongoDB Atlas or PostgreSQL.

## Curriculum at a glance

**Machine Learning track** — Foundations & Data · Maths & Statistics · Data Preprocessing & Feature Engineering · How Models Learn · Regression · Classification (linear/probabilistic and distance/margin) · Trees & Ensembles · Model Evaluation · Unsupervised Learning · Hyperparameter Tuning & Model Selection · Time Series & Recommenders · ML in Production (MLOps basics) · Reinforcement Learning.

**Artificial Intelligence track** — AI Foundations · Neural Networks · CNN & Sequence Models · Tokens & Language Input · Transformer Architecture · LLM Training · Generation & Inference · Embeddings, Vector Search & RAG · AI Agents & Agentic AI · Multimodal, Vision & Speech AI · Reinforcement Learning · Responsible AI.

Latest batch (batch 25) built foundations from the frozen map — ML: What is Machine Learning, Traditional Programming vs ML, Supervised Learning, Unsupervised Learning, and Regression vs Classification; AI: What is Artificial Intelligence, AI vs ML vs Deep Learning vs Generative AI, Narrow AI vs General AI, Classical AI Search (BFS/DFS), and A* Search & Heuristic. No new concepts were added: the map stays frozen at 628, with 130 remaining (56 ML + 74 AI). Batch 24 added classic reinforcement-learning ML (REINFORCE, Actor-Critic, DQN, TD/SARSA, Exploration Strategies) and agents AI (Reflexion, Agent Memory, Multi-Agent Debate, Toolformer, Agent Evaluation), and froze the map. Earlier batches covered forecasting (Holt-Winters, VAR, GARCH), advanced RAG (HyDE, Self-RAG, CRAG, RAPTOR), SAM/flat minima/double descent, curriculum learning, model soups, ICA/NMF/Factor Analysis, MC Dropout and deep ensembles, BatchNorm vs LayerNorm, Mixup/CutMix, Focal Loss, PPO/GRPO alignment, HDBSCAN, Kalman filters, beam search, prompt caching, MoE routing, and attention variants.

## Tech stack

| Layer | Technology |
| --- | --- |
| UI | React 19 + TypeScript |
| Styling | Tailwind CSS v4 over semantic design tokens (`client/src/theme.css`), light/dark via `prefers-color-scheme` |
| Visualizations | Hand-rolled SVG components (no charting library for the concept viz), CSS keyframe animations |
| Data fetching | TanStack Query over typed server actions |
| Server | TypeScript actions (`server/src/actions.ts`) validated with Zod |
| Database | SQLite via Drizzle ORM — users, sessions, login attempts, per-user progress, quiz bests, tutor history, quiz attempts |
| AI tutor | Hosted model inference, grounded in the platform's own content snippets |
| Tooling | Bun (package manager + bundler), TypeScript strict mode |

## Project structure

```
.
├── client/
│   ├── index.html            # entry HTML
│   ├── build.mjs             # client bundle script
│   └── src/
│       ├── App.tsx           # dashboard, track/section/topic screens, routing, auth gating
│       ├── landing.tsx       # landing page + login/signup screens (prototype auth)
│       ├── main.tsx          # React entry point
│       ├── api.ts            # typed RPC client for server actions
│       ├── theme.css         # design tokens, animations, dark mode
│       ├── data/
│       │   ├── concepts.ts   # the full 628-concept curriculum map (frozen)
│       │   └── content*.ts   # per-batch topic content (explanations, examples)
│       ├── viz*.tsx          # per-batch interactive visualizations
│       ├── quiz.tsx          # ML / AI quiz banks and quiz UI
│       ├── tutor.tsx         # AI tutor panel, history, weak topics
│       ├── how.tsx, how2.tsx # How Things Work architecture explorers
│       └── playground.tsx    # interactive playground screens
├── server/
│   └── src/
│       ├── actions.ts        # auth/session, progress, quiz, tutor-history, weak-topic, ask-tutor actions
│       └── schema.ts         # Drizzle schema (SQLite tables)
├── drizzle/                  # SQL migrations
├── package.json
└── space.json                # hosted-runtime manifest
```

Content and visualizations are organized **by build batch** (`content.ts` … `content25.ts`, `viz.tsx` … `viz25.tsx`): each batch added 10 concepts (5 ML + 5 AI) with their content and visualizations together.

## Deploying on Vercel

Deploy the production Next.js app in **[`web/`](web/README.md)** — set the Vercel project's **Root Directory to `web`** (do not deploy the repository root; it is the hosted-runtime export and its `@hatch/space-sdk` local dependency will fail `bun install` on Vercel). The `web/` app builds and runs with no environment variables in guest mode (progress in localStorage); adding `AUTH_SECRET`, `MONGODB_URI`, Google OAuth, and Resend env vars enables real Google sign-in, verified-email magic links, and per-user MongoDB data. See [`web/README.md`](web/README.md) for full setup.

## Running locally

> **Honest note on the runtime:** this project was built for a hosted TypeScript runtime (a "space") that provides the `@hatch/space-sdk` package, the SQLite database binding, and model inference for the AI tutor. The source is complete and readable as-is, but it does **not** run standalone with a plain `bun install && bun run build` until those hosted pieces are replaced:
>
> - `@hatch/space-sdk` is referenced in `package.json` as a local file path (`file:/opt/hatch/...`) that only exists inside the hosted environment. It provides the typed action client (`createActionClient`), the shared React Query client, safe-area components, the build helper in `client/build.mjs`, and the server-side `defineAction` / `ctx.db` / `ctx.inference` APIs.
> - **Database:** server actions receive a Drizzle SQLite handle from the host (`ctx.db`). Standalone, you would create your own SQLite database, run the migrations in `drizzle/`, and pass that handle in.
> - **AI tutor:** the `askTutor` action calls hosted inference (`ctx.inference.complete`). Standalone, you would point it at your own LLM provider and supply your own API key via environment variables. No API keys or secrets are included in this repository.
> - **Action transport:** the client posts typed actions to the host; standalone, you need a small HTTP server that routes those action names to the handlers in `server/src/actions.ts`.
>
> Everything else — all 498 concept pages, visualizations, quizzes, and explorers — is self-contained React/TypeScript with no external data dependencies.

With those pieces provided (or inside the hosted runtime), the workflow is:

```bash
# install dependencies (Bun 1.3+)
bun install

# typecheck client + server
bun run typecheck

# build server actions and the client bundle
bun run build
```

Environment variables: none are required by the app code itself in the hosted runtime. A standalone port would need whatever your replacement inference provider requires (for example, an LLM API key) — keep those in a local `.env` file, which is git-ignored.

## Roadmap

- [ ] Finish the remaining 130 mapped concepts (56 ML + 74 AI, continuing the 10-per-batch cadence) to reach full 628/628 interactive coverage — the concept map is frozen at 628, so no new concepts will be added
- [x] Landing page + login/signup with per-user progress tracking (hosted prototype auth: local profiles, hashed passwords, server sessions — see honest note above)
- [x] Production Next.js app in `web/` (Vercel-deployable, guest mode with no env vars; Auth.js Google OAuth + Resend verified email + MongoDB per-user data when env vars are configured — live key setup/testing pending)
- [ ] More How Things Work explorers and deeper playgrounds

## References & inspiration

The visualization-first approach was inspired by:

- **Jay Alammar — [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)**
- **[TensorFlow Playground](https://playground.tensorflow.org/)**
- **Brendan Bycroft — [LLM Visualization](https://bbycroft.net/llm)**

## Author

**Piyush Kumar** — B.Tech CSE (Computer Networking), SRM Institute of Science and Technology. Portfolio: [piyussh.dev](https://piyussh.dev) · GitHub: [@apiyush-12](https://github.com/apiyush-12)
