# AI and ML Learning Platform

An interactive learning platform that teaches Artificial Intelligence and Machine Learning as **atomic concepts** — one idea at a time, each with a plain-language explanation, a worked example, the key formula or rule, common pitfalls, and a **playable, animated visualization** you can manipulate with sliders and buttons instead of just reading about it.

Built by **Piyush Kumar** ([@apiyush-12](https://github.com/apiyush-12)).

## Highlights

- **474 of 618 concepts are fully interactive** so far — **247 Machine Learning** + **227 Artificial Intelligence** — each with details, examples, and its own visualization. The remaining concepts are already mapped in the curriculum and are being built in batches.
- **Two separate tracks:** Machine Learning and Artificial Intelligence are kept apart end to end — separate dashboards, sections, topic pages, and quizzes — so classical ML never gets mixed up with LLMs and agents.
- **Structured navigation:** Dashboard → Track (ML / AI) → Section → Subtopics → a single focused topic page, with breadcrumbs so you always know where you are in the map.
- **Animated, hand-rolled SVG visualizations:** every built topic renders its mechanism live — gradient descent rolling downhill, attention weights lighting up, a Kalman filter tracking a noisy signal, MoE routers balancing experts, PPO clipping its objective — driven by real computed values, not canned animations.
- **Separate quizzes per track:** a 230-question bank for ML and a 230-question bank for AI, with best-score tracking per track.
- **AI tutor:** ask doubts from anywhere in the app (resizable/expandable panel). Answers are grounded in the platform's own course content. Your doubt history is saved, and topics you repeatedly ask about — or get wrong in quizzes — surface as **weak topics** on the dashboard for revision.
- **How Things Work:** 14 architecture explorers (6 ML + 8 AI) with 3D-style layered diagrams — zoom, rotate, hover/click a layer to pop it out, and an explode slider to pull the whole stack apart.
- **Progress tracking:** mark concepts done and watch per-section and per-track progress fill up; progress, quiz bests, tutor history, and quiz attempts persist in SQLite.

## Curriculum at a glance

**Machine Learning track** — Foundations & Data · Maths & Statistics · Data Preprocessing & Feature Engineering · How Models Learn · Regression · Classification (linear/probabilistic and distance/margin) · Trees & Ensembles · Model Evaluation · Unsupervised Learning · Hyperparameter Tuning & Model Selection · Time Series & Recommenders · ML in Production (MLOps basics).

**Artificial Intelligence track** — AI Foundations · Neural Networks · CNN & Sequence Models · Tokens & Language Input · Transformer Architecture · LLM Training · Generation & Inference · Embeddings, Vector Search & RAG · AI Agents & Agentic AI · Multimodal, Vision & Speech AI · Reinforcement Learning · Responsible AI.

Latest batch (batch 23) added forecasting ML — Exponential Smoothing & Holt-Winters, Vector Autoregression (VAR), GARCH Volatility Modeling, Walk-Forward Validation & Backtesting, Prediction Intervals for Forecasting — and advanced-RAG AI — HyDE, Query Decomposition & Multi-Query Retrieval, Self-RAG, Corrective RAG (CRAG), and RAPTOR Hierarchical Retrieval. Earlier batches covered SAM/flat minima/double descent, curriculum learning, model soups, ICA/NMF/Factor Analysis, MC Dropout and deep ensembles, BatchNorm vs LayerNorm, Mixup/CutMix, Focal Loss, PPO/GRPO alignment, HDBSCAN, Kalman filters, beam search, prompt caching, MoE routing, and attention variants.

## Tech stack

| Layer | Technology |
| --- | --- |
| UI | React 19 + TypeScript |
| Styling | Tailwind CSS v4 over semantic design tokens (`client/src/theme.css`), light/dark via `prefers-color-scheme` |
| Visualizations | Hand-rolled SVG components (no charting library for the concept viz), CSS keyframe animations |
| Data fetching | TanStack Query over typed server actions |
| Server | TypeScript actions (`server/src/actions.ts`) validated with Zod |
| Database | SQLite via Drizzle ORM — progress, quiz bests, tutor history, quiz attempts |
| AI tutor | Hosted model inference, grounded in the platform's own content snippets |
| Tooling | Bun (package manager + bundler), TypeScript strict mode |

## Project structure

```
.
├── client/
│   ├── index.html            # entry HTML
│   ├── build.mjs             # client bundle script
│   └── src/
│       ├── App.tsx           # dashboard, track/section/topic screens, routing
│       ├── main.tsx          # React entry point
│       ├── api.ts            # typed RPC client for server actions
│       ├── theme.css         # design tokens, animations, dark mode
│       ├── data/
│       │   ├── concepts.ts   # the full 618-concept curriculum map
│       │   └── content*.ts   # per-batch topic content (explanations, examples)
│       ├── viz*.tsx          # per-batch interactive visualizations
│       ├── quiz.tsx          # ML / AI quiz banks and quiz UI
│       ├── tutor.tsx         # AI tutor panel, history, weak topics
│       ├── how.tsx, how2.tsx # How Things Work architecture explorers
│       └── playground.tsx    # interactive playground screens
├── server/
│   └── src/
│       ├── actions.ts        # progress, quiz, tutor-history, weak-topic, ask-tutor actions
│       └── schema.ts         # Drizzle schema (SQLite tables)
├── drizzle/                  # SQL migrations
├── package.json
└── space.json                # hosted-runtime manifest
```

Content and visualizations are organized **by build batch** (`content.ts` … `content23.ts`, `viz.tsx` … `viz23.tsx`): each batch added 10 concepts (5 ML + 5 AI) with their content and visualizations together.

## Running locally

> **Honest note on the runtime:** this project was built for a hosted TypeScript runtime (a "space") that provides the `@hatch/space-sdk` package, the SQLite database binding, and model inference for the AI tutor. The source is complete and readable as-is, but it does **not** run standalone with a plain `bun install && bun run build` until those hosted pieces are replaced:
>
> - `@hatch/space-sdk` is referenced in `package.json` as a local file path (`file:/opt/hatch/...`) that only exists inside the hosted environment. It provides the typed action client (`createActionClient`), the shared React Query client, safe-area components, the build helper in `client/build.mjs`, and the server-side `defineAction` / `ctx.db` / `ctx.inference` APIs.
> - **Database:** server actions receive a Drizzle SQLite handle from the host (`ctx.db`). Standalone, you would create your own SQLite database, run the migrations in `drizzle/`, and pass that handle in.
> - **AI tutor:** the `askTutor` action calls hosted inference (`ctx.inference.complete`). Standalone, you would point it at your own LLM provider and supply your own API key via environment variables. No API keys or secrets are included in this repository.
> - **Action transport:** the client posts typed actions to the host; standalone, you need a small HTTP server that routes those action names to the handlers in `server/src/actions.ts`.
>
> Everything else — all 474 concept pages, visualizations, quizzes, and explorers — is self-contained React/TypeScript with no external data dependencies.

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

- [ ] Finish the remaining ~144 mapped concepts (continuing the 10-per-batch cadence) to reach full 618/618 interactive coverage
- [ ] Landing page + login/signup (Google or verified email) with per-user progress tracking
- [ ] Production deployment (Next.js-style standalone build with a hosted Postgres/MongoDB and real OAuth/email verification)
- [ ] More How Things Work explorers and deeper playgrounds

## References & inspiration

The visualization-first approach was inspired by:

- **Jay Alammar — [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)**
- **[TensorFlow Playground](https://playground.tensorflow.org/)**
- **Brendan Bycroft — [LLM Visualization](https://bbycroft.net/llm)**

## Author

**Piyush Kumar** — B.Tech CSE (Computer Networking), SRM Institute of Science and Technology. Portfolio: [piyussh.dev](https://piyussh.dev) · GitHub: [@apiyush-12](https://github.com/apiyush-12)
