"use client";

// "How Things Work" expansion — 6 ML explorers + 2 AI explorers, same layered
// 3D standard as how.tsx, each with a small live demo (ExplorerExtra2).
import { useMemo, useState, type ReactNode } from "react";
import type { Explorer } from "./how";

const C = ["#2dd4bf", "#7dd3fc", "#a79bff", "#f2c14e", "#f472b6", "#a3e635", "#fb923c", "#38bdf8", "#e879f9", "#34d399"];

export const MORE_EXPLORERS: Explorer[] = [
  {
    id: "ml-lifecycle",
    track: "ML",
    title: "How an ML Model Trains End-to-End",
    tagline: "Raw data at the bottom, a monitored production model at the top — and a loop back when the world drifts.",
    intro: "Training is one layer in a much taller stack. Follow a churn-prediction model from messy raw tables to a deployed API, then watch data drift slowly rot its accuracy until monitoring triggers a retrain. Most real ML engineering lives in the layers around the model, not the model itself.",
    accent: "#2dd4bf",
    layers: [
      { name: "Raw Data", short: "tables, logs, events", does: "Everything starts as messy reality: database tables, click logs, sensor readings, labels collected weeks late. Volume is rarely the problem — representativeness is. If last year's customers differ from next month's, no algorithm saves you.", io: "DB tables + event logs → one dataset", formula: "garbage in, gospel out — never", topicId: "ml-data-cleaning", topicTitle: "Data Cleaning & Class Imbalance", color: C[0] as string },
      { name: "Data Cleaning", short: "missing, dupes, outliers", does: "Missing values are imputed or dropped, duplicates removed, impossible values (age = −3, price = ₹0) fixed, and class imbalance measured. Every decision here is fitted on training data only, or it leaks.", io: "messy rows → trustworthy rows", formula: "fit cleaners on train, apply to all", topicId: "ml-data-cleaning", topicTitle: "Data Cleaning & Class Imbalance", color: C[1] as string },
      { name: "Feature Engineering", short: "raw fields → signal", does: "Raw fields become model-ready features: categories one-hot encoded, numbers scaled, dates exploded into day-of-week and days-since-signup, ratios like spend-per-visit invented. Good features beat fancy models surprisingly often.", io: "columns → feature matrix X", formula: "X shape = [rows × features]", topicId: "ml-one-hot-encoding", topicTitle: "One-Hot Encoding", color: C[2] as string },
      { name: "Train / Validation / Test Split", short: "honest exam papers", does: "Data is split before any fitting: train to learn, validation to tune, test touched once at the end for an honest score. For time-based data, split by time — shuffling the future into training is leakage.", io: "dataset → 70 / 15 / 15", formula: "test set = used once, believed", topicId: "ml-train-test-split", topicTitle: "Train-Test Split & Cross-Validation", color: C[3] as string },
      { name: "Model Training", short: "fit parameters to data", does: "The algorithm adjusts its parameters to minimize a loss on the training set — gradient descent for linear models and networks, greedy splits for trees. Hyperparameters (depth, learning rate) are chosen on validation, never on test.", io: "X_train, y_train → fitted model", formula: "minimize loss(θ) over θ", topicId: "ml-gradient-descent", topicTitle: "Gradient Descent", color: C[4] as string },
      { name: "Evaluation", short: "score it honestly", does: "The frozen model faces the test set: accuracy, precision/recall, ROC-AUC, calibration — chosen to match the business cost of each error type. A 99% accurate fraud model that catches nothing is worthless.", io: "predictions vs truth → metrics", formula: "pick the metric = pick the behaviour", topicId: "ml-confusion-matrix", topicTitle: "Confusion Matrix, Precision, Recall & F1", color: C[5] as string },
      { name: "Deployment", short: "model → live API", does: "The model is packaged with its exact preprocessing pipeline and served behind an API or batch job. Version everything: data snapshot, code, features, weights — so any prediction can be reproduced and rolled back.", io: "fitted pipeline → prediction endpoint", formula: "ship the pipeline, not just weights", topicId: "ml-data-leakage", topicTitle: "Data Leakage & Pipelines", color: C[6] as string },
      { name: "Monitoring & Drift", short: "the world moves", does: "Live inputs and accuracy are watched for drift: feature distributions shift (new user segment), relationships change (new pricing). Accuracy decays silently unless monitored — then fresh data triggers retraining and the loop closes.", io: "live traffic → drift alarms → retrain", formula: "models expire; monitor the expiry", topicId: "ml-data-drift-model-drift", topicTitle: "MLOps: Data & Model Drift", color: C[7] as string },
    ],
  },
  {
    id: "gradient-boosting",
    track: "ML",
    title: "How Gradient Boosting Builds Trees",
    tagline: "Each new tree is trained only on the mistakes the ensemble still makes.",
    intro: "XGBoost and LightGBM win tabular competitions by building trees sequentially, not independently. Tree 1 makes a rough prediction; tree 2 learns the residuals (the errors); tree 3 learns what remains. Step through the demo below and watch the residuals shrink — the learning rate controls how much each tree is trusted.",
    accent: "#a3e635",
    layers: [
      { name: "Initial Prediction", short: "start with the average", does: "Before any tree, predict the mean (regression) or log-odds (classification) for everyone. This constant is the ensemble's starting point — deliberately dumb, so every later tree has clear errors to fix.", io: "y values → ŷ₀ = mean(y)", formula: "F₀(x) = argmin Σ L(y, c)", topicId: "ml-cost-function-loss-function", topicTitle: "Cost Functions & Loss", color: C[0] as string },
      { name: "Residuals", short: "the current mistakes", does: "Residual = actual − predicted for every row. For squared-error loss these residuals are exactly the negative gradient — which is why it's called gradient boosting. The next tree's target is this error column.", io: "y − ŷ → residual per row", formula: "rᵢ = yᵢ − F(xᵢ) = −∂L/∂F", topicId: "ml-gradient-boosting", topicTitle: "Gradient Boosting & XGBoost", color: C[1] as string },
      { name: "Shallow Tree on Residuals", short: "fit the errors", does: "A small decision tree (depth 3–6) is trained to predict the residuals from the features. It finds regions where the ensemble systematically over- or under-predicts.", io: "X, residuals → correction tree", formula: "tree ≈ argmin Σ (rᵢ − h(xᵢ))²", topicId: "ml-decision-tree", topicTitle: "Decision Trees: Entropy & Gini", color: C[2] as string },
      { name: "Learning-Rate Shrinkage", short: "trust each tree a little", does: "The tree's correction is multiplied by a small learning rate η (0.01–0.3) before adding. Small steps generalize better but need more trees — the classic η vs n_estimators tradeoff.", io: "correction × η", formula: "F ← F + η · h(x),  η ≈ 0.1", topicId: "ml-gradient-boosting", topicTitle: "Gradient Boosting & XGBoost", color: C[3] as string },
      { name: "Repeat: New Residuals", short: "errors keep shrinking", does: "Recompute residuals against the updated ensemble and fit the next tree. Early trees fix big structure; later trees polish details. Training error falls monotonically — which is exactly why you must watch validation error.", io: "updated ŷ → smaller residuals", formula: "Fₘ = Fₘ₋₁ + η·hₘ", topicId: "ml-bias-variance-tradeoff", topicTitle: "Bias–Variance & Overfitting", color: C[4] as string },
      { name: "Early Stopping", short: "stop before overfitting", does: "Track validation loss each round; when it stops improving, stop and keep the best iteration. This is boosting's main overfitting brake, alongside depth, subsampling and L1/L2 penalties in XGBoost.", io: "val loss curve → best round", formula: "stop when val loss ↑ for k rounds", topicId: "ml-hyperparameter-tuning", topicTitle: "Hyperparameter Tuning", color: C[5] as string },
      { name: "Final Ensemble", short: "sum of small corrections", does: "Prediction = initial constant + η × (sum of all trees). Hundreds of weak, shallow trees add up to one strong model — each tree only ever had to explain what the previous ones missed.", io: "x → F₀ + η·Σ hₘ(x)", formula: "strong = Σ weak, sequentially", topicId: "ml-gradient-boosting", topicTitle: "Gradient Boosting & XGBoost", color: C[6] as string },
    ],
  },
  {
    id: "random-forest",
    track: "ML",
    title: "How a Random Forest Votes",
    tagline: "Hundreds of trees, each trained on a different shuffled view of the data, outvote each other's mistakes.",
    intro: "A single deep decision tree memorizes noise. A random forest grows many trees on bootstrap samples with random feature subsets, then averages their votes. The trees' errors are uncorrelated, so they cancel — variance drops without adding bias. Add trees in the demo and watch the vote stabilize.",
    accent: "#34d399",
    layers: [
      { name: "Bootstrap Sampling", short: "bagging: resample rows", does: "Each tree gets its own dataset: n rows drawn with replacement from the n training rows. About 63% of rows appear (some twice); the rest are 'out-of-bag' — a free validation set for that tree.", io: "n rows → n rows with repeats", formula: "P(row never drawn) ≈ 36.8%", topicId: "ml-random-forest", topicTitle: "Random Forest & Bagging", color: C[0] as string },
      { name: "Random Feature Subsets", short: "decorrelate the trees", does: "At every split, only a random subset of features (√p for classification) may compete. This stops one dominant feature from making every tree identical — diversity is what makes averaging work.", io: "p features → √p candidates per split", formula: "max_features = √p", topicId: "ml-feature-selection-filter-methods", topicTitle: "Feature Selection", color: C[1] as string },
      { name: "Deep Unpruned Trees", short: "low bias, high variance", does: "Each tree grows deep, splitting by Gini/entropy until leaves are nearly pure. Individually they overfit badly — that's fine, because their mistakes point in different directions.", io: "bootstrap sample → deep tree", formula: "deep tree: bias ↓, variance ↑", topicId: "ml-decision-tree", topicTitle: "Decision Trees: Entropy & Gini", color: C[2] as string },
      { name: "Parallel Training", short: "trees don't talk", does: "Unlike boosting, forest trees are independent — train them all at once across cores. No sequential error-chasing, so forests are hard to overfit by adding trees; more trees only stabilize the vote.", io: "300 trees trained in parallel", formula: "independent ⇒ embarrassingly parallel", topicId: "ml-random-forest", topicTitle: "Random Forest & Bagging", color: C[3] as string },
      { name: "Majority Vote / Averaging", short: "the crowd decides", does: "Classification: each tree votes a class, majority wins (vote share ≈ probability). Regression: average the trees' numbers. Averaging m uncorrelated predictors cuts variance roughly m-fold.", io: "300 votes → one prediction", formula: "Var(mean) ≈ ρσ² + (1−ρ)σ²/m", topicId: "ml-bias-variance-tradeoff", topicTitle: "Bias–Variance & Overfitting", color: C[4] as string },
      { name: "Out-of-Bag Score", short: "free honest validation", does: "Each row is predicted only by trees that never saw it (~37% of the forest). That out-of-bag accuracy estimates generalization without holding out a separate validation set.", io: "OOB predictions → accuracy estimate", formula: "OOB ≈ cross-validation, free", topicId: "ml-train-test-split", topicTitle: "Train-Test Split & Cross-Validation", color: C[5] as string },
    ],
  },
  {
    id: "recommendation",
    track: "ML",
    title: "How a Recommendation System Works",
    tagline: "Millions of items narrowed to a few hundred, then ranked for you — in milliseconds.",
    intro: "YouTube, Amazon and Spotify can't score every item with a heavy model. So recommendation is a funnel: cheap candidate generation retrieves a few hundred plausible items, a rich ranking model scores those, and re-ranking enforces diversity and business rules. Every click then feeds back as training data.",
    accent: "#f472b6",
    layers: [
      { name: "User & Item Embeddings", short: "taste as vectors", does: "Users and items are embedded into the same vector space (matrix factorization or two-tower networks) so that 'user likes item' becomes 'vectors point the same way'. Learned from clicks, watches and purchases — collaborative filtering.", io: "user, item → vectors in ℝ^d", formula: "score ≈ u · v", topicId: "ml-recommender-systems", topicTitle: "Recommendation & Collaborative Filtering", color: C[0] as string },
      { name: "Candidate Generation", short: "millions → hundreds", does: "Approximate nearest-neighbor search over item embeddings (plus rules: trending, similar-to-last-watched, followed creators) retrieves a few hundred candidates fast. Recall matters here; precision comes later.", io: "10M items → ~500 candidates", formula: "ANN search ≈ milliseconds", topicId: "ai-vector-index", topicTitle: "Vector Index: HNSW & IVF", color: C[1] as string },
      { name: "Feature Store", short: "fresh context", does: "For each candidate, features are assembled: user history, item stats, time, device, context. The same feature definitions must serve training and serving, or training-serving skew silently degrades the model.", io: "candidate → feature vector", formula: "train features ≡ serve features", topicId: "ml-data-leakage", topicTitle: "Data Leakage & Pipelines", color: C[2] as string },
      { name: "Ranking Model", short: "score every candidate", does: "A heavy model (gradient boosting or deep net) predicts P(click), P(watch), expected watch time for each candidate, combining them into one utility score. This is where personalization gets precise.", io: "500 candidates → 500 scores", formula: "score = w₁P(click) + w₂E[watch] + …", topicId: "ml-gradient-boosting", topicTitle: "Gradient Boosting & XGBoost", color: C[3] as string },
      { name: "Re-Ranking", short: "diversity & rules", does: "The top list is adjusted: dedupe near-identical items, mix categories so the feed isn't 20 videos on one topic, apply freshness, safety and business rules. Pure score order is rarely the best experience.", io: "ranked list → balanced list", formula: "relevance + diversity + policy", topicId: "ml-fairness-bias-in-ml", topicTitle: "Fairness & Bias in ML", color: C[4] as string },
      { name: "Feedback Loop", short: "clicks become data", does: "Impressions, clicks, skips and watch time are logged and become tomorrow's training data. The danger: the model only learns from what it showed — feedback loops can narrow taste unless exploration is deliberately injected.", io: "user actions → new training rows", formula: "exploit + explore, or stagnate", topicId: "ml-active-learning", topicTitle: "Active Learning", color: C[5] as string },
    ],
  },
  {
    id: "kmeans",
    track: "ML",
    title: "How K-Means Clustering Works",
    tagline: "Assign points to the nearest center, move centers to their points, repeat until nothing moves.",
    intro: "K-Means finds groups in unlabeled data with two alternating steps. It always converges — but only to a local optimum, so initialization (k-means++) and the choice of K matter. Run the iterations in the demo and watch inertia fall each round.",
    accent: "#7dd3fc",
    layers: [
      { name: "Choose K & Initialize", short: "how many groups?", does: "You pick K upfront — K-Means cannot discover it. Centroids start at K chosen points; k-means++ spreads them out (each next center sampled far from existing ones) for much better convergence.", io: "data + K → K initial centroids", formula: "k-means++: sample ∝ distance²", topicId: "ml-k-means-clustering", topicTitle: "K-Means Clustering", color: C[0] as string },
      { name: "Assign Step", short: "nearest centroid wins", does: "Every point joins its nearest centroid by Euclidean distance, carving space into Voronoi regions. Features must be scaled first, or the largest-range feature dominates every distance.", io: "points → cluster labels", formula: "label = argmin_k ‖x − μ_k‖²", topicId: "ml-feature-scaling", topicTitle: "Feature Scaling", color: C[1] as string },
      { name: "Update Step", short: "centroids move to means", does: "Each centroid moves to the mean of its assigned points — the point minimizing total squared distance to the cluster. That's the 'means' in K-Means.", io: "cluster points → new centroid", formula: "μ_k = mean of cluster k", topicId: "ml-k-means-clustering", topicTitle: "K-Means Clustering", color: C[2] as string },
      { name: "Iterate to Convergence", short: "assign, update, repeat", does: "Repeat assign/update. Inertia (total squared distance to centroids) strictly decreases each round and is bounded below, so it must converge — usually in under 20 iterations. Different starts can land in different optima; run several and keep the best.", io: "inertia ↓ each round → stable", formula: "inertia = Σ ‖x − μ_label‖²", topicId: "ml-k-means-clustering", topicTitle: "K-Means Clustering", color: C[3] as string },
      { name: "Choosing K: Elbow", short: "inertia vs K curve", does: "Run for K = 1…10 and plot inertia: it always falls, but the 'elbow' where gains flatten suggests a natural K. Silhouette score gives a second opinion on cluster separation.", io: "K sweep → elbow / silhouette", formula: "elbow = diminishing returns point", topicId: "ml-hyperparameter-tuning", topicTitle: "Hyperparameter Tuning", color: C[4] as string },
      { name: "Use the Clusters", short: "segments, compression, features", does: "Clusters become customer segments, image color palettes, or a categorical feature for a downstream model. Remember K-Means assumes round, similar-sized clusters — elongated shapes need DBSCAN or Gaussian mixtures.", io: "labels → segments / features", formula: "round clusters only — check shape", topicId: "ml-dbscan-epsilon-minpts", topicTitle: "DBSCAN & Hierarchical Clustering", color: C[5] as string },
    ],
  },
  {
    id: "cross-validation",
    track: "ML",
    title: "How Cross-Validation Prevents Overfitting",
    tagline: "Rotate which data is the exam, so no single lucky split can fool you.",
    intro: "One train/test split gives one noisy score — and tuning against it quietly overfits the test set. K-fold cross-validation rotates the held-out fold so every row is tested exactly once, and the spread of fold scores tells you how much to trust the mean.",
    accent: "#fb923c",
    layers: [
      { name: "Split into K Folds", short: "usually K = 5 or 10", does: "Shuffle (stratified for classification, so each fold keeps class ratios) and cut the data into K equal folds. Time-series data uses expanding windows instead — never shuffle the future into the past.", io: "dataset → 5 stratified folds", formula: "stratify: same class % per fold", topicId: "ml-train-test-split", topicTitle: "Train-Test Split & Cross-Validation", color: C[0] as string },
      { name: "Fold 1 as Validation", short: "train on 4, test on 1", does: "Train on folds 2–5, evaluate on fold 1. The model never sees fold 1 during training, so the score is honest for that slice.", io: "train 80% → score on 20%", formula: "score₁ = metric(model₋₁, fold₁)", topicId: "ml-train-test-split", topicTitle: "Train-Test Split & Cross-Validation", color: C[1] as string },
      { name: "Rotate Through All Folds", short: "every row tested once", does: "Repeat K times, each fold taking its turn as validation. You train K models and collect K scores; every row contributed exactly one honest prediction.", io: "K rounds → K scores", formula: "each row: train K−1×, test 1×", topicId: "ml-train-test-split", topicTitle: "Train-Test Split & Cross-Validation", color: C[2] as string },
      { name: "Pipeline Inside the Fold", short: "the leakage trap", does: "Scaling, imputation and feature selection must be refit inside each training fold. Fitting the scaler on all data first leaks validation statistics into training and inflates every score — the most common CV bug.", io: "preprocess fit on train folds only", formula: "fit_transform(train) → transform(val)", topicId: "ml-data-leakage", topicTitle: "Data Leakage & Pipelines", color: C[3] as string },
      { name: "Mean ± Std of Scores", short: "estimate + uncertainty", does: "Average the K scores for the performance estimate; the standard deviation shows stability. 0.91 ± 0.01 is a model you can ship; 0.91 ± 0.08 is a coin flip wearing a costume.", io: "K scores → mean ± std", formula: "report both, always", topicId: "ml-bias-variance-tradeoff", topicTitle: "Bias–Variance & Overfitting", color: C[4] as string },
      { name: "Tune, Then Retrain on All", short: "final model uses everything", does: "Use CV scores to pick hyperparameters and model type. Then retrain the winner on 100% of the data for deployment — more data, same recipe. The CV estimate remains your honest expectation.", io: "best config → refit on all data", formula: "select by CV, ship refit-on-all", topicId: "ml-hyperparameter-tuning", topicTitle: "Hyperparameter Tuning", color: C[5] as string },
    ],
  },
  {
    id: "diffusion",
    track: "AI",
    title: "How Diffusion Generates an Image",
    tagline: "Start from pure static; remove a little noise, guided by your prompt, fifty times.",
    intro: "Stable Diffusion and friends learn one skill: given a noisy image, predict the noise in it. Generation runs that skill in reverse — start from random static and repeatedly subtract predicted noise, steered by the text prompt, until a picture condenses out. Step the denoising in the demo.",
    accent: "#e879f9",
    layers: [
      { name: "Text Prompt Encoding", short: "words → conditioning vector", does: "A text encoder (CLIP or T5) turns 'a lighthouse at dusk, oil painting' into embeddings that will steer every denoising step via cross-attention.", io: "prompt → text embeddings", formula: "conditioning c = TextEncoder(prompt)", topicId: "ai-clip-contrastive-learning", topicTitle: "CLIP & Multimodal Models", color: C[0] as string },
      { name: "Pure Noise Latent", short: "static in latent space", does: "Generation starts from Gaussian noise — not in pixels but in a compressed latent space (64×64 for a 512×512 image), which makes each step far cheaper. The random seed fixes this starting static, hence reproducible images.", io: "seed → noise latent z_T", formula: "z_T ~ N(0, I)", topicId: "ai-diffusion-models-noise-denoising", topicTitle: "Diffusion Models: Noise & Denoising", color: C[1] as string },
      { name: "Noise Prediction (U-Net / DiT)", short: "what noise is in here?", does: "The network looks at the noisy latent, the timestep, and the prompt embeddings, and predicts the noise component. Training taught it this by adding known noise to real images at every level.", io: "(z_t, t, prompt) → predicted noise ε̂", formula: "ε̂ = model(z_t, t, c)", topicId: "ai-diffusion-models-noise-denoising", topicTitle: "Diffusion Models: Noise & Denoising", color: C[2] as string },
      { name: "Classifier-Free Guidance", short: "prompt strength dial", does: "The model runs twice: with the prompt and without. Guidance extrapolates away from the unconditional prediction toward the prompted one — higher scale, stronger prompt adherence, less diversity, more artifacts past ~12.", io: "ε_uncond, ε_cond → guided ε", formula: "ε = ε_u + s·(ε_c − ε_u), s ≈ 7", topicId: "ai-diffusion-models-noise-denoising", topicTitle: "Diffusion Models: Noise & Denoising", color: C[3] as string },
      { name: "Denoising Step", short: "subtract a little noise", does: "A scheduler (DDPM, DDIM, Euler) uses the predicted noise to step to a slightly cleaner latent z_{t−1}. Early steps decide composition; late steps add texture and detail. 20–50 steps is typical.", io: "z_t → z_{t−1} (cleaner)", formula: "z_{t−1} = scheduler(z_t, ε̂, t)", topicId: "ai-diffusion-models-noise-denoising", topicTitle: "Diffusion Models: Noise & Denoising", color: C[4] as string },
      { name: "VAE Decode to Pixels", short: "latent → image", does: "After the final step, a VAE decoder expands the clean latent into full-resolution pixels. The whole expensive loop happened in compressed space; only this last layer touches pixels.", io: "clean latent → 512×512 image", formula: "image = VAE_decode(z₀)", topicId: "ai-gan-generative-adversarial-network", topicTitle: "GANs: Generator vs Discriminator", color: C[5] as string },
    ],
  },
  {
    id: "llm-inference",
    track: "AI",
    title: "How LLM Inference Serving Works",
    tagline: "Why tokens stream, why the first one is slow, and how one GPU serves hundreds of chats at once.",
    intro: "Serving an LLM is a scheduling and memory problem. Prefill processes your whole prompt at once (compute-bound); decode then generates one token at a time (memory-bound), re-reading the KV cache each step. Continuous batching interleaves many users' decodes so the GPU never idles.",
    accent: "#38bdf8",
    layers: [
      { name: "Request Queue", short: "prompts wait their turn", does: "Incoming chat requests queue at the serving engine (vLLM, TensorRT-LLM). The scheduler admits requests as GPU memory allows — admission control is what keeps latency predictable under load.", io: "HTTP requests → scheduler queue", formula: "admit only if KV memory fits", topicId: "ai-kv-cache", topicTitle: "KV Cache", color: C[0] as string },
      { name: "Prefill Phase", short: "read the whole prompt", does: "The full prompt runs through the transformer in parallel, computing Keys/Values for every prompt token. This is compute-bound and sets time-to-first-token — long prompts, slow first token.", io: "prompt tokens → KV cache filled", formula: "TTFT ∝ prompt length", topicId: "ai-transformer-block-full", topicTitle: "Transformer Block: Residual, Norm & FFN", color: C[1] as string },
      { name: "KV Cache Memory", short: "remember every token", does: "Keys and Values for all past tokens are stored so decode never recomputes them. The cache grows with sequence length × batch × layers — usually the real limit on concurrency, managed in blocks like virtual memory (PagedAttention).", io: "K,V per token per layer", formula: "cache = 2·layers·seq·d·bytes", topicId: "ai-kv-cache", topicTitle: "KV Cache", color: C[2] as string },
      { name: "Decode Phase", short: "one token per step", does: "Each step runs the model on just the newest token, attending over the cached K/V, and samples the next token. Memory-bandwidth-bound: weights are re-read from GPU memory every step, which is why tokens stream at a steady rate.", io: "last token + KV cache → next token", formula: "1 forward pass = 1 token", topicId: "ai-temperature", topicTitle: "Temperature & Sampling", color: C[3] as string },
      { name: "Continuous Batching", short: "many chats, one GPU", does: "Instead of waiting for a whole batch to finish, the scheduler swaps sequences in and out every step: finished requests leave, queued ones join mid-flight. GPU utilization and throughput jump several-fold.", io: "dozens of sequences stepped together", formula: "batch membership changes per step", topicId: "ai-speculative-decoding", topicTitle: "Speculative Decoding", color: C[4] as string },
      { name: "Streaming Response", short: "tokens as they land", does: "Each sampled token is streamed to the client immediately (server-sent events), so reading starts after the first token, not the last. Stop conditions — EOS token, max length, stop strings — end the sequence and free its KV blocks.", io: "token stream → chat UI", formula: "perceived latency = TTFT, not total", topicId: "ai-structured-output-json-mode", topicTitle: "Structured Outputs & Function Calling", color: C[5] as string },
    ],
  },
];

export const MORE_SHAPES: Record<string, string> = {
  "Raw Data": "tables + logs", "Data Cleaning": "[rows × cols] cleaned", "Feature Engineering": "X [n × p]",
  "Train / Validation / Test Split": "70 / 15 / 15", "Model Training": "parameters θ", "Evaluation": "metrics on test",
  "Deployment": "prediction API", "Monitoring & Drift": "drift alarms",
  "Initial Prediction": "ŷ₀ = mean(y)", "Residuals": "r [n]", "Shallow Tree on Residuals": "depth 3–6 tree",
  "Learning-Rate Shrinkage": "η ≈ 0.1", "Repeat: New Residuals": "r shrinking", "Early Stopping": "best round",
  "Final Ensemble": "F₀ + η·Σhₘ",
  "Bootstrap Sampling": "n rows, with repeats", "Random Feature Subsets": "√p per split",
  "Deep Unpruned Trees": "pure leaves", "Parallel Training": "300 trees at once",
  "Majority Vote / Averaging": "votes → prediction", "Out-of-Bag Score": "≈37% held out per tree",
  "User & Item Embeddings": "u, v ∈ ℝ^d", "Candidate Generation": "10M → ~500", "Feature Store": "[500 × features]",
  "Ranking Model": "500 scores", "Re-Ranking": "balanced top list", "Feedback Loop": "clicks → training data",
  "Choose K & Initialize": "K centroids", "Assign Step": "labels [n]", "Update Step": "μ_k = cluster mean",
  "Iterate to Convergence": "inertia ↓", "Choosing K: Elbow": "inertia vs K", "Use the Clusters": "segments",
  "Split into K Folds": "5 folds", "Fold 1 as Validation": "train 80 / val 20", "Rotate Through All Folds": "5 scores",
  "Pipeline Inside the Fold": "no leakage", "Mean ± Std of Scores": "0.91 ± 0.01", "Tune, Then Retrain on All": "refit 100%",
  "Text Prompt Encoding": "text embeddings", "Pure Noise Latent": "z_T ~ N(0,I)", "Noise Prediction (U-Net / DiT)": "ε̂ predicted",
  "Classifier-Free Guidance": "scale s ≈ 7", "Denoising Step": "z_t → z_{t−1}", "VAE Decode to Pixels": "512×512 image",
  "Request Queue": "scheduler", "Prefill Phase": "prompt → KV cache", "KV Cache Memory": "grows with seq × batch",
  "Decode Phase": "1 token / step", "Continuous Batching": "sequences swap per step", "Streaming Response": "SSE token stream",
};

/* ---------- shared bits for the live demos ---------- */
function DemoShell({ label, title, children }: { label: string; title: string; children: ReactNode }) {
  return (
    <section aria-label={label} className="rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-5 shadow-sm">
      <h3 className="font-semibold">{title}</h3>
      {children}
    </section>
  );
}
const btn = "px-5 py-2.5 rounded-full bg-[var(--stage)] text-white font-semibold min-h-[44px] card-hover disabled:opacity-40";
const btnGhost = "px-4 py-2.5 rounded-full border border-[var(--border)] font-medium min-h-[44px] disabled:opacity-40";
const note = "text-sm text-[var(--dim)] mt-3 leading-relaxed";

export function ExplorerExtra2({ explorerId }: { explorerId: string }) {
  if (explorerId === "gradient-boosting") return <BoostingDemo />;
  if (explorerId === "random-forest") return <ForestDemo />;
  if (explorerId === "recommendation") return <RecoDemo />;
  if (explorerId === "kmeans") return <KMeansDemo />;
  if (explorerId === "cross-validation") return <CvDemo />;
  if (explorerId === "ml-lifecycle") return <LifecycleDemo />;
  if (explorerId === "diffusion") return <DiffusionDemo />;
  if (explorerId === "llm-inference") return <InferenceDemo />;
  return null;
}

/* Gradient boosting: residuals shrink tree by tree; learning rate sets the pace. */
function BoostingDemo() {
  const [trees, setTrees] = useState(0);
  const [eta, setEta] = useState(0.3);
  const start = [42, -35, 28, -18, 12, -9];
  const residuals = start.map((r) => r * Math.pow(1 - eta * 0.85, trees));
  const rmse = Math.sqrt(residuals.reduce((s, r) => s + r * r, 0) / residuals.length);
  return (
    <DemoShell label="Gradient boosting residuals demo" title="Try it: add trees, watch residuals shrink">
      <div className="flex flex-wrap items-center gap-3 mt-3">
        <button type="button" className={btn} disabled={trees >= 12} onClick={() => setTrees((t) => t + 1)}>
          + Add tree ({trees} so far)
        </button>
        <button type="button" className={btnGhost} onClick={() => setTrees(0)}>Reset</button>
        <label className="text-sm font-medium flex items-center gap-2">
          Learning rate η = {eta.toFixed(2)}
          <input type="range" min={0.05} max={1} step={0.05} value={eta} aria-label="Learning rate"
            onChange={(e) => setEta(Number(e.target.value))} className="w-28" />
        </label>
      </div>
      <div className="mt-4 space-y-1.5" aria-live="polite">
        {residuals.map((r, i) => (
          <div key={i} className="flex items-center gap-3 text-sm">
            <span className="font-mono2 w-14 text-right">row {i + 1}</span>
            <div className="flex-1 h-4 rounded-full bg-[var(--surface2)] relative overflow-hidden">
              <div className="h-4 rounded-full absolute top-0" style={{
                left: r < 0 ? `${50 - Math.min(50, Math.abs(r))}%` : "50%",
                width: `${Math.min(50, Math.abs(r))}%`,
                background: r < 0 ? "#b42318" : "#177245",
                transition: "all .45s cubic-bezier(.22,1,.36,1)",
              }} />
              <div className="absolute top-0 bottom-0 w-px bg-[var(--dim)]" style={{ left: "50%" }} />
            </div>
            <span className="font-mono2 w-16">{r >= 0 ? "+" : ""}{r.toFixed(1)}</span>
          </div>
        ))}
      </div>
      <p className={note} aria-live="polite">
        After {trees} tree{trees === 1 ? "" : "s"} at η={eta.toFixed(2)}: RMSE = <strong>{rmse.toFixed(1)}</strong>
        {trees === 0 ? " (just the mean prediction). Each tree is trained on exactly these residuals." :
          eta >= 0.9 ? ". η=1 fixes training errors fast — and overfits fast. Try η=0.1: slower, smoother, usually better on unseen data." :
          ". Smaller η needs more trees but generalizes better — that's the tradeoff early stopping balances."}
      </p>
    </DemoShell>
  );
}

/* Random forest: votes accumulate and stabilize. */
function ForestDemo() {
  const [trees, setTrees] = useState(1);
  const votes = useMemo(() => {
    let spam = 0;
    for (let i = 0; i < trees; i++) {
      const v = Math.abs(Math.sin(i * 127.1 + 311.7)) % 1;
      if (v < 0.68) spam++;
    }
    return spam;
  }, [trees]);
  const pct = Math.round((votes / trees) * 100);
  return (
    <DemoShell label="Random forest voting demo" title="Try it: is this email spam? Grow the forest">
      <div className="flex flex-wrap gap-3 mt-3">
        <button type="button" className={btn} disabled={trees >= 101} onClick={() => setTrees((t) => Math.min(101, t + 10))}>
          + Grow 10 trees ({trees} total)
        </button>
        <button type="button" className={btnGhost} onClick={() => setTrees(1)}>Reset to 1 tree</button>
      </div>
      <div className="mt-4" aria-live="polite">
        <div className="flex h-9 rounded-full overflow-hidden border border-[var(--border)]" role="img"
          aria-label={`${votes} of ${trees} trees vote spam, ${trees - votes} vote not spam`}>
          <div className="grid place-items-center text-white text-sm font-semibold" style={{ width: `${pct}%`, background: "#b42318", transition: "width .45s" }}>
            {pct >= 18 ? `Spam ${votes}` : ""}
          </div>
          <div className="grid place-items-center text-white text-sm font-semibold flex-1" style={{ background: "#177245", transition: "width .45s" }}>
            {100 - pct >= 18 ? `Not spam ${trees - votes}` : ""}
          </div>
        </div>
        <p className={note}>
          {trees === 1
            ? "One tree, one opinion — high variance. Grow the forest and watch the vote share settle."
            : `Vote share ${pct}% spam across ${trees} trees. Each tree saw a different bootstrap sample and feature subsets, so their errors cancel and the share stabilizes — that stability is variance reduction.`}
        </p>
      </div>
    </DemoShell>
  );
}

/* Recommendation: candidate generation then ranking, per interest. */
function RecoDemo() {
  const [interest, setInterest] = useState<"coding" | "music" | "sports">("coding");
  const [stage, setStage] = useState<"candidates" | "ranked">("candidates");
  const data = {
    coding: ["Python tricks in 60s", "I built an app with AI", "Lo-fi beats to code to", "System design basics", "Cricket final highlights", "Guitar cover: monsoon song"],
    music: ["Lo-fi beats to code to", "Guitar cover: monsoon song", "Top 40 chart countdown", "Python tricks in 60s", "Classical raga mornings", "Cricket final highlights"],
    sports: ["Cricket final highlights", "Top 10 goals this week", "F1 race recap", "Python tricks in 60s", "Lo-fi beats to code to", "Marathon training plan"],
  } as const;
  const items = data[interest];
  const shown = stage === "candidates" ? items : items.slice(0, 3);
  return (
    <DemoShell label="Recommendation funnel demo" title="Try it: pick an interest, run the funnel">
      <div className="flex flex-wrap gap-2 mt-3" role="group" aria-label="User interest">
        {(["coding", "music", "sports"] as const).map((k) => (
          <button key={k} type="button" aria-pressed={interest === k}
            onClick={() => { setInterest(k); setStage("candidates"); }}
            className={`px-4 py-2 rounded-full font-medium min-h-[40px] capitalize ${interest === k ? "bg-[#b42318] text-white" : "border border-[var(--border)]"}`}>
            {k} fan
          </button>
        ))}
        <button type="button" className={btn} aria-pressed={stage === "ranked"}
          onClick={() => setStage((s) => (s === "candidates" ? "ranked" : "candidates"))}>
          {stage === "candidates" ? "▶ Run ranking model" : "↩ Back to candidates"}
        </button>
      </div>
      <ol className="mt-4 space-y-2" aria-live="polite">
        {shown.map((name, i) => (
          <li key={name} className="flex items-center gap-3 rounded-2xl border border-[var(--border)] bg-[var(--bg)] px-4 py-3 token-chip"
            style={{ animationDelay: `${i * 0.1}s` }}>
            <span className="font-mono2 font-bold">#{i + 1}</span>
            <span className="flex-1 text-sm font-medium">{name}</span>
            <span className="font-mono2 text-sm text-[var(--dim)]">
              {stage === "candidates" ? `sim ${(0.92 - i * 0.07).toFixed(2)}` : `P(watch) ${(0.88 - i * 0.13).toFixed(2)}`}
            </span>
          </li>
        ))}
      </ol>
      <p className={note}>
        {stage === "candidates"
          ? "Candidate generation pulled these 6 from millions by embedding similarity — fast, rough, includes off-topic items."
          : "The ranking model scored all candidates with rich features; re-ranking kept a diverse top 3 for the home feed."}
      </p>
    </DemoShell>
  );
}

/* K-Means: assign/update iterations on a fixed point set. */
const KM_POINTS: [number, number][] = [
  [12, 18], [18, 26], [10, 30], [22, 14], [16, 36],
  [52, 60], [60, 52], [48, 70], [66, 64], [58, 44],
  [84, 16], [90, 26], [78, 10], [88, 34], [96, 20],
];
const KM_START: [number, number][] = [[20, 60], [55, 25], [85, 65]];
const KM_COLORS = ["#2dd4bf", "#f472b6", "#f2c14e"];
function KMeansDemo() {
  const [iter, setIter] = useState(0);
  const { centroids, labels, inertia } = useMemo(() => {
    let cents = KM_START.map((c) => [...c] as [number, number]);
    let labs = KM_POINTS.map(() => 0);
    for (let step = 0; step < iter; step++) {
      labs = KM_POINTS.map(([x, y]) => {
        let best = 0, bd = Infinity;
        cents.forEach(([cx, cy], k) => { const d = (x - cx) ** 2 + (y - cy) ** 2; if (d < bd) { bd = d; best = k; } });
        return best;
      });
      cents = cents.map((c, k) => {
        const members = KM_POINTS.filter((_, i) => labs[i] === k);
        if (!members.length) return c;
        return [members.reduce((s, p) => s + p[0], 0) / members.length,
                members.reduce((s, p) => s + p[1], 0) / members.length] as [number, number];
      });
    }
    labs = KM_POINTS.map(([x, y]) => {
      let best = 0, bd = Infinity;
      cents.forEach(([cx, cy], k) => { const d = (x - cx) ** 2 + (y - cy) ** 2; if (d < bd) { bd = d; best = k; } });
      return best;
    });
    const inertia = KM_POINTS.reduce((s, [x, y], i) => {
      const c = cents[labs[i] as number] as [number, number];
      return s + (x - c[0]) ** 2 + (y - c[1]) ** 2;
    }, 0);
    return { centroids: cents, labels: labs, inertia };
  }, [iter]);
  return (
    <DemoShell label="K-Means iteration demo" title="Try it: run assign → update iterations (K = 3)">
      <div className="flex flex-wrap gap-3 mt-3">
        <button type="button" className={btn} disabled={iter >= 6} onClick={() => setIter((i) => i + 1)}>
          ▶ Iteration {iter + 1 > 6 ? 6 : iter + 1}: assign + update
        </button>
        <button type="button" className={btnGhost} onClick={() => setIter(0)}>Reset centroids</button>
      </div>
      <svg viewBox="0 0 108 84" className="w-full max-w-[420px] mt-4 rounded-2xl bg-[var(--stage)]" role="img"
        aria-label={`Scatter plot after ${iter} iterations, inertia ${Math.round(inertia)}`}>
        {KM_POINTS.map(([x, y], i) => (
          <circle key={i} cx={x} cy={84 - y} r={2.6} fill={iter === 0 ? "#9aa3b2" : KM_COLORS[labels[i] as number]}
            style={{ transition: "fill .4s" }} />
        ))}
        {centroids.map(([x, y], k) => (
          <g key={k} style={{ transition: "transform .6s cubic-bezier(.22,1,.36,1)" }} transform={`translate(${x} ${84 - y})`}>
            <path d="M-4 -4 L4 4 M4 -4 L-4 4" stroke={KM_COLORS[k]} strokeWidth={2.4} strokeLinecap="round" />
          </g>
        ))}
      </svg>
      <p className={note} aria-live="polite">
        Iteration {iter} · inertia = <strong>{Math.round(inertia)}</strong>.{" "}
        {iter === 0 ? "Centroids (×) start scattered; points are unassigned. Run an iteration."
          : iter < 3 ? "Points join their nearest centroid; centroids jump to cluster means. Inertia falls every round."
          : "Converged: three clean clusters, centroids at their means, inertia barely moves now."}
      </p>
    </DemoShell>
  );
}

/* Cross-validation: rotate the validation fold. */
function CvDemo() {
  const [fold, setFold] = useState(0);
  const scores = [0.91, 0.89, 0.93, 0.90, 0.92];
  const mean = scores.reduce((s, v) => s + v, 0) / scores.length;
  const std = Math.sqrt(scores.reduce((s, v) => s + (v - mean) ** 2, 0) / scores.length);
  return (
    <DemoShell label="Cross-validation fold rotation demo" title="Try it: rotate the validation fold">
      <div className="flex gap-2 mt-3" role="group" aria-label="Validation fold">
        {scores.map((_, i) => (
          <button key={i} type="button" aria-pressed={fold === i} onClick={() => setFold(i)}
            className={`flex-1 py-3 rounded-2xl font-mono2 text-sm font-semibold min-h-[52px] ${fold === i ? "bg-[#fb923c] text-[#101826]" : "bg-[var(--surface2)]"}`}>
            Fold {i + 1}{fold === i ? " · VAL" : ""}
          </button>
        ))}
      </div>
      <p className={note} aria-live="polite">
        Round {fold + 1}: train on the other 4 folds, validate on fold {fold + 1} → score{" "}
        <strong>{(scores[fold] as number).toFixed(2)}</strong>. All 5 rounds:{" "}
        {scores.map((s) => s.toFixed(2)).join(", ")} → <strong>{mean.toFixed(2)} ± {std.toFixed(2)}</strong>.
        The ± is the point: one lucky split could have claimed 0.93.
      </p>
    </DemoShell>
  );
}

/* ML lifecycle: drift decays accuracy; retraining restores it. */
function LifecycleDemo() {
  const [months, setMonths] = useState(0);
  const acc = Math.max(62, 92 - months * 2.4);
  return (
    <DemoShell label="Model drift demo" title="Try it: months in production without retraining">
      <label className="text-sm font-medium flex items-center gap-3 mt-3">
        Months live: {months}
        <input type="range" min={0} max={12} step={1} value={months} aria-label="Months in production"
          onChange={(e) => setMonths(Number(e.target.value))} className="flex-1" />
      </label>
      <div className="mt-3 h-8 rounded-full bg-[var(--surface2)] overflow-hidden" role="img"
        aria-label={`Accuracy ${acc.toFixed(0)} percent after ${months} months`}>
        <div className="h-8 grid place-items-center text-white text-sm font-semibold"
          style={{ width: `${acc}%`, background: acc > 85 ? "#177245" : acc > 75 ? "#b54708" : "#b42318", transition: "width .45s, background .45s" }}>
          accuracy {acc.toFixed(0)}%
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-3 mt-3">
        <button type="button" className={btn} disabled={months === 0} onClick={() => setMonths(0)}>
          ↻ Retrain on fresh data
        </button>
        <p className="text-sm text-[var(--dim)] flex-1 min-w-[200px]" aria-live="polite">
          {months === 0 ? "Freshly deployed: 92% — matching the test score."
            : acc > 85 ? "Slight drift: new users, shifting behaviour. Monitoring notices before users do."
            : "Drift alarm: accuracy has decayed well below the launch score. Time to close the loop and retrain."}
        </p>
      </div>
    </DemoShell>
  );
}

/* Diffusion: noise grid condenses into a pattern; guidance sharpens it. */
function DiffusionDemo() {
  const [step, setStep] = useState(0);
  const [guidance, setGuidance] = useState(7);
  const total = 20;
  const t = step / total;
  const sharp = Math.min(1, guidance / 10);
  const cells = useMemo(() => Array.from({ length: 12 * 9 }, (_, i) => {
    const x = i % 12, y = Math.floor(i / 12);
    const dx = (x - 5.5) / 3.2, dy = (y - 4) / 2.6;
    const shape = Math.exp(-(dx * dx + dy * dy)); // lighthouse-ish blob of light
    const noise = Math.abs(Math.sin(i * 78.233 + 12.9)) % 1;
    return { shape, noise };
  }), []);
  return (
    <DemoShell label="Diffusion denoising demo" title="Try it: denoise static into an image">
      <div className="grid gap-[3px] mt-4 max-w-[360px]" style={{ gridTemplateColumns: "repeat(12, 1fr)" }}
        role="img" aria-label={`Denoising step ${step} of ${total}, guidance ${guidance}`}>
        {cells.map((c, i) => {
          const v = c.noise * (1 - t) + Math.pow(c.shape, 1.6 - sharp) * t;
          const hue = 262 - v * 210;
          return <span key={i} className="block aspect-square rounded-[3px]"
            style={{ background: `hsl(${hue} ${30 + v * 65}% ${12 + v * 58}%)`, transition: "background .35s" }} />;
        })}
      </div>
      <div className="flex flex-wrap items-center gap-3 mt-4">
        <button type="button" className={btn} disabled={step >= total} onClick={() => setStep((s) => Math.min(total, s + 4))}>
          ▶ Denoise +4 steps ({step}/{total})
        </button>
        <button type="button" className={btnGhost} onClick={() => setStep(0)}>New noise</button>
        <label className="text-sm font-medium flex items-center gap-2">
          Guidance {guidance}
          <input type="range" min={1} max={15} step={1} value={guidance} aria-label="Classifier-free guidance scale"
            onChange={(e) => setGuidance(Number(e.target.value))} className="w-24" />
        </label>
      </div>
      <p className={note} aria-live="polite">
        {step === 0 ? "Pure Gaussian noise — the seed's static. Each step, the model predicts the noise and the scheduler subtracts a slice."
          : step < total ? `Step ${step}: composition emerges first, detail last. Guidance ${guidance} ${guidance < 4 ? "is weak — prompt barely steers" : guidance > 11 ? "is very strong — sharper prompt match, artifact risk" : "is in the usual sweet spot"}.`
          : "Clean latent reached; the VAE decoder would now expand this into full pixels."}
      </p>
    </DemoShell>
  );
}

/* LLM inference: batching trades per-user speed for total throughput. */
function InferenceDemo() {
  const [users, setUsers] = useState(1);
  const perUser = Math.round(90 / (1 + Math.log2(users) * 0.55));
  const total = perUser * users;
  return (
    <DemoShell label="LLM inference batching demo" title="Try it: add users to the batch">
      <div className="flex flex-wrap gap-3 mt-3">
        <button type="button" className={btn} disabled={users >= 64} onClick={() => setUsers((u) => Math.min(64, u * 2))}>
          + Double concurrent users ({users})
        </button>
        <button type="button" className={btnGhost} onClick={() => setUsers(1)}>Back to 1 user</button>
      </div>
      <div className="grid grid-cols-2 gap-3 mt-4" aria-live="polite">
        <div className="rounded-2xl bg-[var(--surface2)] p-4">
          <p className="font-mono2 text-xs uppercase tracking-wide text-[var(--dim)]">Per user</p>
          <p className="font-display text-3xl font-semibold mt-1">{perUser} tok/s</p>
        </div>
        <div className="rounded-2xl bg-[var(--surface2)] p-4">
          <p className="font-mono2 text-xs uppercase tracking-wide text-[var(--dim)]">GPU total</p>
          <p className="font-display text-3xl font-semibold mt-1">{total.toLocaleString()} tok/s</p>
        </div>
      </div>
      <p className={note}>
        {users === 1
          ? "One user: decode is memory-bound, the GPU mostly waits on weight reads. Batching fixes that."
          : `${users} sequences decode together in continuous batching: each user slows a little, total throughput multiplies — until KV-cache memory fills and the queue starts.`}
      </p>
    </DemoShell>
  );
}
