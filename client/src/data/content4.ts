// Batch 4 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT4: Record<string, ConceptContent> = {
  "ml-gradient-boosting": {
    id: "ml-gradient-boosting",
    aliases: ["ml-boosting", "ml-xgboost", "ml-lightgbm", "ml-catboost"],
    tagline: "Random Forest votes with independent trees; boosting builds trees one after another, each fixing the last one's mistakes.",
    intuition: [
      "Boosting is sequential correction. Start with a dumb constant prediction (the mean). Compute the residuals — what you still get wrong. Fit a small, shallow tree to predict those residuals, add a fraction of it (the learning rate η) to your prediction, and repeat. Each new tree only has to fix what remains.",
      "That fraction matters: η = 0.05–0.1 with hundreds of trees generalizes far better than η = 1 with ten, because each tree nudges instead of lunging. XGBoost, LightGBM and CatBoost are industrial versions of this idea — second-order gradients, regularization on leaf weights, histogram binning for speed, native categorical handling (CatBoost). They still win most tabular-data competitions.",
      "Press Step below: residual bars shrink tree by tree, train error falls fast, test error falls then slowly rises — that upturn is overfitting, and early stopping is how you catch it.",
    ],
    dryRun: [
      "True y = [10, 20, 30]. Start: predict mean 20 for all. Residuals = [−10, 0, +10].",
      "Tree 1 fits residuals, say it predicts [−8, 0, +8]. With η=0.5: new predictions = 20 + 0.5·[−8,0,8] = [16, 20, 24].",
      "New residuals = [−6, 0, +6]. Tree 2 predicts [−5, 0, +5]; update: [13.5, 20, 26.5]. Residuals now [−3.5, 0, +3.5].",
      "Each round the remaining error shrinks multiplicatively. After enough trees residuals approach noise — keep going and you start fitting the noise itself (test error rises).",
    ],
    math: ["F₀(x) = mean(y);  Fₘ(x) = Fₘ₋₁(x) + η · treeₘ(x)", "treeₘ fits residuals rᵢ = yᵢ − Fₘ₋₁(xᵢ)  (= negative gradient of ½MSE)", "XGBoost adds leaf penalty: Ω = γ·(#leaves) + ½λ·Σw²"],
    code: `from xgboost import XGBRegressor

model = XGBRegressor(
    n_estimators=600,      # number of trees
    learning_rate=0.05,    # eta: small nudges
    max_depth=4,           # shallow trees
    subsample=0.8, colsample_bytree=0.8,
    early_stopping_rounds=50,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
print(model.best_iteration)   # where test error bottomed out`,
    example: "Kaggle tabular competitions and credit-risk scoring: gradient boosting on engineered features routinely beats deep learning on structured data under ~1M rows — it's the first serious model to try on any spreadsheet-shaped problem.",
    mistakes: [
      "High learning rate + many trees: train error → 0, test error explodes. Small η, many trees, early stopping on a validation set.",
      "Deep trees (depth 10+): boosting wants weak learners — depth 3–6. Deep trees memorize residuals including noise.",
      "Tuning on the test set via early stopping: early stopping needs its own validation split, or your 'test' score is optimistic.",
    ],
    interview: [
      { q: "Bagging (Random Forest) vs Boosting?", a: "Bagging trains deep trees in parallel on bootstrap samples and averages — reduces variance. Boosting trains shallow trees sequentially on residuals — reduces bias (and variance with shrinkage). Boosting is usually more accurate on tabular data but more sensitive to noise/outliers and hyperparameters." },
      { q: "Why is it called 'gradient' boosting?", a: "Residuals are the negative gradient of the squared-error loss w.r.t. predictions. For any differentiable loss (log-loss, Huber), each tree fits the negative gradient — functional gradient descent." },
    ],
    quiz: { q: "In gradient boosting, each new tree is trained to predict…", options: ["The original labels from scratch", "The current residuals (remaining errors)", "A bootstrap sample", "The feature importances"], answer: 1, why: "Sequential error correction: tree m fits what the ensemble still gets wrong." },
  },
  "ml-roc-auc-curve": {
    id: "ml-roc-auc-curve",
    aliases: ["ml-roc-curve", "ml-threshold-tuning", "ml-precision-recall-curve", "ml-specificity"],
    tagline: "One threshold is one point; the ROC curve is every threshold at once — and AUC grades the ranking itself.",
    intuition: [
      "A classifier outputs scores; the threshold turns scores into decisions. Slide the threshold from 1 down to 0 and you sweep from 'flag nothing' (TPR=0, FPR=0) to 'flag everything' (TPR=1, FPR=1). Plotting True Positive Rate (recall) against False Positive Rate (1 − specificity) at every threshold traces the ROC curve.",
      "AUC — area under that curve — has a clean meaning: the probability that a random positive gets a higher score than a random negative. 0.5 is coin-flip ranking, 1.0 is perfect separation. AUC grades the model's ranking quality independent of any threshold; choosing the threshold is then a business-cost decision on top.",
      "Drag the threshold below: the point rides the ROC curve while precision/recall/F1 update from the same scores. Note how precision collapses long before recall saturates when positives are rare — that's why the Precision-Recall curve is preferred for heavy imbalance.",
    ],
    dryRun: [
      "Scores: positives [0.9, 0.7, 0.4], negatives [0.8, 0.3, 0.1].",
      "Threshold 0.5: TP=2 (0.9, 0.7), FN=1 (0.4), FP=1 (0.8), TN=2. TPR = 2/3 ≈ 0.67, FPR = 1/3 ≈ 0.33 → one ROC point.",
      "Threshold 0.35: TP=3, FP=1 → TPR=1.0, FPR=0.33. Threshold 0.85: TP=1, FP=0 → TPR=0.33, FPR=0.",
      "AUC by pairs: 9 positive–negative pairs; positive scores higher in 7 → AUC = 7/9 ≈ 0.78.",
    ],
    math: ["TPR = TP/(TP+FN) = recall;  FPR = FP/(FP+TN) = 1 − specificity", "AUC = P(score(positive) > score(negative))", "Threshold choice: minimize cost = c_FN·FN + c_FP·FP on validation data"],
    code: `from sklearn.metrics import roc_auc_score, roc_curve

proba = model.predict_proba(X_test)[:, 1]
print("AUC:", roc_auc_score(y_test, proba))
fpr, tpr, thresholds = roc_curve(y_test, proba)
# pick threshold where recall >= 0.95 with lowest FPR, etc.`,
    example: "Fraud detection: AUC 0.97 says the ranking is excellent, but the operating threshold is set by analyst capacity — flag the top 500 scores/day, whatever threshold that implies. Model quality (AUC) and operating point (threshold) are separate decisions.",
    mistakes: [
      "Reporting AUC as accuracy. AUC is threshold-free ranking quality; accuracy at your chosen threshold can still be poor.",
      "Using ROC-AUC on extreme imbalance (0.1% positives): huge TN counts make FPR look tiny while precision is dreadful. Use PR-AUC / average precision there.",
      "Tuning the threshold on the test set — that's fitting to the exam. Tune on validation, report once on test.",
    ],
    interview: [
      { q: "What does AUC = 0.85 mean in plain words?", a: "Pick one random positive and one random negative: 85% of the time the model scores the positive higher. It's a ranking statement, not an accuracy statement." },
      { q: "ROC curve vs Precision-Recall curve?", a: "ROC uses FPR (denominator: all negatives) — stable but can look great under imbalance. PR uses precision (denominator: flagged) — exposes false-alarm floods when positives are rare. Prefer PR when positives are the minority you care about." },
    ],
    quiz: { q: "A model has AUC 0.5. Its ranking of positives vs negatives is…", options: ["Perfect", "No better than random", "Perfectly reversed", "50% accurate at threshold 0.5"], answer: 1, why: "AUC 0.5 = a random positive outranks a random negative half the time: pure chance ranking." },
  },
  "ml-hyperparameter-tuning": {
    id: "ml-hyperparameter-tuning",
    aliases: ["ml-grid-search", "ml-random-search", "ml-bayesian-optimization", "ml-model-selection", "ml-optuna"],
    tagline: "Grid search checks every combination, random search samples smartly, Bayesian optimization learns where to look next.",
    intuition: [
      "Hyperparameters (learning rate, depth, λ, K) are set before training; the model can't learn them by gradient descent. Tuning = searching that space, scoring each candidate by cross-validation. The search strategy decides how much performance you buy per trial.",
      "Grid search tries every combination — thorough but exponential: 5 values × 5 params = 3125 fits, most wasted on dimensions that don't matter. Random search samples combinations: with the same budget it explores far more distinct values of the important parameters (Bergstra & Bengio's classic result). Bayesian optimization goes further: it fits a surrogate model (e.g. TPE in Optuna) of 'score vs hyperparameters' and proposes the next trial where improvement looks likely — each result teaches it where to look.",
      "Toggle strategies below with the same trial budget and watch best-score-so-far: grid marches in rows, random scatters, Bayesian clusters around the promising region.",
    ],
    dryRun: [
      "Tune (learning_rate, max_depth). Grid 4×4 = 16 trials tests only 4 distinct learning rates.",
      "Random 16 trials tests 16 distinct learning rates and 16 depths — if only learning_rate matters, random effectively searches it 4× finer.",
      "Bayesian: after ~8 trials the surrogate sees low learning rates scoring best, so trials 9–16 concentrate there, refining instead of re-exploring dead zones.",
      "Every trial is scored by CV (e.g. 5-fold) — so 16 trials = 80 model fits. Budget accordingly; successive halving prunes bad trials early.",
    ],
    math: ["Grid: Π (values per param) trials — exponential in #params", "Random: P(hit top-5% region in n trials) = 1 − 0.95ⁿ  (n=60 → 95%)", "Bayesian: pick next x maximizing Expected Improvement over surrogate posterior"],
    code: `import optuna
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier

def objective(trial):
    params = {
        "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("depth", 3, 8),
        "subsample": trial.suggest_float("sub", 0.6, 1.0),
    }
    model = XGBClassifier(**params)
    return cross_val_score(model, X, y, cv=5).mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)
print(study.best_params, study.best_value)`,
    example: "Tuning an XGBoost model for churn: 50 Optuna trials with 5-fold CV typically finds a configuration a hand-picked grid would miss, in an afternoon of compute — and the trial history shows which hyperparameters actually mattered.",
    mistakes: [
      "Tuning on the test set (or reporting the best CV score as expected performance): selection bias inflates it. Nested CV or a held-out test set for the final number.",
      "Grid-searching 6 hyperparameters with 5 values each — 15,625 fits. Random/Bayesian with a sane budget beats it.",
      "Searching learning rate on a linear scale (0.1, 0.2, 0.3…): use log scale — the action is between 0.001 and 0.1.",
    ],
    interview: [
      { q: "Why does random search beat grid search at equal budget?", a: "Usually only a few hyperparameters matter. Grid wastes trials re-testing the same values of important params across irrelevant ones; random tries a fresh value of every param each trial, covering the important dimensions far more finely." },
      { q: "What is nested cross-validation for?", a: "Outer loop estimates generalization, inner loop tunes hyperparameters. Without it, the tuned CV score is optimistically biased because you selected the max over many noisy scores." },
    ],
    quiz: { q: "With 60 random trials, probability of hitting the top-5% hyperparameter region at least once is about…", options: ["5%", "50%", "95%", "100% guaranteed"], answer: 2, why: "1 − 0.95⁶⁰ ≈ 0.954. Random search needs surprisingly few trials — that's its power." },
  },
  "ml-naive-bayes": {
    id: "ml-naive-bayes",
    aliases: ["ml-gaussian-naive-bayes", "ml-multinomial-naive-bayes", "ml-bayes-theorem", "ml-prior-likelihood-posterior", "ml-conditional-probability"],
    tagline: "Bayes' theorem with one bold lie — features are independent — that somehow filters your spam beautifully.",
    intuition: [
      "Bayes' theorem flips a conditional: P(spam | words) ∝ P(words | spam) · P(spam). The prior P(spam) is the base rate; the likelihood P(words | spam) is how often those words appear in spam; the posterior is what you want. The denominator P(words) is the same for every class, so compare numerators and normalize.",
      "The 'naive' part: pretend words are independent given the class, so P(words | spam) = Π P(wordᵢ | spam). That's false ('free' and 'money' travel together) — but the ranking of classes usually survives, training is just counting, and it works shockingly well on text with little data. Multinomial NB for word counts, Gaussian NB for continuous features (each feature ~ normal per class).",
      "Toggle words in the email below and watch prior × likelihoods become the posterior. Add 'meeting' and 'project' and watch a spammy email flip to ham.",
    ],
    dryRun: [
      "Prior: P(spam)=0.4, P(ham)=0.6. Word rates: 'free' in 60% of spam, 5% of ham; 'money' 50% spam, 2% ham.",
      "Email: 'free money'. Spam score ∝ 0.4 × 0.6 × 0.5 = 0.12. Ham score ∝ 0.6 × 0.05 × 0.02 = 0.0006.",
      "Posterior P(spam) = 0.12 / (0.12 + 0.0006) ≈ 99.5%. Spam, confidently.",
      "Laplace smoothing: a word never seen in spam would zero the whole product; add-α smoothing (count+α)/(total+α·V) keeps probabilities small but non-zero.",
    ],
    math: ["P(class | x) ∝ P(class) · Πᵢ P(xᵢ | class)   [naive independence]", "Work in log space: log P(class) + Σᵢ log P(xᵢ | class)  (avoids underflow)", "Laplace: P(word|class) = (count + α) / (total + α·|vocab|)"],
    code: `from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

vec = CountVectorizer()
X = vec.fit_transform(emails)          # word counts
clf = MultinomialNB(alpha=1.0).fit(X, labels)   # alpha = smoothing
print(clf.predict(vec.transform(["free money winner"])))
print(clf.predict_proba(vec.transform(["free money winner"])))`,
    example: "The original spam filters (and still a strong baseline for text classification, sentiment, and document routing): train in milliseconds by counting, no iterative optimization, works with a few hundred labeled emails where fancier models starve.",
    mistakes: [
      "Trusting the posterior as a calibrated probability — independence violations make NB notoriously overconfident (99.5% often means 'probably'). Rank with it; calibrate if you need true probabilities.",
      "No smoothing: one unseen word zeroes a class entirely.",
      "Feeding correlated duplicate features — NB double-counts their evidence, skewing posteriors further.",
    ],
    interview: [
      { q: "Why does Naive Bayes work despite the false independence assumption?", a: "Classification only needs the correct argmax, not correct probabilities. Independence errors tend to affect all classes similarly, so the ranking survives even while posterior values are overconfident." },
      { q: "Gaussian vs Multinomial vs Bernoulli NB?", a: "Gaussian: continuous features modeled as per-class normals. Multinomial: counts (word frequencies). Bernoulli: binary presence/absence. Match the variant to the feature type." },
    ],
    quiz: { q: "P(spam)=0.1. A word appears in 80% of spam and 40% of ham. Email has just that word. Posterior P(spam) ≈ ?", options: ["80%", "18%", "40%", "8%"], answer: 1, why: "0.1×0.8=0.08 vs 0.9×0.4=0.36 → 0.08/0.44 ≈ 18%. The low prior (base rate) dominates weak evidence." },
  },
  "ml-dbscan-epsilon-minpts": {
    id: "ml-dbscan-epsilon-minpts",
    aliases: ["ml-hierarchical-clustering", "ml-dendrogram-linkage", "ml-silhouette-score"],
    tagline: "K-Means assumes round blobs and needs K; DBSCAN follows density — clusters of any shape, outliers labeled noise.",
    intuition: [
      "DBSCAN defines clusters by density. A core point has at least MinPts neighbors within radius ε (epsilon). Core points that reach each other chain into a cluster — so clusters can be moons, rings, or snakes. Points reachable from a core join as border points; everything else is noise (−1), explicitly labeled instead of forced into a cluster.",
      "Two knobs, real consequences: ε too small shatters clusters into noise; ε too large merges everything. MinPts higher = stricter density, more noise. No K needed — the number of clusters emerges from the data. Hierarchical clustering is the cousin: merge nearest clusters bottom-up (linkage: single/complete/average/Ward), producing a dendrogram; cut it at a height to choose how many clusters you get.",
      "Drag ε and MinPts below and watch moons separate from noise. Switch to the dendrogram view and drag the cut height — clusters merge as you raise it.",
    ],
    dryRun: [
      "Points along two moons + scattered noise. ε=0.35, MinPts=4.",
      "A moon point with 6 neighbors within ε → core. Its core neighbors chain along the moon → one cluster, crescent-shaped. K-Means would slice this moon in half.",
      "An isolated noise point has 1 neighbor < MinPts and no core within ε → labeled −1 (noise).",
      "Raise ε to 0.8: the two moons now reach each other and merge into one cluster — ε is a scale assumption about your data; k-distance plots help pick it.",
    ],
    math: ["Core point: |N_ε(p)| ≥ MinPts,  N_ε(p) = {q : dist(p,q) ≤ ε}", "Cluster = density-connected core points + their border points; rest = noise", "Silhouette s(i) = (b−a)/max(a,b): a=own-cluster dist, b=nearest other cluster"],
    code: `from sklearn.cluster import DBSCAN, AgglomerativeClustering

labels = DBSCAN(eps=0.35, min_samples=4).fit_predict(X)
print("clusters:", len(set(labels)) - (1 if -1 in labels else 0),
      "noise points:", (labels == -1).sum())

# Hierarchical alternative: cut the dendrogram at n_clusters
hier = AgglomerativeClustering(n_clusters=3, linkage="ward").fit(X)`,
    example: "GPS stop detection, fraud-ring discovery, astronomical source clustering: anywhere 'outliers are a finding, not a nuisance' and cluster shapes aren't spherical, DBSCAN (or HDBSCAN) is the tool. K-Means would assign every fraudster to a 'normal' cluster and hide them.",
    mistakes: [
      "Not scaling features — ε is a distance, so units decide everything. Standardize first.",
      "One ε for data with varying density (dense city center + sparse suburbs): DBSCAN merges the dense part or noises the sparse part. HDBSCAN adapts.",
      "Treating noise points as errors to delete: in anomaly contexts, the −1 label is the most valuable output.",
    ],
    interview: [
      { q: "DBSCAN vs K-Means: when each?", a: "K-Means: roughly spherical, similar-size clusters, K known, huge data (fast). DBSCAN: arbitrary shapes, K unknown, outliers should be flagged, moderate data. DBSCAN also needs no K but is sensitive to ε/MinPts and density variation." },
      { q: "What do single vs complete vs Ward linkage mean?", a: "How cluster distance is measured when merging: single = nearest pair (chains, finds elongated clusters), complete = farthest pair (compact clusters), Ward = merge minimizing variance increase (balanced, popular default)." },
    ],
    quiz: { q: "In DBSCAN, a point labeled −1 is…", options: ["In cluster 1", "Noise: not density-reachable from any core point", "A core point", "The centroid"], answer: 1, why: "−1 is DBSCAN's explicit noise label — points in sparse regions belong to no cluster." },
  },

  "ai-cross-entropy-loss-llm": {
    id: "ai-cross-entropy-loss-llm",
    aliases: ["ai-perplexity", "ai-next-token-prediction", "ai-loss-function-cross-entropy-mse"],
    tagline: "LLM training is one repeated bet: how much probability did you give the token that actually came next?",
    intuition: [
      "Pretraining is next-token prediction at scale. At every position the model outputs a probability distribution over the vocabulary; the loss is cross-entropy: −log p(correct token). Assign p=0.9 to the truth and loss ≈ 0.11; p=0.1 → 2.3; p=0.001 → 6.9. Confident wrongness is punished logarithmically — brutally.",
      "Average that over a corpus and exponentiate: perplexity = exp(mean loss). Perplexity 20 means the model is, on average, as uncertain as choosing uniformly among 20 tokens. It's the standard LM quality number — lower is better, and it converts directly: loss 3.0 ↔ perplexity ≈ 20.1.",
      "Drag p(correct) below: the loss curve explodes as p→0, which is exactly the gradient pressure that teaches the model. Watch perplexity translate loss into 'effective choices'.",
    ],
    dryRun: [
      "Context: 'The capital of France is'. Model: p(Paris)=0.7, p(Lyon)=0.1, p(the)=0.05, … Correct token: Paris.",
      "Loss = −log(0.7) ≈ 0.357 nats. A perfect model (p=1) scores 0; uniform over 128k vocab scores log(128000) ≈ 11.76.",
      "Suppose average loss over a validation set = 2.0 → perplexity = e² ≈ 7.4: like guessing among ~7 equally likely tokens each step.",
      "Training: backprop on this loss at every position simultaneously (teacher forcing) — one sequence of length n gives n prediction tasks for free.",
    ],
    math: ["Loss per token: L = −log p_θ(correct token | context)", "Cross-entropy H = −Σᵢ yᵢ log pᵢ  (y one-hot → just −log p_correct)", "Perplexity = exp(mean L)  ·  loss 2.3 ≈ PPL 10, loss 4.6 ≈ PPL 100"],
    code: `import torch, torch.nn.functional as F

# logits: (batch, seq, vocab); targets: (batch, seq) next-token ids
loss = F.cross_entropy(
    logits.view(-1, logits.size(-1)),
    targets.view(-1),
    ignore_index=-100,          # skip padding positions
)
perplexity = torch.exp(loss)
print(f"loss {loss:.3f}  perplexity {perplexity:.1f}")`,
    example: "Comparing base models: a model with perplexity 8 on your domain text predicts it far better than one at 15 — expect better completions. But perplexity says nothing about instruction-following or honesty; that's what SFT/RLHF and benchmarks add.",
    mistakes: [
      "Comparing perplexities across different tokenizers — different vocab/chunking changes the task. Same tokenizer, same text, or it doesn't count.",
      "Thinking low perplexity = good chatbot. It measures text prediction, not helpfulness, safety, or truth.",
      "Forgetting label shifting: logits at position t predict token t+1; off-by-one here trains a model to copy its input.",
    ],
    interview: [
      { q: "Why cross-entropy instead of MSE for token prediction?", a: "Targets are categorical distributions; cross-entropy is the negative log-likelihood — it directly maximizes probability of the true token, with gradients that stay strong when the model is confidently wrong. MSE on probabilities saturates and treats classes as numbers." },
      { q: "Loss went from 4.6 to 2.3. What happened to perplexity?", a: "PPL = e^loss: 100 → 10. Halving the loss took the square root of perplexity — the model went from ~100-way uncertainty to ~10-way." },
    ],
    quiz: { q: "Model gives the correct next token p = 0.01. Its loss contribution is about…", options: ["0.01", "0.99", "4.6", "100"], answer: 2, why: "−log(0.01) = 4.6 nats. Confident wrongness is expensive by design." },
  },
  "ai-adamw": {
    id: "ai-adamw",
    aliases: ["ai-adam", "ai-optimizers-sgd-momentum", "ai-weight-decay", "ai-learning-rate-schedule-warmup-cosine"],
    tagline: "SGD walks, momentum rolls, Adam adapts per-parameter — and AdamW fixes weight decay. This trains every LLM.",
    intuition: [
      "Plain SGD steps opposite the gradient with one global learning rate — in a narrow valley it zigzags across the walls while crawling along the floor. Momentum accumulates a velocity, smoothing zigzags and accelerating along consistent directions.",
      "Adam keeps two running averages per parameter: m (mean gradient, like momentum) and v (mean squared gradient). The step is η·m̂/√v̂ — parameters with historically large gradients get smaller effective steps, quiet parameters get bigger ones. That per-parameter adaptivity is why Adam trains transformers where SGD struggles. AdamW's fix: weight decay applied directly to weights (w ← w − η·λ·w), decoupled from the adaptive gradient scaling — in original Adam, L2-in-the-loss gets distorted by the √v division.",
      "Race them below on a ravine-shaped loss: SGD zigzags, momentum overshoots then settles, AdamW beelines. Then crank the learning rate and watch who diverges first.",
    ],
    dryRun: [
      "One parameter, gradient g=2.0 consistently, η=0.1. SGD step: −0.2 every time.",
      "Adam: m→2.0, v→4.0, so step = η·m/√v = 0.1×2/2 = 0.1 — normalized: step size ≈ η regardless of gradient scale.",
      "If gradients alternate +2, −2 (ravine walls): m→~0, v→4 → tiny steps across the ravine, while a consistent small gradient along the floor keeps m/√v ≈ 1 → full-size steps. Automatic valley navigation.",
      "AdamW decay: w=1.0, λ=0.1, η=0.001 → w shrinks by ηλw=0.0001 per step toward 0, independent of gradients — gentle regularization that doesn't fight adaptivity.",
    ],
    math: ["mₜ = β₁mₜ₋₁ + (1−β₁)gₜ;   vₜ = β₂vₜ₋₁ + (1−β₂)gₜ²", "w ← w − η·m̂ₜ/(√v̂ₜ + ε) − η·λ·w   (AdamW: decay decoupled)", "Typical: β₁=0.9, β₂=0.95–0.999, ε=1e-8, warmup + cosine LR decay"],
    code: `import torch

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1,
)
# pair with warmup + cosine schedule for LLM training
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=3e-4, total_steps=10_000)`,
    example: "GPT/LLaMA-style training recipes are AdamW + warmup + cosine decay + gradient clipping, tuned over years. CNNs often still prefer SGD+momentum for final generalization — optimizer choice is architecture-dependent, not fashion.",
    mistakes: [
      "Using Adam's weight_decay argument thinking it's AdamW — in torch.optim.Adam it's L2-in-loss (coupled); AdamW decouples it. For transformers, use AdamW.",
      "No warmup at large LR: early v estimates are garbage, one huge step can wreck the model. Warm up over hundreds–thousands of steps.",
      "Decaying biases and norm parameters: standard practice excludes 1-D params (biases, LayerNorm gains) from weight decay.",
    ],
    interview: [
      { q: "Adam vs AdamW — what's actually different?", a: "Where weight decay enters. Adam adds λw to the gradient, so decay gets scaled by 1/√v per-parameter — parameters with large gradients barely decay. AdamW subtracts ηλw directly from weights, uniform decay as intended; it also restores the LR/decay decoupling that made SGD tuning transferable." },
      { q: "Why does Adam help transformers specifically?", a: "Sparse, differently-scaled gradients (embeddings vs attention vs FFN) need per-parameter step sizes, and Adam's normalization makes training robust to LR choice across layers. SGD's single global step struggles with that heterogeneity." },
    ],
    quiz: { q: "In Adam, a parameter with consistently huge gradients gets…", options: ["Huge steps", "Steps normalized to roughly the learning rate", "Zero steps", "Weight decay only"], answer: 1, why: "m/√v ≈ sign-like ratio: step magnitude ≈ η regardless of gradient scale." },
  },
  "ai-vector-index": {
    id: "ai-vector-index",
    aliases: ["ai-hnsw-index", "ai-ivf-index", "ai-product-quantization-pq"],
    tagline: "Exact search over a million vectors is easy; over a billion it's a budget. HNSW and IVF trade a little recall for massive speed.",
    intuition: [
      "Brute-force nearest-neighbor search compares the query against every vector: O(n·d). Fine at 100k, painful at 100M. Approximate Nearest Neighbor (ANN) indexes accept ~95–99% recall (finding most of the true top-k) for 10–100× speed.",
      "HNSW builds a multi-layer proximity graph: top layers are sparse 'highways' with long links, bottom layer connects near neighbors. Search enters at the top, greedily hops toward the query, drops a layer, repeats — like zooming into a map. IVF instead clusters vectors into Voronoi cells (k-means centroids); at query time only the nprobe nearest cells are scanned. More probes = higher recall, slower. Product Quantization compresses vectors into short codes so billions fit in RAM.",
      "Step the HNSW search below hop by hop, then switch to IVF and drag nprobe: watch recall climb and scanned fraction grow together — that tradeoff curve is the whole game.",
    ],
    dryRun: [
      "HNSW: query Q enters layer 2 at entry node, hops to whichever neighbor is closest to Q until no neighbor improves — local minimum at that layer.",
      "Drop to layer 1 with that node as entry, greedy-hop again (finer links), then layer 0 for the final neighborhood; return best ef candidates.",
      "IVF: 1M vectors, 1024 cells → ~1000 vectors/cell. nprobe=8 scans ~8000 vectors (0.8% of corpus) instead of 1M.",
      "Recall@10 = fraction of true top-10 found. nprobe 1→~70%, 8→~95%, 64→~99.5% — you choose your point on the curve.",
    ],
    math: ["Exact: O(n·d) per query · HNSW: ~O(log n) hops, memory-heavy graph", "IVF: scan nprobe/nlist fraction; recall ↑ with nprobe, latency ↑ linearly", "Recall@k = |found ∩ true top-k| / k  (the ANN quality metric)"],
    code: `import faiss

d = 768
# HNSW: fast queries, more RAM
index = faiss.IndexHNSWFlat(d, 32)        # M=32 links/node
index.hnsw.efSearch = 64                   # search breadth knob
index.add(vectors)
distances, ids = index.search(query, k=10)

# IVF: partition into cells, probe a few
quantizer = faiss.IndexFlatL2(d)
ivf = faiss.IndexIVFFlat(quantizer, d, 1024)
ivf.train(vectors); ivf.add(vectors)
ivf.nprobe = 8                             # recall/speed knob`,
    example: "A RAG system over 50M document chunks: exact search per query is seconds and a GPU bill; HNSW in pgvector/Qdrant/Milvus answers in single-digit milliseconds at 98% recall — the 2% missed chunks rarely change the answer.",
    mistakes: [
      "Benchmarking ANN without measuring recall — 'fast' is meaningless if it returns the wrong neighbors. Always report recall@k vs exact.",
      "HNSW on memory-constrained setups: the graph adds significant RAM over raw vectors. IVF+PQ is the memory-frugal option.",
      "Forgetting IVF needs training (k-means on representative vectors) and re-training when data distribution shifts.",
    ],
    interview: [
      { q: "HNSW vs IVF: how do you choose?", a: "HNSW: best latency/recall, high memory, slower inserts, great up to ~10–100M vectors in RAM. IVF (especially IVF-PQ): far less memory, scales to billions, tunable nprobe, needs training. Disk-based systems (DiskANN) extend the graph idea beyond RAM." },
      { q: "What do efSearch / nprobe control?", a: "Search breadth at query time: larger = explore more candidates = higher recall, higher latency. They're the runtime recall/speed dial — no reindexing needed." },
    ],
    quiz: { q: "IVF with 1024 cells and nprobe=8 scans roughly what fraction of vectors?", options: ["8%", "0.8%", "80%", "100%"], answer: 1, why: "8 of 1024 cells ≈ 0.78% of the corpus — that's where the speedup comes from." },
  },
  "ai-react-pattern-reason-act-observe": {
    id: "ai-react-pattern-reason-act-observe",
    aliases: ["ai-tools-for-agents", "ai-tool-execution-loop", "ai-llm-vs-ai-agent", "ai-agent-components-brain-memory-tools-workflow"],
    tagline: "An LLM answers; an agent loops: think, call a tool, observe the result, think again — until the task is done.",
    intuition: [
      "A plain LLM can only generate text. An agent wraps it in a loop with tools — search, calculator, code execution, APIs, databases. ReAct (Reason + Act) is the canonical loop: Thought (what do I need?), Action (a structured tool call — function calling: name + JSON arguments), Observation (the tool's result fed back into context). Repeat until the model decides it can answer, or a step budget runs out.",
      "The engineering is in the guardrails around the loop: validate tool arguments, cap steps and cost, handle tool errors as observations the model can recover from, require human approval for irreversible actions, and log every step (tracing) so failures are debuggable. Frameworks like LangGraph model this loop as a graph of nodes/edges/state, but the loop itself is the idea.",
      "Step through the task below: watch Thought → Action → Observation repeat, including a tool failure the agent must recover from.",
    ],
    dryRun: [
      "Task: 'What's the weather in Bengaluru and should I carry an umbrella?' Thought: I need current weather; I can't know it from training.",
      "Action: get_weather(city='Bengaluru') → Observation: {temp: 24, rain_chance: 0.8}.",
      "Thought: 80% rain chance → yes umbrella. No more tools needed. Final answer with the data cited.",
      "Failure path: if get_weather errors ('timeout'), that error becomes the Observation; a good agent retries or tries another tool instead of hallucinating weather.",
    ],
    math: ["Loop: (Thought → Action → Observation) × N until Final Answer or budget", "Agent = LLM (brain) + tools + memory + workflow/loop control", "Function calling: model emits {name, arguments: JSON} — your code executes it"],
    code: `# ReAct loop sketch (frameworks like LangGraph wrap this)
messages = [system, user_task]
for step in range(MAX_STEPS):                    # budget guardrail
    reply = llm(messages, tools=TOOLS)           # Thought + maybe Action
    if not reply.tool_calls:
        return reply.text                        # Final Answer
    for call in reply.tool_calls:
        result = execute_tool(call.name, call.args)   # validated execution
        messages.append(tool_result(call.id, result)) # Observation`,
    example: "A research/coding agent: searches docs, runs code, reads errors, fixes, re-runs — dozens of ReAct steps. The same loop powers customer-support agents that look up orders and issue refunds (with approval gates on the refund step).",
    mistakes: [
      "No step/cost budget: a confused agent loops forever, burning tokens. Cap steps, tokens, and wall-clock; fail gracefully.",
      "Trusting tool arguments blindly: validate schemas, permissions, and ranges before executing — the model can be prompt-injected via tool outputs.",
      "Hiding tool errors from the model or crashing: errors as observations let the agent recover; silent failures produce hallucinated success.",
    ],
    interview: [
      { q: "LLM vs AI agent — what's the actual difference?", a: "An LLM maps prompt → text in one pass. An agent is a system: LLM + tools + memory + a control loop that plans, acts, observes results, and iterates toward a goal, with budgets and guardrails. The intelligence is the model's; the agency is the loop's." },
      { q: "ReAct vs plan-and-execute?", a: "ReAct interleaves reasoning and acting step-by-step — adaptive, good when the path is uncertain. Plan-and-execute drafts a full plan first, then executes — cheaper and more predictable for well-understood tasks, brittle when the plan is wrong." },
    ],
    quiz: { q: "In ReAct, after the agent calls a tool, what happens next?", options: ["The loop always ends", "The tool result returns as an Observation for the next Thought", "Weights update", "A new model loads"], answer: 1, why: "Observation feeds back into context; the model reasons over it and decides the next action or final answer." },
  },
  "ai-rlhf": {
    id: "ai-rlhf",
    aliases: ["ai-dpo", "ai-reward-model", "ai-ppo-in-rlhf"],
    tagline: "Pretraining teaches language, SFT teaches format, and preference training teaches taste: chosen over rejected.",
    intuition: [
      "A pretrained LLM predicts text — including rude, rambling, or wrong text. Instruction tuning (SFT) fine-tunes it on curated (instruction, good response) pairs so it behaves like an assistant. Then preference alignment sharpens judgment: humans (or AI judges) compare two responses to the same prompt and pick the better one — chosen vs rejected.",
      "Classic RLHF: train a reward model to predict human preference from those pairs, then use PPO reinforcement learning to shift the policy toward high-reward responses while a KL penalty stops it drifting too far from the SFT model. DPO (Direct Preference Optimization) skips the reward model and RL loop: a simple classification-style loss directly increases log p(chosen) − log p(rejected), scaled by β controlling drift. Simpler, stabler, now the common default; RLHF/PPO still used when online exploration matters.",
      "Drag the DPO margin below: chosen probability rises, rejected falls — and watch the KL/drift warning when β is too small and the model starts gaming style over substance.",
    ],
    dryRun: [
      "Prompt: 'Explain gravity simply.' Chosen: clear analogy. Rejected: technically dense wall of equations.",
      "Reward model scores: chosen 2.1, rejected 0.4. PPO nudges policy to produce chosen-like responses more often, KL-penalized vs SFT reference.",
      "DPO instead: loss = −log σ(β·[(logπ(chosen)−logπ_ref(chosen)) − (logπ(rejected)−logπ_ref(rejected))]).",
      "As the margin (chosen advantage over rejected, relative to reference) grows, loss → 0. β small = allow big drift; β large = stay close to SFT behavior.",
    ],
    math: ["Pipeline: Pretrain → SFT → preference alignment (RLHF or DPO)", "RLHF objective: max E[r(x,y)] − β·KL(π ‖ π_ref)", "DPO loss: −log σ(β·Δ), Δ = log-ratio(chosen) − log-ratio(rejected) vs ref"],
    code: `# DPO with TRL (sketch)
from trl import DPOTrainer, DPOConfig

trainer = DPOTrainer(
    model=sft_model, ref_model=sft_reference,
    args=DPOConfig(beta=0.1, learning_rate=5e-7),
    train_dataset=pairs,   # {prompt, chosen, rejected}
)
trainer.train()`,
    example: "ChatGPT/Claude-style helpfulness, refusal of harmful requests, and tone consistency come largely from this stage — the base model already 'knows' the content; preference training decides which version of an answer you actually get.",
    mistakes: [
      "Reward hacking: optimize a reward model too hard and the policy finds exploits (verbose flattery, formatting tricks) humans didn't intend. KL penalty + fresh preference data are the brakes.",
      "Garbage preference pairs: if chosen/rejected differ in length only, the model learns 'longer = better'. Pair quality is the ceiling.",
      "Skipping SFT and preference-tuning a raw base model: it can't follow the format well enough for pairs to teach taste.",
    ],
    interview: [
      { q: "RLHF vs DPO?", a: "RLHF trains a separate reward model then runs PPO — flexible, can explore online, but complex and unstable. DPO derives a direct loss on preference pairs vs a reference model — no reward model, no RL loop, simpler and stable, but offline (fixed pairs) and can overfit pair quirks." },
      { q: "What does the KL penalty / β protect against?", a: "Drift from the SFT model: without it, preference optimization collapses diversity and exploits reward-model blind spots, degrading general capability. β trades alignment strength against staying close to the reference." },
    ],
    quiz: { q: "DPO trains on…", options: ["Single gold answers only", "Chosen vs rejected response pairs, no separate reward model", "Unlabeled web text", "Human-written rewards per token"], answer: 1, why: "DPO's loss directly widens the chosen–rejected log-probability margin relative to a reference model." },
  },
};
