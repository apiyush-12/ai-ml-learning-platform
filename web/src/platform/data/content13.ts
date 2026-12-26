// Batch 13 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT13: Record<string, ConceptContent> = {
  "ml-robust-regression-huber-ransac": {
    id: "ml-robust-regression-huber-ransac",
    aliases: [],
    tagline: "When outliers drag OLS around by its squared loss, Huber caps their pull and RANSAC ignores them entirely.",
    intuition: [
      "Ordinary least squares squares residuals, so one point 10 units off contributes 100× the loss of a point 1 unit off — the fit will happily tilt toward a handful of outliers and away from the other 95% of data. In the viz, push outliers to 25–45% and watch the red OLS slope collapse from the true 0.80 toward 0.2, while Huber and RANSAC stay near truth.",
      "Huber regression changes the loss: quadratic for small residuals (|r| ≤ δ), linear beyond. Outliers still pull, but with bounded force — influence grows like |r|, not r². It's fit by iteratively reweighted least squares (IRLS): fit, downweight big-residual points (w = δ/|r|), refit, repeat. Smooth, convex, one knob (δ, often 1.345σ).",
      "RANSAC (Random Sample Consensus) is the opposite philosophy: don't soften outliers, identify and exclude them. Sample a minimal subset (2 points define a line), fit, count inliers within a threshold; repeat hundreds of times; refit on the largest consensus set. It survives up to ~50% outliers — beyond Huber's comfort — but is non-deterministic and needs a sensible inlier threshold. Computer vision (homographies, pose) runs on RANSAC.",
    ],
    dryRun: [
      "True line y = 0.8x + 1, 40 points, 25% outliers shifted down ~5 units (viz default).",
      "OLS: outliers at high x have huge squared residuals → slope dragged to ≈0.45. Predictions for clean points are systematically wrong.",
      "Huber (δ=1): IRLS weights for outliers w = 1/|r| ≈ 0.2; after ~10 iterations slope ≈ 0.67. Better, not perfect — outliers still vote, just quietly.",
      "RANSAC: a 2-point sample is all-inlier with prob 0.75² ≈ 0.56, so in 300 samples the best consensus (~30 inliers) is certainly clean; refit slope ≈ 0.78.",
      "Iterations needed: N = log(1−p)/log(1−w^s). At 50% outliers, s=2: N≈17 for p=0.99. At s=7 (fundamental matrix), N explodes — minimal sample size is everything.",
    ],
    math: [
      "Huber loss: L(r) = ½r² if |r|≤δ, else δ(|r| − ½δ)",
      "IRLS weight: w(r) = 1 if |r|≤δ, else δ/|r|",
      "RANSAC: maximize |{i : |yᵢ − f(xᵢ)| < t}| over sampled minimal fits",
      "N = log(1−p) / log(1−(1−ε)^s), ε = outlier fraction, s = sample size",
      "Breakdown point: OLS 0%, Huber ~bounded influence, RANSAC/theil-sen up to 50%",
    ],
    code: `from sklearn.linear_model import HuberRegressor, RANSACRegressor, LinearRegression

huber = HuberRegressor(epsilon=1.35).fit(X, y)     # epsilon = delta in sigma units
ransac = RANSACRegressor(estimator=LinearRegression(),
                         residual_threshold=1.0,    # inlier band
                         random_state=0).fit(X, y)
print(ransac.inlier_mask_.sum(), "inliers of", len(y))`,
    example: "Sensor calibration and finance: a few glitched readings or fat-finger trades shouldn't tilt a pricing model. Huber is the default robust choice in statsmodels/GLMs; RANSAC is how your phone stitches panoramas — matching feature points where half the matches are wrong, and still finding the true homography.",
    mistakes: [
      "Deleting outliers by eye/z-score before fitting, then reporting OLS standard errors — you've biased both fit and uncertainty. Robust loss handles it principledly.",
      "RANSAC threshold too tight → consensus set is a lucky sliver, refit overfits it; too loose → outliers rejoin. Set t from noise scale (e.g. MAD of residuals).",
      "Using Huber when outliers are 40%+ and structured (a second regime, not noise) — bounded influence still bends. That's RANSAC/mixture-model territory.",
      "Forgetting robust methods assume outliers are the exception: if the 'outliers' are the signal (fraud!), robust fitting throws away what you came for.",
    ],
    interview: [
      { q: "Huber vs RANSAC — when each?", a: "Huber: smooth convex optimization, moderate contamination, need stable differentiable fit (also inside neural nets). RANSAC: heavy contamination up to ~50%, geometric models with minimal solvers, need explicit inlier set. Huber downweights; RANSAC excludes." },
      { q: "Why is OLS so fragile? Breakdown point?", a: "Squared loss gives unbounded influence: a single point at extreme x (leverage) with huge residual can rotate the line arbitrarily — breakdown point 0% (1/n). Robust estimators cap influence to raise breakdown toward 50%." },
    ],
    quiz: { q: "With 40% outliers, which estimator is most likely to recover the true line?", options: ["OLS", "Huber with large δ", "RANSAC with enough samples", "Ridge regression"], answer: 2, why: "RANSAC only needs one all-inlier minimal sample (0.6²=36% per try for a line) and ignores the rest. Huber still lets 40% of points pull with bounded-but-real force; ridge doesn't address outliers at all." },
  },
  "ml-learning-curve": {
    id: "ml-learning-curve",
    aliases: ["ml-validation-curve"],
    tagline: "Plot train vs validation error against dataset size and the curves tell you whether to get data, capacity, or regularization.",
    intuition: [
      "A learning curve answers the most expensive question in ML — 'will more data help?' — before you pay for it. Train on growing subsets (100, 300, 1k, 3k…), plot training and validation error at each size. The shapes diagnose bias vs variance directly; try the three scenarios in the viz.",
      "High bias (underfit): both errors plateau high and close together. The model can't even fit the training data, so more of the same data changes nothing — you need capacity, features, or less regularization. High variance (overfit): training error near zero, validation far above, and the gap shrinks as n grows — more data genuinely helps, as do regularization/augmentation/ensembles. Well-fit: small gap, low plateau near the irreducible noise floor.",
      "The validation curve is its sibling: error vs a hyperparameter (tree depth, C, λ) at fixed n — U-shaped, pick the bottom. Together they're the standard diagnostic pair: learning curve for data/capacity decisions, validation curve for hyperparameter choice. Both must be computed with proper CV folds, or the 'validation' line lies.",
    ],
    dryRun: [
      "Scenario: gradient boosting on 1,000 rows, train err 0.03, val err 0.24 (viz 'high variance' at n=1000).",
      "Gap = 0.21 → variance-dominated. Extrapolate the val curve: at n=10,000 val ≈ 0.12. Doubling data buys real improvement.",
      "Alternative check first (cheaper than data): stronger regularization / shallower trees — if val drops to 0.15 at same n, take that.",
      "Contrast high-bias at n=1000: train 0.245, val 0.26, gap 0.015. Collecting 10× data moves val to ~0.25. Spend on features/capacity instead.",
      "Rule: gap large → variance fixes; both high & converged → bias fixes; both low & converged → you're at the noise floor, ship it.",
    ],
    math: [
      "Expected error = bias² + variance + irreducible noise σ²",
      "Variance term shrinks ~ O(1/n); bias term doesn't move with n",
      "Learning curve: err_train(n), err_val(n) for n in geometric grid, CV-averaged",
      "Validation curve: err_val(λ) at fixed n — choose λ* at the minimum",
    ],
    code: `from sklearn.model_selection import learning_curve, validation_curve

sizes, train_scores, val_scores = learning_curve(
    model, X, y, train_sizes=[0.1, 0.3, 0.6, 1.0], cv=5, scoring="neg_mean_squared_error")
# plot -train_scores.mean(1) vs -val_scores.mean(1) against sizes

train_s, val_s = validation_curve(model, X, y, param_name="max_depth",
                                  param_range=[2, 4, 6, 8, 12], cv=5)`,
    example: "A churn model stuck at 0.24 validation error: the learning curve showed a fat gap still closing at max n, justifying a 3-month data-collection effort — and, just as valuably, in another project it showed converged high errors, killing a data purchase and redirecting budget to feature engineering.",
    mistakes: [
      "Reading a single train/val split as a curve — noise between subsets mimics trends. Average over CV folds at each size.",
      "Shuffling time-series data for the curve: leakage flattens the validation line and hides the variance you needed to see. Use time-based splits.",
      "Concluding 'more data' from a closing gap without extrapolating cost: if val improves 0.240→0.235 from 5k→10k, the next doubling buys ~0.002. Fit the trend before buying.",
      "Tuning hyperparameters at each n on the same validation set — the curve then measures tuning effort, not data value.",
    ],
    interview: [
      { q: "Train err 0.02, val err 0.20. Fixes, in order?", a: "Variance problem. Cheap first: regularization, shallower/simpler model, feature selection, augmentation, ensembling/bagging, early stopping. Then more data — learning curve gap says it will help. Don't add capacity." },
      { q: "How do you estimate if 10× data is worth it?", a: "Fit the validation learning curve (often err ≈ a + b·n^(−α)) on current sizes and extrapolate; compare predicted gain vs collection cost. If curves already converged (bias regime), predicted gain ≈ 0 regardless." },
    ],
    quiz: { q: "Learning curves converge: train 0.25, val 0.26, flat from n=2k to 10k. Best next move?", options: ["Collect 100k more rows", "Increase model capacity / add features", "Stronger regularization", "Lower the learning rate"], answer: 1, why: "Converged + high = bias-dominated. More data won't move it; regularization makes bias worse. Capacity/features attack the actual problem." },
  },
  "ml-target-encoding": {
    id: "ml-target-encoding",
    aliases: ["ml-feature-hashing"],
    tagline: "Encode high-cardinality categories as smoothed target means — and hash when cardinality explodes past memory.",
    intuition: [
      "One-hot encoding dies at high cardinality: 50,000 user IDs → 50,000 sparse columns. Target (mean) encoding replaces each category with a single number: the average target for that category. 'City → historical conversion rate' is one dense, informative feature trees and linear models both love. The catch is in the viz: a category seen 8 times with rate 1.00 is mostly luck.",
      "Smoothing shrinks rare categories toward the global mean: enc = (n·rate + m·global)/(n+m). m is a prior strength — drag it and watch Aizawl (n=8) collapse from 1.00 toward 0.30 while Mumbai (n=4200) barely moves. This is empirical-Bayes shrinkage: trust a category's own rate in proportion to its evidence.",
      "The mortal sin is leakage: encoding computed on the same rows the model trains on lets each row's label leak into its own feature (a singleton category encodes its own y exactly → train AUC 1.0, production collapse). Fix: out-of-fold encoding — compute each fold's encodings from the other folds. Feature hashing is the alternative when you can't even store a category dictionary (streaming, huge vocab): hash(category) mod B buckets. Collisions merge unrelated categories — drag buckets down in the viz and watch red clashes; with B=2^18 and signed hashing, collisions become negligible noise.",
    ],
    dryRun: [
      "Global conversion rate = 0.30. Kochi: n=60, rate 0.55. With m=100: enc = (60×0.55 + 100×0.30)/160 = (33+30)/160 = 0.394.",
      "Aizawl: n=8, rate 1.00 → (8 + 30)/108 = 0.352. The 'perfect' city is mostly prior — correctly.",
      "Mumbai: n=4200, rate 0.31 → (1302 + 30)/4300 = 0.310. Evidence overwhelms prior.",
      "Leakage check: category with n=1, y=1, encoded in-sample = 1.0 → model memorizes. Out-of-fold: that row's encoding comes from other folds where the category may not exist → global mean 0.30. Honest.",
      "Hashing: 8 cities into 4 buckets forces collisions (pigeonhole); into 64 buckets, likely none. Signed hashing multiplies by ±1 from a second hash bit so collisions cancel in expectation.",
    ],
    math: [
      "enc(c) = (n_c·ȳ_c + m·ȳ_global) / (n_c + m)",
      "m → 0: raw mean (high variance); m → ∞: global mean (no signal)",
      "Out-of-fold: enc for fold k computed on all folds ≠ k",
      "Hashing: bucket = h(category) mod B; sign = ±1 from h₂ for unbiasedness",
      "Collision prob ≈ 1 − exp(−k²/2B) for k categories (birthday bound)",
    ],
    code: `from sklearn.model_selection import KFold
import numpy as np

def oof_target_encode(X_cat, y, m=100, n_splits=5):
    enc = np.zeros(len(y)); global_mean = y.mean()
    for tr, va in KFold(n_splits, shuffle=True, random_state=0).split(X_cat):
        stats = {}
        for c, t in zip(X_cat[tr], y[tr]):
            n, s = stats.get(c, (0, 0.0)); stats[c] = (n + 1, s + t)
        for i in va:
            n, s = stats.get(X_cat[i], (0, 0.0))
            enc[i] = (s + m * global_mean) / (n + m)
    return enc
# production: encode with full-train stats; unseen category -> global_mean`,
    example: "Ad click prediction: advertiser ID, publisher ID, device model — millions of categories, target encoding (with OOF + smoothing) is the workhorse feature in Kaggle-winning and production CTR models alike. CatBoost builds ordered target statistics in natively for exactly this reason.",
    mistakes: [
      "In-sample target encoding without OOF — the #1 leakage bug in tabular ML. Validation looks miraculous; production is random.",
      "No smoothing (m=0): rare categories get extreme encodings the model trusts. Tune m by CV; 10–100 is typical.",
      "Encoding with a target that drifts (rates change over time) and never refreshing — encodings go stale; recompute on a schedule, consider time-decayed means.",
      "Hashing into too few buckets for the cardinality, or unsigned hashing in linear models (collisions bias weights upward). B ≥ 2^16, signed, for large vocab.",
    ],
    interview: [
      { q: "Target encoding vs one-hot for 100k categories?", a: "One-hot: 100k sparse columns, linear models can handle it with regularization, trees choke. Target encoding: 1 dense column capturing category quality, but leakage-prone and loses category identity (two categories with same rate are indistinguishable). Often combine: target-encode for trees, embeddings for NNs." },
      { q: "How exactly do you prevent target-encoding leakage?", a: "Out-of-fold encoding for training rows (each row encoded from folds excluding it), full-data statistics only for validation/test/production. Add smoothing and noise. CatBoost's ordered boosting is the same idea done sequentially." },
    ],
    quiz: { q: "A category appears once with y=1. In-sample target encoding gives it 1.0. The fix?", options: ["Drop the category", "Out-of-fold encoding + smoothing toward global mean", "One-hot encode it", "Increase m to infinity for all categories"], answer: 1, why: "OOF means that row's encoding never sees its own label; smoothing shrinks n=1 evidence toward the prior. The feature stays useful without leaking." },
  },
  "ml-generalized-additive-models-gam": {
    id: "ml-generalized-additive-models-gam",
    aliases: [],
    tagline: "A prediction built as a sum of per-feature curves — nonlinear like a forest, readable like linear regression.",
    intuition: [
      "A Generalized Additive Model predicts ŷ = β₀ + f₁(x₁) + f₂(x₂) + … where each fⱼ is a smooth curve (spline) learned for one feature. In the viz: conversion rises with age to a peak at 38 then falls, income saturates (tanh shape), study hours help with diminishing returns. Drag the sliders — each contribution is a bar you can audit, and they simply add up.",
      "This is the interpretability sweet spot regulators and doctors ask for: credit scoring, insurance pricing, clinical risk — domains where 'the forest said so' isn't an answer but a straight line is too crude. GAMs (and their boosted-tree cousin GA²M / EBM — Explainable Boosting Machines) often match black-box accuracy on tabular data while every feature's effect is a plottable curve. EBMs are literally GAMs trained by cyclic gradient boosting on one feature at a time.",
      "The price: no interactions unless you add pairwise terms fᵢⱼ(xᵢ,xⱼ) (GA²M adds a few selected ones). If the truth is 'income matters only for the young', a pure GAM averages that away. Shape constraints (monotonicity) are a bonus feature: force f to be non-decreasing when domain knowledge demands it — impossible to guarantee with a forest.",
    ],
    dryRun: [
      "Person: age 38, income ₹90k, study 14 h/week (viz default).",
      "f_age(38) = +0.65 (peak of the age curve), f_income(90) = +0.53, f_hours(14) = −0.01.",
      "Score = β₀ 0.20 + 0.65 + 0.53 − 0.01 = 1.37 → P = σ(1.6×1.37) ≈ 90%.",
      "Age them to 70: f_age drops to ≈ −0.20 → score 0.52 → P ≈ 70%. The entire change is attributable to one curve — that's the audit trail.",
      "Fitting: backfitting — repeatedly fit each fⱼ on partial residuals (y − β₀ − Σ_{k≠j} f_k) with a smoothing spline; or boost one feature at a time (EBM).",
    ],
    math: [
      "ŷ = β₀ + Σⱼ fⱼ(xⱼ),  each fⱼ a penalized spline (smoothness λ∫f″²)",
      "Identifiability: E[fⱼ] = 0 for each j (centered curves)",
      "Classification: logit P(y=1) = β₀ + Σ fⱼ(xⱼ)",
      "GA²M / EBM: + Σ fᵢⱼ(xᵢ, xⱼ) for a few selected interaction pairs",
    ],
    code: `from interpret.glassbox import ExplainableBoostingClassifier  # EBM = GA2M

ebm = ExplainableBoostingClassifier(interactions=10).fit(X, y)
print(ebm.score(X_test, y_test))
# per-feature shape functions + exact local contributions:
ebm.explain_global()   # the f_j curves
ebm.explain_local(X_test[:1])  # why this prediction, feature by feature`,
    example: "Hospital readmission and credit-risk models in production increasingly ship EBMs: accuracy within ~1% of XGBoost, but a clinician or regulator can see 'risk rises steeply after age 65, plateaus for BMI 25–30' as curves, and every individual decision decomposes into exact per-feature contributions — no post-hoc SHAP approximation needed.",
    mistakes: [
      "Expecting GAMs to capture interactions automatically — they won't. Check residuals / add pairwise terms (EBM interactions) where domain knowledge suggests them.",
      "Unpenalized splines wiggling to noise: smoothness penalty (or EBM's learning rate/early stopping) is what keeps curves honest.",
      "Correlated features splitting credit arbitrarily between their curves — same caveat as linear coefficients; group or drop near-duplicates.",
      "Extrapolating curves beyond training range: spline tails can shoot off. Clip inputs to observed quantiles in production.",
    ],
    interview: [
      { q: "GAM vs gradient boosting vs logistic regression?", a: "Logistic: linear, fully interpretable, underfits curves. GBM: interactions + nonlinearity, black box. GAM/EBM: nonlinear per-feature shapes, exact interpretability, no/few interactions. On tabular data EBM often ≈ GBM accuracy — try it when explanations are required." },
      { q: "How is a GAM fitted?", a: "Backfitting: cycle through features, fit each fⱼ (smoothing spline) on partial residuals holding others fixed, until convergence. EBM instead boosts shallow trees one feature at a time in round-robin — same additive structure, tree-shaped fⱼ." },
    ],
    quiz: { q: "A GAM's main structural limitation vs gradient boosting is…", options: ["It can't do classification", "No automatic feature interactions", "It needs feature scaling", "It only works with <10 features"], answer: 1, why: "Additivity is the interpretability bargain: f₁(x₁)+f₂(x₂) can't express 'x₁ matters only when x₂ is high' unless pairwise terms are added (GA²M)." },
  },
  "ml-kernel-pca-manifold-learning": {
    id: "ml-kernel-pca-manifold-learning",
    aliases: [],
    tagline: "When data lives on a curved surface, linear PCA crushes it — kernel PCA and manifold methods unroll it.",
    intuition: [
      "The Swiss roll in the viz is the canonical demo: points lie on a 2D sheet rolled up in 3D, colored by position along the sheet. Linear PCA projects onto flat axes — separate layers of the roll land on top of each other, colors mix, and 'nearest neighbors' in the projection are strangers from another layer. Toggle to the manifold view: the sheet unrolls, color varies smoothly, neighborhoods are truthful.",
      "Kernel PCA does PCA in an implicit feature space via the kernel trick: eigendecompose the centered kernel matrix K (RBF kernel) instead of the covariance. Curved structure that needs many linear components can collapse to 2–3 kernel components. Manifold learning proper — Isomap (geodesic distances + MDS), LLE (local linear reconstructions), Laplacian eigenmaps, t-SNE, UMAP — assumes data lies near a low-dimensional manifold and preserves local geometry while flattening it.",
      "Real data is full of manifolds: face images varying by pose/lighting, gene expression, word embeddings, sensor states. But beware the demo's cleanliness: real manifolds are noisy, sampled unevenly, and may not be globally flattenable (a sphere isn't). These methods are for visualization and feature extraction, and their embeddings don't come with a trustworthy inverse or out-of-sample map (kernel PCA/UMAP partially excepted).",
    ],
    dryRun: [
      "Swiss roll: t ∈ [1.5π, 4.5π], point = (t·cos t, h, t·sin t). Intrinsic coordinates are just (t, h) — 2 numbers.",
      "Linear PCA top-2: variance is dominated by the roll's diameter; layers overlap → a point's projection neighbors come from t values far apart. Color mixing in the viz = destroyed locality.",
      "Isomap: k-NN graph on the roll → shortest paths approximate geodesic distance along the sheet (≈ |t₁−t₂| arc length) → MDS embeds those distances in 2D → unrolled rectangle.",
      "Kernel PCA (RBF, tuned γ): kernel matrix eigendecomposition yields components that follow the roll; first two recover (t, h)-like coordinates.",
      "Check: trustworthiness/continuity metrics quantify how many projection-neighbors were true neighbors — PCA scores poorly here, manifold methods near 1.",
    ],
    math: [
      "Kernel PCA: eigendecompose centered K, Kᵢⱼ = k(xᵢ,xⱼ) = exp(−γ‖xᵢ−xⱼ‖²)",
      "Projection: component scores = Σᵢ αᵢ k(xᵢ, x) (needs training points kept)",
      "Isomap: geodesic d_G via graph shortest paths → classical MDS embedding",
      "Laplacian eigenmaps: minimize Σ wᵢⱼ‖zᵢ−zⱼ‖² s.t. constraints — bottom eigenvectors of L",
    ],
    code: `from sklearn.decomposition import KernelPCA
from sklearn.manifold import Isomap, LocallyLinearEmbedding

kpca = KernelPCA(n_components=2, kernel="rbf", gamma=0.05).fit_transform(X)
iso  = Isomap(n_neighbors=10, n_components=2).fit_transform(X)
# gamma / n_neighbors are critical: too small -> fragmented, too large -> linear`,
    example: "Single-cell RNA-seq: cells lie on developmental trajectories (manifolds) in 20k-gene space; UMAP embeddings reveal cell-type clusters and differentiation paths that PCA smears. Same story for visualizing LLM embedding spaces — structure is curved, linear projections lie by omission.",
    mistakes: [
      "Reading distances/cluster sizes off t-SNE/UMAP plots as quantitative truth — they preserve neighborhoods, distort global geometry. Clusters far apart aren't 'more different' in any calibrated unit.",
      "Kernel PCA γ untuned: too large → each point its own island; too small → back to linear PCA. Sweep γ, inspect explained variance in feature space.",
      "Applying manifold methods to data with no manifold structure (isotropic noise) — they'll still draw pretty blobs. Pretty ≠ real; validate with downstream tasks.",
      "Forgetting out-of-sample: Isomap/LLE/t-SNE can't embed tomorrow's new points without refitting (UMAP/KernelPCA can, approximately).",
    ],
    interview: [
      { q: "Kernel PCA vs PCA?", a: "PCA: linear projections, explicit loadings, fast, invertible-ish. Kernel PCA: PCA in kernel feature space — captures curved structure, components are combinations of training points (no loadings), O(n³) naive, γ-sensitive, no exact pre-image." },
      { q: "When does manifold learning beat PCA for features?", a: "When intrinsic dimensionality ≪ ambient and structure is curved (images, spectra, trajectories): downstream k-NN/classifiers on unrolled coordinates work where PCA features mix classes. When data is roughly linear/Gaussian, PCA is stabler and interpretable." },
    ],
    quiz: { q: "On the Swiss roll, linear PCA's core failure is…", options: ["Too slow", "Projection overlaps separate layers, creating false neighbors", "It needs labels", "It can't reduce to 2D"], answer: 1, why: "Flat projection of a rolled sheet superimposes distant layers. Locality — the thing downstream methods rely on — is destroyed; manifold/kernel methods follow the surface instead." },
  },
  "ai-graphrag": {
    id: "ai-graphrag",
    aliases: [],
    tagline: "Extract an entity graph from your corpus, summarize its communities, and answer global questions vector RAG can't.",
    intuition: [
      "Plain vector RAG retrieves chunks similar to the query — great for 'what does the contract say about SLA?', hopeless for 'what are the main themes across 10,000 documents?' because no single chunk contains the answer and top-k similarity never sees the whole corpus. GraphRAG (Microsoft, 2024) fixes the indexing: an LLM extracts entities and relationships from every chunk, building a knowledge graph over the corpus (viz: Acme, Falcon, Zenith, communities in color).",
      "The graph is partitioned into communities (Leiden algorithm — clusters of densely connected entities), and each community gets an LLM-written summary, hierarchically. Global search map-reduces over community summaries: partial answers per community, combined into a corpus-level answer. Local search instead starts from entities matching the query, expands their graph neighborhood, and pulls associated chunks — entity-centric detail with relationship context vector search would miss.",
      "Costs are real: indexing burns LLM calls on every chunk (extraction + summarization), graphs need updating as docs change, and extraction errors become structural. GraphRAG earns it when questions are sensemaking/global or relationship-heavy (investigations, legal discovery, org knowledge); for simple factoid QA over docs, vector RAG is cheaper and as good. Hybrid systems route by query type.",
    ],
    dryRun: [
      "Corpus: 500 internal docs. Indexing: chunk → LLM extracts (entity, relation, entity) triples → merge duplicates → graph of ~8k entities, 15k edges.",
      "Leiden clustering → ~120 communities; LLM summarizes each ('Vendor contracts & SLA risk…', 'Chennai expansion…'), then summarizes summaries up the hierarchy.",
      "Global query 'main risks this year?': map over top-level community summaries → partial answers with citations → reduce into one ranked answer. Vector RAG would return 5 similar chunks about one risk.",
      "Local query 'who owns Project Falcon's budget?': entity match Falcon → neighbors (Acme, Budget ₹4cr, CEO Rao) → their chunks → grounded answer.",
      "Update path: new docs → extract → merge into graph → affected communities re-summarized. Budget for this or the graph rots.",
    ],
    math: [
      "Graph G = (V entities, E relationships) extracted per chunk, deduplicated",
      "Communities: Leiden modularity maximization on G (hierarchical levels)",
      "Global: answer = Reduce({LLM(summary_c, q) : c ∈ communities})",
      "Local: context = chunks(entities within k hops of matched entities)",
    ],
    code: `# GraphRAG pipeline sketch (microsoft/graphrag)
# 1. index: chunk -> LLM entity/relation extraction -> graph
# 2. Leiden communities -> LLM community summaries (hierarchical)
# 3. query routing:
#    global -> map-reduce over community summaries
#    local  -> entity match -> neighborhood expansion -> chunks
#    basic  -> plain vector search (fallback for factoids)`,
    example: "Investigative journalism and legal e-discovery: 'how are these people/companies connected across 50k documents?' is a graph question. Microsoft's own evaluations showed GraphRAG winning decisively on global sensemaking queries (comprehensiveness/diversity) over naive RAG — at multiples of the indexing cost.",
    mistakes: [
      "Deploying GraphRAG for simple FAQ retrieval — extraction indexing cost 10–100× vector RAG for zero gain on factoid questions.",
      "Trusting extracted graph as ground truth: LLM extraction hallucinates entities/edges; dedupe/entity-resolution quality bounds everything downstream.",
      "Static graph, living corpus: without incremental update + community re-summarization, answers describe last quarter's organization.",
      "Global search over too many communities without hierarchy — map step explodes in tokens; use upper-level summaries first, drill down selectively.",
    ],
    interview: [
      { q: "GraphRAG vs vector RAG — when each?", a: "Vector: local factoid lookup, cheap indexing, fresh data. GraphRAG: global/sensemaking questions, multi-hop relationship queries, corpus-level themes. Route by query type; many production systems run both." },
      { q: "What are community summaries and why precompute them?", a: "Leiden clusters the entity graph; each cluster is LLM-summarized at index time. Global queries then map-reduce over summaries instead of reading the corpus per query — the only way corpus-level questions are answerable at query latency." },
    ],
    quiz: { q: "“What are the recurring themes across all 20,000 support tickets?” fails in vector RAG mainly because…", options: ["Embeddings are too small", "No single chunk contains the corpus-level answer; top-k similarity can't aggregate", "The LLM context is too short", "Tickets need OCR"], answer: 1, why: "Global sensemaking needs aggregation over the whole corpus — GraphRAG's precomputed community summaries + map-reduce. Retrieval of similar chunks answers local questions only." },
  },
  "ai-colbert-late-interaction": {
    id: "ai-colbert-late-interaction",
    aliases: [],
    tagline: "Keep one vector per token and match query-to-document token-by-token with MaxSim — fine-grained retrieval, still indexable.",
    intuition: [
      "Dense retrieval squeezes a whole document into one vector — 'best budget phone camera' and a flagship launch post can land close together because pooled embeddings average away which aspect matched. Cross-encoders fix quality by attending query×document jointly, but can't be pre-indexed (score every pair at query time). ColBERT (2020) splits the difference: late interaction. Encode query and document separately into per-token vectors; score by MaxSim — for each query token, take its best-matching document token, then sum.",
      "The viz matrix is the whole idea: Doc A matches every query aspect (budget→cheap 0.88, phone→smartphone 0.91, camera→camera 0.95; MaxSim Σ=3.29). Doc B is glossy but has nothing for 'budget' (max 0.48) — MaxSim punishes the missing aspect while a single pooled cosine (0.66 vs 0.61) ranks the wrong doc first. Token-level matching is why ColBERT-family models (ColBERTv2, PLAID indexing) top BEIR-style benchmarks.",
      "The bill: storage. One vector per token ≈ 100+ vectors/doc vs 1 — ColBERTv2's residual compression + PLAID centroid pruning cut this ~6–10×, making it practical. It's the middle rung of the retrieval ladder: BM25 → single-vector dense → late interaction → cross-encoder rerank, trading index size/latency for quality at each step.",
    ],
    dryRun: [
      "Query tokens: best, budget, phone, camera. Doc A tokens: cheap, smartphone, great, camera, battery.",
      "Similarity matrix computed (viz). MaxSim per query token: best→great 0.55, budget→cheap 0.88, phone→smartphone 0.91, camera→camera 0.95.",
      "Score A = 0.55+0.88+0.91+0.95 = 3.29. Doc B: 0.80+0.48+0.72+0.60 = 2.60. A wins by covering all aspects.",
      "Single-vector: pooled cosine A=0.61, B=0.66 — B's overall 'phone launch' vibe beats A's aspect coverage. Averaging destroys the signal MaxSim keeps.",
      "Indexing: document token vectors precomputed offline; query encoded live; PLAID prunes to candidate docs via centroid interaction before full MaxSim.",
    ],
    math: [
      "Score(q,d) = Σ_{i∈q} max_{j∈d} cos(E_q[i], E_d[j])   (MaxSim)",
      "Storage: |d| vectors/doc (compressed: residual quantization in ColBERTv2)",
      "vs bi-encoder: cos(pool(q), pool(d)) — 1 vector/doc, aspect-blind",
      "vs cross-encoder: full joint attention, no pre-indexing possible",
    ],
    code: `# ColBERT-style scoring (conceptual)
Q = encode_tokens(query)        # [n_q, dim], L2-normalized
D = encode_tokens(document)     # [n_d, dim], precomputed & indexed
sim = Q @ D.T                   # [n_q, n_d] token similarities
score = sim.max(dim=1).values.sum()   # MaxSim
# production: PLAID centroid pruning -> candidates -> exact MaxSim rerank`,
    example: "Legal/medical search where every query aspect must be present ('metformin contraindication renal impairment elderly') — single-vector retrieval returns generally-on-topic docs missing the crucial qualifier; late interaction requires each concept to find its match. RAG pipelines increasingly use ColBERT as the retriever feeding the LLM.",
    mistakes: [
      "Ignoring index size: naive ColBERT on 100M docs = billions of vectors. Budget compression (ColBERTv2/PLAID) or use it as reranker over dense top-100.",
      "MaxSim without query augmentation: ColBERT pads queries with [MASK] tokens for term weighting — skipping it in reimplementations quietly loses quality.",
      "Comparing MaxSim scores across queries (unnormalized sum over query tokens) — fine for ranking within a query, meaningless as an absolute threshold.",
      "Assuming late interaction replaces reranking: cross-encoders still win on top-10 precision; ColBERT's job is recall at quality.",
    ],
    interview: [
      { q: "Bi-encoder vs cross-encoder vs ColBERT?", a: "Bi-encoder: separate encoding, 1 vector/doc, ANN-searchable, aspect-blind. Cross-encoder: joint attention, best quality, O(corpus) per query — rerank only. ColBERT: per-token vectors + MaxSim, pre-indexable, near-cross-encoder quality, large index." },
      { q: "Why does MaxSim beat mean-pooling for multi-aspect queries?", a: "Pooling averages token meanings into one point; a doc matching 3/4 aspects strongly and missing one can still be 'close'. MaxSim sums per-aspect best matches — a missing aspect contributes its low max, directly penalizing incomplete coverage." },
    ],
    quiz: { q: "ColBERT's MaxSim score for a document is…", options: ["Cosine of pooled embeddings", "Sum over query tokens of their maximum similarity to any document token", "Attention weight of [CLS]", "BM25 over token vectors"], answer: 1, why: "Late interaction: per-token vectors both sides, each query token takes its best document-token match, summed. Aspect coverage is enforced token by token." },
  },
  "ai-steering-vectors-representation-engineering": {
    id: "ai-steering-vectors-representation-engineering",
    aliases: [],
    tagline: "Find the direction in activation space that means 'honest' or 'refuse', then add it at inference — behavior control without retraining.",
    intuition: [
      "Inside a transformer, concepts live as directions in the residual stream: 'honesty vs sycophancy', 'refusal', 'French vs English', 'happy vs sad' are approximately linear axes (the linear representation hypothesis). Representation engineering / activation steering finds such a direction — e.g. mean activation difference between contrastive prompt pairs ('honest answer' vs 'sycophantic answer') — and at inference adds α·v̂ to activations at a chosen layer. Drag α in the viz: same weights, same prompt, behavior slides from sycophantic through direct to broken refusal.",
      "This is why it's powerful: no fine-tuning, instant, reversible, composable (add honesty, subtract sycophancy), and it works on frozen/API-adjacent open models. Anthropic's 'Golden Gate Claude' (amplifying a bridge feature via SAE) is the famous demo; refusal-direction research showed a single direction mediates refusal across harmful categories — remove it and safety training largely evaporates, add it and harmless prompts get refused.",
      "The catch is precision: directions are entangled. Push α too far and coherence collapses (viz right end); steer at the wrong layer and nothing happens; a direction found on one prompt distribution may not generalize. Steering is a scalpel for research and a knob for products (tone, verbosity, language), not a replacement for training — and the refusal-direction result cuts both ways for safety: alignment that's one direction deep is one direction removable.",
    ],
    dryRun: [
      "Collect contrastive pairs: prompts eliciting honest vs sycophantic replies; record residual-stream activations at layer L (say 2/3 depth) at the last token.",
      "v = mean(h_honest) − mean(h_sycophantic); normalize v̂. (Or PCA top component of differences — 'reading' the direction.)",
      "Inference: h ← h + α·v̂ at layer L for every generated token. α=0: baseline. α=+1: measurably more direct/honest (viz bars). α=+2: refusal/breakage climbs — off-manifold activations.",
      "Validate: sweep α on held-out prompts, measure target behavior + perplexity/coherence. The usable window is where behavior moves before quality tanks.",
      "SAE variant: steer a single sparse-autoencoder feature instead of a mean-difference direction — cleaner, more monosemantic, needs a trained SAE.",
    ],
    math: [
      "v = E[h | honest] − E[h | sycophantic]  (contrastive mean difference)",
      "Steer: h'_L = h_L + α·v̂ at layer L, all positions or last-token only",
      "Linear representation hypothesis: concepts ≈ directions; probes read them, steering writes them",
      "α window: behavior shift ∝ α until off-manifold degradation dominates",
    ],
    code: `# activation steering sketch (transformer-lens style)
v = (acts_honest.mean(0) - acts_sycophantic.mean(0))
v = v / v.norm()
def steer_hook(act, hook, alpha=1.0):
    act[:, :, :] += alpha * v      # add direction at layer L
    return act
model.run_with_hooks(prompt, fwd_hooks=[("blocks.20.hook_resid_post", steer_hook)])`,
    example: "Products steer tone/verbosity/language without per-variant fine-tunes; researchers use steering to test causal claims about circuits (does this direction actually control refusal, or just correlate?). The refusal-direction papers (2024) reshaped how labs think about safety robustness — and why weight access matters.",
    mistakes: [
      "Steering too hard: large α pushes activations off the training manifold — repetition, refusal, gibberish. Always sweep α with a coherence metric, not just target behavior.",
      "Wrong layer: early layers too syntactic, final layers too committed. Middle-late layers (~60–80% depth) usually steer best; sweep it.",
      "Direction from biased contrast pairs: if honest examples are also longer/formal, v encodes length/formality too — steering then changes style, not honesty. Match pairs carefully.",
      "Treating steering as alignment: it's inference-time and removable by anyone with weight/activation access. It complements, never replaces, training-time safety.",
    ],
    interview: [
      { q: "Steering vs fine-tuning vs prompting for behavior control?", a: "Prompting: zero-cost, fragile, context-hungry. Steering: instant, reversible, composable, needs activation access + direction validation, can degrade coherence. Fine-tuning: durable, works via API, expensive, catastrophic-forgetting risk. Choose by access and permanence needed." },
      { q: "What does the single refusal direction imply?", a: "Refusal behavior across harm categories is mediated by one linear direction — ablating it jailbreaks, adding it over-refuses. Alignment can be surprisingly low-dimensional, which is both an interpretability gift and a robustness warning." },
    ],
    quiz: { q: "Activation steering changes model behavior by…", options: ["Updating weights with contrastive loss", "Adding a scaled concept direction to residual-stream activations at inference", "Editing the system prompt", "Retraining the unembedding"], answer: 1, why: "h ← h + α·v̂ at a chosen layer. Weights untouched — which is why it's instant, reversible, and removable." },
  },
  "ai-tree-of-thoughts-search-reasoning": {
    id: "ai-tree-of-thoughts-search-reasoning",
    aliases: [],
    tagline: "Generate candidate thoughts, score them, prune dead ends, and search — deliberation instead of one greedy chain.",
    intuition: [
      "Chain-of-thought commits to a single reasoning path: one wrong early step and the whole chain is garbage, with no backtracking. Tree of Thoughts (ToT, 2023) treats reasoning as search: at each step, generate several candidate 'thoughts' (intermediate steps), have the model evaluate each state's promise, prune the hopeless, and explore with BFS/DFS/beam search. In the viz Game-of-24, CoT picking 10+9 first is dead; ToT keeps 13−9=4 alive, prunes 23+4 (score 0.15), and finds (10−(13−9))×4=24.",
      "The original results were dramatic on search-shaped tasks: Game of 24 success 4% (CoT) → 74% (ToT); creative writing and crosswords similarly. The mechanism is classical AI search wearing an LLM: the model is both the move generator (propose thoughts) and the heuristic evaluator (score states 'sure/maybe/impossible'), the algorithm supplies lookahead and backtracking that autoregressive decoding lacks.",
      "Cost is the constraint: branching factor b × depth d evaluations, each an LLM call — easily 50–100× CoT tokens. Modern reasoning models internalize much of this (trained search/backtracking in the chain, test-time compute), and MCTS variants (AlphaProof-style, rStar) push further with learned value functions. ToT's lasting lesson: when a task has verifiable intermediate states and dead ends, explicit search beats longer single chains.",
    ],
    dryRun: [
      "Game of 24: numbers 4, 9, 10, 13. Generate 3 first moves: 13−9=4 (score 0.80), 10+9=19 (0.35), 13+10=23 (0.55).",
      "BFS expands level by level; DFS dives down 13−9 first (highest score). Both prune children scoring <0.25 (13,23-state 0.20; 9,27-state 0.15).",
      "From 4,4,10: moves 10−4=6 → 4,6 (0.90) and 4+4=8 → 8,10 (0.30). Search follows 0.90.",
      "4,6 → 6×4=24 ✓. Total expansions ~6–8 nodes vs exploring all 3^3=27 paths blindly — the evaluator heuristic does the pruning work.",
      "Failure mode check: if the evaluator scores the true path 0.2, pruning kills the solution. Beam width / threshold trades compute against that risk.",
    ],
    math: [
      "State s = partial reasoning; actions = sampled thoughts; value V(s) = LLM self-evaluation",
      "BFS/DFS/beam over thought tree; prune V(s) < τ",
      "Cost ≈ O(b·d) generations + O(b·d) evaluations (vs 1 chain for CoT)",
      "MCTS upgrade: UCB selection + rollout/value net instead of one-shot V(s)",
    ],
    code: `# Tree of Thoughts sketch
frontier = [initial_state]
for depth in range(max_depth):
    candidates = []
    for s in frontier:
        for thought in llm.sample_thoughts(s, k=branching):
            s2 = s + thought
            candidates.append((llm.evaluate(s2), s2))  # value heuristic
    frontier = [s for v, s in sorted(candidates, reverse=True)[:beam] if v > tau]
    if any(is_solution(s) for s in frontier): break`,
    example: "Planning, code generation with test feedback, math proving: anywhere intermediate states can be scored (tests pass? proof checker? evaluator model?), search over thoughts beats sampling one chain. AlphaProof/AlphaGeometry are this idea at scale with formal verifiers as the evaluator.",
    mistakes: [
      "ToT on tasks with no meaningful intermediate evaluation (open-ended chat) — the heuristic is noise, search amplifies it, cost explodes for nothing.",
      "Pruning threshold too aggressive with a weak evaluator: correct-but-unusual paths score low early and get cut. Wider beam before deeper search.",
      "Counting only generation cost: evaluation calls often dominate. Cache, batch, or use a smaller evaluator model.",
      "Reimplementing ToT where a reasoning model already searches internally — measure first; explicit search must beat 'just sample k chains + majority vote' (self-consistency) to justify itself.",
    ],
    interview: [
      { q: "ToT vs CoT vs self-consistency?", a: "CoT: one chain, no backtracking. Self-consistency: many independent chains, majority vote — helps when errors are random. ToT: structured search with state evaluation + pruning — helps when early choices create dead ends and intermediate states are scorable. Cost rises in that order." },
      { q: "What makes a task ToT-suitable?", a: "Decomposable into intermediate states, dead ends exist, and states can be evaluated better than chance (verifier, tests, or reliable self-eval). Game of 24, planning, proving: yes. Essay writing: mostly no." },
    ],
    quiz: { q: "Tree of Thoughts beats chain-of-thought mainly when…", options: ["The answer is a single fact", "Early reasoning choices create dead ends and intermediate states can be evaluated/pruned", "Context window is small", "Temperature is 0"], answer: 1, why: "Search + evaluation + backtracking rescues paths CoT commits to blindly. Without scorable intermediate states, the extra compute buys nothing." },
  },
  "ai-logit-lens-attention-sinks": {
    id: "ai-logit-lens-attention-sinks",
    aliases: [],
    tagline: "Project every layer through the unembedding to watch predictions crystallize — and see attention dumping mass on token zero.",
    intuition: [
      "The logit lens (nostalgebraist, 2020) is a beautifully simple probe: take the residual stream at any intermediate layer, apply the final layer-norm + unembedding matrix, and read off a vocabulary distribution — 'what would the model predict if it stopped here?' Drag the layer slider: early layers predict frequent tokens ('the'), middle layers surface associations ('France', 'capital'), and 'Paris' crystallizes well before layer 32. The residual stream maintains a running, refinable prediction — each block edits it.",
      "This reframes the transformer: not a pipeline computing features then deciding, but an iterative refinement where late layers often just sharpen confidence (the basis of early-exit). Tuned lens improves the probe with per-layer learned affine maps, fixing early-layer distortion — logit lens readings in the first layers are approximate, a known caveat.",
      "Attention sinks are the companion phenomenon: softmax attention must sum to 1, so heads with nothing relevant to attend to dump mass on the first token (BOS) — a learned 'no-op' parking spot, visible in the viz as 40–60% of attention on token 0 in middle layers. It matters practically: StreamingLLM showed keeping just the first few sink tokens + a sliding window enables infinite-length generation, while evicting the sink collapses perplexity. Sinks also explain first-token artifacts in quantization and KV-cache compression.",
    ],
    dryRun: [
      "Prompt: 'The capital of France is'. Layer 0–4 lens: P(the) highest — residual ≈ token embedding + position, prediction is frequency prior.",
      "Layer ~10: 'France'/'capital' associations rise (MLP key-value memories firing), P(Paris) climbing through ~20%.",
      "Layer ~18–24: P(Paris) > 70% — answer decided; remaining layers sharpen to ~90% and handle formatting/next-token prep.",
      "Sink check at layer 16: average attention to BOS ≈ 50%. Those heads aren't 'reading' BOS content; softmax needs a dump target and BOS (always present, semantically empty) is it.",
      "StreamingLLM test: generate 10k tokens with window 4k + 4 sink tokens kept → stable. Evict sinks → perplexity explodes within hundreds of tokens.",
    ],
    math: [
      "Logit lens: p_l = softmax(W_U · LN(h_l)) for each layer l",
      "Tuned lens: p_l = softmax(W_U · (A_l h_l + b_l)), A_l learned per layer",
      "Sink: Σ_positions attn(·, 0) ≫ uniform — softmax no-op via BOS",
      "StreamingLLM: keep sink tokens + sliding window KV → bounded memory, stable ppl",
    ],
    code: `# logit lens with transformer-lens
logits, cache = model.run_with_cache(prompt)
for layer in range(model.cfg.n_layers):
    h = cache[f"blocks.{layer}.hook_resid_post"][0, -1]
    p = (model.W_U.T @ model.ln_final(h)).softmax(-1)
    top = p.topk(3)
    print(layer, [(model.to_string(i), round(float(v), 3)) for v, i in zip(top.values, top.indices)])`,
    example: "Debugging and safety: logit lens shows at which layer a refusal or a memorized answer forms; early-exit systems use mid-layer confidence to skip compute; KV-cache engineers preserve sink tokens explicitly. It's the first tool interpretability researchers reach for on a new model.",
    mistakes: [
      "Over-reading early-layer lens output: residual basis shifts across layers, so raw logit lens is distorted early — use tuned lens for quantitative claims.",
      "Assuming the layer where P(answer) peaks is where the 'computation' happened — lens shows when prediction is readable, components upstream did the work.",
      "Evicting/compressing KV cache uniformly: dropping sink tokens (tiny fraction) destroys generation. Cache policies must special-case the first tokens.",
      "Treating sinks as a bug to train away: they're a functional softmax no-op; removing them without an alternative (e.g. attention with a learned sink logit) hurts.",
    ],
    interview: [
      { q: "What does the logit lens reveal about transformer computation?", a: "The residual stream carries a progressively refined next-token prediction; answers often crystallize mid-network, late layers sharpen. Supports early-exit and the 'iterative refinement' view over 'features then decide'." },
      { q: "Why do attention sinks form, and why care?", a: "Softmax must allocate mass; heads with no relevant target park it on BOS/first token. Care because KV eviction, quantization, and long-context streaming must preserve sink tokens or generation collapses (StreamingLLM)." },
    ],
    quiz: { q: "StreamingLLM keeps the first few tokens' KV forever because…", options: ["They contain the system prompt", "They are attention sinks — evicting them collapses generation quality", "They are the most recent tokens", "Positional embeddings require it"], answer: 1, why: "Heads dump no-op attention mass on initial tokens; removing them from the cache breaks the softmax equilibrium everywhere downstream." },
  },
};
