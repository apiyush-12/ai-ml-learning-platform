// Batch 18 interactive topics (5 ML tree-ensemble deep-dive + 5 AI MoE deep-dive).
import type { ConceptContent } from "./content";

export const CONTENT18: Record<string, ConceptContent> = {
  "ml-extra-trees-extremely-randomized-trees": {
    id: "ml-extra-trees-extremely-randomized-trees",
    aliases: [],
    tagline: "Random Forest, but the split thresholds are drawn at random — more decorrelation, faster training, similar accuracy.",
    intuition: [
      "Random Forest decorrelates trees two ways: bootstrap samples and random feature subsets, but each split threshold is still the best one found by searching sorted values. Extra Trees (Geurts et al., 2006) goes further: for each candidate feature it draws ONE threshold uniformly at random between the feature's min and max in the node, and only then picks the best among those random candidates. Trees are trained on the full dataset (no bootstrap by default).",
      "Why would random thresholds work? Ensembles win by averaging away variance, and the more independent the trees, the stronger the averaging. Random cut-points make trees disagree more (the viz's disagreement readout) while each tree stays reasonably accurate because the best-of-random-candidates is still a decent split. The bias rises slightly; variance falls more.",
      "There is a speed dividend too: no sorting/searching for optimal thresholds at every node, so training is markedly faster than Random Forest, especially with many features. In sklearn, ExtraTreesClassifier/Regressor often match or beat RandomForest on noisy tabular data and are a strong default baseline.",
    ],
    dryRun: [
      "90 training points, two overlapping blobs; test set 300 fresh points. Depth 5, 25 trees.",
      "Extra Trees: each node draws one random threshold per feature, picks the better of the two by Gini, grows on all 90 points.",
      "Random Forest: bootstrap-resamples 90 points per tree and searches ~11 quantile thresholds per feature for the best split.",
      "Extra Trees: train 94.4%, test 93.0%, disagreement 0.034. Toggle to Random Forest: train 95.6%, test 91.7%, disagreement 0.032 — RF fits train harder, ET generalizes slightly better here with more decorrelated trees.",
      "Slide trees 1 → 60: single-tree accuracy jumps around; by ~25 trees both ensembles stabilize — variance averaging in action.",
    ],
    math: [
      "Split: for feature f, threshold τ ~ Uniform(min_f, max_f) in the node; choose (f, τ) minimizing weighted Gini among random candidates",
      "Ensemble prediction = average of tree probabilities (classification) or values (regression)",
      "Var(ensemble) ≈ ρσ² + (1−ρ)σ²/T — lower tree correlation ρ is the whole game",
      "No bootstrap by default: each tree sees all n samples",
    ],
    code: `from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

et = ExtraTreesClassifier(n_estimators=500, n_jobs=-1, random_state=0)
rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0)
et.fit(X_train, y_train); rf.fit(X_train, y_train)
print(et.score(X_test, y_test), rf.score(X_test, y_test))`,
    example: "Noisy sensor/telemetry classification with hundreds of features: Extra Trees trains in a fraction of Random Forest's time, is less prone to memorizing exact threshold quirks of the training set, and feature importances stay meaningful. A common Kaggle move is averaging Extra Trees + Random Forest + gradient boosting predictions.",
    mistakes: [
      "Assuming random thresholds = random predictions: candidates are still scored and the best chosen; randomness is in the proposal, not the selection.",
      "Enabling bootstrap and expecting the same behaviour: bootstrap=True makes it closer to Random Forest; default Extra Trees uses all samples, which changes OOB availability (no OOB score by default).",
      "Using it when exact thresholds matter (e.g. a hard physical cutoff in the data): best-split search finds sharp cutoffs faster; Extra Trees needs more trees/depth to approximate them.",
      "Forgetting max_features still applies: feature subsampling per split stacks on top of random thresholds.",
    ],
    interview: [
      { q: "Extra Trees vs Random Forest in one breath?", a: "Both average many decorrelated trees. RF: bootstrap data + optimal threshold search. Extra Trees: all data + uniformly random thresholds scored afterwards — more decorrelation, faster training, slightly higher bias." },
      { q: "Why doesn't randomizing thresholds destroy accuracy?", a: "Ensemble error is dominated by variance and tree correlation. Best-of-random splits keep individual trees decent while cutting correlation, so the average improves even though each split is suboptimal." },
    ],
    quiz: { q: "In Extra Trees, the split threshold for a feature is chosen by…", options: ["Searching all sorted values for the best split", "Drawing uniformly at random between min and max, then scoring candidates", "Using the feature mean", "Gradient descent"], answer: 1, why: "Random proposal + scored selection is the defining trick; it decorrelates trees and skips threshold search." },
  },
  "ml-lightgbm-leaf-wise-growth-histograms": {
    id: "ml-lightgbm-leaf-wise-growth-histograms",
    aliases: [],
    tagline: "Grow the tree where the gain is: leaf-wise expansion plus histogram binning is why LightGBM is fast and strong on tabular data.",
    intuition: [
      "Classic gradient boosting (XGBoost's default) grows trees level-wise: every leaf at a depth is split before going deeper, producing balanced trees. But many of those splits have tiny gain — budget wasted. LightGBM grows leaf-wise: at each step, split the single leaf with maximum loss reduction, wherever it is. For the same number of leaves, leaf-wise trees reach lower loss; the tree becomes asymmetric and deep along informative paths.",
      "The second trick is histograms: continuous features are discretized into at most 255 bins, and split search scans bin boundaries using pre-aggregated gradient/hessian sums per bin instead of sorting every value. Split finding drops from O(n) per feature to O(bins) and memory shrinks (uint8 bins). In the viz, 8 bins is too coarse for this data's sharp step effects (test MSE ~35), 32 bins recovers most of it (~25), and 255 bins is near-exact (~15) while still scanning at most 254 candidates per feature instead of every sorted value.",
      "The control knob changes meaning: num_leaves (default 31) is the real capacity dial, not max_depth. Leaf-wise growth overfits faster on small data, so num_leaves, min_data_in_leaf, and feature_fraction regularization matter more than in level-wise boosting.",
    ],
    dryRun: [
      "240 training points, y from two step effects + slope + sine + noise; leaf budget 15, 32 bins.",
      "Leaf-wise: repeatedly split the max-gain leaf → max depth 6, train MSE 15.1, test MSE 24.6 at 15 leaves.",
      "Level-wise: balanced max depth 4, train MSE 19.1, test MSE 26.2 — same 15 leaves, worse loss; several splits spent on low-gain leaves.",
      "Bins 8 → 32 → 255: candidates per feature 7 → 31 → 254; leaf-wise test MSE 36.6 → 24.6 → 14.8 on this sharp-step data. On smooth real data 255 bins is effectively exact and far cheaper than sorting.",
      "Raise the leaf budget: train MSE keeps falling; on small data leaf-wise test MSE turns up first — capacity control via num_leaves.",
    ],
    math: [
      "Leaf-wise: next split = argmax over current leaves of gain; stop at num_leaves",
      "Gain(split) = G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)  (gradient/hessian sums)",
      "Histogram: bin feature into ≤255 buckets; aggregate (G, H) per bin; scan bin boundaries only",
      "Split search cost: O(bins) per feature per leaf instead of O(n log n) sorting",
    ],
    code: `import lightgbm as lgb

model = lgb.LGBMRegressor(
    n_estimators=800, learning_rate=0.05,
    num_leaves=31,          # the real capacity knob
    min_child_samples=20,   # guard leaf-wise overfitting
    max_bin=255,            # histogram resolution
    subsample=0.8, colsample_bytree=0.8,
)
model.fit(X_train, y_train)`,
    example: "Click-through-rate prediction on tens of millions of rows: histogram binning makes each boosting round scan 255 bins instead of millions of sorted values, and leaf-wise growth extracts more gain per tree — the combination is why LightGBM dominates large tabular workloads and Kaggle leaderboards.",
    mistakes: [
      "Tuning max_depth while leaving num_leaves at 31: leaf-wise trees ignore depth balance; num_leaves is the capacity control.",
      "num_leaves=127+ on a few thousand rows: leaf-wise growth memorizes; test error rises while train error falls.",
      "Assuming histograms lose much accuracy: 255 bins is nearly exact for split purposes; the approximation error is tiny next to noise.",
      "Ignoring min_data_in_leaf: deep leaf-wise paths can end in leaves with a handful of points and wild values.",
    ],
    interview: [
      { q: "Leaf-wise vs level-wise growth?", a: "Level-wise splits all leaves at a depth (balanced, some wasted splits). Leaf-wise always splits the max-gain leaf (asymmetric, lower loss per leaf, more overfit-prone). LightGBM = leaf-wise; XGBoost default = level-wise (depth-wise)." },
      { q: "Why are histograms so much faster?", a: "Features are binned once into ≤255 buckets; split search aggregates gradient/hessian sums per bin and scans bin boundaries — O(bins) instead of sorting O(n) values per feature per node, with uint8 memory." },
    ],
    quiz: { q: "In LightGBM, the main capacity knob analogous to tree size is…", options: ["max_depth only", "num_leaves", "max_bin", "learning_rate"], answer: 1, why: "Leaf-wise growth stops at num_leaves; depth is a side effect. max_bin controls histogram resolution, not capacity." },
  },
  "ml-catboost-ordered-boosting-target-statistics": {
    id: "ml-catboost-ordered-boosting-target-statistics",
    aliases: [],
    tagline: "Target encoding leaks the label into the feature. CatBoost encodes each row using only the rows before it — no leakage, honest scores.",
    intuition: [
      "High-cardinality categoricals (user_id, city, product) are usually handled by target encoding: replace the category with its mean label. Done naively on the full training set, each row's encoding includes its own label — the feature partially IS the target. The model learns to trust it, train score looks great, and test performance collapses. This is target leakage, and it is worst exactly where encoding is most needed: rare categories with few rows.",
      "CatBoost's ordered target statistics borrow from online learning: randomly permute the training rows; encode each row using only rows earlier in the permutation (plus a prior/smoothing term). A row's own label never enters its encoding. Ordered boosting applies the same idea to gradients: residuals for each row come from a model trained only on earlier rows, preventing the prediction shift that standard boosting suffers with target-encoded features.",
      "In the viz, 24 categories with true rates from 0.08 to 0.92 and few rows each: naive encodings scatter wildly and train MSE is deceptively low; ordered encodings hug the truth and train MSE ≈ test MSE. The honest train score is the point — model selection stops lying to you.",
    ],
    dryRun: [
      "24 categories, 6 rows each (144 rows), prior weight 1.",
      "Naive encoding: category mean including own label. A category with 1/6 positives encodes ~0.21; its positive row 'predicts itself'.",
      "Ordered encoding: permute rows; first occurrence of a category gets the prior mean, later rows get the running mean of earlier rows only.",
      "Result: naive train MSE 0.141 vs test 0.198 (optimism gap 0.057); ordered train MSE 0.215 vs test 0.216 (gap 0.001). Ordered test MSE is not magically lower in this toy — partial-history encodings are noisier — the win is an honest training signal the booster cannot over-trust.",
      "Rows/category 6 → 20: naive optimism gap shrinks 0.057 → 0.022 as own-label weight dilutes; prior weight ↑ shrinks rare-category encodings toward the global mean.",
    ],
    math: [
      "Naive: enc(c) = (Σ_{i: cat_i=c} y_i + a·p) / (n_c + a) — includes row i itself",
      "Ordered: enc_i = (Σ_{j before i in permutation, cat_j=c} y_j + a·p) / (count_before + a)",
      "p = global mean (prior), a = prior weight (smoothing strength)",
      "Ordered boosting: gradient for row i from model trained on rows before i only",
    ],
    code: `from catboost import CatBoostClassifier

model = CatBoostClassifier(
    iterations=1000, learning_rate=0.05, depth=6,
    cat_features=["city", "device", "campaign_id"],  # handled natively
    loss_function="Logloss", verbose=False,
)
model.fit(X_train, y_train)   # ordered target stats + oblivious trees inside`,
    example: "Ad click prediction with campaign_id / publisher_id features having millions of rare categories: naive target encoding overfits catastrophically; CatBoost's ordered statistics plus oblivious trees handle them natively, which is why CatBoost is often the strongest off-the-shelf model on categorical-heavy tabular data.",
    mistakes: [
      "Computing target encoding on the full dataset before cross-validation: leakage contaminates every fold. Encode inside folds (out-of-fold encoding) or use CatBoost.",
      "No smoothing for rare categories: a category seen once with y=1 encodes as 1.0 — pure noise presented as certainty.",
      "Assuming ordered encoding makes train score 'worse': it makes it honest. Comparing models by leaked train/CV scores selects the leakiest model.",
      "One-hot encoding a 100k-category feature instead: sparse explosion; ordered target statistics exist precisely for this.",
    ],
    interview: [
      { q: "What is target leakage in target encoding?", a: "The encoding of a row includes its own label, so the feature correlates with the target beyond true category signal. Train/CV scores inflate, especially for rare categories; test performance drops." },
      { q: "How does CatBoost prevent it?", a: "Ordered target statistics: permute rows, encode each from previous rows only with a prior. Ordered boosting similarly computes gradients from models trained on earlier rows, removing prediction shift." },
    ],
    quiz: { q: "A category appears once in training with y=1. Naive target encoding (no smoothing) gives it…", options: ["0.5", "1.0 — and the model learns to trust it completely", "The global mean", "0"], answer: 1, why: "Mean of one positive row is 1.0 including its own label: maximal leakage. Smoothing/ordered encoding pulls it toward the prior." },
  },
  "ml-oblivious-decision-trees": {
    id: "ml-oblivious-decision-trees",
    aliases: [],
    tagline: "Same split at every node of a level: depth d means d decisions, 2^d leaves, one truth-table lookup.",
    intuition: [
      "A regular decision tree chooses a different split at every node — up to 2^d − 1 distinct splits at depth d. An oblivious tree (also called decision table) constrains all nodes at the same level to use the identical feature and threshold. Depth d therefore means exactly d split conditions and 2^d leaves arranged as a truth table over the d binary outcomes.",
      "Inference becomes trivially fast: evaluate d conditions, pack the bits into an index, look up the leaf value. No pointer chasing, perfect for SIMD/GPU vectorization and even hardware. The constraint is also strong regularization — the tree cannot carve out one-off regions for individual noisy points, which is why CatBoost's oblivious trees generalize well on tabular data and resist overfitting.",
      "On the XOR pattern in the viz, depth 3 captures the quadrants (truth-table leaves near 0.06/0.93/0.98/0.03 for the pure cells) with just 3 shared splits. Depth 2 fails instructively: greedy search sees no gain from the first XOR split and picks a spurious cut — a regular tree has the same greedy weakness plus more distinct splits.",
    ],
    dryRun: [
      "180 points, label = XOR of (x>50, y>50) with 8% label flips; test 500 points.",
      "Oblivious depth 2: greedy level-1 split finds almost no Gini gain anywhere (XOR property) and picks a spurious x<75 cut; test accuracy only 72.8%. Greedy search, oblivious or not, struggles with XOR.",
      "Oblivious depth 3 (default): splits x<75, y<50, x<50 recover the quadrants — train 93.9%, test 93.0%, just 3 distinct splits, 8 leaves. Depth 4-5 subdivides further near the noise ceiling.",
      "Regular tree at depth 2: 3 distinct splits, test 69.0% — more split parameters than oblivious depth 2, worse accuracy here, slower inference, more overfit surface.",
      "Leaf chips show the truth table: bit pattern → class probability.",
    ],
    math: [
      "Level l split: (feature_l, threshold_l) shared by all 2^l nodes at that level",
      "Leaf index = Σ_l bit_l · 2^(d−1−l), bit_l = 1[x_{feature_l} ≥ threshold_l]",
      "Distinct splits = d (vs up to 2^d − 1 regular); leaves = 2^d",
      "Split choice per level minimizes total weighted impurity over all current cells",
    ],
    code: `# CatBoost uses oblivious trees by default (depth 6 => 64 leaves)
from catboost import CatBoostClassifier

model = CatBoostClassifier(iterations=800, depth=6, learning_rate=0.05)
model.fit(X_train, y_train)
# inference: 6 comparisons -> bit index -> leaf value lookup`,
    example: "Real-time ad ranking / fraud scoring where latency budgets are microseconds: oblivious-tree ensembles evaluate as a few vectorized comparisons plus table lookups, and CatBoost models export to fast native code. The regularization also helps on small, noisy tabular datasets.",
    mistakes: [
      "Thinking oblivious = weaker: with boosting over many oblivious trees, capacity is ample; the constraint mainly removes variance.",
      "Depth 10+ 'for capacity': leaves double per level (2^10 = 1024) and most become empty/noisy. CatBoost defaults depth 6.",
      "Expecting axis-aligned truth tables to fit diagonal boundaries efficiently: like all trees, many splits approximate a diagonal; oblivious just does it with shared cuts.",
      "Confusing with decision lists/stumps: an oblivious tree is a full depth-d table, not a sequence of rules.",
    ],
    interview: [
      { q: "Why are oblivious trees fast at inference?", a: "Evaluate d shared conditions, form a bit index, look up the leaf — branch-light, vectorizable, cache-friendly. No per-node feature/threshold fetching along a path." },
      { q: "Which library uses oblivious trees and why?", a: "CatBoost: the level-shared split constraint regularizes strongly (good on noisy categorical tabular data) and enables very fast prediction." },
    ],
    quiz: { q: "An oblivious tree of depth 6 has how many distinct splits and leaves?", options: ["63 splits, 64 leaves", "6 splits, 64 leaves", "6 splits, 12 leaves", "64 splits, 6 leaves"], answer: 1, why: "One split per level = 6; leaves = 2^6 = 64, indexed by the 6 outcome bits." },
  },
  "ml-dart-dropout-additive-regression-trees": {
    id: "ml-dart-dropout-additive-regression-trees",
    aliases: [],
    tagline: "Dropout for boosting: randomly drop existing trees each round so no early tree monopolizes the ensemble.",
    intuition: [
      "Standard gradient boosting has a specialization problem: the first trees fit most of the signal, later trees only tweak residuals, and the ensemble's output depends heavily on a few early trees — which may have fit noise. Shrinkage (learning rate) helps but contributions still decay geometrically by round.",
      "DART (Rashmi & Gilad-Bachrach, 2015) applies dropout to trees: each round, randomly drop a fraction of existing trees, fit the new tree to the residuals of the remaining ensemble, then rescale so total magnitude is preserved — dropped trees are multiplied by k/(k+1) and the new tree by 1/(k+1), where k trees were dropped. Because any tree might be absent, every tree must carry real signal; contributions spread evenly across the ensemble.",
      "In the viz, a modest drop rate (0.1) spreads tree weights, shrinks the first tree's share, and beats standard GBM on this noisy sine data (test MSE 0.140 vs 0.151); too much dropout (0.5) underfits.",
    ],
    dryRun: [
      "120 train points, y = sin(2x) + 0.3x + noise; depth-2 trees, learning rate 0.5, 50 rounds.",
      "Standard GBM: test MSE 0.151 at 50 rounds; first-tree weight share 2.0%.",
      "DART drop rate 0.1 (default): avg 2.2 trees dropped per round, test MSE 0.140 — beats GBM here; first-tree share falls to 1.7%.",
      "Rescaling k/(k+1) vs 1/(k+1) keeps the ensemble calibrated while redistributing weight toward newer trees.",
      "Drop rate 0.5: avg 12.5 dropped/round, test MSE worsens to 0.227 — too much dropout underfits at 50 rounds. Drop rate 0 recovers plain GBM exactly. At 80 rounds DART (0.1) still leads 0.143 vs 0.152.",
    ],
    math: [
      "Round t: drop set D (each tree w.p. p), fit tree h_t to residuals of ensemble without D",
      "Update: w_i ← w_i · k/(k+1) for i in D; w_t = η/(k+1), where k = |D|",
      "Prediction: F(x) = F_0 + Σ_t w_t h_t(x) — all trees present at inference",
      "Effect: contribution distribution flattens; no tree is indispensable",
    ],
    code: `import xgboost as xgb

model = xgb.XGBRegressor(
    n_estimators=500, learning_rate=0.1, max_depth=4,
    booster="dart",        # dropout additive regression trees
    rate_drop=0.1,         # fraction of trees dropped per round
    skip_drop=0.5,         # probability of skipping dropout in a round
)
model.fit(X_train, y_train)`,
    example: "Noisy tabular regression where plain XGBoost overfits after a few hundred rounds: DART's flatter tree contributions often give a better test score and a wider, safer range of n_estimators. Trade-off: DART training is slower (predictions recomputed with dropped sets) and prediction uses all trees.",
    mistakes: [
      "Confusing DART dropout with neural dropout at inference: all trees are used for prediction; dropping happens only during training rounds.",
      "Drop rate too high (0.5+) with few rounds: ensemble underfits because each new tree is scaled by 1/(k+1) with large k.",
      "Expecting DART to always beat GBM: gains appear on noisy/overfit-prone data; on clean data plain GBM with tuned shrinkage is fine and faster.",
      "Forgetting skip_drop / normalize_type options in XGBoost affect the rescaling behaviour.",
    ],
    interview: [
      { q: "What problem does DART solve in boosting?", a: "Over-specialization: early trees dominate and later trees barely matter, so the ensemble overfits through its first trees. Dropping trees during training forces distributed contributions." },
      { q: "How does DART rescale after dropping k trees?", a: "Dropped trees' weights multiply by k/(k+1), the new tree gets weight 1/(k+1) (times learning rate), preserving ensemble magnitude while shifting weight to the new tree." },
    ],
    quiz: { q: "In DART, at inference time…", options: ["A random subset of trees is used", "All trees are used; dropout is training-only", "Only the last tree is used", "Trees are averaged with equal weights"], answer: 1, why: "Like neural dropout, dropping regularizes training; prediction uses the full ensemble with learned weights." },
  },
  "ai-expert-choice-routing": {
    id: "ai-expert-choice-routing",
    aliases: [],
    tagline: "Flip the routing: experts pick their top tokens, load balance becomes perfect by construction.",
    intuition: [
      "Standard MoE routing is token-choice: each token picks its top-k experts. Popular experts overflow their capacity and tokens get dropped; unpopular experts idle. Load balancing losses and capacity factors are patches on this mismatch.",
      "Expert-choice routing (Zhou et al., 2022) inverts the assignment: each expert selects its top-c tokens from the batch, where c = (tokens × k) / experts. Every expert processes exactly c tokens — perfect balance, zero overflow, no auxiliary loss needed, and hardware utilization is uniform. The paper reports better quality than token-choice at the same compute, partly because important tokens get picked by more experts (variable compute per token, allocated by need).",
      "The cost is symmetric: some tokens are picked by many experts, some by none — unpicked tokens pass through the residual connection unprocessed by that MoE layer. In the viz, expert-choice bars are perfectly level while zero-expert tokens appear; token-choice shows overflow drops instead. Expert-choice also needs the whole batch's scores, which complicates autoregressive decoding (a token cannot wait for future tokens), so it is mainly a training/encoder technique.",
    ],
    dryRun: [
      "64 tokens, 8 experts, k=2 → capacity per expert = 64×2/8 = 16 tokens.",
      "Expert-choice: each expert takes its top-16 tokens; utilization is exactly 16/16/…/16, max/min load = 1.00×, dropped assignments = 0.",
      "But token coverage varies: 21 tokens chosen by >2 experts, 5 tokens (8%) by none.",
      "Token-choice top-2 with the same capacity: 22 dropped assignments, utilization 10-16 per expert, max/min load 1.60×.",
      "Raise popularity skew: token-choice drops climb; expert-choice balance stays perfect but zero-expert tokens increase.",
    ],
    math: [
      "Expert-choice: expert e selects top-c tokens by router score, c = N·k/E",
      "Total assignments = E·c = N·k (same compute as token-choice top-k)",
      "Per-token expert count is variable: 0, 1, 2, … (mean k)",
      "Load balance exact: every expert processes exactly c tokens",
    ],
    code: `# Expert-choice routing (sketch)
scores = router(x)                      # (tokens, experts)
c = tokens * k // experts               # capacity per expert
top_scores, top_tokens = scores.T.topk(c, dim=1)   # each expert picks tokens
for e in range(experts):
    out[top_tokens[e]] += expert[e](x[top_tokens[e]]) * gate(top_scores[e])`,
    example: "Training large MoE encoders / vision models where the full batch is available: expert-choice gives perfect device balance without auxiliary losses and allocates more compute to informative tokens. For autoregressive LLM decoding, token-choice remains standard because routing must be causal per token.",
    mistakes: [
      "Assuming every token gets processed: zero-expert tokens skip the MoE layer via residual — acceptable in aggregate, surprising per token.",
      "Using expert-choice naively in autoregressive generation: an expert's top-c selection needs future tokens' scores, breaking causality (variants buffer tokens).",
      "Forgetting gate weights: selected tokens are still weighted by router scores, not just included/excluded.",
      "Thinking balance = quality automatically: balance is guaranteed, but token coverage variance is the new trade-off to monitor.",
    ],
    interview: [
      { q: "Expert-choice vs token-choice routing?", a: "Token-choice: tokens pick top-k experts (overflow drops, imbalance, needs aux loss). Expert-choice: experts pick top-c tokens (perfect balance, variable experts per token, some tokens unpicked)." },
      { q: "Why is expert-choice hard in LLM decoding?", a: "Selection is over the whole sequence/batch; autoregressive generation produces tokens one at a time and cannot compare against future tokens' scores." },
    ],
    quiz: { q: "With 128 tokens, 8 experts, k=2, expert-choice capacity per expert is…", options: ["16", "32", "64", "128"], answer: 1, why: "c = N·k/E = 128×2/8 = 32 tokens per expert; total assignments 256 = N·k." },
  },
  "ai-moe-load-balancing-auxiliary-loss": {
    id: "ai-moe-load-balancing-auxiliary-loss",
    aliases: [],
    tagline: "Without a balancing penalty the router collapses onto one expert. The auxiliary loss is the gentle force that keeps all experts alive.",
    intuition: [
      "MoE training has a degenerate attractor: whichever expert is slightly better early gets routed more tokens, trains on more data, improves faster, and gets routed even more — rich-get-richer collapse. Soon one expert does everything, the rest are dead weight, and you have paid MoE prices for a dense model.",
      "The fix from GShard/Switch is an auxiliary load-balancing loss: L_aux = E · Σ_e f_e · P_e, where f_e is the fraction of tokens dispatched to expert e and P_e is the mean router probability for e. It is minimized (value 1) at perfectly uniform routing and grows with imbalance. Added to the task loss with a small coefficient α (Switch used 0.01), it nudges the router toward balance without overriding token preferences.",
      "In the viz, the router bias is trained by actual gradient descent on quality minus α·balance: α=0 collapses onto the best expert (entropy → 0, aux loss → E); large α forces uniform routing onto weak experts and quality falls to the mean. The sweet spot is the smallest α that prevents collapse. DeepSeek-V3 later replaced much of this with loss-free bias adjustment, but aux loss remains the classic mechanism.",
    ],
    dryRun: [
      "8 experts with quality 1.00 down to 0.48; router starts unbiased, 120 training steps.",
      "α = 0: expert 1 takes 87.1% of tokens, entropy collapses 2.08 → 0.61, aux loss 6.10, quality 0.974 — collapse in action.",
      "α = 0.10 (default): max share 27.0%, aux loss 1.43, entropy 1.87, quality 0.846 — all experts train, modest quality cost.",
      "α = 0.5: near-uniform (max share 15.8%), aux loss 1.03, entropy 2.06, but quality falls to 0.767 — balance bought at full price.",
      "Steps slider shows collapse is a training dynamic, not an initialization problem.",
    ],
    math: [
      "L_aux = E · Σ_e f_e · P_e,  f_e = fraction of tokens → expert e, P_e = mean router prob",
      "Uniform routing: f_e = P_e = 1/E → L_aux = 1 (minimum); collapse: L_aux → E",
      "Total loss = task loss + α · L_aux, α ≈ 0.001-0.01 in practice",
      "f_e is non-differentiable (hard dispatch); gradient flows through P_e",
    ],
    code: `# Switch-style auxiliary load balancing loss
probs = softmax(router_logits, dim=-1)          # (tokens, experts)
expert_idx = probs.argmax(dim=-1)               # top-1 dispatch
f = one_hot(expert_idx, E).float().mean(0)      # fraction per expert
P = probs.mean(0)                               # mean router probability
aux_loss = E * (f * P).sum()
loss = task_loss + 0.01 * aux_loss`,
    example: "Training Mixtral/DeepSeek-style MoEs: without balancing, expert utilization histograms show a few hot experts and many dead ones, wasting most parameters. A small aux coefficient keeps utilization spread so all experts specialize — monitored via per-expert token counts during training.",
    mistakes: [
      "α too large: router optimizes balance instead of routing quality; tokens go to wrong experts and task loss rises.",
      "α = 0 'to let it specialize': collapse, not specialization — dead experts never recover because they get no gradient.",
      "Applying aux loss per token instead of per batch/sequence: balance is a population statistic; per-token it just flattens every distribution.",
      "Ignoring sequence-level balance (DeepSeek's refinement): batch-balanced can still mean each sequence uses one expert, hurting per-sequence quality.",
    ],
    interview: [
      { q: "Why do MoE routers collapse without an auxiliary loss?", a: "Positive feedback: better expert → more tokens → more training → even better. The aux loss penalizes uneven token fractions, breaking the loop." },
      { q: "What are f_e and P_e in the Switch aux loss, and why both?", a: "f_e = hard fraction dispatched (non-differentiable), P_e = mean soft router probability (differentiable). Their product gives a differentiable penalty minimized at uniform routing." },
    ],
    quiz: { q: "Aux loss L = E·Σ f_e·P_e at perfect balance equals…", options: ["0", "1", "E", "1/E"], answer: 1, why: "f_e=P_e=1/E for all e: E · E · (1/E²) = 1. Collapse pushes it toward E." },
  },
  "ai-shared-fine-grained-experts-deepseekmoe": {
    id: "ai-shared-fine-grained-experts-deepseekmoe",
    aliases: [],
    tagline: "Split experts finer for combinatorial specialization, and isolate one shared expert for common knowledge — DeepSeekMoE's two moves.",
    intuition: [
      "Classic MoE experts are coarse: 8 big experts, top-2 routing gives only C(8,2)=28 possible expert combinations, and every expert must redundantly learn common knowledge (grammar, basic facts) because any token might land there. Specialization is limited and parameters are wasted on duplication.",
      "DeepSeekMoE (2024) fixes both at constant parameter/compute budget. Fine-grained segmentation: split each expert into m smaller experts and activate proportionally more (e.g. 64 small experts, top-6): combinations explode combinatorially — C(64,6) ≈ 75 million — so tokens find much more specialized mixtures. Shared expert isolation: dedicate 1-2 always-active experts to common knowledge, freeing routed experts to specialize purely.",
      "In the viz, split ×4 with top-6 already gives C(32,6)=906,192 combinations vs 28 coarse, at identical active parameters (shared 1 + 6/4 = 2.5 units). This recipe — many fine experts, a shared expert, top-k routing — is what DeepSeek-V2/V3 scaled to 256 routed experts.",
    ],
    dryRun: [
      "Base: 8 coarse experts, 1 shared, split ×4 → 32 routed experts of size 1/4, top-6 activated.",
      "Total params = 1 + 8 = 9 units; active per token = 1 + 6×(1/4) = 2.5 units — same as coarse top-2 + shared.",
      "Combinations: C(32,6) = 906,192 vs coarse C(8,2) = 28. Specialization space grows ~32,000×.",
      "Split ×8, top-16: 64 experts, C(64,16) astronomically larger; active params unchanged if k scales with m.",
      "Shared experts 0: common knowledge must be duplicated across routed experts — the redundancy DeepSeekMoE removes.",
    ],
    math: [
      "Fine-grained: E experts → mE experts of size 1/m; activate mk instead of k (same FLOPs)",
      "Combinations: C(mE, mk) ≫ C(E, k) — combinatorial specialization",
      "Shared expert: always active, y = shared(x) + Σ_{e in top-k} g_e · expert_e(x)",
      "Total params and active params unchanged vs coarse MoE at same budget",
    ],
    code: `# DeepSeekMoE-style layer (sketch)
shared_out = shared_expert(x)                       # always on
scores = router(x)                                  # (tokens, 64) fine experts
top_gates, top_idx = scores.topk(6, dim=-1)         # activate 6 of 64
routed_out = sum(g * experts[i](x) for g, i in zip(top_gates, top_idx))
y = shared_out + routed_out`,
    example: "DeepSeek-V3: 256 routed experts + 1 shared, top-8 routing, 671B total parameters but only 37B active per token. Fine-grained + shared isolation is a core reason it matched much larger dense models at a fraction of training cost.",
    mistakes: [
      "Splitting experts without scaling top-k: active compute drops and quality falls; the trick is m× experts with m× activations at 1/m size.",
      "No shared expert: every routed expert re-learns common knowledge, wasting the specialization budget.",
      "Too many shared experts: they become a dense model in disguise; 1-2 is the sweet spot.",
      "Ignoring communication cost: more, smaller experts across devices means more all-to-all traffic; DeepSeek pairs this with expert parallelism limits.",
    ],
    interview: [
      { q: "What are DeepSeekMoE's two innovations?", a: "Fine-grained expert segmentation (more, smaller experts, proportionally more activated — combinatorially more mixtures) and shared expert isolation (always-on expert for common knowledge so routed experts specialize)." },
      { q: "Why do fine-grained experts help at constant compute?", a: "Same active parameters, but C(mE, mk) ≫ C(E, k) possible expert combinations, so each token gets a more specialized mixture; smaller experts also specialize on narrower patterns." },
    ],
    quiz: { q: "Splitting 8 experts into 32 (×4) and activating top-8 instead of top-2 keeps active params…", options: ["4× larger", "The same (8 × 1/4 = 2 units)", "Half", "Zero"], answer: 1, why: "Each fine expert is 1/4 size; 8 activated × 1/4 = 2 coarse units, identical compute with far more combinations." },
  },
  "ai-switch-transformer-capacity-factor": {
    id: "ai-switch-transformer-capacity-factor",
    aliases: [],
    tagline: "Top-1 routing plus a fixed expert buffer: capacity factor decides how many overflow tokens get dropped.",
    intuition: [
      "Switch Transformer (Google, 2021) asked: what if MoE routing is top-1 — each token to exactly one expert? Simpler routing, less communication, and it scaled to 1.6 trillion parameters. The catch is capacity: each expert gets a fixed-size buffer, capacity = capacity_factor × (total tokens / experts). Tokens routed beyond capacity are dropped — they skip the expert layer entirely via the residual connection.",
      "Capacity factor is the trade-off dial. CF = 1.0 means buffers exactly fit perfectly-balanced routing: minimal compute/memory, but any imbalance drops tokens. CF = 1.25 (Switch's training default) adds 25% headroom; eval often uses higher CF to avoid drops. Higher CF wastes compute on padding/idle slots — the viz's idle capacity readout.",
      "Dropped tokens are not catastrophic individually (residual stream carries them), but systematic dropping of tokens that prefer popular experts biases learning — which is why Switch pairs capacity with the auxiliary load-balancing loss. In the viz, raise skew at CF=1.0 and watch drops; raise CF and watch idle slots grow instead.",
    ],
    dryRun: [
      "128 tokens, 8 experts → balanced load 16/expert. CF 1.25 → capacity 20/expert.",
      "Default skew 0.4: experts 1-3 fill their 20-token buffers, 18 tokens (14.1%) overflow and drop, 50 capacity slots sit idle on unpopular experts.",
      "CF 1.0 (capacity 16) at skew 0.5: drops jump to 40 tokens (31.3%). CF 2.5 (capacity 40): zero drops but 192 idle slots — padding waste.",
      "Raise skew toward 0.9+: popular experts attract far more than capacity and drops climb steeply at any fixed CF — capacity problems are imbalance problems.",
      "Skew 0: routing near-uniform, CF 1.0 suffices — capacity problems are imbalance problems.",
    ],
    math: [
      "Capacity per expert = ceil(capacity_factor × tokens / experts)",
      "Top-1 routing: token → argmax expert; if buffer full, token dropped (residual bypass)",
      "CF = 1.0 minimal compute; 1.25 typical training; higher at eval",
      "Dropped fraction ↑ with routing imbalance; idle slots ↑ with CF",
    ],
    code: `# Switch capacity (sketch)
capacity = ceil(capacity_factor * tokens / experts)
for e in range(experts):
    idx = (expert_idx == e).nonzero()[:capacity]   # overflow dropped
    out[idx] += experts[e](x[idx]) * gate[idx]
# dropped tokens keep only their residual-stream value`,
    example: "Switch-XXL / GShard-style training on TPUs: fixed expert buffers make all-to-all communication shapes static and compilable, which is essential for XLA/TPU efficiency. Capacity factor is chosen to balance drop rate against wasted padding compute.",
    mistakes: [
      "CF = 1.0 with an unbalanced router: double-digit drop rates silently degrade quality, especially early in training.",
      "Treating dropped tokens as deleted: they bypass via residual, so the model still functions — but they get no expert processing that layer.",
      "Huge CF 'to be safe': padding waste and memory grow linearly; you pay dense-model costs for MoE quality.",
      "Forgetting eval-time CF: train/eval mismatch in drop behaviour; Switch raises CF at evaluation.",
    ],
    interview: [
      { q: "What did Switch Transformer simplify vs GShard/Mixtral top-2?", a: "Top-1 routing: one expert per token. Less communication/compute, simpler balancing, scaled to 1.6T params; capacity factor + aux loss manage overflow." },
      { q: "Capacity factor trade-off?", a: "Low CF: efficient but drops overflow tokens under imbalance. High CF: few drops but idle padded capacity wastes compute/memory. 1.25 train / higher eval is typical." },
    ],
    quiz: { q: "256 tokens, 16 experts, capacity factor 1.25 → capacity per expert?", options: ["16", "20", "25", "32"], answer: 1, why: "Balanced load = 256/16 = 16; ×1.25 = 20 slots per expert." },
  },
  "ai-router-z-loss-routing-stability": {
    id: "ai-router-z-loss-routing-stability",
    aliases: [],
    tagline: "Penalize the router's logsumexp so logits stay small, softmax stays healthy, and MoE training stops spiking.",
    intuition: [
      "MoE routers have a quiet failure mode: router logits grow large during training. Softmax saturates (one expert at probability ~1), gradients through the router vanish, and in bf16 arithmetic small logit differences round away — routing becomes arbitrary noise. ST-MoE (Zoph et al., 2022) linked this to training instability and loss spikes, and proposed the router z-loss: coeff · (log Σ_e exp(z_e))², penalizing the logsumexp of router logits directly.",
      "Logsumexp is a smooth maximum: penalizing its square pulls all logits toward small magnitudes without forcing any particular routing distribution — unlike the load-balancing loss, which shapes fractions. The two losses are complementary: aux loss balances experts, z-loss conditions the logits. ST-MoE used coeff ≈ 0.001 and reported improved stability and quality, enabling 32B sparse models to train reliably.",
      "In the viz, 32 tokens start with large-scale logits (scale 6) and train under a task gradient plus z-loss: coefficient 0 leaves mean |logit| and logsumexp large with saturated max-probability; raising the coefficient shrinks logits and logsumexp while routing entropy recovers — decisive but well-conditioned routing.",
    ],
    dryRun: [
      "32 tokens, 8 experts, initial logit scale 6 → logsumexp large, max router prob near saturation, entropy low.",
      "60 steps, coeff 0: logsumexp grows 10.51 → 10.71, entropy falls 0.43 → 0.29, max router prob saturates 0.83 → 0.92.",
      "Coeff 0.02 (default): LSE falls 10.51 → 8.38, mean |logit| 5.26 → 4.84, entropy recovers 0.43 → 0.66, max prob 0.83 → 0.76.",
      "Coeff 0.05: LSE → 6.53, entropy → 0.98, max prob → 0.60 — strong conditioning, approaching over-regularized routing.",
      "Initial scale 1: logits already healthy; z-loss has little to fix. The loss matters when scale grows.",
    ],
    math: [
      "L_z = coeff · (log Σ_e exp(z_e))² per token, averaged over tokens",
      "Gradient: ∂L_z/∂z_e = coeff · 2 · LSE(z) · softmax(z)_e",
      "ST-MoE coeff ≈ 0.001; complements (not replaces) load-balancing aux loss",
      "Effect: bounded logit magnitude → unsaturated softmax, stable bf16 routing",
    ],
    code: `# Router z-loss (ST-MoE)
logits = router(x)                                # (tokens, experts)
z_loss = 0.001 * torch.logsumexp(logits, dim=-1).pow(2).mean()
loss = task_loss + aux_balance_loss + z_loss`,
    example: "Training large sparse models (ST-MoE 32B, later Switch/Mixtral-style runs): z-loss reduced loss spikes and let routers train in bf16 without logit blow-up — a small loss term that buys training stability at scale.",
    mistakes: [
      "Confusing z-loss with load-balancing loss: z-loss bounds logit magnitude; aux loss balances expert fractions. Different jobs, often both used.",
      "Coefficient too large: logits crushed toward zero, routing becomes uniform and experts cannot specialize.",
      "Applying z-loss to the main LM logits instead of router logits: it is specifically a router-conditioning term.",
      "Expecting z-loss to fix collapse: balanced fractions still need aux loss or bias adjustment; z-loss only keeps logits numerically healthy.",
    ],
    interview: [
      { q: "Why do large router logits hurt MoE training?", a: "Softmax saturation kills router gradients, and bf16 rounding erases small differences between large logits, making routing noisy and training unstable (loss spikes)." },
      { q: "What does router z-loss penalize and with what coefficient?", a: "coeff · (logsumexp of router logits)², coeff ≈ 0.001 (ST-MoE). It bounds logit magnitude without dictating the routing distribution." },
    ],
    quiz: { q: "Router z-loss gradient for expert e is proportional to…", options: ["1/E", "2 · LSE(z) · softmax(z)_e", "The token's task loss", "f_e (dispatch fraction)"], answer: 1, why: "d/dz_e [coeff·LSE²] = coeff·2·LSE·p_e — largest for the currently-favoured expert, pulling the whole logit vector down." },
  },
};
