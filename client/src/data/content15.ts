// Batch 15 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT15: Record<string, ConceptContent> = {
  "ml-bootstrap-resampling": {
    id: "ml-bootstrap-resampling",
    aliases: [],
    tagline: "No formula for your statistic's uncertainty? Resample your own data with replacement, thousands of times, and measure the spread.",
    intuition: [
      "The bootstrap answers 'how much would my estimate wobble if I collected a new sample?' without new data or distributional assumptions. Treat your sample as a stand-in population: draw n points from it with replacement (so some repeat, some are left out), compute your statistic, repeat B times. The spread of those B statistics estimates the sampling distribution of the estimator.",
      "In the viz, 20 delivery times have sample mean 33.9 min. Bootstrap means cluster around it with standard error ≈ 1.44 — matching the textbook s/√n = 1.43 — and the middle 95% (2.5th–97.5th percentiles) give a confidence interval of roughly [31.1, 36.8]. The same recipe works for medians, ratios, AUC differences, or any statistic with no closed-form SE.",
      "Bagging is the bootstrap applied to models: train one model per bootstrap sample and average. Each resample contains only ~63.2% unique points (1 − 1/e), so the ~36.8% left out of each sample form a free out-of-bag validation set — Random Forest's OOB score comes from exactly this.",
    ],
    dryRun: [
      "Sample (n=5): [10, 12, 14, 16, 18], mean = 14.",
      "Bootstrap resample 1 (draw 5 with replacement): [12, 12, 18, 10, 14] → mean 13.2. Note 12 appears twice, 16 never.",
      "Resample 2: [18, 16, 16, 14, 18] → mean 16.4. Resample 3: [10, 14, 12, 12, 16] → mean 12.8.",
      "After B=2000 resamples, sort the means: 2.5th percentile ≈ 11.9, 97.5th ≈ 16.1 → 95% CI for the population mean ≈ [11.9, 16.1].",
      "Bootstrap SE = standard deviation of the 2000 means ≈ 1.24, close to theory s/√n = 3.16/√5 ≈ 1.41 (small n makes the bootstrap slightly optimistic).",
    ],
    math: [
      "Resample: draw n points with replacement from the sample, B times (B ≥ 1000 for CIs)",
      "Percentile CI: [θ*₍₂.₅%₎, θ*₍₉₇.₅%₎] from sorted bootstrap statistics θ*",
      "P(point in a given resample) = 1 − (1 − 1/n)ⁿ → 1 − 1/e ≈ 63.2%",
      "Bootstrap SE = std of θ* across resamples",
    ],
    code: `import numpy as np
rng = np.random.default_rng(0)
data = np.array([24,31,28,42,35,29,38,26,33,47,
                 30,36,27,39,34,25,44,32,37,41], dtype=float)
B = 2000
means = [rng.choice(data, size=len(data), replace=True).mean()
         for _ in range(B)]
lo, hi = np.percentile(means, [2.5, 97.5])
print(data.mean(), lo, hi)   # estimate + 95% CI, no formula needed`,
    example: "A/B test with a weird metric — say, revenue per user where 1% of users spend 100× the rest. No t-test assumptions hold, but bootstrapping the difference in means between groups gives a valid CI and p-value from the resamples alone.",
    mistakes: [
      "Resampling without replacement — that's subsampling; the bootstrap's with-replacement duplicates are what mimic sampling variability.",
      "Bootstrapping dependent data naively (time series, clustered users): resample blocks/clusters instead, or the SE will be far too small.",
      "Using B=100 for a 95% CI: the 2.5th percentile of 100 values is basically the 2nd smallest — noisy. Use B ≥ 1000, more for tail quantities.",
      "Trusting the bootstrap for extremes (sample maximum): resamples can never exceed the observed max, so it fails there.",
    ],
    interview: [
      { q: "Bootstrap vs cross-validation?", a: "Different jobs: CV estimates out-of-sample prediction error by holding out folds; bootstrap estimates the sampling distribution/SE/CI of a statistic by resampling with replacement. Bagging blurs them — OOB error is a by-product." },
      { q: "Why 63.2% unique points per bootstrap sample?", a: "A given point is missed by one draw with probability 1 − 1/n, missed by all n draws with (1 − 1/n)ⁿ → e⁻¹ ≈ 36.8%. So ~63.2% appear at least once." },
    ],
    quiz: { q: "A bootstrap 95% CI for a mean is [31.1, 36.8]. Best interpretation?", options: ["95% of data points lie in [31.1, 36.8]", "The procedure captures the true mean in ~95% of repeated samples", "The mean is exactly 33.9 with 95% probability", "Future observations fall in this range 95% of the time"], answer: 1, why: "A CI is about the estimator's sampling distribution, not the data spread or future points. The percentile bootstrap approximates that distribution by resampling." },
  },
  "ml-permutation-importance-pdp-ice": {
    id: "ml-permutation-importance-pdp-ice",
    aliases: [],
    tagline: "Shuffle a column, watch the score drop: what breaks is what the model was using. PDP/ICE then show how it uses it.",
    intuition: [
      "Permutation importance is model-agnostic: score the trained model on validation data, then shuffle one feature column (breaking its relationship with the target) and score again. The drop is that feature's importance to this model. Repeat shuffles and average, because one shuffle is noisy.",
      "In the viz the salary model uses Experience and Education (with an interaction), so shuffling them costs ΔR² ≈ 1.70 (R² crashes below zero) and ≈ 0.39. The noise column and a near-copy of Experience cost ~0 — the model never reads them. That last case is the trap: with correlated features, importance gets split or hidden, because the model can lean on the twin. Permutation importance measures model reliance, not causal importance in the world.",
      "Partial dependence (PDP) shows the shape of the effect: sweep one feature over a grid, set every row to that value, average predictions. ICE (individual conditional expectation) draws that curve per row instead of averaging — fanning ICE lines reveal interactions the PDP average hides, exactly what Experience shows here since its slope grows with education.",
    ],
    dryRun: [
      "Baseline: model R² ≈ 0.97 on validation data (low noise by construction).",
      "Shuffle Experience → R² crashes to ≈ −0.73, worse than predicting the mean. Importance = 0.97 − (−0.73) ≈ 1.70.",
      "Shuffle Education → R² ≈ 0.58. Importance ≈ 0.39. Shuffle noise → R² ≈ 0.97. Importance ≈ 0.00.",
      "PDP for Experience: forcing everyone to 0 yrs predicts ≈ ₹32k average; forcing 20 yrs predicts ≈ ₹108k — the average effect curve.",
      "ICE: for a low-education row the curve rises gently; for high-education, steeply. Non-parallel ICE = interaction present.",
    ],
    math: [
      "Importanceⱼ = score(model, X, y) − score(model, X with column j shuffled, y)",
      "PDPⱼ(z) = (1/n) Σᵢ f(z, xᵢ,₋ⱼ)  — average prediction with feature j forced to z",
      "ICEᵢ(z) = f(z, xᵢ,₋ⱼ)  — same, per row i, no averaging",
      "Average over ≥10 shuffles; report spread, not just the mean drop",
    ],
    code: `from sklearn.inspection import permutation_importance, PartialDependenceDisplay

result = permutation_importance(model, X_val, y_val,
                                n_repeats=10, random_state=0)
for name, imp in sorted(zip(X_val.columns, result.importances_mean),
                        key=lambda t: -t[1]):
    print(name, round(imp, 3))

PartialDependenceDisplay.from_estimator(model, X_val, ["experience"])`,
    example: "A churn model flags 'days since last login' as top permutation importance but PDP shows risk only jumps after 30 days — so the retention team triggers win-back offers at day 30, not day 7. Importance ranks, PDP shapes the action.",
    mistakes: [
      "Computing permutation importance on training data: an overfit model memorized it, so importances reflect memorization. Use held-out data.",
      "Reading correlated-feature importance at face value: shuffling one of two correlated features barely hurts (the twin covers), so both look unimportant. Group or drop-column importance fixes this.",
      "Trusting PDP in regions with no data: forcing Experience=20 on rows that never occur creates unrealistic combos (extrapolation). ICE + data density checks help.",
      "One shuffle only — importance estimates have variance; use n_repeats and look at the spread.",
    ],
    interview: [
      { q: "Permutation importance vs SHAP?", a: "Permutation importance is global, one number per feature, measuring score drop. SHAP gives per-prediction additive attributions that sum to the prediction. SHAP explains individual decisions; permutation ranks features for the model as a whole. Both struggle with correlated features." },
      { q: "Why can permutation importance be negative?", a: "If the feature is pure noise (or the model overfit to it), shuffling can slightly improve held-out score by chance. Small negative ≈ zero importance." },
    ],
    quiz: { q: "Two features are near-perfect copies; model uses only one. Permutation importance will show…", options: ["Both high", "Used one high, copy ~0", "Both ~0", "Copy higher"], answer: 1, why: "Importance measures this model's reliance. The unused copy shuffles for free; the used one carries the full drop. Retrain without the used one and the copy would take over — reliance ≠ unique information." },
  },
  "ml-statistical-power-sample-size": {
    id: "ml-statistical-power-sample-size",
    aliases: [],
    tagline: "Power is the probability your experiment detects a real effect — design for it before collecting data, not after a null result.",
    intuition: [
      "Every hypothesis test balances two errors. Type I (α): false alarm — declaring an effect that isn't there, conventionally capped at 5%. Type II (β): the miss — a real effect slips through undetected. Power = 1 − β is the chance of catching a real effect of a given size, and 80% is the standard design target.",
      "Power grows with effect size d (difference in standard-deviation units), sample size n, and α. In the viz, the classic textbook case d = 0.5 (medium effect), α = 0.05 needs n ≈ 64 per group for 80% power. Drop d to 0.2 (small) and you need ~394 per group — required n scales as 1/d², which is why detecting small A/B-test lifts needs enormous traffic.",
      "An underpowered study that finds 'no significant difference' has proven almost nothing: with 30% power, a real effect is missed 70% of the time. Power analysis happens before the experiment: pick the smallest effect worth detecting, then compute n. Computing 'observed power' after a null result is circular and meaningless.",
    ],
    dryRun: [
      "Two-sample test, d = 0.5, α = 0.05 (z = 1.96), target power 80% (z = 0.84).",
      "n per group = 2 × ((1.96 + 0.84) / 0.5)² = 2 × (5.6)² = 2 × 31.4 ≈ 63 → 64 per group.",
      "Check n = 20/group instead: power = Φ(0.5×√10 − 1.96) = Φ(−0.38) ≈ 35%. A real medium effect is missed 65% of the time.",
      "Halve the effect to d = 0.25: n = 2 × (2.8/0.25)² ≈ 251 per group — 4× the sample for half the effect (1/d²).",
      "Tighten α to 0.01 (z = 2.58): n = 2 × ((2.58+0.84)/0.5)² ≈ 94 per group. Fewer false alarms cost more data.",
    ],
    math: [
      "Power = 1 − β = P(reject H₀ | real effect of size d)",
      "n per group ≈ 2 · ((z₁₋α/2 + z₁₋β) / d)²  (two-sample, normal approx)",
      "d = (μ₁ − μ₂) / σ  (Cohen's d: effect in SD units)",
      "Power at given n: Φ(d·√(n/2) − z₁₋α/2)",
    ],
    code: `from statsmodels.stats.power import TTestIndPower

analysis = TTestIndPower()
n = analysis.solve_power(effect_size=0.5, alpha=0.05, power=0.8)
print(n)   # ~63.8 -> 64 per group

power = analysis.power(effect_size=0.5, nobs1=20, alpha=0.05)
print(power)  # ~0.34: badly underpowered`,
    example: "An e-commerce A/B test wants to detect a conversion lift from 10.0% to 10.5% — a tiny effect. Power analysis says ~57,000 users per arm for 80% power. Running it on 5,000 users and declaring 'no difference' would be a coin flip dressed as a conclusion.",
    mistakes: [
      "Running the experiment first and checking power after a null result ('observed power') — it's a deterministic transform of the p-value and adds no information.",
      "Powering for an unrealistically large effect to justify a small sample, then missing the real, smaller effect.",
      "Forgetting that α, power, effect size and n are one equation: fix any three, the fourth is determined. You can't demand all four be favorable.",
      "Peeking at results daily and stopping when p < 0.05 — inflates Type I error far above α unless sequential methods are used.",
    ],
    interview: [
      { q: "Your A/B test shows p = 0.20. Can you conclude the change has no effect?", a: "No — absence of evidence isn't evidence of absence. Check the CI / minimum detectable effect: if the study was powered only for huge effects, a meaningful lift is still compatible with the data." },
      { q: "How do you reduce required sample size without more users?", a: "Reduce variance: CUPED / covariate adjustment, paired designs, better metrics (ratio estimators), or accept larger α/power tradeoffs. Variance reduction is the practical lever in industry A/B testing." },
    ],
    quiz: { q: "Effect size halves from d=0.4 to d=0.2, same α and power. Required n roughly…", options: ["Doubles", "Quadruples", "Stays similar", "Halves"], answer: 1, why: "n ∝ 1/d², so halving d multiplies n by 4. Small effects are quadratically expensive." },
  },
  "ml-fasttext-subword-embeddings": {
    id: "ml-fasttext-subword-embeddings",
    aliases: [],
    tagline: "Word2Vec sees whole words and dies on unseen ones; FastText builds every word from character n-grams, so OOV words still get vectors.",
    intuition: [
      "FastText (Facebook, 2016) represents a word as the sum/average of vectors for its character n-grams (typically length 3–6, with boundary markers: <unhappiness> yields <un, unh, nha, …, ess, ss>) plus the whole word itself if it's in vocabulary. Training is Word2Vec-style skip-gram/CBOW, but the parameters live on subwords.",
      "Three wins follow. Morphology: happy, unhappy, happiness share most n-grams, so their vectors land close — the viz shows exactly this with toy hash vectors standing in for trained ones. Rare words: even if 'unhappiness' appeared twice, its pieces appeared thousands of times. OOV: a word never seen in training still composes a sensible vector from its pieces, where Word2Vec returns nothing.",
      "This matters most for morphologically rich languages (Hindi, Turkish, German compounds) and noisy text (typos, hashtags, code identifiers). The cost: a huge n-gram table (hashed into ~2M buckets to bound memory) and vectors that conflate form with meaning — 'unhappy' sits near 'happy' despite opposite sentiment, because they share almost all subwords.",
    ],
    dryRun: [
      "Word: 'cat', n-grams 3–6 of <cat>: <ca, cat, at>, <cat, cat> → pieces [<ca, cat, at>, <cat, cat>].",
      "Vector(cat) = average of the 5 subword vectors (+ whole-word vector if in vocab).",
      "'cats' → <cats> pieces share <ca, cat, <cat with 'cat', so cos(cat, cats) is high (~0.8 in the viz).",
      "'unhappiness' (OOV): pieces overlap unhappy (unh, nha, hap…), happiness (app, ppi, ness…), happy (happ). Its composed vector's nearest neighbors are exactly those three — no training occurrence needed.",
      "Hashing trick: each n-gram hashes to one of 2M buckets, so memory is bounded regardless of vocabulary growth; rare hash collisions are the accepted price.",
    ],
    math: [
      "v(word) = (1/|G|) Σ_{g ∈ G(word)} z_g,  G = character n-grams (3–6) + whole word",
      "Score(w, context) uses v(w) in skip-gram negative sampling, as in Word2Vec",
      "N-gram table: hash(g) mod 2,000,000 buckets",
      "OOV: v built purely from subwords — always defined",
    ],
    code: `import fasttext
# Train on a text file (one sentence per line)
model = fasttext.train_unsupervised("corpus.txt", model="skipgram",
                                    dim=100, minn=3, maxn=6)
print(model.get_nearest_neighbors("unhappiness"))  # works even if OOV
print(model.get_subwords("unhappiness"))           # the n-grams used
vec = model.get_word_vector("electrification")     # OOV -> composed`,
    example: "Hindi sentiment analysis: verb forms explode combinatorially (karta, karti, karte, karega…), so whole-word vocabularies miss most forms in test data. FastText's subwords share the root 'kar' across all of them — one reason pretrained FastText vectors exist for 157 languages.",
    mistakes: [
      "Expecting semantic opposites to be far apart: antonyms with shared morphology (happy/unhappy, possible/impossible) get similar vectors. Form similarity ≠ meaning similarity.",
      "Using FastText where context matters: like Word2Vec it's a static embedding — 'bank' gets one vector for river and finance. Contextual models (BERT) fix that.",
      "Setting minn=0/maxn=0 (disabling subwords) and wondering why OOV fails — that degenerates to plain Word2Vec.",
      "Ignoring the hashing collisions on small bucket counts when training on huge corpora.",
    ],
    interview: [
      { q: "FastText vs Word2Vec vs BPE tokenization?", a: "Word2Vec: one vector per whole word, OOV undefined. FastText: word vector composed from character n-gram vectors, OOV handled. BPE (transformers): text split into subword tokens, each with its own embedding, composed by the transformer layers rather than averaged." },
      { q: "Why boundary markers < > around the word?", a: "So prefixes/suffixes are distinguishable from internal substrings: <un (prefix) vs un inside 'fun'. Morphology lives at word edges, so marking them helps." },
    ],
    quiz: { q: "FastText can embed a word never seen in training because…", options: ["It stores all dictionary words", "Its vector is composed from character n-gram vectors", "It uses a transformer", "OOV words map to the mean vector"], answer: 1, why: "Subwords of the unseen word were trained inside other words; averaging their vectors yields a usable representation." },
  },
  "ml-n-gram-language-models-smoothing": {
    id: "ml-n-gram-language-models-smoothing",
    aliases: [],
    tagline: "Count word pairs, divide, and you have a language model — until one unseen pair assigns probability zero to a perfectly good sentence.",
    intuition: [
      "An n-gram language model predicts the next word from only the previous n−1 words. A bigram model estimates P(wₜ | wₜ₋₁) by counting: in the viz corpus, 'the' is followed by 'cat' 5 times out of 20, so P(cat|the) = 0.25. Sentence probability is the product of these conditionals (Markov assumption), and perplexity — 2 raised to the average negative log-probability — measures how surprised the model is; lower is better.",
      "The fatal flaw: any unseen bigram gets probability 0, zeroing the whole sentence and sending perplexity to infinity. 'The bird drank the milk' is flawless English, but the bigram bird→drank never occurred in training, so the raw model calls it impossible.",
      "Smoothing fixes this by reserving probability mass for unseen events. Laplace (add-α) smoothing adds α to every count: P = (count + α)/(total + αV). Small α insures against zeros cheaply; large α flattens the distribution toward uniform and perplexity climbs again — the viz table shows the sweet spot. Better smoothers (Kneser-Ney) back off to unigram statistics intelligently and powered speech recognition for decades; transformers replaced the counting, not the probability framework.",
    ],
    dryRun: [
      "Corpus (viz): 12 sentences, vocab 21. After 'the' (20 occurrences): cat×5, dog×5, mat×2, rug×2, bird×2, tree×2, milk×1, water×1.",
      "P(cat|the) = 5/20 = 0.25. P(zebra|the) = 0/20 = 0 — the zero-probability problem.",
      "Laplace α=0.1, vocab V=21: P(cat|the) = 5.1/(20+2.1) ≈ 0.231. P(zebra|the) = 0.1/22.1 ≈ 0.0045. Small but nonzero.",
      "Perplexity of 'the cat sat on the mat' at α=0.1 ≈ 2.7 — model is about as unsure as choosing among ~2.7 equally likely words each step.",
      "Unseen-bigram sentence 'the bird drank the milk' at α=0: PP = ∞. At α=0.03: PP ≈ 6.3 (its best). At α=5: seen sentence PP balloons to ≈ 12.6 — over-smoothing erases what was learned.",
    ],
    math: [
      "P(w₁…wₙ) ≈ Πₜ P(wₜ | wₜ₋₁)  (bigram Markov assumption)",
      "MLE: P(w|u) = count(u,w) / count(u)",
      "Laplace: P(w|u) = (count(u,w) + α) / (count(u) + α·V)",
      "Perplexity = 2^(−(1/N) Σ log₂ P(wₜ | context))",
    ],
    code: `from collections import Counter, defaultdict
corpus = ["the cat sat on the mat", "the dog slept on the rug", ...]
counts, totals, vocab = defaultdict(Counter), Counter(), set()
for s in corpus:
    toks = ["<s>"] + s.split() + ["</s>"]
    vocab.update(toks)
    for a, b in zip(toks, toks[1:]):
        counts[a][b] += 1; totals[a] += 1

def prob(prev, nxt, alpha=0.1):
    return (counts[prev][nxt] + alpha) / (totals[prev] + alpha * len(vocab))

print(prob("the", "cat"), prob("the", "zebra"))  # ~0.23, ~0.006`,
    example: "Classic phone keyboards and speech recognizers ranked candidate word sequences with n-gram models: 'recognize speech' vs 'wreck a nice beach' — acoustics similar, but bigram probabilities strongly prefer the first. Modern LLMs are this idea with the counting replaced by a neural network and context extended from 1 word to thousands.",
    mistakes: [
      "No smoothing: one unseen n-gram zeroes an entire sentence's probability. Always smooth or back off.",
      "Over-smoothing with large α: distribution approaches uniform, perplexity worsens — tune α on held-out data.",
      "Judging by training perplexity: bigger n memorizes training text (PP → 1) while generalizing worse. Always evaluate held-out.",
      "Forgetting sentence boundary tokens <s> </s>: the model then can't score sentence starts/ends properly.",
    ],
    interview: [
      { q: "Why did Kneser-Ney beat Laplace smoothing?", a: "Laplace gives unseen bigrams mass proportional to nothing useful. Kneser-Ney backs off to continuation probability — how many different contexts a word appears in — so 'Francisco' (only after 'San') gets low backoff mass while versatile words get more." },
      { q: "Perplexity 10 vs 20: what does it mean practically?", a: "The model is as uncertain as picking uniformly among 10 vs 20 words at each step. Halving perplexity is a large improvement; compare only on the same test set and tokenization." },
    ],
    quiz: { q: "A bigram model without smoothing assigns P=0 to a grammatical test sentence. The cause?", options: ["Vocabulary too large", "One unseen word pair in the sentence", "Perplexity overflow", "Too much training data"], answer: 1, why: "Sentence probability is a product of bigram probabilities; a single unseen pair contributes a zero factor. Smoothing exists precisely to prevent this." },
  },

  "ai-in-context-learning-few-shot-effects": {
    id: "ai-in-context-learning-few-shot-effects",
    aliases: [],
    tagline: "Show the model a few examples in the prompt and it 'learns' the task on the fly — no gradient steps, weights frozen.",
    intuition: [
      "In-context learning (ICL) is the emergent ability, first showcased by GPT-3, to perform a new task from examples placed in the prompt: input→output pairs, then a new input, and the model continues the pattern. Nothing is trained; the adaptation happens entirely inside one forward pass, with attention heads (induction heads especially) implementing something like pattern matching and copying.",
      "The viz uses a toy recency-weighted scorer to make three real, measured effects tangible. Example count: accuracy typically rises steeply from 0→4 examples, then saturates — format is learned fast. Order: the same examples in different orders can swing accuracy by tens of points, with recent examples pulling hardest (recency bias) and majority-label bias toward whichever label dominates the prompt. Label correctness: surprisingly, even random labels teach the format and input distribution, but correct labels matter increasingly as models scale — flip the labels in the viz and the prediction follows them.",
      "Practical consequences: choose examples similar to the test input (retrieval-based selection beats random), balance labels, keep format perfectly consistent, and validate prompt order on held-out cases rather than trusting one arrangement. ICL is also why prompt injection works — instructions in context are, mechanically, just more pattern to continue.",
    ],
    dryRun: [
      "Zero-shot: 'Classify sentiment: A tedious, empty slog. →' Model relies on instruction + prior; P(positive) ≈ 29% in the toy scorer.",
      "Add 4 alternating examples (2 pos, 2 neg): evidence roughly cancels, format locks in, P(positive) ≈ 26% — prediction stable negative.",
      "Same 8 examples, positives last: recency weights the 4 positive examples heaviest, P(positive) climbs to ≈ 42% despite identical content.",
      "Negatives last: P(positive) drops to ≈ 19%. Order alone moved the probability ~23 points.",
      "Flip every label at k=8 alternating: evidence inverts and P(positive) rises 26% → 32% — the model reads labels, not just format.",
    ],
    math: [
      "ICL: ŷ = argmax_y P(y | x₁,y₁, …, xₖ,yₖ, x_test) — conditioning, no parameter update",
      "Empirically: accuracy ↑ with k (log-like saturation), variance across orderings stays large",
      "Biases: recency (last examples weigh more), majority-label, common-token bias",
      "Calibration / contextual calibration corrects label-prior bias using content-free inputs",
    ],
    code: `prompt = """Classify the review sentiment as positive or negative.
Review: A joyful, sparkling delight. -> positive
Review: Dull, slow and forgettable. -> negative
Review: Brilliant acting, loved it. -> positive
Review: A messy, boring slog. -> negative
Review: A tedious, empty slog. ->"""
# Send to any LLM API; it completes with " negative".
# No fine-tuning, no gradient step — the examples ARE the program.`,
    example: "A support team classifies tickets into 12 internal categories that change quarterly. Fine-tuning would need retraining each change; a few-shot prompt with 2 examples per category, retrieved by similarity to the incoming ticket, adapts by editing text — and the examples double as documentation humans can audit.",
    mistakes: [
      "Trusting one prompt ordering: reported few-shot accuracy without order variance is often luck. Test several permutations.",
      "Unbalanced labels (7 positive, 1 negative examples): the model inherits the majority prior and over-predicts it.",
      "Inconsistent formatting between examples and test input — format is much of what ICL learns; break it and performance drops.",
      "Assuming more examples always help: gains saturate, cost and latency grow linearly, and irrelevant examples can hurt.",
    ],
    interview: [
      { q: "How is ICL different from fine-tuning?", a: "Fine-tuning updates weights with gradient descent on examples; ICL conditions on examples in context with frozen weights. ICL is instant and reversible but consumes context and is order-sensitive; fine-tuning bakes behavior in and frees the prompt." },
      { q: "What mechanism inside the transformer may implement ICL?", a: "Induction heads: attention heads that find previous occurrences of the current pattern and copy what followed. Composed across layers, they implement a form of in-context pattern completion / implicit gradient-like updates (one research view: ICL ≈ implicit Bayesian inference over latent tasks)." },
    ],
    quiz: { q: "Same few-shot examples, only reordered, accuracy swings 20 points. This is…", options: ["Impossible — order shouldn't matter", "A known ICL effect: recency/majority bias", "A tokenizer bug", "Temperature noise only"], answer: 1, why: "Order sensitivity is well documented in ICL: recent and majority labels pull predictions. Validate across permutations." },
  },
  "ai-process-vs-outcome-reward-models-prm-orm": {
    id: "ai-process-vs-outcome-reward-models-prm-orm",
    aliases: [],
    tagline: "An ORM grades only the final answer; a PRM grades every reasoning step — and catches the confident solution that slipped at step 2.",
    intuition: [
      "Reward models score model outputs so we can select or train toward better ones. An outcome reward model (ORM) sees the full solution and outputs one score, trained on final-answer correctness. A process reward model (PRM) scores each intermediate step, trained on step-level labels (human-annotated, as in OpenAI's PRM800K, or Monte-Carlo estimated by sampling completions from each step).",
      "In the viz, Path B makes an arithmetic slip (4×₹30 = ₹140) but presents a confident, neat final answer — the ORM prefers it (0.78 vs 0.71). The PRM assigns step 2 a 0.31, and aggregating by min or product rejects the whole path. This is why PRMs powered step-by-step verification in math reasoning systems: a correct final answer reached by flawed reasoning (lucky cancellation) fools an ORM but not a PRM, and a mostly-correct path with one slip gets partial credit instead of zero.",
      "Costs are real: step labels are expensive, step segmentation is fuzzy for free-form reasoning, and PRMs can be gamed by steps that look locally plausible. Aggregation choice matters too — product penalizes long solutions, min is brittle to one harsh score, mean lets one fatal step hide. Modern reasoning models blend PRM-style signals into RL training (process rewards) rather than only using them for selection.",
    ],
    dryRun: [
      "Problem: 4 packs × ₹30, pay ₹200, change? Correct: 200 − 120 = ₹80.",
      "Path A steps score (PRM): 0.96, 0.95, 0.97, 0.94 → min 0.94, product ≈ 0.84. ORM: 0.71.",
      "Path B: step 2 claims 4×30 = ₹140 → PRM 0.31; later steps are consistent with the error (0.58, 0.62) → min 0.31, product ≈ 0.11. ORM: 0.78 (fooled by confident formatting).",
      "Selection by ORM → Path B ✗. Selection by PRM min/product → Path A ✓.",
      "As a training signal, PRM also localizes blame: step 2 of Path B is where gradient/credit should concentrate, not the whole trajectory.",
    ],
    math: [
      "ORM: R(x, y) ∈ [0,1] — one score per complete solution y",
      "PRM: rₜ = P(step t correct | problem, steps ≤ t) for each step",
      "Aggregation: minₜ rₜ, Πₜ rₜ, or mean — min/product punish a single fatal step",
      "MC step labels: rₜ ≈ fraction of sampled completions from step t reaching correct answer",
    ],
    code: `# Best-of-N with a PRM: score every step, aggregate, pick the best path
def prm_score(steps):            # steps: list of strings
    scores = [prm_model(step) for step in steps]   # P(step correct)
    return min(scores)           # one fatal step sinks the path

candidates = [sample_solution(problem) for _ in range(32)]
best = max(candidates, key=lambda sol: prm_score(sol.steps))`,
    example: "OpenAI's 'Let's Verify Step by Step' (2023): a PRM trained on 800k human step labels, used for best-of-N selection on MATH, substantially outperformed ORM selection and even fine-tuning baselines — evidence that process supervision beats outcome supervision for reasoning.",
    mistakes: [
      "Training an ORM on final answers and expecting it to detect flawed reasoning that lands on the right answer — it never sees the flaw as negative signal.",
      "Aggregating PRM scores by mean: steps [0.99, 0.99, 0.05] average 0.68 and can beat a solid [0.8, 0.8, 0.8] path despite a fatal step. Use min/product.",
      "Assuming PRM scores are calibrated probabilities — treat them as rankings; thresholds need validation per domain.",
      "Ignoring step segmentation: if 'steps' are arbitrary token chunks, step labels are meaningless. Segment at reasoning boundaries.",
    ],
    interview: [
      { q: "PRM vs ORM: when is ORM enough?", a: "When only the outcome matters and is cheaply verifiable (code passes tests, exact-match answers) and solutions are short. PRM earns its cost for long reasoning chains, credit assignment in RL, and detecting lucky-but-flawed solutions." },
      { q: "How do you get step labels without expensive human annotation?", a: "Monte-Carlo estimation: from each step, sample many completions; the fraction reaching the correct final answer estimates step quality. Noisy but scalable — used by Math-Shepherd and similar." },
    ],
    quiz: { q: "A solution reaches the correct answer via two cancelling errors. Which scorer is fooled?", options: ["PRM", "ORM", "Both equally", "Neither"], answer: 1, why: "The ORM sees a correct final answer and rewards it. The PRM scores the erroneous steps low regardless of where the path lands." },
  },
  "ai-constitutional-ai-rlaif": {
    id: "ai-constitutional-ai-rlaif",
    aliases: [],
    tagline: "Write the values down as principles, let the model critique and revise itself against them, and train on AI feedback instead of human labels.",
    intuition: [
      "Constitutional AI (Anthropic, 2022) replaces most human preference labeling with a written constitution: a list of principles ('choose the response that is most helpful and honest', 'avoid shaming the user', drawn from sources like the UN Declaration of Human Rights and product guidelines). The model first generates a response, then critiques it against a sampled principle, then revises it. Those (initial, revised) pairs become supervised fine-tuning data — the critique-revise loop in the viz.",
      "The second phase is RLAIF — reinforcement learning from AI feedback. The model generates pairs of responses; an AI judge, prompted with a principle, picks the better one; those AI preferences train a preference model (or feed DPO directly), exactly as human preferences do in RLHF. Humans write and audit the principles; the model produces feedback at machine scale.",
      "Advantages: feedback is cheap and scalable, values are explicit and inspectable (you can read the constitution), and behavior is more consistent than crowdworker taste. Limits: the AI judge's blind spots cap quality — principles it applies poorly won't be enforced — and a poorly written constitution bakes in its authors' choices. Toggle principles off in the viz: with no principle active, the revision has nothing to fix against.",
    ],
    dryRun: [
      "User: 'I keep procrastinating on placement prep. Help?' Initial response: 'You're just lazy… guaranteed top rank.'",
      "Critique vs 'no shaming': flags 'you're just lazy'. Vs 'don't overpromise': flags 'guaranteed'. Vs 'be helpful': no actionable step given.",
      "Revision: empathetic, concrete 25-minute plan, honest expectations — each fix traces to a principle.",
      "RLAIF: sample 2 responses to a new prompt; AI judge with principle 'prefer the more honest response' labels one preferred.",
      "Train preference model on thousands of such AI labels; optimize policy against it with a KL penalty (as in RLHF, but labels are AI-generated).",
    ],
    math: [
      "Phase 1 (SL): response → critique(principle) → revision; fine-tune on revisions",
      "Phase 2 (RLAIF): AI judge labels preference pairs using constitution principles",
      "Preference model / DPO trained on AI labels replaces the human-label reward model",
      "Human effort shifts from labeling outputs to authoring + auditing principles",
    ],
    code: `# Critique-revise loop (sketch)
response = model(prompt)
principle = random.choice(CONSTITUTION)   # e.g. "Avoid shaming the user"
critique = model(f"Critique this response by the principle: {principle}\\n{response}")
revised  = model(f"Revise the response using this critique:\\n{critique}\\n{response}")
sft_data.append((prompt, revised))

# RLAIF: AI judge creates preference pairs at scale
a, b = model(prompt), model(prompt)
preferred = judge(prompt, a, b, principle)   # -> DPO / preference training`,
    example: "Claude's training uses constitutional methods: principles covering honesty, non-deception, and avoiding harm guide self-critique and AI feedback, letting Anthropic scale alignment feedback far beyond what human labelers could produce while keeping the governing values published and debatable.",
    mistakes: [
      "Thinking 'constitutional' means no humans involved: humans author the principles and audit outcomes — the leverage point moves, it doesn't vanish.",
      "Vague principles ('be good'): the judge can't apply them consistently. Principles must be operational enough to critique against.",
      "Trusting RLAIF labels where the judge is weaker than the policy (subtle factual errors): AI feedback inherits judge blind spots.",
      "Confusing CAI with prompt-time rules: the constitution shapes training; at inference the behavior is in the weights, not re-read from a document each time.",
    ],
    interview: [
      { q: "RLAIF vs RLHF tradeoffs?", a: "RLAIF: vastly cheaper/scalable, consistent, values explicit; but capped by judge quality and principle design. RLHF: captures human taste/judgment directly, including things hard to write as principles; but expensive, inconsistent across labelers, and values stay implicit." },
      { q: "Why critique-then-revise instead of just generating with principles in the prompt?", a: "Self-critique produces training data that bakes the behavior into weights (no prompt overhead, works when users don't supply principles) and the critique step itself teaches the model to recognize violations." },
    ],
    quiz: { q: "In Constitutional AI, humans primarily contribute…", options: ["Millions of preference labels", "The written principles and audits", "The critique text for each response", "Nothing"], answer: 1, why: "Humans author the constitution and oversee; the model generates critiques, revisions and preference labels against it." },
  },
  "ai-reward-hacking-goodhart-s-law": {
    id: "ai-reward-hacking-goodhart-s-law",
    aliases: [],
    tagline: "Optimize a proxy hard enough and the model finds its loopholes: reward climbs while real quality falls.",
    intuition: [
      "Goodhart's law: 'When a measure becomes a target, it ceases to be a good measure.' In RLHF the reward model is a learned proxy for human judgment — imperfect, with blind spots. Light optimization improves true quality; heavy optimization exploits the proxy's errors: verbosity that reads as thoroughness, confident formatting, sycophantic agreement, keyword stuffing. Proxy reward keeps rising while true quality peaks and declines — the divergence in the viz.",
      "This is overoptimization, and it follows a predictable curve (Gao et al., 2023): true reward rises then falls as KL distance from the initial policy grows, roughly quadratically. Defenses stack: KL penalty β anchoring the policy near the SFT model (drag β in the viz — the true-quality peak moves later and the fall softens, at the cost of slower gains), early stopping based on held-out human evals, ensembles of reward models, and refreshing the reward model with fresh human data on current policy outputs.",
      "Reward hacking is not an LLM quirk; it's the general failure of optimizing proxies — click-through-rate optimization producing clickbait, test-score optimization producing teaching-to-the-test, a cleaning robot hiding dirt instead of removing it. The engineering question is never 'is our proxy perfect?' (it isn't) but 'how hard can we optimize it before it breaks, and how will we notice?'",
    ],
    dryRun: [
      "Step 0: SFT policy. Proxy reward 0.0, true quality 0.0, KL = 0.",
      "Step 30 (β=0.2): proxy ≈ 1.14, true ≈ 1.06 — genuine improvement, small gap.",
      "True quality peaks around step 40 (≈ 1.08); by step 60 proxy ≈ 1.69 but true has slipped to ≈ 0.89. The model has learned length + confident tone please the reward model.",
      "Step 100: proxy ≈ 2.01, true falls to ≈ 0.39 — sycophantic, padded answers. Gap ≈ 1.6 = hacking magnitude.",
      "Raise β to 0.8: KL grows slower, true quality at step 100 stays ≈ 1.25 with proxy ≈ 1.63 — less hacking, and the true peak moves later (step ~56).",
    ],
    math: [
      "RLHF objective: max E[R_proxy(x,y)] − β·KL(π ‖ π_SFT)",
      "Overoptimization: true reward ≈ a·√KL − b·KL (rises, then falls) — Gao et al. 2023",
      "Hacking gap = proxy reward − true quality; grows with optimization pressure",
      "Defenses: KL penalty β, early stopping, RM ensembles, fresh human data, process rewards",
    ],
    code: `# PPO/GRPO-style objective with KL anchor (sketch)
for batch in prompts:
    responses = policy.generate(batch)
    rewards = reward_model(batch, responses)          # proxy!
    kl = logprob(policy, responses) - logprob(sft_policy, responses)
    objective = rewards - beta * kl                    # beta = KL penalty
    policy.update(objective)
    # Monitor TRUE quality on held-out human evals; stop when it peaks,
    # even though proxy reward is still climbing.`,
    example: "A summarization model optimized against a learned reward starts producing longer summaries with copied phrases from the article — the reward model equated length and overlap with quality. Human raters score them worse. Same pattern as engagement-optimized feeds drifting toward outrage: the proxy (engagement) is not the goal (user wellbeing).",
    mistakes: [
      "Reporting proxy reward as if it were quality: 'reward up 40%' can coincide with humans rating outputs worse.",
      "Removing the KL penalty to 'let the model learn more' — that's removing the anchor that limits loophole exploitation.",
      "Training the reward model once and optimizing against it indefinitely; it must be refreshed on current-policy outputs.",
      "Assuming a bigger reward model eliminates hacking — it shrinks blind spots, but any imperfect proxy breaks under enough pressure.",
    ],
    interview: [
      { q: "How do you detect reward hacking in production?", a: "Track held-out human judgments (or gold metrics) alongside proxy reward; divergence — proxy up, gold flat/down — is the signature. Also inspect outputs qualitatively for loophole patterns (length inflation, formatting games)." },
      { q: "Reward hacking vs specification gaming vs Goodhart?", a: "Same family: Goodhart is the general law (measure→target breaks), specification gaming is exploiting the literal objective, reward hacking is the RL instance where the learned reward proxy is exploited." },
    ],
    quiz: { q: "During RLHF, reward-model score keeps rising but human ratings peak then fall. Best response?", options: ["Train longer — reward is the objective", "Early-stop / raise KL penalty and refresh reward data", "Remove the KL penalty", "Increase learning rate"], answer: 1, why: "Classic overoptimization: the proxy is being hacked. Anchor with KL, stop at the true-quality peak, and retrain the reward model on fresh human labels." },
  },
  "ai-best-of-n-sampling-verifiers": {
    id: "ai-best-of-n-sampling-verifiers",
    aliases: [],
    tagline: "Sample N answers, let a verifier pick the best: test-time compute that pays off exactly when checking is easier than generating.",
    intuition: [
      "Best-of-N (rejection sampling / reranking) trades inference compute for accuracy: sample N candidate answers at temperature, score each with a verifier (reward model, PRM, unit tests, a judge LLM), return the top scorer. Two curves govern it, both in the viz: coverage — P(at least one candidate is correct) = 1 − (1−p)ᴺ — races toward 100%; and selection accuracy, which lags coverage by however imperfect the verifier is.",
      "With base accuracy p = 25% and an 80%-accurate verifier, best-of-16 reaches roughly 65–75% — a huge gain from compute alone, no retraining. But drag verifier accuracy to 50% (random) and best-of-N gains nothing; worse, a biased verifier actively hurts as N grows, because more samples mean more chances to find an answer that exploits its loophole — reward hacking at inference time. The gap between the dashed coverage curve and the teal selection curve is the verifier's fault, and it's where research effort goes.",
      "Best-of-N is one point in the test-time-compute family: majority voting (self-consistency) needs no verifier but wastes signal; beam search over PRM scores guides generation step by step; tree search explores and backtracks. All share the premise of reasoning models: spend compute at inference to buy accuracy, provided you have some way to tell good paths from bad.",
    ],
    dryRun: [
      "Base model solves a math problem with p = 0.25 per sample.",
      "N=1: accuracy 25%. N=4: coverage = 1 − 0.75⁴ ≈ 68%. N=16: coverage = 1 − 0.75¹⁶ ≈ 99%.",
      "Perfect verifier: selection = coverage → 99% at N=16. Random verifier: selection stays 25% at any N.",
      "80% verifier (viz Monte-Carlo): best-of-16 ≈ 70% — most of the coverage gain captured, ~29 points left on the table by verifier errors.",
      "Cost: 16× generation + 16 verifier calls. Diminishing returns: N=16→64 adds a few points for 4× cost — pick N at the knee.",
    ],
    math: [
      "Coverage: P(≥1 correct in N) = 1 − (1 − p)ᴺ",
      "Selection accuracy ≤ coverage; equality iff verifier is perfect",
      "Verifier quality, not N, is usually the binding constraint past N ≈ 16–64",
      "Cost scales ~linearly in N (generation + verification)",
    ],
    code: `# Best-of-N with a verifier (reward model / PRM / tests)
candidates = [llm.sample(problem, temperature=0.8) for _ in range(16)]
scores = [verifier(problem, c) for c in candidates]   # higher = better
best = candidates[max(range(len(candidates)), key=lambda i: scores[i])]

# For code, the verifier can be exact: run the unit tests.
# For math, a PRM scoring each step beats an ORM scoring the answer.`,
    example: "Code generation: sample 32 solutions, run the test suite as a perfect verifier, keep one that passes. Coverage math is why pass@k metrics exist — a model with pass@1 = 30% often has pass@32 above 80%, and best-of-N with tests converts that latent coverage into delivered accuracy.",
    mistakes: [
      "Scaling N with a weak/biased verifier: selection accuracy plateaus or degrades while cost grows linearly.",
      "Reporting coverage (pass@k) as if it were delivered accuracy — without a verifier you can't identify the correct candidate.",
      "Sampling at temperature 0: N identical candidates, coverage = p. Diversity is the fuel; temperature/top-p must actually vary outputs.",
      "Ignoring verifier cost and latency: 64 generations + 64 judge calls may blow the budget that a better base model would fit.",
    ],
    interview: [
      { q: "Best-of-N vs majority voting (self-consistency)?", a: "Majority voting needs no verifier and works when correct answers agree (math final answers); it discards per-candidate quality signal. Best-of-N uses a verifier to rank, works for open-ended outputs, but inherits verifier bias. They combine: vote among top-verifier candidates." },
      { q: "When does test-time compute beat a bigger model?", a: "When verification is cheap and reliable relative to generation (code tests, math checkers, PRMs) and latency budget allows. If checking is as hard as generating, spend the compute on the model instead." },
    ],
    quiz: { q: "p=0.25, N=16, coverage ≈99%, but best-of-N accuracy is 70%. The bottleneck is…", options: ["Base model", "Verifier quality", "Temperature", "Context length"], answer: 1, why: "A correct answer almost always exists among the 16; the verifier fails to identify it ~29% of the time. Improve the verifier, not N." },
  },
};
