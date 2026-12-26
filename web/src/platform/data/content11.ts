// Batch 11 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT11: Record<string, ConceptContent> = {
  "ml-gaussian-processes": {
    id: "ml-gaussian-processes",
    aliases: [],
    tagline: "Regression that returns a distribution over functions — a mean prediction plus honest uncertainty that grows away from data.",
    intuition: [
      "Most regressors output one number. A Gaussian Process (GP) outputs a probability distribution over functions: before seeing data (the prior), every smooth curve is plausible; each observation conditions that distribution, pinning curves near observed points and leaving them free far away. The prediction at any x is a Gaussian: mean μ(x) and standard deviation σ(x). Near data σ→noise level; in gaps σ balloons back to the prior. That calibrated 'I don't know' is why GPs drive Bayesian optimization, robotics, and scientific surrogate modeling.",
      "The kernel k(x,x′) encodes your smoothness assumptions: how strongly function values at two inputs co-vary. The RBF kernel k = exp(−(x−x′)²/2ℓ²) says nearby points are similar, with length-scale ℓ controlling how quickly similarity decays. Small ℓ: wiggly functions, uncertainty regrows fast. Large ℓ: stiff, almost-linear extrapolation. Kernel choice is the model — Matérn, periodic, and linear kernels compose by addition/multiplication to express structure like 'trend + seasonality'.",
      "In the viz, clear all points to see the prior (mean 0, σ=1 everywhere), then observe points one at a time and watch the ±2σ band collapse around each. Move the query slider into a gap: σ is the acquisition signal Bayesian optimization uses to decide where to sample next (exploration vs exploitation, again).",
    ],
    dryRun: [
      "One observation: f(0)=1, RBF kernel ℓ=1, negligible noise. Prior at any x: mean 0, σ=1.",
      "At x=0: k(0,0)=1. Posterior mean = 1×1 = 1, variance = 1 − 1² = 0. The curve is pinned exactly.",
      "At x=1: k(1,0)=exp(−1/2)=0.607. Mean = 0.607×1 = 0.61. Variance = 1 − 0.607² = 0.63, so σ=0.80. Prediction: 0.61 ± 1.6 (95%).",
      "At x=2: k=exp(−2)=0.135. Mean 0.14, σ=√(1−0.018)=0.99 — almost back to the prior. One point only informs its neighborhood, radius ≈ ℓ.",
      "Add f(2)=−0.5 and the posterior between 0 and 2 interpolates smoothly with a pinched band; beyond x=2 it relaxes to 0 ± 2. Exact GP inference inverts an n×n kernel matrix: O(n³), which is why exact GPs cap out around 10⁴–10⁵ points (inducing-point approximations beyond).",
    ],
    math: [
      "Prior: f ~ GP(m(x), k(x,x′)) — any finite set of f values is jointly Gaussian",
      "RBF kernel: k(x,x′) = σ_f² · exp(−(x−x′)² / (2ℓ²))",
      "Posterior mean: μ* = K*ᵀ (K + σₙ²I)⁻¹ y",
      "Posterior var: σ*² = k(x*,x*) − K*ᵀ (K + σₙ²I)⁻¹ K*",
      "Hyperparameters (ℓ, σ_f, σₙ) fit by maximizing marginal likelihood — built-in Occam's razor",
    ],
    code: `from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

kernel = 1.0 * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.01)
gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True)
gp.fit(X_train, y_train)

mean, std = gp.predict(X_test, return_std=True)
print(gp.kernel_)   # fitted length-scale & noise (marginal likelihood)`,
    example: "Hyperparameter tuning with Optuna's GP sampler / BoTorch: each expensive training run is one observation; the GP's μ+κσ acquisition picks the next config balancing promising regions (high μ) against unexplored ones (high σ). Same idea optimizes drug doses and robot controllers where trials are costly and uncertainty must be explicit.",
    mistakes: [
      "Using exact GPs on 1M rows: O(n³) time and O(n²) memory explode. Use inducing points (SVGP), random features, or gradient boosting instead.",
      "Trusting σ far from data with a misspecified kernel: a periodic process modeled with RBF reports huge uncertainty where the pattern actually repeats. Kernel structure is prior knowledge — encode it.",
      "Ignoring input scaling: RBF distance mixes units; standardize features or use ARD (per-dimension length-scales) so irrelevant dimensions get ℓ→∞.",
      "Treating posterior mean as 'the function': decisions under uncertainty (dose selection, safety) should use the full distribution, e.g. P(f(x) > threshold).",
    ],
    interview: [
      { q: "GP vs Bayesian linear regression?", a: "Bayesian linear regression puts a prior over finitely many weights — functions are lines. A GP puts the prior directly over functions via a kernel, equivalent to Bayesian linear regression in an infinite-dimensional feature space. You get nonlinear fits with calibrated uncertainty, at O(n³) cost." },
      { q: "What does the length-scale ℓ control, and how is it chosen?", a: "How fast correlation decays with distance — function wiggliness. It's fit by maximizing marginal likelihood, which automatically penalizes complexity; cross-validation is the fallback. Very small fitted ℓ often signals noise-fitting or unscaled inputs." },
    ],
    quiz: { q: "A GP prediction far from all training data (RBF kernel) returns…", options: ["The nearest neighbor's value with σ≈0", "Prior mean with large σ", "Exactly 0 with σ=0", "An error"], answer: 1, why: "Kernel similarity → 0, so the posterior reverts to the prior: mean m(x), full prior variance. Honest ignorance." },
  },
  "ml-hidden-markov-models-hmm": {
    id: "ml-hidden-markov-models-hmm",
    aliases: [],
    tagline: "Hidden states you never observe, emissions you do — Viterbi decodes the most likely hidden path by dynamic programming.",
    intuition: [
      "An HMM models a sequence where the true state is hidden (weather: Sunny/Rainy) and you observe noisy evidence (umbrella or not). Two matrices define it: transitions P(stateₜ | stateₜ₋₁) — the Markov assumption says tomorrow's weather depends only on today's — and emissions P(observation | state). Three classic problems: evaluation (probability of an observation sequence — forward algorithm), decoding (most likely hidden path — Viterbi), and learning (fit matrices from observations alone — Baum-Welch/EM).",
      "Naive decoding checks 2^T paths. Viterbi's insight: for each state on each day, only the single best path ending there can ever extend to the global best — every other path into that state is dominated forever. Keep δ(state, day) = best path probability ending in that state, plus a backpointer. That's O(T·S²) instead of O(S^T) — the same optimal-substructure trick as dynamic programming everywhere.",
      "Step through the viz: δ values fill column by column, then backtracking from the best final state reveals the path. Note day 3 in 'Umbrella streak': no umbrella, yet neighbors force a brief Sunny inside a Rainy spell — transitions make flipping expensive, so one dry day doesn't rewrite the whole week.",
    ],
    dryRun: [
      "Setup: start P(Sunny)=0.6, P(Rainy)=0.4. Transitions: S→S 0.7, S→R 0.3, R→S 0.4, R→R 0.6. Emissions: P(☂|S)=0.1, P(☂|R)=0.8, so P(no ☂|S)=0.9, P(no ☂|R)=0.2.",
      "Observations: ☂, ☂, no ☂, ☂, ☂. Day 1: δ(S)=0.6×0.1=0.06; δ(R)=0.4×0.8=0.32.",
      "Day 2 (☂): δ(S)=max(0.06×0.7, 0.32×0.4)×0.1=max(0.042,0.128)×0.1=0.0128 (from Rainy). δ(R)=max(0.06×0.3, 0.32×0.6)×0.8=0.192×0.8=0.1536.",
      "Day 3 (no ☂): δ(S)=max(0.0128×0.7, 0.1536×0.4)×0.9=0.0614×0.9=0.0553. δ(R)=max(0.0128×0.3, 0.1536×0.6)×0.2=0.0184. Sunny briefly wins.",
      "Days 4–5 (☂,☂) end at δ(R)=0.00637 > δ(S)=0.00053. Backtrack: R←R←S←R←R. Most likely weather: Rainy, Rainy, Sunny, Rainy, Rainy — joint probability 0.0064 (small because it's one specific path among many).",
    ],
    math: [
      "Markov: P(sₜ | s₁..sₜ₋₁) = P(sₜ | sₜ₋₁);  emission: P(oₜ | sₜ) independent of the rest",
      "Viterbi: δₜ(s) = P(oₜ|s) · max_{s′} [ δₜ₋₁(s′) · P(s|s′) ]",
      "Backpointer ψₜ(s) = argmax_{s′} [ δₜ₋₁(s′) · P(s|s′) ]; backtrack from argmax δ_T",
      "Forward: αₜ(s) = P(oₜ|s) · Σ_{s′} αₜ₋₁(s′)·P(s|s′) — sum instead of max gives P(observations)",
      "Work in log-space in practice: δ becomes addition, no underflow on long sequences",
    ],
    code: `import numpy as np
# states: 0=Sunny, 1=Rainy ; obs: 1=umbrella, 0=none
init = np.array([0.6, 0.4])
trans = np.array([[0.7, 0.3], [0.4, 0.6]])
emit = np.array([[0.9, 0.1],   # Sunny: P(no umbrella), P(umbrella)
                 [0.2, 0.8]])  # Rainy
obs = [1, 1, 0, 1, 1]

# hmmlearn: from hmmlearn.hmm import CategoricalHMM
# model = CategoricalHMM(n_components=2).fit(X)
# logprob, path = model.decode(X, algorithm="viterbi")`,
    example: "Speech recognition pre-deep-learning was HMMs over phoneme states with GMM emissions; today HMMs still run in bioinformatics (gene finding, CpG islands), finance regime detection (bull/bear hidden states), and activity recognition from sensors. The forward-backward + Viterbi machinery is also the conceptual ancestor of CTC decoding in modern ASR.",
    mistakes: [
      "Confusing Viterbi path with per-day most-likely state: Viterbi maximizes the joint path; posterior decoding (forward-backward marginals) can give a different, sometimes impossible-transition, sequence. Know which question you're answering.",
      "Multiplying raw probabilities over long sequences: δ underflows to 0 within a few hundred steps. Use log-probabilities.",
      "Assuming emissions are independent given the state when they aren't (e.g. correlated sensors) — the model becomes overconfident. Richer emissions or discriminative models (CRF) help.",
      "Too many hidden states with Baum-Welch: EM finds local optima and states become uninterpretable; restart multiple times and validate likelihood on held-out sequences.",
    ],
    interview: [
      { q: "Forward algorithm vs Viterbi — one-word difference?", a: "Sum vs max. Forward sums over all paths (α recursion) to get P(observations); Viterbi maxes over paths (δ recursion) to recover the single most likely state sequence. Same trellis, different semiring." },
      { q: "HMM vs CRF?", a: "HMM is generative: models P(states, observations) with independence assumptions on emissions. CRF is discriminative: models P(states | observations) directly, allowing arbitrary overlapping observation features. CRFs usually win for sequence labeling (NER, POS) when labeled data exists." },
    ],
    quiz: { q: "Viterbi decoding complexity for T days and S states is…", options: ["O(S^T)", "O(T·S²)", "O(T²·S)", "O(S log T)"], answer: 1, why: "Each day, each state considers S predecessors: T·S·S. The exponential path space collapses via optimal substructure." },
  },
  "ml-topic-modeling-lda": {
    id: "ml-topic-modeling-lda",
    aliases: [],
    tagline: "Every document is a mixture of topics, every topic a distribution over words — LDA learns both from co-occurrence alone.",
    intuition: [
      "Latent Dirichlet Allocation (not to confuse with Linear Discriminant Analysis) assumes a generative story: each document draws a topic mixture θ from a Dirichlet prior; each word position picks a topic z ~ θ, then a word w ~ φ_z, that topic's distribution over the vocabulary. You observe only words. Inference — collapsed Gibbs sampling or variational Bayes — reverses the story: words that co-occur across documents (goal, match, team) get claimed by one topic; documents get θ vectors describing their blend.",
      "The output is interpretable structure without labels: topics as ranked word lists, documents as points on the topic simplex. That makes LDA a discovery tool — what themes live in 100k support tickets, how news coverage mixes politics and economy — and θ features can feed downstream classifiers or recommenders.",
      "Drag the θ sliders: the document's word probabilities are literally Σₖ θₖ·φₖ,word, and the sampled document below is generated word-by-word from exactly that mixture. Real LDA inference runs this process backwards on a corpus; the viz shows the forward direction so the model stops being magic.",
    ],
    dryRun: [
      "3 topics (viz): Sports φ = {goal .30, match .25, team .20, player .15, league .10}; Tech φ = {model .30, data .25, chip .20, software .15, startup .10}; Cooking φ = {recipe .30, oven .25, spice .20, sauce .15, bake .10}.",
      "A document with θ = (0.6 Sports, 0.3 Tech, 0.1 Cooking): P(goal) = 0.6×0.30 = 0.18. P(model) = 0.3×0.30 = 0.09. P(recipe) = 0.1×0.30 = 0.03.",
      "Generating a word: roll topic first (60% Sports), then word within topic. An 18-word sample comes out mostly sports words with a tech sprinkle — exactly the chip row in the viz.",
      "Gibbs inference intuition: hold all word-topic assignments fixed except one word 'goal' in this doc. Resample its topic ∝ (how much this doc uses topic k) × (how much topic k uses 'goal' elsewhere). Iterate over all words many sweeps; assignments settle into coherent topics.",
      "Dirichlet priors: α small (<1) → sparse θ (documents about few topics); β small → sparse φ (topics with sharp vocabularies). α, β are the knobs that decide topic granularity alongside K, the topic count you must choose.",
    ],
    math: [
      "θ_d ~ Dirichlet(α)  (document-topic mixture, θ on the K-simplex)",
      "φ_k ~ Dirichlet(β)  (topic-word distribution over vocabulary)",
      "z ~ Categorical(θ_d),  w ~ Categorical(φ_z)  for each word position",
      "P(w | d) = Σₖ θ_dk · φ_kw",
      "Collapsed Gibbs: P(z_i = k | rest) ∝ (n_dk + α) · (n_kw + β) / (n_k + Vβ)",
    ],
    code: `from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

counts = CountVectorizer(max_df=0.95, min_df=2,
                         stop_words="english").fit_transform(docs)
lda = LatentDirichletAllocation(n_components=20, doc_topic_prior=0.1,
                                topic_word_prior=0.01, random_state=0)
theta = lda.fit_transform(counts)      # docs x topics
# top words per topic:
# vocab = vectorizer.get_feature_names_out()
# for k, phi in enumerate(lda.components_): print(vocab[phi.argsort()[-10:]])`,
    example: "Product teams run LDA (or its neural descendants) over app-store reviews and support tickets to discover complaint themes without hand-labeling; newsrooms track topic drift over years of archives. For short texts (tweets) LDA struggles — too few words per doc to pin θ — and embedding clustering usually wins today.",
    mistakes: [
      "Reading topics as ground truth: LDA topics are statistical co-occurrence clusters. A 'topic' mixing {bank, river, loan} is the model telling you about polysemy, not a theme. Always inspect top documents per topic, not just top words.",
      "Skipping preprocessing: stopwords, boilerplate, and near-duplicate docs dominate φ. Remove stopwords, prune rare/common terms, dedup first.",
      "Choosing K by vibes: use coherence metrics (c_v), held-out perplexity, and stability across seeds. Too-large K splits themes; too-small merges them.",
      "Applying LDA to short documents (headlines, tweets): θ is unidentifiable from 5 words. Aggregate by author/day or use embedding-based topic models (BERTopic).",
    ],
    interview: [
      { q: "LDA vs clustering documents (e.g. K-Means on TF-IDF)?", a: "Clustering assigns each document to one hard cluster. LDA gives soft mixed membership — a doc can be 60% sports, 30% tech — and topics are word distributions, so themes are interpretable and documents comparable via θ. Cost: inference complexity and K/α/β sensitivity." },
      { q: "What do α and β control?", a: "Dirichlet concentration. Small α → each document concentrates on few topics; small β → each topic concentrates on few words. Large values smooth everything toward uniform mixtures." },
    ],
    quiz: { q: "In LDA, a document's θ = (0.7, 0.2, 0.1) means…", options: ["70% of its words are the topic-1 top word", "Each word position draws topic 1 with prob. 0.7, then a word from φ₁", "The document belongs to cluster 1 with 70% accuracy", "Topic 1 appears in 70% of documents"], answer: 1, why: "θ is the per-word topic-draw distribution; words then come from the chosen topic's φ." },
  },
  "ml-multi-armed-bandits": {
    id: "ml-multi-armed-bandits",
    aliases: [],
    tagline: "Explore vs exploit with money on the table: learn which arm pays best while you're pulling, minimizing regret.",
    intuition: [
      "K slot machines (arms) with unknown payout probabilities. Every pull both earns reward and gives information. Pure exploitation (always pull current best) risks locking onto a mediocre arm that got lucky early. Pure exploration (round-robin) wastes pulls on known-bad arms. Bandit algorithms balance the two, and performance is measured by regret: total reward lost versus an oracle that always pulled the best arm. Good algorithms achieve O(log T) regret — exploration naturally dies out as certainty grows.",
      "Three canonical strategies race in the viz. ε-greedy: explore randomly ε of the time, forever — simple, but regret grows linearly because it never stops wasting ε pulls. UCB (upper confidence bound): pull the arm with highest mean + √(2 ln t / n) — optimism in the face of uncertainty; rarely-pulled arms get a big bonus until proven bad. Thompson sampling: maintain a Beta posterior per arm, sample one plausible payout from each, pull the argmax — probability matching, and empirically the strongest of the three.",
      "Re-run the race: winners vary by seed, but ε-greedy's regret line keeps climbing at a constant slope while UCB/Thompson flatten. Set ε=0 and watch it sometimes converge to the wrong arm permanently — the explore/exploit dilemma in one slider.",
    ],
    dryRun: [
      "Arms pay with p = [0.25, 0.45, 0.62, 0.55, 0.35]; best is arm 3 (0.62). Oracle earns 0.62/pull; pulling arm 2 costs regret 0.62−0.45=0.17 per pull in expectation.",
      "UCB at t=200: an arm tried 100× with mean 0.60 gets bonus √(2·ln200/100)=0.33, score 0.93. An arm tried only 20× with mean 0.45 gets bonus √(2·ln200/20)=0.73, score 1.18 — UCB pulls the uncertain arm despite its lower mean. As n grows the bonus shrinks (n=1000 → ≈0.12) and exploitation takes over.",
      "Thompson: arm with 60 wins / 100 pulls has posterior Beta(61, 41), mean 0.60, sd ≈ 0.048. Sampling might draw 0.66 (optimistic) or 0.54 — it gets pulled roughly in proportion to P(it's actually best).",
      "ε-greedy ε=0.1 over 600 pulls: ~60 random pulls, average regret per random pull ≈ 0.62 − mean(p)=0.62−0.444=0.176 → ≈10.6 regret from exploration alone, growing forever.",
      "Contextual bandits add features (which headline for this user segment?) via LinUCB / neural bandits — the bridge between bandits and full RL, and the workhorse of recommendation and ad systems.",
    ],
    math: [
      "Regret R(T) = T·μ* − Σₜ μ_{aₜ}  (expected reward lost vs best arm)",
      "ε-greedy: exploit argmax μ̂ w.p. 1−ε, uniform random w.p. ε → regret Θ(εT)",
      "UCB: aₜ = argmax [ μ̂ₐ + √(2 ln t / nₐ) ] → regret O(log T)",
      "Thompson: θₐ ~ Beta(winsₐ+1, lossesₐ+1); pull argmax θₐ → regret O(log T), best constants",
      "Lower bound: any algorithm suffers Ω(log T) regret — you must pay to learn",
    ],
    code: `import numpy as np
rng = np.random.default_rng(0)
true_p = np.array([0.25, 0.45, 0.62, 0.55, 0.35])

# Thompson sampling
wins = np.zeros(5); losses = np.zeros(5)
for t in range(600):
    theta = rng.beta(wins + 1, losses + 1)   # sample each posterior
    arm = theta.argmax()
    reward = rng.random() < true_p[arm]
    wins[arm] += reward; losses[arm] += 1 - reward
print("pulls per arm:", wins + losses)`,
    example: "A/B testing's smarter sibling: instead of 50/50 traffic for two weeks then ship the winner, a bandit shifts traffic toward the better headline/pricing/offer as evidence accumulates — most users see the winner during the experiment itself. Netflix artwork selection, ad allocation, and clinical trial arm assignment all run bandit logic.",
    mistakes: [
      "Using a bandit when you need a clean causal estimate: bandit allocation is adaptive, so naive comparisons of arm means are biased. If the goal is inference (ship/no-ship with p-value), run a proper A/B test or use bandit-aware estimators.",
      "Ignoring non-stationarity: payout probabilities drift (novelty effects, seasonality). Vanilla UCB/Thompson posteriors get overconfident; use discounting or sliding windows.",
      "Reward delay: conversions arrive days later, so posteriors update on stale data and the bandit over-explores. Model delay or use proxy rewards carefully.",
      "ε fixed forever in production: decay ε over time, or switch to UCB/Thompson whose exploration self-extinguishes.",
    ],
    interview: [
      { q: "Bandit vs A/B test — when each?", a: "A/B test when you need an unbiased effect estimate and a defensible ship decision. Bandit when the goal is cumulative reward during learning (many arms, ongoing allocation, low cost of a wrong pull) and no clean inference is required." },
      { q: "Why does Thompson sampling explore the right amount automatically?", a: "It pulls each arm with probability equal to the posterior probability that arm is best. Uncertain arms have wide posteriors, so they occasionally sample high and get tried; as data concentrates the posterior, exploration fades without a schedule." },
    ],
    quiz: { q: "ε-greedy with fixed ε=0.1 has regret that grows…", options: ["Logarithmically", "Linearly — it explores 10% forever", "Not at all after convergence", "Exponentially"], answer: 1, why: "A constant fraction of pulls is random, each costing constant expected regret: Θ(εT). UCB/Thompson achieve O(log T)." },
  },
  "ml-genetic-algorithms": {
    id: "ml-genetic-algorithms",
    aliases: ["ai-genetic-algorithm"],
    tagline: "Optimization by evolution: selection, crossover, and mutation search without gradients — only a fitness score.",
    intuition: [
      "A genetic algorithm (GA) maintains a population of candidate solutions (genomes — bitstrings, permutations, parameter vectors). Each generation: evaluate fitness, select parents biased toward the fit (tournament/rank/roulette), splice pairs via crossover, flip random bits via mutation, and replace the population (often keeping the elite few untouched). Over generations, good building blocks — partial solutions that raise fitness — spread and recombine. No gradient, no continuity assumptions: fitness can be a simulator, a game score, or a black-box experiment.",
      "The viz maximizes a multimodal f(x) with x encoded in 14 bits. Watch the population (dots) first spread across peaks, then concentrate on the global one. Diversity is the fuel: crossover only helps if parents differ; mutation is the only source of truly new genetic material. Too much selection pressure → premature convergence on a local peak; too much mutation → random search.",
      "GAs shine where gradients don't exist or the space is combinatorial: scheduling, routing, antenna design (NASA evolved one), hyperparameter/architecture search, and evolving game agents. Their modern cousins — evolution strategies (ES), CMA-ES, genetic programming — power much of black-box optimization, including OpenAI's ES for RL and quality-diversity algorithms.",
    ],
    dryRun: [
      "Genome 14 bits → x = bits_value / 16383 × 10. E.g. 10110000000000₂ = 11264 → x = 6.87. Fitness f(x) = sin(2.2x) + 0.6·sin(5.1x+1) + x/6.",
      "Generation 0: 28 random genomes scattered over [0,10]; best fitness maybe ~1.2 near a local peak.",
      "Tournament selection: draw 3 random individuals, keep the fittest as a parent. Repeat for parent 2. Fitter genomes win more tournaments but weak ones occasionally reproduce — diversity preserved.",
      "Crossover at a random cut: parent A 10110|000000000, parent B 01101|111000111 → child 10110111000111. The child inherits A's high bits (coarse location) and B's low bits (fine detail) — building-block recombination.",
      "Mutation flips each bit with p=0.02 (~0.28 flips/child). Elites (top 2) copy unchanged, so best fitness never decreases. By generation ~20–40 the population typically clusters on the global peak (x≈6.3, f≈2.61 in the viz).",
    ],
    math: [
      "Genome g ∈ {0,1}ᴸ (or real/permutation encoding); fitness F(g) to maximize",
      "Tournament selection: parent = argmax F over k random individuals (k = pressure)",
      "Crossover: child = A[:cut] + B[cut:]  (single-point; uniform crossover mixes per-bit)",
      "Mutation: flip each bit w.p. p_m (rule of thumb p_m ≈ 1/L)",
      "Schema theorem intuition: short, fit building blocks grow exponentially in the population",
    ],
    code: `import random

def fitness(bits):
    x = int("".join(map(str, bits)), 2) / (2**14 - 1) * 10
    import math
    return math.sin(2.2*x) + 0.6*math.sin(5.1*x + 1) + x/6

pop = [[random.randint(0, 1) for _ in range(14)] for _ in range(28)]
for gen in range(50):
    pop.sort(key=fitness, reverse=True)
    nxt = pop[:2]                                   # elitism
    while len(nxt) < 28:
        def tourney(): return max(random.sample(pop, 3), key=fitness)
        a, b = tourney(), tourney()
        cut = random.randint(1, 12)
        child = a[:cut] + b[cut:]
        child = [1 - bit if random.random() < 0.02 else bit for bit in child]
        nxt.append(child)
    pop = nxt
print("best fitness:", fitness(max(pop, key=fitness)))`,
    example: "NASA's ST5 spacecraft antenna was evolved by a GA — an asymmetric shape no engineer would draw, outperforming hand designs. GAs also tune trading strategies, job-shop schedules, and neural architectures (early NAS). When fitness evaluation is expensive, surrogate-assisted evolution fits a model (often a GP!) to pre-screen candidates.",
    mistakes: [
      "Fitness function misspecification (Goodhart): evolve a robot to 'move fast' and it falls over and slides; evolve summarizers for ROUGE and they stuff keywords. The GA optimizes exactly what you wrote, not what you meant.",
      "Premature convergence: population collapses to one peak early, crossover becomes cloning. Counter with higher mutation, larger population, niching/crowding, or restarts.",
      "Encoding mismatch: binary encoding of continuous variables creates Hamming cliffs (0111→1000 is one step in x, four flips). Gray codes or real-valued genomes with Gaussian mutation (ES/CMA-ES) suit continuous problems.",
      "Comparing GA to gradient descent on differentiable problems: gradients carry vastly more information per evaluation. GA is for black-box/combinatorial/non-differentiable fitness.",
    ],
    interview: [
      { q: "GA vs simulated annealing vs random search?", a: "Random search: no memory. SA: single trajectory, accepts worse moves with cooling probability. GA: population + recombination — crossover can combine partial solutions from different lineages, which single-trajectory methods can't. GA wins when building blocks compose; SA/ES often win on smooth continuous spaces." },
      { q: "How do you set mutation rate and population size?", a: "p_m ≈ 1/L (one flip per child on average) is the classic default; population scales with problem difficulty (tens to thousands) — bigger populations preserve diversity but cost evaluations. Tune by watching diversity (σ of population) and best-fitness curves." },
    ],
    quiz: { q: "Crossover's main advantage over mutation-only search is…", options: ["It guarantees the global optimum", "Combining good partial solutions (building blocks) from two parents", "It needs no fitness function", "It reduces population size"], answer: 1, why: "Recombination assembles sub-solutions discovered in parallel lineages — the GA's edge over hill-climbing." },
  },
  "ai-flashattention": {
    id: "ai-flashattention",
    aliases: [],
    tagline: "Exact attention that never materializes the N×N matrix — tiling + online softmax trades recomputation for memory traffic.",
    intuition: [
      "Attention computes S = QKᵀ (N×N), softmaxes rows into P, then outputs PV. The FLOPs are fine; the problem is memory traffic. A GPU's tensor cores can do ~1000 TFLOPS but HBM feeds ~3 TB/s, so writing S and P to HBM and reading them back leaves compute idle — attention is IO-bound, not FLOP-bound. At N=8192, S alone is 67M entries = 134 MB in fp16, per head, per layer, written and read multiple times.",
      "FlashAttention (Dao et al.) restructures the computation around the memory hierarchy: load a tile of Q into fast on-chip SRAM, stream tiles of K and V past it, and maintain the output incrementally. The obstacle is softmax, which needs the full row max and sum before normalizing. Online softmax solves it: track running max m and running sum ℓ; when a new tile raises the max, rescale the partial output by exp(m_old − m_new). Mathematically exact — same result as naive attention, bit-for-bit up to floating-point order.",
      "Result: memory O(N) instead of O(N²), and HBM traffic cut several-fold (drag N in the viz — the gap widens quadratically). Backward pass recomputes attention tiles from stored row statistics instead of storing P — recomputation is cheaper than HBM round-trips. FlashAttention-2/3 add better parallelism and Hopper-specific pipelining; the IO-aware principle is unchanged and now standard in every serious LLM stack (PyTorch SDPA dispatches to it).",
    ],
    dryRun: [
      "N=8192, head dim d=64, fp16. Naive: S is 8192² = 67.1M entries = 134 MB. Write S, read S (softmax), write P, read P (×V): ≈4×134 = 537 MB traffic per head-layer, plus Q/K/V/O (~4 MB).",
      "Flash with 128-row Q tiles: 64 Q-blocks; for each, stream all K,V (2×8192×64×2B = 2 MB) → 64×2 = 128 MB + Q/O traffic ≈ 138 MB total. ~3.9× less traffic (the viz model), and no 134 MB matrix ever exists.",
      "Online softmax on one row, tiles arriving: tile 1 scores [1, 3] → m=3, ℓ=exp(1−3)+exp(3−3)=0.135+1=1.135, partial output accumulates exp(s−3)·v.",
      "Tile 2 scores [5, 2]: new max m=5. Rescale: ℓ ← 1.135×exp(3−5) + exp(5−5)+exp(2−5) = 1.135×0.135 + 1 + 0.050 = 1.203. Partial output rescaled by exp(3−5)=0.135 likewise, then add tile-2 contributions.",
      "Final: divide partial output by ℓ. Identical to softmax over [1,3,5,2] computed all at once — the rescaling identity exp(s−m_old)·exp(m_old−m_new) = exp(s−m_new) makes it exact.",
    ],
    math: [
      "Attention: O = softmax(QKᵀ/√d)·V — FLOPs Θ(N²d), naive HBM traffic Θ(N² + Nd)",
      "Flash traffic: Θ(N²d²/M) where M = SRAM size — larger SRAM, fewer re-reads",
      "Online softmax: m_new = max(m_old, max(tile)); ℓ ← ℓ·e^(m_old−m_new) + Σ e^(s−m_new)",
      "Memory: O(N) — store Q,K,V,O + per-row (m, ℓ) statistics for backward recomputation",
      "Causal masking skips fully-masked tiles: ~half the blocks never computed",
    ],
    code: `import torch
import torch.nn.functional as F

# PyTorch SDPA dispatches to FlashAttention on supported GPUs/dtypes
q = torch.randn(2, 32, 8192, 64, device="cuda", dtype=torch.float16)
k = torch.randn_like(q); v = torch.randn_like(q)
with torch.backends.cuda.sdp_kernel(enable_flash=True,
                                    enable_math=False,
                                    enable_mem_efficient=False):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(out.shape)  # (2, 32, 8192, 64) — no 8192x8192 tensor ever allocated`,
    example: "FlashAttention is why 128k–1M context windows became practical: naive attention memory at N=128k is 128k²×2B = 32 GB per head — impossible; Flash needs only Q/K/V/O. Every major training/inference stack (PyTorch SDPA, vLLM, TensorRT-LLM) uses it or its descendants by default.",
    mistakes: [
      "Calling FlashAttention an approximation: it is exact. Approximations (Linformer, Performer, sliding-window) change the math; Flash changes only the memory schedule. (Sparse variants like sliding-window can also use Flash kernels.)",
      "Expecting speedup at tiny N: at N=512 the S matrix is 0.5 MB and fits cache; tiling overhead can make Flash slower. Gains grow with N.",
      "Forgetting dtype/head-dim constraints: Flash kernels need fp16/bf16 (fp32 falls back to math path) and head dims ≤256, multiples of 8. Silent fallback to the slow path is a classic production bug — check the dispatched backend.",
      "Thinking it reduces FLOPs: FLOPs are the same (slightly more with recomputation). It reduces HBM traffic; if your workload is compute-bound (huge batch, short seq), gains shrink.",
    ],
    interview: [
      { q: "Why is naive attention memory-bound, and what does FlashAttention actually optimize?", a: "The N×N score/probability matrices are written to and read from HBM repeatedly; arithmetic intensity is low vs tensor-core throughput. Flash tiles Q/K/V through SRAM with online softmax so S/P never materialize in HBM — same FLOPs, far less IO, O(N) memory." },
      { q: "How does online softmax stay exact?", a: "Maintain running row max m and sum ℓ. When a tile raises the max, multiply accumulated ℓ and partial output by exp(m_old − m_new) before adding the tile's contributions. The exponentials telescope to the same normalization as full-row softmax." },
    ],
    quiz: { q: "FlashAttention's memory complexity in sequence length N is…", options: ["O(N²)", "O(N)", "O(N log N)", "O(1)"], answer: 1, why: "Only Q, K, V, O and per-row softmax statistics are stored — linear in N. The N×N matrix exists only as SRAM tiles." },
  },
  "ai-pagedattention-vllm": {
    id: "ai-pagedattention-vllm",
    aliases: [],
    tagline: "Virtual memory for the KV cache: fixed-size blocks, a block table per request, and prefix sharing — vLLM's 2–4× throughput.",
    intuition: [
      "LLM serving memory is dominated by the KV cache, and requests have unpredictable lengths. Classic serving preallocated contiguous max-length space per request: reserve 1024 slots, use 96, waste 90% — plus external fragmentation as requests finish and leave unusable holes. GPU memory sat mostly empty while requests queued. vLLM's PagedAttention borrows the OS solution: divide KV cache into fixed-size blocks (e.g. 16 tokens), give each request a block table mapping logical positions to physical blocks, allocate blocks on demand as generation proceeds.",
      "Waste collapses to at most one partially-filled block per request (internal fragmentation < block size). Non-contiguous physical blocks are fine because the attention kernel gathers via the block table. Two bonuses fall out: prefix sharing — requests with the same system prompt point at the same physical blocks, copy-on-write when they diverge — and cheap beam search / parallel sampling, where branches share prefix blocks until they split.",
      "In the viz, six requests reserve 6,144 contiguous slots but use 2,602 tokens (58% waste). Paged at 16 tokens/block they need 2,624 slots; sharing the 180-token system prompt across three requests drops it to 2,240 — ≈2.7× more requests fit in the same memory. Combined with continuous batching (admit/finish requests every step, not per batch), vLLM reported 2–4× throughput over prior serving systems at equal latency.",
    ],
    dryRun: [
      "Requests (tokens): A=412, B=96, C=1020, D=230, E=64, F=780. Max length 1024 → contiguous reserve 6×1024 = 6,144 slots; used 2,602; waste 58%.",
      "Paged, block=16: blocks = ⌈412/16⌉+⌈96/16⌉+⌈1020/16⌉+⌈230/16⌉+⌈64/16⌉+⌈780/16⌉ = 26+6+64+15+4+49 = 164 blocks = 2,624 slots. Internal waste: 22 slots (<1%).",
      "A, C, F share a 180-token system prompt = ⌈180/16⌉ = 12 blocks. One physical copy instead of three saves 2×12×16 = 384 slots → 2,240 total.",
      "Generation: request B generates token 97 → its 7th block (tokens 97–112) allocates from the free pool in O(1). B finishes → its blocks return to the pool instantly, no fragmentation.",
      "Block table example: logical blocks [0,1,2] → physical [57, 3, 91]. The attention kernel reads K/V by gathering blocks 57, 3, 91 — one extra indirection, negligible vs the memory saved.",
    ],
    math: [
      "Contiguous waste: 1 − used/(requests × max_len) — typically 60–80% in old systems",
      "Paged waste ≤ (block_size − 1) tokens per request (internal fragmentation only)",
      "Blocks per request = ⌈seq_len / block_size⌉; block table: logical → physical block id",
      "Prefix sharing: shared blocks refcounted, copy-on-write on divergence (fork)",
      "Throughput gain ≈ memory saved × continuous batching keeping the GPU saturated",
    ],
    code: `# vLLM serving with PagedAttention (default engine)
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-3.1-8B-Instruct",
          gpu_memory_utilization=0.92,   # KV blocks fill the rest
          enable_prefix_caching=True)    # shared-prefix block reuse
outs = llm.generate(
    ["Explain KV cache in one line."] * 100,   # shared prefix blocks
    SamplingParams(temperature=0.7, max_tokens=128))
print(outs[0].outputs[0].text)`,
    example: "vLLM (UC Berkeley, 2023) became the default open-source LLM serving engine largely on PagedAttention + continuous batching; TensorRT-LLM, SGLang (radix-tree prefix sharing), and llama.cpp adopted the same paging idea. If you've used a fast open-model API, paged KV blocks were almost certainly underneath.",
    mistakes: [
      "Block size too large: internal waste grows (64-token blocks waste up to 63 slots/request) and prefix sharing granularity coarsens. Too small: block tables and kernel gather overhead grow. 16 is the common sweet spot.",
      "Confusing PagedAttention with FlashAttention: Flash optimizes attention compute IO within a request; Paged optimizes KV memory allocation across requests. Production kernels combine both (paged FlashAttention).",
      "Assuming prefix sharing is automatic across users: it needs identical token prefixes (same system prompt/template) and raises cache-timing side-channel questions in multi-tenant settings — some providers isolate caches per tenant.",
      "Ignoring preemption: when blocks run out mid-generation, vLLM preempts (recomputes or swaps) low-priority requests. Capacity planning still matters; paging raises the ceiling, it doesn't remove it.",
    ],
    interview: [
      { q: "What problem does PagedAttention solve, in OS terms?", a: "KV cache fragmentation. Contiguous max-length preallocation wastes most GPU memory (internal + external fragmentation), capping batch size. Paging into fixed blocks with per-request block tables — exactly virtual memory — cuts waste to under one block per request and enables block sharing." },
      { q: "Why does more memory efficiency become throughput?", a: "Decode is memory-bandwidth-bound and batch size is capped by KV memory. Fitting 2–3× more concurrent requests means each weight load from HBM serves 2–3× more tokens — throughput scales with batch until compute saturates." },
    ],
    quiz: { q: "With 16-token blocks, max KV waste per request from internal fragmentation is…", options: ["50% of its length", "15 tokens", "1024 tokens", "Zero"], answer: 1, why: "Only the last block can be partial: at most block_size−1 = 15 unused slots, regardless of sequence length." },
  },
  "ai-distributed-training-data-tensor-pipeline-parallel": {
    id: "ai-distributed-training-data-tensor-pipeline-parallel",
    aliases: [],
    tagline: "One GPU holds neither the model nor the optimizer state — shard data, layers, depth, and state across thousands of GPUs.",
    intuition: [
      "Training state dwarfs the model: Adam mixed precision keeps fp16 params (2 B) + fp16 grads (2 B) + fp32 master weights (4 B) + Adam moments m, v (8 B) = 16 bytes/param. A 70B model needs 1,120 GB of state — fourteen 80 GB H100s just to hold it, before activations. Distributed training splits this burden along four axes. Data parallelism (DP): replicate model, split batches, all-reduce gradients. Tensor parallelism (TP): split individual layers' matrices across GPUs (Megatron) — heavy communication, needs NVLink, usually within a node. Pipeline parallelism (PP): split layers into stages across GPUs — activations flow stage to stage, with bubble idle time mitigated by micro-batching (GPipe/1F1B).",
      "ZeRO (DeepSpeed) / FSDP (PyTorch) fix DP's replication waste by sharding the state itself across DP ranks: stage 1 shards optimizer state, stage 2 +gradients, stage 3 +parameters, gathering each layer's shards just-in-time for compute and releasing after. Memory per GPU falls ~linearly with GPU count; communication stays comparable to DP's all-reduce (all-gather + reduce-scatter).",
      "Drag the viz: 70B on 64 GPUs — plain DP needs 1,120 GB/GPU (impossible), ZeRO-1 still 293 GB, ZeRO-3 just 17.5 GB, leaving room for activations. Real frontier runs combine all axes (3D parallelism + ZeRO): TP=8 within node, PP across nodes, DP/FSDP over the rest — chosen so communication volume matches interconnect bandwidth at each level.",
    ],
    dryRun: [
      "70B params, Adam mixed precision: state = 70×10⁹ × 16 B = 1,120 GB. One H100: 80 GB. Plain data parallelism replicates all of it per GPU — dead on arrival.",
      "ZeRO-1 (shard optimizer 12 B/param over 64 GPUs): params 140 + grads 140 + optimizer 840/64=13.1 → 293 GB/GPU. Still too much.",
      "ZeRO-2 (+shard grads): 140 + (140+840)/64 = 140 + 15.3 = 155 GB/GPU. Still too much.",
      "ZeRO-3/FSDP (shard everything): 1,120/64 = 17.5 GB/GPU. Fits with room for activations (managed further by gradient checkpointing: recompute activations in backward instead of storing).",
      "Communication check: ZeRO-3 all-gathers params per layer in forward and backward + reduce-scatters grads ≈ 3× parameter volume per step vs DP's 2× (all-reduce) — modest overhead for a 64× memory cut. TP by contrast communicates activations every layer, hence NVLink-only.",
    ],
    math: [
      "Adam mixed-precision state = 16 bytes/param (2 fp16 w + 2 fp16 g + 4 fp32 master + 4 m + 4 v)",
      "ZeRO-1: 4 + 12/N_d bytes/param per GPU; ZeRO-2: 2 + 14/N_d; ZeRO-3: 16/N_d",
      "DP communication: all-reduce grads = 2·(N_d−1)/N_d × model size per step (ring)",
      "TP: split column/row-parallel linears; all-reduce activations 2× per layer — NVLink territory",
      "PP bubble fraction ≈ (stages−1)/(microbatches+stages−1) — more microbatches, less bubble",
    ],
    code: `# PyTorch FSDP (ZeRO-3 equivalent) sketch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
import functools

model = FSDP(model,
             auto_wrap_policy=functools.partial(
                 transformer_auto_wrap_policy,
                 transformer_layer_cls={DecoderLayer}),
             mixed_precision=bf16_policy)   # params/grads/optim sharded
# train as usual: all-gather per layer is handled by hooks
loss = model(batch).loss; loss.backward(); optimizer.step()`,
    example: "Llama-3 405B trained on ~16k H100s with TP/PP/DP 3D parallelism; GPT-4-class runs use the same recipe at larger scale. The practical skill is the memory math: given model size, GPU count, and interconnect, choose shard degrees so state fits and communication hides behind compute — the viz sliders are that calculation.",
    mistakes: [
      "Counting only parameters: '70B × 2 bytes = 140 GB, two H100s' forgets grads + optimizer (8× more). The 16 B/param rule is the interview-grade number.",
      "Tensor parallelism across nodes: TP all-reduces activations every layer; over InfiniBand/Ethernet it strangles. TP within NVLink domain (≤8), PP/DP across nodes.",
      "Pipeline bubble blindness: PP with few microbatches idles GPUs (stages−1)/(microbatches+stages−1) of the time. Interleaved schedules (virtual stages) shrink it.",
      "Scaling DP without scaling batch/LR: more DP ranks = bigger global batch; without LR warmup/scaling rules, loss curves degrade. Weak vs strong scaling is a training-dynamics choice, not just systems.",
    ],
    interview: [
      { q: "ZeRO-3 vs tensor parallelism — both shard parameters, difference?", a: "ZeRO-3 shards parameters across data-parallel ranks and all-gathers them per layer for compute — each GPU still computes full layers on its data shard. TP splits the computation itself: each GPU computes part of every layer for all data, all-reducing activations. ZeRO communicates weights; TP communicates activations, far more often — hence TP stays on NVLink." },
      { q: "How much memory to train a 13B model with Adam, and how would you fit it on 8×80GB?", a: "13B×16B = 208 GB state. Plain DP: 208 GB/GPU, no. ZeRO-3/FSDP over 8 GPUs: 26 GB/GPU for state, leaving ~54 GB for activations — comfortable with checkpointing. No TP/PP needed at this scale." },
    ],
    quiz: { q: "Adam mixed-precision training state per parameter is about…", options: ["2 bytes", "4 bytes", "16 bytes", "64 bytes"], answer: 2, why: "fp16 weights 2 + fp16 grads 2 + fp32 master 4 + Adam m 4 + v 4 = 16 B/param — 8× the fp16 weight size." },
  },
  "ai-gpu-cuda-basics-for-ai": {
    id: "ai-gpu-cuda-basics-for-ai",
    aliases: [],
    tagline: "SMs, warps, tensor cores, and the memory hierarchy — why matmul flies, elementwise crawls, and batching is everything.",
    intuition: [
      "A GPU is a throughput machine: ~100+ streaming multiprocessors (SMs), each executing many thread blocks; threads run in warps of 32 in lockstep (SIMT). CUDA exposes this as grids of blocks of threads — you launch a kernel, the hardware schedules blocks onto SMs, and occupancy (enough warps to hide latency) is the game. Tensor cores are specialized units doing small matrix-multiply-accumulate (e.g. 16×16×16) per clock — they are why fp16/bf16 matmul hits ~1000 TFLOPS on an H100 while fp32 CUDA cores manage ~60.",
      "The memory hierarchy decides real speed: registers (per-thread, fastest) → shared memory/SRAM (~256 KB/SM, programmer-managed) → L2 cache → HBM (80 GB, ~3 TB/s on H100). The roofline model ties it together: attainable performance = min(peak FLOPS, arithmetic intensity × bandwidth). Intensity = FLOPs per byte moved. Matmul reuses each loaded value O(M) times — intensity grows with matrix size, compute-bound at scale. Elementwise ops (norms, activations, residual adds) touch each byte once — intensity ~0.17 FLOP/byte, hopelessly bandwidth-bound, running at <1% of peak FLOPS.",
      "This explains half of LLM systems engineering: kernel fusion (do norm+activation+residual in one HBM pass), FlashAttention (keep tiles in SRAM), quantization (fewer bytes per weight), and batching (decode at batch 1 reads all weights for one token — intensity ~1; batch 64 amortizes the same weight read over 64 tokens). Drag M in the viz: small matmuls are bandwidth-bound too.",
    ],
    dryRun: [
      "H100 reference: ~989 TFLOPS fp16 tensor, 3.35 TB/s HBM. Ridge point = 989/3.35 ≈ 295 FLOP/byte — intensity above this is compute-bound, below is bandwidth-bound.",
      "Matmul 4096³: FLOPs = 2M³ = 137 GFLOP… precisely 2×4096³ = 137.4×10⁹. Bytes (ideal tiling): read A, B, write C = 3M²×2B = 100 MB. Intensity = 137.4e9/100e6 ≈ 1,365 FLOP/byte ≫ 295 → compute-bound, near peak TFLOPS.",
      "Elementwise add 4096²: FLOPs = 16.8M, bytes = 3×16.8M×2 = 100 MB. Intensity = 0.17. Attainable = 0.17×3.35 TB/s ≈ 0.56 TFLOPS — 0.06% of peak. The GPU is a very expensive memory copier here.",
      "Matmul 256³: intensity = M/3 ≈ 85 < 295 → bandwidth-bound. Small matrices underuse tensor cores; batching many small matmuls (batched GEMM) or fusing fixes it.",
      "LLM decode, 70B fp16, batch 1: each token reads 140 GB of weights, ~140 GFLOP of compute → intensity ~1 FLOP/byte, time ≥ 140 GB / 3.35 TB/s ≈ 42 ms/token from bandwidth alone. Batch 32: same weight read, 32× tokens → ~32× throughput until compute binds. This is the entire economics of inference serving.",
    ],
    math: [
      "Roofline: attainable FLOPS = min(peak FLOPS, intensity × HBM bandwidth)",
      "Arithmetic intensity I = FLOPs / bytes moved; ridge point I* = peak / bandwidth",
      "Matmul M³: I ≈ M/3 (fp16, ideal tiling) — grows with size; elementwise: I ≈ 1/6",
      "Warp = 32 threads SIMT; divergent branches serialize within a warp",
      "Occupancy: resident warps/SM hide memory latency — too few warps, SMs stall on HBM",
    ],
    code: `import torch, time
# Feel the roofline: matmul vs elementwise at the same byte volume
a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
b = torch.randn_like(a)
for name, fn in [("matmul", lambda: a @ b), ("add", lambda: a + b)]:
    fn(); torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50): fn()
    torch.cuda.synchronize()
    print(name, f"{(time.time()-t0)/50*1000:.2f} ms/iter")
# matmul does 4096x more FLOPs in comparable time — bandwidth rules`,
    example: "Every LLM optimization maps to the roofline: quantization (INT8/FP8) halves bytes → decode ~2× faster; speculative decoding verifies K tokens per weight read; continuous batching raises batch to amortize weights; FlashAttention raises attention's intensity via SRAM tiling. Interviewers love asking 'why is decode slow and prefill fast?' — prefill is big matmuls (compute-bound), decode is weight streaming (bandwidth-bound).",
    mistakes: [
      "Quoting peak TFLOPS as expected performance: peak needs large fp16/bf16 matmuls saturating tensor cores. Most real kernels (norms, softmax, sampling) are bandwidth-bound at <5% of peak.",
      "Ignoring launch overhead and synchronization: thousands of tiny kernels (5 µs launch each) or .item()/.cpu() syncs in the loop can dominate. CUDA graphs and fusion exist for this.",
      "Uncoalesced memory access: threads in a warp should read consecutive addresses so one transaction serves all 32. Strided/transposed access patterns can waste 10–30× bandwidth.",
      "fp32 by default: training/inference in fp32 forfeits tensor cores and doubles bytes. bf16 mixed precision is the default for a reason (keep fp32 master weights/optimizer for stability).",
    ],
    interview: [
      { q: "Why is LLM decode memory-bound but prefill compute-bound?", a: "Prefill processes the whole prompt as large matmuls — high arithmetic intensity, tensor cores saturated. Decode generates one token per step: all weights stream from HBM for a matrix-vector product, intensity ~1 FLOP/byte. Batching/speculation raise decode intensity; nothing raises it at batch 1." },
      { q: "What is a warp and why does branch divergence hurt?", a: "32 threads executing the same instruction in lockstep (SIMT). If threads in a warp take different branches, both paths execute serially with masking — up to 32× slowdown in the worst case. Structure code so warps branch uniformly." },
    ],
    quiz: { q: "An operation with arithmetic intensity 10 FLOP/byte on a GPU with ridge point 295 is…", options: ["Compute-bound", "Memory-bandwidth-bound", "Launch-bound always", "At peak FLOPS"], answer: 1, why: "Intensity below the ridge point means bandwidth caps performance at intensity × bandwidth, far under peak FLOPS." },
  },
  "ai-training-data-curation-deduplication": {
    id: "ai-training-data-curation-deduplication",
    aliases: [],
    tagline: "Trillions of raw web tokens in, a few trillion good ones out — dedup, quality filtering, and decontamination decide model quality.",
    intuition: [
      "Frontier models are trained on curated subsets of web crawls (Common Crawl is petabytes; usable text after extraction is tens of trillions of tokens). The curation pipeline is where much of the quality is won: language ID and boilerplate removal, exact + near deduplication, quality filtering, toxicity/PII removal, and decontamination against eval benchmarks. Chinchilla scaling says compute-optimal training needs ~20 tokens/param — but only if tokens are good; repeated or junk tokens have sharply diminishing value.",
      "Deduplication uses hashing at scale: exact substring dedup (suffix arrays) and near-dup detection via MinHash/LSH over n-gram shingles — documents with high Jaccard similarity cluster together, keep one. Dedup prevents wasting compute re-reading the same boilerplate, reduces memorization/regurgitation, and measurably improves loss (Lee et al.: deduped training reaches same perplexity with far fewer steps). Quality filtering trains a classifier to distinguish curated text (Wikipedia, books, high-karma posts) from raw crawl — fastText in GPT-3/Phi-style pipelines, LLM-scored educational value in FineWeb-Edu — and keeps the top slice.",
      "Decontamination removes training documents overlapping benchmark test sets (n-gram overlap vs MMLU/GSM8K/etc.) so evals measure generalization, not memorization — a live integrity issue as models train on ever more of the web. The viz funnel: 15T raw tokens → ~5T after dedup+quality at default strictness. Push both sliders to max and the pool drops under an epoch for a 1T-token run — quality per token vs quantity/repetition is the real tradeoff, tuned with small proxy-model ablations.",
    ],
    dryRun: [
      "Raw crawl text: 15T tokens (viz). Dedup at strictness 0.7 removes 0.55×0.7 ≈ 39% → 9.2T. The web is mostly copies: nav bars, cookie notices, syndicated articles, SEO farms.",
      "Quality filter at 0.6 removes another 45% of the remainder → 5.1T. Kept: coherent, informative text; dropped: lorem ipsum, keyword stuffing, machine-generated sludge.",
      "Decontamination removes ~1.5% more (benchmark overlaps) → ≈5.0T final. A 1T-token training run uses 0.2 epochs — fresh tokens throughout, no repetition penalty.",
      "MinHash intuition: hash each document's 5-gram shingles with k hash functions, keep minima as a signature; P(signature match) = Jaccard similarity of shingle sets. LSH banding finds near-dup pairs without O(n²) comparisons.",
      "Quality classifier: positives = Wikipedia/books, negatives = raw crawl. Score every doc, keep top ~10–30%. Phi-1's 'textbook quality' filtering showed small models on curated data beating larger ones on raw data — data quality as a scaling axis.",
    ],
    math: [
      "Jaccard similarity J(A,B) = |A∩B|/|A∪B| over n-gram shingle sets; MinHash estimates J from signature matches",
      "Chinchilla: compute-optimal tokens ≈ 20 × params — quality tokens; repeats count less (Muennighoff: ~4 epochs nearly free, then steep decay)",
      "Quality filter: keep doc if P(curated-like | doc) > τ — τ trades pool size vs mean quality",
      "Decontamination: drop docs sharing ≥13-gram (typical) with any benchmark test item",
      "Data-constrained scaling: loss improves with unique tokens; repetition has diminishing returns",
    ],
    code: `# Sketch: MinHash near-dedup + quality filter (datatrove-style pipeline)
from datatrove.pipeline.dedup import MinhashDedupSignature, MinhashDedupFilter
from datatrove.pipeline.filters import GopherQualityFilter, LanguageFilter
from datatrove.pipeline.readers import WarcReader
from datatrove.pipeline.writers import JsonlWriter

pipeline = [
    WarcReader("s3://commoncrawl/..."),          # raw crawl
    LanguageFilter(languages=["en"]),
    GopherQualityFilter(),                        # heuristics: length, symbol ratios
    MinhashDedupSignature(),                      # near-dup signatures
    # ... cluster + MinhashDedupFilter keeps one per cluster
    JsonlWriter("s3://my-bucket/curated/"),
]`,
    example: "FineWeb (Hugging Face, 2024) open-sourced the full recipe: 15T tokens from 96 Common Crawl dumps, deduped and quality-filtered, with ablations showing each stage's gain; FineWeb-Edu's LLM-scored educational filter made small models markedly better at benchmarks. Llama 3's report similarly credits aggressive curation + synthetic data. 'Data is the moat' is mostly this pipeline.",
    mistakes: [
      "Deduping only exact matches: near-dups (same article, different ads/timestamps) dominate. MinHash/LSH near-dedup is where the win is; exact-only leaves most redundancy.",
      "Quality classifier bias: trained on Wikipedia-vs-crawl, it favors formal English prose and penalizes dialects, code-switching, and non-English text. Audit what the filter removes, per language/domain.",
      "Over-filtering into scarcity: keep 2% of crawl and a big run repeats it 10+ epochs — repetition decay and memorization erase the quality gain. Size the pool to the token budget.",
      "Skipping decontamination (or doing it only for famous benchmarks): contaminated evals inflate scores and mislead model selection. Check n-gram overlap against every eval you report.",
    ],
    interview: [
      { q: "Why does deduplication improve training beyond saving compute?", a: "Repeated text gets memorized (privacy/regurgitation risk) and effectively upweights duplicated content, skewing the distribution. Deduped data reaches target loss in fewer steps and generalizes better — duplicates act like a distorted, lower-diversity dataset." },
      { q: "Quality vs quantity tradeoff — how do labs decide filter strictness?", a: "Proxy ablations: train small models on differently-filtered mixes at fixed compute, measure downstream loss/benchmarks, extrapolate. Strictness rises until pool size forces repetition epochs whose decay outweighs quality gains (data-constrained scaling laws quantify this)." },
    ],
    quiz: { q: "MinHash estimates which similarity between documents?", options: ["Cosine of embeddings", "Jaccard similarity of n-gram shingle sets", "Edit distance", "Perplexity ratio"], answer: 1, why: "P(min-hash signatures match) = Jaccard similarity — enabling LSH near-dedup at web scale without pairwise comparison." },
  },
};
