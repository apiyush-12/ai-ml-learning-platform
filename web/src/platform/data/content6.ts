// Batch 6 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT6: Record<string, ConceptContent> = {
  "ml-vector-matrix-basics": {
    id: "ml-vector-matrix-basics",
    aliases: ["ml-dot-product", "ml-matrix-multiplication"],
    tagline: "Vectors are arrows with direction and length; matrices are machines that move every arrow at once — the language all of ML is written in.",
    intuition: [
      "A vector is an ordered list of numbers, but think arrow: [3, 1] points right 3, up 1. A data point, a word embedding, a model's weights — all vectors. Its length (norm) is √(3²+1²) ≈ 3.16.",
      "The dot product a·b = a₁b₁ + a₂b₂ measures alignment. It equals |a||b|cos θ: maximum when vectors point the same way, zero when perpendicular, negative when opposed. Cosine similarity, attention scores, and a neuron's weighted sum are all dot products wearing different clothes.",
      "A matrix transforms space: multiply M·x and every point x moves — rotated, scaled, sheared. The columns of M are where the basis arrows î=[1,0] and ĵ=[0,1] land; everything else follows by linearity. A neural-network layer is exactly this, plus a bias and activation.",
    ],
    dryRun: [
      "a = [3, 1], b = [1, 2.5]. Dot product: 3×1 + 1×2.5 = 5.5.",
      "|a| = √10 ≈ 3.16, |b| = √7.25 ≈ 2.69. cos θ = 5.5 / (3.16×2.69) ≈ 0.647 → θ ≈ 50°.",
      "Projection of a onto b: ((a·b)/(b·b))·b = (5.5/7.25)·[1, 2.5] ≈ [0.76, 1.90] — the shadow a casts along b.",
      "Matrix M = [[1, 0.8],[0, 1]] (shear). M·[2, 1] = [2 + 0.8×1, 1] = [2.8, 1]. Column 1 says î stays [1,0]; column 2 says ĵ moves to [0.8, 1].",
      "Matrix multiplication chains transforms: (AB)x applies B first, then A. Order matters — rotate-then-shear ≠ shear-then-rotate.",
    ],
    math: [
      "a·b = Σᵢ aᵢbᵢ = |a| |b| cos θ",
      "|a| = √(Σᵢ aᵢ²)      proj_b(a) = ((a·b)/(b·b)) b",
      "(Mx)ᵢ = row i of M · x      (AB)ᵢⱼ = row i of A · column j of B",
      "shapes: (m×n)·(n×p) → (m×p) — inner dimensions must match",
    ],
    code: `import numpy as np

a = np.array([3.0, 1.0]); b = np.array([1.0, 2.5])
print(a @ b)                          # dot product: 5.5
print(np.linalg.norm(a))              # length: 3.162
cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

M = np.array([[1.0, 0.8], [0.0, 1.0]])   # shear
print(M @ np.array([2.0, 1.0]))          # [2.8 1. ]
X = np.random.randn(100, 2)              # 100 points at once
Y = X @ M.T                              # transform the whole dataset`,
    example: "A recommendation embedding: user vector [0.9, 0.1] (loves action, meh on romance) dot movie vector [0.8, 0.3] = 0.75 — high alignment, recommend it. The same dot product inside attention decides which words a token listens to.",
    mistakes: [
      "Confusing element-wise multiplication (a*b, same shape) with matrix multiplication (a@b, inner dims match) — the most common NumPy shape bug.",
      "Reading a large dot product as 'similar' without normalizing: long vectors dot big with everything. Cosine similarity divides lengths out.",
      "Assuming AB = BA. Matrix multiplication is not commutative; transform order changes the result.",
    ],
    interview: [
      { q: "Why is the dot product zero for perpendicular vectors?", a: "a·b = |a||b|cos θ and cos 90° = 0. Geometrically, neither vector has any component along the other — the projection is zero. In ML this means orthogonal features/embeddings carry completely independent information." },
      { q: "What do the columns of a matrix represent?", a: "Where the basis vectors land under the transformation. Column 1 is M·î, column 2 is M·ĵ. Since any vector is a combination of basis vectors and matrices are linear, knowing the columns determines where every point goes." },
    ],
    quiz: { q: "a = [2, 0], b = [0, 3]. a·b equals…", options: ["6", "0 — they are perpendicular", "5", "−6"], answer: 1, why: "2×0 + 0×3 = 0. Perpendicular vectors have zero dot product (cos 90° = 0)." },
  },
  "ml-probability-basics": {
    id: "ml-probability-basics",
    aliases: ["ml-normal-distribution-bell-curve", "ml-mean-median-mode", "ml-variance-standard-deviation", "ml-distribution-of-data"],
    tagline: "A distribution is the shape of uncertainty: where values cluster (mean), how far they spread (variance), and which family the randomness belongs to.",
    intuition: [
      "Probability basics: outcomes have chances summing to 1; a random variable assigns numbers to outcomes. Its distribution describes the whole pattern — not just the average. Mean is the balance point, median the middle value (robust to outliers), mode the most frequent; variance/standard deviation measure spread around the mean.",
      "Three families cover most of ML. Normal (bell curve): continuous noise, heights, errors — defined by μ and σ, with ~68% within ±1σ and ~95% within ±2σ. Bernoulli: a single yes/no with probability p — clicks, conversions, class labels. Poisson: counts of events per interval with rate λ — arrivals, defects, calls — with the fingerprint mean = variance = λ.",
      "Sampling makes it tangible: few samples give a jagged histogram and a wandering sample mean; thousands hug the theoretical curve. That convergence (law of large numbers) is why more data stabilizes every ML estimate.",
    ],
    dryRun: [
      "Marks: [60, 70, 70, 80, 100]. Mean = 76, median = 70, mode = 70. The 100 pulls the mean up; the median ignores its size.",
      "Variance: deviations −16, −6, −6, 4, 24 → squares 256, 36, 36, 16, 576 → mean 184 → σ ≈ 13.6.",
      "Normal(μ=70, σ=10): P(mark > 90) = P(z > 2) ≈ 2.3%. Two-sigma events are rare by construction.",
      "Bernoulli(p=0.3): mean 0.3, variance p(1−p) = 0.21. In 1000 trials expect ≈300 successes ± √210 ≈ 14.5.",
      "Poisson(λ=4 calls/hour): P(0 calls) = e⁻⁴ ≈ 1.8%; P(exactly 4) = e⁻⁴·4⁴/4! ≈ 19.5%. Mean = variance = 4.",
    ],
    math: [
      "mean μ = Σxᵢ/n      variance σ² = Σ(xᵢ−μ)²/n      σ = √σ²",
      "Normal: f(x) = (1/(σ√2π)) · exp(−(x−μ)²/(2σ²));  z = (x−μ)/σ",
      "Bernoulli: P(X=1)=p,  E[X]=p,  Var=p(1−p)",
      "Poisson: P(X=k) = e^(−λ) λᵏ/k!,  E[X]=Var(X)=λ",
    ],
    code: `import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
normal = rng.normal(loc=70, scale=10, size=100_000)
print(normal.mean(), normal.std())        # ~70, ~10
print(stats.norm.cdf(90, 70, 10))         # P(X<=90) ~ 0.977

flips = rng.binomial(1, 0.3, size=1000)   # Bernoulli trials
calls = rng.poisson(lam=4, size=1000)
print(flips.mean(), calls.mean(), calls.var())  # ~0.3, ~4, ~4`,
    example: "A/B testing, anomaly detection (flag |z|>3), Naive Bayes likelihoods, and every confidence interval rest on choosing the right family: modeling click counts as Normal instead of Poisson/Bernoulli quietly breaks the uncertainty estimates downstream.",
    mistakes: [
      "Reporting only the mean: two distributions with mean 70 — one σ=2, one σ=25 — demand completely different decisions.",
      "Assuming everything is Normal. Income, counts and waiting times are skewed; the bell curve assigns them impossible negative values.",
      "Confusing variance with standard deviation units: variance is in squared units (marks²); σ is in the original unit and is what you report.",
    ],
    interview: [
      { q: "When is the median better than the mean?", a: "With skewed data or outliers — income, house prices, response times. The median is the 50th percentile and ignores how extreme the extremes are; the mean is the MSE-optimal summary and chases outliers." },
      { q: "How do you recognize Poisson data?", a: "Counts of independent events in a fixed interval/area, with sample mean ≈ sample variance. If variance >> mean, it's overdispersed — reach for negative binomial instead." },
    ],
    quiz: { q: "A Poisson distribution has λ = 9. Its standard deviation is…", options: ["9", "3", "81", "4.5"], answer: 1, why: "Poisson variance = λ = 9, so σ = √9 = 3." },
  },
  "ml-hypothesis-testing": {
    id: "ml-hypothesis-testing",
    aliases: ["ml-p-value", "ml-confidence-interval", "ml-central-limit-theorem"],
    tagline: "Could noise alone explain this difference? The p-value answers exactly that — and nothing more.",
    intuition: [
      "Hypothesis testing starts by assuming the boring explanation: the null hypothesis H₀ (the new button changes nothing). Then ask: if H₀ were true, how surprising is what we observed? That probability — of data this extreme or more, under H₀ — is the p-value.",
      "The machinery is the central limit theorem: sample means are approximately Normal with standard error shrinking as 1/√n. So the same +2-point lift is noise at n=200 per group and decisive at n=5,000. Evidence scales with data; effect size doesn't.",
      "Decide with a pre-set α (usually 0.05): p < α → reject H₀. Type I error is a false alarm (capped at α by design); Type II is missing a real effect, controlled by sample size and power. A confidence interval says the same thing with the effect size attached — usually more useful.",
    ],
    dryRun: [
      "A/B test: baseline conversion 10%, variant observed 12% (+2 points), n = 200 per group.",
      "Standard error of the difference ≈ √(0.1×0.9×2/200) = √0.0009 = 0.03 → 3 points. z = 2/3 ≈ 0.67.",
      "p ≈ 0.50: under H₀, a gap this big happens half the time. No evidence — do not ship on this.",
      "Same +2 points with n = 5,000: SE = √(0.18/5000) = 0.006 → z = 3.33 → p ≈ 0.0009. Reject H₀.",
      "95% CI at n=5,000: 2 ± 1.96×0.6 = [0.8, 3.2] points — excludes 0, and tells you the plausible lift range.",
    ],
    math: [
      "SE(diff) ≈ √(p(1−p)·(1/n₁ + 1/n₂))      z = observed diff / SE",
      "p-value = P(|Z| ≥ |z| | H₀ true)   — NOT P(H₀ true | data)",
      "95% CI ≈ estimate ± 1.96·SE;  excludes 0 ⇔ p < 0.05 (two-sided)",
      "power = P(reject H₀ | real effect exists);  Type II rate β = 1 − power",
    ],
    code: `from statsmodels.stats.proportion import proportions_ztest
import numpy as np

# conversions, visitors for [variant, control]
count = np.array([600, 500]); nobs = np.array([5000, 5000])
z, p = proportions_ztest(count, nobs)
print(f"z={z:.2f}  p={p:.4f}")     # z=3.36  p=0.0008 -> reject H0

# same rates, tiny sample
z, p = proportions_ztest([24, 20], [200, 200])
print(f"z={z:.2f}  p={p:.4f}")     # p ~ 0.53 -> noise could explain it`,
    example: "Every product A/B test, clinical trial, and 'is model B really better than model A on this test set?' question. Peeking daily and stopping when p<0.05 inflates false alarms far above 5% — decide the sample size (or use sequential testing) before looking.",
    mistakes: [
      "Reading p=0.03 as '97% chance the effect is real'. It is P(data this extreme | no effect), not P(effect | data).",
      "Equating significance with importance: with n=1,000,000, a useless +0.05-point lift is 'highly significant'. Report effect size + CI.",
      "Testing 20 variants/metrics and reporting the one with p<0.05 — multiple comparisons guarantee false positives (Bonferroni/FDR correct for this).",
    ],
    interview: [
      { q: "p = 0.04 vs p = 0.06 — is one 'true' and the other 'false'?", a: "No. Evidence is continuous; 0.05 is a convention, not a cliff. Report the exact p, the effect size and the CI, and consider power: p=0.06 with a big effect and small n may deserve more data, not abandonment." },
      { q: "How do you size an A/B test before running it?", a: "Pick the minimum effect worth detecting, α (0.05) and power (0.8); the required n per group follows from the SE formula. Smaller effects need quadratically more data because SE shrinks as 1/√n." },
    ],
    quiz: { q: "A p-value of 0.01 means…", options: ["1% chance H₀ is true", "If H₀ were true, data this extreme would occur 1% of the time", "99% chance the effect is large", "The effect size is 1%"], answer: 1, why: "p conditions on H₀ being true. It says nothing directly about P(H₀) or effect size." },
  },
  "ml-feature-selection-filter-methods": {
    id: "ml-feature-selection-filter-methods",
    aliases: ["ml-feature-selection-wrapper-forward-backward-elimination", "ml-feature-selection-embedded-methods", "ml-mutual-information"],
    tagline: "More features is not more signal: keep the ones that earn their place, drop the noise that only memorizes.",
    intuition: [
      "Feature selection chooses a subset of inputs to keep. Done well it fights overfitting, speeds training, and makes models explainable. Three families: filter methods score each feature alone (correlation, mutual information, chi-square) — fast, model-agnostic, but blind to interactions and redundancy.",
      "Wrapper methods search subsets and score them by cross-validation (forward selection adds one feature at a time; backward elimination/RFE removes the weakest). Best scores, but each step trains models — expensive with many features.",
      "Embedded methods select during training: Lasso shrinks useless coefficients to exactly zero; tree models report impurity/permutation importance. Fast and model-aware. Mutual information deserves a note: unlike correlation it catches non-linear dependence — X² can have zero correlation with X but high mutual information.",
    ],
    dryRun: [
      "8 candidate features for churn. Filter scores (mutual information): income .92, past_purchases .88, clicks_7d .81, session_min .64, age .55, referral .31, zip_code .12, device_id .05.",
      "Keep top-k and cross-validate: k=1 → 71%, k=3 → 84%, k=5 → 86.5%, k=8 → 85.5%. Peak at k=5: the last three features add noise, not signal.",
      "Wrapper (forward selection) finds a slightly better subset (88.0% at k=5) because it tests combinations — e.g. age helps only alongside income.",
      "Embedded Lasso zeroes zip_code and device_id exactly, keeps 6 features, CV 87.5% — near-wrapper quality at filter speed.",
      "Critical: selection must happen inside each CV fold. Selecting on all data first leaks the test fold's information and inflates the score.",
    ],
    math: [
      "mutual information I(X;Y) = Σ p(x,y) log [p(x,y)/(p(x)p(y))]  ≥ 0",
      "filter: rank by |corr|, MI, chi², ANOVA F — keep top k",
      "wrapper: greedy subset search scored by CV (forward/backward/RFE)",
      "embedded: Lasso min loss + λΣ|wⱼ| → many wⱼ = 0 exactly",
    ],
    code: `from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

pipe = Pipeline([
    ("select", SelectKBest(mutual_info_classif, k=5)),  # inside CV: no leak
    ("clf", LogisticRegression(max_iter=1000)),
])
print(cross_val_score(pipe, X, y, cv=5).mean())

rfe = RFE(LogisticRegression(max_iter=1000), n_features_to_select=5)
rfe.fit(X, y); print(rfe.support_)   # wrapper's chosen subset`,
    example: "A lending model with 400 bureau features: filter to top 60 by mutual information, then RFE down to 25. Same AUC, a model regulators can audit, and scoring latency cut by 10×. Feature selection is as much about operations as accuracy.",
    mistakes: [
      "Selecting features on the full dataset, then cross-validating — selection leakage makes CV scores optimistic lies.",
      "Trusting impurity-based tree importance with high-cardinality features (IDs look 'important' by memorizing). Permutation importance is safer.",
      "Dropping a feature with low univariate score that matters in interaction (XOR-type patterns) — filters can't see those; wrappers/embedded can.",
    ],
    interview: [
      { q: "Filter vs wrapper vs embedded — how do you choose?", a: "Filter for a fast first cut with thousands of features. Embedded (Lasso, tree importance) as the default workhorse. Wrapper when features are few, the model is cheap, and squeezing the last point matters — accepting its overfitting-to-CV risk." },
      { q: "Why does CV score eventually fall as k grows?", a: "Extra features add variance: the model fits noise in them, distances dilute (curse of dimensionality), and estimation error grows. The peak of the k-curve is the bias–variance sweet spot." },
    ],
    quiz: { q: "Selecting top features using all data, then running cross-validation, causes…", options: ["Faster training only", "Selection leakage — inflated CV scores", "Underfitting", "Nothing; it is standard"], answer: 1, why: "The test folds influenced which features were chosen, so CV no longer measures unseen-data performance. Select inside the fold (Pipeline)." },
  },
  "ml-recommender-systems": {
    id: "ml-recommender-systems",
    aliases: ["ml-collaborative-filtering", "ml-content-based-filtering", "ml-matrix-factorization"],
    tagline: "Predict the ratings nobody gave: people who agreed with you before are the best guide to what you'll love next.",
    intuition: [
      "A recommender fills in a giant, mostly-empty user×item rating matrix. Collaborative filtering uses only behavior: find users whose past ratings align with yours (cosine similarity), then predict your missing rating as their similarity-weighted average. No one needs to know what the items are.",
      "Content-based filtering uses item features instead: you liked action movies with this director, so here are more like them. It works for brand-new items and explains itself ('because you watched…'), but can trap users in a filter bubble of sameness.",
      "Matrix factorization is the scalable middle: learn a small latent-factor vector for every user and item (taste dimensions nobody named — 'action-ness', 'arthouse-ness'), so predicted rating = user·item dot product. Netflix Prize made it famous; embeddings in modern two-tower models are its descendants.",
    ],
    dryRun: [
      "You rated: Action 5, Romance 1, Sci-Fi 5, Comedy ?, Drama 2.",
      "Cosine similarity with Asha [5,2,4,5,2] on co-rated items ≈ 0.98; Meera [4,1,5,4,1] ≈ 0.99; Ravi [1,5,1,2,5] ≈ 0.55.",
      "Predict Comedy = (0.98×5 + 0.99×4 + 0.55×2 + Kabir 0.60×1) / (0.98+0.99+0.55+0.60) ≈ 3.6.",
      "Your taste-twins loved Comedy; Ravi's opposite taste is down-weighted automatically by similarity.",
      "Latent view: you ≈ [0.95, 0.10], Comedy ≈ [0.85, 0.30] over factors (action, romance) — dot product scaled gives the same ≈3.6 prediction.",
    ],
    math: [
      "sim(u,v) = cos(ratings_u, ratings_v) over co-rated items",
      "r̂(u,i) = Σ_v sim(u,v)·r(v,i) / Σ_v sim(u,v)",
      "matrix factorization: r̂(u,i) = p_u · q_i + b_u + b_i",
      "train by minimizing Σ (r_ui − r̂_ui)² + λ(||p_u||² + ||q_i||²) over observed ratings",
    ],
    code: `import numpy as np

R = np.array([[5,1,5,np.nan,2], [5,2,4,5,2], [1,5,1,2,5],
              [4,1,5,4,1], [2,4,2,1,4]], dtype=float)
you, target = R[0], 3  # predict Comedy
sims, vals = [], []
for row in R[1:]:
    mask = ~np.isnan(you) & ~np.isnan(row)
    sim = you[mask] @ row[mask] / (np.linalg.norm(you[mask]) * np.linalg.norm(row[mask]))
    sims.append(sim); vals.append(row[target])
sims, vals = np.array(sims), np.array(vals)
print("similarities", sims.round(2))
print("predicted Comedy rating", (sims @ vals) / sims.sum())  # ~3.6`,
    example: "Spotify Discover Weekly, Amazon 'customers also bought', YouTube home — all descendants of this matrix. Production systems add candidate generation (embedding nearest neighbors over millions of items), then a ranking model with freshness, diversity and business rules.",
    mistakes: [
      "Ignoring cold start: new users/items have no ratings, so collaborative filtering says nothing. Fall back to popularity + content features and ask onboarding preferences.",
      "Evaluating only by rating RMSE: ranking quality (precision@k, NDCG) and diversity matter more — users see a list, not a predicted 3.62.",
      "Popularity bias: the model recommends blockbusters to everyone, starving the long tail and making the data even more skewed (feedback loop).",
    ],
    interview: [
      { q: "Collaborative vs content-based filtering?", a: "Collaborative learns from behavior patterns across users — serendipitous, no item metadata needed, but cold-start and sparsity hurt. Content-based matches item features to a user's history — works immediately for new items, explainable, but over-specializes. Hybrids win in practice." },
      { q: "What do latent factors in matrix factorization mean?", a: "Learned taste dimensions that best explain observed ratings — often interpretable after the fact (genre, era, mood) but never labeled during training. User and item vectors live in the same space, so preference is a dot product." },
    ],
    quiz: { q: "A brand-new user with zero ratings is the classic…", options: ["Overfitting problem", "Cold-start problem", "Vanishing gradient", "Data leakage"], answer: 1, why: "Collaborative filtering needs history to find taste-twins. Cold start is handled with popularity, content features, or onboarding questions." },
  },
  "ai-gan-generative-adversarial-network": {
    id: "ai-gan-generative-adversarial-network",
    aliases: [],
    tagline: "A forger and a detective train each other: the generator learns to fake data it has never seen, purely from being caught.",
    intuition: [
      "A GAN (Generative Adversarial Network) pits two networks against each other. The generator G turns random noise z into a fake sample G(z). The discriminator D looks at real and fake samples and outputs P(real). D trains to catch fakes; G trains to fool D. Neither is given the answer directly — the duel is the teacher.",
      "Crucially, G never sees real data. Its only learning signal is gradient flowing back through D: 'this direction makes you look more real'. Over epochs, fakes migrate onto the real distribution and D is reduced to guessing (output ≈ 0.5 everywhere) — the equilibrium.",
      "The famous failure is mode collapse: G discovers one output D accepts and produces near-copies of it, ignoring whole regions of the real distribution. Training instability (oscillation, vanishing gradients when D wins too easily) is why diffusion models later took over image generation — but GANs remain fast, sharp, and foundational.",
    ],
    dryRun: [
      "Real data: two clusters (say, handwritten 3s and 8s). Epoch 0: G outputs noise blobs far from both; D(real) ≈ 0.98, D(fake) ≈ 0.03.",
      "G's loss −log D(fake) = −log 0.03 ≈ 3.5 — huge. Gradients through D push G's outputs toward 'more real' regions.",
      "Epoch 50: fakes overlap both clusters imperfectly; D(real) ≈ 0.75, D(fake) ≈ 0.27. D is still ahead but struggling.",
      "Epoch 100 (equilibrium): fake distribution ≈ real; D outputs ≈ 0.5 for everything — it literally cannot tell. G's loss ≈ −log 0.5 ≈ 0.69.",
      "Mode-collapse run: G only ever draws 3s. D(fake) rises to 0.66 for those, but 8s are never generated — diversity died while the loss looked fine.",
    ],
    math: [
      "min_G max_D  E[log D(x)] + E[log(1 − D(G(z)))]",
      "D loss: −[log D(x) + log(1 − D(G(z)))]   (binary cross-entropy)",
      "G loss (non-saturating): −log D(G(z))",
      "equilibrium: p_fake = p_real  ⇒  D*(x) = 0.5 everywhere",
    ],
    code: `# GAN training step (PyTorch sketch)
for real in dataloader:
    z = torch.randn(real.size(0), latent_dim)
    fake = generator(z)
    # 1) Train D: real -> 1, fake -> 0
    loss_D = bce(discriminator(real), ones) + bce(discriminator(fake.detach()), zeros)
    step(discriminator, loss_D)
    # 2) Train G: make D call fakes real (gradient flows through D)
    loss_G = bce(discriminator(fake), ones)
    step(generator, loss_G)`,
    example: "StyleGAN faces (thispersondoesnotexist), image-to-image translation (pix2pix, CycleGAN turning sketches into photos), super-resolution, and data augmentation for rare medical images. One forward pass generates — no iterative denoising — so GANs are still the speed champions.",
    mistakes: [
      "Judging a GAN by its loss curves: G and D losses oscillate and don't measure sample quality. Use FID / precision-recall against real data, and look at samples.",
      "Letting D get too strong early: D(fake) ≈ 0 gives G vanishing gradients and training stalls. Balance capacity, learning rates, or use Wasserstein loss (WGAN).",
      "Missing mode collapse because individual samples look great — check diversity/coverage of the real distribution, not just sharpness.",
    ],
    interview: [
      { q: "How does the generator learn if it never sees real data?", a: "Through the discriminator's gradients. D is trained on real vs fake, so its gradient w.r.t. a fake sample points toward 'more real-looking'. Backpropagating G's loss through D moves G's outputs along that direction." },
      { q: "GAN vs diffusion models?", a: "GANs sample in one forward pass (fast, sharp) but train unstably and can mode-collapse. Diffusion trains stably with a simple denoising objective and covers modes well, but sampling needs many iterative steps. Quality + diversity currently favor diffusion; latency favors GANs." },
    ],
    quiz: { q: "At perfect GAN equilibrium, the discriminator outputs…", options: ["1.0 for everything", "0.0 for fakes", "≈0.5 — it cannot distinguish real from fake", "The latent vector z"], answer: 2, why: "If p_fake = p_real, the best possible D is a coin flip: D*(x)=0.5 everywhere." },
  },
  "ai-vision-transformer-vit-image-patches": {
    id: "ai-vision-transformer-vit-image-patches",
    aliases: [],
    tagline: "An image is worth 16×16 words: chop it into patches, treat each as a token, and let a plain transformer see.",
    intuition: [
      "The Vision Transformer (ViT) throws away convolutions entirely. Split the image into fixed patches (16×16 pixels in ViT-B/16), flatten each patch, linearly project it to the model dimension, add a learned position embedding, prepend a [CLS] token — and feed the sequence to a standard transformer encoder, exactly like text.",
      "Self-attention then links patches globally from the very first layer: a patch of sky can attend to the sun patch across the image. CNNs build such long-range links slowly through stacked local kernels; ViT gets them immediately, at quadratic cost in the number of patches.",
      "The trade: ViT has weaker built-in assumptions (no translation equivariance), so it needs large pretraining data (ImageNet-21k, JFT) to beat CNNs — after which it scales beautifully. The [CLS] token's final vector is the image representation used for classification.",
    ],
    dryRun: [
      "224×224 image, 16×16 patches: (224/16)² = 14² = 196 patches. Plus [CLS] → sequence length 197.",
      "Each patch flattens to 16×16×3 = 768 values; a learned projection maps 768 → d_model (768 for ViT-Base — a coincidence of numbers, not a requirement).",
      "Add position embeddings pos1…pos196 so the model knows where each patch sat — without them, shuffling patches changes nothing.",
      "12 transformer layers of multi-head attention + FFN; every patch attends to every other (197² ≈ 39k attention scores per head).",
      "Classification head reads only the final [CLS] vector. Halve the patch to 8×8 and tokens quadruple to 784 — attention cost ×16.",
    ],
    math: [
      "tokens N = (H/P)·(W/P) for patch size P;  sequence = N + 1 ([CLS])",
      "patch embedding: x_p · E,  E ∈ R^((P²·C) × d_model),  + position embedding",
      "attention cost O(N²·d) — patch size is the resolution/cost dial",
      "ViT-B/16: 224² image → 196 tokens, d=768, 12 layers, 86M params",
    ],
    code: `import torch
from transformers import ViTForImageClassification, ViTImageProcessor

model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224")
inputs = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")(
    images=image, return_tensors="pt")
logits = model(**inputs).logits          # [CLS] head -> 1000 classes
print(model.config.id2label[logits.argmax(-1).item()])

# the patchify step by hand:
x = torch.randn(1, 3, 224, 224)
patches = x.unfold(2, 16, 16).unfold(3, 16, 16)   # grid of 16x16 patches
print(patches.shape)  # -> 14x14 = 196 patch tokens after flatten+project`,
    example: "ViT backbones now power image classification, DINO self-supervised features, CLIP's image encoder, and multimodal LLMs that feed patch tokens straight into a language model. Segment Anything and detection transformers (DETR) are ViT descendants.",
    mistakes: [
      "Training ViT from scratch on a small dataset and expecting CNN results — without convolutional inductive bias it overfits; pretrain or use a pretrained checkpoint.",
      "Forgetting position embeddings: attention is permutation-invariant, so the model literally cannot tell top-left from bottom-right without them.",
      "Shrinking patches for 'more detail' without counting cost: tokens scale as 1/P² and attention as tokens² — P=8 costs ~16× the attention of P=16.",
    ],
    interview: [
      { q: "ViT vs CNN: what inductive bias does each have?", a: "CNNs bake in locality and translation equivariance — great sample efficiency on small data. ViT assumes almost nothing and learns spatial relations from data — weaker small-data, stronger scaling with large pretraining." },
      { q: "What is the [CLS] token for?", a: "A learned token prepended to the sequence whose final representation aggregates global image information through attention; the classification head reads it. Mean-pooling patch tokens is the common alternative." },
    ],
    quiz: { q: "A 224×224 image with 16×16 patches gives how many patch tokens?", options: ["16", "196", "224", "768"], answer: 1, why: "(224/16)² = 14² = 196 patches, plus one [CLS] token = 197 sequence length." },
  },
  "ai-speech-recognition-asr-whisper": {
    id: "ai-speech-recognition-asr-whisper",
    aliases: ["ai-text-to-speech-tts"],
    tagline: "Speech becomes a picture (mel spectrogram), the picture becomes tokens — and TTS runs the same pipeline backwards.",
    intuition: [
      "Automatic speech recognition (ASR) starts with a waveform: air pressure sampled 16,000 times a second. Models rarely read raw samples; they convert short windows (25 ms) via FFT into a mel spectrogram — a time×frequency image whose frequency axis is warped to human pitch perception (mel scale).",
      "Whisper, OpenAI's ASR model, is a transformer encoder–decoder trained on 680,000 hours of weakly-supervised audio. The encoder reads spectrogram frames; the decoder autoregressively emits text tokens, cross-attending to the audio. Special tokens make one model multitask: transcribe, translate to English, detect language, emit timestamps.",
      "Text-to-speech (TTS) mirrors it: text → normalized phonemes → acoustic model predicts a mel spectrogram → a vocoder (e.g. HiFi-GAN) converts spectrogram to waveform. The mel spectrogram is the shared middle representation of both directions.",
    ],
    dryRun: [
      "“Turn on the lights” ≈ 2.1 s at 16 kHz = 33,600 samples.",
      "Mel spectrogram: 10 ms hop → ~210 frames × 80 mel bins. A 33,600-number signal is now a 210×80 image.",
      "Whisper encoder (32 layers in large) contextualizes frames; decoder begins with special tokens <|startoftranscript|><|en|><|transcribe|>.",
      "Decoder emits tokens: “Turn”, “ on”, “ the”, “ lights”, “.” — each step cross-attending to the relevant audio frames.",
      "Score with word error rate: WER = (substitutions + deletions + insertions) / reference words. Whisper-large ≈ 2–3% on clean English benchmarks.",
    ],
    math: [
      "mel(f) = 2595 · log₁₀(1 + f/700)  — perceptual frequency warp",
      "spectrogram frame: FFT of 25 ms window, hop 10 ms → 100 frames/sec",
      "WER = (S + D + I) / N_words",
      "TTS: text → mel spectrogram (acoustic model) → waveform (vocoder)",
    ],
    code: `import whisper

model = whisper.load_model("base")        # or "large-v3"
result = model.transcribe("meeting.mp3", language="en")
print(result["text"])
for seg in result["segments"]:            # timestamps included
    print(f"[{seg['start']:.1f}s] {seg['text']}")

# translate any language's speech to English text:
result = model.transcribe("hindi.mp3", task="translate")`,
    example: "Meeting transcription, voice assistants, subtitles, call-center analytics, dictation. Whisper's robustness to accents/noise came from scale and diverse weak supervision, not a new architecture — a lesson repeated across modern AI.",
    mistakes: [
      "Feeding 44.1 kHz stereo audio to a model expecting 16 kHz mono — resample first or accuracy collapses.",
      "Trusting transcripts of silence/music: Whisper can hallucinate fluent text on non-speech. Use VAD (voice activity detection) and no_speech_prob filtering.",
      "Judging TTS by spectrogram loss alone: naturalness is perceptual — evaluate with MOS listening tests or ASR round-trip WER.",
    ],
    interview: [
      { q: "Why a mel spectrogram instead of raw waveform?", a: "It compresses audio into perceptually-relevant features: 100 frames/sec × 80 bins instead of 16,000 samples/sec, with frequency resolution allocated where human hearing (and speech information) actually is. Models learn faster and generalize better." },
      { q: "How does Whisper do transcription, translation and timestamps in one model?", a: "Multitask training with special tokens: the decoder prompt (<|en|>, <|transcribe|> vs <|translate|>, timestamp tokens) conditions one seq2seq model to perform each task — task specification as tokens." },
    ],
    quiz: { q: "The mel spectrogram's frequency axis is warped to match…", options: ["GPU memory layout", "Human pitch perception", "The sampling rate", "Alphabet order"], answer: 1, why: "Mel scale allocates more resolution to low frequencies where human hearing distinguishes pitch finely." },
  },
  "ai-instruction-tuning-sft": {
    id: "ai-instruction-tuning-sft",
    aliases: [],
    tagline: "Pretraining teaches a model to continue text; SFT teaches it to answer — by training only on the response tokens.",
    intuition: [
      "A base (pretrained) LLM is a next-token predictor over internet text. Ask it a question and it may continue with more questions, because that's what documents do. Instruction fine-tuning (SFT, supervised fine-tuning) fixes behavior: train further on curated (instruction, ideal response) demonstrations formatted as a chat.",
      "The key mechanic is loss masking: labels for prompt tokens are set to −100 (ignored), so gradients come only from response tokens. The model isn't trained to generate questions — only to produce good answers given questions, in the right format, then emit EOS and stop.",
      "SFT is stage one of alignment (before RLHF/DPO preference tuning). Its surprising lesson: quality dominates quantity. LIMA showed ~1,000 carefully curated examples can rival far larger sets; noisy web-scraped instruction data teaches noisy behavior. The format tokens (system/user/assistant roles) learned here are what chat APIs expose.",
    ],
    dryRun: [
      "Example: User: “Explain gravity in one line.” Assistant: “Gravity is mass bending spacetime, pulling objects together.”",
      "Tokenize the full formatted sequence: 7 prompt tokens + 11 response tokens (illustrative counts).",
      "Labels: [−100 ×7, response token ids ×11]. Cross-entropy is computed only where label ≠ −100.",
      "One gradient step nudges the model: given this instruction format, these response tokens become more probable — including the final EOS.",
      "Repeat over thousands of demonstrations (chat, code, maths, refusal of harmful asks…). The base model's knowledge stays; its behavior changes from 'continue text' to 'answer as assistant'.",
    ],
    math: [
      "SFT loss = −Σ_{t ∈ response} log P(token_t | prompt + response_<t)",
      "prompt labels = −100 (ignored by cross-entropy)",
      "same next-token objective as pretraining — different data, masked loss",
      "pipeline: pretrain → SFT → preference tuning (RLHF/DPO)",
    ],
    code: `# SFT with loss masking (sketch; TRL's SFTTrainer does this for you)
from trl import SFTTrainer, SFTConfig

trainer = SFTTrainer(
    model="meta-llama/Llama-3.1-8B",          # base model
    train_dataset=instruction_data,            # {"messages": [...]} chat format
    args=SFTConfig(
        completion_only_loss=True,             # mask prompt tokens (-100)
        per_device_train_batch_size=4,
        learning_rate=1e-5, num_train_epochs=3,
    ),
)
trainer.train()   # base model in, instruction-following assistant out`,
    example: "ChatGPT's jump over GPT-3 was largely SFT + RLHF on the same base model. Every open instruct model (Llama-3-Instruct, Qwen-Instruct, Mistral-Instruct) is base + SFT (often + DPO). Domain SFT — medical, legal, your company's support tone — is the most common enterprise fine-tune.",
    mistakes: [
      "Training loss on the prompt too: the model wastes capacity learning to generate user questions and can start role-playing both sides. Mask the prompt.",
      "Huge noisy instruction sets over small clean ones: SFT imitates its demonstrations, including their errors and style. Curate ruthlessly.",
      "Expecting SFT to add knowledge: it mainly unlocks/formats existing capability. New facts belong in pretraining or RAG; SFT teaches behavior.",
    ],
    interview: [
      { q: "SFT vs pretraining: what actually differs?", a: "Same next-token loss. Pretraining: trillions of raw text tokens, loss on everything, learns knowledge + language. SFT: thousands–millions of curated instruction/response pairs in chat format, loss only on responses, learns behavior and format." },
      { q: "Why mask prompt tokens with −100?", a: "So gradients only reward producing the desired response given the instruction. Training on prompts teaches generating questions (and can leak the eval format), diluting the behavior signal." },
    ],
    quiz: { q: "In SFT, prompt tokens get label −100 because…", options: ["They are too long", "Loss is computed only on response tokens; −100 means ignore", "They are encrypted", "The tokenizer failed"], answer: 1, why: "Cross-entropy ignores −100 labels, so only the assistant's response trains the model." },
  },
  "ai-llm-evaluation-benchmarks": {
    id: "ai-llm-evaluation-benchmarks",
    aliases: ["ai-hallucination"],
    tagline: "Fluent is not the same as true: benchmarks, LLM judges and groundedness checks each catch different lies.",
    intuition: [
      "Hallucination is fluent, confident, false output — invented citations, wrong dates inside correct paragraphs. It happens because next-token prediction rewards plausibility, not truth; the model has no built-in fact-checker. Mitigations: RAG grounding, citations, abstention ('I don't know'), and evaluation that actually measures it.",
      "Benchmarks (MMLU knowledge, HumanEval code, GSM8K maths) give reproducible scores on fixed tasks — comparable across models, but they saturate, leak into training data (contamination), and don't measure open-ended helpfulness or groundedness on your data.",
      "LLM-as-judge uses a strong model to grade answers against a rubric — scalable for chat quality, but biased: judges prefer verbose answers, their own family's outputs, and whichever answer comes first. Production evaluation layers all three: benchmarks for capability, judges for quality, claim-level groundedness checks against sources for truth — plus human spot-checks.",
    ],
    dryRun: [
      "Answer: “Eiffel Tower completed 1889 ✓, 330 m tall ✓, designed by Gustave Eiffel personally as a wedding gift ✗, 7M visitors/year ✓.”",
      "Claim decomposition: 4 atomic claims. Check each against retrieved sources: 3 supported, 1 unsupported → groundedness 75%.",
      "Benchmark view of the same model: MMLU 86%, HumanEval 78%, GSM8K 91% — strong capability, says nothing about that invented wedding gift.",
      "LLM judge scores helpfulness 74–92/100 for the identical answer depending on rubric strictness — judge variance is real; calibrate against human ratings.",
      "Fix loop: ground with RAG + require citations per claim, re-run the eval set, watch groundedness — not vibes — move.",
    ],
    math: [
      "groundedness = supported claims / total claims",
      "faithfulness (RAG): answer claims entailed by retrieved context",
      "judge agreement: Cohen's κ vs human ratings (target κ > 0.6)",
      "benchmark caution: contamination ⇒ inflated scores; prefer held-out/private sets",
    ],
    code: `# Claim-level groundedness sketch (RAG eval, RAGAS-style)
claims = extract_claims(answer)                    # atomic statements
verdicts = [judge(f"Is this claim supported by the context?\\n"
                  f"Claim: {c}\\nContext: {context}") for c in claims]
groundedness = sum(v == "supported" for v in verdicts) / len(claims)
print(f"groundedness = {groundedness:.0%}")        # e.g. 75%

# Benchmarks via lm-evaluation-harness:
# lm_eval --model hf --model_args pretrained=<model> --tasks mmlu,gsm8k`,
    example: "A support bot quoting refund policy: benchmarks say the base model is smart; only groundedness eval on your policy docs catches it inventing a 90-day window. Teams that ship LLM features maintain a private eval set of real user queries, scored on every model/prompt change — regression tests for AI.",
    mistakes: [
      "Choosing a model by public leaderboard alone: contamination and task mismatch mean your private eval set is the only score that predicts your product.",
      "One LLM judge, one prompt, no calibration: verbosity and position bias silently steer decisions. Swap answer order, use rubrics, validate against humans.",
      "Evaluating only final answers in RAG: retrieval failures and generation failures need separate metrics (context recall vs faithfulness) or you can't fix either.",
    ],
    interview: [
      { q: "Why do LLMs hallucinate?", a: "They optimize next-token plausibility, not truth; when knowledge is missing or context is thin, a fluent completion still wins. SFT/RLHF can worsen it if confident answers were rewarded over honest abstention. Grounding (RAG), citations and calibrated 'I don't know' reduce it." },
      { q: "Benchmarks vs LLM-as-judge vs human eval?", a: "Benchmarks: cheap, reproducible, narrow, contamination-prone. LLM judge: scalable, open-ended, biased — needs rubric + human calibration. Humans: gold standard, slow and expensive. Layer them: benchmarks for capability gates, judges for iteration, humans for calibration and launch decisions." },
    ],
    quiz: { q: "An answer has 4 claims, 3 supported by sources. Groundedness is…", options: ["100% — mostly right", "75%", "25%", "Unmeasurable"], answer: 1, why: "Groundedness = supported/total = 3/4. The one unsupported claim is the hallucination to fix." },
  },
};
