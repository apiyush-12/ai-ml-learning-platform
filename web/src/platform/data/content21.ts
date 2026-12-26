// Batch 21 interactive topics (5 ML latent structure + kernel regression,
// 5 AI uncertainty & reliability).
import type { ConceptContent } from "./content";

export const CONTENT21: Record<string, ConceptContent> = {
  "ml-independent-component-analysis-ica": {
    id: "ml-independent-component-analysis-ica",
    aliases: [],
    tagline: "Two microphones, two speakers, one mixed recording each — ICA unmixes them by hunting for non-Gaussian, independent signals.",
    intuition: [
      "ICA assumes the observed data is a linear mix of hidden sources: x = A·s. Two microphones each record a different blend of two speakers (the cocktail-party problem); the goal is an unmixing matrix W ≈ A⁻¹ so ŷ = W·x recovers the original voices, up to order and scale.",
      "PCA only decorrelates — it finds uncorrelated directions, but uncorrelated is weaker than independent. ICA goes further: by the central limit theorem, a mixture of independent signals is more Gaussian than the sources themselves. So ICA searches for projections that are as non-Gaussian as possible (maximizing kurtosis or negentropy), and those projections turn out to be the sources. FastICA does this with a fast fixed-point iteration after whitening the data.",
      "In the viz, a sine wave and a square wave are mixed with A = [[1, 0.6], [0.6, 1]] (the two mixtures correlate at 0.88). Slide the unmixing angle: at 0° you just get mixture 1 (correlation 0.74 with the sine, 0.62 with the square). Near −31° — the direction of A⁻¹'s first row, [1, −0.6] — correlation with the sine hits 1.00 and with the square drops to −0.07: clean separation.",
    ],
    dryRun: [
      "Sources: s₁ = sine wave, s₂ = square wave, nearly uncorrelated (r = −0.07). Mix: x₁ = s₁ + 0.6·s₂, x₂ = 0.6·s₁ + s₂. The mixtures correlate at r = 0.88 — each is contaminated by the other.",
      "Unmixing row w = [cos θ, sin θ]. At θ = 0°: y = x₁, corr(y, s₁) = 0.74, corr(y, s₂) = 0.62 — still a blend.",
      "A⁻¹ ∝ [[1, −0.6], [−0.6, 1]], so the ideal first row points at atan2(−0.6, 1) ≈ −31°. At θ = −31°: corr(y, s₁) = 1.00, corr(y, s₂) = −0.07 — the sine is recovered exactly.",
      "Overshoot to θ = −45° and you start mixing again with flipped sign: corr(y, s₂) = −0.83. ICA's objective (non-Gaussianity) peaks exactly at the separating angles, which is how FastICA finds them without knowing A.",
      "Ambiguities remain: ICA cannot tell you which recovered component was 'first', nor its true scale or sign — y and −2y are equally valid.",
    ],
    math: [
      "Model: x = A·s, estimate W ≈ A⁻¹, ŷ = W·x (sources independent, at most one Gaussian)",
      "Non-Gaussianity: kurtosis kurt(y) = E[y⁴] − 3·E[y²]² (0 for Gaussian); negentropy J(y) ≈ [E[G(y)] − E[G(ν)]]²",
      "FastICA: whiten x, then iterate w ← E[x·g(wᵀx)] − E[g′(wᵀx)]·w, normalize (g = tanh)",
      "Identifiability: sources recovered up to permutation, sign, and scale",
    ],
    code: `from sklearn.decomposition import FastICA

ica = FastICA(n_components=2, random_state=0)
sources = ica.fit_transform(X_mixed)   # X_mixed: (n_samples, 2) microphone signals
print(ica.mixing_)                     # estimated A; unmixing is its inverse`,
    example: "EEG/fMRI artifact removal: eye blinks and heartbeat are strong independent sources contaminating brain signals — ICA isolates them as components that clinicians delete before reconstructing the cleaned signal. It is also used for audio source separation and removing artifacts from financial time series.",
    mistakes: [
      "Applying ICA to Gaussian sources: a Gaussian mixture is rotationally symmetric, so no direction is more non-Gaussian — separation is impossible (at most one source may be Gaussian).",
      "Expecting ICA components to be ordered by importance like PCA — they come out in arbitrary order with arbitrary sign/scale; rank them afterwards by variance if needed.",
      "Skipping whitening/centering: FastICA assumes zero-mean, whitened input; sklearn does it internally, hand-rolled versions often forget.",
      "Using ICA when the mixing is nonlinear or there are more sources than sensors (underdetermined) — the linear square model no longer holds.",
    ],
    interview: [
      { q: "ICA vs PCA — what's the real difference?", a: "PCA finds uncorrelated directions maximizing variance (second-order statistics only). ICA finds statistically independent directions by maximizing non-Gaussianity (higher-order statistics). PCA cannot separate the cocktail party; ICA can." },
      { q: "Why must sources be non-Gaussian for ICA to work?", a: "Mixtures of independent variables are more Gaussian than the sources (CLT). If sources were Gaussian, every rotation would look identical and the mixing matrix would be unidentifiable." },
    ],
    quiz: { q: "ICA recovers sources only up to…", options: ["Nothing — exact recovery", "Permutation, sign, and scale", "Rotation by 45°", "The mean"], answer: 1, why: "W and P·D·W (permutation × diagonal scaling) give equally independent components, so order/sign/scale are unidentifiable." },
  },
  "ml-non-negative-matrix-factorization-nmf": {
    id: "ml-non-negative-matrix-factorization-nmf",
    aliases: [],
    tagline: "Factor a non-negative matrix into parts that only add — never subtract — so the pieces read like topics, not cancellations.",
    intuition: [
      "NMF approximates V ≈ W·H with every entry of W and H forced ≥ 0. If V is documents × words (counts), each column of W is a document's topic weights and each row of H is a topic's word weights. Because nothing can cancel, components must be genuine additive parts: a 'sports' topic adds sports words, it cannot subtract politics words to fake a fit.",
      "That constraint is what makes NMF interpretable where SVD/PCA are not — SVD components have positive and negative loadings that are hard to name. The price: no closed-form solution. Training alternates multiplicative updates (Lee & Seung) that preserve non-negativity and monotonically decrease ‖V − WH‖², or projected gradient / coordinate descent. The objective is non-convex jointly, so initialization matters.",
      "In the viz, V (6×8) is built from exactly 2 parts plus small noise. Rank 1 leaves 46% relative error; rank 2 drops it to 2.3% — the true parts are found; rank 3–4 only shave noise. That elbow is how you choose the number of topics in practice.",
    ],
    dryRun: [
      "Viz matrix V = w₁h₁ᵀ + w₂h₂ᵀ + noise ≤ 0.2, where part 1 loads on rows 1–3 and part 2 on rows 4–5. ‖V‖_F ≈ 21.4.",
      "Rank 1: best single part, Frobenius error 9.94 → relative error 46.4%. One part cannot explain two disjoint row groups.",
      "Rank 2: error 0.50 → 2.3% relative. The two recovered parts match the two planted parts (up to scale: W column ×c, H row ÷c).",
      "Rank 3: 2.1%, rank 4: 0.7% — extra parts fit only the noise floor. Diminishing returns mark the true rank.",
      "Multiplicative update intuition: H ← H ⊙ (WᵀV)/(WᵀWH) — entries grow where the model under-predicts, shrink where it over-predicts, never crossing zero.",
    ],
    math: [
      "min ‖V − W·H‖²_F  s.t. W ≥ 0, H ≥ 0  (V: m×n, W: m×k, H: k×n)",
      "Multiplicative updates: H ← H ⊙ (WᵀV)/(WᵀWH),  W ← W ⊙ (VHᵀ)/(WHHᵀ)",
      "Scale ambiguity: W·D · D⁻¹·H is identical for positive diagonal D — normalize columns to compare",
      "Alternatives: KL-divergence loss for count data (Poisson NMF), sparsity penalties on H",
    ],
    code: `from sklearn.decomposition import NMF

model = NMF(n_components=10, init="nndsvda", random_state=0)
W = model.fit_transform(tfidf_matrix)   # documents x topics
H = model.components_                   # topics x words
print(model.reconstruction_err_)        # ||V - WH||_F`,
    example: "Topic modeling on news archives: NMF topics come out as clean word lists ('election, vote, senate…' vs 'goal, match, league…') that editors can label directly. It also powers parts-based image decomposition (faces split into eyes/nose/mouth parts, unlike PCA's ghostly eigenfaces) and audio spectrogram separation.",
    mistakes: [
      "Feeding NMF data with negative values (centered/standardized features) — the model is undefined; use counts, TF-IDF, magnitudes, or shift deliberately.",
      "Reading W/H magnitudes as comparable across components without normalizing — scale ambiguity means one topic can look 'bigger' purely by convention.",
      "Picking k by reconstruction error alone: error always falls with k. Use the elbow, topic coherence, or held-out likelihood.",
      "Expecting a unique solution: non-convex objective + permutation ambiguity means different seeds give different (equally good) topics — check stability across runs.",
    ],
    interview: [
      { q: "Why is NMF more interpretable than SVD for topics?", a: "Non-negativity forces additive parts: each topic only adds words. SVD components mix positive and negative loadings, so a component is a contrast, not a topic you can name." },
      { q: "Is the NMF objective convex?", a: "Convex in W alone and H alone, but not jointly — hence alternating updates, local minima, and initialization sensitivity (NNDSVD init helps)." },
    ],
    quiz: { q: "In document NMF, a row of H represents…", options: ["A document", "A topic's weights over words", "The reconstruction error", "A word embedding"], answer: 1, why: "V ≈ W·H: W is documents×topics, H is topics×words — each H row is one topic as a word distribution." },
  },
  "ml-factor-analysis": {
    id: "ml-factor-analysis",
    aliases: [],
    tagline: "Latent factors explain what features share; per-feature noise explains the rest — PCA never separates the two.",
    intuition: [
      "Factor Analysis models each observation as x = Λ·f + ε: a few latent factors f (ability, sentiment, market mood) loaded onto features through Λ, plus unique noise ε with its own variance ψᵢ per feature. The covariance decomposes as Σ = ΛΛᵀ + Ψ, where Ψ is diagonal — shared variance vs private variance, explicitly separated.",
      "PCA looks similar (Σ ≈ low-rank) but has no noise term: it must explain every feature's total variance, including pure noise, with its components. So PCA loadings are inflated by noise and PCA 'components' absorb idiosyncratic variance. FA instead asks only: what covariance do features share? A feature that is mostly noise gets small loadings and large ψ — FA downweights it automatically.",
      "In the viz, true loadings are λ = [0.9, 0.8, 0.7, 0.4, 0.2] with unique variance ψ = 0.3. Feature 5's communality is only 0.04/0.34 ≈ 12% — it is 88% private noise. Slide the assumed ψ: FA reconstruction error hits 0 exactly at the true ψ = 0.3, while rank-1 PCA is stuck at error 0.60 with inflated loadings (0.96 vs true 0.90).",
    ],
    dryRun: [
      "True model: λ = [0.9, 0.8, 0.7, 0.4, 0.2], ψ = 0.3 for all features. Σ = λλᵀ + 0.3·I; e.g. Cov(x₁,x₂) = 0.72, Var(x₁) = 0.81 + 0.3 = 1.11.",
      "Communalities λᵢ²/(λᵢ²+ψ): [73%, 68%, 62%, 35%, 12%] — feature 5 is mostly unique noise, barely part of the factor.",
      "FA with assumed ψ̂ = 0.3: reconstruction error 0.00. ψ̂ = 0 or 0.6: error 0.67. The diagonal Ψ is doing real work.",
      "Rank-1 PCA of the same Σ: eigenvalue 2.44, loadings [0.96, 0.85, 0.75, 0.43, 0.21] — every loading inflated above the true λ because PCA stuffs noise variance into the component; error 0.60.",
      "Estimation is by maximum likelihood (EM): E-step infers factor posteriors, M-step updates Λ and Ψ. Heywood cases (ψᵢ → 0) signal overfactoring.",
    ],
    math: [
      "x = Λf + ε,  f ~ N(0, I),  ε ~ N(0, Ψ), Ψ diagonal  ⇒  Σ = ΛΛᵀ + Ψ",
      "Communality of feature i: hᵢ² = Σⱼ Λᵢⱼ²; uniqueness ψᵢ = Var(xᵢ) − hᵢ²",
      "Fit by ML via EM; factor scores E[f|x] = Λᵀ(ΛΛᵀ + Ψ)⁻¹x",
      "Rotation indeterminacy: ΛR gives same Σ for orthogonal R — varimax rotation for interpretability",
    ],
    code: `from sklearn.decomposition import FactorAnalysis

fa = FactorAnalysis(n_components=2, rotation="varimax", random_state=0)
scores = fa.fit_transform(X)        # latent factor scores
print(fa.components_)               # loadings Lambda
print(fa.noise_variance_)           # uniqueness psi per feature`,
    example: "Psychometrics invented FA: IQ subtests (vocabulary, arithmetic, spatial) share a general factor g, each with test-specific noise. The same model prices assets (market/sector factors + idiosyncratic risk) and cleans survey data where each question is a noisy probe of a latent trait.",
    mistakes: [
      "Using PCA when the goal is latent-trait measurement: PCA components absorb noise and overstate how much features share.",
      "Interpreting unrotated loadings: any rotation fits equally well; rotate (varimax/oblimin) before naming factors.",
      "Ignoring Heywood cases (ψᵢ ≤ 0): they mean too many factors or a misspecified model, not a perfect feature.",
      "Forgetting FA assumes linear-Gaussian structure — ordinal Likert items and nonlinear relationships need extensions.",
    ],
    interview: [
      { q: "Factor Analysis vs PCA in one line?", a: "PCA decomposes total variance (Σ ≈ low-rank); FA decomposes shared covariance only (Σ = ΛΛᵀ + Ψ) with explicit per-feature noise. FA is a probabilistic latent-variable model; PCA is a variance-maximizing projection." },
      { q: "What is communality?", a: "The share of a feature's variance explained by the common factors, hᵢ²/Var(xᵢ). Low communality = the feature is mostly unique noise and contributes little to the factor." },
    ],
    quiz: { q: "In Σ = ΛΛᵀ + Ψ, the diagonal Ψ captures…", options: ["Factor correlations", "Per-feature unique (noise) variance", "Rotation", "Sample size"], answer: 1, why: "Ψ is each feature's private variance not shared through the factors — the term PCA lacks." },
  },
  "ml-linear-discriminant-analysis-lda-classifier": {
    id: "ml-linear-discriminant-analysis-lda-classifier",
    aliases: [],
    tagline: "The classifier LDA (not the topic model): project onto the one direction where classes are far apart and tight within.",
    intuition: [
      "Linear Discriminant Analysis — the classifier, unrelated to Latent Dirichlet Allocation topic modeling — finds the projection direction w maximizing Fisher's criterion: between-class scatter over within-class scatter, J(w) = (wᵀS_B w)/(wᵀS_W w). Classes should land far apart (numerator) and each class should stay compact (denominator). PCA maximizes total variance and can pick a direction where classes overlap completely; LDA is supervised, so it cannot.",
      "The optimum is closed-form: w ∝ S_W⁻¹(μ₁ − μ₂). The within-class covariance inverse 'whitens' the space first, so a direction along which classes naturally spread counts less. Under Gaussian classes with shared covariance, LDA is also the Bayes-optimal linear classifier, and the decision boundary is the perpendicular bisector in whitened space.",
      "In the viz, class means are (−1, −0.3) and (1, 0.8) with shared covariance [[1, 0.6], [0.6, 1]] — classes stretch diagonally. Slide the projection angle: at 45° (along the stretch) Fisher J = 3.00, accuracy ≈ 80.7%. The optimum near −4° gives J = 4.02, accuracy ≈ 84.2% — LDA tilts away from the noisy diagonal even though the means differ mostly along x.",
    ],
    dryRun: [
      "Δμ = μ₁ − μ₂ = (2, 1.1). S_W = [[1, 0.6], [0.6, 1]], S_W⁻¹ = (1/0.64)·[[1, −0.6], [−0.6, 1]].",
      "Optimal w ∝ S_W⁻¹Δμ = ((2 − 0.66)/0.64, (−1.2 + 1.1)/0.64) = (2.09, −0.16), angle ≈ −4.3°.",
      "Max Fisher ratio J = ΔμᵀS_W⁻¹Δμ = 2(2.09) + 1.1(−0.16) ≈ 4.02. Standardized separation d = √J ≈ 2.00, accuracy = Φ(d/2) = Φ(1.00) ≈ 84.2%.",
      "At 45°: projected mean gap = 0.707·(2 + 1.1) = 2.19, projected variance = 1.6, J = 2.19²/1.6 = 3.00, accuracy Φ(0.87) ≈ 80.7%.",
      "QDA relaxes shared covariance (each class its own Σ) giving quadratic boundaries — more flexible, more parameters, needs more data.",
    ],
    math: [
      "Fisher criterion: J(w) = (wᵀS_B w)/(wᵀS_W w),  w* ∝ S_W⁻¹(μ₁ − μ₂)",
      "Generative view: x|y=k ~ N(μ_k, Σ) shared Σ ⇒ log-odds linear in x",
      "Multiclass: up to min(K−1, d) discriminant directions (generalized eigenvalue problem)",
      "Shrinkage LDA (Ledoit–Wolf) regularizes S_W when d is large vs n",
    ],
    code: `from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
lda.fit(X_train, y_train)
print(lda.coef_, lda.explained_variance_ratio_)
Z = lda.transform(X_test)   # projection onto discriminant directions`,
    example: "Face recognition's classic Fisherfaces: PCA (Eigenfaces) keeps directions of max variance — often lighting, which swamps identity. LDA keeps directions separating people while suppressing within-person variation (lighting, expression), which is why Fisherfaces beat Eigenfaces with few images per person.",
    mistakes: [
      "Confusing LDA-the-classifier with LDA-the-topic-model (Latent Dirichlet Allocation) — same acronym, unrelated methods; always specify.",
      "Using LDA when class covariances differ wildly — the shared-Σ assumption breaks; QDA or logistic regression fits better.",
      "Feeding d ≫ n features: S_W is singular. Use shrinkage LDA or reduce dimension (PCA first, as in Fisherfaces).",
      "Assuming LDA needs Gaussian data to work at all — Fisher's criterion is distribution-free; Gaussianity only buys Bayes-optimality and calibrated posteriors.",
    ],
    interview: [
      { q: "LDA vs logistic regression?", a: "Both give linear boundaries. LDA is generative (models P(x|y) as Gaussian, shared Σ) and also yields projections; logistic is discriminative (models P(y|x) directly), usually more robust when Gaussian assumptions fail. LDA wins with tiny data and well-separated Gaussians." },
      { q: "Why does LDA beat PCA for classification projections?", a: "PCA is unsupervised — max variance may be within-class noise (lighting). LDA maximizes between/within scatter, directly optimizing class separability." },
    ],
    quiz: { q: "Fisher's criterion for LDA maximizes…", options: ["Total variance", "Between-class scatter / within-class scatter", "Margin to nearest points", "Likelihood of topics"], answer: 1, why: "J(w) = wᵀS_Bw / wᵀS_Ww — far-apart class means, tight classes. (And it's the classifier LDA, not topic-model LDA.)" },
  },
  "ml-kernel-ridge-regression-svr": {
    id: "ml-kernel-ridge-regression-svr",
    aliases: [],
    tagline: "Ridge regression in kernel space fits curves; SVR adds an ε-tube so small errors cost nothing and only tube-violators matter.",
    intuition: [
      "Kernel Ridge Regression solves ridge regression in the feature space implied by a kernel: predictions are f(x) = Σᵢ αᵢK(x, xᵢ) with α = (K + λI)⁻¹y. With an RBF kernel, each training point contributes a bump; γ controls bump width. Small γ = wide bumps, smooth underfit; large γ = narrow spikes memorizing noise. λ damps α like ridge shrinkage.",
      "Support Vector Regression keeps the kernel expansion but swaps squared loss for the ε-insensitive loss: errors inside a tube of half-width ε around f cost exactly zero; outside, cost grows linearly. Only points on or outside the tube become support vectors with non-zero α — the solution is sparse, and outliers pull linearly instead of quadratically. C trades tube violations against flatness, like SVM's margin tradeoff.",
      "In the viz, 14 noisy points from sin(2x): γ = 0.1 gives RMSE 0.59 (too smooth to follow the wave); γ = 0.5 gives 0.19; γ = 1.5 gives 0.15 but the curve starts chasing noise between points. Widen ε and fewer points sit outside the tube — in SVR those highlighted points are exactly the support vectors that define the fit.",
    ],
    dryRun: [
      "RBF kernel K(x, x′) = exp(−γ‖x−x′‖²): at γ = 0.5, distance 1 → K = e^(−0.5) ≈ 0.607; distance 2 → e^(−2) ≈ 0.135. Influence decays fast.",
      "KRR solve: α = (K + λI)⁻¹y with λ = 0.1 in the viz. Prediction at a new x is the α-weighted sum of bumps — every point contributes (dense α).",
      "Viz RMSE: γ = 0.1 → 0.586 (underfit), γ = 0.5 → 0.193, γ = 1.5 → 0.145 (fitting noise wiggles). Tune γ and λ together by CV.",
      "ε-insensitive loss: residual 0.35 with ε = 0.1 costs 0.35 − 0.1 = 0.25; residual 0.08 costs 0. Points inside the tube exert no pull on SVR's fit.",
      "At γ = 0.5, ε = 0.1, 10 of 14 viz points lie outside the tube — they'd be SVR support vectors; widen ε to 0.3 and most points fall inside, sparsifying the solution.",
    ],
    math: [
      "KRR: α = (K + λI)⁻¹y,  f(x) = Σᵢ αᵢK(x, xᵢ)  (closed form, O(n³))",
      "SVR: min ½‖w‖² + C·Σ(ξᵢ + ξᵢ*) s.t. |yᵢ − f(xᵢ)| ≤ ε + ξᵢ",
      "ε-insensitive loss: L(r) = max(0, |r| − ε)",
      "RBF bandwidth: γ = 1/(2ℓ²); scale features before kernel methods — distances are the model",
    ],
    code: `from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR

krr = KernelRidge(kernel="rbf", alpha=0.1, gamma=0.5).fit(X, y)
svr = SVR(kernel="rbf", C=10, epsilon=0.1, gamma=0.5).fit(X, y)
print(len(svr.support_))   # only tube violators define the SVR fit`,
    example: "SVR is a classic for small-data forecasting — electricity load, stock-index and sensor calibration with a few hundred points — where its sparsity and outlier-robust linear penalty beat squared loss. KRR shows up in molecular property prediction (kernel over molecular fingerprints) where n is small and smoothness priors matter.",
    mistakes: [
      "Skipping feature scaling: RBF distances are dominated by the largest-scale feature; γ becomes meaningless.",
      "Tuning γ without λ/C: bandwidth and regularization interact — grid-search them jointly with cross-validation.",
      "Using exact KRR/SVR on 100k+ rows: O(n³) solve / O(n²) kernel matrix. Switch to Nyström approximations, random Fourier features, or gradient boosting.",
      "Setting ε = 0 in SVR expecting ridge-like behavior — you lose sparsity and robustness; ε should reflect the noise level you consider 'free'.",
    ],
    interview: [
      { q: "KRR vs SVR — same kernel, what's different?", a: "Loss and sparsity. KRR: squared loss + ridge, closed-form α, all points contribute. SVR: ε-insensitive loss, QP solve, only support vectors (outside tube) contribute — sparser and outlier-robust." },
      { q: "What do γ and λ each control in KRR?", a: "γ = bump width (function complexity/locality); λ = shrinkage of α (noise tolerance). Large γ + small λ memorizes; small γ + large λ underfits. Tune jointly." },
    ],
    quiz: { q: "In SVR, a training point deep inside the ε-tube has…", options: ["The largest α", "α = 0 — it doesn't affect the fit", "Negative loss", "Infinite margin"], answer: 1, why: "ε-insensitive loss is flat inside the tube, so interior points exert no pull and get zero dual weight — only support vectors matter." },
  },
  "ai-mc-dropout-bayesian-approximation": {
    id: "ai-mc-dropout-bayesian-approximation",
    aliases: [],
    tagline: "Leave dropout ON at test time, run the network T times, and the spread of answers is your uncertainty estimate.",
    intuition: [
      "A normal network outputs one number with no idea how sure it is. MC Dropout (Gal & Ghahramani) observes that training with dropout is approximately Bayesian inference over weights: each dropout mask samples a thinned network from an approximate posterior. So at test time, keep dropout active, run T stochastic forward passes, and treat the outputs as posterior samples — mean is the prediction, variance is epistemic uncertainty.",
      "The variance behaves the way uncertainty should: near training data, all masks agree and variance is small; far from data (out-of-distribution), different sub-networks extrapolate differently and variance balloons. That makes it a cheap OOD detector and a signal for active learning — label the points where the model disagrees with itself.",
      "In the viz, T sampled curves fit sin(x) with dropout rate p. At p = 0.2, T = 30: predictive sd at x = 0 is 0.10, but at x = 2.5 (edge of the data) it is 0.16, and raising p to 0.5 widens the edge sd to 0.43. More samples T stabilizes the mean/variance estimates — T = 5 gives noisy uncertainty about the uncertainty.",
    ],
    dryRun: [
      "Viz model: base curve sin(x) plus 12 hidden-unit contributions, each kept with prob 1−p and rescaled by 1/(1−p) (inverted dropout), so E[sample] ≈ sin(x).",
      "p = 0.2, T = 30: at x = 0, mean −0.03, sd 0.10. At x = 2.5, mean 0.48 (sin 2.5 ≈ 0.60), sd 0.16 — wider where data thins.",
      "p = 0.5: sd at x = 2.5 grows to 0.43. Higher dropout = wider approximate posterior = more expressed uncertainty (but too high underfits the mean).",
      "Variance decomposition: total predictive variance = epistemic (variance of sample means, what MC dropout gives) + aleatoric (observation noise σ², needs a noise head).",
      "Classification version: average softmax over T passes; predictive entropy of the average minus average entropy = mutual information ≈ epistemic uncertainty (BALD).",
    ],
    math: [
      "Predictive: p(y|x) ≈ (1/T) Σₜ p(y|x, ŵₜ),  ŵₜ = maskₜ ⊙ W, mask ~ Bernoulli(1−p)",
      "Epistemic variance ≈ Varₜ[f_ŵₜ(x)]; total = epistemic + aleatoric σ²",
      "Dropout training ≈ variational inference: KL(q(W)‖p(W)) term hides in weight decay + dropout rate",
      "BALD acquisition: I(y; W|x) = H[E p(y|x,W)] − E[H p(y|x,W)]",
    ],
    code: `import torch

model.train()  # keep dropout ACTIVE at inference (the whole trick)
with torch.no_grad():
    samples = torch.stack([model(x) for _ in range(30)])  # T stochastic passes
mean = samples.mean(0)
epistemic_std = samples.std(0)   # uncertainty estimate`,
    example: "Medical imaging triage: an MC-dropout segmentation model flags scans where sampled masks disagree (high variance at tumor boundaries or on scanner types unseen in training) and routes them to a radiologist instead of auto-reporting. Same trick powers uncertainty-aware depth estimation in autonomous driving research.",
    mistakes: [
      "Calling model.eval() out of habit — that disables dropout and silently returns a single deterministic prediction with zero variance.",
      "Using T = 3–5 samples and trusting the variance: variance estimates need T ≈ 20–50 to stabilize; report the standard error.",
      "Treating MC-dropout variance as calibrated probability: it ranks uncertainty well but is often under-dispersed vs true posteriors — calibrate on held-out data.",
      "Applying dropout only in one late layer and expecting rich uncertainty: posterior approximation quality depends on dropout placement (before every weight layer in the original formulation).",
    ],
    interview: [
      { q: "Why does dropout at test time approximate Bayesian inference?", a: "Gal & Ghahramani showed dropout training minimizes a variational ELBO where q(W) is the distribution of masked weights. Sampling masks at test time samples from that approximate posterior, so output spread estimates epistemic uncertainty." },
      { q: "Epistemic vs aleatoric uncertainty?", a: "Epistemic = model ignorance, shrinks with more data (MC dropout/ensembles capture it). Aleatoric = inherent data noise, irreducible (needs a learned noise variance). Total predictive = sum of both." },
    ],
    quiz: { q: "MC Dropout uncertainty comes from…", options: ["Adding noise to inputs", "Variance across T forward passes with different dropout masks", "The softmax temperature", "Gradient magnitude"], answer: 1, why: "Each mask samples a sub-network from the approximate weight posterior; output variance across passes is epistemic uncertainty." },
  },
  "ai-deep-ensembles": {
    id: "ai-deep-ensembles",
    aliases: [],
    tagline: "Train M networks from different random seeds; where they agree, trust the answer — where they fight, you're out of distribution.",
    intuition: [
      "Deep Ensembles (Lakshminarayanan et al.) are embarrassingly simple: train M networks with different random initializations (and shuffled data order), average their predictions. Each net lands in a different loss basin — a different function that fits the training data equally well. Averaging improves accuracy and calibration; disagreement between members measures epistemic uncertainty.",
      "The key behavior: in-distribution, all members learned the same function, so they agree. Out-of-distribution, each basin extrapolates its own way, so predictions scatter. That scatter is a strong OOD signal — in benchmarks, deep ensembles remain the uncertainty method to beat, ahead of MC dropout and many Bayesian approximations, at the cost of M× training and inference compute.",
      "In the viz, members all equal sin(x) inside the data range |x| ≤ 2, then diverge with member-specific cubic-ish tails. At x = 1 every ensemble size gives mean 0.84, sd 0.00. At x = 4 (OOD): M = 3 → sd 0.82, M = 5 → mean −0.64, sd 1.33, M = 10 → sd 1.23. One network alone (M = 1) reports sd 0 everywhere — confident and wrong.",
    ],
    dryRun: [
      "Member functions: fᵢ(x) = sin(x) + cᵢ·max(0, |x|−2)²·sign(x), c = [−0.45, −0.20, 0.05, 0.25, 0.50, …] — identical in-distribution, divergent outside.",
      "x = 1 (in-distribution): all members 0.84, ensemble sd = 0.00 for any M. Agreement = confidence earned.",
      "x = 4 (OOD): tail term = cᵢ·4, members range from sin(4) − 1.8 ≈ −2.56 to sin(4) + 2.0 ≈ 1.24. M = 5: mean −0.64, sd 1.33.",
      "M = 1 at x = 4 predicts −2.56 with sd 0 — a single net cannot know it's extrapolating. Ensembling converts silent error into visible disagreement.",
      "Classification: average probabilities (not votes); predictive entropy of the average + member disagreement both flag OOD. M = 5 is the usual sweet spot.",
    ],
    math: [
      "Ensemble predictive: p(y|x) = (1/M) Σᵢ p(y|x, θᵢ), θᵢ from independent training runs",
      "Epistemic uncertainty ≈ Varᵢ[f_θᵢ(x)] (regression) or mutual information (classification)",
      "With Gaussian heads: total var = mean of member variances (aleatoric) + variance of member means (epistemic)",
      "Diversity sources: random init, data shuffling, bagging, adversarial training (diversity ↑ uncertainty quality)",
    ],
    code: `import torch

members = [train_model(seed=s) for s in range(5)]   # independent runs
with torch.no_grad():
    preds = torch.stack([m(x) for m in members])    # (M, batch, ...)
mean = preds.mean(0)
disagreement = preds.std(0)   # epistemic uncertainty / OOD signal`,
    example: "Weather forecasting and molecular property prediction use deep ensembles operationally: the ensemble spread drives risk decisions (evacuate or not, synthesize or not). In ML competitions, seed-ensembling 5–10 models is the most reliable last-point accuracy gain — and the disagreement map tells you which test points to distrust.",
    mistakes: [
      "Ensembling checkpoints from one run (snapshot ensembles) and expecting full diversity — same basin, correlated errors, underestimated uncertainty.",
      "Averaging logits instead of probabilities for classification uncertainty — probability averaging is the Bayesian model average; logit averaging overconfidents.",
      "Reporting ensemble mean accuracy but ignoring spread: the disagreement is half the product — wire it into abstention/OOD logic.",
      "Assuming M = 2 is enough: variance estimates from 2 members are extremely noisy; M ≥ 5 for stable uncertainty.",
    ],
    interview: [
      { q: "Why do deep ensembles beat MC dropout on uncertainty benchmarks?", a: "Members explore genuinely different loss basins (functional diversity), while dropout masks perturb one basin. More diverse functions → disagreement better reflects true posterior spread, especially OOD." },
      { q: "What's the cost of deep ensembles and how do you cut it?", a: "M× training + inference. Cuts: multi-head ensembles (shared trunk), BatchEnsemble rank-1 perturbations, distillation of the ensemble into one net (keeps accuracy, loses disagreement)." },
    ],
    quiz: { q: "Deep ensemble disagreement is high mainly when…", options: ["Input is in-distribution", "Input is out-of-distribution and members extrapolate differently", "M is large", "Labels are noisy"], answer: 1, why: "Members agree where data constrained them and diverge where it didn't — disagreement is an epistemic/OOD signal." },
  },
  "ai-bayesian-neural-networks": {
    id: "ai-bayesian-neural-networks",
    aliases: [],
    tagline: "Put a distribution over every weight, not a point value — predictions become averages over plausible networks.",
    intuition: [
      "A Bayesian Neural Network treats weights as random variables: prior p(W), likelihood p(D|W), posterior p(W|D) ∝ p(D|W)p(W). Prediction averages over the posterior — infinitely many networks weighted by plausibility. The posterior is intractable, so we approximate it: variational inference fits a tractable q(W) (usually Gaussian per weight, mean μ and width σ) by maximizing the ELBO = expected log-likelihood − KL(q‖p). The KL term is the price of moving weights away from the prior; the likelihood term rewards fitting data.",
      "The payoff over point estimates: principled uncertainty that grows away from data, automatic Occam's razor (complex functions must earn their KL cost), and resistance to overfitting small datasets. The costs: double the parameters (μ, σ per weight), trickier training (reparameterization trick: W = μ + σ·ε), and mean-field q underestimates posterior correlations.",
      "In the viz, f(x) = a·sin(b·x) with a, b ~ q = N(1, σ_q²) against prior N(1, σ_p²). Default σ_q = 0.3, σ_p = 1: sampled curves hug sin(x) near the data and fan out at the edges. KL per weight = log(1/0.3) + 0.09/2 − 0.5 ≈ 0.75 nats; two weights → KL ≈ 1.50, so ELBO = E[loglik] − 1.50. Widen σ_q toward σ_p and KL → 0 but predictions blur; shrink σ_q → 0 and you recover a point-estimate network with KL → ∞ penalty pressure.",
    ],
    dryRun: [
      "q = N(1, 0.3²), p = N(1, 1²) per weight. KL(q‖p) = log(σ_p/σ_q) + σ_q²/(2σ_p²) − ½ = log(3.33) + 0.045 − 0.5 ≈ 1.20 + 0.045 − 0.5 = 0.75 nats.",
      "Two weights (a, b): total KL ≈ 1.50. If E_q[log p(D|W)] = −12.0, ELBO = −12.0 − 1.50 = −13.50 (a lower bound on log-evidence).",
      "σ_q = σ_p = 1: KL = 0, but sampled functions vary wildly — likelihood term suffers. σ_q = 0.05: KL/weight = log(20) + ~0 − 0.5 ≈ 2.50 — sharp posterior must be bought with data.",
      "Sampling: W = μ + σ·ε, ε ~ N(0,1) (reparameterization) keeps gradients flowing into μ and σ during training.",
      "Prediction at x: average f over posterior samples; spread = epistemic uncertainty, growing with |x| in the viz as phase/amplitude uncertainty compounds.",
    ],
    math: [
      "ELBO = E_q[log p(D|W)] − KL(q(W)‖p(W)) ≤ log p(D)",
      "Gaussian KL: KL(N(μ_q,σ_q²)‖N(μ_p,σ_p²)) = log(σ_p/σ_q) + (σ_q² + (μ_q−μ_p)²)/(2σ_p²) − ½",
      "Reparameterization: W = μ + σ⊙ε, ε ~ N(0, I); train μ, log σ by SGD on −ELBO",
      "Alternatives: Laplace approximation (Gaussian at MAP), SWAG (Gaussian over SGD trajectory), HMC (exact, small nets)",
    ],
    code: `# Variational BNN layer (mean-field Gaussian weights), PyTorch sketch
import torch, torch.nn as nn

class BayesLinear(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.mu = nn.Parameter(torch.randn(d_out, d_in) * 0.1)
        self.log_sigma = nn.Parameter(torch.full((d_out, d_in), -3.0))
    def forward(self, x):
        sigma = torch.exp(self.log_sigma)
        W = self.mu + sigma * torch.randn_like(sigma)  # reparameterization
        return x @ W.T  # + KL(q||p) added to the loss`,
    example: "Drug discovery and materials science: BNNs over molecular properties tell chemists not just predicted activity but confidence, driving Bayesian optimization — synthesize the compound where predicted value + uncertainty (exploration bonus) is highest. Robotics uses BNN dynamics models so planners avoid states where the model admits ignorance.",
    mistakes: [
      "Forgetting to scale KL by dataset size (or minibatch fraction): KL is once per dataset, loglik sums over data — wrong scaling makes the prior dominate or vanish.",
      "Initializing σ too large: sampled weights destroy activations early in training; start σ small (log σ ≈ −3) and let data widen it.",
      "Believing mean-field posterior variance is calibrated: independent-weight q underestimates uncertainty; validate calibration on held-out/OOD data.",
      "Using BNNs where a point estimate + ensemble is cheaper and better: BNNs shine with small data and decision-making under uncertainty, not leaderboard accuracy.",
    ],
    interview: [
      { q: "What are the two ELBO terms fighting over?", a: "E_q[loglik] pulls q toward weights fitting data; KL(q‖p) pulls q toward the prior (regularization/Occam). Their balance is Bayesian model complexity control — no separate weight-decay tuning." },
      { q: "BNN vs deep ensemble vs MC dropout?", a: "All approximate posterior predictive. BNN: explicit q(W) via VI, principled but mean-field-limited. Ensembles: samples from different basins, empirically best uncertainty, M× cost. MC dropout: cheapest, one basin, weakest diversity." },
    ],
    quiz: { q: "In the ELBO, the KL(q‖p) term acts as…", options: ["Data likelihood", "A complexity penalty for moving weights from the prior", "Learning rate", "Label smoothing"], answer: 1, why: "ELBO = fit − KL: sharper/more-shifted posteriors must earn their keep in likelihood — automatic Occam's razor." },
  },
  "ai-evidential-deep-learning": {
    id: "ai-evidential-deep-learning",
    aliases: [],
    tagline: "One forward pass outputs evidence for each class; total evidence sets confidence, missing evidence becomes explicit 'I don't know'.",
    intuition: [
      "Evidential Deep Learning (Sensoy et al.) makes the network output non-negative evidence e_k for each class instead of probabilities. Evidence parameterizes a Dirichlet distribution over class probabilities: α_k = e_k + 1, strength S = Σ α_k. Predicted probability p_k = α_k/S, belief mass b_k = e_k/S, and vacuity u = K/S — the share of the opinion that is pure 'I don't know'. Lots of evidence → low vacuity, sharp beliefs; no evidence → u = 1, uniform probabilities, honest ignorance.",
      "This is Subjective Logic made trainable: the opinion (b₁…b_K, u) with Σb + u = 1 separates 'evidence for class A' from 'no evidence at all' — something softmax cannot express, since softmax must distribute probability 1 even on garbage inputs (the classic confident-on-OOD failure). Training minimizes expected cross-entropy under the Dirichlet plus a KL term that strips evidence from wrong classes.",
      "In the viz, evidence sliders default to e = [8, 1, 0]: S = 12, p = [0.75, 0.17, 0.08], belief = [0.67, 0.08, 0], vacuity u = 3/12 = 0.25. Hit the OOD preset e = [0.2, 0.1, 0.1]: S = 3.4, u = 0.88 — the model says 'almost no evidence' instead of guessing confidently. One forward pass, no sampling, no ensemble.",
    ],
    dryRun: [
      "e = [8, 1, 0] → α = [9, 2, 1], S = 12. p = α/S = [0.75, 0.167, 0.083].",
      "Belief b = e/S = [0.667, 0.083, 0]; vacuity u = K/S = 3/12 = 0.25. Check: 0.667 + 0.083 + 0 + 0.25 = 1.00 ✓.",
      "OOD preset e = [0.2, 0.1, 0.1] → S = 3.4, u = 3/3.4 ≈ 0.88, p ≈ [0.35, 0.32, 0.32] — near-uniform with explicit ignorance.",
      "Scale evidence ×10, e = [80, 10, 0]: S = 93, u = 0.032, p₁ = 81/93 ≈ 0.87 — same direction, much firmer opinion. Evidence magnitude = confidence, direction = class.",
      "Dissonance (conflicting evidence, e = [8, 8, 0]) gives low vacuity but split belief — different failure mode from ignorance, and EDL distinguishes them.",
    ],
    math: [
      "α_k = e_k + 1,  S = Σ_k α_k,  p_k = α_k/S,  b_k = e_k/S,  u = K/S,  Σb + u = 1",
      "Evidence activation: e = softplus/exp/ReLU on logits (must be ≥ 0)",
      "Loss: E_{p~Dir(α)}[−log p_y] + λ·KL(Dir(α̃)‖Dir(1)), α̃ removes correct-class evidence",
      "Regression variant: Normal-Inverse-Gamma prior → aleatoric + epistemic from one pass",
    ],
    code: `import torch, torch.nn.functional as F

logits = model(x)
evidence = F.softplus(logits)          # e_k >= 0
alpha = evidence + 1                   # Dirichlet parameters
S = alpha.sum(-1, keepdim=True)
probs = alpha / S
vacuity = alpha.shape[-1] / S.squeeze(-1)   # u = K/S: explicit ignorance`,
    example: "Autonomous-driving perception and medical triage prototypes use evidential heads to flag inputs the model has no evidence for (unseen weather, rare pathology) and hand them to humans — with single-pass latency that ensembles/MC-dropout can't match. OOD detection benchmarks show vacuity is a competitive OOD score from one forward pass.",
    mistakes: [
      "Reading p_k as confidence: p = [0.75, …] with u = 0.25 is a weaker opinion than p = [0.75, …] with u = 0.03. Report vacuity alongside probabilities.",
      "Training with plain cross-entropy on p: without the Dirichlet expected-CE + KL evidence regularizer, evidence magnitudes are meaningless.",
      "Expecting vacuity to be calibrated out of the box: evidence scale depends on λ and training length; threshold u on validation/OOD data.",
      "Using exp evidence activation carelessly — evidence explodes, u → 0 everywhere; softplus is the stable default.",
    ],
    interview: [
      { q: "What can EDL express that softmax cannot?", a: "Ignorance. Softmax forces Σp = 1 even with zero evidence (confident OOD guesses). EDL's vacuity u = K/S explicitly measures missing evidence, separating 'split evidence' from 'no evidence'." },
      { q: "EDL vs ensembles for uncertainty?", a: "EDL: one pass, deterministic, cheapest; uncertainty quality depends on training loss shaping evidence. Ensembles: M passes/models, empirically stronger OOD disagreement. EDL wins latency-critical settings." },
    ],
    quiz: { q: "Evidence e = [8, 1, 0] with K = 3 gives vacuity u = …", options: ["0", "0.25", "0.75", "1"], answer: 1, why: "S = (8+1)+(1+1)+(0+1) = 12, u = K/S = 3/12 = 0.25." },
  },
  "ai-selective-prediction-abstention": {
    id: "ai-selective-prediction-abstention",
    aliases: [],
    tagline: "A model allowed to say 'not sure — human, please' can be far more accurate on everything it does answer.",
    intuition: [
      "Selective prediction pairs a classifier with a confidence score and a threshold τ: answer only when confidence ≥ τ, abstain (route to a human, a bigger model, or a safe default) otherwise. Two numbers describe the tradeoff: coverage = fraction answered, selective risk = error rate on answered cases. Raising τ lowers coverage but also lowers risk — the risk–coverage curve is the honest performance summary of a system that can defer.",
      "This reframes deployment: 90% accuracy at 100% coverage may be worse than 99% accuracy at 80% coverage with humans handling the hardest 20%. The art is a confidence score that ranks correctness well (calibrated probabilities, ensemble agreement, evidential vacuity) and a τ chosen from the cost ratio: how expensive is an error vs an abstention?",
      "In the viz, 100 calibrated predictions have confidences from 0.50 to 0.99. At τ = 0.5: coverage 100%, accuracy 75%. At τ = 0.8: coverage 39%, accuracy 89.7%. At τ = 0.9: coverage 19%, accuracy 94.7%. The curve's steepness is the value of the confidence signal — a random confidence score gives a flat line (abstaining buys nothing).",
    ],
    dryRun: [
      "100 predictions, confidence c spread 0.50–0.99, correctness drawn calibrated (P(correct) = c). Overall accuracy at full coverage: 75%.",
      "τ = 0.7: keep 59 predictions (coverage 59%), selective accuracy 84.7% — abstaining on the least-confident 41% removed most errors.",
      "τ = 0.8: coverage 39%, accuracy 89.7%. τ = 0.9: coverage 19%, accuracy 94.7%. τ = 0.95: coverage 9%, accuracy 100% on this sample.",
      "Cost view: if an error costs 10× an abstention, expected cost at τ = 0.5 is 25 errors × 10 = 250; at τ = 0.8: ~4 errors × 10 + 61 abstentions = 101. Abstention wins.",
      "AURC (area under risk–coverage curve) summarizes ranking quality in one number — lower is better; compare confidence scores by AURC, not accuracy.",
    ],
    math: [
      "Coverage φ(τ) = P(conf ≥ τ); selective risk R(τ) = P(error ∧ conf ≥ τ)/φ(τ)",
      "Optimal τ: abstain when P(error|x)·cost_error > cost_abstain, i.e. conf < 1 − cost_abstain/cost_error",
      "AURC = ∫ R(φ) dφ — ranking quality of the confidence score",
      "Confidence sources: max-softmax (calibrate first), ensemble agreement, MC-dropout MI, evidential vacuity, margin",
    ],
    code: `import numpy as np

conf = probs.max(1)                 # confidence per prediction
tau = 0.8
answer = conf >= tau                # selective prediction mask
coverage = answer.mean()
selective_acc = (pred[answer] == y[answer]).mean()
# abstained cases -> human review / larger model / safe default`,
    example: "Medical AI triage: auto-report the 70% of scans the model is confident about, route 30% to radiologists — radiologist workload drops while system-level accuracy exceeds either alone. LLM serving uses the same idea as model cascading: small model answers confident queries, abstentions escalate to a frontier model.",
    mistakes: [
      "Thresholding raw softmax without calibration: modern nets are overconfident, so τ = 0.9 may still include many errors — temperature-scale on validation first.",
      "Reporting selective accuracy without coverage: 100% accuracy at 5% coverage is usually useless. Always report the pair (or the full curve).",
      "Choosing τ on the test set: tune τ on validation to hit a target risk/coverage, then freeze it.",
      "Ignoring distribution shift: coverage collapses when inputs drift (confidence drops) — monitor coverage in production as a drift alarm; that's a feature if you watch it.",
    ],
    interview: [
      { q: "How do you choose the abstention threshold?", a: "From costs: abstain when expected error cost exceeds abstention cost, τ ≈ 1 − cost_abstain/cost_error with calibrated confidence. Or fix a target selective risk on validation and pick τ achieving it at max coverage." },
      { q: "What makes a good confidence score for selective prediction?", a: "Ranking quality: errors should get lower confidence than correct predictions (low AURC). Calibration matters for threshold meaning, ranking matters for the tradeoff curve itself." },
    ],
    quiz: { q: "Raising the abstention threshold τ generally…", options: ["Increases coverage and risk", "Decreases coverage and selective risk", "Increases accuracy at full coverage", "Has no effect"], answer: 1, why: "Answering only high-confidence cases: fewer answered (coverage ↓), fewer errors among them (risk ↓) — the risk–coverage tradeoff." },
  },
};
