// Batch 14 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT14: Record<string, ConceptContent> = {
  "ml-polynomial-regression": {
    id: "ml-polynomial-regression",
    aliases: ["ml-interaction-terms"],
    tagline: "Still linear regression — but on x, x², x³… so the 'line' can bend, until it bends around the noise itself.",
    intuition: [
      "Polynomial regression feeds powers of the feature into an ordinary linear model: ŷ = β₀ + β₁x + β₂x² + … + βdx^d. The model is still linear in the coefficients β, so OLS, ridge and gradient descent all work unchanged — only the feature space grew. Degree 1 is a line, degree 2 a parabola, degree 3 an S-curve; each extra degree adds one more bend the curve is allowed to make.",
      "In the viz, drag the degree slider. Degree 1–2 underfits the sine-like truth; degree 3–5 tracks it closely; by degree 10–12 training RMSE keeps falling while error against the true function rises — the curve wiggles violently between points to chase noise. That divergence between train and test error is overfitting made visible, and it's why degree is a hyperparameter chosen by cross-validation, never by training error.",
      "Interaction terms are the multi-feature cousin: adding β₁₂x₁x₂ lets the effect of x₁ depend on x₂. Ice-cream ads work harder on hot days, so sales = 10 + 2·ads + 1·temp + 0.15·ads·temp — the marginal effect of ads is 2 + 0.15·temp, not a constant. Toggle the interaction in the viz and drag temperature. PolynomialFeatures(degree=2) in sklearn generates squares and all pairwise interactions together — powerful, and a fast route to thousands of features, so pair it with regularization.",
    ],
    dryRun: [
      "Data: x = −1…1, y ≈ sin(2.2x) + 0.5x + noise (14 points in the viz).",
      "Degree 1: best straight line. Train RMSE ≈ 0.35 — systematic misfit, residuals show a wave pattern.",
      "Degree 3: cubic captures the S-shape. Train RMSE drops to ≈ 0.12, near the noise level; error vs the true curve is also lowest around here.",
      "Degree 12: 13 coefficients for 14 points — the curve nearly interpolates every point (train RMSE 0.050) but oscillates between them, so true-function RMSE climbs to 0.318 — worse than the straight line. Classic Runge-style wiggle.",
      "Interaction check: ads effect at 10°C = 2 + 0.15×10 = 3.5 sales/ad; at 35°C = 2 + 5.25 = 7.25. Same ads, double the payoff — no additive model can express that.",
    ],
    math: [
      "ŷ = β₀ + β₁x + β₂x² + … + βdx^d  (linear in β, nonlinear in x)",
      "Interaction: ŷ = β₀ + β₁x₁ + β₂x₂ + β₁₂x₁x₂,  ∂ŷ/∂x₁ = β₁ + β₁₂x₂",
      "Features at degree d with p inputs: C(p+d, d) — p=20, d=2 → 231 features",
      "Always scale x before powers: x=100 → x³=10⁶ destroys conditioning",
    ],
    code: `from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

# degree=2 -> [1, x1, x2, x1^2, x1*x2, x2^2]  (squares + interactions)
model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    Ridge(alpha=1.0),          # regularization is not optional here
)
model.fit(X, y)`,
    example: "Dose–response and pricing curves: revenue vs discount is an inverted-U (too little discount, no lift; too much, margin dies). A degree-2 term captures the optimum in one interpretable model, and an ads×season interaction tells marketing when spend actually pays.",
    mistakes: [
      "Choosing degree by training R² — it always improves. Use cross-validation; the viz shows train and truth error moving in opposite directions past degree ~6.",
      "Extrapolating a high-degree polynomial outside the training range: x^12 explodes. Polynomial fits are interpolation tools only.",
      "Skipping feature scaling: raw powers create columns differing by orders of magnitude, wrecking both conditioning and ridge/lasso penalties.",
      "Interpreting individual β coefficients when interactions are present — β₁ is the effect of x₁ only when x₂ = 0. Center features first so that point is meaningful.",
    ],
    interview: [
      { q: "Is polynomial regression a linear model?", a: "Yes — linear in its parameters. The basis expansion φ(x) = [x, x², …] is fixed preprocessing; fitting is still OLS/ridge on β. That's why it inherits closed-form solutions and convexity." },
      { q: "Polynomial degree 10 vs a decision tree for a wiggly 1-D relationship?", a: "The polynomial is smooth and extrapolates (dangerously); the tree is piecewise-constant, can't extrapolate at all, but handles interactions and thresholds automatically. With noisy data and CV, splines/GAMs usually beat raw high-degree polynomials — local basis functions don't wiggle globally." },
    ],
    quiz: { q: "Degree goes 3 → 12: train RMSE falls, validation RMSE rises. Diagnosis?", options: ["Underfitting", "Overfitting — variance dominates", "Data leakage", "Learning rate too high"], answer: 1, why: "Extra degrees fit noise. The train/validation gap widening with capacity is the signature of overfitting; pick degree by CV and/or regularize." },
  },
  "ml-perceptron": {
    id: "ml-perceptron",
    aliases: ["ai-mlp-multi-layer-perceptron"],
    tagline: "One neuron draws one straight line — XOR proved that's not enough, and hidden layers are the fix.",
    intuition: [
      "A perceptron computes a weighted sum z = w₁x₁ + w₂x₂ + b and fires if z > 0. Geometrically that's a single straight decision boundary (a hyperplane in higher dimensions). It learns by nudging weights toward misclassified points, and Rosenblatt's convergence theorem guarantees it finds a separating line if one exists. AND and OR are linearly separable; XOR is not — the positive corners (0,1) and (1,0) sit diagonally opposite, and no single line isolates them. Minsky & Papert's 1969 book made this famous and chilled neural-net funding for a decade.",
      "An MLP (multi-layer perceptron) stacks a hidden layer between input and output. Each hidden unit draws its own line and passes a nonlinear activation (tanh/ReLU); the output unit combines those half-planes into regions no single line can express. In the viz the boundary morphs from one straight cut (perceptron, best 3/4 corners) into two pink islands (MLP, 4/4). Two hidden units already suffice for XOR; more units carve finer regions.",
      "The universal approximation theorem says one hidden layer with enough units can approximate any continuous function on a bounded domain. It says nothing about how many units, whether gradient descent finds them, or whether it generalizes — depth, data and regularization answer those in practice. But conceptually, every transformer block still contains an MLP; this two-layer toy is the atom of deep learning.",
    ],
    dryRun: [
      "XOR corners: (0,0)→0, (1,1)→0, (0,1)→1, (1,0)→1.",
      "Perceptron attempt: any line through the square leaves at least one corner on the wrong side — best score 3/4, cluster accuracy caps around 75%. Switch the viz to 'Perceptron only' and see the straight boundary.",
      "MLP with 2+ hidden units: unit A fires when x₁+x₂ > 0.5 (OR-like), unit B fires when x₁+x₂ > 1.5 (AND-like). Output = A − B: high only in the middle band where exactly one input is 1. XOR solved by composition.",
      "Training is backpropagation on the 4 corners (the viz really trains): at 100 epochs the boundary is blobby; by ~2500 epochs p ≈ 0.99/0.01 at the corners and cluster accuracy hits ~100%.",
      "Hidden units 2 → 8: boundary gets sharper/more curved, accuracy stays perfect — extra capacity is harmless here because the task is tiny; on real data it would need regularization.",
    ],
    math: [
      "Perceptron: ŷ = step(w·x + b); update w ← w + η(y − ŷ)x on mistakes",
      "MLP: h = tanh(W₁x + b₁),  ŷ = σ(w₂·h + b₂)",
      "XOR construction: ŷ = σ(k·[σ(x₁+x₂−0.5) − σ(x₁+x₂−1.5)])",
      "Universal approximation: 1 hidden layer, enough units ⇒ any continuous f on compact set",
    ],
    code: `from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import Perceptron

X = [[0,0],[0,1],[1,0],[1,1]]; y = [0,1,1,0]   # XOR
print(Perceptron().fit(X, y).score(X, y))        # 0.75 at best
mlp = MLPClassifier(hidden_layer_sizes=(4,), activation="tanh",
                    max_iter=3000, random_state=0).fit(X, y)
print(mlp.score(X, y))                            # 1.0`,
    example: "Every modern network is MLPs composed with structure: the feed-forward block in each transformer layer is a 2-layer MLP holding most of the model's parameters and much of its factual knowledge. Understanding why one layer of lines can't do XOR is understanding why depth exists.",
    mistakes: [
      "Thinking more hidden units always help: capacity without data/regularization memorizes noise. The theorem guarantees existence, not learnability or generalization.",
      "Forgetting the nonlinearity: stacked linear layers collapse into one linear map — an MLP with identity activations is just a perceptron with extra steps.",
      "Using the original perceptron update with probabilities: the step function has zero gradient, so modern training uses sigmoid/softmax + cross-entropy (logistic regression is the differentiable perceptron).",
      "Unscaled inputs into tanh/sigmoid saturate units at ±1 with near-zero gradient — standardize features first.",
    ],
    interview: [
      { q: "Why can't a single perceptron learn XOR, formally?", a: "Its boundary is one hyperplane. XOR positives are not linearly separable: (0,1) and (1,0) average to (0.5,0.5), same as the negatives' average — any linear score assigning both positives > t and both negatives < t contradicts linearity at the midpoint." },
      { q: "What does the hidden layer actually learn?", a: "A new representation: each unit is a learned feature (a soft half-plane detector). In the XOR solution the hidden units become OR and AND detectors, making the problem linearly separable in hidden space. Deep learning = learning the representation and the classifier jointly." },
    ],
    quiz: { q: "An MLP with NO nonlinear activations (all identity) is equivalent to…", options: ["A decision tree", "A single linear model / perceptron", "A kernel SVM", "XOR solver"], answer: 1, why: "Composition of linear maps is linear: W₂(W₁x) = (W₂W₁)x. Without nonlinearity, depth adds parameters but zero expressive power." },
  },
  "ml-autoencoders-bottleneck": {
    id: "ml-autoencoders-bottleneck",
    aliases: [],
    tagline: "Squeeze 64 numbers through a bottleneck of 4 and rebuild — the network must learn what actually matters.",
    intuition: [
      "An autoencoder is trained to copy its input to its output, but through a bottleneck: encoder compresses x (64 values) to a code z (say 4 numbers), decoder expands z back to x̂. Copying through a narrow pipe is impossible unless z captures the data's real structure — the manifold the data actually lives on. The reconstruction loss ‖x − x̂‖² is the only supervision; no labels needed.",
      "In the viz the patterns are generated from 4 underlying factors, and the linear autoencoder shown is exactly PCA: bottleneck 1–2 keeps the dominant variation but blurs class detail; at 4 dims reconstruction is nearly clean; beyond that, extra dims mostly encode noise. Watch 'variance kept' saturate — that elbow is the data's intrinsic dimensionality announcing itself. A nonlinear (deep) autoencoder bends the manifold instead of projecting flat, so it can compress curved structure PCA cannot.",
      "Denoising autoencoders train on corrupted input with the clean image as target, forcing z to capture signal rather than memorize pixels — drag the noise slider up and the reconstruction stays cleaner than the input. Variants power real systems: VAEs make z a smooth generative space, masked autoencoders (MAE, later in this batch) are autoencoders with 75% of the input deleted, and anomaly detection flags points whose reconstruction error is abnormally high.",
    ],
    dryRun: [
      "Input: 8×8 pattern = 64 numbers, generated from 4 latent factors + small noise (viz data).",
      "Bottleneck 1: z is one number; reconstruction is a scaled average pattern. Variance kept ≈ 71%, reconstruction MSE jumps ~40× vs the 4-dim code, classes blur together.",
      "Bottleneck 4: z recovers the 4 true factors. Variance kept = 99%, reconstruction MSE 0.0005 vs noisy-input MSE 0.0082, reconstruction visually matches, latent scatter (z₁,z₂) shows 3 clean class clusters nobody labeled.",
      "Bottleneck 16: variance kept → ~99% but the extra dims encode pixel noise — with noise slider high, reconstruction starts copying the corruption. Compression 64→16 is only 4×, and z is less meaningful.",
      "Denoising check: input noise MSE vs clean can be ~0.02 while reconstruction MSE is several times lower — the bottleneck acts as a learned filter.",
    ],
    math: [
      "z = encoder(x),  x̂ = decoder(z),  loss = ‖x − x̂‖²",
      "Linear AE with bottleneck d ≡ PCA top-d subspace (Baldi & Hornik, 1989)",
      "Variance kept = Σ_{k≤d} λₖ / Σ λₖ  (eigenvalues of covariance)",
      "Denoising AE: min E‖x − decoder(encoder(x + ε))‖²",
    ],
    code: `import torch, torch.nn as nn

class AE(nn.Module):
    def __init__(self, d=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, d))
        self.dec = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 64))
    def forward(self, x):
        z = self.enc(x)          # bottleneck code
        return self.dec(z), z

# train: loss = MSE(model(x_noisy), x_clean)  # denoising variant`,
    example: "Industrial anomaly detection: train an autoencoder on sensor traces from healthy machines only. A failing bearing produces patterns off the learned manifold → reconstruction error spikes → alarm, with zero labeled failures needed. Same trick flags fraud, network intrusions and defective parts on a production line.",
    mistakes: [
      "Bottleneck too wide (or skip connections) → identity shortcut: the network copies input without learning structure. The constraint is the whole point.",
      "Judging by reconstruction alone: a model can reconstruct well with a tangled, useless latent space. Check downstream use (clustering, anomaly separation, interpolation).",
      "Training on data containing the anomalies you want to detect — the AE happily learns to reconstruct them too, and errors stop signaling.",
      "Expecting PCA-level interpretability from deep AEs: latent dims are entangled and arbitrary up to rotation unless you add structure (VAE, sparsity, β penalties).",
    ],
    interview: [
      { q: "Autoencoder vs PCA?", a: "A linear AE with MSE loss spans the same subspace as PCA. Nonlinear AEs learn curved manifolds and can reconstruct with fewer dims, but lose PCA's closed form, orthogonality and exact variance accounting. PCA first; AE when structure is genuinely nonlinear." },
      { q: "How does a denoising AE differ from a vanilla AE, and why does it learn better features?", a: "Input is corrupted, target is clean. It cannot learn identity; z must capture the data-generating factors robust to corruption, which yields features that transfer. MAE/BERT-style masking is the same idea at scale." },
    ],
    quiz: { q: "Bottleneck raised from 4 to 60 dims on 64-dim input. Reconstruction improves but features get worse because…", options: ["Gradient vanishes", "Near-identity copying needs no structure in z", "PCA breaks", "Loss becomes negative"], answer: 1, why: "With almost no compression the network can pass pixels through; z stops being forced to encode the manifold. The bottleneck constraint creates the representation." },
  },
  "ml-metric-learning-triplet-loss": {
    id: "ml-metric-learning-triplet-loss",
    aliases: [],
    tagline: "Teach the embedding space itself: same class closer, different class farther — by at least a margin.",
    intuition: [
      "Classification asks 'which label?'; metric learning asks 'how similar?' — and learns an embedding where Euclidean distance means semantic similarity. Training uses triplets: an anchor, a positive (same class), a negative (different class). Triplet loss penalizes only violations: max(0, d(a,p)² − d(a,n)² + margin). If the negative is already farther than the positive by the margin, loss is zero and the triplet teaches nothing.",
      "In the viz, 30 points from 3 classes start overlapping (1-NN accuracy 83%). Drag training steps: gradient pushes anchor and positive together and the negative away, clusters crystallize, 1-NN accuracy climbs toward 100%. Raise the margin and clusters must separate further before loss switches off — but too large a margin makes most triplets permanently active and training unstable.",
      "This is the engine behind face recognition (FaceNet: 128-d embeddings, verify by distance threshold), product search, speaker ID and duplicate detection — anywhere new classes appear at test time, so a fixed classifier head can't work. The craft is triplet mining: random triplets quickly become too easy (zero loss); hard negatives (different class but close) teach the most, but the very hardest are often mislabeled. Semi-hard mining — negatives farther than the positive but within the margin — is the standard compromise.",
    ],
    dryRun: [
      "Step 0: anchor (class 1), positive same class, negative class 2 — distances in the readout: d(a,p) = 0.82, d(a,n) = 0.33 — the negative starts closer! Loss = 0.67 − 0.11 + 0.5 = 1.06 > 0: violation, gradients flow.",
      "Gradient wrt anchor ∝ 2(n − p): anchor moves away from negative, toward positive; positive is pulled to anchor; negative pushed from anchor. All three move.",
      "By step ~100–200 clusters separate; the highlighted triplet satisfies d(a,n)² ≥ d(a,p)² + margin, its loss hits 0, and 1-NN accuracy approaches 100%.",
      "Margin 0: training stops as soon as negatives are merely farther — clusters touch. Margin 2.0: separation demanded is huge, loss rarely reaches 0, embeddings spread to the walls.",
      "Mining reality check: after convergence most random triplets have zero loss — without hard-negative mining, each epoch wastes compute on triplets that teach nothing.",
    ],
    math: [
      "L = max(0, ‖f(a) − f(p)‖² − ‖f(a) − f(n)‖² + α),  α = margin",
      "Embeddings usually L2-normalized: ‖f‖ = 1, distance ↔ cosine similarity",
      "Semi-hard negative: d(a,p) < d(a,n) < d(a,p) + α (in squared terms)",
      "Verify: same person iff ‖f(x₁) − f(x₂)‖ < threshold (tuned on ROC)",
    ],
    code: `import torch, torch.nn.functional as F

# emb: (batch, d) L2-normalized embeddings; labels: (batch,)
# batch-hard mining: hardest positive + hardest negative per anchor
dist = torch.cdist(emb, emb)
same = labels[:, None] == labels[None, :]
hardest_pos = (dist + (~same) * -1e4).max(dim=1).values
hardest_neg = (dist + same * 1e4).min(dim=1).values
loss = F.relu(hardest_pos**2 - hardest_neg**2 + 0.3).mean()`,
    example: "Face unlock: your phone stores one 128-d embedding of your face. A new photo is embedded and compared by distance — no retraining, no classifier with your name in it, and it works for a person enrolled yesterday. Same pattern powers visual product search ('more like this') over catalogs that change hourly.",
    mistakes: [
      "Random triplet mining throughout training: once embeddings are decent, ~all random triplets have zero loss and learning stalls. Mine semi-hard/hard negatives.",
      "Hardest-negative mining from step one: the hardest negatives early are label noise and outliers; the model chases garbage. Ramp difficulty.",
      "Forgetting to normalize embeddings, then comparing distances across models/thresholds as if scale were meaningful.",
      "Evaluating with classification accuracy on training classes instead of verification/ retrieval metrics (ROC, Recall@K) on unseen classes — the actual use case.",
    ],
    interview: [
      { q: "Triplet loss vs contrastive loss vs InfoNCE?", a: "Contrastive: pairs, absolute distance targets. Triplet: relative ordering with margin — scale-free, but mining-sensitive. InfoNCE (SimCLR/CLIP): one positive vs many negatives in a softmax — uses all negatives at once, generally more sample-efficient; triplet remains common in face/speaker verification." },
      { q: "Why does face recognition use embeddings instead of a classifier?", a: "Test identities are unseen in training. A classifier head can't output a new person; an embedding + distance threshold generalizes to any new identity from one enrollment photo." },
    ],
    quiz: { q: "d(a,p)² = 0.4, d(a,n)² = 1.1, margin = 0.5. Triplet loss?", options: ["0.2", "0", "−0.2", "1.0"], answer: 1, why: "0.4 − 1.1 + 0.5 = −0.2 → max(0, −0.2) = 0. The negative is already farther by more than the margin; this triplet teaches nothing." },
  },
  "ml-conditional-random-fields-crf-sequence-labeling": {
    id: "ml-conditional-random-fields-crf-sequence-labeling",
    aliases: [],
    tagline: "Tagging a sequence isn't 6 independent decisions — a CRF scores whole label paths and Viterbi finds the best legal one.",
    intuition: [
      "Named-entity recognition labels each token (B-PER, I-PER, O, B-ORG…) in BIO scheme. A per-token classifier sees 'Sharma' and may output B-PER (begin a new person) even right after 'Priya' — locally plausible, globally absurd: two people can't start mid-name, and I-ORG can't appear without a preceding B-ORG. Independent decisions ignore label grammar.",
      "A linear-chain CRF scores an entire tag sequence: sum of emission scores (token↔tag compatibility, from features or a neural encoder) plus transition scores (tag↔tag compatibility, learned). Training maximizes the log-probability of the gold path against all possible paths (computed exactly with the forward algorithm); decoding finds the single best path with Viterbi dynamic programming — the same DP as HMMs, but discriminative: P(tags | tokens) modeled directly, no generative assumptions about the tokens.",
      "In the viz, independent argmax gets 4/6 (Sharma→B-PER, Google→I-ORG, both emission winners). CRF+Viterbi gets 6/6 because transitions B-PER→I-PER (+1.6) and O→I-ORG (−3.5) outweigh small emission gaps. This is why BiLSTM-CRF and BERT-CRF dominated NER for years, and CRF layers still sit on top of token classifiers wherever label structure matters (POS tagging, chunking, slot filling).",
    ],
    dryRun: [
      "Tokens: Priya Sharma joined Google in Bengaluru. Gold: B-PER I-PER O B-ORG O B-LOC.",
      "Independent argmax on emissions: Priya B-PER ✓ (2.6), Sharma B-PER ✗ (2.1 beats I-PER 2.0), joined O ✓, Google I-ORG ✗ (2.2 beats B-ORG 2.0), in O ✓, Bengaluru B-LOC ✓ → 4/6, two illegal transitions.",
      "Viterbi δ table (viz): δ_t(tag) = emission_t(tag) + max over previous tags [δ_{t−1}(prev) + transition(prev→tag)].",
      "At Sharma: via I-PER: δ(B-PER at Priya)=2.9 + trans 1.6 + emit 2.0 = 6.5; via B-PER: 2.9 − 2.0 + 2.1 = 3.0. I-PER wins the path despite losing the emission.",
      "At Google: I-ORG path pays O→I-ORG −3.5; B-ORG path gains O→B-ORG +0.5. Best complete path score = 18.9 vs independent path = 11.6 once illegal transitions are charged. Backtrace gives the gold sequence.",
    ],
    math: [
      "score(y|x) = Σₜ emitₜ(yₜ) + Σₜ trans(yₜ₋₁ → yₜ)",
      "P(y|x) = exp(score(y|x)) / Σ_{y'} exp(score(y'|x))  (partition via forward algorithm)",
      "Viterbi: δₜ(k) = emitₜ(k) + max_j [δₜ₋₁(j) + trans(j→k)], backtrace argmax",
      "Complexity O(T·K²) for T tokens, K tags — trivial for K≈10–50",
    ],
    code: `from torchcrf import CRF   # or sklearn-crfsuite for feature-based CRF

crf = CRF(num_tags=6, batch_first=True)
emissions = encoder(tokens)            # (batch, T, 6) from BiLSTM/BERT
loss = -crf(emissions, gold_tags, mask=mask)   # forward algorithm inside
best_path = crf.decode(emissions, mask=mask)   # Viterbi`,
    example: "Resume parsing and medical NER: 'Dr. Rao prescribed Metformin 500mg' — entity boundaries must be legal (I-DRUG only after B-DRUG) or downstream extraction breaks. A CRF head on a transformer encoder remains a cheap, reliable way to guarantee structurally valid spans.",
    mistakes: [
      "Per-token softmax + argmax for BIO tagging, then shipping illegal sequences (I-X without B-X) into downstream code that assumes valid spans.",
      "Confusing CRF with HMM: HMM models P(x,y) generatively with independence assumptions on observations; CRF models P(y|x) and can use arbitrary overlapping features of the whole input.",
      "Forgetting the partition function in training — CRF loss is sequence-level NLL, not per-token cross-entropy; implementations handle it, hand-rolled versions often don't.",
      "Expecting CRF transitions to fix weak emissions: transitions encode label grammar, not semantics. If the encoder can't tell ORG from LOC, grammar won't save it.",
    ],
    interview: [
      { q: "CRF vs HMM for sequence labeling?", a: "Both are chain-structured with Viterbi decoding. HMM is generative (models P(x|y)P(y), needs observation independence); CRF is discriminative (P(y|x) directly), allowing rich overlapping input features — almost always more accurate for tagging." },
      { q: "Why add a CRF on top of BERT instead of plain token classification?", a: "BERT emissions are strong but independent; the CRF adds learned transition constraints and sequence-level training, eliminating illegal BIO sequences and typically adding a point or two of span F1 — nearly free at K tags." },
    ],
    quiz: { q: "Emissions prefer I-ORG for 'Google' after 'joined' (O). A trained CRF still outputs B-ORG mainly because…", options: ["B-ORG has higher emission", "Transition O→I-ORG is heavily penalized; O→B-ORG is rewarded", "Viterbi ignores emissions", "Softmax temperature"], answer: 1, why: "Path score = emissions + transitions. The illegal O→I-ORG transition costs more than the small emission advantage, so the globally best path uses B-ORG." },
  },
  "ai-self-supervised-vision-simclr-dino": {
    id: "ai-self-supervised-vision-simclr-dino",
    aliases: [],
    tagline: "No labels, no problem: two crops of the same photo must agree — and that one constraint teaches semantics.",
    intuition: [
      "Labels are expensive; images are free. SimCLR manufactures supervision from augmentation: take one image, make two views (random crop, flip, color jitter, blur), and train an encoder so the two views' embeddings are close while views of different images are far. The loss is NT-Xent — a softmax classification where the positive view is the correct class among 2N−2 negatives in the batch. To solve it, the encoder must become invariant to crop/color while staying sensitive to content: cats end up near cats without anyone saying 'cat'.",
      "In the viz, 8 images × 2 views start scattered; training pulls dashed positive pairs together and pushes others apart, and same-class images cluster. Temperature τ controls how hard negatives are punished: low τ (0.05) concentrates gradient on the nearest, hardest negatives; high τ spreads it evenly. SimCLR's practical secrets were huge batches (negatives = batch), a projection head discarded after pretraining, and strong color augmentation — without color jitter the model cheats on color histograms.",
      "DINO drops negatives entirely: a student network matches a teacher's output distribution over learned prototypes for a different crop of the same image. The teacher is an exponential moving average of the student. Two anti-collapse tricks make it work — centering (subtract running mean, prevents one prototype dominating) and sharpening (low teacher temperature, prevents uniform output). DINO features famously segment objects with plain k-NN, and DINOv2 features are a default frozen backbone for vision tasks.",
    ],
    dryRun: [
      "Batch of 8 images → 16 views. For view i, positive = its twin; negatives = other 14 views.",
      "NT-Xent: sim(z_i, z_pos)/τ vs sim(z_i, z_neg)/τ through softmax; loss = −log p(positive). At init similarities are random, loss ≈ log(15) ≈ 2.7.",
      "Viz step 0 → 120: alignment (mean positive-pair distance) shrinks from ~1.5 toward ~0; spread grows from 2.0 to ~3.2 — the two metrics SimCLR balances (alignment + uniformity).",
      "τ = 0.05: softmax sharpens, gradient focuses on hardest negatives — clusters tighten fast but training can get unstable. τ = 0.6: gentle, uniform push, slower separation. Try both.",
      "DINO mode: no push-apart term at all; views pull toward class prototypes via teacher matching. Clusters still form — centering+sharpening prevent the degenerate 'everything identical' solution that pure attraction would cause.",
    ],
    math: [
      "NT-Xent: L_i = −log exp(sim(z_i,z_j)/τ) / Σ_{k≠i} exp(sim(z_i,z_k)/τ)",
      "sim = cosine similarity on L2-normalized projection-head outputs",
      "DINO: L = H(P_teacher(x₂), P_student(x₁)), teacher = EMA(student)",
      "Anti-collapse: centering P ∝ exp((g − c)/τ_t), sharpening τ_t ≪ τ_s",
    ],
    code: `# SimCLR core (PyTorch sketch)
z = projector(encoder(torch.cat([aug1(x), aug2(x)])))   # (2N, d)
z = F.normalize(z, dim=1)
sim = z @ z.T / 0.2                                     # temperature
sim.fill_diagonal_(-1e9)
targets = torch.cat([torch.arange(N, 2*N), torch.arange(0, N)])
loss = F.cross_entropy(sim, targets)                    # NT-Xent`,
    example: "Medical imaging and satellite photos, where labels need scarce experts: pretrain with SimCLR/DINO on millions of unlabeled scans, then fine-tune with a few hundred labeled ones. DINOv2-style frozen features + a linear head rival fully supervised models on many downstream vision benchmarks.",
    mistakes: [
      "Weak augmentation: without strong color jitter/crop, the model solves the task with low-level statistics (color histogram matching) and learns no semantics.",
      "Small batches with SimCLR: negatives come from the batch, so batch 32 gives a trivial task. Use large batches, memory banks (MoCo), or negative-free methods (DINO/BYOL).",
      "Keeping the projection head for downstream tasks: representations before the projector transfer better; the head absorbs augmentation-specific information.",
      "Assuming collapse can't happen without negatives — pure attraction collapses to a constant. BYOL/DINO work because of predictor asymmetry, EMA teacher, centering/sharpening — remove them and it degenerates.",
    ],
    interview: [
      { q: "SimCLR vs DINO: where do negatives come from?", a: "SimCLR explicitly repels other images in the batch (needs big batches). DINO has no negatives; collapse is prevented by centering + sharpening of the teacher distribution and the EMA teacher. DINO tends to give stronger k-NN/segmentation features; SimCLR is simpler to reason about." },
      { q: "Why does augmentation choice define what the model learns?", a: "The objective demands invariance to exactly the transformations applied. Crop+color jitter → invariant to framing and color, sensitive to shape/content. Augment away the signal your task needs (e.g. color for flower species) and pretraining actively hurts." },
    ],
    quiz: { q: "In SimCLR, removing color jitter from augmentations mainly causes…", options: ["Faster convergence to better features", "Shortcut learning via color histograms, weaker semantics", "Collapse to constant output", "Temperature becomes irrelevant"], answer: 1, why: "Views of one image share a color histogram; matching histograms solves NT-Xent without content understanding. Strong color distortion closes the shortcut." },
  },
  "ai-masked-autoencoders-mae": {
    id: "ai-masked-autoencoders-mae",
    aliases: [],
    tagline: "Delete 75% of the image and make the model imagine it back — BERT's trick, tuned for pixels.",
    intuition: [
      "Masked autoencoders apply BERT's masked-modeling to vision: split the image into patches (16×16), randomly mask 75% of them, run a ViT encoder only on the visible 25%, then a lightweight decoder reconstructs the missing pixels. The asymmetry is the design: the expensive encoder never sees masked patches (huge compute saving, ~3× faster pretraining), and the decoder — discarded afterward — does the hallucination work.",
      "Why 75%, when BERT masks 15%? Images are spatially redundant: neighboring patches are highly predictable, so masking 15% is a trivial inpainting exercise. At 75% the model must infer object-level structure — the viz shows this directly: at 25% masking reconstruction is easy; at 75% the house/tree/sun must be inferred from fragments; at 95% even a good model guesses. Reconstruction error in the viz rises with ratio, and encoder compute falls quadratically (attention is O(n²) in visible tokens).",
      "The learned encoder features transfer remarkably: MAE-pretrained ViTs fine-tune to state-of-the-art ImageNet accuracy and excel at dense tasks (segmentation, detection) because reconstructing missing regions forces spatial understanding. It's the same family as the autoencoder bottleneck from the ML track — but the 'bottleneck' is missing data rather than narrow width.",
    ],
    dryRun: [
      "Image → 8×8 = 64 patches in the viz (real MAE: 14×14=196 patches of 16×16 px).",
      "Mask 75%: encoder receives 16 patches + positional embeddings. Attention cost ∝ 16² vs 64² = 1/16 of full — readout shows ≈94% encoder compute saved.",
      "Decoder input: 16 encoded tokens + 48 learned mask tokens with positions → reconstructs all 64 patches; loss is MSE on masked patches only.",
      "Viz reconstruction (context diffusion, standing in for the learned decoder): sky/ground fill well; the roof and door — small distinctive structures — blur out when masked. A trained MAE decoder reconstructs them from object knowledge.",
      "Ratio sweep: 10% masking → error tiny, task trivial; 75% → hard but learnable; 95% → 3 visible patches, error saturates near guessing the mean image.",
    ],
    math: [
      "Mask ratio r = 0.75; encoder tokens n_vis = (1−r)·N",
      "Loss = (1/|masked|) Σ_{i∈masked} ‖patch_i − recon_i‖²  (normalized pixels)",
      "Encoder attention cost ∝ ((1−r)N)² = N²/16 at r=0.75",
      "Decoder discarded after pretraining; encoder + linear head fine-tuned",
    ],
    code: `# MAE pretraining sketch (timm / official MAE structure)
patches = patchify(image)                    # (B, 196, 768)
visible, mask, ids_restore = random_masking(patches, ratio=0.75)
latent = vit_encoder(visible)                # only 49 tokens!
recon = mae_decoder(latent, mask_tokens, ids_restore)
loss = ((recon - patches) ** 2).mean(dim=-1)[mask.bool()].mean()`,
    example: "Pretraining vision backbones for autonomous driving or medical scans where labeled data is scarce but raw images are plentiful: MAE on unlabeled dashcam footage, then fine-tune the encoder for detection/segmentation with a fraction of the labels a from-scratch model needs.",
    mistakes: [
      "Masking only 15% like BERT: image redundancy makes it trivial; the model learns local interpolation, not semantics. High masking is essential.",
      "Computing loss on visible patches too: encourages copying; MAE loss is on masked patches only.",
      "Feeding mask tokens into the encoder (BERT-style): wastes the compute advantage and creates pretrain/finetune mismatch — MAE's encoder sees only real patches, exactly like downstream.",
      "Expecting good linear-probe features without fine-tuning: MAE features are less linearly separable than contrastive (DINO) ones; they shine after fine-tuning or partial tuning.",
    ],
    interview: [
      { q: "Why can MAE mask 75% while BERT masks 15%?", a: "Language is information-dense — each word is hard to predict from neighbors. Images are spatially redundant — nearby patches nearly determine each other. High masking removes the redundancy so the task requires semantic inference." },
      { q: "MAE vs SimCLR/DINO pretraining trade-offs?", a: "Contrastive methods give immediately usable frozen features (k-NN, linear probe) but need careful augmentation/batch design. MAE is simpler, scales cleanly, trains faster per image, and fine-tunes excellently, but frozen features are weaker." },
    ],
    quiz: { q: "MAE's encoder is cheaper than a standard ViT forward pass mainly because…", options: ["It uses smaller patches", "It only processes the ~25% visible patches; attention is quadratic in tokens", "It skips positional embeddings", "The decoder does the encoding"], answer: 1, why: "Masked patches never enter the encoder. With 1/4 the tokens, self-attention cost drops ~16×, enabling much larger-scale pretraining." },
  },
  "ai-jepa-latent-prediction": {
    id: "ai-jepa-latent-prediction",
    aliases: [],
    tagline: "Don't predict every leaf — predict the representation. JEPA learns world structure by ignoring unpredictable detail.",
    intuition: [
      "Generative models (diffusion, pixel MAE, autoregressive video) must model everything in the signal, including inherently unpredictable detail: exact leaf positions, water sparkle, texture noise. Capacity and loss get spent on stuff that doesn't matter for understanding. JEPA (Joint-Embedding Predictive Architecture, LeCun) changes the target: encode the context, predict the embedding of the future/masked part in latent space, and compare against a target encoder's embedding of the actual future. The representation itself decides what's worth keeping.",
      "In the viz, both predictors know the object's trajectory perfectly. The pixel predictor still eats large MSE from the random detail field; the latent predictor pools detail away, so its error is orders of magnitude smaller. Drag 'unpredictable detail' up: pixel MSE explodes, latent MSE barely moves. That gap is the argument — in latent space, the predictable structure (object position, motion) dominates the loss, so learning focuses there.",
      "I-JEPA predicts masked image-block embeddings from visible context; V-JEPA extends to video, predicting future clip representations. The collapse risk is real — predicting embeddings can degenerate to constant vectors — and is controlled by the target encoder being an EMA of the context encoder with stop-gradient, similar in spirit to DINO/BYOL. JEPA is a bet on world models for planning: predict consequences in abstract space, where 'the cup falls' matters and pixel texture doesn't.",
    ],
    dryRun: [
      "Scene: an object moving across frames + random detail noise (viz). Frame slider = prediction target time.",
      "Pixel predictor outputs the clean structure; MSE vs actual frame ≈ detail variance — at detail 0.8 it's ≈ 0.15 even with perfect object knowledge.",
      "Latent predictor outputs pooled 3×3 features; detail averages out over 16-pixel blocks, MSE ≈ 0.01 — roughly 15× lower (readout shows the ratio), and a learned encoder that actively discards detail does far better than plain pooling.",
      "Detail = 0: both errors → ~0; the methods differ only when the world contains unpredictable detail — which real video always does.",
      "Training signal consequence: gradient from pixel loss is dominated by noise-chasing; gradient from latent loss is dominated by structure. Same data, different curriculum.",
    ],
    math: [
      "Context encoder f(x), predictor g, target encoder f̄ (EMA, stop-grad)",
      "Loss = ‖ g(f(context), Δ) − f̄(target) ‖²  in embedding space",
      "Pixel loss floor = Var(unpredictable detail); latent pooling cuts it ~1/block-size",
      "Collapse prevention: EMA target + stop-gradient (no negatives needed)",
    ],
    code: `# I-JEPA / V-JEPA core sketch
ctx_emb = encoder(context_patches)                 # visible part
pred = predictor(ctx_emb, target_positions)        # predict embeddings
with torch.no_grad():
    target_emb = ema_encoder(target_patches)       # stop-gradient target
loss = F.mse_loss(pred, target_emb)
ema_encoder.update(encoder, momentum=0.999)        # slow teacher`,
    example: "Video understanding and robotics world models: a robot planning a grasp needs to predict 'object moves left, then tips' — not the exact reflections on the table. V-JEPA-style latents are being explored as the prediction space for planning and anomaly detection in video.",
    mistakes: [
      "Treating JEPA as generative: it cannot produce images/video; it produces representations. If you need pixels out, you need a decoder/generative model on top.",
      "Removing stop-gradient/EMA target: predictor and encoder co-adapt to constant embeddings, loss 0, representation useless. Collapse prevention is load-bearing.",
      "Predicting embeddings of the same view (no masking/future gap): trivial identity task. The prediction must cross a gap — spatial blocks or time.",
      "Assuming latent prediction is automatically semantic: what's kept depends on architecture, masking strategy and data; JEPA can still latch onto shortcuts if the task allows.",
    ],
    interview: [
      { q: "JEPA vs MAE: both mask and predict — what's different?", a: "MAE reconstructs pixels of masked patches (generative target, decoder needed). JEPA predicts the target encoder's embeddings of masked/future parts (abstract target, no pixel decoder). JEPA's loss ignores unpredictable detail by construction; MAE's doesn't." },
      { q: "Why doesn't JEPA collapse to constant embeddings?", a: "The target comes from an EMA teacher with stop-gradient, so the encoder can't trivially chase its own output down; the predictor must match a slowly-moving, input-dependent target. Same family of tricks as BYOL/DINO — empirically stable, theoretically still studied." },
    ],
    quiz: { q: "Pixel-space video prediction loss stays high even for a perfect dynamics model because…", options: ["Optimizer failure", "Unpredictable detail (texture, noise) contributes irreducible MSE", "Frames are too large", "Attention is quadratic"], answer: 1, why: "Even knowing exactly where objects go, exact pixel detail is stochastic. That irreducible error dominates pixel loss — JEPA's motivation for predicting in latent space." },
  },
  "ai-alphafold-protein-structure-prediction": {
    id: "ai-alphafold-protein-structure-prediction",
    aliases: [],
    tagline: "Sequence in, 3D fold out: AlphaFold turned a 50-year grand challenge into a database lookup.",
    intuition: [
      "A protein is a chain of amino acids that folds into a precise 3D shape, and shape determines function — enzymes, antibodies, receptors. Determining shape experimentally (crystallography, cryo-EM) took months per protein; the sequence was known for ~200M proteins, structures for ~200k. AlphaFold2 (DeepMind, CASP14 2020) predicted structures at near-experimental accuracy, and AlphaFold DB now holds 200M+ predicted folds. Nobel Prize in Chemistry, 2024.",
      "The pipeline (step through the viz): build a multiple sequence alignment (MSA) of evolutionary relatives — columns that mutate in sync reveal residues in contact. The Evoformer (48 blocks) jointly refines the MSA representation and a pair representation (residue i vs j relationships) using row/column attention and triangle updates that enforce geometric consistency (if i is near k and k near j, i–j is constrained). The structure module then places residue frames in 3D with Invariant Point Attention and iterative refinement, recycling outputs back through the network.",
      "Every prediction ships with confidence: pLDDT per residue (0–100) and PAE (predicted aligned error) between residue pairs. High pLDDT (>90) regions are trustworthy to ~1Å; low pLDDT (<50) usually means intrinsically disordered — the protein genuinely has no fixed shape there. Reading confidence correctly is the difference between using AlphaFold and being misled by it.",
    ],
    dryRun: [
      "Input: 26-residue sequence in the viz (real proteins: 50–2000 residues).",
      "MSA: 8 aligned homologs shown (real: hundreds–thousands from sequence databases). Columns 5 and 19 covary — mutation in one is compensated in the other → likely touching in 3D.",
      "Evoformer: pair representation brightens where residues are close (contact map in viz); triangle updates propagate constraints until the map is geometrically consistent.",
      "Structure module: residues placed as rigid frames; IPA attends in 3D; helix (residues 1–10), loop (11–15), strand (16–26) emerge. Rotate the structure with the slider.",
      "pLDDT: helix/strand bars >90 (dark blue), loop dips to ~68 (yellow) — trust the backbone, treat loop coordinates as approximate. Mean pLDDT in the readout.",
    ],
    math: [
      "MSA repr: (N_seq × L × 256); pair repr: (L × L × 128)",
      "Triangle update: pair(i,j) ← Σ_k f(pair(i,k), pair(k,j)) — geometric consistency",
      "IPA: attention with 3D point queries/keys, invariant to global rotation/translation",
      "pLDDT ∈ [0,100] per residue; PAE(i,j) = expected position error of j when aligned on i",
    ],
    code: `# Using AlphaFold predictions (AlphaFold DB / ColabFold in practice)
# 1. Fetch predicted structure + confidence for a UniProt ID
#    https://alphafold.ebi.ac.uk/entry/P69905  (human hemoglobin alpha)
# 2. In the PDB file, B-factor column = pLDDT per residue
# 3. Filter: trust residues with pLDDT > 70 for backbone-level claims
structure = parse_pdb("AF-P69905-F1.pdb")
confident = [r for r in structure if r.bfactor > 70]`,
    example: "Drug discovery: a target protein with no experimental structure used to mean months of crystallography before docking studies could start. Now the AlphaFold model is downloaded in minutes, binding pockets inspected the same day — with pLDDT/PAE telling chemists which pocket regions to trust.",
    mistakes: [
      "Trusting low-pLDDT coordinates: below 50 the region is likely disordered; the drawn ribbon is a hallucinated placeholder, not a structure.",
      "Ignoring PAE for multi-domain proteins: each domain may be confident while their relative orientation is not — PAE blocks reveal that; pLDDT alone hides it.",
      "Expecting AlphaFold2 to model ligands, mutations' effects, or conformational change: AF2 predicts a single static apo structure; AlphaFold3 extends to complexes/ligands, and dynamics remain hard.",
      "Shallow MSA = weak prediction: orphan proteins with few homologs fold poorly. Check MSA depth before trusting output.",
    ],
    interview: [
      { q: "What information does the MSA provide that the single sequence doesn't?", a: "Coevolution: residue pairs in physical contact mutate in a correlated way across evolution to preserve the fold. The MSA makes those correlations visible — historically the key signal (DCA/contact prediction) that AlphaFold's Evoformer exploits end-to-end." },
      { q: "pLDDT vs PAE — when do you check each?", a: "pLDDT: per-residue local confidence (is this residue's position right?). PAE: pairwise relative-position confidence (are these two domains/residues correctly placed relative to each other?). Domain packing and interface claims need PAE." },
    ],
    quiz: { q: "A region has pLDDT = 42. Best interpretation?", options: ["Very accurate coordinates", "Likely intrinsically disordered — don't trust the drawn shape", "Sequencing error", "It binds a ligand"], answer: 1, why: "pLDDT < 50 is AlphaFold's signal for disorder/no fixed structure. The coordinates there are not meaningful, however pretty the ribbon looks." },
  },
  "ai-nerf-3d-gaussian-splatting": {
    id: "ai-nerf-3d-gaussian-splatting",
    aliases: [],
    tagline: "Two ways to store a 3D scene: inside a neural network's weights, or as millions of tiny fuzzy ellipsoids.",
    intuition: [
      "Novel-view synthesis: given photos of a scene, render it from a camera angle never photographed. NeRF (2020) represents the scene as an MLP: input (x,y,z, viewing direction) → output (color, density). Rendering a pixel means marching ~100+ sample points along the ray, querying the MLP at each, and alpha-compositing front-to-back (volume rendering). Quality was stunning; speed was not — seconds to minutes per frame.",
      "3D Gaussian Splatting (2023) flips representation: the scene is explicit — millions of 3D gaussians, each with position, covariance (shape/orientation), opacity and view-dependent color (spherical harmonics). Rendering projects gaussians to 2D splats, depth-sorts, and rasterizes like a game engine. Training optimizes gaussian parameters directly (densifying/pruning as needed) in minutes; rendering runs at 100+ FPS.",
      "In the viz both renderers draw the same 5-object scene from your orbiting camera — NeRF by marching 56 samples per ray through density, 3DGS by splatting 5 gaussians. Toggle between them: images are close (pixel-diff readout), work per pixel differs by an order of magnitude. Scale that to real scenes: NeRF's MLP queries dominate; splatting's rasterization is what GPUs are built for. The trade-off: 3DGS models are large explicit files and can artifact on thin structures; NeRF is compact and smooth but slow to train/render (accelerated variants blur the line).",
    ],
    dryRun: [
      "Camera at orbit 25° (viz): each pixel casts a ray into the scene.",
      "NeRF path: 56 samples along the ray; inside an object, density σ high → alpha = 1−exp(−σ·Δt); color accumulates as Σ Tᵢαᵢcᵢ where T is remaining transmittance. Front objects occlude back ones through T.",
      "3DGS path: each gaussian projects to a 2D ellipse (sigma from size/depth); pixel alpha = opacity·exp(−d²/2σ²); splats composited far-to-near. 5 splats vs 56 MLP queries per pixel here; millions vs hundreds in real scenes.",
      "Orbit to −80°…+80°: parallax shifts foreground/background correctly in both — that's the 3D consistency photos alone don't give you.",
      "Pixel-diff readout quantifies representation gap: soft gaussian edges vs volumetric density produce slightly different silhouettes — the visible signature of implicit vs explicit.",
    ],
    math: [
      "NeRF: F_θ(x, d) → (c, σ);  C(ray) = Σᵢ Tᵢαᵢcᵢ, αᵢ = 1 − exp(−σᵢδᵢ), Tᵢ = Π_{j<i}(1−αⱼ)",
      "Positional encoding: γ(p) = [sin(2⁰πp), cos(2⁰πp), …, sin(2^{L−1}πp)] for detail",
      "3DGS gaussian: G(x) = exp(−½(x−μ)ᵀΣ⁻¹(x−μ)), Σ = RSSᵀRᵀ (scale + rotation)",
      "Splat compositing: C = Σᵢ cᵢαᵢ Π_{j<i}(1−αⱼ) over depth-sorted gaussians",
    ],
    code: `# 3DGS training/rendering is done with dedicated tools (gsplat, nerfstudio)
# nerfstudio:  ns-train splatfacto --data ./scene_photos
#              ns-train nerfacto  --data ./scene_photos   (accelerated NeRF)
# Input: photos + camera poses from COLMAP (SfM) in both cases.
# Output: renderable scene; 3DGS exports a .ply of gaussians.`,
    example: "Real-estate and product visualization: photograph a room/object from ~50 angles, train 3DGS in minutes, then let customers orbit it smoothly in a browser at 60 FPS. Film VFX and digital twins use the same pipeline; NeRF variants remain popular where compactness or smooth interpolation matters more than frame rate.",
    mistakes: [
      "Feeding photos without accurate camera poses: both methods need COLMAP/SfM poses first; pose errors become floaters and blur.",
      "Expecting either to invent unseen regions: novel views interpolate between photographed angles; orbit far beyond coverage and artifacts explode.",
      "Treating 3DGS files as tiny: millions of gaussians × ~59 floats ≈ hundreds of MB uncompressed; compression is an active area.",
      "Confusing view-dependent color with geometry: shiny surfaces need spherical harmonics (3DGS) or direction input (NeRF); without them reflections smear into fake geometry.",
    ],
    interview: [
      { q: "NeRF vs 3DGS: implicit vs explicit — core trade-off?", a: "NeRF stores scene in MLP weights (compact, smooth, slow ray-marching render). 3DGS stores explicit gaussians (large files, fast rasterization, fast training). Quality comparable; 3DGS won real-time use, NeRF ideas persist in compact/hybrid representations." },
      { q: "What does volume rendering compute, intuitively?", a: "Each ray accumulates color from semi-transparent 'fog' samples: alpha from density, weighted by how much light survives (transmittance) from earlier samples. It's the differentiable version of ray tracing through participating media — differentiability is what lets photos train the field." },
    ],
    quiz: { q: "3DGS renders ~100× faster than vanilla NeRF mainly because…", options: ["It uses fewer photos", "Rasterizing explicit gaussians replaces per-sample MLP queries along each ray", "It renders at lower resolution", "Gaussians need no depth sorting"], answer: 1, why: "NeRF evaluates an MLP dozens of times per pixel. 3DGS projects explicit primitives and alpha-blends them — exactly what GPU rasterizers accelerate." },
  },
};
