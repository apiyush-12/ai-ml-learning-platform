// First interactive batch. Adding a batch later = add entries here + one viz component.
// `aliases` are other map concepts this page fully covers (marked built in nav).
export interface Quiz { q: string; options: string[]; answer: number; why: string }
export interface ConceptContent {
  id: string; // canonical concept id
  aliases: string[];
  tagline: string;
  intuition: string[];
  dryRun: string[];
  math: string[];
  code: string;
  example: string;
  mistakes: string[];
  interview: { q: string; a: string }[];
  quiz: Quiz;
}

export const CONTENT: Record<string, ConceptContent> = {
  "ml-linear-regression": {
    id: "ml-linear-regression",
    aliases: ["ml-slope-intercept", "ml-best-fit-line"],
    tagline: "Draw the one straight line that misses every point by as little as possible, overall.",
    intuition: [
      "Linear regression assumes the output moves in a straight-line relationship with the input: double the input, and the output changes by a fixed amount. The model is just two numbers — a slope (how steep) and an intercept (where it starts).",
      "Training means searching for the slope and intercept whose line sits closest to all the data points at once. 'Closest' is measured by MSE: square each vertical miss (residual), then average. Squaring punishes one big miss far more than several small ones, so the best line refuses to ignore any point badly.",
      "Drag the sliders and watch the residuals (the vertical threads) and the MSE. There is exactly one lowest MSE — finding it automatically is what training does.",
    ],
    dryRun: [
      "Data (hours studied → marks): (1, 40), (2, 50), (3, 65), (4, 75). Try slope = 12, intercept = 28.",
      "Predictions: x=1 → 40, x=2 → 52, x=3 → 64, x=4 → 76.",
      "Residuals (actual − predicted): 0, −2, +1, −1. Squares: 0, 4, 1, 1.",
      "MSE = (0+4+1+1)/4 = 1.5. Try slope = 10, intercept = 30: predictions 40, 50, 60, 70 → residuals 0, 0, 5, 5 → MSE = 12.5. Worse.",
      "So training keeps adjusting slope/intercept downhill on MSE until no small change improves it. That minimum is the best-fit line.",
    ],
    math: ["ŷ = m·x + b   (m = slope, b = intercept)", "MSE = (1/n) Σ (yᵢ − ŷᵢ)²", "OLS closed form: m = Σ(x−x̄)(y−ȳ) / Σ(x−x̄)²,  b = ȳ − m·x̄"],
    code: `from sklearn.linear_model import LinearRegression

X = [[1], [2], [3], [4]]      # hours studied
y = [40, 50, 65, 75]          # marks

model = LinearRegression().fit(X, y)
print(model.coef_, model.intercept_)   # slope, intercept
print(model.predict([[5]]))            # predict for 5 hours`,
    example: "House-price estimation: price ≈ slope × area + intercept. A slope of ₹6,000/sq ft means every extra square foot adds about ₹6,000 — an interpretable number a broker can actually use, which is why linear regression survives in industry despite fancier models.",
    mistakes: [
      "Extrapolating far beyond the training range (predicting marks for 30 hours of study) — the line has no idea the real relationship flattens.",
      "Feeding unscaled features with wildly different ranges into regularized regression — the penalty then hits features unfairly.",
      "Assuming correlation from the slope means causation. Ice-cream sales predict drowning incidents; neither causes the other.",
    ],
    interview: [
      { q: "Why square the residuals in MSE instead of using absolute error?", a: "Squaring makes the loss smooth and differentiable everywhere (absolute value has a kink at 0), and it penalizes large errors heavily. The cost: sensitivity to outliers — that's when MAE or Huber loss is preferred." },
      { q: "What assumptions does linear regression make?", a: "Linearity, independent errors, constant error variance (homoscedasticity), roughly normal residuals, and no strong multicollinearity between features." },
    ],
    quiz: { q: "A model's residuals are 2, −2, 2, −2. What is its MSE?", options: ["0", "2", "4", "16"], answer: 2, why: "Squares are 4, 4, 4, 4; the average is 4. Signs disappear — that's the point of squaring." },
  },
  "ml-gradient-descent": {
    id: "ml-gradient-descent",
    aliases: ["ml-learning-rate", "ml-convergence"],
    tagline: "Walk downhill on the loss curve, one step at a time, feeling the slope under your feet.",
    intuition: [
      "Imagine standing on a hillside in fog. You can't see the valley, but you can feel which way the ground slopes. Gradient descent does exactly that: compute the slope (gradient) of the loss at your current parameter, then step in the opposite direction.",
      "The learning rate is your stride length. Too small and you crawl — thousands of steps. Too large and you leap over the valley, landing higher on the other side, possibly diverging to infinity.",
      "Try the learning-rate slider: around 0.1–0.3 the ball settles smoothly; push past ~0.9 and watch it bounce and explode.",
    ],
    dryRun: [
      "Loss L(w) = (w − 3)². Start at w = 0, learning rate η = 0.1. Gradient = 2(w − 3).",
      "Step 1: gradient = 2(0−3) = −6. w ← 0 − 0.1×(−6) = 0.6. Loss: 9 → 5.76.",
      "Step 2: gradient = 2(0.6−3) = −4.8. w ← 0.6 + 0.48 = 1.08. Loss → 3.69.",
      "Step 3: gradient = −3.84. w ← 1.464. Each step shrinks because the slope flattens near the minimum w = 3.",
      "With η = 1.1 instead: w jumps 0 → 6.6 → −1.32 → … overshooting further each time. Divergence.",
    ],
    math: ["w ← w − η · ∂L/∂w", "η = learning rate (step size)", "Convergence: gradient ≈ 0 at the minimum"],
    code: `w, lr = 0.0, 0.1
for step in range(20):
    grad = 2 * (w - 3)        # d/dw of (w-3)^2
    w = w - lr * grad
    print(step, round(w, 4), round((w - 3) ** 2, 4))`,
    example: "Every neural network you have ever used — including the LLM behind this platform — was trained by gradient descent (via Adam, its smarter cousin) on billions of parameters. The foggy-hillside rule scales from one parameter to a trillion.",
    mistakes: [
      "Learning rate too high: loss oscillates or becomes NaN. Too low: training 'works' but never arrives.",
      "Forgetting feature scaling: one feature 1000× larger makes the loss valley a narrow canyon, and descent zigzags.",
      "Thinking gradient descent finds the global minimum — in deep networks it finds a good-enough local valley.",
    ],
    interview: [
      { q: "Batch vs stochastic vs mini-batch gradient descent?", a: "Batch uses all data per step (stable, slow). Stochastic uses one sample (fast, noisy). Mini-batch (32–512 samples) is the practical middle ground and what frameworks use by default." },
      { q: "Why does the gradient shrink near the minimum?", a: "The loss curve flattens at the bottom, so its derivative approaches 0 — steps naturally get smaller, which is why plain GD slows down at the end." },
    ],
    quiz: { q: "Loss is increasing every step and exploding. Most likely cause?", options: ["Learning rate too small", "Learning rate too large", "Too much data", "Gradient is zero"], answer: 1, why: "Overshooting the minimum by more each time is the signature of a too-large learning rate." },
  },
  "ml-logistic-regression": {
    id: "ml-logistic-regression",
    aliases: ["ml-sigmoid-function", "ml-classification-threshold", "ml-decision-boundary"],
    tagline: "Linear regression's score, squashed by the sigmoid into an honest probability.",
    intuition: [
      "Logistic regression first computes the same straight-line score as linear regression: z = m·x + b. But a score of 7.3 or −2.1 isn't a probability. The sigmoid function squashes any real number into (0, 1): large positive z → near 1, large negative → near 0, z = 0 → exactly 0.5.",
      "The threshold turns probability into a decision. At 0.5, 'more likely than not' wins. But the right threshold depends on cost: a cancer screen wants a low threshold (catch everything, accept false alarms); a spam filter wants a high one (never eat a real email).",
      "Move the threshold slider and watch points flip class — the model doesn't change at all, only the decision rule does.",
    ],
    dryRun: [
      "Model: z = 1.2·(hours) − 3. A student studied 4 hours: z = 4.8 − 3 = 1.8.",
      "Sigmoid: p = 1/(1+e^−1.8) = 1/(1+0.165) ≈ 0.858. So 85.8% chance of passing.",
      "At threshold 0.5 → predict Pass. At a strict threshold 0.9 → predict Fail. Same model, different decision.",
      "Training adjusts m and b to minimize log-loss: confident wrong predictions are punished brutally (−log(0.01) ≈ 4.6 vs −log(0.5) ≈ 0.69).",
    ],
    math: ["z = m·x + b", "p = σ(z) = 1 / (1 + e^(−z))", "Log-loss = −[ y·log p + (1−y)·log(1−p) ]", "Decision: predict 1 if p ≥ threshold"],
    code: `from sklearn.linear_model import LogisticRegression

X = [[1], [2], [3], [4], [5], [6]]   # hours studied
y = [0, 0, 0, 1, 1, 1]               # pass?
model = LogisticRegression().fit(X, y)
print(model.predict_proba([[3.5]]))  # [[p_fail, p_pass]]`,
    example: "Credit-card fraud detection: the model outputs p(fraud). The bank sets the threshold low (say 0.2) because missing one fraud costs far more than one annoying verification call.",
    mistakes: [
      "Calling it 'regression' and expecting a continuous output — it classifies; the regression is on log-odds.",
      "Always using threshold 0.5 on imbalanced data (99% negative class) — the model can predict 'never' and look 99% accurate.",
      "Using plain linear regression for classification: predictions escape [0,1] and outliers drag the boundary.",
    ],
    interview: [
      { q: "Why sigmoid and not a step function?", a: "A step function has zero gradient almost everywhere, so gradient descent can't learn. Sigmoid is smooth and differentiable, and its output reads as a probability." },
      { q: "What does the coefficient mean in logistic regression?", a: "A one-unit increase in the feature multiplies the odds of the positive class by e^coefficient (log-odds change by the coefficient itself)." },
    ],
    quiz: { q: "If z = 0, what probability does the sigmoid output?", options: ["0", "0.25", "0.5", "1"], answer: 2, why: "σ(0) = 1/(1+e⁰) = 1/2. The decision boundary is exactly where z crosses 0." },
  },
  "ml-k-means-clustering": {
    id: "ml-k-means-clustering",
    aliases: ["ml-centroid", "ml-clustering", "ml-sse-inertia"],
    tagline: "Pick K centers, let every point join its nearest center, move centers to the middle of their members — repeat until nothing moves.",
    intuition: [
      "K-Means groups unlabeled points into K clusters with two alternating steps. Assignment: each point joins the nearest centroid. Update: each centroid moves to the mean of its assigned points. Repeat — the clusters tighten until assignments stop changing.",
      "Notice what the algorithm never does: it never sees labels. The structure (three natural groups here) emerges purely from distances.",
      "Press Step to walk one iteration at a time, or Play to watch it converge. Reset re-scatters the starting centroids — different starts can end in different clusterings, which is why K-Means++ initialization exists.",
    ],
    dryRun: [
      "Points: A(1,1), B(1,2), C(8,8), D(9,8). K=2, centroids start at (1,1) and (9,8).",
      "Assign: A,B are nearest centroid 1; C,D nearest centroid 2.",
      "Update: centroid 1 → mean of A,B = (1, 1.5). Centroid 2 → mean of C,D = (8.5, 8).",
      "Re-assign: nothing changes → converged. Inertia (SSE) = sum of squared distances to centroids = 0.25+0.25+0.25+0.25 = 1.0.",
    ],
    math: ["Assign: cluster(i) = argmin_k ‖xᵢ − c_k‖²", "Update: c_k = mean of points in cluster k", "Inertia / SSE = Σ ‖xᵢ − c_{cluster(i)}‖²  (always decreases)"],
    code: `from sklearn.cluster import KMeans

X = [[1,1],[1,2],[8,8],[9,8],[2,1],[8,9]]
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
print(km.labels_)          # cluster of each point
print(km.cluster_centers_) # centroid coordinates
print(km.inertia_)         # SSE — lower is tighter`,
    example: "Customer segmentation: cluster shoppers by (visits/month, average spend) into K=4 groups — bargain hunters, loyal regulars, big spenders, window shoppers — then market to each differently.",
    mistakes: [
      "Not scaling features: a feature measured in rupees (0–100000) drowns one measured in years (0–80) in distance calculations.",
      "Choosing K by gut feel — use the elbow method or silhouette score, and sanity-check clusters make business sense.",
      "Expecting K-Means to find non-spherical clusters (rings, moons): it assumes round blobs of similar size. DBSCAN handles odd shapes.",
    ],
    interview: [
      { q: "Does K-Means always converge?", a: "Yes — each assignment+update step never increases inertia, and there are finitely many assignments, so it must reach a fixed point. But it's a local optimum, hence multiple restarts (n_init)." },
      { q: "K-Means vs hierarchical clustering?", a: "K-Means needs K upfront and is fast on large data; hierarchical builds a full merge tree (dendrogram) with no K needed but is O(n²) or worse." },
    ],
    quiz: { q: "After an update step, what happens to inertia (SSE)?", options: ["It can increase", "It never increases", "It becomes zero", "It stays exactly equal"], answer: 1, why: "Moving each centroid to its cluster mean is exactly the move that minimizes squared distances — inertia only falls or stays." },
  },
  "ml-confusion-matrix": {
    id: "ml-confusion-matrix",
    aliases: ["ml-precision", "ml-recall-sensitivity", "ml-f1-score", "ml-accuracy", "ml-true-positive-true-negative", "ml-false-positive-false-negative"],
    tagline: "Four boxes that tell the truth accuracy hides: what you caught, what you missed, what you falsely accused.",
    intuition: [
      "Every classification lands in one of four boxes. True Positive: predicted yes, actually yes. False Positive: predicted yes, actually no (false alarm). False Negative: predicted no, actually yes (the miss). True Negative: predicted no, actually no.",
      "Precision asks: 'Of everything I flagged, how much was real?' Recall asks: 'Of everything real, how much did I catch?' They trade off — flag more and recall rises while precision falls. F1 is their harmonic mean, a single number that refuses to let either collapse.",
      "Drag the four sliders. Then try the classic trap: 990 TN, 10 FN, 0 TP, 0 FP — accuracy is 99% and the model is useless.",
    ],
    dryRun: [
      "Disease test on 100 people: TP=8, FP=4, FN=2, TN=86.",
      "Precision = TP/(TP+FP) = 8/12 ≈ 0.67. A third of positive results are false alarms.",
      "Recall = TP/(TP+FN) = 8/10 = 0.80. We catch 80% of actual cases; 2 sick people were missed.",
      "F1 = 2·P·R/(P+R) = 2·0.67·0.80/1.47 ≈ 0.73. Accuracy = 94/100 = 94% — sounds great, hides the 2 misses.",
    ],
    math: ["Precision = TP / (TP + FP)", "Recall = TP / (TP + FN)", "F1 = 2·P·R / (P + R)", "Accuracy = (TP + TN) / total"],
    code: `from sklearn.metrics import confusion_matrix, classification_report

y_true = [1,1,0,0,1,0,1,0]
y_pred = [1,0,0,0,1,1,1,0]
print(confusion_matrix(y_true, y_pred))  # [[TN, FP], [FN, TP]]
print(classification_report(y_true, y_pred))`,
    example: "Airport security vs spam filter: security optimizes recall (missing one threat is catastrophic, false alarms are cheap). A spam filter optimizes precision (eating one real job offer is worse than seeing ten spam mails). Same matrix, opposite priorities.",
    mistakes: [
      "Reporting accuracy on imbalanced data — predicting the majority class always can score 99%.",
      "Swapping FP and FN. Memory hook: the second word is what you predicted; 'False' means you were wrong.",
      "Optimizing F1 when costs are asymmetric — a medical screen should weight recall higher (F-beta score).",
    ],
    interview: [
      { q: "When is precision more important than recall?", a: "When false positives are expensive: spam filters, fraud blocks that freeze real customers, recommendation slots. Recall wins when misses are expensive: disease screening, security, search." },
      { q: "Why harmonic mean for F1 instead of average?", a: "Harmonic mean punishes imbalance: P=1.0, R=0.1 averages to 0.55 but F1 is 0.18 — correctly exposing a model that barely catches anything." },
    ],
    quiz: { q: "TP=90, FP=10, FN=30. What is recall?", options: ["0.90", "0.75", "0.69", "0.30"], answer: 1, why: "Recall = TP/(TP+FN) = 90/120 = 0.75. (Precision would be 90/100 = 0.90.)" },
  },
};

Object.assign(CONTENT, {
  "ai-token": {
    id: "ai-token",
    aliases: ["ai-tokenization", "ai-token-id", "ai-vocabulary"],
    tagline: "LLMs don't read words or letters — they read tokens, the chunks text gets chopped into first.",
    intuition: [
      "A token is a chunk of text from a fixed vocabulary — often a common word ('the'), a word-piece ('token' + 'ization'), a punctuation mark, or a few characters. Tokenization is the chopping step that turns raw text into a list of token IDs, the only thing the model ever sees.",
      "Why not whole words? English has endless word forms; a fixed vocabulary of ~50k–200k subword pieces (learned by BPE or WordPiece) can spell anything, including words never seen in training. Rare words split into more pieces — which is why models are oddly bad at spelling and counting letters.",
      "Type anything below and watch it split. Notice spaces attach to the following word ('␣the'), numbers split digit-wise in many tokenizers, and unusual words fragment.",
    ],
    dryRun: [
      "Text: 'Tokenization is fun!' A BPE tokenizer might produce: ['Token', 'ization', ' is', ' fun', '!'] — 5 tokens.",
      "Each token maps to an ID from the vocabulary: e.g. 'Token' → 39930, 'ization' → 2065, ' is' → 374, ' fun' → 1257, '!' → 0. (Exact IDs depend on the tokenizer.)",
      "The model receives [39930, 2065, 374, 1257, 0] — pure integers. All meaning must be rebuilt from these via embeddings.",
      "Rule of thumb: 1 token ≈ 0.75 English words ≈ 4 characters. A 1000-word essay ≈ 1300 tokens — that's what context windows and API bills count.",
    ],
    math: ["text → [t₁, t₂, …, tₙ],  tᵢ ∈ vocabulary (size ~50k–200k)", "BPE: repeatedly merge the most frequent adjacent pair until vocab size is reached", "Context window = max tokens the model can attend over at once"],
    code: `# pip install tiktoken  (OpenAI's tokenizer library)
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
ids = enc.encode("Tokenization is fun!")
print(ids)                                # list of token IDs
print([enc.decode([i]) for i in ids])     # back to pieces`,
    example: "API pricing is per token: if a model charges per 1M tokens, your 1300-token essay costs 1300 units regardless of word count. Code and non-English text tokenize less efficiently, so they cost more for the same meaning.",
    mistakes: [
      "Assuming 1 word = 1 token when estimating context or cost — it's roughly 1.33 tokens per English word, worse for code/other languages.",
      "Expecting the model to 'see' letters inside a token — 'strawberry' may be 2–3 tokens, so counting r's is genuinely hard for it.",
      "Forgetting special tokens (BOS/EOS/PAD) also occupy context and shape behavior.",
    ],
    interview: [
      { q: "BPE vs WordPiece vs SentencePiece?", a: "BPE merges most-frequent pairs greedily (GPT family). WordPiece merges pairs that maximize likelihood (BERT). SentencePiece treats text as raw bytes/characters including spaces, so no pre-tokenization is needed (T5, LLaMA)." },
      { q: "Why do LLMs struggle with arithmetic on long numbers?", a: "Numbers tokenize inconsistently (e.g. '1234' as '12'+'34' in one context, differently in another), so digit alignment — essential for column arithmetic — is scrambled." },
    ],
    quiz: { q: "Roughly how many tokens is a 750-word English essay?", options: ["~500", "~750", "~1000", "~3000"], answer: 2, why: "At ~0.75 words per token, 750 words ≈ 1000 tokens." },
  },
  "ai-embedding": {
    id: "ai-embedding",
    aliases: ["ai-embedding-dimension-d-model", "ai-contextual-embedding"],
    tagline: "Meaning turned into coordinates: words used in similar contexts land near each other in space.",
    intuition: [
      "An embedding is a list of numbers (a vector, often 768–4096 long) that represents a token's meaning. Training nudges these vectors so tokens appearing in similar contexts end up pointing in similar directions.",
      "The famous consequence: geometry does semantics. 'king − man + woman ≈ queen' works because the man→woman direction is consistent across the space. Distance (or cosine similarity) between vectors becomes a measure of relatedness — the foundation of semantic search and RAG.",
      "This 2D map is a toy projection of that idea. Click any word to see its nearest neighbors by distance — clusters like animals, royalty, and tech emerge from position alone.",
    ],
    dryRun: [
      "Toy 2D embeddings: cat=(0.1, 0.9), dog=(0.2, 0.8), car=(0.9, 0.1).",
      "Distance cat→dog = √(0.1² + 0.1²) ≈ 0.14. Distance cat→car = √(0.8² + 0.8²) ≈ 1.13.",
      "So 'dog' is cat's nearest neighbor — the model has learned they share contexts ('the ___ sat', 'feed the ___').",
      "In real models the same computation runs in thousands of dimensions, usually with cosine similarity (angle) instead of raw distance.",
    ],
    math: ["token ID → embedding vector e ∈ ℝ^d  (d = d_model, e.g. 4096)", "cosine similarity = (a·b) / (‖a‖·‖b‖)  ∈ [−1, 1]", "king − man + woman ≈ queen"],
    code: `from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(["cat", "dog", "car"])
sim = emb @ emb.T / (np.linalg.norm(emb, axis=1)[:, None] ** 2)
print(sim.round(2))   # cat-dog high, cat-car low`,
    example: "Semantic search: embed every document chunk and the user's question into the same space; the nearest vectors are the most relevant passages — even when they share no exact keywords ('car repair' matching 'automobile maintenance').",
    mistakes: [
      "Thinking individual dimensions have names ('dimension 42 = royalty') — meaning is distributed across all dimensions.",
      "Comparing embeddings from different models — each model has its own space; vectors are only comparable within one model.",
      "Confusing token embeddings (static lookup) with contextual embeddings (transformer output, different for 'bank' in 'river bank' vs 'bank account').",
    ],
    interview: [
      { q: "Why cosine similarity over Euclidean distance for embeddings?", a: "Cosine ignores vector magnitude and compares direction, which carries the semantics; magnitude often reflects token frequency. (For normalized vectors they're equivalent.)" },
      { q: "What is d_model and how is it chosen?", a: "The embedding width flowing through the whole transformer. Bigger = more capacity and compute; chosen by scaling budget (e.g. 768 for BERT-base, 4096+ for large LLMs)." },
    ],
    quiz: { q: "Two embedding vectors have cosine similarity 0.98. They are…", options: ["Opposite in meaning", "Nearly identical in direction / very related", "Unrelated", "The same token"], answer: 1, why: "Cosine near 1 means nearly the same direction — highly related meaning." },
  },
  "ai-self-attention": {
    id: "ai-self-attention",
    aliases: ["ai-query-key-value-q-k-v", "ai-attention-score", "ai-attention-weight", "ai-attention-mechanism-idea"],
    tagline: "Every word looks at every other word and decides how much to listen to each.",
    intuition: [
      "Self-attention lets each token gather context from the whole sentence. Each token produces three vectors: a Query ('what am I looking for?'), a Key ('what do I offer?'), and a Value ('what information do I pass on?').",
      "A token's query is dot-producted with every key: high score = 'relevant to me'. Scores are scaled by √d_k (so they don't explode), softmaxed into weights that sum to 1, and used to blend the values. The output for 'it' in 'The animal didn't cross the street because it was tired' is mostly a blend of 'animal' — that's how coreference is resolved.",
      "Click a word below to see where its attention goes. The weights shown are hand-set to illustrate a plausible pattern — in a real model they're computed fresh for every sentence, per head, per layer.",
    ],
    dryRun: [
      "Sentence: 'The cat sat'. Focus on 'sat'. Suppose scaled scores (Q·K/√d_k) are: The→0.2, cat→2.0, sat→1.0.",
      "Softmax: e^0.2=1.22, e^2.0=7.39, e^1.0=2.72. Sum=11.33. Weights: 0.11, 0.65, 0.24.",
      "Output for 'sat' = 0.11·V(The) + 0.65·V(cat) + 0.24·V(sat) — mostly 'cat' information: who sat.",
      "Multi-head attention runs several of these in parallel; different heads track syntax, position, coreference, etc.",
    ],
    math: ["Q = XW^Q,  K = XW^K,  V = XW^V", "Attention(Q,K,V) = softmax(QKᵀ / √d_k) · V", "Causal mask: future positions get −∞ before softmax → weight 0"],
    code: `import torch, torch.nn.functional as F

# X: (seq_len, d_model); Wq/Wk/Wv learned projections
Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / (K.shape[-1] ** 0.5)   # scale by sqrt(d_k)
weights = F.softmax(scores, dim=-1)       # rows sum to 1
out = weights @ V                          # blended values`,
    example: "Translation: generating the Hindi word for 'bank' requires attending to 'river' earlier in the English sentence. Attention is the mechanism that lets the model look back at exactly the right source words — the idea that replaced RNNs.",
    mistakes: [
      "Thinking attention weights are explanations of the model's reasoning — they're one signal among many, not a faithful rationale.",
      "Forgetting the √d_k scaling: without it, large dot products push softmax into saturated regions where gradients vanish.",
      "Confusing self-attention (same sequence) with cross-attention (decoder attending to encoder output).",
    ],
    interview: [
      { q: "Why three separate vectors Q, K, V instead of one?", a: "It decouples roles: what a token seeks (Q), what it advertises (K), and what it contributes (V) can all differ — 'it' seeks a noun, advertises itself as a pronoun, and passes on the noun's meaning once blended." },
      { q: "What is the complexity of self-attention and why does it matter?", a: "O(n²·d) in sequence length n — doubling context quadruples attention compute/memory. This drives FlashAttention, KV cache, and sparse-attention research." },
    ],
    quiz: { q: "Attention weights for one query token always…", options: ["Sum to 1", "Are all equal", "Are negative for irrelevant words", "Sum to sequence length"], answer: 0, why: "Softmax normalizes scores into a probability distribution — non-negative, summing to 1." },
  },
  "ai-temperature": {
    id: "ai-temperature",
    aliases: ["ai-top-k-sampling", "ai-top-p-nucleus-sampling", "ai-greedy-decoding"],
    tagline: "The model proposes probabilities; temperature, top-k and top-p decide how adventurously you pick.",
    intuition: [
      "At each step the LLM outputs logits — a score for every token in the vocabulary — which softmax turns into probabilities. Generation is sampling from that distribution, and three knobs shape it.",
      "Temperature divides the logits before softmax: T<1 sharpens (favorites dominate, safer text), T>1 flattens (long-shot tokens get real chances, wilder text). Top-k keeps only the k most likely tokens. Top-p (nucleus) keeps the smallest set whose probabilities sum to p — adaptive: confident steps keep few tokens, uncertain steps keep many.",
      "Drag the sliders and watch the distribution reshape. At T=0.1 the top token nearly always wins; at T=1.8 even 'banana' can follow 'The capital of France is'.",
    ],
    dryRun: [
      "Prompt: 'The capital of France is'. Logits: Paris=5, Lyon=2, London=1, banana=−1.",
      "T=1 softmax: e⁵=148, e²=7.4, e¹=2.7, e⁻¹=0.37 → Paris ≈ 93.5%, Lyon 4.7%, London 1.7%, banana 0.2%.",
      "T=2: logits halved → 2.5, 1, 0.5, −0.5 → Paris ≈ 73%, Lyon 16%, London 10%, banana 3.6%. Flatter.",
      "Top-p=0.95 at T=1: Paris+Lyon already sum to 98.2% ≥ 95%, so London and banana are cut entirely before sampling.",
    ],
    math: ["pᵢ = exp(logitᵢ / T) / Σⱼ exp(logitⱼ / T)", "Top-k: keep k highest-probability tokens, renormalize", "Top-p: smallest set with cumulative probability ≥ p"],
    code: `# OpenAI-style API call (same knobs in most LLM APIs)
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Write a haiku about rain"}],
    temperature=0.9,   # creative; use ~0.1 for factual/code tasks
    top_p=0.95,
)`,
    example: "Code generation and data extraction run near T=0–0.2 (deterministic, correct). Brainstorming and story writing run T=0.8–1.1. Same model — the knob trades reliability for variety.",
    mistakes: [
      "Cranking temperature for 'creativity' and getting incoherence — beyond ~1.2 quality usually collapses.",
      "Setting both temperature and top-p aggressively without realizing they compound.",
      "Expecting T=0 to be perfectly deterministic across API calls — batching/hardware nondeterminism can still flip near-ties.",
    ],
    interview: [
      { q: "Top-k vs top-p: which adapts better and why?", a: "Top-p: when the model is confident, the nucleus may be 1–2 tokens; when uncertain, it expands. Fixed top-k keeps k tokens even when one has 99.9% probability." },
      { q: "What does temperature do mathematically?", a: "It scales logits before softmax. T→0 approaches argmax (greedy); T→∞ approaches uniform sampling over the vocabulary." },
    ],
    quiz: { q: "You need repeatable, factual JSON output. Best temperature?", options: ["1.5", "1.0", "0.1", "2.0"], answer: 2, why: "Low temperature concentrates probability on the most likely tokens — maximum consistency." },
  },
  "ai-rag-retrieval-augmented-generation": {
    id: "ai-rag-retrieval-augmented-generation",
    aliases: ["ai-semantic-search", "ai-vector-database"],
    tagline: "Don't make the model memorize your documents — let it look them up, then answer with the page open.",
    intuition: [
      "An LLM only knows its training data. RAG (Retrieval-Augmented Generation) gives it your documents at question time: split documents into chunks, embed each chunk into a vector, and store them in a vector database. When a question arrives, embed it too, find the nearest chunk vectors, and paste those chunks into the prompt as context.",
      "The model then answers grounded in retrieved text — fresher than its training, specific to your data, and citable. Updating knowledge means re-indexing documents, not retraining the model.",
      "Step through the pipeline below: chunk → embed → store → query → retrieve → generate.",
    ],
    dryRun: [
      "Document: a 40-page HR policy. Chunking: split into ~500-token pieces with 50-token overlap → ~120 chunks.",
      "Embedding: each chunk → a 1536-dim vector capturing its meaning; stored in a vector DB (FAISS/Chroma/Pinecone) with metadata (page, section).",
      "Question: 'How many casual leaves do I get?' → embedded into the same space.",
      "Retrieval: cosine similarity finds the 4 nearest chunks — the leave-policy section scores 0.87, unrelated sections < 0.4.",
      "Generation: prompt = 'Answer using only this context: [4 chunks] Question: …' → grounded answer with the actual number from the policy.",
    ],
    math: ["similarity(q, chunk) = cos(embed(q), embed(chunk))", "retrieve top-k chunks by similarity (k ≈ 3–8)", "answer = LLM(context = top-k chunks + question)"],
    code: `# Minimal RAG sketch with LangChain + Chroma
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

db = Chroma.from_documents(chunks, OpenAIEmbeddings())
docs = db.similarity_search("How many casual leaves?", k=4)
context = "\\n\\n".join(d.page_content for d in docs)
answer = ChatOpenAI().invoke(
    f"Answer from this context only:\\n{context}\\n\\nQ: How many casual leaves?")`,
    example: "A support chatbot over your product docs: when docs change, re-embed the changed pages and answers update instantly — no fine-tuning, and every answer can cite the source page.",
    mistakes: [
      "Chunks too large (retrieval brings irrelevant text, diluting the answer) or too small (context fragments lose meaning). Overlap helps.",
      "Blaming the LLM for wrong answers when retrieval fetched the wrong chunks — most RAG failures are retrieval failures. Evaluate retrieval separately.",
      "No grounding instruction: without 'answer only from context', the model mixes in training-data guesses.",
    ],
    interview: [
      { q: "RAG vs fine-tuning: when each?", a: "RAG for knowledge that changes or must be cited (docs, policies, product data). Fine-tuning for behavior/style/format the model must internalize. They combine well: fine-tune for tone, RAG for facts." },
      { q: "How do you improve retrieval quality?", a: "Better chunking, hybrid search (BM25 + dense), reranking with a cross-encoder, query rewriting/HyDE, and metadata filtering — then measure with retrieval metrics." },
    ],
    quiz: { q: "In RAG, the LLM's weights are updated when documents change.", options: ["True", "False"], answer: 1, why: "False — only the vector index changes. The model reads retrieved text at prompt time; its weights never move." },
  },
} satisfies Record<string, ConceptContent>);

import { CONTENT2 } from "./content2";
import { CONTENT3 } from "./content3";
import { CONTENT4 } from "./content4";
import { CONTENT5 } from "./content5";
import { CONTENT6 } from "./content6";
import { CONTENT7 } from "./content7";
import { CONTENT8 } from "./content8";
import { CONTENT9 } from "./content9";
import { CONTENT10 } from "./content10";
import { CONTENT11 } from "./content11";
import { CONTENT12 } from "./content12";
import { CONTENT13 } from "./content13";
import { CONTENT14 } from "./content14";
import { CONTENT15 } from "./content15";
import { CONTENT16 } from "./content16";
import { CONTENT17 } from "./content17";
import { CONTENT18 } from "./content18";
import { CONTENT19 } from "./content19";
import { CONTENT20 } from "./content20";
import { CONTENT21 } from "./content21";
import { CONTENT22 } from "./content22";
import { CONTENT23 } from "./content23";
import { CONTENT24 } from "./content24";
import { CONTENT25 } from "./content25";
Object.assign(CONTENT, CONTENT2, CONTENT3, CONTENT4, CONTENT5, CONTENT6, CONTENT7, CONTENT8, CONTENT9, CONTENT10, CONTENT11, CONTENT12, CONTENT13, CONTENT14, CONTENT15, CONTENT16, CONTENT17, CONTENT18, CONTENT19, CONTENT20, CONTENT21, CONTENT22, CONTENT23, CONTENT24, CONTENT25);

// canonical id for any built concept (itself or an alias), else null
export const CANONICAL: Record<string, string> = {};
for (const c of Object.values(CONTENT)) {
  CANONICAL[c.id] = c.id;
  for (const a of c.aliases) CANONICAL[a] = c.id;
}
export const BUILT_IDS = new Set(Object.keys(CANONICAL));
