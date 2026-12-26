// Batch 3 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT3: Record<string, ConceptContent> = {
  "ml-regularization": {
    id: "ml-regularization",
    aliases: ["ml-l1-regularization-lasso", "ml-l2-regularization-ridge", "ml-elasticnet", "ml-ridge-regression", "ml-lasso-regression"],
    tagline: "Add a tax on big coefficients: L2 (Ridge) shrinks them smoothly, L1 (Lasso) deletes the useless ones to exactly zero.",
    intuition: [
      "An unregularized model will happily use huge, cancelling coefficients to fit training noise — low bias, high variance. Regularization adds a penalty term to the loss: fit the data, but pay λ for every unit of coefficient size. The model must now earn its complexity.",
      "L2 (Ridge) penalizes squared coefficients, so it shrinks everything smoothly toward zero but rarely reaches it — great when many features each help a little, and it stabilizes correlated features. L1 (Lasso) penalizes absolute values; its diamond-shaped constraint has corners on the axes, so solutions land exactly on zero for weak features — built-in feature selection. ElasticNet mixes both.",
      "Drag λ below: watch L1 bars snap to zero one by one while L2 bars only shrink. That difference is the whole interview answer in one picture.",
    ],
    dryRun: [
      "Coefficients without penalty: [2.4, 1.6, 0.7, 0.25, −0.9] for 5 features.",
      "L2 with λ: each coefficient is divided by (1+λ)-style shrinkage — at moderate λ, 2.4→1.6, 0.25→0.17. Smaller, never zero.",
      "L1 subtracts a constant toward zero (soft-thresholding): 0.25 hits exactly 0 first, then 0.7 — those features are dropped from the model.",
      "Choose λ by cross-validation: too small = overfit remains; too large = everything shrinks to a useless near-constant model (underfit).",
    ],
    math: ["Ridge loss = MSE + λ·Σwᵢ²", "Lasso loss = MSE + λ·Σ|wᵢ|", "ElasticNet = MSE + λ₁Σ|wᵢ| + λ₂Σwᵢ²  ·  λ chosen by CV"],
    code: `from sklearn.linear_model import Ridge, Lasso, ElasticNetCV

ridge = Ridge(alpha=1.0).fit(X_train, y_train)   # alpha = lambda
lasso = Lasso(alpha=0.1).fit(X_train, y_train)
print("lasso kept features:", (lasso.coef_ != 0).sum(), "of", len(lasso.coef_))

model = ElasticNetCV(cv=5).fit(X_train, y_train)  # CV picks lambda
print(model.alpha_, model.score(X_test, y_test))`,
    example: "Predicting house prices from 200 features (many junk): Lasso keeps ~25 that matter and zeroes the rest — a model you can explain. Ridge keeps all 200 but tames their sizes — often slightly better predictions, less explanation.",
    mistakes: [
      "Regularizing without scaling features first — the penalty then punishes features measured in small units unfairly. Always scale.",
      "Penalizing the intercept — frameworks exclude it by default; don't add it back.",
      "Picking λ on the test set. λ is a hyperparameter: cross-validation or a validation set only.",
    ],
    interview: [
      { q: "Why does L1 produce exact zeros but L2 doesn't?", a: "L1's constraint region is a diamond with corners on the axes, and the loss contours typically touch at a corner (some wᵢ=0). Equivalently, L1's gradient is constant (±λ) even near zero, so it can fully cancel a small coefficient; L2's gradient 2λw vanishes as w→0, so it only shrinks." },
      { q: "Lasso vs Ridge with correlated features?", a: "Lasso tends to pick one of a correlated group and zero the rest (unstable selection). Ridge shares weight across the group. ElasticNet is the compromise." },
    ],
    quiz: { q: "You need automatic feature selection from 500 features. Best first choice?", options: ["Ridge (L2)", "Lasso (L1)", "No regularization", "Bigger learning rate"], answer: 1, why: "L1 drives weak coefficients to exactly zero, performing feature selection as it fits." },
  },
  "ml-support-vector-machine-svm": {
    id: "ml-support-vector-machine-svm",
    aliases: ["ml-hyperplane", "ml-margin-maximum-margin", "ml-support-vectors", "ml-hard-margin-vs-soft-margin", "ml-c-parameter", "ml-kernel-trick", "ml-kernel-types-linear-rbf-polynomial-sigmoid", "ml-gamma-parameter"],
    tagline: "Don't just separate the classes — separate them with the widest possible street. The points on the curb are the support vectors.",
    intuition: [
      "Many lines can separate two classes; SVM picks the one maximizing the margin — the distance to the nearest points of each class. A wider margin means new points have more room to land on the correct side: better generalization, geometrically.",
      "Only the nearest points, the support vectors, define the boundary; delete every other point and the line doesn't move. The C parameter trades margin width against training violations: small C = wide margin, tolerate some errors (soft margin); large C = punish every violation, narrower, wigglier boundary.",
      "When no straight line works, the kernel trick implicitly lifts points into a higher-dimensional space where they are separable — an RBF kernel effectively draws curved boundaries around class regions, without ever computing the lift explicitly.",
    ],
    dryRun: [
      "Two clusters, nearest opposing points 2 units apart. The max-margin line sits midway: margin = 1 unit each side.",
      "Support vectors: the 2–3 points touching the margin edges. All other points have zero influence on the boundary.",
      "C small (0.1): margin widens, a few points may fall inside or across it — smoother, often better on noisy data.",
      "RBF kernel: similarity K(x,z)=exp(−γ‖x−z‖²). Each support vector casts a local 'bump'; the boundary is where class bumps balance — a curve, not a line. γ controls bump width.",
    ],
    math: ["Maximize margin 2/‖w‖  s.t. yᵢ(w·xᵢ+b) ≥ 1 − ξᵢ", "Loss = ½‖w‖² + C·Σξᵢ   (ξ = violations)", "RBF kernel: K(x,z) = exp(−γ‖x−z‖²)"],
    code: `from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Scaling is essential: SVM is distance-based
clf = make_pipeline(StandardScaler(),
                    SVC(kernel="rbf", C=1.0, gamma="scale"))
clf.fit(X_train, y_train)
print(clf.score(X_test, y_test))
print("support vectors:", clf[-1].n_support_)`,
    example: "Text classification with TF-IDF features: a linear SVM is still a strong, fast baseline — the margin idea works beautifully in high dimensions where classes are nearly separable.",
    mistakes: [
      "Not scaling features — the margin geometry is meaningless when one axis is in rupees and another in years.",
      "Huge C + RBF on noisy data = memorization with tiny bumps around points. Tune C and γ together by CV.",
      "Expecting probabilities: SVM outputs distances; probability estimates need extra calibration (Platt scaling).",
    ],
    interview: [
      { q: "What are support vectors and why do they matter?", a: "The training points closest to the boundary (on/inside the margin). They alone determine the hyperplane — the solution is sparse, and prediction only needs kernel evaluations against them." },
      { q: "Explain the kernel trick in one breath.", a: "SVM math only needs dot products between points. A kernel computes the dot product of points mapped into a higher-dimensional space directly, so we get curved boundaries in the original space at linear-algebra cost." },
    ],
    quiz: { q: "Increasing C in an SVM generally…", options: ["Widens the margin, more violations allowed", "Narrows margin, punishes violations more", "Removes support vectors", "Makes it linear"], answer: 1, why: "C is the violation penalty: large C forces the boundary to fit training points harder, at the cost of margin width." },
  },
  "ml-k-nearest-neighbors-knn": {
    id: "ml-k-nearest-neighbors-knn",
    aliases: ["ml-distance-metrics-euclidean", "ml-distance-metrics-manhattan", "ml-distance-metrics-minkowski", "ml-choosing-k", "ml-knn-regression"],
    tagline: "No training at all: to classify a point, look at its K nearest neighbors and take a vote.",
    intuition: [
      "KNN is lazy learning — it memorizes the training set and defers all work to prediction time. For a query point, compute distance to every stored point, take the K closest, and majority-vote their labels (or average their values for regression).",
      "K is the smoothness knob: K=1 copies the single nearest point (jagged, noise-sensitive); large K smooths the boundary but can wash out small class regions. Odd K avoids ties in binary problems. The distance metric defines 'near': Euclidean is straight-line, Manhattan is city-block — and feature scaling decides whether 'near' means anything at all.",
      "Drag the query point below, change K, switch the metric: the neighbor set, radius and vote update live. That vote is the entire model.",
    ],
    dryRun: [
      "Query at (5,5). Distances: A(4,5)=1.0 teal, B(5,6.5)=1.5 pink, C(6.5,5)=1.5 teal, D(3,3)=2.83 pink…",
      "K=3: neighbors A, B, C → votes teal 2, pink 1 → predict teal.",
      "K=1: only A → teal, but one noisy point could flip it. K=7 pulls in farther points and may flip the vote to the majority region.",
      "Manhattan distance |Δx|+|Δy| reshapes the neighborhood into a diamond — different points can enter the K set.",
    ],
    math: ["Euclidean: d = √(Σ(xᵢ−zᵢ)²)   Manhattan: d = Σ|xᵢ−zᵢ|", "Prediction = majority vote of K nearest (classification)", "Small K → high variance · Large K → high bias"],
    code: `from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

clf = make_pipeline(StandardScaler(),
                    KNeighborsClassifier(n_neighbors=5, weights="distance"))
clf.fit(X_train, y_train)      # just stores the data
print(clf.predict([[5, 5]]))   # vote of 5 nearest`,
    example: "'Customers like you also bought…' — KNN over user embeddings is literally recommendation by neighborhood. The same idea powers image search: nearest embedding vectors are the most similar images.",
    mistakes: [
      "Unscaled features: distance becomes 'whoever has the biggest units wins'. Scale first, always.",
      "K=1 on noisy data, or huge K that always predicts the majority class. Tune K by cross-validation.",
      "High dimensions: distances concentrate (everything is equally far) — the curse of dimensionality hits KNN first. Reduce dimensions or use embeddings.",
    ],
    interview: [
      { q: "Why is KNN called lazy / instance-based?", a: "Training is just storing data; all computation happens at prediction. That makes prediction O(n) naive — production uses KD-trees / HNSW indexes to speed neighbor search." },
      { q: "How do you choose K?", a: "Cross-validation over odd values; watch the error curve. Smaller K for clean, dense data; larger K when labels are noisy. Distance-weighting softens the choice." },
    ],
    quiz: { q: "K=1 predictions on noisy data are typically…", options: ["Very smooth", "High variance, jagged boundary", "Always majority class", "Impossible"], answer: 1, why: "Copying the single nearest point makes the boundary follow noise — classic high variance." },
  },
  "ml-random-forest": {
    id: "ml-random-forest",
    aliases: ["ml-ensemble-learning", "ml-bagging", "ml-bootstrapping", "ml-out-of-bag-oob-score", "ml-feature-randomness", "ml-random-forest-regression"],
    tagline: "Grow hundreds of decision trees on bootstrap samples with random features, and let them vote — the crowd cancels each tree's noise.",
    intuition: [
      "A single deep decision tree is high-variance: change a few rows and its splits change completely. Bagging (bootstrap aggregating) trains many trees on bootstrap samples — random draws with replacement, so each tree sees ~63% of unique rows — and averages their votes. Individual errors are partly independent, so they cancel.",
      "Random Forest adds a second randomness: at each split, only a random subset of features (often √p) may be considered. This decorrelates the trees — without it, one dominant feature would make every tree identical and voting pointless.",
      "Move the tree-count slider: with 1 tree the vote is one opinion; as trees accumulate the vote share stabilizes. That stabilization is variance reduction you can watch.",
    ],
    dryRun: [
      "Data: 100 rows. Bootstrap sample: draw 100 rows with replacement → ~63 unique rows in-bag, ~37 left out (out-of-bag).",
      "Grow a deep tree on the sample; at each split consider only √p random features.",
      "Repeat for 300 trees. Prediction = majority vote (classification) or mean (regression).",
      "OOB score: predict each row using only trees that never saw it — a free validation estimate, no separate test set needed.",
    ],
    math: ["Bootstrap: n draws with replacement → ~63.2% unique rows", "Forest prediction = majority vote / mean over trees", "Variance of average ↓ as tree correlation ↓ (feature randomness)"],
    code: `from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=300, max_features="sqrt",
                            oob_score=True, n_jobs=-1, random_state=0)
rf.fit(X_train, y_train)
print("OOB estimate:", rf.oob_score_)
print("test score:", rf.score(X_test, y_test))`,
    example: "Churn, fraud, credit scoring on tabular data: Random Forest is the reliable first strong model — handles mixed scales, non-linearities and interactions with almost no tuning, and rarely embarrasses you.",
    mistakes: [
      "Expecting extrapolation: trees predict averages of seen values, so a forest can never predict a price higher than any in training.",
      "Reading feature importances as causal truth — correlated features split importance arbitrarily.",
      "One huge forest when a tuned gradient boosting would win on accuracy; forests trade a little bias for robustness and speed of setup.",
    ],
    interview: [
      { q: "Bagging vs boosting?", a: "Bagging trains independent models in parallel on bootstrap samples and averages — reduces variance. Boosting trains sequentially, each fixing the previous errors — reduces bias (and variance if regularized), but more prone to overfit noise." },
      { q: "Why random feature subsets at each split?", a: "To decorrelate trees. Averaging identical trees changes nothing; forcing different features makes errors independent so the vote genuinely cancels variance." },
    ],
    quiz: { q: "In a bootstrap sample of n rows drawn with replacement, roughly what fraction of unique rows appear?", options: ["50%", "63%", "90%", "100%"], answer: 1, why: "Each row is missed with probability (1−1/n)ⁿ ≈ 1/e ≈ 37%, so ~63% appear at least once — the rest are out-of-bag." },
  },
  "ml-principal-component-analysis-pca": {
    id: "ml-principal-component-analysis-pca",
    aliases: ["ml-dimensionality-reduction", "ml-explained-variance-ratio"],
    tagline: "Find the directions where data actually spreads out, keep those, and throw away the rest — compression with minimal loss.",
    intuition: [
      "Real data often lives near a lower-dimensional surface: height and weight move together; 1000 pixel features are mostly redundant. PCA finds orthogonal directions (principal components) ordered by variance captured. PC1 is the single line through the data cloud along which points spread most; PC2 is the best perpendicular direction, and so on.",
      "Projecting onto the top components compresses data: keep enough components to retain, say, 95% of variance, and reconstruction error stays small. PCA is unsupervised — it never sees labels, so the highest-variance direction is not guaranteed to be the most predictive one.",
      "Rotate the axis below: variance captured peaks exactly at PC1. Then project the points onto one component and watch 2D collapse to a line — the reconstruction error readout is what you paid for that compression.",
    ],
    dryRun: [
      "Points stretched along a diagonal: x and y strongly correlated.",
      "Covariance matrix's eigenvectors give the component directions; eigenvalues give variance along each: λ₁=4.6, λ₂=0.4 (illustrative).",
      "Explained variance: PC1 = 4.6/5.0 = 92%, PC2 = 8%. Keeping PC1 alone retains 92% of the spread.",
      "Project each point onto PC1 → one number per point. Reconstruct by mapping back; the perpendicular distance lost is the reconstruction error.",
    ],
    math: ["Center data, covariance Σ = (1/n)XᵀX", "PCs = eigenvectors of Σ, ordered by eigenvalue λ", "Explained variance ratio = λᵢ / Σλ"],
    code: `from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X_scaled = StandardScaler().fit_transform(X)   # PCA is scale-sensitive!
pca = PCA(n_components=0.95)                   # keep 95% variance
X_reduced = pca.fit_transform(X_scaled)
print(X_reduced.shape, pca.explained_variance_ratio_.sum())`,
    example: "Face images of 10,000 pixels: the top ~100 principal components ('eigenfaces') capture most variation — 100× compression that still reconstructs recognizable faces, and a classic preprocessing step before classifiers.",
    mistakes: [
      "Skipping standardization: PCA chases the largest-unit feature, not the most informative direction.",
      "Assuming top components = most predictive. PCA maximizes variance, not class separation (that's LDA's job).",
      "Interpreting components as original features — each PC is a mixture of all features; interpretability is traded for compression.",
    ],
    interview: [
      { q: "PCA vs feature selection?", a: "Selection keeps original features (interpretable, may drop signal). PCA creates new combined features ordered by variance (better compression, less interpretable)." },
      { q: "How do you choose the number of components?", a: "Cumulative explained-variance curve (elbow / 90–95% threshold), or treat it as a hyperparameter validated by downstream model performance." },
    ],
    quiz: { q: "PC1 is defined as the direction that…", options: ["Separates classes best", "Captures maximum variance", "Has the largest mean", "Uses one feature only"], answer: 1, why: "PCA is unsupervised: PC1 maximizes projected variance, regardless of labels." },
  },
};

Object.assign(CONTENT3, {
  "ai-transformer-block-full": {
    id: "ai-transformer-block-full",
    aliases: ["ai-residual-connection", "ai-layer-normalization-layernorm", "ai-rmsnorm", "ai-pre-norm-vs-post-norm", "ai-feed-forward-network-ffn", "ai-swiglu"],
    tagline: "Attention mixes information between tokens; the rest of the block — residual, norm, FFN — keeps that mixing stable and deep.",
    intuition: [
      "A transformer block is two sub-layers, each wrapped the same way: output = x + Sublayer(Norm(x)) in modern pre-norm designs. The residual connection (the + x skip path) means each sub-layer only learns a correction to the stream, and gradients get a clean highway backward through dozens of blocks — without it, deep transformers barely train.",
      "LayerNorm/RMSNorm rescales each token's vector to stable magnitude before each sub-layer, so activations don't explode or vanish as they flow through the stack. RMSNorm (LLaMA-style) drops mean-centering and just divides by root-mean-square — cheaper, works as well.",
      "The Feed-Forward Network then processes each token independently: expand d_model → ~4·d_model, apply SwiGLU gating, contract back. Attention is communication between tokens; the FFN is per-token computation — and where much factual knowledge is stored.",
    ],
    dryRun: [
      "Token vector x (d=4096) enters the block. RMSNorm: divide by RMS(x) so magnitude ≈ 1 per dimension scale.",
      "Attention sub-layer mixes context from other tokens → correction Δ₁. Residual: x₁ = x + Δ₁.",
      "RMSNorm again → FFN: 4096 → 11008 (SwiGLU gated) → 4096. Correction Δ₂. Residual: x₂ = x₁ + Δ₂.",
      "x₂ is the block output, same shape as input — so blocks stack 32–96 deep, each refining the stream.",
    ],
    math: ["Pre-norm block: x ← x + Attn(RMSNorm(x));  x ← x + FFN(RMSNorm(x))", "RMSNorm(x) = x / √(mean(x²)+ε) · g", "FFN SwiGLU: (SiLU(xW₁) ⊙ xW₃)W₂,  hidden ≈ 4·d_model"],
    code: `import torch.nn as nn

class Block(nn.Module):
    def __init__(self, d=4096, heads=32):
        super().__init__()
        self.norm1 = nn.RMSNorm(d); self.norm2 = nn.RMSNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4*d), nn.SiLU(), nn.Linear(4*d, d))
    def forward(self, x):
        a, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + a                      # residual
        return x + self.ffn(self.norm2(x))   # residual again`,
    example: "LLaMA-3 8B: 32 such blocks, d_model=4096, SwiGLU FFN hidden 14336, RMSNorm pre-norm. Every modern LLM is this block repeated — learn one block and you can read any architecture diagram.",
    mistakes: [
      "Thinking the FFN mixes tokens — it is strictly per-token; all cross-token communication is attention.",
      "Removing residual connections to 'simplify' — gradients vanish and deep stacks stop learning.",
      "Confusing LayerNorm (per token, over features) with BatchNorm (per feature, over batch) — transformers use the former because sequence lengths vary.",
    ],
    interview: [
      { q: "Pre-norm vs post-norm?", a: "Original transformer: norm after residual addition (post-norm) — needs careful LR warmup. Modern LLMs use pre-norm (norm inside the residual branch): stabler training at depth, the residual stream stays clean." },
      { q: "Why does the FFN expand to ~4× then contract?", a: "The wide hidden layer gives capacity to store/compute per-token transformations (key-value memory view); contracting returns to d_model so blocks compose. SwiGLU uses ~2.7× with gating for similar parameter count." },
    ],
    quiz: { q: "The residual connection's main job is…", options: ["Adding position info", "Letting gradients and information bypass each sub-layer", "Reducing vocabulary", "Masking future tokens"], answer: 1, why: "x + Sublayer(x) gives an identity path: sub-layers learn corrections, gradients flow cleanly through deep stacks." },
  },
  "ai-kv-cache": {
    id: "ai-kv-cache",
    aliases: ["ai-autoregressive-generation", "ai-latency-throughput-tokens-sec"],
    tagline: "Generation recomputes attention over the whole past every token — unless you cache the past's Keys and Values.",
    intuition: [
      "Autoregressive generation produces one token at a time, and each new token must attend to all previous tokens. Naively, step t recomputes K and V projections for all t tokens — O(n²) projection work and quadratic slowdown as answers grow.",
      "The KV cache stores each token's Key and Value vectors (per layer, per head) as they're computed. A new step computes Q,K,V only for the newest token, appends its K,V to the cache, and attends over the cached past. Same math, same output — far less recompute. This is why first-token latency (prefill) and per-token latency (decode) differ.",
      "Generate tokens below and compare counters: without cache, total K/V projections grow quadratically; with cache, linearly. The cache grid is the memory you pay for that speed.",
    ],
    dryRun: [
      "Prompt processed (prefill): K,V for all prompt tokens computed once and cached.",
      "Decode step 1: compute Q,K,V for 1 new token; append K,V; attend over cache (size grows by 1).",
      "After generating 10 tokens: with cache = 10 new K/V projections. Without = 1+2+…+10 = 55 recomputed projections.",
      "Memory: cache size = layers × heads × seq_len × d_head × 2 (K and V) × bytes — for long contexts this can exceed model weights, driving GQA and paged attention (vLLM).",
    ],
    math: ["Without cache: Σt = n(n+1)/2 K/V projections", "With cache: n projections + attention over cached K,V", "Cache bytes ≈ 2 · layers · kv_heads · seq · d_head · dtype_bytes"],
    code: `# Hugging Face generate() uses KV cache by default
out = model.generate(input_ids, max_new_tokens=100,
                     use_cache=True)   # False = recompute everything

# Manual decode sketch:
past = None
for step in range(100):
    outputs = model(next_token, past_key_values=past, use_cache=True)
    past = outputs.past_key_values        # cached K,V grow by 1 each step
    next_token = outputs.logits[:, -1].argmax(-1, keepdim=True)`,
    example: "ChatGPT-style streaming feels fast per token because decode steps are single-token forwards against the cache. The pause before the first token is prefill over your whole prompt — long prompts, longer pause.",
    mistakes: [
      "Thinking KV cache changes outputs — it is exact; identical results, just no recomputation.",
      "Ignoring cache memory in capacity planning: at 128k context, KV cache per user can be tens of GB without GQA/quantization.",
      "Caching across different prompts/users — cache is per-sequence state; sharing it would leak context.",
    ],
    interview: [
      { q: "Prefill vs decode?", a: "Prefill processes the prompt in parallel (compute-bound, fills the KV cache) and sets time-to-first-token. Decode generates token-by-token (memory-bandwidth-bound, reads cache+weights each step) and sets tokens/sec." },
      { q: "How does GQA help the KV cache?", a: "Grouped-query attention shares K/V heads across several query heads, shrinking cache size and memory bandwidth several-fold with minor quality cost." },
    ],
    quiz: { q: "Generating 20 tokens, K/V projections computed with cache vs without (decode only)?", options: ["20 vs 20", "20 vs 210", "210 vs 20", "400 vs 20"], answer: 1, why: "With cache: 1 per token = 20. Without: 1+2+…+20 = 210 recomputations." },
  },
  "ai-chunking": {
    id: "ai-chunking",
    aliases: ["ai-chunking-strategies-fixed-recursive-semantic", "ai-chunk-overlap-metadata", "ai-hybrid-search-bm25-dense", "ai-keyword-search-bm25", "ai-bi-encoder-vs-cross-encoder", "ai-reranking-cross-encoder"],
    tagline: "Retrieval quality is decided before the LLM ever runs: how you chunk, how you search, and how you rerank.",
    intuition: [
      "Chunking splits documents into retrievable passages. Too large: retrieved chunks carry irrelevant text that dilutes the answer and wastes context. Too small: meaning fragments across chunks. Recursive splitting (paragraph → sentence) with ~10% overlap is the sane default; metadata (source, page, section) enables citations and filtering.",
      "Hybrid search combines two retrievers with opposite strengths: BM25 keyword search nails exact terms (error codes, names, IDs) but misses paraphrases; dense vector search nails meaning but can miss exact strings. Fusing their rankings (e.g. Reciprocal Rank Fusion) beats either alone in most production RAG.",
      "Reranking adds a cross-encoder that reads query+chunk together and rescores the top candidates accurately. Fast retrievers find the pool; the reranker fixes the order. Try all three stages below.",
    ],
    dryRun: [
      "1200-token document, chunk size 300, overlap 30 → chunks start every 270 tokens → 5 chunks.",
      "Query 'ERR-4021 refund policy': BM25 ranks the chunk containing literal 'ERR-4021' first; vector search ranks the paraphrased refund chunk first.",
      "RRF fusion: score = Σ 1/(60 + rank in each list) — chunks ranked well by both rise to the top.",
      "Cross-encoder reranks top 20 fused candidates by true query–chunk relevance; top 4 go into the prompt.",
    ],
    math: ["chunks ≈ doc_len / (chunk_size − overlap)", "BM25: TF-IDF-style exact-term scoring with length norm", "RRF: score(d) = Σ_lists 1/(k + rank_list(d)), k≈60"],
    code: `from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800, chunk_overlap=100,
    separators=["\\n\\n", "\\n", ". ", " "])
chunks = splitter.split_documents(docs)   # metadata preserved

# Hybrid: BM25 + dense, fused; then cross-encoder rerank top-k
# (libraries: rank_bm25, sentence-transformers CrossEncoder)`,
    example: "Support RAG over manuals: users paste exact error codes (BM25 wins) and describe symptoms in their own words (vectors win). Hybrid + reranking is why production answers cite the right page instead of a similar one.",
    mistakes: [
      "Fixed-size chunking that slices mid-sentence/table — prefer structure-aware recursive splitting.",
      "Vector-only search when users query IDs, codes or names — exact-match failures look like 'the AI is dumb'.",
      "Reranking everything: cross-encoders are slow per pair; rerank only the top 20–50 candidates.",
    ],
    interview: [
      { q: "Bi-encoder vs cross-encoder?", a: "Bi-encoder embeds query and doc separately (fast, precomputable, approximate). Cross-encoder attends over the pair jointly (accurate, slow). Pipeline: bi-encoder/BM25 retrieve, cross-encoder reranks." },
      { q: "How do you pick chunk size?", a: "Match the granularity of answers: FAQ/policy clauses → smaller (200–400 tokens); narrative docs → larger. Validate with retrieval metrics (recall@k) on real questions, not vibes." },
    ],
    quiz: { q: "Users search exact product codes and paraphrased questions. Best retrieval setup?", options: ["Vector only", "BM25 only", "Hybrid BM25+dense, then rerank", "Bigger chunks"], answer: 2, why: "BM25 catches exact codes, dense catches paraphrase, fusion + cross-encoder reranking orders the pool correctly." },
  },
  "ai-lora": {
    id: "ai-lora",
    aliases: ["ai-qlora", "ai-peft-adapters", "ai-fine-tuning-overview"],
    tagline: "Freeze the giant model, train two skinny matrices per layer — fine-tuning for a fraction of the parameters.",
    intuition: [
      "Full fine-tuning updates every weight — for a 7B model that's 7B trainable parameters plus optimizer states many times larger. LoRA's insight: the change needed for a task (ΔW) is effectively low-rank. So freeze W and learn ΔW = B·A, where A is r×d and B is d×r with rank r ≪ d (often 8–64).",
      "Trainable parameters per matrix drop from d² to 2·d·r. At d=4096, r=16: 16.7M → 131k, under 1%. Adapters are tiny files you can swap per task, and merging B·A back into W gives zero extra inference latency.",
      "QLoRA goes further: the frozen base model is stored in 4-bit quantized form, so a 7B model fits in ~4GB and can be fine-tuned on a single consumer GPU, while LoRA adapters train in higher precision on top.",
    ],
    dryRun: [
      "Weight matrix W: 4096×4096 = 16.7M parameters, frozen.",
      "LoRA rank r=16: A is 16×4096, B is 4096×16 → 131k trainable params (0.78%).",
      "Forward: h = Wx + (α/r)·B(Ax). At init B=0, so training starts exactly at the base model.",
      "QLoRA: base weights quantized to 4-bit NF4 (~3.5GB for 7B) + LoRA adapters in bf16 → fine-tune 7B on one 24GB GPU.",
    ],
    math: ["ΔW = B·A,  A∈ℝ^(r×d), B∈ℝ^(d×r), r ≪ d", "Trainable per matrix: 2·d·r  vs  d² full", "h = Wx + (α/r)·BAx"],
    code: `from peft import LoraConfig, get_peft_model

config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
                    task_type="CAUSAL_LM")
model = get_peft_model(base_model, config)
model.print_trainable_parameters()   # ~0.1-1% of total
# train as usual; adapter file is only tens of MB`,
    example: "One base LLM serving 50 customers: instead of 50 full model copies, store 50 LoRA adapters of ~50MB each, each fine-tuned on one customer's tone/format/data, swapped at request time.",
    mistakes: [
      "Rank too high 'for quality' without data to support it — more trainable params overfit small datasets faster; r=8–16 is a strong default.",
      "Applying LoRA only to attention when the task needs FFN knowledge changes — target module choice matters.",
      "Expecting LoRA to teach lots of new factual knowledge — it steers behavior/format best; facts belong in RAG.",
    ],
    interview: [
      { q: "Why does low-rank adaptation work?", a: "Task-specific weight updates empirically have low intrinsic rank — the model already contains the knowledge; adaptation mostly re-routes it. A rank-r bottleneck captures that update with far fewer parameters." },
      { q: "LoRA vs full fine-tuning tradeoffs?", a: "LoRA: tiny storage, less catastrophic forgetting, trains on small GPUs, swappable; may underperform full FT when the task is far from pretraining or data is huge. QLoRA adds 4-bit base for memory." },
    ],
    quiz: { q: "d=4096, LoRA rank r=8. Trainable params per matrix ≈?", options: ["16.7M", "65k", "4096", "8"], answer: 1, why: "2·d·r = 2·4096·8 = 65,536 — about 0.4% of the 16.7M full matrix." },
  },
  "ai-quantization": {
    id: "ai-quantization",
    aliases: ["ai-int8-fp8-quantization", "ai-gptq-awq", "ai-mixed-precision-fp16-bf16"],
    tagline: "Store weights with fewer bits: values snap to a coarser grid, models shrink 2–4×, quality barely moves — if done carefully.",
    intuition: [
      "A weight stored in FP16 uses 16 bits; a 7B model is ~14GB. Quantization maps weights onto a small set of grid values: INT8 gives 256 levels (7GB), INT4 gives 16 levels (~3.5GB). Each weight snaps to its nearest grid point; the rounding error is the price, and surprisingly small if scales are chosen per-group of weights rather than globally.",
      "Formats differ in grid shape: INT8/FP8 for inference speed on modern GPUs, NF4 (normal-float, QLoRA) matches the bell-curve distribution of weights, GPTQ/AWQ choose quantization to minimize output error using calibration data — protecting salient weights.",
      "Drag the bits slider: watch weights snap to the grid, model size halve per bit removed, and quantization error grow. The art is stopping before error starts costing accuracy.",
    ],
    dryRun: [
      "Weights in [−1, 1], INT8: scale = 2/255 ≈ 0.0078 per step. Weight 0.437 → round(0.437/0.0078)=56 steps → stored as 56, dequantized 0.439. Error 0.002.",
      "INT4: 16 levels, step ≈ 0.133. Same weight snaps to 0.40 or 0.53 — error up to 0.067. Group-wise scales (per 128 weights) shrink the local range and the error.",
      "7B model sizes: FP16 14GB → INT8 7GB → INT4 3.5GB. Fits on progressively smaller GPUs; memory bandwidth (the decode bottleneck) improves too.",
      "Weight-only quantization (GPTQ/AWQ) keeps activations in FP16 — big memory win, minimal quality loss at 4-bit.",
    ],
    math: ["scale s = (max−min)/(2^bits − 1);  q = round(w/s);  ŵ = q·s", "Model size ≈ params × bits/8 bytes", "Error per weight ≤ s/2 (half a grid step)"],
    code: `# bitsandbytes 8-bit / 4-bit loading (Hugging Face)
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

config = BitsAndBytesConfig(load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype="bfloat16")
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B", quantization_config=config)
# ~16GB bf16 model now loads in ~5-6GB`,
    example: "Running a 70B model on one 48GB GPU: FP16 needs 140GB (multi-GPU), INT4 needs ~35GB (single GPU). Quantization is what puts large models on laptops and phones.",
    mistakes: [
      "Quantizing activations and weights both to 4-bit naively — activation outliers destroy accuracy; weight-only or FP8 schemes are safer.",
      "One global scale for a whole matrix: outlier weights stretch the grid and crush precision for everyone else. Use per-channel/group scales.",
      "Assuming smaller is always faster — dequantization overhead and kernel support decide real speedups.",
    ],
    interview: [
      { q: "GPTQ/AWQ vs round-to-nearest?", a: "RTN just snaps each weight independently. GPTQ uses calibration data and Hessian info to adjust remaining weights to compensate error; AWQ protects salient weight channels by scaling. Both preserve quality far better at 4-bit." },
      { q: "Why does quantization speed up decode?", a: "Decode is memory-bandwidth bound: each token reads all weights. Fewer bits = fewer bytes read per token = more tokens/sec, plus smaller KV/weight footprint." },
    ],
    quiz: { q: "A 13B model in INT4 (weight-only) needs roughly…", options: ["26GB", "13GB", "6.5GB", "1.3GB"], answer: 2, why: "13B params × 4 bits / 8 = 6.5GB, plus small overhead for scales." },
  },
} satisfies Record<string, ConceptContent>);
