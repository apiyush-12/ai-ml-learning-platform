// Batch 17 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT17: Record<string, ConceptContent> = {
  "ml-hdbscan-varying-density-clustering": {
    id: "ml-hdbscan-varying-density-clustering",
    aliases: [],
    tagline: "DBSCAN with every density threshold at once: build the cluster hierarchy over all eps values, keep the clusters that persist longest.",
    intuition: [
      "DBSCAN's fatal flaw is one global eps: real data has a tight dense cluster and a loose sparse cluster side by side, and no single radius fits both — small eps shatters the sparse cluster into noise, large eps merges noise bridges into the dense one. In the viz, DBSCAN at eps=5 finds the dense cluster but fragments the sparse one; HDBSCAN finds both cleanly.",
      "HDBSCAN first transforms distances into mutual reachability distances: d_mreach(a,b) = max(core_k(a), core_k(b), d(a,b)), where core_k is the distance to the k-th nearest neighbour. Sparse points get pushed away from everything, which makes the minimum spanning tree of this graph robust to noise. Then it sweeps the density threshold λ = 1/distance from low to high, watching clusters split as density rises — a condensed cluster tree, pruned by min_cluster_size (splits smaller than that are just points 'falling out').",
      "Finally, each candidate cluster gets a stability score: how long it persists across λ levels, summed over its points (excess of mass). A bottom-up selection picks the set of clusters with maximum total stability. That is the whole trick: instead of you choosing eps, persistent clusters choose themselves. Main knob: min_cluster_size. Bonus outputs: soft membership strengths and outlier scores (GLOSH).",
    ],
    dryRun: [
      "Data: 26 tight points (sd 3.5), 22 sparse points (sd 9.5), 8 noise points.",
      "DBSCAN eps=5, minPts=4: dense cluster found whole; sparse cluster fragments — most of its points labelled noise.",
      "DBSCAN eps=14: sparse cluster found, but noise points near clusters get absorbed and bridges start merging things.",
      "HDBSCAN min_cluster_size=6: mutual reachability pushes noise away; sweeping λ, the dense cluster is born early and persists long (high stability), the sparse cluster persists at lower λ (also selected), noise falls out of everything.",
      "Result: 2 clusters covering both densities, noise labelled −1 — with no eps chosen by hand.",
    ],
    math: [
      "core_k(x) = distance from x to its k-th nearest neighbour (k = min_samples)",
      "d_mreach(a, b) = max{ core_k(a), core_k(b), d(a, b) }",
      "λ = 1 / distance — sweep λ upward = require higher density",
      "stability(cluster) = Σ_points (λ_point_leaves − λ_cluster_born)",
      "Select clusters maximising total stability (excess of mass)",
    ],
    code: `from sklearn.cluster import HDBSCAN

model = HDBSCAN(min_cluster_size=6, min_samples=4)
labels = model.fit_predict(X)          # -1 = noise
print(model.labels_)
print(model.probabilities_)            # soft membership strength
print(model.outlier_scores_)           # GLOSH outlier score`,
    example: "Customer segmentation where power users form a tight dense blob and casual users a diffuse cloud, plus bot accounts as noise. DBSCAN forces you to pick whose density counts; HDBSCAN returns both segments and flags the bots — the standard first choice for clustering embeddings (e.g. BERTopic uses UMAP + HDBSCAN for topic discovery).",
    mistakes: [
      "Setting min_cluster_size huge 'to be safe': real small clusters get pruned into noise. It means 'smallest group I care about' — set it from the problem.",
      "Feeding raw high-dimensional data: distances concentrate and density becomes meaningless. Reduce dimensions first (UMAP/PCA) — the BERTopic recipe.",
      "Forgetting to scale features: density is distance-based, so one large-unit feature dominates everything.",
      "Expecting every point labelled: noise (−1) is a feature. If you need full assignment, use soft clustering / prediction on new points.",
    ],
    interview: [
      { q: "HDBSCAN vs DBSCAN in one breath?", a: "DBSCAN picks one density threshold eps; HDBSCAN builds the full hierarchy over all thresholds using mutual-reachability distances and extracts the most stable (persistent) clusters, so varying-density clusters coexist and eps tuning disappears." },
      { q: "What does min_cluster_size control, and what is stability?", a: "min_cluster_size prunes the condensed tree: splits smaller than it are points falling out, not new clusters. Stability is how long a cluster persists as the density threshold λ rises, summed over points; selection maximises total stability." },
    ],
    quiz: { q: "A dataset has one very dense cluster and one very sparse cluster. DBSCAN struggles mainly because…", options: ["It needs k in advance", "One global eps cannot fit both densities", "It cannot label noise", "It only works in 2D"], answer: 1, why: "Small eps fragments the sparse cluster; large eps merges noise into the dense one. HDBSCAN's hierarchy over all density levels is exactly the fix." },
  },
  "ml-local-outlier-factor-lof": {
    id: "ml-local-outlier-factor-lof",
    aliases: [],
    tagline: "An outlier is not far from everything — it is in a much emptier neighbourhood than its neighbours are.",
    intuition: [
      "Global outlier methods (distance to centroid, z-score) fail when data has regions of different density: a point at the edge of a sparse cluster is 'far' yet perfectly normal there, while a point slightly outside a dense cluster is abnormal despite being closer to the centre. LOF fixes this by making density relative: compare each point's local density with the densities of its k nearest neighbours.",
      "The machinery: reachability distance reach_k(p, o) = max(k-distance(o), d(p, o)) smooths statistical fluctuations inside clusters. Local reachability density LRD(p) = 1 / average reachability distance to its k neighbours. Then LOF(p) = average LRD of neighbours ÷ LRD(p). LOF ≈ 1 means 'same density as my neighbours' (normal, wherever you are); LOF ≫ 1 means 'my neighbours live somewhere much denser than me' (local outlier).",
      "In the viz the planted point beside the dense cluster scores LOF ≈ 2+ even though it is not far away, while sparse-cluster points score ≈ 1. LOF gives a graded score, not just a label — rank points and inspect the top. It is transductive by default (scores the training set); sklearn's novelty=True mode scores new points.",
    ],
    dryRun: [
      "k = 8. Dense-cluster point: neighbours ~4 units away, LRD high; neighbours' LRD similar → LOF ≈ 1.0.",
      "Sparse-cluster point: neighbours ~12 units away, LRD low; but neighbours equally sparse → ratio ≈ 1.0. Normal.",
      "Planted point beside dense cluster: its 8 neighbours are dense points ~8-14 units away; its own LRD is low (far from them), theirs is high → LOF ≈ 2.2. Flagged.",
      "Far outlier: neighbours far and in a sparse region → LOF moderately high, but the near-dense one is the case global methods miss.",
      "Median LOF stays ≈ 1.0 at every k; only the ranking of the top points shifts with k.",
    ],
    math: [
      "reach_k(p, o) = max{ k-distance(o), d(p, o) }",
      "LRD_k(p) = 1 / ( (1/k) Σ_{o ∈ N_k(p)} reach_k(p, o) )",
      "LOF_k(p) = ( (1/k) Σ_{o ∈ N_k(p)} LRD_k(o) ) / LRD_k(p)",
      "LOF ≈ 1 normal · LOF ≫ 1 local outlier",
    ],
    code: `from sklearn.neighbors import LocalOutlierFactor

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.02)
labels = lof.fit_predict(X)            # -1 = outlier
scores = -lof.negative_outlier_factor_ # higher = more outlying

# score new points later:
lof_novelty = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X)
new_scores = -lof_novelty.score_samples(X_new)`,
    example: "Fraud detection on transactions: a ₹50,000 purchase is normal for a business account cluster (sparse, high-value) but wildly abnormal next to a student account cluster (dense, low-value). LOF flags the second, not the first — global thresholds flag both or neither.",
    mistakes: [
      "k too small (like 2-3): scores get jumpy and micro-clusters make normal points look outlying. k in 10-30 is typical; k must exceed the size of any legitimate micro-cluster.",
      "Using LOF in high dimensions without scaling/reduction: neighbour distances concentrate, densities equalise, LOF → 1 for everything.",
      "Treating LOF > 1 as 'outlier': half of normal points exceed 1 slightly. Rank and use a threshold like 1.5, or set contamination from the expected fraud rate.",
      "Forgetting novelty=True when scoring new data — default LOF only scores its training set.",
    ],
    interview: [
      { q: "LOF vs Isolation Forest vs one-class SVM?", a: "LOF: local density ratio, great when clusters have varying density, O(n²)-ish and k-sensitive. Isolation Forest: isolates points with random splits, scales to large/high-dim data, global notion. One-class SVM: boundary around normal data, needs scaling and nu/gamma tuning. LOF wins specifically on local outliers near dense regions." },
      { q: "Why reachability distance instead of raw distance in LRD?", a: "max(k-distance(o), d(p,o)) floors distances inside dense clusters, damping statistical fluctuation so points inside a cluster get similar densities and LOF ≈ 1 instead of noisy values." },
    ],
    quiz: { q: "A point inside a sparse cluster has LOF = 1.02. Interpretation?", options: ["It is an outlier", "Normal — its density matches its (sparse) neighbours", "k is too large", "It is a cluster centre"], answer: 1, why: "LOF is relative: sparse point among sparse neighbours has ratio ≈ 1. Absolute sparsity is not outlyingness." },
  },
  "ml-one-class-svm-novelty-detection": {
    id: "ml-one-class-svm-novelty-detection",
    aliases: [],
    tagline: "Train on normal only, draw the tightest boundary around it in kernel space, and let ν decide what fraction may fall outside.",
    intuition: [
      "Novelty detection is the setting where you have plenty of normal examples and almost no labelled anomalies — machine failure, fraud, disease. One-class SVM learns the region where normal data lives: in RBF-kernel feature space it finds the hyperplane that separates the data from the origin with maximum margin, which maps back to a closed boundary wrapped around the normal cloud in input space.",
      "The parameter ν (nu) is the star: it upper-bounds the fraction of training points allowed outside the boundary (training errors) and lower-bounds the fraction of points that become support vectors. Set ν = 0.05 and you are saying 'flag roughly the most unusual 5%'. In the viz, flagged-normal percentage tracks ν almost exactly, while the four planted anomalies stay outside until ν gets very small and the boundary balloons.",
      "The other knob is gamma (RBF width): large gamma = wiggly boundary hugging every bump (overfit, islands around points); small gamma = smooth, near-spherical boundary. Feature scaling is mandatory — distances drive everything. Alternatives in the same family: SVDD (smallest enclosing sphere in kernel space), Isolation Forest, and Gaussian/mixture density models.",
    ],
    dryRun: [
      "60 normal points, blob sd 10; 4 anomalies far outside. Train on normal only.",
      "ν = 0.10: boundary encloses 54/60 normal points (6 flagged ≈ 10% = ν), all 4 anomalies outside. Working as specified.",
      "ν = 0.02: boundary expands to include ~98% of normal points — and starts swallowing the nearest anomaly. Fewer false alarms, missed novelties.",
      "ν = 0.35: boundary shrinks to the dense core; 21/60 normal points flagged. Useless unless anomalies are extremely costly to miss and review capacity is huge.",
      "Decision function sign gives the label; its magnitude is the anomaly score for ranking.",
    ],
    math: [
      "min_{w,ρ,ξ} ½‖w‖² + (1/(νn)) Σ ξᵢ − ρ   s.t. w·φ(xᵢ) ≥ ρ − ξᵢ, ξᵢ ≥ 0",
      "Decision: f(x) = sign( Σᵢ αᵢ K(xᵢ, x) − ρ ),  K = RBF kernel",
      "ν ∈ (0,1]: upper bound on outlier fraction, lower bound on support-vector fraction",
      "γ (gamma): RBF width — boundary wiggliness",
    ],
    code: `from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

X_scaled = StandardScaler().fit_transform(X_normal)   # scaling is mandatory
model = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(X_scaled)

labels = model.predict(X_new_scaled)        # +1 normal, -1 novel
scores = model.decision_function(X_new_scaled)  # negative = more anomalous`,
    example: "Predictive maintenance: train on months of healthy vibration/temperature sensor data from a turbine. One-class SVM boundary = 'healthy region'; a reading outside it triggers inspection long before any labelled failure examples exist. ν is set from the false-alarm budget the maintenance team can actually handle.",
    mistakes: [
      "Training on data contaminated with anomalies: the boundary stretches to include them. Clean the training set or raise ν to allow them outside.",
      "Skipping feature scaling: one large-unit sensor dominates the RBF distances and the boundary is nonsense.",
      "Setting ν by guessing the anomaly rate in the wild: ν controls training-set exclusion; validate on held-out normal data + any known anomalies you can find.",
      "Using it on huge datasets: kernel SVM training is roughly O(n²)-O(n³). Subsample or switch to Isolation Forest / SGD one-class variants.",
    ],
    interview: [
      { q: "What exactly does ν control?", a: "It upper-bounds the fraction of training points outside the boundary and lower-bounds the fraction of support vectors. Practically: the expected false-alarm rate on normal data." },
      { q: "Novelty detection vs outlier detection?", a: "Novelty: training data is clean normal, detect new abnormal points. Outlier detection: training data itself is contaminated and you clean it. One-class SVM with novelty intent assumes clean training data; LOF/Isolation Forest are usually used for the contaminated case." },
    ],
    quiz: { q: "ν = 0.05 in one-class SVM means roughly…", options: ["5% of features are used", "At most ~5% of training points fall outside the boundary", "Learning rate 0.05", "5 support vectors"], answer: 1, why: "ν upper-bounds the training outlier fraction (and lower-bounds the support-vector fraction) — it is your false-alarm budget knob." },
  },
  "ml-mean-shift-clustering": {
    id: "ml-mean-shift-clustering",
    aliases: [],
    tagline: "Every point climbs the density hill it stands on; points that reach the same peak are a cluster. No k — peaks decide.",
    intuition: [
      "Mean shift starts from a non-parametric density estimate: place a Gaussian kernel of bandwidth h on every data point and sum — a smooth density landscape. Then each point repeatedly moves to the weighted mean of points around it (weights = kernel values), which is exactly gradient ascent on that density. Points converge to modes (peaks); points sharing a mode form a cluster.",
      "The viz shows trajectories climbing to three modes at moderate bandwidth. The bandwidth h is the only real parameter and it sets the scale of analysis: small h makes every bump a mode (dozens of micro-clusters), large h melts everything into one peak. There is no k, no assumed cluster shape — modes can sit on elongated, curved density ridges, which is why mean shift was a classic for image segmentation and object tracking (colour histogram modes).",
      "Costs: naive implementation is O(n²) per iteration and slow on big data; sklearn offers bin-seeding to speed it up. It also struggles when clusters have very different densities/scales — one global h again, the same disease as DBSCAN's eps, in milder form. Adaptive bandwidth variants exist.",
    ],
    dryRun: [
      "75 points, three blobs. h = 9: trajectories converge to 3 modes near the blob centres; sizes ≈ 25/25/25.",
      "h = 4: density landscape is bumpy; 6+ modes appear inside the blobs — over-segmentation.",
      "h = 14-18: modes drift toward each other as kernels overlap heavily; clusters merge.",
      "h = 20: one mode for everything. The scale question 'what size cluster do I believe in?' was answered 'the whole dataset'.",
      "Each iteration is a weighted average — no gradients computed explicitly, yet it provably climbs to a stationary point of the KDE.",
    ],
    math: [
      "KDE: f̂(x) = (1/n) Σᵢ K_h(x − xᵢ),  K Gaussian with bandwidth h",
      "Mean shift vector: m(x) = ( Σᵢ K_h(x−xᵢ)·xᵢ / Σᵢ K_h(x−xᵢ) ) − x",
      "Update: x ← x + m(x), repeat until ‖m(x)‖ ≈ 0 (a mode)",
      "m(x) ∝ ∇f̂(x) / f̂(x) — gradient ascent on the density",
    ],
    code: `from sklearn.cluster import MeanShift, estimate_bandwidth

bw = estimate_bandwidth(X, quantile=0.2, n_samples=500)
model = MeanShift(bandwidth=bw, bin_seeding=True).fit(X)
print(model.cluster_centers_)   # the modes
print(model.labels_)`,
    example: "Image segmentation: pixels in colour+position space climb to colour modes, giving regions without choosing how many colours the image has. Same idea tracks a coloured object across video frames — the mode follows the object's colour density peak.",
    mistakes: [
      "Treating bandwidth as a minor detail: it IS the model. Use estimate_bandwidth as a starting point and sanity-check mode counts across h values.",
      "Running naive mean shift on 100k points: O(n²) iterations crawl. Bin-seeding, subsampling, or approximate neighbours are required.",
      "Expecting noise labels: every point joins some mode, including outliers (they form tiny modes or get dragged in). Post-filter small clusters if noise matters.",
      "One h for multi-scale data: dense small clusters and diffuse large ones cannot both be resolved — consider HDBSCAN instead.",
    ],
    interview: [
      { q: "Mean shift vs K-Means?", a: "K-Means: you choose k, clusters are spherical Voronoi cells around means. Mean shift: k emerges from density modes at bandwidth h, cluster shapes follow density ridges, but it is slower and h-sensitive." },
      { q: "Why does the weighted-mean update climb the density?", a: "For a Gaussian kernel, the mean shift vector is proportional to the KDE gradient divided by the density, so iterating it is gradient ascent with an adaptive step size, converging to a mode." },
    ],
    quiz: { q: "Increasing mean-shift bandwidth h generally…", options: ["Creates more clusters", "Merges modes into fewer, larger clusters", "Adds noise labels", "Speeds convergence to more modes"], answer: 1, why: "Wider kernels smooth the density landscape; nearby peaks merge until eventually one mode remains." },
  },
  "ml-affinity-propagation": {
    id: "ml-affinity-propagation",
    aliases: [],
    tagline: "Points vote for their exemplar by exchanging messages until a set of real data points emerges as cluster centres.",
    intuition: [
      "Affinity propagation considers every point a potential exemplar (cluster centre) and lets points negotiate. Two messages flow between all pairs: responsibility r(i,k) — how much point i wants k as its exemplar, compared with i's best alternative; and availability a(i,k) — how appropriate it is for k to serve i, given how many other points want k. Damped updates iterate until exemplars (points where r(k,k)+a(k,k) > 0) stabilise.",
      "The preference parameter — each point's self-similarity s(k,k) — is the prior willingness to be an exemplar, and it controls cluster count: higher preference (closer to zero, since similarities are negative squared distances) → more exemplars. In the viz, preference −12 gives 3 exemplars for the 3 blobs; pushing toward −2 spawns many exemplars; very negative collapses to few.",
      "Exemplars being actual data points is the selling point: the centre of a document cluster is a real document you can read; of a face cluster, a real face. Costs are real too: O(n²) memory and messages, slow beyond a few thousand points, and convergence can oscillate without enough damping. It shines on small-to-medium data where interpretable centres matter.",
    ],
    dryRun: [
      "42 points, 3 blobs; similarity s(i,k) = −‖xᵢ−xₖ‖²/50, preference on the diagonal.",
      "Preference −30 to −12: exactly 3 exemplars emerge, one per blob, assignments clean.",
      "Preference −4: blobs start splitting, each half electing its own exemplar.",
      "Preference −2: 9 exemplars. Willingness to lead is cheap, so leadership proliferates.",
      "Damping 0.7 (new message = 0.7·old + 0.3·computed) prevents oscillation between competing exemplars.",
    ],
    math: [
      "r(i,k) ← s(i,k) − max_{k'≠k} { a(i,k') + s(i,k') }",
      "a(i,k) ← min{ 0, r(k,k) + Σ_{i'∉{i,k}} max(0, r(i',k)) }  (i ≠ k)",
      "a(k,k) ← Σ_{i'≠k} max(0, r(i',k))",
      "Exemplar k iff r(k,k) + a(k,k) > 0; preference s(k,k) sets cluster count",
    ],
    code: `from sklearn.cluster import AffinityPropagation

model = AffinityPropagation(preference=-12, damping=0.7,
                            random_state=0).fit(X)
print(model.cluster_centers_indices_)  # exemplar point indices
print(model.labels_)`,
    example: "Grouping support tickets where each cluster must be represented by one real ticket an agent can read; or face/photo organisation where the exemplar is the cover photo. Anywhere 'show me the most representative actual item' beats an abstract centroid.",
    mistakes: [
      "Running it on 50k points: similarity matrix alone is 2.5B entries. AP is for thousands of points, not millions — subsample or use K-Means/HDBSCAN.",
      "Leaving preference at the median-similarity default without checking exemplar count: it can wildly over/under-cluster depending on scale.",
      "Damping too low: messages oscillate and it never converges (sklearn warns). Raise damping toward 0.9 for stubborn data.",
      "Forgetting similarity choice matters: AP accepts any similarity — for text, cosine similarity often beats negative Euclidean distance.",
    ],
    interview: [
      { q: "Affinity propagation vs K-Medoids?", a: "Both choose real points as centres. K-Medoids needs k and optimises total distance by swaps; AP needs no k (preference instead), optimises via message passing, but is O(n²) memory and slower to converge." },
      { q: "What do responsibility and availability mean intuitively?", a: "Responsibility: evidence from i that k should be its exemplar versus alternatives. Availability: evidence from other points that k is a good exemplar to choose. A point becomes an exemplar when its self-responsibility plus self-availability turns positive." },
    ],
    quiz: { q: "Raising the preference parameter in affinity propagation generally…", options: ["Reduces cluster count", "Increases the number of exemplars/clusters", "Only affects speed", "Makes exemplars non-data points"], answer: 1, why: "Preference is each point's prior willingness to be an exemplar; higher willingness → more exemplars emerge." },
  },
  "ai-mixture-of-depths-conditional-compute": {
    id: "ai-mixture-of-depths-conditional-compute",
    aliases: [],
    tagline: "MoE routes tokens across experts; Mixture of Depths routes them across layers — easy tokens skip most of the network.",
    intuition: [
      "A dense transformer spends identical FLOPs on every token at every layer, yet tokens are not equally hard: 'the' needs little computation, a rare technical term needs a lot. Mixture of Depths (MoD, Google DeepMind 2024) puts a learned router at each layer that scores tokens and lets only the top-capacity fraction through that layer's attention + MLP. Skipped tokens pass via the residual connection, unchanged.",
      "Capacity is a hard budget: at 50% capacity each layer processes half the tokens, so layer FLOPs halve and — crucially for serving — the compute per sequence is fixed and predictable, unlike early-exit schemes with variable paths. In the viz, content words light up in most layers while function words are mostly skipped, and the router captures most of the score mass even at low capacity because importance is concentrated.",
      "The paper's headline: MoD matches dense quality at equal FLOPs, or reaches the same quality faster (up to ~50% fewer FLOPs per token at scale), and the saved compute can be reinvested in a larger model. It composes with MoE (route across experts AND depths). Challenges: router training stability, token dropping in causal decoding (a skipped token still must be predicted), and load balancing across devices.",
    ],
    dryRun: [
      "20 tokens, 10 layers. Capacity 50% → each layer processes its top-10 tokens by router score.",
      "Content tokens (cat, sat, dog, watched, porch…) are selected in most layers; 'the/on/from' mostly bypass.",
      "Router score mass captured at 50% capacity is well above 50% — importance is concentrated in fewer tokens.",
      "Capacity 25%: compute quarters, but some content tokens start missing layers they needed; quality proxy drops.",
      "Capacity 100% = ordinary dense transformer. MoD is a dial between dense and sparse-in-depth.",
    ],
    math: [
      "Router score: s = sigmoid(w·x_token) per token per layer",
      "Process token iff rank(s) ≤ capacity × sequence_length (top-k per layer)",
      "Skipped: x_out = x_in (residual bypass); processed: x_out = x_in + Block(x_in)",
      "FLOPs per layer ≈ capacity × dense FLOPs; total budget fixed in advance",
    ],
    code: `# Mixture of Depths layer (sketch, PyTorch-style)
scores = torch.sigmoid(router(x))              # (batch, seq)
k = int(capacity * seq_len)
top_scores, top_idx = scores.topk(k, dim=1)    # tokens this layer processes
selected = gather(x, top_idx)                  # (batch, k, d)
processed = block(selected) * top_scores[..., None]
x = x.scatter_add(1, top_idx, processed)       # residual bypass for the rest`,
    example: "Serving a large model where most tokens are predictable boilerplate (code syntax, formatting, common phrases): MoD spends depth where the information is, cutting cost per token while keeping quality — the same conditional-compute philosophy as MoE, applied to the depth axis instead of the width axis.",
    mistakes: [
      "Confusing MoD with MoE: MoE chooses which expert FFN processes a token (width); MoD chooses whether a layer processes it at all (depth). They compose.",
      "Assuming skipped tokens are deleted: they persist in the residual stream and later layers (and the final head) still see them.",
      "Ignoring causality in decoding: routing decisions use the token's own representation only; top-k across the sequence is a training/prefill luxury that needs care in autoregressive generation.",
      "Setting capacity too low for quality-critical tasks: below ~25% the router starts starving content tokens and quality falls off a cliff.",
    ],
    interview: [
      { q: "Mixture of Depths vs early exit?", a: "Early exit stops the whole sequence/example at some layer — variable compute, awkward batching. MoD fixes a per-layer token budget: total FLOPs are predetermined, easy tokens skip individual layers but can rejoin later ones." },
      { q: "Why does MoD beat dense at equal FLOPs?", a: "Compute is allocated by learned token importance instead of uniformly, so the model can be larger/deeper for the tokens that matter while the average cost stays fixed." },
    ],
    quiz: { q: "In Mixture of Depths at 50% capacity, a skipped token…", options: ["Is removed from the sequence", "Passes through the residual connection unchanged", "Goes to a different expert", "Gets a zero vector"], answer: 1, why: "Skipping means bypassing that layer's block via the residual stream; the token remains for later layers and prediction." },
  },
  "ai-token-pruning-merging-tome": {
    id: "ai-token-pruning-merging-tome",
    aliases: [],
    tagline: "Don't delete similar ViT tokens — merge them. Weighted averaging keeps the information, attention cost falls quadratically.",
    intuition: [
      "Vision transformers turn an image into hundreds of patch tokens, but neighbouring patches (sky, wall, background) are nearly identical. Token pruning deletes the 'unimportant' ones and loses whatever they carried. Token Merging (ToMe, Apple 2023) instead merges the most similar token pairs each layer: bipartite soft matching splits tokens into two sets, matches each token in set A to its most similar in set B, and merges the top-r matches by size-weighted averaging.",
      "Because merged tokens represent multiple originals, attention uses proportional attention (log size added to attention logits) so big tokens count proportionally. In the viz, merging r=4 tokens per layer for 6 layers shrinks 64 tokens substantially, and attention FLOPs fall with the square of token count — the speedup curve is steep.",
      "The practical magic: ToMe is training-free. It drops into a pretrained ViT (or audio/video transformer) and the paper reports roughly 2× throughput with minimal accuracy loss, more with light fine-tuning. It also composes with other speedups. The same idea now appears in multimodal LLMs, where image tokens dominate context and merging/pruning them cuts cost dramatically.",
    ],
    dryRun: [
      "64 patch tokens. r = 4 merges/layer, 6 layers → up to 24 merges, tokens drop toward ~40 (fewer if pairs overlap).",
      "Most similar pairs merge first: uniform background patches collapse into ×4, ×8 tokens; detailed regions stay separate.",
      "Attention FLOPs scale as n²: 64 → 40 tokens is (40/64)² ≈ 39% of original attention cost.",
      "r = 12, 12 layers: tokens crash toward single digits; accuracy proxy falls — merging dissimilar tokens destroys detail.",
      "Size-weighted averaging + proportional attention means a ×8 token influences attention like 8 tokens, not 1.",
    ],
    math: [
      "Bipartite matching: split tokens into A/B, match each a ∈ A to argmax_b cos(a, b)",
      "Merge top-r matches: x_merged = (s₁x₁ + s₂x₂)/(s₁ + s₂), size s = s₁ + s₂",
      "Proportional attention: attn logits += log(s) so merged tokens count by size",
      "Attention FLOPs ∝ n²d — halving tokens quarters attention cost",
    ],
    code: `# ToMe is a drop-in patch for timm ViTs (facebookresearch/ToMe)
import tome
model = timm.create_model("vit_large_patch16_224", pretrained=True)
tome.patch.timm(model)        # adds merging inside each block
model.r = 16                  # merge 16 tokens per layer
output = model(images)        # ~2x throughput, minimal accuracy drop`,
    example: "A multimodal LLM ingesting a 1024-token image: most patches are background. Merging similar visual tokens before the language model cuts prefill cost and context usage several-fold with little loss in visual understanding — now standard in efficient VLM serving.",
    mistakes: [
      "Merging by importance instead of similarity: ToMe's insight is redundancy, not importance — two important-but-identical tokens should merge; an unimportant-but-unique token should stay.",
      "Forgetting proportional attention: without log-size bias, a merged ×16 background token counts the same as one detail token and representations skew.",
      "Cranking r until tokens vanish: accuracy holds over a wide range then falls off a cliff when dissimilar tokens are forced together.",
      "Assuming it needs retraining: the headline result is training-free; fine-tuning only recovers the last bit of accuracy.",
    ],
    interview: [
      { q: "Token merging vs token pruning?", a: "Pruning deletes tokens (information lost, importance must be judged); merging averages similar tokens (information preserved in weighted form, redundancy judged by similarity). Merging degrades more gracefully at high compression." },
      { q: "Why bipartite matching instead of all-pairs?", a: "All-pairs matching can chain-merge many tokens into one and is harder to parallelise; bipartite A/B matching bounds merges, avoids conflicts, and runs efficiently on GPU." },
    ],
    quiz: { q: "Halving the token count in a transformer reduces attention FLOPs to about…", options: ["50%", "25%", "75%", "No change"], answer: 1, why: "Attention is quadratic in sequence length: (n/2)² = n²/4." },
  },
  "ai-retro-retrieval-augmented-pretraining": {
    id: "ai-retro-retrieval-augmented-pretraining",
      aliases: [],
      tagline: "RAG at inference is common; RETRO retrieves during pretraining itself, so knowledge lives in a database, not the weights.",
      intuition: [
        "Standard LMs must memorise facts in parameters — expensive, frozen at training time, and impossible to edit or delete. RETRO (DeepMind, 2021) splits the training text into chunks (64 tokens in the paper); for each chunk it retrieves the nearest-neighbour chunks from a database of ~2 trillion tokens, and chunked cross-attention layers let the model read those neighbours while predicting the next chunk. The model learns, during pretraining, how to use retrieved text.",
        "In the viz, selecting a chunk retrieves its closest database chunks by embedding similarity and cross-attention weights them — the top neighbour often contains the exact fact or continuation pattern needed, so the model copies rather than recalls. The paper's headline: a 7.5B RETRO matched or beat GPT-3 (175B, 25× larger) on several benchmarks, because database size substitutes for parameters.",
        "RETRO is the ancestor of retrieval-augmented pretraining generally (Atlas, kNN-LM, in-context RALM variants). Benefits: update knowledge by editing the database, cite sources, remove data for privacy. Costs: retrieval infrastructure inside the training loop, index freshness, and serving must query the database at inference too. Modern RAG gets much of the benefit without retraining, which is why RETRO-style training is less common than inference-time RAG — but the parameter-efficiency lesson stands.",
      ],
      dryRun: [
        "Chunk: 'photosynthesis converts sunlight into…' → embedding → nearest database chunks retrieved.",
        "Top neighbour: 'chlorophyll absorbs sunlight for photosynthesis in leaves' (cosine highest) gets most cross-attention weight.",
        "Model predicts the continuation using retrieved context + its own weights; gradient updates teach it when to trust retrieval.",
        "Database 10^6 → 10^12 tokens: perplexity falls steadily (illustrative curve) — bigger memory, same parameters.",
        "Swap the database for fresher data at inference: knowledge updates with zero retraining.",
      ],
      math: [
        "Chunk sequence into blocks of length L (64); retrieve top-k neighbours per chunk by embedding cosine similarity",
        "Chunked cross-attention: chunk i attends to retrieved neighbours of chunk i−1 (causality preserved)",
        "P(x) = LM(x | retrieved neighbours) — knowledge externalised to the database",
        "Scaling: quality grows with database size at fixed parameter count",
      ],
      code: `# RETRO-style training step (sketch)
chunks = split_into_chunks(tokens, chunk_len=64)
for i, chunk in enumerate(chunks):
    neighbours = index.search(embed(chunk), top_k=2)   # frozen retriever
    # cross-attention reads neighbours of the PREVIOUS chunk
    logits = model(chunk, retrieved=neighbours_prev)
    loss = cross_entropy(logits, next_tokens)
    loss.backward()`,
      example: "A legal/medical assistant whose knowledge must be current, citable, and deletable: retrieval-augmented pretraining bakes in the skill of grounding answers in retrieved passages, while the database (case law, drug references) updates daily without retraining the model.",
      mistakes: [
        "Confusing RETRO with inference-time RAG: RAG bolts retrieval onto a frozen model via the prompt; RETRO trains with retrieval inside the architecture (cross-attention), so usage is learned, not prompted.",
        "Retrieving neighbours of the current chunk including itself: leakage — the answer is in the retrieved text. RETRO attends to neighbours of the previous chunk and excludes the source document.",
        "Ignoring index cost: a trillion-token database needs approximate nearest-neighbour infrastructure (ScaNN/FAISS) in both training and serving.",
        "Assuming retrieval removes hallucination: the model can still ignore or misuse neighbours; grounding improves, it is not guaranteed.",
      ],
      interview: [
        { q: "Why can RETRO be 25× smaller than GPT-3 at similar quality?", a: "Facts live in the retrieval database instead of parameters; parameters only need language and reasoning skill plus the ability to use retrieved text. Database size scales knowledge without scaling FLOPs per token much." },
        { q: "RETRO vs RAG — when would you choose each today?", a: "RAG: no retraining, works with any hosted model, knowledge in prompts. RETRO-style: you control pretraining and want parameter efficiency + learned grounding, at the cost of training/serving complexity. Most products choose RAG; frontier labs explore both." },
      ],
      quiz: { q: "RETRO differs from standard RAG mainly because retrieval happens…", options: ["Only at inference, in the prompt", "During pretraining, via chunked cross-attention", "After fine-tuning", "In a separate summariser"], answer: 1, why: "RETRO trains with retrieval inside the architecture; RAG adds retrieval at inference time to a frozen model." },
  },
  "ai-memory-layers-product-key-memory": {
    id: "ai-memory-layers-product-key-memory",
      aliases: [],
      tagline: "A billion-parameter key-value memory inside the network, queried for the cost of a few thousand dot products.",
      intuition: [
        "Feed-forward layers are where transformers store much of their factual knowledge, but every parameter costs FLOPs on every token. Memory layers (Lample et al., 2019; scaled by Meta's Memory Layers at Scale, 2024) replace/augment FFNs with a huge key-value store: the token's representation forms a query, retrieves the top-k value vectors by key similarity, and adds them to the residual stream. Only retrieved values are touched — parameters decouple from compute.",
        "The trick that makes it feasible is product keys: split the query in half, keep two sets of √N sub-keys, and define N memory slots as all pairs of sub-keys. Scoring needs only 2√N dot products (two half-queries against √N sub-keys each), then combining top candidates from each half gives the best slots, since slot score = score_a + score_b. In the viz, a million slots need 2,000 dot products instead of a million — 500× fewer — while holding ~1B value parameters.",
        "Meta's 2024 result: memory layers beat MoE at equal FLOPs/parameters on factual QA, and memory can be swapped/updated without retraining the backbone — a step toward editable model knowledge. Challenges: memory bandwidth (gathering values), training stability of sparse retrieval, and keeping keys well-distributed so slots don't die unused.",
      ],
      dryRun: [
        "N = 10^6 slots, d = 1024 → values alone are ~1B parameters.",
        "Dense lookup: 1,000,000 dot products per token. Product keys: √N = 1,000 sub-keys per half → 2,000 dot products.",
        "Query halves score sub-keys; top A scores 3.20, 2.83…; top B scores 2.90, 2.59…; best slot = (a*, b*) with score 6.10.",
        "Retrieve top-k slot values, weight by softmax over scores, add to residual stream.",
        "Scale N to 10^7: parameters ×10, lookup cost only ×√10 ≈ 3.2.",
      ],
      math: [
        "Memory: keys K ∈ R^{N×d}, values V ∈ R^{N×d}; retrieve top-k by q·kᵢ",
        "Product keys: K = pairs (k^A_i, k^B_j), N = √N × √N slots",
        "score(slot i,j) = q_A·k^A_i + q_B·k^B_j — separable, so search each half independently",
        "Lookup cost O(√N·d) instead of O(N·d); parameters O(N·d)",
      ],
      code: `# Product-key memory lookup (sketch)
q_a, q_b = query.chunk(2, dim=-1)
scores_a, idx_a = (subkeys_a @ q_a).topk(k)     # sqrt(N) dot products
scores_b, idx_b = (subkeys_b @ q_b).topk(k)
pair_scores = scores_a[:, None] + scores_b[None, :]
top = pair_scores.flatten().topk(k)             # best memory slots
values = memory_values[slot_indices(top)]       # gather only k vectors
out = softmax(top.values) @ values`,
      example: "A model that must know millions of entities (products, people, places): memory layers store them as retrievable values — update the memory when facts change instead of retraining, and pay almost no extra FLOPs per token. The same decoupling idea as MoE/RETRO, inside the weights.",
      mistakes: [
        "Confusing memory layers with KV cache: KV cache stores this conversation's activations; memory layers are learned parameters storing training knowledge.",
        "Scoring all N keys densely: that destroys the point — product keys (or ANN indexes) are what make huge memories affordable.",
        "Ignoring dead slots: without load-balancing/key regularisation, a few slots win all queries and most of the memory is wasted.",
        "Assuming free parameters: values must be stored and gathered — memory capacity and bandwidth, not FLOPs, become the bottleneck.",
      ],
      interview: [
        { q: "Memory layers vs MoE vs RETRO — same idea?", a: "All decouple parameters/knowledge from per-token FLOPs. MoE: sparse expert FFNs. Memory layers: sparse key-value retrieval inside the network. RETRO: external text database with cross-attention. They differ in where knowledge lives and how it updates." },
        { q: "How do product keys achieve O(√N) lookup?", a: "Keys factorise into two sub-key sets; slot score is the sum of half-scores, so top slots come from combining top sub-keys from each half — only 2√N dot products for N slots." },
      ],
      quiz: { q: "Product-key memory with N = 1,000,000 slots needs about how many dot products per lookup?", options: ["1,000,000", "2,000", "20", "1,000"], answer: 1, why: "2√N = 2 × 1,000 = 2,000 — each query half scores √N sub-keys." },
  },
  "ai-dynamic-neural-networks-adaptive-depth": {
    id: "ai-dynamic-neural-networks-adaptive-depth",
      aliases: [],
      tagline: "Static networks spend the same compute on trivial and brutal inputs. Dynamic networks decide per input how much thinking it deserves.",
      intuition: [
        "A photo of a cat on a white background and a cluttered street scene get identical FLOPs from a static CNN; '2+2' and a competition integral get identical depth from a static transformer. Dynamic neural networks adapt computation to input difficulty: early-exit classifiers attach prediction heads at intermediate layers and stop when confident (MSDNet), SkipNet learns gates that skip residual blocks, dynamic width prunes channels per input, and Mixture of Depths does it per token inside transformers.",
        "In the viz, each input exits when its confidence crosses the threshold: easy inputs leave after a few layers, hard ones use full depth. The threshold is an inference-time budget dial — one trained model serves a phone (low threshold, fast) and a server (high threshold, accurate). Average layers, compute saved, and accuracy trade off smoothly as you move it.",
        "The engineering catches are real: confidence must be calibrated (overconfident early exits are wrong exits, shown as red rows), and batched GPU serving prefers uniform shapes — variable per-example paths can waste the theoretical savings unless the runtime groups by exit depth. Dynamic compute wins biggest in latency-sensitive, single-stream, or edge settings, and in transformers where token-level routing (MoD) keeps budgets fixed.",
      ],
      dryRun: [
        "24 inputs: easy/medium/hard. Threshold 0.80: easy exit ~L3-4, hard run to L10-12.",
        "Average depth well below 12 → double-digit % compute saved at near-full accuracy.",
        "Threshold 0.40: everything exits early; hard inputs exit before 'knowing enough' — red wrong rows appear, accuracy drops.",
        "Threshold 0.97: almost everything runs full depth; accuracy maxes, savings vanish. You rebuilt a static network.",
        "The sweet spot is where the accuracy-compute curve bends — chosen per deployment budget, not at training time.",
      ],
      math: [
        "Early exit: exit at first layer l where max softmax prob (confidence) ≥ τ",
        "Expected FLOPs = Σ_l P(exit at l) × FLOPs(≤ l) — budget via τ",
        "Training: loss = Σ_l w_l · CE(head_l, y) (+ compute penalty λ·E[depth] for gated variants)",
        "SkipNet gate: g_l(x) ∈ {0,1} learned with RL / Gumbel-softmax relaxation",
      ],
      code: `# Early-exit inference (sketch)
h = embed(x)
for layer, head in zip(layers, exit_heads):
    h = layer(h)
    logits = head(h)
    if softmax(logits).max() >= threshold:   # confident enough
        return logits                         # skip remaining layers
return final_head(h)`,
      example: "On-device vision: most camera frames are easy (empty room, clear face) and exit in 3 layers, saving battery; ambiguous frames automatically get full depth. Same model, adaptive budget — also used in speculative/anytime inference for LLMs where easy tokens draft cheaply.",
      mistakes: [
        "Trusting raw softmax confidence: modern nets are overconfident; calibrate (temperature scaling) or the threshold exits wrong answers early.",
        "Reporting FLOPs saved as latency saved: batched serving with mixed exit depths may pad to the deepest path. Measure wall-clock in your serving setup.",
        "Training only the final head: intermediate exits need their own supervised heads (deep supervision), or early features are not prediction-ready.",
        "One threshold for all classes/users: costly-error classes deserve higher thresholds; make the budget risk-aware.",
      ],
      interview: [
        { q: "Dynamic depth vs Mixture of Depths?", a: "Classic dynamic networks adapt per example (whole input exits/skips) — variable compute, batching pain. MoD adapts per token with a fixed per-layer budget — predictable FLOPs, transformer-friendly. Same philosophy, different granularity." },
        { q: "How do you train early-exit networks?", a: "Attach classifier heads at exit points and train with a weighted sum of their losses (deep supervision), sometimes plus a compute penalty; calibrate confidence afterwards and pick the threshold on validation data for the target budget." },
      ],
      quiz: { q: "Raising the early-exit confidence threshold generally…", options: ["Saves more compute, lowers accuracy", "Uses more compute, raises accuracy", "No effect on either", "Only affects training"], answer: 1, why: "Higher τ means fewer early exits: deeper average paths, more FLOPs, fewer premature wrong answers." },
  },
};
