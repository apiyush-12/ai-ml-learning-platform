// Batch 7 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT7: Record<string, ConceptContent> = {
  "ml-derivative-partial-derivative": {
    id: "ml-derivative-partial-derivative",
    aliases: ["ml-gradient", "ml-chain-rule"],
    tagline: "A derivative is a slope at a point; a gradient is all the slopes at once; the chain rule multiplies slopes through layers — that trio trains every model.",
    intuition: [
      "The derivative f′(x) is the slope of the tangent line touching the curve at x: how fast the output changes per tiny change in input. Positive slope = increasing, negative = decreasing, zero = flat (a minimum, maximum, or saddle). Drag the point on the curve and watch the tangent tilt; at the bottom it is exactly horizontal — which is why 'gradient = 0' means 'stop, you're at an optimum'.",
      "With many inputs, each input gets its own partial derivative ∂f/∂xᵢ (vary xᵢ, freeze the rest). Stack them into a vector and you have the gradient ∇f. It points in the direction of steepest increase, and its length is that steepest slope. Gradient descent simply walks against it.",
      "The chain rule handles composition: if y = f(u) and u = g(x), then dy/dx = f′(u)·g′(x) — local slopes multiply along the path. A neural network is a long composition, so backpropagation is the chain rule applied layer by layer, multiplying Jacobians from the loss back to every weight.",
    ],
    dryRun: [
      "f(x) = x² − 4x + 5. f′(x) = 2x − 4. At x=0 slope −4 (falling steeply); at x=2 slope 0 (the minimum, f=1); at x=4 slope +4 (climbing).",
      "Two inputs: L(w,b) = (w+b−3)². At w=1, b=1: ∂L/∂w = 2(w+b−3) = −2, ∂L/∂b = −2. Gradient ∇L = (−2, −2).",
      "Gradient descent step η=0.1: w ← 1 − 0.1·(−2) = 1.2, b ← 1.2. Loss: (2−3)²=1 → (2.4−3)²=0.36. Downhill, as promised.",
      "Chain rule: y = (3x+1)². Inner u=3x+1, outer y=u². dy/dx = 2u·3 = 6(3x+1). At x=1: u=4, dy/dx = 24.",
      "Neural net version: loss → sigmoid → weighted sum → weight. dL/dw = dL/dŷ · dŷ/dz · dz/dw — three local slopes multiplied. That product is backprop in one line.",
    ],
    math: [
      "f′(x) = lim(h→0) [f(x+h) − f(x)] / h   — slope of the tangent",
      "partial: ∂f/∂xᵢ = derivative w.r.t. xᵢ holding others fixed",
      "gradient ∇f = (∂f/∂x₁, …, ∂f/∂xₙ) — direction of steepest ascent",
      "chain rule: dy/dx = (dy/du)·(du/dx);  in nets: product of local Jacobians",
    ],
    code: `import sympy as sp

x, w, b = sp.symbols("x w b")
f = x**2 - 4*x + 5
print(sp.diff(f, x))              # 2*x - 4
print(sp.diff(f, x).subs(x, 2))   # 0  -> minimum at x=2

L = (w + b - 3)**2
grad = [sp.diff(L, v) for v in (w, b)]
print([g.subs({w: 1, b: 1}) for g in grad])   # [-2, -2] the gradient

# In practice autograd (PyTorch) does this for billions of parameters:
# loss.backward()  ->  every .grad filled by the chain rule`,
    example: "Sensitivity analysis: ∂(predicted price)/∂(area) tells a broker the marginal value of a square foot. In deep learning the same idea scales: ∂loss/∂weight for a trillion weights, computed in one backward pass — without calculus there is no training.",
    mistakes: [
      "Treating the gradient as a single number in multi-variable problems — it is a vector, one partial per input, and descent steps along the whole vector.",
      "Forgetting the inner derivative in the chain rule: d/dx[(3x+1)²] is 2(3x+1)·3, not 2(3x+1). Missing factors are the classic backprop bug.",
      "Assuming gradient = 0 means global minimum — it also happens at maxima and saddle points (common in deep nets).",
    ],
    interview: [
      { q: "Why does gradient descent step in the negative gradient direction?", a: "The gradient points toward steepest increase of the loss; the negative direction is steepest decrease locally. For a small enough step, loss is guaranteed to fall (first-order Taylor: ΔL ≈ ∇L·Δw < 0)." },
      { q: "How is backpropagation just the chain rule?", a: "The loss is a composition of layer functions. ∂L/∂w for an early weight equals the product of local derivatives along every path from w to the loss; backprop computes these products efficiently by reusing intermediate terms from output to input." },
    ],
    quiz: { q: "f(x) = (2x)³. f′(x) equals…", options: ["3(2x)²", "6(2x)²", "24x²", "Both 6(2x)² and 24x²"], answer: 3, why: "Chain rule: 3(2x)²·2 = 6(2x)² = 24x². Forgetting the inner derivative 2 is the trap." },
  },
  "ml-eigenvalues-eigenvectors": {
    id: "ml-eigenvalues-eigenvectors",
    aliases: ["ml-svd-singular-value-decomposition"],
    tagline: "Most vectors get rotated by a matrix; eigenvectors only get stretched — and SVD finds those special directions for any matrix at all.",
    intuition: [
      "Apply a matrix A to a vector v and usually v changes direction. Eigenvectors are the exceptions: A·v = λv — same direction, scaled by the eigenvalue λ. They are the matrix's natural axes: along them, a complicated transform becomes simple stretching. Drag the test vector around the circle: only at the eigen-directions does the output arrow line up with the input.",
      "SVD (Singular Value Decomposition) generalizes this to any matrix, even rectangular: A = UΣVᵀ — rotate (Vᵀ), stretch along axes by singular values σ₁ ≥ σ₂ ≥ … (Σ), rotate again (U). The unit circle becomes an ellipse whose semi-axes are the singular values. Big σ = important direction; tiny σ = nearly-dead direction you can drop.",
      "Dropping small singular values is rank-k approximation — the mathematically optimal compression of a matrix. It powers PCA (eigenvectors of the covariance matrix), recommender matrix factorization, image compression, and LoRA's low-rank idea. Slide k and watch the image sharpen as ranks are added back.",
    ],
    dryRun: [
      "A = [[2, 1], [1, 2]]. Try v = (1, 1): A·v = (3, 3) = 3·v → eigenvector, λ=3. Try v = (1, −1): A·v = (1, −1) = 1·v → eigenvector, λ=1.",
      "Try v = (1, 0): A·v = (2, 1) — direction changed. Not an eigenvector. Most vectors behave like this.",
      "SVD of the same A: singular values 3 and 1 (symmetric positive-definite, so σ = λ). Unit circle → ellipse with semi-axes 3 and 1, tilted 45°.",
      "Rank-1 approximation keeps only σ₁=3: A ≈ 3·u₁v₁ᵀ. Storage: 2+2 numbers instead of 4, capturing 9/(9+1) = 90% of the energy (σ² share).",
      "Image 512×512, rank k=20: store 20·(512+512) ≈ 20k numbers instead of 262k — 13× smaller, visually near-identical if singular values decay fast.",
    ],
    math: [
      "eigen: A·v = λ·v   (v ≠ 0) — direction preserved, length scaled by λ",
      "SVD: A = U Σ Vᵀ,  σ₁ ≥ σ₂ ≥ … ≥ 0 on Σ's diagonal",
      "rank-k approx: Aₖ = Σᵢ₌₁..k σᵢ uᵢ vᵢᵀ — optimal in Frobenius norm (Eckart–Young)",
      "energy kept = Σᵢ₌₁..k σᵢ² / Σ σᵢ²;  PCA = eigendecomposition of covariance",
    ],
    code: `import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])
vals, vecs = np.linalg.eig(A)
print(vals)          # [3. 1.]  eigenvalues
print(vecs)          # columns: (1,1)/sqrt2 and (1,-1)/sqrt2 directions

U, S, Vt = np.linalg.svd(A)
print(S)             # singular values [3. 1.]
A_rank1 = (U[:, :1] * S[:1]) @ Vt[:1]   # best rank-1 approximation
print(A_rank1)       # [[1.5 1.5] [1.5 1.5]] - 90% of energy kept`,
    example: "Google's original PageRank is an eigenvector (the stationary distribution of the web graph). Netflix-style recommenders factorize the rating matrix with SVD-like methods. PCA directions are covariance eigenvectors ordered by eigenvalue = variance explained.",
    mistakes: [
      "Assuming every matrix has real eigenvectors — rotations have none in ℝ² (complex eigenvalues). SVD always exists, which is why it is the workhorse.",
      "Confusing eigenvalues with singular values: equal only for symmetric positive-semidefinite matrices; singular values are always ≥ 0 and defined for rectangular matrices.",
      "Keeping rank by count instead of energy: k=20 might keep 99% or 40% of σ² energy depending on decay — check the spectrum.",
    ],
    interview: [
      { q: "Eigen-decomposition vs SVD?", a: "Eigen needs a square matrix and can fail (non-diagonalizable, complex values). SVD works for any m×n matrix, always exists, singular values are non-negative and sorted — it is the general-purpose factorization; PCA and low-rank approximation build on it." },
      { q: "Why is rank-k SVD the best compression?", a: "Eckart–Young theorem: among all rank-k matrices, truncated SVD minimizes Frobenius (and spectral) error. No other rank-k representation of the same data is closer." },
    ],
    quiz: { q: "A·v = −2v. v is an eigenvector with eigenvalue…", options: ["2", "−2 (direction flips, length doubles)", "0", "Not an eigenvector"], answer: 1, why: "λ = −2: the vector stays on its line, flips direction, and doubles in length." },
  },
  "ml-anomaly-detection": {
    id: "ml-anomaly-detection",
    aliases: ["ml-isolation-forest", "ml-local-outlier-factor-lof"],
    tagline: "Normal points hide in the crowd and take many random cuts to isolate; anomalies stand alone and get separated in a few snips.",
    intuition: [
      "Anomaly detection finds rare points that don't fit the pattern — fraud, sensor faults, intrusions — usually without labeled examples. Isolation Forest flips the usual approach: instead of modeling normality, it directly isolates points with random axis-aligned cuts (random feature, random split value), building random trees until each point is alone.",
      "A point deep inside a dense cluster needs many cuts to separate; an isolated outlier is separated after 2–3 cuts. Average path length over many trees becomes the anomaly score: short path = anomalous. Step through the splits and watch the far points get boxed off first.",
      "Contamination is your prior: the expected fraction of anomalies (e.g. 2%). It sets the score threshold. Set it too high and you flag normal points (false alarms); too low and real anomalies slip through. LOF (Local Outlier Factor) is the density cousin: a point is anomalous if its neighborhood is much sparser than its neighbors' neighborhoods.",
    ],
    dryRun: [
      "100 transactions cluster around (amount ₹500, hour 14). One point: (₹95,000, hour 3).",
      "Random cut 1: amount < 40,000? The outlier is alone on the right branch immediately. Path length ≈ 1–2.",
      "A normal point needs cut after cut — amount, hour, amount again — ~10+ splits before it is isolated from its 99 neighbors.",
      "Score s = 2^(−E[h(x)]/c(n)): E[h]=2 with c(100)≈8.4 gives s≈0.85 (anomalous, near 1); E[h]=10 gives s≈0.44 (normal, below 0.5).",
      "Contamination=0.02 → threshold at the 98th percentile of scores: top 2 points flagged. If truly 5 anomalies exist, 3 are missed by construction.",
    ],
    math: [
      "isolation tree: random feature + random split until point is alone (or depth limit)",
      "score s(x) = 2^(−E[h(x)] / c(n)),  c(n) ≈ 2H(n−1) − 2(n−1)/n",
      "s → 1: anomaly;  s ≈ 0.5: normal;  threshold set by contamination quantile",
      "LOF: ratio of neighbors' local density to point's own; LOF >> 1 = outlier",
    ],
    code: `from sklearn.ensemble import IsolationForest

X = transactions[["amount", "hour", "items"]]   # mostly normal data
model = IsolationForest(contamination=0.02, random_state=0).fit(X)
pred = model.predict(X)          # -1 = anomaly, 1 = normal
scores = model.decision_function(X)  # lower = more anomalous
print(f"flagged {(pred == -1).sum()} of {len(X)} transactions")`,
    example: "Credit-card fraud (rare, unlabeled, evolving), predictive maintenance (vibration sensor drifting before failure), network intrusion detection. In all three, labeled anomalies are too scarce for supervised learning — isolation needs only the assumption that anomalies are few and different.",
    mistakes: [
      "Guessing contamination carelessly: it directly caps how many points you flag. Estimate from domain rates and validate flagged samples manually.",
      "Feeding raw IDs or timestamps as features — random cuts on meaningless axes dilute the signal. Engineer behavioral features (amount vs user's own average).",
      "Expecting clusters of anomalies to be caught: a tight group of similar frauds isolates slowly (they shelter each other). LOF/density methods or supervised models handle grouped anomalies better.",
    ],
    interview: [
      { q: "Why does Isolation Forest scale to big data?", a: "Each tree trains on a small subsample (default 256 points) and depth is capped at ~log2(256)=8; scoring is tree traversal. No distance computations over the full dataset, unlike LOF's k-NN searches." },
      { q: "Anomaly detection vs classification?", a: "Classification needs labeled examples of both classes and learns a boundary. Anomaly detection assumes anomalies are rare/different and often trains on mostly-normal data — right when labels don't exist or anomalies keep changing shape." },
    ],
    quiz: { q: "In Isolation Forest, an anomaly is identified by…", options: ["Long average path length", "Short average path length to isolation", "High density neighborhood", "Large cluster size"], answer: 1, why: "Isolated points separate in a few random cuts; crowded normal points need many. Short path → score near 1." },
  },
  "ml-text-features-tf-idf": {
    id: "ml-text-features-tf-idf",
    aliases: ["ml-text-features-bag-of-words", "ai-word2vec"],
    tagline: "TF-IDF weights words by how surprising they are; Word2Vec goes further and learns meaning as geometry — king − man + woman ≈ queen.",
    intuition: [
      "Classical NLP must turn text into numbers. Bag of Words counts word occurrences per document — simple, but 'the' dominates every document and word order vanishes. TF-IDF fixes the weighting: term frequency (how often in this doc) × inverse document frequency (how rare across all docs). A word in every document ('the', 'is') gets IDF ≈ 0 and disappears; a word frequent here but rare elsewhere ('photosynthesis' in one doc) scores high.",
      "TF-IDF vectors power search ranking and classic text classification (spam, sentiment) with logistic regression or Naive Bayes — still strong baselines. But they are sparse and blind to synonymy: 'car' and 'automobile' are orthogonal dimensions with zero similarity.",
      "Word2Vec learns dense embeddings instead: train a shallow network to predict a word from its neighbors (CBOW) or neighbors from a word (skip-gram), and the hidden weights become word vectors. Words sharing contexts land close together, and relationships become consistent directions — the analogy arithmetic king − man + woman lands nearest to queen. This is the direct ancestor of LLM embeddings.",
    ],
    dryRun: [
      "Corpus of 3 docs. 'the' appears in all 3: IDF = log(3/3) = 0 → weight 0 everywhere. Gone, as desired.",
      "'cat' in doc1 twice (TF=2/10 words=0.2), appears in 1 of 3 docs: IDF = log(3/1) ≈ 1.10 → TF-IDF ≈ 0.22.",
      "'sat' in doc1 once (TF=0.1), in 2 of 3 docs: IDF = log(3/2) ≈ 0.41 → TF-IDF ≈ 0.04. 'cat' outweighs 'sat' 5× — it identifies the document.",
      "Word2Vec toy space: king=(0.9, 0.8), man=(0.8, 0.2), woman=(0.2, 0.2). king − man + woman = (0.3, 0.8).",
      "Nearest vector to (0.3, 0.8) is queen=(0.3, 0.85) — royalty axis preserved, gender axis swapped. Analogy solved by arithmetic.",
    ],
    math: [
      "TF(t,d) = count(t in d) / |d|;   IDF(t) = log(N / df(t))",
      "TF-IDF(t,d) = TF(t,d) · IDF(t) — high only if frequent here AND rare globally",
      "cosine similarity between TF-IDF vectors ranks documents for a query",
      "Word2Vec skip-gram: maximize Σ log P(context words | center word)",
    ],
    code: `from sklearn.feature_extraction.text import TfidfVectorizer

docs = ["the cat sat on the mat", "the dog sat on the log",
        "quantum entanglement is spooky"]
vec = TfidfVectorizer()
X = vec.fit_transform(docs)
print(vec.get_feature_names_out())
print(X.toarray().round(2))   # 'the' ~0; 'cat','quantum' high in their docs

from gensim.models import Word2Vec
model = Word2Vec(sentences, vector_size=100, window=5, min_count=2)
print(model.wv.most_similar(positive=["king", "woman"], negative=["man"]))`,
    example: "Search engines' classic ranking core (BM25 is TF-IDF's refined descendant), legal e-discovery, and spam filters still run on TF-IDF. Word2Vec-style embeddings seeded semantic search — and every transformer embedding layer is their contextual grandchild.",
    mistakes: [
      "Fitting TF-IDF vocabulary/IDF on train+test together — IDF statistics leak test information. Fit on train only, transform test.",
      "Expecting TF-IDF to understand synonyms or negation ('not good' ≈ 'good' in bag-of-words). N-grams help slightly; embeddings/transformers solve it.",
      "Using raw counts instead of TF-IDF for long documents: length dominates similarity. Normalize (TF) and down-weight common words (IDF).",
    ],
    interview: [
      { q: "Why does IDF use a logarithm?", a: "Document frequency spans orders of magnitude; log compresses it so a word in 1 vs 10 docs matters more than 10,000 vs 100,000. It also keeps weights in a sane range and has an information-theoretic reading: surprise of seeing the term." },
      { q: "TF-IDF vs Word2Vec vs transformer embeddings?", a: "TF-IDF: sparse, interpretable, exact-match, no semantics. Word2Vec: dense, semantic, but one static vector per word ('bank' same everywhere). Transformers: contextual vectors — 'bank' differs by sentence — at far higher compute cost." },
    ],
    quiz: { q: "A word appears in every document of the corpus. Its IDF is…", options: ["Maximum", "log(N) ", "0 — it carries no discriminating information", "Negative"], answer: 2, why: "IDF = log(N/N) = log 1 = 0. Ubiquitous words get zero weight — exactly the point." },
  },
  "ml-reinforcement-learning-overview": {
    id: "ml-reinforcement-learning-overview",
    aliases: ["ai-agent-environment", "ai-state-action-reward", "ai-policy", "ai-value-function-q-function", "ai-mdp-markov-decision-process", "ai-bellman-equation", "ai-exploration-vs-exploitation", "ai-epsilon-greedy", "ai-q-learning"],
    tagline: "No labels, only rewards: an agent blunders around a gridworld, and Q-learning turns its bruises into a policy.",
    intuition: [
      "Reinforcement Learning is learning by trial and error. An agent in a state s takes an action a, the environment returns a reward r and a next state s′. The goal is not one good action but a policy π (state → action) maximizing total discounted future reward. This formal setup is an MDP (Markov Decision Process): the future depends only on the current state, not the path taken.",
      "Q-learning learns Q(s,a): the expected total future reward of taking action a in state s and behaving optimally afterwards. After each step it applies the Bellman update: Q(s,a) ← Q(s,a) + α[r + γ·max_a′ Q(s′,a′) − Q(s,a)]. The bracket is the surprise (TD error): reality plus best-next-value, minus what you expected.",
      "Exploration vs exploitation is the eternal tension: always pick the best-known action (greedy) and you may never discover a better path; always explore randomly and you never cash in. ε-greedy splits the difference: with probability ε act randomly, else greedily — and ε usually decays as knowledge grows. Run episodes in the gridworld and watch the Q-heatmap paint the route to the goal.",
    ],
    dryRun: [
      "Gridworld: agent at (0,0), goal +10 at (2,2), step cost −1, wall in the middle. All Q start 0, α=0.5, γ=0.9, ε=0.2.",
      "Episode 1, mostly wandering: reaches goal after 12 steps. Final step: r=+10, s′ terminal (max Q=0). Q(prev, right) ← 0 + 0.5[10 + 0 − 0] = 5.",
      "Earlier states barely update — their s′ Q-values are still ~0, so TD error ≈ −1 (step cost). Value propagates backward one step per visit.",
      "By episode 30, Q-values form a gradient: cells near goal ≈ 8–9, start ≈ 4. Greedy actions now march straight to the goal in 4 steps.",
      "Bellman optimality: Q*(s,a) = E[r + γ·max_a′ Q*(s′,a′)] — the true values are the fixed point the updates converge to (with enough exploration and decaying α).",
    ],
    math: [
      "MDP: states S, actions A, transition P(s′|s,a), reward R, discount γ ∈ [0,1)",
      "return G = r₀ + γr₁ + γ²r₂ + …;  policy π(a|s);  V^π(s) = E[G | s]",
      "Bellman: Q*(s,a) = E[r + γ·max_a′ Q*(s′,a′)]",
      "Q-learning: Q(s,a) += α[r + γ·max_a′ Q(s′,a′) − Q(s,a)];  ε-greedy action selection",
    ],
    code: `import numpy as np

Q = np.zeros((n_states, n_actions))
alpha, gamma, eps = 0.5, 0.9, 0.2
for episode in range(500):
    s, done = env.reset(), False
    while not done:
        a = env.action_space.sample() if np.random.rand() < eps else Q[s].argmax()
        s2, r, done, _ = env.step(a)
        td = r + gamma * Q[s2].max() * (not done) - Q[s, a]
        Q[s, a] += alpha * td          # Bellman / TD update
        s = s2
    eps = max(0.01, eps * 0.995)       # explore less as Q sharpens`,
    example: "Game AI (Atari DQN, AlphaGo's self-play), robotics grasping, recommendation as sequential decisions, and RLHF — where the 'environment' is human preference and the policy is the LLM. Q-learning is the tabular ancestor of all of them.",
    mistakes: [
      "Pure greedy from the start (ε=0): the agent locks onto the first mediocre path and never learns better ones exist.",
      "Reward hacking / misspecified rewards: the agent optimizes exactly what you wrote, not what you meant — a boat-racing agent looping for points instead of finishing.",
      "Ignoring γ: γ=0 makes the agent myopic (only immediate reward); γ near 1 values distant rewards but slows credit assignment.",
    ],
    interview: [
      { q: "Q-learning vs SARSA?", a: "Q-learning is off-policy: it updates toward max_a′ Q(s′,a′) — the greedy future — regardless of the action actually taken next. SARSA is on-policy: it uses Q(s′, a_actual), so it accounts for its own exploration risk (e.g. cliff-walking)." },
      { q: "What is the credit assignment problem?", a: "A reward arrives many steps after the actions that caused it; which actions deserve credit? TD learning + discounting propagate value backward step by step, so earlier actions gradually inherit the outcome's value." },
    ],
    quiz: { q: "In the Q-learning update, γ·max_a′ Q(s′,a′) represents…", options: ["Immediate reward", "Discounted value of the best next action", "Exploration bonus", "Learning rate"], answer: 1, why: "It bootstraps: current estimate is corrected toward reward plus discounted best achievable future value." },
  },
};

Object.assign(CONTENT7, {
  "ai-mixture-of-experts-moe-router": {
    id: "ai-mixture-of-experts-moe-router",
    aliases: [],
    tagline: "A trillion-parameter model that only wakes a few experts per token: capacity of a giant, compute of a small model.",
    intuition: [
      "In a dense transformer every token passes through the same FFN. A Mixture of Experts (MoE) layer replaces that FFN with many expert FFNs (say 64 or 256) plus a small router (gating network). For each token the router scores all experts and sends the token to only the top-k (often k=1 or 2). The token's output is the gate-weighted sum of its chosen experts' outputs.",
      "This decouples parameters from compute: total parameters explode (knowledge capacity) while active parameters per token stay modest (speed/cost). Mixtral 8×7B has ~47B total parameters but ~13B active per token; DeepSeek-V3 has 671B total, 37B active. Experts tend to specialize — code tokens route to some experts, French to others — without anyone assigning topics.",
      "The catch is load balancing: if the router sends everything to 2 favorite experts, the rest never train and those 2 become a bottleneck. An auxiliary balance loss penalizes uneven routing, and capacity limits cap tokens per expert per batch (overflow tokens may be dropped or rerouted). Route tokens below and watch expert loads — then toggle balancing off and see collapse.",
    ],
    dryRun: [
      "Token 'def' (code) enters an MoE layer with 8 experts, top-k=2. Router logits: E3=2.1, E5=1.4, others < 0.",
      "Softmax over top-2 gates: weights ≈ 0.67 for E3, 0.33 for E5. Output = 0.67·E3(x) + 0.33·E5(x). Six experts never see this token.",
      "Token 'bonjour' routes to E1/E7 instead. Same layer, different sub-network per token — conditional computation.",
      "Batch of 1024 tokens, 8 experts, capacity factor 1.25: each expert accepts at most 160 tokens. If E3 is chosen by 300, 140 overflow — dropped (residual passthrough) unless balancing loss prevents it.",
      "Active params: attention + 2 of 8 experts ≈ dense-13B compute; total stored params ≈ 47B. Memory pays for all experts; FLOPs pay only for chosen ones.",
    ],
    math: [
      "router: g = softmax(W_r · x);  pick top-k experts, renormalize gates",
      "output y = Σ_{i ∈ top-k} g_i · Expert_i(x)",
      "balance loss ≈ N · Σ_i (fraction routed to i)·(mean gate prob of i)",
      "active params ≈ shared layers + (k/N)·expert params;  total = all experts",
    ],
    code: `import torch, torch.nn.functional as F

class MoELayer(torch.nn.Module):
    def __init__(self, d_model, n_experts=8, top_k=2):
        super().__init__()
        self.router = torch.nn.Linear(d_model, n_experts)
        self.experts = torch.nn.ModuleList(
            [FeedForward(d_model) for _ in range(n_experts)])
        self.top_k = top_k

    def forward(self, x):                      # x: (tokens, d_model)
        gates = F.softmax(self.router(x), dim=-1)
        topv, topi = gates.topk(self.top_k, dim=-1)
        topv = topv / topv.sum(dim=-1, keepdim=True)   # renormalize
        y = torch.zeros_like(x)
        for k in range(self.top_k):
            for e, expert in enumerate(self.experts):
                mask = topi[:, k] == e
                if mask.any():
                    y[mask] += topv[mask, k:k+1] * expert(x[mask])
        return y   # + balance loss during training to avoid collapse`,
    example: "GPT-4 is widely reported to be MoE; Mixtral, DeepSeek-V2/V3, Qwen-MoE and Switch Transformer made it open and standard. MoE is why frontier models can hold vastly more knowledge per inference dollar — at the cost of serving complexity (all experts must live in memory, distributed across GPUs).",
    mistakes: [
      "Quoting total parameters as if they were active: a 47B MoE with 13B active reasons roughly like a strong ~13B-class dense model with more memorized knowledge, not like a dense 47B.",
      "Forgetting memory: inactive experts still occupy VRAM. MoE saves FLOPs, not storage — quantization/offloading still needed on small hardware.",
      "Ignoring router collapse in training: without balance loss/capacity, a few experts win early, get all the gradient, and the rest stay random.",
    ],
    interview: [
      { q: "Why does MoE help? What does it not help?", a: "It scales parameter count (capacity/knowledge) without proportional FLOPs per token — better quality per compute. It doesn't reduce memory, and it complicates serving (expert parallelism, all-to-all communication, uneven loads)." },
      { q: "Top-1 vs top-2 routing?", a: "Top-1 (Switch) is cheapest and simplest but risks dropping/imbalancing; top-2 (Mixtral, GShard) gives each token a second expert, smoother training and better quality at ~2× expert compute. Fine-grained experts (many small, top-6/8) is the newer trend (DeepSeek)." },
    ],
    quiz: { q: "Mixtral 8×7B: ~47B total, ~13B active per token. The gap exists because…", options: ["Weights are compressed", "Each token uses only top-2 of 8 experts per MoE layer", "Half the model is the tokenizer", "It runs on CPU"], answer: 1, why: "Conditional computation: all experts are stored, but only the routed few compute for any given token." },
  },
  "ai-speculative-decoding": {
    id: "ai-speculative-decoding",
    aliases: [],
    tagline: "A small fast model guesses the next tokens; the big model verifies them all in one parallel pass — same output distribution, 2–3× faster.",
    intuition: [
      "Autoregressive decoding is memory-bandwidth bound: generating one token requires loading all the big model's weights, while the math itself is tiny. The GPU sits mostly idle waiting on memory. Speculative decoding exploits the fact that verifying K guessed tokens costs barely more than generating 1 — a forward pass over K positions is parallel.",
      "A small draft model (or the same model's extra heads, Medusa/EAGLE-style) proposes K tokens quickly. The target model scores all K positions in one pass. Each draft token is accepted with probability min(1, p_target/p_draft); on the first rejection, a corrected token is sampled from the adjusted distribution and the rest discarded. The mathematics guarantees the final output distribution is exactly the target model's — speculation changes speed, never quality.",
      "Speedup depends on acceptance rate: predictable text (code boilerplate, formatting) accepts 80–90% of drafts; creative text accepts less. Step through rounds below: watch accepted tokens stream in chunks and the speedup counter climb versus one-token-at-a-time baseline.",
    ],
    dryRun: [
      "Prompt: 'The capital of France is'. Draft model proposes 4 tokens: ' Paris', ',', ' known', ' for'.",
      "Target model verifies all 4 positions in ONE forward pass, producing its own probabilities at each.",
      "' Paris': p_target=0.93, p_draft=0.90 → accept prob min(1, 0.93/0.90)=1 → accepted. ',': accepted similarly.",
      "' known': p_target=0.30, p_draft=0.60 → accept with prob 0.5. Coin flip fails → reject; resample from norm(max(0, p_target − p_draft)) → ' which'. ' for' is discarded.",
      "Round result: 3 tokens (' Paris', ',', ' which') from 1 target pass + cheap draft — vs 3 target passes baseline. Repeat; average acceptance ~70% over 4-token drafts ≈ 2.5× speedup.",
    ],
    math: [
      "accept draft token x with prob min(1, p_target(x) / p_draft(x))",
      "on reject: sample from norm(max(0, p_target − p_draft)) — keeps distribution exact",
      "expected tokens/round ≈ (1 − α^(K+1)) / (1 − α),  α = acceptance rate, K = draft length",
      "lossless: output distribution ≡ target model alone (rejection sampling proof)",
    ],
    code: `# Speculative decoding sketch (vLLM / HF support this natively)
while not done:
    draft_tokens = draft_model.generate(prefix, max_new_tokens=4)  # cheap
    target_probs = target_model(prefix + draft_tokens).probs       # ONE pass
    for i, tok in enumerate(draft_tokens):
        p_t, p_d = target_probs[i][tok], draft_probs[i][tok]
        if random() < min(1.0, p_t / p_d):
            prefix.append(tok)                  # accepted
        else:
            prefix.append(sample(norm(relu(target_probs[i] - draft_probs[i]))))
            break                               # discard the rest
    else:
        prefix.append(sample(target_probs[-1])) # bonus token: all accepted`,
    example: "Production LLM serving (vLLM, TensorRT-LLM, llama.cpp) uses speculative decoding for latency-sensitive chat and code completion. Draft sources vary: a small sibling model, Medusa heads, EAGLE feature-level drafting, or even n-gram lookup from the prompt for code editing.",
    mistakes: [
      "Thinking output quality drops: with correct rejection sampling it is mathematically identical to target-only sampling. Greedy mode: output is exactly the target's greedy output.",
      "Drafting too many tokens: beyond ~4–8, later drafts are usually discarded and verification cost grows. Tune K to acceptance rate.",
      "Using a draft model with a different tokenizer — token spaces must match for the probability ratio to make sense.",
    ],
    interview: [
      { q: "Why is verification cheaper than generation?", a: "Decode is memory-bandwidth bound: one token still loads all weights. Scoring K drafted positions in parallel reuses that weight load across K positions — near-free extra compute until batch/sequence sizes saturate the GPU." },
      { q: "When does speculative decoding not help?", a: "Large-batch throughput serving (GPU already compute-saturated), low acceptance (high-temperature creative text, weak draft), or when draft cost rivals target savings. It is primarily a latency optimization." },
    ],
    quiz: { q: "Speculative decoding with correct rejection sampling changes the output distribution…", options: ["Slightly toward the draft model", "Not at all — it is provably identical to the target model", "Toward greedy tokens", "Only at temperature 0"], answer: 1, why: "The accept/resample rule is rejection sampling: final tokens follow p_target exactly. Only speed changes." },
  },
  "ai-grouped-query-attention-gqa-mqa": {
    id: "ai-grouped-query-attention-gqa-mqa",
    aliases: ["ai-long-context"],
    tagline: "Queries are cheap, KV cache is the memory hog: GQA/MQA share Keys and Values across query heads to shrink it 4–8×.",
    intuition: [
      "Multi-head attention gives every head its own Q, K, V. But during decoding, only K and V of past tokens are cached — and that KV cache grows with context length × layers × heads. For long contexts it dwarfs the model weights and caps batch size. The insight: query heads don't each need private K/V.",
      "Multi-Query Attention (MQA) shares ONE K/V head across all query heads — cache shrinks by the head count (e.g. 32×) with a small quality cost. Grouped-Query Attention (GQA) is the compromise: query heads form groups (e.g. 32 Q heads, 8 KV heads, groups of 4 share K/V) — most of MQA's memory saving, near-MHA quality. Llama-2/3, Mistral and most modern LLMs use GQA.",
      "Long context compounds everything: attention compute grows quadratically, KV cache linearly with length. RoPE position embeddings extrapolate poorly beyond training length, so techniques like position interpolation / NTK scaling / YaRN stretch RoPE frequencies to serve 128k–1M tokens. Toggle MHA/GQA/MQA below and watch KV memory; slide context length and see why cache dominates.",
    ],
    dryRun: [
      "Model: 32 layers, 32 Q heads, head_dim 128, FP16 cache (2 bytes), context 8192.",
      "MHA KV cache per token: 2 (K+V) × 32 layers × 32 heads × 128 × 2B = 1,048,576 B ≈ 1 MB/token. 8192 tokens ≈ 8 GB — for one sequence!",
      "GQA with 8 KV heads: 0.25 MB/token → 2 GB at 8k. MQA with 1 KV head: 32 KB/token → 256 MB. Same Q heads, same attention math per query.",
      "Context 128k with GQA: 128k × 0.25 MB = 32 GB of cache. That is why long-context serving is a memory engineering problem (paged attention, KV quantization, sliding-window layers).",
      "Quality: GQA-8 ≈ MHA in benchmarks; MQA loses a little. Hence GQA is the industry default.",
    ],
    math: [
      "KV cache bytes = 2 · layers · kv_heads · head_dim · seq_len · bytes/elem",
      "MHA: kv_heads = q_heads;  GQA: kv_heads = q_heads / group_size;  MQA: kv_heads = 1",
      "attention FLOPs ∝ seq_len² · d (prefill); decode reads whole cache per token",
      "RoPE scaling (NTK/YaRN): stretch rotation frequencies to extrapolate positions",
    ],
    code: `from transformers import AutoConfig

cfg = AutoConfig.from_pretrained("meta-llama/Meta-Llama-3-8B")
print(cfg.num_attention_heads)    # 32 query heads
print(cfg.num_key_value_heads)    # 8  -> GQA, groups of 4 share K/V

def kv_cache_gb(layers, kv_heads, head_dim, seq, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * seq * bytes_per / 1e9

print(kv_cache_gb(32, 32, 128, 8192))   # MHA: ~8.6 GB
print(kv_cache_gb(32, 8, 128, 8192))    # GQA: ~2.1 GB
print(kv_cache_gb(32, 1, 128, 8192))    # MQA: ~0.27 GB`,
    example: "Every long-context product (128k+ document chat, codebase assistants) runs on GQA + paged KV cache (vLLM PagedAttention) + often KV quantization. Without head sharing, a single 128k request's cache would exceed the model itself several times over.",
    mistakes: [
      "Confusing Q heads with KV heads when reading model configs — num_attention_heads vs num_key_value_heads; their ratio is the GQA group size.",
      "Assuming longer context = proportionally better use: models show 'lost in the middle' degradation; retrieval quality, not window size, often limits real performance.",
      "Extrapolating RoPE naively past training length: attention scores distort and output degrades sharply without scaling methods (PI/NTK/YaRN) or long-context fine-tuning.",
    ],
    interview: [
      { q: "Why share K/V but not Q?", a: "Only K/V are cached for all past tokens, so they dominate decode memory bandwidth. Q exists just for the current token — sharing it would save nothing and lose head diversity where it matters." },
      { q: "GQA vs MQA vs MHA tradeoff?", a: "MHA: best quality, biggest cache. MQA: smallest cache/fastest decode, slight quality drop, possible training instability. GQA: configurable middle — near-MHA quality with 4–8× smaller cache; the modern default." },
    ],
    quiz: { q: "32 Q heads, 8 KV heads is…", options: ["MHA", "MQA", "GQA with group size 4", "Cross-attention"], answer: 2, why: "Groups of 32/8 = 4 query heads share each K/V head — grouped-query attention." },
  },
  "ai-structured-output-json-mode": {
    id: "ai-structured-output-json-mode",
    aliases: ["ai-function-calling-tool-calling"],
    tagline: "Stop parsing prose with regex: constrain the model's tokens so its output is guaranteed-valid JSON — or a function call your code executes.",
    intuition: [
      "Applications need machine-readable output: {\"city\": \"Pune\", \"temp_c\": 31}, not a paragraph. Prompting 'reply in JSON' usually works — until it doesn't (markdown fences, trailing commas, missing fields). Structured outputs make it a guarantee: you supply a JSON Schema, and decoding is constrained so only tokens that keep the output schema-valid can be sampled.",
      "Under the hood, the schema compiles to a grammar/automaton; at each step, tokens that would break validity (a string where a number belongs, an unclosed brace at the end, an enum value outside the allowed set) get their logits masked to −∞. The model still chooses content — values, wording — but the shape is enforced by construction. Function/tool calling is the same idea: the schema describes a function's arguments, the model emits {name, arguments}, your code validates and executes it, and the result goes back as a tool message.",
      "Build a schema below with toggles and watch constrained generation fill it; then flip to unconstrained mode and see the classic failures — invalid JSON your parser would crash on.",
    ],
    dryRun: [
      "Schema: {city: string, temp_c: number, condition: enum[sunny, rainy, cloudy]}. Prompt: 'Weather in Pune: 31 degrees, sunny.'",
      "Constrained decode: '{' forced → '\"city\"' forced (key from schema) → model freely generates '\"Pune\"' → ', \"temp_c\":' forced → number tokens only: '31' → ', \"condition\":' → enum tokens only: '\"sunny\"' → '}' forced. Valid by construction.",
      "Unconstrained attempt might emit: 'Sure! Here is the weather: {city: Pune, temp: 31C} hope that helps' — unquoted keys, wrong field name, prose around it. json.loads crashes.",
      "Function calling version: tools=[get_weather(city: string)]. Model emits {name: 'get_weather', arguments: {city: 'Pune'}} — your code calls the real API and returns {temp_c: 31} as a tool message; model then answers the user.",
      "Validation still matters: schema-valid ≠ true. temp_c could be 999 — range checks and business rules remain your code's job.",
    ],
    math: [
      "constrained decoding: allowed tokens = grammar state; others' logits → −∞",
      "JSON Schema: types, required fields, enums, nested objects/arrays",
      "function calling: model proposes {name, arguments}; app validates + executes",
      "guarantee: syntactic validity 100%; semantic correctness still needs checks",
    ],
    code: `from pydantic import BaseModel
from enum import Enum

class Condition(str, Enum):
    sunny = "sunny"; rainy = "rainy"; cloudy = "cloudy"

class Weather(BaseModel):
    city: str
    temp_c: float
    condition: Condition

resp = client.chat.completions.parse(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Weather in Pune: 31C and sunny"}],
    response_format=Weather,          # schema-constrained decoding
)
w = resp.choices[0].message.parsed    # Weather(city='Pune', temp_c=31.0, ...)
assert isinstance(w.temp_c, float)    # guaranteed by construction`,
    example: "Data extraction from invoices/emails, agent tool use, UI generation, database query building — anywhere LLM output feeds code. Structured outputs turned 'prompt and pray + regex + retry' pipelines into typed function calls.",
    mistakes: [
      "Trusting schema-valid output as correct: constraints enforce shape, not truth. Validate ranges, cross-check facts, handle refusals/empty results.",
      "Overly deep/huge schemas: constrained decoding slows and model accuracy drops with deeply nested optional fields. Keep schemas flat and minimal; split extractions.",
      "Executing function calls without validation: the model proposes, your code disposes — check permissions, argument sanity, and confirm destructive actions with the user.",
    ],
    interview: [
      { q: "How does constrained decoding guarantee valid JSON?", a: "The schema becomes a finite-state grammar; at each step the decoder computes which tokens can legally continue a valid document and masks all other logits to −∞ before sampling. Invalid continuations have zero probability." },
      { q: "JSON mode vs structured outputs vs function calling?", a: "JSON mode: valid JSON syntax, shape unspecified. Structured outputs: output must match your JSON Schema exactly. Function calling: schema describes tool arguments; model emits a call your code executes, enabling agents. Same constraint machinery, different contracts." },
    ],
    quiz: { q: "Schema-constrained decoding guarantees…", options: ["Factually correct values", "Output matching the schema's shape/types", "Faster generation", "No hallucinations"], answer: 1, why: "Grammar masking enforces syntax and types. Values can still be wrong — validation remains essential." },
  },
  "ai-object-detection-yolo-overview": {
    id: "ai-object-detection-yolo-overview",
    aliases: ["ai-image-segmentation-overview"],
    tagline: "Classification says 'a dog'; detection says 'a dog, here, in this box' — YOLO does it in one forward pass, then NMS cleans up duplicate boxes.",
    intuition: [
      "Object detection = classification + localization: find every object, label it, and draw a bounding box. Two-stage detectors (Faster R-CNN) first propose regions, then classify each — accurate, slower. YOLO (You Only Look Once) reframes it as one regression: divide the image into a grid; each cell predicts boxes (center, width, height), an objectness score, and class probabilities in a single forward pass — fast enough for real-time video.",
      "Raw predictions are messy: many overlapping boxes for the same object. Non-Maximum Suppression (NMS) cleans up: keep the highest-confidence box, delete every other box overlapping it too much (IoU > threshold, typically 0.45–0.5), repeat. IoU (Intersection over Union) measures box overlap: intersection area ÷ union area, 1 = identical, 0 = disjoint.",
      "Segmentation goes pixel-level: semantic segmentation labels every pixel by class (road/car/sky); instance segmentation separates individual objects with masks (Mask R-CNN, SAM). Run NMS below with the IoU slider and watch duplicates vanish; toggle masks to see boxes vs pixel outlines.",
    ],
    dryRun: [
      "Image with one dog. YOLO grid cells near the dog fire 5 boxes: confidences 0.92, 0.88, 0.71, 0.64, 0.40 — all roughly the same region.",
      "NMS: keep 0.92 box. IoU(0.92, 0.88)=0.81 > 0.5 → delete 0.88. IoU with 0.71 box = 0.62 → delete. 0.64 box IoU 0.55 → delete.",
      "0.40 box is actually a cat in the corner: IoU with dog box = 0.02 → kept. Final: 2 boxes, one per object.",
      "IoU arithmetic: boxes overlap region 60×80=4800 px; union = 10000+9000−4800=14200; IoU=4800/14200≈0.34.",
      "Evaluation: a detection counts correct if class matches and IoU with ground truth ≥ 0.5 (mAP@0.5); stricter mAP@0.5:0.95 averages over thresholds.",
    ],
    math: [
      "box = (x_center, y_center, w, h, objectness, class probs)",
      "IoU = area(A ∩ B) / area(A ∪ B) ∈ [0, 1]",
      "NMS: sort by confidence ↓; keep box, suppress others with IoU > τ (τ≈0.45–0.5)",
      "mAP: mean average precision over classes (and IoU thresholds)",
    ],
    code: `from ultralytics import YOLO

model = YOLO("yolo11n.pt")            # nano model, real-time on CPU/GPU
results = model("street.jpg", conf=0.25, iou=0.45)  # NMS IoU threshold
for box in results[0].boxes:
    cls = model.names[int(box.cls)]
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(f"{cls}: {float(box.conf):.2f} at ({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})")

# Instance segmentation: masks instead of just boxes
seg = YOLO("yolo11n-seg.pt")("street.jpg")`,
    example: "Self-driving perception, retail shelf analytics, security cameras, medical imaging (lesion localization), sports tracking. YOLO-family models run at 30–100+ FPS, which is why 'detection' in production usually means a YOLO variant + NMS.",
    mistakes: [
      "IoU threshold too high in NMS: duplicates survive (same car counted 3×). Too low: nearby distinct objects (crowd, parked cars) get suppressed as 'duplicates'.",
      "Confidence threshold confusion: conf filters weak boxes before NMS; lowering it boosts recall but floods NMS and false positives. Tune both on validation data.",
      "Small-object blindness: tiny objects vanish in downsampled feature maps. Higher input resolution / feature pyramids (FPN) / tiling are the standard fixes.",
    ],
    interview: [
      { q: "One-stage (YOLO) vs two-stage (Faster R-CNN) detectors?", a: "Two-stage: region proposals then per-region classification — historically more accurate, slower. One-stage: dense predictions in one pass — much faster, now comparable accuracy with modern designs (YOLOv8+, RT-DETR). Latency requirements usually decide." },
      { q: "What does NMS do and what breaks without it?", a: "It deduplicates overlapping predictions per class using IoU suppression. Without it, one object yields many boxes — counts, tracking and downstream logic all break." },
    ],
    quiz: { q: "Two boxes overlap with IoU 0.8. NMS with threshold 0.5 will…", options: ["Keep both", "Keep the higher-confidence one, suppress the other", "Merge them into one averaged box", "Delete both"], answer: 1, why: "IoU 0.8 > 0.5 means same object: keep max confidence, suppress the duplicate." },
  },
} satisfies Record<string, ConceptContent>);
