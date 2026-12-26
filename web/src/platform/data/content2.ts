// Batch 2 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT2: Record<string, ConceptContent> = {
  "ml-train-test-split": {
    id: "ml-train-test-split",
    aliases: ["ml-cross-validation-k-fold", "ml-validation-set", "ml-stratified-k-fold"],
    tagline: "Never grade a model on questions it has already seen — hold data back, then rotate the held-back part.",
    intuition: [
      "If you test a model on its training data, it can score perfectly by memorizing — like grading a student with the exact exam they practiced. Train-test split holds back a test set the model never sees during training, so the score estimates performance on new data.",
      "But a single split is luck-dependent: an easy test set flatters, a hard one punishes. K-Fold cross-validation rotates: split data into K folds, train K times each holding out a different fold, and average the scores. Every point gets tested exactly once, by a model that never trained on it.",
      "Drag the split ratio and play the fold rotation below. Notice in K-fold, the test fold (pink) moves while the rest trains — 5 models, 5 honest scores, one average.",
    ],
    dryRun: [
      "Dataset: 100 rows. 80/20 split → train on 80, test on 20. Model scores 92% on train, 84% on test. The 8-point gap hints at overfitting; 84% is the honest estimate.",
      "5-Fold CV: folds of 20. Round 1 tests fold 1 (train 2–5): 83%. Round 2 tests fold 2: 86%. Rounds 3–5: 82%, 85%, 84%.",
      "CV score = mean = 84% ± ~1.4%. The spread matters: a model averaging 84% with ±6% is riskier than one at 84% ±1%.",
      "Stratified K-Fold keeps class proportions equal in every fold — essential when only 5% of rows are positive.",
    ],
    math: ["Test score estimates generalization error on unseen data", "K-Fold CV = (1/K) Σ score_k,  each fold tested once", "Common: 80/20 split · K = 5 or 10 · stratify for classification"],
    code: `from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
model = RandomForestClassifier().fit(X_train, y_train)
print(model.score(X_test, y_test))          # one honest score

scores = cross_val_score(RandomForestClassifier(), X, y, cv=5)
print(scores.mean(), scores.std())          # stabler estimate`,
    example: "A churn model scoring 99% on training data but 71% on the test set has memorized customers, not learned churn. The split is what exposes it before deployment does.",
    mistakes: [
      "Tuning hyperparameters on the test set — it silently becomes training data. Use a validation set or CV for tuning; touch test once at the end.",
      "Data leakage: scaling/imputing using statistics from the full dataset before splitting. Fit preprocessors on train only (use a Pipeline).",
      "Random split on time-series data — future leaks into training. Split by time instead.",
    ],
    interview: [
      { q: "Why cross-validation instead of one split?", a: "Lower-variance estimate: every point is tested once, and the score doesn't hinge on one lucky/unlucky split. Cost: K× training time." },
      { q: "Train/validation/test — why three sets?", a: "Train fits parameters, validation chooses hyperparameters/model, test gives the final unbiased estimate. Reusing test for choices inflates the reported score." },
    ],
    quiz: { q: "In 5-Fold CV with 100 rows, how many rows does each model train on?", options: ["20", "50", "80", "100"], answer: 2, why: "One fold (20 rows) is held out for testing; the other four folds (80 rows) train." },
  },
  "ml-feature-scaling": {
    id: "ml-feature-scaling",
    aliases: ["ml-standardization-z-score-scaling", "ml-normalization-min-max-scaling", "ml-robust-scaling"],
    tagline: "When one feature is measured in rupees and another in years, distance-based models hear only the loud one.",
    intuition: [
      "Features live on wildly different scales: salary (0–200000), age (0–90), rooms (1–10). Models that use distances (KNN, SVM, K-Means) or gradient descent get dominated by the largest-scale feature — salary differences of thousands drown age differences of years, regardless of importance.",
      "Standardization rescales each feature to mean 0, standard deviation 1. Min-Max normalization squeezes it into [0, 1]. Both preserve the shape of the data; they just change the units so every feature speaks at comparable volume.",
      "Toggle the methods below and watch the same points rescale. In raw space the cloud is a wide flat pancake; scaled, its true structure appears.",
    ],
    dryRun: [
      "Feature: salary values [30000, 50000, 70000]. Mean = 50000, std ≈ 16330.",
      "Standardize 70000: z = (70000 − 50000)/16330 ≈ 1.22. The three values become −1.22, 0, +1.22.",
      "Min-Max: (x − 30000)/(70000 − 30000) → 0, 0.5, 1.0.",
      "Now age [25, 35, 45] standardizes to the same −1.22, 0, +1.22 pattern — both features now contribute comparably to distance.",
    ],
    math: ["Standardization: z = (x − μ) / σ  → mean 0, std 1", "Min-Max: x' = (x − min) / (max − min)  → range [0, 1]", "Fit μ, σ, min, max on TRAIN data only, apply to test"],
    code: `from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

pipe = Pipeline([("scale", StandardScaler()), ("svc", SVC())])
pipe.fit(X_train, y_train)   # scaler learns train stats only
print(pipe.score(X_test, y_test))`,
    example: "KNN house-price model with area (500–5000 sq ft) and bedrooms (1–6): unscaled, 'nearest neighbor' means 'similar area' and bedrooms barely matter. Scaled, both count.",
    mistakes: [
      "Scaling tree-based models unnecessarily — Random Forest/XGBoost split on thresholds, scale-invariant. Harmless but pointless.",
      "Fitting the scaler on the whole dataset before splitting (leakage of test statistics).",
      "Min-Max with heavy outliers: one extreme value squashes everything else into a tiny range — prefer Standardization or RobustScaler.",
    ],
    interview: [
      { q: "Which models need scaling and which don't?", a: "Need: KNN, SVM, K-Means, logistic/linear regression with regularization, neural nets, PCA. Don't: decision trees and ensembles of them." },
      { q: "Standardization vs normalization — when each?", a: "Standardization for roughly Gaussian data and most ML; Min-Max when you need a bounded range (images to [0,1], some neural nets) and outliers are controlled." },
    ],
    quiz: { q: "After standardization, a feature has…", options: ["Range exactly [0,1]", "Mean 0 and standard deviation 1", "Only integer values", "Mean 1 and std 0"], answer: 1, why: "z = (x−μ)/σ centers at 0 and rescales spread to σ=1. [0,1] range is Min-Max." },
  },
  "ml-one-hot-encoding": {
    id: "ml-one-hot-encoding",
    aliases: ["ml-label-encoding", "ml-ordinal-encoding"],
    tagline: "Turn 'red / green / blue' into columns of 0s and 1s — without pretending blue is 'more than' red.",
    intuition: [
      "Models eat numbers, but categories like city or color aren't numbers. Label encoding assigns red=0, green=1, blue=2 — and quietly invents an order and distances (blue is 'twice' green) that don't exist. Linear models and distance models believe it.",
      "One-hot encoding gives each category its own column: exactly one column is 1 (hot), the rest 0. No order, no fake distance — red and blue are equally different from green.",
      "Step through the table below: each row's category lights up its column. That 0/1 matrix is what the model actually trains on.",
    ],
    dryRun: [
      "Column 'city': [Delhi, Mumbai, Delhi, Chennai]. Unique categories: Chennai, Delhi, Mumbai → 3 new columns.",
      "Delhi → [0, 1, 0]. Mumbai → [0, 0, 1]. Chennai → [1, 0, 0].",
      "A linear model learns a separate weight per city column — e.g. +₹4000 for Mumbai, −₹1500 for Chennai. Interpretable!",
      "With 1000 unique pin codes you'd get 1000 sparse columns — that's when target/frequency encoding or embeddings win.",
    ],
    math: ["k categories → k binary columns (or k−1 to avoid collinearity)", "Each row: exactly one 1, rest 0", "Distance between any two distinct categories = √2 (equal)"],
    code: `import pandas as pd
from sklearn.preprocessing import OneHotEncoder

df = pd.DataFrame({"city": ["Delhi", "Mumbai", "Delhi", "Chennai"]})
print(pd.get_dummies(df, columns=["city"]))

enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
print(enc.fit_transform(df[["city"]]))   # production-safe version`,
    example: "Predicting salary with 'department' (Engineering, Sales, HR): one-hot lets the model learn each department's own salary offset instead of assuming Sales sits 'between' Engineering and HR.",
    mistakes: [
      "Label-encoding nominal categories for linear/distance models — invents order. (Trees tolerate it better.)",
      "One-hot encoding high-cardinality columns (user IDs, pin codes) → thousands of sparse columns, slow and overfit-prone.",
      "New category at prediction time crashing the pipeline — use handle_unknown='ignore'.",
    ],
    interview: [
      { q: "One-hot vs label encoding?", a: "One-hot: no false order, more columns, right for nominal data. Label: single column with implied order — correct only for truly ordinal data (low < medium < high) or tree models." },
      { q: "What is the dummy variable trap?", a: "k one-hot columns sum to 1, perfectly collinear with the intercept — drop one column (drop_first) for unregularized linear models." },
    ],
    quiz: { q: "A 'color' column has 5 unique values. One-hot encoding creates how many columns?", options: ["1", "2", "5", "25"], answer: 2, why: "One binary column per category: 5 categories → 5 columns (4 if you drop one for collinearity)." },
  },
  "ml-bias-variance-tradeoff": {
    id: "ml-bias-variance-tradeoff",
    aliases: ["ml-overfitting", "ml-underfitting"],
    tagline: "Too simple misses the pattern; too flexible memorizes the noise. The sweet spot is in between.",
    intuition: [
      "Bias is error from wrong assumptions — a straight line trying to fit a curve underfits: high error everywhere, train and test alike. Variance is error from over-sensitivity — a wiggly curve through every training point overfits: near-zero train error, terrible test error because it learned the noise.",
      "Total error = bias² + variance + irreducible noise. As model complexity grows, bias falls but variance rises; test error traces a U-shape with a minimum in the middle. Almost every ML technique — regularization, cross-validation, ensembles, more data — is a way to move along or shrink this tradeoff.",
      "Drag the polynomial degree below: degree 1 underfits, degree 3–4 captures the curve, degree 9 snakes through noise and test error explodes.",
    ],
    dryRun: [
      "True pattern: y = x²-ish curve + noise. Fit polynomials of increasing degree.",
      "Degree 1 (line) on the plotted data: train MSE ≈ 0.48, test MSE ≈ 0.84 — both relatively bad. High bias, underfitting.",
      "Degree 2–3: train MSE ≈ 0.01, test MSE ≈ 0.27 — the curve is captured. The sweet spot (drag the slider and read the live numbers).",
      "Degree 8: train MSE ≈ 0.00, test MSE ≈ 1.19 — it memorized the training noise and misses unseen points. High variance, overfitting. Watch the train–test gap: that is the overfitting signal.",
    ],
    math: ["Error = Bias² + Variance + Irreducible noise", "Complexity ↑ ⇒ Bias ↓, Variance ↑", "Overfit signal: train error ≪ test error"],
    code: `from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

for degree in [1, 3, 9]:
    model = make_pipeline(PolynomialFeatures(degree), Ridge(alpha=0.1))
    model.fit(X_train, y_train)
    print(degree, model.score(X_train, y_train), model.score(X_test, y_test))`,
    example: "A decision tree grown to depth 30 memorizes training customers (100% train accuracy, 68% test). Pruning to depth 6: 88% train, 86% test — slightly 'worse' on train, far better where it counts.",
    mistakes: [
      "Celebrating training accuracy. Only held-out performance counts.",
      "Fighting overfitting by simplifying when the real fix is more data or regularization.",
      "Assuming a bigger model is always better — without more data/regularization, variance eats the gains.",
    ],
    interview: [
      { q: "How do you diagnose bias vs variance problems?", a: "High train + high test error → bias (underfit): bigger model, better features. Low train + high test → variance (overfit): regularize, more data, simpler model, ensembles." },
      { q: "How does bagging (Random Forest) help variance?", a: "Averaging many high-variance, low-bias trees trained on bootstrap samples cancels their individual noise while keeping bias low." },
    ],
    quiz: { q: "Train accuracy 99%, test accuracy 70%. This is…", options: ["Underfitting (high bias)", "Overfitting (high variance)", "Perfect fit", "Data leakage for sure"], answer: 1, why: "The huge train–test gap is the signature of overfitting: the model memorized training specifics that don't generalize." },
  },
  "ml-decision-tree": {
    id: "ml-decision-tree",
    aliases: ["ml-entropy", "ml-information-gain", "ml-gini-impurity", "ml-split-criterion", "ml-root-decision-leaf-nodes"],
    tagline: "Ask the question that purifies the groups most — measured by entropy, information gain, or Gini.",
    intuition: [
      "A decision tree is a flowchart of yes/no questions: 'Is age < 30?' Each split divides data into purer groups, until leaves are mostly one class. The art is choosing which question to ask at each node.",
      "Entropy measures impurity: 0 when a group is pure (all one class), 1 when it's a 50/50 coin flip. Information gain = parent entropy minus the weighted child entropies — the tree picks the split with maximum gain. Gini impurity is a similar, cheaper measure (sklearn's default); in practice they choose nearly identical splits.",
      "Drag the split threshold below and watch entropy/Gini of both sides update live. The best split is where gain peaks — where the two sides are purest.",
    ],
    dryRun: [
      "Node: 10 samples, 6 Yes / 4 No. Entropy = −0.6·log₂0.6 − 0.4·log₂0.4 ≈ 0.97 (nearly max impurity).",
      "Split 'income > 50k': left 4 samples (1Y/3N, entropy 0.81), right 6 samples (5Y/1N, entropy 0.65).",
      "Weighted child entropy = (4/10)(0.81) + (6/10)(0.65) = 0.71. Information gain = 0.97 − 0.71 = 0.26.",
      "Try every feature and threshold; pick the split with the highest gain. Recurse on each child until pure or max_depth.",
    ],
    math: ["Entropy H = −Σ pᵢ·log₂(pᵢ)   (0 = pure, 1 = 50/50)", "Info Gain = H(parent) − Σ (n_child/n)·H(child)", "Gini = 1 − Σ pᵢ²   (0 = pure, 0.5 = 50/50)"],
    code: `from sklearn.tree import DecisionTreeClassifier, export_text

tree = DecisionTreeClassifier(max_depth=3, criterion="entropy")
tree.fit(X_train, y_train)
print(export_text(tree, feature_names=["age", "income", "student"]))
print(tree.score(X_test, y_test))`,
    example: "Loan approval tree: 'Income > 50k? → Credit score > 700? → Approve.' A bank can print the whole model on one page and explain every rejection — interpretability no neural net offers.",
    mistakes: [
      "Growing the tree unlimited: it memorizes (each leaf one sample). Control max_depth / min_samples_leaf, or use a forest.",
      "Expecting smooth boundaries: trees make axis-aligned staircase cuts; diagonal patterns need many splits.",
      "Trusting a single tree's feature importance — unstable under small data changes; forests stabilize it.",
    ],
    interview: [
      { q: "Entropy vs Gini — which to use?", a: "Nearly identical splits in practice. Gini is cheaper (no log) and sklearn's default; entropy gives slightly more balanced trees sometimes. Try both via CV." },
      { q: "Why do trees not need feature scaling?", a: "Splits are threshold comparisons on single features — monotone rescaling doesn't change the ordering or the chosen partitions." },
    ],
    quiz: { q: "A node contains 10 samples, all class 'Yes'. Its entropy is…", options: ["1", "0.5", "0", "10"], answer: 2, why: "Pure node: p=1, H = −1·log₂1 = 0. No impurity, no need to split further." },
  },
};

Object.assign(CONTENT2, {
  "ai-neuron": {
    id: "ai-neuron",
    aliases: ["ai-activation-function", "ai-weights-bias", "ai-relu-leaky-relu", "ai-sigmoid-tanh", "ai-gelu"],
    tagline: "Multiply inputs by weights, add bias, squash through an activation — that tiny unit, stacked by millions, is deep learning.",
    intuition: [
      "A neuron computes a weighted sum z = w₁x₁ + w₂x₂ + … + b, then applies a non-linear activation function. Weights say how much each input matters; bias shifts the threshold. Without the non-linearity, stacking layers would collapse into one linear map — activations are what let networks learn curves, boundaries, and language.",
      "ReLU (max(0, z)) is the workhorse: cheap, and gradients flow undiminished for positive z. Sigmoid squashes to (0,1) — perfect for output probabilities, but saturates and starves gradients in deep stacks. Tanh centers at 0. GELU is ReLU's smooth cousin, standard in transformers.",
      "Move the input/weight/bias sliders and switch activations: watch where your z lands on the curve and what comes out.",
    ],
    dryRun: [
      "Inputs x = [2, −1], weights w = [0.5, 1.5], bias b = 0.3.",
      "z = 2(0.5) + (−1)(1.5) + 0.3 = 1 − 1.5 + 0.3 = −0.2.",
      "ReLU(−0.2) = 0 — neuron silent. Sigmoid(−0.2) ≈ 0.45. Tanh(−0.2) ≈ −0.20.",
      "Training adjusts w and b by gradient descent so the right neurons fire for the right patterns.",
    ],
    math: ["z = Σ wᵢxᵢ + b", "ReLU(z) = max(0, z) · Sigmoid(z) = 1/(1+e^(−z)) · Tanh(z) ∈ (−1,1)", "No activation ⇒ deep net ≡ one linear layer"],
    code: `import torch, torch.nn as nn

layer = nn.Linear(in_features=2, out_features=1)
x = torch.tensor([[2.0, -1.0]])
print(torch.relu(layer(x)))      # ReLU activation
print(torch.sigmoid(layer(x)))   # probability-style output`,
    example: "A spam neuron might learn w = [+3 for 'FREE', +2 for 'winner', −2.5 for 'meeting', −1 for sender-known]. The weighted sum is literally a learned scoring rubric.",
    mistakes: [
      "Sigmoid/tanh in deep hidden layers → vanishing gradients, learning stalls. Default to ReLU/GELU there.",
      "Dead ReLU: a neuron stuck at z<0 forever outputs 0 with 0 gradient. Leaky ReLU / good initialization / lower LR help.",
      "Forgetting the bias — the decision boundary is then forced through the origin.",
    ],
    interview: [
      { q: "Why is non-linearity essential?", a: "Composition of linear maps is linear. Without activations, a 100-layer net can only represent what one linear layer can — no XOR, no curves, no language." },
      { q: "ReLU vs GELU in transformers?", a: "GELU is smooth (probabilistic gating), slightly better in transformers; ReLU is cheaper and fine in CNNs/MLPs. SwiGLU is the modern FFN choice in LLMs." },
    ],
    quiz: { q: "z = −3. What does ReLU output?", options: ["−3", "0", "0.047", "3"], answer: 1, why: "ReLU(z) = max(0, z), so any negative z gives exactly 0." },
  },
  "ai-backpropagation": {
    id: "ai-backpropagation",
    aliases: ["ai-chain-rule-in-backprop", "ai-forward-propagation", "ai-gradient-descent-in-neural-nets"],
    tagline: "Forward: compute the prediction. Backward: blame each weight for its share of the error, via the chain rule.",
    intuition: [
      "Training a neural net needs ∂Loss/∂w for every weight — millions of them. Backpropagation computes them all efficiently in one backward sweep: start from the loss, and propagate gradients layer by layer, each step multiplying by local derivatives (the chain rule).",
      "Forward pass: inputs flow through, each neuron caching its input and output. Loss measures the miss. Backward pass: the error signal flows in reverse; each weight's gradient = (error signal arriving) × (input it saw). Then gradient descent nudges every weight opposite its gradient.",
      "Play the animation: teal is the forward flow of activations, pink is gradients flowing backward. Step through and watch numbers appear on every edge.",
    ],
    dryRun: [
      "Tiny net: x=2, w=0.5 → ŷ = w·x = 1. Target y=3. Loss L = (ŷ−y)² = 4.",
      "∂L/∂ŷ = 2(ŷ−y) = 2(1−3) = −4. (Prediction too low; increasing ŷ reduces loss.)",
      "Chain rule: ∂L/∂w = ∂L/∂ŷ · ∂ŷ/∂w = (−4)(x) = (−4)(2) = −8.",
      "Update with lr=0.1: w ← 0.5 − 0.1(−8) = 1.3. New ŷ = 2.6, loss drops 4 → 0.16. That's one full training step.",
    ],
    math: ["Forward: ŷ = f(…f(xW₁)W₂…),  L = loss(ŷ, y)", "Backward: ∂L/∂W = (∂L/∂output)·(∂output/∂W)  — chain rule, layer by layer", "Update: W ← W − η·∂L/∂W"],
    code: `import torch
x = torch.tensor([2.0]); y = torch.tensor([3.0])
w = torch.tensor([0.5], requires_grad=True)
loss = (w * x - y) ** 2      # forward pass
loss.backward()              # backpropagation
print(w.grad)                # tensor([-8.]) — matches the dry run
with torch.no_grad():
    w -= 0.1 * w.grad        # gradient descent step`,
    example: "GPT-scale training is this exact loop — forward, loss, backward, update — on trillions of tokens, with the chain rule threading gradients through ~100 layers. Autograd frameworks (PyTorch) build the graph automatically.",
    mistakes: [
      "Forgetting zero_grad() in PyTorch — gradients accumulate across batches by default.",
      "Thinking backprop is the optimizer: backprop computes gradients; SGD/Adam decides the step.",
      "Vanishing/exploding gradients in very deep nets — mitigated by ReLU, residual connections, normalization, careful initialization.",
    ],
    interview: [
      { q: "Why is backprop efficient vs numerical gradients?", a: "Numerical gradients need one forward pass per weight (millions). Backprop gets all gradients in roughly one forward + one backward pass by reusing intermediate derivatives." },
      { q: "What must the forward pass cache, and why?", a: "Each layer's inputs/activations, because local derivatives (e.g. ReLU mask, weight inputs) are needed during the backward sweep. This is why training uses far more memory than inference." },
    ],
    quiz: { q: "∂L/∂w = −8 and learning rate = 0.1. The weight update is…", options: ["w decreases by 0.8", "w increases by 0.8", "w unchanged", "w multiplies by 8"], answer: 1, why: "w ← w − η·grad = w − 0.1(−8) = w + 0.8. Negative gradient means increasing w reduces loss." },
  },
  "ai-positional-encoding": {
    id: "ai-positional-encoding",
    aliases: ["ai-sinusoidal-positional-encoding", "ai-rope-rotary-positional-embedding", "ai-learned-positional-encoding", "ai-alibi"],
    tagline: "Attention alone can't tell 'dog bites man' from 'man bites dog' — position must be injected.",
    intuition: [
      "Self-attention is permutation-invariant: shuffle the tokens and each token's output shuffles identically. Word order — the difference between subject and object — is invisible. Positional encoding fixes this by adding (or rotating in) position information.",
      "Sinusoidal encoding adds a unique sine/cosine pattern per position: low dimensions oscillate fast (fine position), high dimensions slowly (coarse position) — like binary counting with waves. RoPE (used in LLaMA and most modern LLMs) instead rotates each Query/Key vector by an angle proportional to its position, so attention scores naturally depend on relative distance between tokens.",
      "Drag the position slider: sinusoidal bars shift their pattern; RoPE vectors rotate. Same goal — make position visible to attention.",
    ],
    dryRun: [
      "Sinusoidal: PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(…). Position 0 → [0, 1, 0, 1, …]; position 1 → [0.84, 0.54, …]. Each position gets a unique fingerprint.",
      "This fingerprint is added to the token embedding before the first transformer block.",
      "RoPE: a 2D pair (x, y) at position m rotates by angle m·θ. Query at position 5 and key at position 2: their dot product depends on the rotation difference (5−2)θ — relative distance, exactly what language needs.",
      "Relative-position awareness is why RoPE models generalize better to longer contexts than learned absolute embeddings.",
    ],
    math: ["Sinusoidal: PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(…)", "RoPE: rotate (q₁,q₂) by angle m·θ at position m", "RoPE attention score depends on (m − n): relative position"],
    code: `import torch, math
def sinusoidal(max_len, d):
    pe = torch.zeros(max_len, d)
    pos = torch.arange(max_len).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe  # add to token embeddings: x = embed(ids) + pe[:len(ids)]`,
    example: "'The cat chased the dog' vs 'The dog chased the cat' — identical token sets, opposite meanings. Positional encoding is the only reason a transformer can tell them apart.",
    mistakes: [
      "Assuming attention 'just knows' order from sequence layout — mathematically it doesn't without position signals.",
      "Learned positional embeddings can't extrapolate beyond trained length; RoPE/sinusoidal degrade more gracefully.",
      "Applying RoPE to Values — RoPE rotates only Queries and Keys, where relative position should affect scores.",
    ],
    interview: [
      { q: "Sinusoidal vs learned vs RoPE?", a: "Sinusoidal: fixed, extrapolates somewhat. Learned: flexible but capped at trained length (GPT-2/BERT). RoPE: relative-position by rotation, best length generalization — modern default (LLaMA, Mistral, Qwen)." },
      { q: "Why multiple frequencies in sinusoidal encoding?", a: "Fast waves distinguish neighboring positions; slow waves distinguish far-apart regions. Together each position has a unique multi-scale fingerprint, and offsets are linear transformations." },
    ],
    quiz: { q: "Without positional encoding, self-attention treats a sentence as…", options: ["A sorted list", "An unordered set (bag of tokens)", "A reversed sequence", "A tree"], answer: 1, why: "Attention is permutation-equivariant: shuffling inputs shuffles outputs identically. Order must be injected explicitly." },
  },
  "ai-multi-head-attention": {
    id: "ai-multi-head-attention",
    aliases: ["ai-head-dimension", "ai-concatenation-of-heads", "ai-output-projection-wo"],
    tagline: "One attention pattern isn't enough — run many in parallel, each watching for a different relationship.",
    intuition: [
      "A single attention head produces one weighted blend per token — it must average every relationship it cares about into one pattern. Multi-head attention runs h heads in parallel, each with its own learned W^Q, W^K, W^V projections into a smaller subspace (d_head = d_model / h).",
      "Heads specialize during training: one tracks syntactic subjects, another coreference ('it' → 'animal'), another attends to the previous token, another to punctuation or long-range topics. Their outputs are concatenated and mixed by the output projection W^O.",
      "Select heads below and compare their patterns over the same sentence — same words, four different 'opinions' about what matters to 'it'.",
    ],
    dryRun: [
      "d_model = 512, h = 8 heads → each head works in d_head = 64 dimensions.",
      "Each head: Attention_i = softmax(Q_i K_iᵀ / √64) V_i, output shape (seq, 64).",
      "Concatenate 8 heads → (seq, 512). Multiply by W^O (512×512) to mix head outputs.",
      "Total parameters ≈ same as one big head — the win is representational: 8 distinct attention patterns instead of 1 averaged pattern.",
    ],
    math: ["head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)", "MultiHead = Concat(head₁…head_h) · W^O", "d_head = d_model / h   (e.g. 4096/32 = 128)"],
    code: `import torch.nn as nn
mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
x = embeddings            # (batch, seq, 512)
out, weights = mha(x, x, x)   # self-attention: Q=K=V=x
print(out.shape)              # (batch, seq, 512)`,
    example: "In 'The animal didn't cross the street because it was tired', one head links 'it'→'animal' (coreference), another links 'tired'→'was' (syntax), another 'cross'→'street' (verb-object) — simultaneously, in the same layer.",
    mistakes: [
      "Thinking more heads always helps — beyond a point heads become redundant; some can even be pruned with little loss.",
      "Confusing heads with layers: heads are parallel within one layer; layers stack sequentially.",
      "Assuming each head has a clean human-interpretable role — some do, many are mixed.",
    ],
    interview: [
      { q: "Why multi-head instead of one head with full d_model?", a: "One softmax pattern forces averaging of relationships. Multiple heads attend to different positions/representational subspaces simultaneously, at similar parameter cost." },
      { q: "What is GQA (grouped-query attention)?", a: "Several query heads share one K/V head — shrinks KV cache and speeds inference with minimal quality loss. Used in LLaMA-2/3, Mistral." },
    ],
    quiz: { q: "d_model = 1024 with 16 heads. d_head equals…", options: ["1024", "256", "64", "16"], answer: 2, why: "d_head = d_model / h = 1024 / 16 = 64." },
  },
  "ai-cosine-similarity": {
    id: "ai-cosine-similarity",
    aliases: ["ai-euclidean-distance-l2", "ai-dot-product-similarity"],
    tagline: "Compare the direction of meaning, not the length of the vector — the measure behind semantic search.",
    intuition: [
      "Embeddings encode meaning as direction. Cosine similarity measures the angle between two vectors: 1 = same direction (very related), 0 = perpendicular (unrelated), −1 = opposite. Because it divides out vector lengths, a long document and a short query on the same topic still score high.",
      "Vector search is then simple: embed the query, compute cosine against every stored chunk (or use an HNSW index to avoid scanning all), return the top-k. This ranking is the retrieval heart of RAG and semantic search.",
      "Drag the query vector below — the ranking of documents by cosine score updates live as you sweep the angle.",
    ],
    dryRun: [
      "Query q = (1, 0). Doc A = (0.9, 0.44) (≈ unit length), Doc B = (0, 1), Doc C = (−1, 0).",
      "cos(q, A) = (1·0.9 + 0·0.44)/(1·1) = 0.9 → highly related.",
      "cos(q, B) = 0 → unrelated. cos(q, C) = −1 → opposite.",
      "Ranking: A (0.9) > B (0) > C (−1). In production this runs over millions of vectors via approximate indexes like HNSW.",
    ],
    math: ["cos(a, b) = (a·b) / (‖a‖·‖b‖)  ∈ [−1, 1]", "Normalized vectors: cosine = dot product", "‖a−b‖² = 2 − 2cos(a,b) for unit vectors (Euclidean ranking ≡ cosine ranking)"],
    code: `import numpy as np
def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

q = np.array([1.0, 0.0])
docs = {"A": [0.9, 0.44], "B": [0.0, 1.0], "C": [-1.0, 0.0]}
for name, d in docs.items():
    print(name, round(cosine(q, np.array(d)), 3))`,
    example: "Searching 'how do I reset my password' against help-center chunks: the chunk titled 'Account recovery steps' scores 0.82 despite sharing almost no keywords — direction of meaning matches.",
    mistakes: [
      "Comparing raw dot products when vector magnitudes vary (long docs win unfairly) — normalize or use cosine.",
      "Treating 0.7 as a universal 'relevant' threshold — score distributions differ per embedding model; calibrate on your data.",
      "Mixing embeddings from two different models in one index — their spaces aren't comparable.",
    ],
    interview: [
      { q: "Cosine vs Euclidean for embedding search?", a: "For L2-normalized vectors they rank identically. Cosine ignores magnitude (often frequency-driven noise), so it's the default for text embeddings." },
      { q: "How does search scale to millions of vectors?", a: "Approximate nearest-neighbor indexes: HNSW (graph navigation) or IVF (cluster then search few cells) trade tiny recall loss for huge speedups vs brute force." },
    ],
    quiz: { q: "Cosine similarity of two perpendicular vectors is…", options: ["1", "0.5", "0", "−1"], answer: 2, why: "Perpendicular ⇒ dot product 0 ⇒ cosine 0: no directional relationship." },
  },
} satisfies Record<string, ConceptContent>);
