// Batch 5 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT5: Record<string, ConceptContent> = {
  "ml-cost-function-loss-function": {
    id: "ml-cost-function-loss-function",
    aliases: ["ml-mse-mean-squared-error", "ml-mae-mean-absolute-error", "ml-rmse", "ml-huber-loss", "ml-log-loss-cross-entropy-loss"],
    tagline: "The loss function is the model's definition of 'wrong' — choose it and you choose what the model cares about.",
    intuition: [
      "A loss (cost) function turns prediction errors into one number that training minimizes. It is not a neutral measuring stick: MSE squares errors, so one huge miss dominates; MAE counts every unit of error equally, so it shrugs at outliers; log-loss punishes confident wrong probabilities brutally.",
      "Drag the outlier in the visualization. The MSE-optimal prediction (the mean) chases it, while the MAE-optimal prediction (the median) barely moves. That single picture is the whole MSE-vs-MAE interview answer.",
      "Huber loss is the compromise: quadratic for small errors (smooth gradients), linear beyond a threshold δ (outlier-robust). For classification, log-loss (cross-entropy) is the default because it rewards honest probabilities, not just correct labels.",
    ],
    dryRun: [
      "True values y = [10, 12, 11, 13, 100] — the last is an outlier. Predict a single constant ŷ.",
      "MSE-optimal ŷ = mean = 29.2. Errors: −19.2, −17.2, −18.2, −16.2, +70.8. Squared and averaged, MSE ≈ 1254 — dominated by the outlier's 5012.",
      "MAE-optimal ŷ = median = 12. Absolute errors: 2, 0, 1, 1, 88 → MAE = 18.4. Moving ŷ from 12 to 29.2 would raise MAE, so MAE refuses to chase the outlier.",
      "Log-loss: true label 1, predicted p = 0.9 → loss −ln(0.9) = 0.105. Predicted p = 0.1 (confidently wrong) → −ln(0.1) = 2.30, twenty-two times worse.",
      "RMSE = √MSE brings the unit back to the target's unit (rupees, marks) — same optimum as MSE, friendlier to report.",
    ],
    math: [
      "MSE = (1/n) Σ (yᵢ − ŷᵢ)²      RMSE = √MSE",
      "MAE = (1/n) Σ |yᵢ − ŷᵢ|",
      "Huber: ½e² if |e| ≤ δ, else δ(|e| − ½δ)",
      "Log-loss = −[ y·ln(p) + (1−y)·ln(1−p) ]",
    ],
    code: `from sklearn.metrics import mean_squared_error, mean_absolute_error, log_loss
import numpy as np

y = [10, 12, 11, 13, 100]
for pred in [12, 29.2]:          # median vs mean
    print(pred, mean_squared_error(y, [pred]*5),
          mean_absolute_error(y, [pred]*5))
print(log_loss([1], [[0.1, 0.9]]))   # confident & right: small
print(log_loss([1], [[0.9, 0.1]]))   # confident & wrong: huge`,
    example: "Delivery-time prediction: most orders take 30 minutes, but one took 6 hours (road closed). Train with MSE and the model inflates every estimate to hedge against rare disasters; train with MAE and it predicts the typical time customers actually experience. Same data, different loss, different product.",
    mistakes: [
      "Reporting accuracy for a probability model — log-loss exposes confident wrongness that accuracy hides.",
      "Using MSE on data with genuine outliers (fraud amounts, sensor glitches) and wondering why predictions look inflated.",
      "Comparing MSE across datasets with different target scales — use RMSE or MAE in the target's own units, or R².",
    ],
    interview: [
      { q: "MSE vs MAE — when do you pick each?", a: "MSE when large errors are disproportionately bad and outliers are real signal (it is also smooth, so gradient descent behaves). MAE when outliers are noise or you want the median-like typical error. Huber when you want both: smooth near zero, robust in the tails." },
      { q: "Why does log-loss punish confident wrong predictions so heavily?", a: "−ln(p) explodes as p→0 for the true class. It is a proper scoring rule: the expected loss is minimized only by reporting your true probability, so the model is forced to be calibrated, not just correct." },
    ],
    quiz: { q: "y = [10, 12, 11, 13, 100]. A constant prediction minimizing MAE is…", options: ["29.2 (the mean)", "12 (the median)", "100", "10"], answer: 1, why: "MAE is minimized at the median, which ignores how extreme the outlier is. MSE is minimized at the mean, 29.2." },
  },
  "ml-data-cleaning": {
    id: "ml-data-cleaning",
    aliases: ["ml-missing-values", "ml-imputation-mean-median-mode", "ml-simpleimputer", "ml-duplicate-data", "ml-outliers", "ml-outlier-detection-iqr-method", "ml-outlier-detection-z-score-method", "ml-box-plot-quartiles", "ml-imbalanced-data", "ml-smote-oversampling-undersampling"],
    tagline: "Real data arrives with holes, duplicates, freak values and 99-to-1 class ratios — cleaning decides whether the model learns signal or garbage.",
    intuition: [
      "Missing values: deleting rows is simplest but wasteful and biased if missingness itself is informative. Imputation fills the hole — mean/median for numbers (median survives skew), mode for categories, forward/backward fill for time series. SimpleImputer does this inside a Pipeline so the fill value is learned on train only.",
      "Outliers: the IQR rule flags points beyond Q1 − 1.5·IQR or Q3 + 1.5·IQR (what a box plot draws); the z-score rule flags |z| > 3. Removing them helps distance/linear models, but an 'outlier' might be your most important fraud case — investigate before deleting.",
      "Class imbalance: 99% legitimate, 1% fraud — a model predicting 'legitimate' always scores 99% accuracy and catches nothing. Fixes: class_weight='balanced' (mistakes on the minority cost more), SMOTE (synthesize minority points between existing ones), or threshold tuning with precision/recall instead of accuracy.",
    ],
    dryRun: [
      "Ages: [22, 25, NaN, 28, 24, 200]. The 200 is an outlier; NaN is missing.",
      "Median of present values = 25 → impute NaN with 25. Mean would be 59.8, dragged by the 200 — median wins.",
      "IQR check: Q1 = 23, Q3 = 28 (approx), IQR = 5, upper fence = 28 + 7.5 = 35.5. Age 200 is flagged.",
      "Imbalance: 990 legit, 10 fraud. Always-legit accuracy = 99%, fraud recall = 0%.",
      "class_weight='balanced' weights fraud errors 99× more; SMOTE instead creates synthetic fraud points along lines between real fraud points until classes balance.",
    ],
    math: [
      "IQR = Q3 − Q1;  fences: [Q1 − 1.5·IQR,  Q3 + 1.5·IQR]",
      "z = (x − μ) / σ;  |z| > 3 → outlier candidate",
      "balanced weight for class c:  n / (num_classes × n_c)",
      "SMOTE: x_new = xᵢ + λ·(x_neighbor − xᵢ),  λ ∈ [0, 1]",
    ],
    code: `from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
# from imblearn.over_sampling import SMOTE   # pip install imbalanced-learn

pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),  # learned on train only
    ("clf", LogisticRegression(class_weight="balanced")),
])
# X_res, y_res = SMOTE().fit_resample(X_train, y_train)  # train fold only!`,
    example: "A hospital dataset where 'income' is missing mostly for unemployed patients. Mean-imputing income erases that signal; adding a 'was_missing' indicator column plus median imputation keeps it. Missingness is data, not just absence of data.",
    mistakes: [
      "Imputing or SMOTE-ing before the train/test split — statistics from test data leak into training and inflate scores.",
      "Applying SMOTE to the test set, or evaluating on resampled data — always evaluate on the real, imbalanced distribution.",
      "Deleting every outlier automatically: in fraud/anomaly problems the outliers ARE the target.",
    ],
    interview: [
      { q: "How do you handle missing values?", a: "First ask why they're missing (random vs systematic). Then: median/mode imputation (robust), a missingness indicator if the pattern may carry signal, model-native handling (XGBoost/LightGBM), or dropping the column if mostly empty. Always fit the imputer on train only, inside a Pipeline." },
      { q: "SMOTE vs class weights?", a: "Class weights change the loss — no fake data, works with any model, usually first choice. SMOTE changes the data — can help when the minority region is sparsely sampled, but synthetic points can blur into majority territory and it must never touch validation/test folds." },
    ],
    quiz: { q: "You apply SMOTE to the full dataset, then split train/test. The problem?", options: ["SMOTE is too slow", "Synthetic points derived from test rows leak into train, inflating scores", "Classes become too balanced", "Nothing — best practice"], answer: 1, why: "Resampling must happen inside the training fold only; otherwise information from test rows contaminates training." },
  },
  "ml-t-sne": {
    id: "ml-t-sne",
    aliases: ["ml-umap"],
    tagline: "Squash 784 dimensions into a 2D map where neighbors stay neighbors — clusters you can see, distances you must not trust.",
    intuition: [
      "t-SNE and UMAP are nonlinear dimensionality reduction for visualization. PCA preserves global variance with straight axes; t-SNE/UMAP preserve local neighborhood structure, so points that were close in high dimensions land close on the 2D map and clusters separate beautifully.",
      "Perplexity (t-SNE) roughly sets how many neighbors each point cares about. Too low and one real cluster shatters into confetti; too high and distinct clusters merge into a blob. UMAP's n_neighbors plays the same role, and UMAP is faster and preserves a bit more global structure.",
      "The golden rule: cluster separation and membership are meaningful; the distance between two clusters and cluster sizes are NOT. A t-SNE plot is a map for exploration, never evidence by itself — and you cannot transform new points with classic t-SNE, so it is not a preprocessing step for a model.",
    ],
    dryRun: [
      "Take 300 points from 3 hidden groups in 50 dimensions. PCA to 2D: groups overlap because variance directions ≠ group directions.",
      "t-SNE with perplexity 5: each group fragments into many tiny islands — neighborhoods too small to hold the group together.",
      "Perplexity 30: three clean, separated islands appear. Same data, readable structure.",
      "Perplexity 100: islands swell and start merging; local detail is washed out.",
      "UMAP with n_neighbors 15 gives a similar map in a fraction of the time, with slightly more faithful global layout.",
    ],
    math: [
      "t-SNE: match neighbor probabilities P (high-D) to Q (2-D), minimize KL(P ‖ Q)",
      "perplexity ≈ effective number of neighbors per point",
      "UMAP: fuzzy neighborhood graph → low-D layout preserving its topology",
      "PCA preserves variance (global, linear); t-SNE/UMAP preserve neighborhoods (local, nonlinear)",
    ],
    code: `from sklearn.manifold import TSNE
# import umap  # pip install umap-learn

X2 = TSNE(n_components=2, perplexity=30, init="pca",
          random_state=42).fit_transform(X)   # X: (n, 50)
# X2 = umap.UMAP(n_neighbors=15, min_dist=0.1).fit_transform(X)
# plt.scatter(X2[:,0], X2[:,1], c=labels)`,
    example: "Embedding visualization: run t-SNE on word or document embeddings and topics appear as islands — sports words together, finance words together. It is the fastest sanity check that an embedding model learned meaning, used in every RAG debugging session.",
    mistakes: [
      "Reading distances between t-SNE clusters as real dissimilarity — the axes have no units and inter-cluster gaps are artifacts.",
      "Feeding t-SNE coordinates into a classifier: classic t-SNE has no transform() for new data, and the layout changes every run.",
      "Trusting one run with one perplexity — try a few values and seeds before believing a cluster.",
    ],
    interview: [
      { q: "t-SNE vs PCA?", a: "PCA is linear, deterministic, preserves global variance, and can transform new data — good for preprocessing. t-SNE is nonlinear, stochastic, preserves local neighborhoods — good for visualizing cluster structure, bad for anything quantitative about distances." },
      { q: "What does perplexity do?", a: "It sets the effective neighborhood size each point tries to preserve. Low perplexity emphasizes very local structure (risk: fragmentation); high perplexity smooths toward global structure (risk: merged clusters). Typical range 5–50." },
    ],
    quiz: { q: "On a t-SNE plot, two clusters are far apart. You can conclude…", options: ["They are very dissimilar in the original space", "Almost nothing about their relative distance — only neighborhood structure is preserved", "One cluster has higher variance", "The model is accurate"], answer: 1, why: "t-SNE preserves local neighborhoods; inter-cluster distances and cluster sizes are not meaningful." },
  },
  "ml-time-series-data": {
    id: "ml-time-series-data",
    aliases: ["ml-stationarity", "ml-trend-seasonality", "ml-lag-features", "ml-moving-average", "ml-arima", "ml-forecasting-metrics"],
    tagline: "When order is information: decompose trend + seasonality, respect time in your split, and never shuffle the future into training.",
    intuition: [
      "A time series is data where each row's position in time matters. Most series decompose into trend (long-run direction), seasonality (repeating calendar pattern — weekly, yearly), and noise. Forecasting = extrapolating trend + seasonality while admitting uncertainty grows with horizon.",
      "Stationarity means the statistical behavior (mean, variance) doesn't drift over time. ARIMA-family models assume it, so you difference the series (subtract yesterday) until the trend is removed. Lag features (yesterday's value, last week's) and rolling means let ordinary ML models like gradient boosting forecast too.",
      "The cardinal sin: shuffling before train/test split. Random split leaks the future into training and your validation score becomes fantasy. Always split by time — train on the past, test on the future — and use walk-forward validation for tuning.",
    ],
    dryRun: [
      "Daily sales: base 100, trend +2/day, weekend seasonality +40 on Sat/Sun.",
      "Day 1 (Mon): 102. Day 6 (Sat): 100 + 12 + 40 = 152. The 'jump' is seasonality, not growth.",
      "7-day moving average removes the weekly cycle, revealing the pure +2/day trend.",
      "Differencing: y_t − y_{t−1} removes trend; y_t − y_{t−7} removes weekly seasonality. The result hovers around a constant → stationary.",
      "Forecast day 30: trend gives 160, plus seasonality if it's a weekend, with a widening confidence band — the further out, the wider.",
    ],
    math: [
      "y_t = trend_t + seasonal_t + noise_t   (additive decomposition)",
      "lag features: y_{t−1}, y_{t−7}, rolling mean of last 7/28 days",
      "differencing: Δy_t = y_t − y_{t−1}  (removes trend → stationarity)",
      "ARIMA(p,d,q): p autoregressive lags, d differences, q moving-average terms",
      "metrics: MAE / RMSE in units; MAPE as % (breaks near zero)",
    ],
    code: `import pandas as pd
s = pd.Series(sales, index=pd.date_range("2026-01-01", periods=len(sales)))
trend = s.rolling(7, center=True).mean()      # kills weekly seasonality
lag1, lag7 = s.shift(1), s.shift(7)           # features for an ML model
train, test = s.iloc[:-30], s.iloc[-30:]      # split BY TIME, never shuffle
# from statsmodels.tsa.arima.model import ARIMA
# ARIMA(train, order=(2,1,2)).fit().forecast(30)`,
    example: "Electricity demand forecasting: strong daily + weekly + yearly seasonality, weather-driven noise. Utilities forecast with decomposition + gradient boosting on lag/calendar features; a shuffled split would 'predict' yesterday using tomorrow and look brilliant until deployment.",
    mistakes: [
      "Random train/test split on time-ordered data — future leakage, fantasy validation scores.",
      "Using centered rolling means or full-series scaling as features — they peek at future values.",
      "Reporting a point forecast without a band; uncertainty must widen with horizon.",
    ],
    interview: [
      { q: "Why can't you shuffle a time series split?", a: "Rows are not independent — tomorrow is correlated with today. Shuffling puts future rows in train and past rows in test, so the model effectively memorizes the future. Split by time and validate walk-forward." },
      { q: "What is stationarity and why does ARIMA need it?", a: "Constant mean/variance/autocorrelation over time. ARIMA models correlations between lags; if the mean drifts, those correlations are meaningless. Differencing (the 'I' in ARIMA) removes trend to achieve it." },
    ],
    quiz: { q: "Your time-series model scores R²=0.99 with a shuffled split but fails in production. Most likely cause?", options: ["Too few trees", "Future leakage: shuffled split let train see rows after test rows", "Seasonality", "MAPE"], answer: 1, why: "Shuffling leaks future information into training. Time-based split gives the honest score." },
  },
  "ml-data-drift-model-drift": {
    id: "ml-data-drift-model-drift",
    aliases: ["ml-model-monitoring"],
    tagline: "Models rot: the world moves, inputs shift, accuracy decays silently — monitoring catches it before users do.",
    intuition: [
      "A model is a snapshot of the past. Data drift means the input distribution changes (users get younger, a sensor recalibrates, a new product category appears). Concept drift means the relationship itself changes (what 'spam' looks like evolves). Either way, offline accuracy stops describing production.",
      "Monitoring watches three layers: inputs (feature distributions vs training — PSI or KS statistic per feature), outputs (prediction distribution, confidence), and outcomes (real accuracy once labels arrive, often delayed). Input drift is your early warning because it needs no labels.",
      "PSI (Population Stability Index) under 0.1 is stable, 0.1–0.25 is watch territory, above 0.25 is significant shift — time to investigate and usually retrain on recent data. Retraining is not automatic salvation: if the drift is a data bug, retraining bakes the bug in.",
    ],
    dryRun: [
      "Fraud model trained when average transaction = ₹2,000. A sale season pushes live average to ₹3,400 — input distribution shifted.",
      "PSI on transaction amount: bin both distributions, PSI = Σ (live% − train%) · ln(live% / train%). Result 0.31 → significant drift.",
      "Prediction rate of 'fraud' climbs from 1.0% to 2.3% — output drift confirms the model sees a different world.",
      "Labels arrive a week later: precision has fallen from 0.82 to 0.61. The input alarm fired days before the outcome alarm could.",
      "Action: check for data bugs first, then retrain on recent labeled data, validate on the most recent window, redeploy with the same monitors.",
    ],
    math: [
      "PSI = Σ (actual% − expected%) · ln(actual% / expected%)  per bin",
      "PSI < 0.1 stable · 0.1–0.25 moderate · > 0.25 significant shift",
      "KS statistic: max gap between two cumulative distributions",
      "monitor: input PSI → prediction distribution → delayed-label accuracy",
    ],
    code: `import numpy as np

def psi(expected, actual, bins=10):
    cuts = np.quantile(expected, np.linspace(0, 1, bins + 1))
    e = np.histogram(expected, cuts)[0] / len(expected)
    a = np.histogram(actual, cuts)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))

print(psi(train_amounts, live_amounts))  # > 0.25 -> investigate + retrain`,
    example: "COVID-era retail models: footfall patterns broke overnight in 2020 and demand forecasts trained on 2019 data became nonsense within weeks. Teams with drift monitors retrained on recent windows; teams without found out from empty shelves.",
    mistakes: [
      "Monitoring only accuracy — labels are delayed, so you learn about drift weeks late. Input drift needs no labels.",
      "Auto-retraining on drift without checking for upstream data bugs (a broken sensor looks exactly like drift).",
      "Validating the retrained model on old data instead of the most recent window.",
    ],
    interview: [
      { q: "Data drift vs concept drift?", a: "Data (covariate) drift: P(X) changes — inputs look different. Concept drift: P(y|X) changes — the same input now means something different. Input monitors catch the first; only labeled outcomes confirm the second." },
      { q: "How do you decide when to retrain?", a: "Thresholds on input PSI and prediction-distribution shift for early warning, confirmed by rolling labeled performance. Retrain on a recent window, validate on the latest slice, and keep a champion/challenger comparison before full rollout." },
    ],
    quiz: { q: "PSI for a key feature hits 0.32, but labeled accuracy isn't available yet. Best move?", options: ["Wait for labels", "Investigate the shift now — PSI > 0.25 is significant drift and needs no labels", "Delete the feature", "Lower the threshold"], answer: 1, why: "Input-drift monitoring exists precisely because labels lag. Investigate for bugs, then retrain on recent data if the shift is real." },
  },
  "ai-convolution-operation": {
    id: "ai-convolution-operation",
    aliases: ["ai-image-as-pixel-matrix", "ai-filter-kernel", "ai-stride-padding", "ai-feature-map", "ai-pooling-max-average", "ai-cnn-architecture"],
    tagline: "Slide a tiny learned pattern-detector across the image; wherever it matches, the feature map lights up.",
    intuition: [
      "An image is a matrix of pixel values. A convolution kernel (filter) is a small matrix — 3×3 is typical — that slides across the image; at each position it multiplies overlapping pixels and sums. The result grid is a feature map: high values where the kernel's pattern (an edge, a corner, a texture) appears.",
      "The magic is weight sharing: the same 9 numbers scan the whole image, so an edge detector works in every corner with almost no parameters, and the network learns the kernels themselves by backpropagation. Stack layers and features compose: edges → textures → parts → objects.",
      "Stride controls step size (stride 2 halves the map), padding adds a border so edges aren't lost and size can be preserved. Pooling (usually max-pool 2×2) shrinks the map, keeping the strongest response — small shifts in the image then barely change the output.",
    ],
    dryRun: [
      "Image patch (vertical edge): rows [0,0,9], [0,0,9], [0,0,9]. Vertical-edge kernel: rows [−1,0,1] ×3.",
      "Multiply and sum: each row gives 0·(−1) + 0·0 + 9·1 = 9; three rows → 27. Strong response: edge found.",
      "Slide the kernel to a flat region [5,5,5]×3: each row gives −5+0+5 = 0. No edge, no response.",
      "A blur kernel (all 1/9) on the edge patch gives the average, 3 — it smooths instead of detecting.",
      "Max-pool 2×2 over feature map [[27, 3], [8, 12]] keeps 27: the strongest evidence survives, size halves.",
    ],
    math: [
      "feature_map[i][j] = Σ Σ image[i+u][j+v] · kernel[u][v]",
      "output size = (W − K + 2P)/S + 1   (W input, K kernel, P padding, S stride)",
      "parameters per conv layer = K·K·C_in·C_out (tiny vs fully-connected)",
      "max-pool: keep max of each window; average-pool: keep mean",
    ],
    code: `import torch, torch.nn as nn

conv = nn.Conv2d(in_channels=3, out_channels=32,
                 kernel_size=3, stride=1, padding=1)  # size preserved
pool = nn.MaxPool2d(2)
x = torch.randn(1, 3, 64, 64)          # batch, channels, H, W
print(pool(torch.relu(conv(x))).shape) # [1, 32, 32, 32]`,
    example: "Face unlock on your phone: early conv layers fire on edges, middle layers on eyes/nose patterns, deep layers on face structure. The same sliding-kernel idea, stacked ~50 layers deep, runs in milliseconds because weight sharing keeps it cheap.",
    mistakes: [
      "Thinking kernels are hand-designed in modern CNNs — they are learned; hand-crafted edge kernels are just the intuition.",
      "Forgetting padding/stride arithmetic and being surprised by shrinking feature maps.",
      "Assuming pooling is always good: it discards precise location, which segmentation tasks need back (hence U-Nets).",
    ],
    interview: [
      { q: "Why convolution instead of a fully-connected layer on pixels?", a: "Three inductive biases: locality (nearby pixels relate), translation equivariance (a pattern matters wherever it appears), and weight sharing (few parameters, less overfitting). An FC layer on a 224×224 image needs ~150M weights for one layer; a 3×3 conv needs 27 per filter." },
      { q: "What do stride and padding do?", a: "Stride is the step size — larger stride downsamples the feature map. Padding adds a border (usually zeros) so border pixels get full kernel coverage and output size can match input size." },
    ],
    quiz: { q: "Input 32×32, kernel 3×3, stride 1, padding 1. Feature map size?", options: ["30×30", "32×32", "34×34", "16×16"], answer: 1, why: "(32 − 3 + 2)/1 + 1 = 32. Padding 1 exactly compensates the 3×3 kernel's shrinkage." },
  },
  "ai-rnn-hidden-state": {
    id: "ai-rnn-hidden-state",
    aliases: ["ai-vanishing-gradient-in-rnn", "ai-lstm-its-gates", "ai-gru", "ai-sequence-to-sequence-encoder-decoder", "ai-vanishing-gradient"],
    tagline: "Read the sequence one step at a time, carrying a memory vector — and fight to keep old information alive.",
    intuition: [
      "An RNN processes a sequence step by step, maintaining a hidden state h that summarizes everything seen so far: h_t = tanh(W·x_t + U·h_{t−1}). The same weights are reused at every step, so the model can handle any length — this was the pre-transformer way to model language, speech and time series.",
      "The flaw is memory decay. Gradients flowing back through many steps get multiplied by small numbers repeatedly — the vanishing gradient problem — so a vanilla RNN effectively forgets beyond ~10–20 steps. 'The keys that I left on the table yesterday ___' needs long memory the RNN can't keep.",
      "LSTM fixes this with a cell state — a conveyor belt running through time — plus three gates (forget, input, output) that learn what to erase, write and read. GRU is the leaner cousin with two gates. Encoder–decoder seq2seq stacked these for translation until attention, then transformers, replaced recurrence with direct lookups.",
    ],
    dryRun: [
      "Sequence: 'the', 'cat', 'sat'. h₀ = 0. Step 1: h₁ = tanh(W·embed('the') + U·0) — memory of 'the'.",
      "Step 2: h₂ = tanh(W·embed('cat') + U·h₁) — memory now blends 'the cat'.",
      "Step 3: h₃ similarly carries 'the cat sat'; predict next word from h₃.",
      "Vanishing: if each step scales gradients by ~0.8, after 30 steps the factor is 0.8³⁰ ≈ 0.001 — the first word gets almost no learning signal.",
      "LSTM: cell state c_t = f·c_{t−1} + i·candidate. With forget gate f ≈ 1, information (and gradient) flows nearly unchanged across hundreds of steps.",
    ],
    math: [
      "RNN: h_t = tanh(W x_t + U h_{t−1} + b)",
      "LSTM: f,i,o = σ(gates);  c_t = f⊙c_{t−1} + i⊙tanh(candidate);  h_t = o⊙tanh(c_t)",
      "GRU: update gate z, reset gate r — two gates, no separate cell",
      "vanishing: gradient ∝ Π (derivatives) → 0 over long sequences",
    ],
    code: `import torch, torch.nn as nn

rnn  = nn.RNN(input_size=64, hidden_size=128, batch_first=True)
lstm = nn.LSTM(input_size=64, hidden_size=128, batch_first=True)
gru  = nn.GRU(input_size=64, hidden_size=128, batch_first=True)
x = torch.randn(2, 20, 64)          # batch, timesteps, features
out, h = lstm(x)                    # out: every step's hidden state`,
    example: "Pre-2017 machine translation and speech recognition ran on stacked LSTMs (Google Translate's GNMT). They worked, but step-by-step processing can't parallelize across time — transformers won partly because attention processes all positions at once on GPUs.",
    mistakes: [
      "Expecting a vanilla RNN to remember across paragraphs — vanishing gradients cap its effective memory.",
      "Forgetting RNNs are sequential: training can't parallelize over timesteps, unlike transformers.",
      "Confusing hidden state with cell state in LSTM — the cell is the long-term conveyor, the hidden state is the exposed output.",
    ],
    interview: [
      { q: "Why do RNNs suffer vanishing gradients?", a: "Backprop through time multiplies the same Jacobian at every step. If its scale is below 1, the product decays exponentially with sequence length; above 1 it explodes. LSTM's additive cell-state path gives gradients a near-1 multiplier highway." },
      { q: "LSTM vs GRU?", a: "LSTM: separate cell state, three gates, more parameters. GRU: merges cell into hidden state, two gates (update, reset), fewer parameters, often similar quality and faster. Both are largely superseded by transformers for language." },
    ],
    quiz: { q: "In an LSTM, the forget gate output near 1 means…", options: ["Erase the cell state", "Keep the previous cell state almost unchanged", "Ignore the input", "Reset the hidden state"], answer: 1, why: "c_t = f·c_{t−1} + …; f≈1 preserves memory (and gradient flow) across steps." },
  },
  "ai-diffusion-models-noise-denoising": {
    id: "ai-diffusion-models-noise-denoising",
    aliases: ["ai-latent-diffusion-text-to-image"],
    tagline: "Learn to undo noise step by step, then start from pure static and sculpt an image out of it.",
    intuition: [
      "Diffusion models train on a simple task: take a real image, add a known amount of Gaussian noise (timestep t), and teach a network to predict the noise that was added. Do this at every noise level, from barely grainy to pure static.",
      "Generation runs the film backwards: start from pure noise, predict the noise component, remove a little of it, repeat ~20–50 times. Each step nudges the image toward 'looks like the training data'. Text conditioning (via cross-attention to a text embedding) steers each step toward 'a cat astronaut', which is how Stable Diffusion and DALL·E-style systems work.",
      "Latent diffusion does all this in a compressed latent space (an autoencoder squeezes 512×512 pixels to 64×64×4) — same idea, ~50× cheaper, which is why it runs on consumer GPUs. The timestep slider in the visualization scrubs the forward noising; generation is that slider played in reverse with the network steering.",
    ],
    dryRun: [
      "Clean image x₀. Forward: x_t = √ᾱ_t · x₀ + √(1−ᾱ_t) · ε, where ε is random noise and ᾱ_t shrinks with t.",
      "At t=100 of 1000: image is grainy but recognizable. At t=500: shapes barely visible. At t=1000: pure noise, no signal left.",
      "Training: sample image, sample t, sample ε, ask network ε_θ(x_t, t, text) to predict ε. Loss = MSE between predicted and actual noise.",
      "Sampling: start x_T = pure noise. Predict noise, subtract a scaled piece, add a touch of fresh noise (DDPM) — repeat down to t=0.",
      "Result: an image that was never in the dataset but matches its distribution and the text prompt.",
    ],
    math: [
      "forward: x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε,   ε ~ N(0, I)",
      "training loss: E ‖ ε − ε_θ(x_t, t, prompt) ‖²",
      "sampling: x_{t−1} = (x_t − β_t/√(1−ᾱ_t) · ε_θ) / √α_t  (+ small noise)",
      "classifier-free guidance: ε = ε_uncond + w·(ε_cond − ε_uncond)",
    ],
    code: `# Conceptual loop (real systems use diffusers library)
x = torch.randn(1, 4, 64, 64)              # pure noise, latent space
for t in reversed(range(50)):              # denoise step by step
    eps = unet(x, t, text_embedding)       # predict the noise
    x = scheduler.step(eps, t, x)          # remove a little of it
image = vae.decode(x)                      # latent -> pixels`,
    example: "Stable Diffusion: CLIP encodes your prompt, the U-Net denoises in latent space guided by that encoding, the VAE decoder renders pixels. Raising guidance scale w makes the image follow the prompt harder but can look oversaturated — the same tradeoff as temperature in text sampling.",
    mistakes: [
      "Thinking the model 'removes noise from a hidden real image' at generation — it starts from pure noise; the image is created by the denoising trajectory.",
      "Confusing training timesteps (1000) with sampling steps (20–50 with fast schedulers like DDIM).",
      "Ignoring guidance scale: too low ignores the prompt, too high distorts — it is a real quality dial.",
    ],
    interview: [
      { q: "Why predict noise instead of predicting the clean image directly?", a: "Mathematically equivalent, but noise prediction gives a well-scaled target at every timestep and a simple MSE objective that works across all noise levels — empirically much more stable to train." },
      { q: "What does latent diffusion buy you?", a: "Denoising in a compressed autoencoder latent (e.g. 64×64×4 instead of 512×512×3) cuts compute by an order of magnitude with little quality loss, making text-to-image feasible on single GPUs." },
    ],
    quiz: { q: "At generation time, a diffusion model starts from…", options: ["A blank white image", "Pure Gaussian noise", "The nearest training image", "The text prompt rendered as pixels"], answer: 1, why: "Sampling begins at x_T ~ N(0, I) and iteratively denoises toward the data distribution, steered by the prompt." },
  },
  "ai-clip-contrastive-learning": {
    id: "ai-clip-contrastive-learning",
    aliases: ["ai-multimodal-models"],
    tagline: "One shared embedding space for images and text — matching pairs pull together, everything else pushes apart.",
    intuition: [
      "CLIP trains two encoders — one for images, one for text — into a single shared vector space. Training data is (image, caption) pairs from the web. The contrastive objective: in a batch of N pairs, the correct caption should have the highest cosine similarity with its image, and vice versa. N² pairs, N correct.",
      "Once images and text live in the same space, zero-shot classification is trivial: embed the image, embed candidate labels as text ('a photo of a dog', 'a photo of a cat'), pick the highest cosine similarity. No classifier training, any label set you can phrase.",
      "This is the foundation of modern multimodal models: CLIP-style encoders feed vision-language models, image search by text, and text-to-image guidance. The matching-scores matrix in the visualization is exactly the training objective — bright diagonal, dark elsewhere.",
    ],
    dryRun: [
      "Batch of 3 pairs: (dog photo, 'a dog'), (car photo, 'a red car'), (beach photo, 'a beach').",
      "Embed all 6 items; compute the 3×3 cosine similarity matrix image×text.",
      "Ideal matrix: diagonal ≈ 0.9, off-diagonal ≈ 0.1. Loss = cross-entropy pushing each row and column toward its diagonal entry.",
      "Zero-shot: new photo of a horse. Text embeddings for 'a photo of a dog/cat/horse' — horse text wins by cosine similarity. No horse training data was labeled.",
      "Scale this to 400M web pairs and the space learns remarkably general visual concepts.",
    ],
    math: [
      "similarity(i, j) = cos(image_embᵢ, text_embⱼ) / τ   (τ = learned temperature)",
      "loss = ½ [ CE over rows + CE over columns ], target = diagonal",
      "zero-shot: argmax over label texts of cos(image, label_text)",
    ],
    code: `from transformers import CLIPModel, CLIPProcessor
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
inputs = proc(text=["a photo of a dog", "a photo of a cat"],
              images=image, return_tensors="pt", padding=True)
probs = model(**inputs).logits_per_image.softmax(dim=1)
print(probs)  # zero-shot: no classifier was ever trained`,
    example: "Photo search 'sunset over mountains with a lake' in your gallery: CLIP embeds the query text and every photo; nearest neighbors by cosine similarity are the matches — no tags or filenames needed. The same trick powers image moderation and dataset deduplication.",
    mistakes: [
      "Expecting CLIP to count or reason spatially ('three dogs left of a cat') — bag-of-concepts similarity is weak at composition.",
      "Comparing embeddings across different CLIP checkpoints — each model defines its own space.",
      "Forgetting prompt phrasing matters: 'a photo of a {}' beats bare '{}' noticeably in zero-shot accuracy.",
    ],
    interview: [
      { q: "How does contrastive learning train CLIP?", a: "For a batch of N image–caption pairs, maximize cosine similarity of the N true pairs while minimizing the N²−N mismatched pairs, via cross-entropy over the similarity matrix in both directions. The model learns alignment, not labels." },
      { q: "Why is CLIP zero-shot?", a: "Classification becomes retrieval: label names are embedded as text in the shared space, and the image picks its nearest label embedding. New classes need only a text description, no training examples." },
    ],
    quiz: { q: "Zero-shot CLIP classification works by…", options: ["Training a classifier head on the new classes", "Comparing the image embedding to text embeddings of candidate labels by cosine similarity", "Fine-tuning the image encoder", "Nearest-neighbor over training images"], answer: 1, why: "Shared image–text space turns classification into similarity search over label descriptions." },
  },
  "ai-prompt-engineering": {
    id: "ai-prompt-engineering",
    aliases: ["ai-zero-shot-few-shot-prompting", "ai-chain-of-thought-prompting", "ai-system-prompt"],
    tagline: "The prompt is the program: role, examples and reasoning scaffolds steer a frozen model without touching its weights.",
    intuition: [
      "Prompt engineering is programming a pretrained LLM through its input. Zero-shot asks directly; few-shot shows 2–5 input→output examples so the model infers the pattern (format, style, label space) in context — no weight updates, the 'learning' happens in the attention over your examples.",
      "Chain-of-thought (CoT) asks the model to reason step by step before answering. For multi-step problems (arithmetic, logic, planning) this is transformative: each generated reasoning token is extra compute and a scratchpad, instead of forcing the answer in one forward pass.",
      "The system prompt sets role and constraints ('You are a careful SQL tutor. Answer with one query and a one-line explanation.'). Structured output / JSON mode constrains the reply to a schema so downstream code can parse it reliably. The visualization runs the same task through prompt variants so you can feel the quality jump.",
    ],
    dryRun: [
      "Task: 'A shop sells pens in packs of 6 for ₹90. How much for 14 pens if packs can't be split?' Zero-shot direct answer often guesses ₹210 (14×15) — wrong, packs can't split.",
      "Few-shot: show two solved pack problems first. The model now mirrors the method and format.",
      "CoT: 'Think step by step.' → '14 pens need ceil(14/6) = 3 packs. 3 × ₹90 = ₹270.' Correct, and auditable.",
      "System prompt adds: 'You are a maths tutor. Show steps, then final answer as ANSWER: <value>.' Output becomes parseable.",
      "JSON mode: {\"packs\": 3, \"total\": 270} — code consumes it directly, no regex archaeology.",
    ],
    math: [
      "few-shot: P(y | examples, x) — pattern inferred in-context, weights frozen",
      "CoT: generate reasoning tokens r₁…rₖ, then answer conditioned on them",
      "system prompt = persistent instruction prefix; user prompt = the task",
      "structured output: constrain decoding to a JSON schema",
    ],
    code: `messages = [
  {"role": "system", "content":
   "You are a maths tutor. Think step by step, then end with ANSWER: <value>."},
  {"role": "user", "content":
   "Q: Packs of 4 cost Rs.60. Cost for 10 items, packs unsplittable?\n"
   "A: ceil(10/4)=3 packs. 3*60=180. ANSWER: 180\n\n"
   "Q: Packs of 6 cost Rs.90. Cost for 14 pens, packs unsplittable?"},
]
# few-shot examples + CoT instruction + system role, one prompt`,
    example: "Support-ticket classification in production: zero-shot gives inconsistent label spellings; 5 few-shot examples fix the label space, a system prompt fixes tone, and JSON mode returns {\"category\": \"billing\", \"urgency\": 3} that routing code consumes directly. Same model, engineered prompt, reliable system.",
    mistakes: [
      "Vague instructions ('be helpful') instead of explicit format, constraints and examples.",
      "Expecting CoT to help simple recall tasks — it mainly helps multi-step reasoning, and costs tokens/latency.",
      "Parsing free-text output with regex when JSON/structured mode exists.",
    ],
    interview: [
      { q: "Why does chain-of-thought improve reasoning?", a: "It decomposes the problem and lets the model spend sequential compute per step, with intermediate results written into context where later steps can attend to them — instead of compressing the whole computation into one forward pass." },
      { q: "Few-shot vs fine-tuning?", a: "Few-shot needs no training, adapts instantly, but consumes context and is less reliable. Fine-tuning bakes behavior into weights — better for high-volume, stable tasks. Prototype with few-shot; fine-tune when the task and data stabilize." },
    ],
    quiz: { q: "Few-shot prompting changes the model's…", options: ["Weights", "Context — examples steer behavior in-context, weights stay frozen", "Tokenizer", "Temperature"], answer: 1, why: "In-context learning: the pattern is inferred from examples in the prompt; no parameters update." },
  },
};
