// Batch 25 interactive topics (5 ML foundations, 5 AI foundations & search).
// Frozen map: every id below already existed as upcoming; no new concepts.
import type { ConceptContent } from "./content";

export const CONTENT25: Record<string, ConceptContent> = {
  "ml-what-is-machine-learning": {
    id: "ml-what-is-machine-learning",
    aliases: [],
    tagline: "A program that improves at a task by finding patterns in examples, instead of following rules a human wrote.",
    intuition: [
      "Tom Mitchell's classic definition: a program learns from experience E with respect to tasks T and performance measure P if its performance at T, measured by P, improves with E. For a spam filter: T is classifying email, E is thousands of labelled emails, P is accuracy. Nobody writes 'three exclamation marks means spam' — the system infers a decision rule from data, and more (good) data generally makes it better.",
      "The learned thing is a model: a function f(x) that maps inputs (features) to outputs (predictions), with adjustable parameters. Training is the search for parameter values that make predictions match the known answers on training data. In the viz the model has one parameter — a threshold on exclamation count — and training means trying thresholds and keeping the best. Real models (a random forest, a neural net) have thousands to billions of parameters, but the loop is identical: predict, measure error, adjust.",
      "The catch that defines the whole field: the model is judged on data it has never seen. In the viz, threshold 3.5 gives the best train accuracy (21/24 = 87.5%) and 10/12 = 83.3% on unseen test emails. A threshold memorising every training quirk would ace training and fail in the real world — that gap is overfitting, and honest evaluation on held-out data is how you detect it.",
    ],
    dryRun: [
      "Data: 24 training emails, each with one feature (exclamation count) and a label (spam = 1, not spam = 0). Model: predict spam if count > t.",
      "Try t = 0.5: almost everything is called spam. Train accuracy 15/24 = 62.5%, test 6/12 = 50.0%.",
      "Try t = 2.5: train 20/24 = 83.3%, test 10/12 = 83.3%. Better — the pattern is real.",
      "Try t = 3.5: train 21/24 = 87.5% (the best of all thresholds), test still 10/12 = 83.3%. Training picks t = 3.5.",
      "Try t = 4.5: train drops to 20/24. So the learned model is 'spam if exclamations > 3.5' — a rule derived from data, not written by a programmer.",
    ],
    math: [
      "Model: ŷ = f(x; θ) — prediction from features x using parameters θ (here θ = threshold t)",
      "Training: θ* = argmin Σ loss(yᵢ, f(xᵢ; θ)) over training examples i",
      "Generalisation: what matters is E[loss] on unseen data from the same distribution, estimated on a held-out test set",
      "Mitchell: performance P at task T improves with experience E",
    ],
    code: `import numpy as np

# feature: exclamation count, label: 1 = spam
train = [(0,0),(5,1),(1,0),(4,1),(2,0),(6,1),(1,0),(3,1),(2,0),(7,1),
         (0,0),(4,0),(3,0),(5,1),(2,1),(6,1),(1,0),(4,1),(3,0),(8,1),
         (2,0),(5,1),(0,0),(7,1)]
test = [(0,0),(1,0),(2,0),(3,0),(2,0),(1,0),(4,1),(5,1),(3,1),(6,1),(4,0),(7,1)]

def accuracy(data, t):
    return np.mean([(x > t) == bool(y) for x, y in data])

best_t = max(np.arange(-0.5, 9, 1.0), key=lambda t: accuracy(train, t))  # midpoints
print(best_t, accuracy(train, best_t), accuracy(test, best_t))
# 3.5  0.875  0.833  <- the learned rule and its honest test score`,
    example: "Netflix recommendations, fraud detection, price prediction, medical image screening — all are the same shape: collect examples with known answers, fit a model, deploy it on new cases, monitor whether it still works as the world drifts.",
    mistakes: [
      "Judging a model by training accuracy: it can memorise. Always report performance on data the model never trained on.",
      "Thinking ML removes human judgement: humans still choose the task, features, labels, loss, and what 'good' means. Bad labels teach bad behaviour faithfully.",
      "Assuming more data always helps: more of the same biased or mislabelled data entrenches the bias. Quality and representativeness beat raw volume.",
      "Confusing correlation with causation: the model learns that exclamations predict spam, not that removing exclamations makes an email legitimate.",
    ],
    interview: [
      { q: "Define machine learning in one sentence, with the Mitchell T/E/P framing.", a: "A program learns if its performance P at task T improves with experience E — e.g. spam-classification accuracy (P) improving as it sees more labelled emails (E)." },
      { q: "Why can't you evaluate a model on its training data?", a: "Training optimises exactly that data, so the score is optimistically biased (memorisation/overfitting). Held-out test data estimates performance on unseen cases, which is what deployment cares about." },
    ],
    quiz: { q: "In the viz, threshold 3.5 has train accuracy 87.5% and test accuracy 83.3%. The test number is the one that matters because…", options: ["It is smaller", "It estimates performance on unseen emails, like deployment", "Test data is easier", "Training data is labelled wrong"], answer: 1, why: "Deployment means new emails. Held-out test accuracy estimates generalisation; train accuracy is inflated by fitting that very data." },
  },
  "ml-traditional-programming-vs-ml": {
    id: "ml-traditional-programming-vs-ml",
    aliases: [],
    tagline: "Traditional: human writes rules, computer applies them. ML: human supplies examples, computer writes the rules.",
    intuition: [
      "In traditional programming the flow is rules + data → answers: a developer studies the problem, encodes logic ('if exclamations > 3 and sender unknown, mark spam'), and the computer executes it exactly. This is perfect when rules are known, stable, and auditable — tax calculation, sorting, flight-booking logic. It breaks when nobody can articulate the rules (what exactly makes a face a face?) or the rules keep changing.",
      "ML flips the flow: data + answers → rules. You supply examples with known outcomes and an algorithm searches for a function that reproduces them and generalises. The 'program' you ship is the learned model. You trade explicit control for the ability to handle fuzzy, high-dimensional patterns — and you inherit new failure modes: biased data, silent degradation when the world shifts, and decisions that are hard to explain line by line.",
      "The viz shows the shift problem concretely. Everyone starts writing more excited emails (+1, +2, +3 exclamations across the board). The hand-written rule '> 3' decays from 90% to 60% accuracy and stays broken until a human notices and edits it. The ML model, retrained on fresh labelled mail, moves its threshold from 2.5 to 5.5 and holds 90% throughout. Retraining is the maintenance model of ML — but it only works if fresh labelled data keeps arriving.",
    ],
    dryRun: [
      "Setup: 20 test emails (10 legit, 10 spam). Hand rule: spam if exclamations > 3. ML model: threshold learned from 20 fresh training emails.",
      "Shift +0 (today's style): learned threshold 2.5. Rule accuracy 90%, retrained model 90%. Both fine.",
      "Shift +2 (everyone more excited): rule accuracy falls to 75% — legit mail now crosses the fixed line. Retrained threshold moves to 4.5, accuracy back to 90%.",
      "Shift +3: rule accuracy 60%, barely better than guessing. Retrained threshold 5.5, still 90%.",
      "Lesson: the rule encodes yesterday's world permanently; the model encodes it only until the next retrain. Neither is free — rules cost developer edits, models cost labelled data and monitoring.",
    ],
    math: [
      "Traditional: answers = program(rules, data) — logic is explicit and fixed until edited",
      "ML: model = learn(data, answers); answers = model(new data) — logic is inferred and refit on retraining",
      "Distribution shift: P_train(x, y) ≠ P_deploy(x, y) ⇒ yesterday's accuracy guarantees nothing",
      "Rule decay in viz: 90% → 90% → 75% → 60% as shift goes 0 → 3; retrained model holds 90%",
    ],
    code: `# Traditional: the rule is the program
def spam_rule(exclamations):
    return exclamations > 3          # fixed forever, until a human edits it

# ML: the threshold is learned from labelled examples, and relearned on shift
def learn_threshold(train):          # train = [(exclamations, is_spam), ...]
    candidates = [x + 0.5 for x in range(-1, 12)]
    return max(candidates,
               key=lambda t: sum((x > t) == bool(y) for x, y in train))

# After a +3 style shift, learn_threshold on fresh mail returns 5.5,
# while spam_rule still uses 3 and drops to 60% accuracy.`,
    example: "A bank's loan-eligibility checklist with legally mandated criteria: traditional rules (auditable, exact). Predicting which transactions are fraudulent among millions of shifting patterns: ML, retrained weekly, with rules as guardrails around it. Most production systems are hybrids.",
    mistakes: [
      "Using ML where a rule is known and exact: you add data dependence, opacity, and failure modes for zero benefit.",
      "Using hand rules for fuzzy perception problems (spam, speech, images): rule lists explode into thousands of brittle exceptions.",
      "Deploying a model and never retraining or monitoring: distribution shift silently rots accuracy, exactly like the fixed rule in the viz.",
      "Assuming the learned model 'understands' the domain: it reproduces statistical patterns in its training data, including their biases.",
    ],
    interview: [
      { q: "When would you choose traditional programming over ML?", a: "When the logic is known, stable, and must be exact/auditable — billing, tax, access control. ML wins when patterns are fuzzy, high-dimensional, or shifting and labelled examples exist." },
      { q: "What is distribution shift and how do you defend against it?", a: "Deployment data stops matching training data, so accuracy decays silently. Defences: monitor input/prediction distributions and outcomes, retrain on fresh labelled data, and keep rule-based guardrails for hard constraints." },
    ],
    quiz: { q: "After a +3 style shift, the hand rule drops to 60% while the retrained model holds 90%. The model's advantage comes from…", options: ["A bigger computer", "Refitting its threshold on fresh labelled examples", "Ignoring exclamations", "Memorising the test set"], answer: 1, why: "Retraining moves the learned threshold from 2.5 to 5.5, tracking the shifted distribution. The fixed rule cannot adapt." },
  },
  "ml-supervised-learning": {
    id: "ml-supervised-learning",
    aliases: [],
    tagline: "Learning from labelled examples — every training input arrives with its correct answer attached.",
    intuition: [
      "Supervised learning is learning with a teacher: the training set is pairs (x, y) — features and the correct label. The model adjusts until its predictions ŷ match y on training data, hoping the pattern generalises to new x. It splits into classification (y is a category: spam/not, cat/dog, fraud/legit) and regression (y is a number: price, temperature, demand). Most deployed ML is supervised, because 'predict the known-in-advance answer for new cases' is the most common business shape.",
      "The viz uses the simplest supervised classifier, k-nearest neighbours: store the labelled points, and classify a query by majority vote of its k closest training points. With the query at (5, 5) and k = 3, the neighbours are (6,4) at distance 1.41 (class 0), (3,5) at 2.00 (class 0), and (4,3) at 2.24 (class 0) — vote 3–0 for class 0; widening to k = 5 adds two class-1 points at 2.24, making it 3–2, still class 0. Slide the query right and the vote flips as class-1 neighbours take over. k controls smoothness: k = 1 copies the single nearest label (jagged, noise-sensitive); larger k averages over a wider region (smoother, can blur real boundaries).",
      "The price of supervision is labels: someone or something must produce correct answers for training examples, which is often the most expensive part of a project. Label quality caps model quality — a model trained on 90%-accurate labels cannot reliably beat that ceiling, and systematic label bias becomes model bias. Semi-supervised and self-supervised methods exist precisely to stretch scarce labels further.",
    ],
    dryRun: [
      "Training: 14 labelled points, 7 per class. Query at (5, 5), unknown label.",
      "Distances to nearest points: (6,4) class 0 at √2 ≈ 1.41; (3,5) class 0 at 2.00; then three points tied at √5 ≈ 2.24 — (4,3) class 0, (7,6) class 1, (4,7) class 1.",
      "k = 1: nearest is class 0 → predict 0. k = 3: votes 3 vs 0 → predict 0. k = 5: votes 3 vs 2 → predict 0 (the tied 2.24 points enter in data order).",
      "Slide query to x = 7: neighbours are now mostly class 1 → prediction flips to 1. The decision boundary is wherever the vote ties.",
      "Leave-one-out check (predict each training point from the other 13): k = 1 → 13/14 = 92.9%, k = 3 and k = 5 → 14/14 = 100%, k = 7 → 13/14. An honest estimate without a separate test set.",
    ],
    math: [
      "Training data: {(xᵢ, yᵢ)}ᵢ₌₁..ₙ; learn f: x → ŷ minimising Σ loss(yᵢ, f(xᵢ))",
      "Classification: y ∈ {0, 1, …, C−1}, loss often cross-entropy or 0–1 error",
      "Regression: y ∈ ℝ, loss often MSE = (1/n) Σ (yᵢ − ŷᵢ)²",
      "k-NN: ŷ = majority vote of labels of the k training points nearest to x (Euclidean distance here)",
    ],
    code: `from sklearn.neighbors import KNeighborsClassifier

X = [[2,3],[3,2],[2,4],[4,3],[3,5],[1,3],[6,4],      # class 0
     [7,8],[8,7],[6,8],[9,9],[7,6],[8,9],[4,7]]      # class 1
y = [0]*7 + [1]*7

model = KNeighborsClassifier(n_neighbors=3).fit(X, y)
print(model.predict([[5, 5]]))        # [0]  -- all 3 nearest neighbours are class 0
print(model.predict([[7, 5]]))        # [1]  -- vote flips near class 1
print(model.score(X, y))              # training score (optimistic!)`,
    example: "Email spam filters (labelled spam/ham), house-price models (past sales with prices), disease screening (scans with diagnoses), churn prediction (customers who did/didn't leave). In each case history provides (x, y) pairs and the model prices the future.",
    mistakes: [
      "Leaking the label into features (e.g. 'account closed date' to predict churn): training accuracy soars, deployment collapses because that feature won't exist at prediction time.",
      "Training on labels that don't match the deployment question — predicting clicks when you care about purchases teaches clickbait.",
      "Ignoring class imbalance: 99% accuracy by always predicting the majority class, while missing every fraud case that mattered.",
      "Evaluating on training data and believing it — use held-out test data or cross-validation (like the leave-one-out readout).",
    ],
    interview: [
      { q: "Classification vs regression — how do you decide which your problem is?", a: "By the label type: discrete categories → classification (metrics: accuracy/precision/recall/AUC); continuous quantity → regression (metrics: MSE/MAE/R²). Some problems can be framed either way; the business decision decides." },
      { q: "What makes supervised learning expensive in practice?", a: "Labels. Collecting accurate (x, y) pairs needs human annotation, sensors, or waiting for outcomes; label noise and bias cap achievable performance, so data quality work dominates model work." },
    ],
    quiz: { q: "Query (5,5), k=5: neighbours vote 3 for class 0 and 2 for class 1. k-NN predicts…", options: ["Class 1", "Class 0", "It abstains", "The average, 0.4"], answer: 1, why: "Majority vote: 3 of 5 neighbours are class 0, so the prediction is class 0." },
  },
  "ml-unsupervised-learning": {
    id: "ml-unsupervised-learning",
    aliases: [],
    tagline: "Finding structure in unlabelled data — groups, patterns, and anomalies nobody annotated.",
    intuition: [
      "Unsupervised learning gets only inputs x, no answers y. The task is to discover structure: clustering (which points group together?), dimensionality reduction (what are the main axes of variation?), anomaly detection (which points don't fit?), association rules (what co-occurs?). There is no accuracy score against ground truth, because there is no ground truth — you judge by whether the structure is stable, interpretable, and useful downstream.",
      "The viz runs k-means on 18 unlabelled points that secretly form 3 groups. k-means alternates: assign each point to its nearest centroid, move centroids to their groups' means, repeat until stable. At k = 3 it recovers the groups exactly — sizes 6/6/6, centroids at (2,2), (8,3), (5,8), inertia (total within-cluster squared distance) 15.0. At k = 2 two real groups are merged (inertia 117.0); at k = 4 and 5 it starts splitting real groups (inertia 13.5, 10.5). Inertia always decreases with k, so the signal is the elbow: the huge drop 117 → 15, then small gains.",
      "Because there are no labels, unsupervised results need extra scepticism: clusters depend on feature scaling, distance choice, and k, and k-means happily partitions pure noise into 'clusters'. Validate with stability checks (do the same groups appear on resampled data?), silhouette scores, and above all by whether the groups mean something in the domain.",
    ],
    dryRun: [
      "18 points, no labels. Run k-means with k = 3, centroids initialised at three spread-out points.",
      "Assign each point to nearest centroid, recompute centroids as group means, repeat. It converges to centroids (2,2), (8,3), (5,8) with 6 points each.",
      "Inertia at k = 3: each group contributes 5.0 (six points at squared distances 1,1,1,1,0.5,0.5), total 15.0.",
      "k = 2: inertia 117.0 — two true groups forced together, points far from their centroid. k = 4: 13.5; k = 5: 10.5 — splitting real groups for tiny gains.",
      "Elbow reading: 117 → 15 is the structure; 15 → 13.5 → 10.5 is over-splitting. Choose k = 3.",
    ],
    math: [
      "k-means objective: minimise inertia J = Σᵢ ‖xᵢ − μ_{c(i)}‖² over assignments c(i) and centroids μ",
      "Lloyd's algorithm: assign to nearest centroid → update μ = mean of assigned points → repeat (J never increases)",
      "No labels ⇒ no accuracy; use inertia/elbow, silhouette, stability, domain sense",
      "Distance-based ⇒ feature scaling matters: a feature measured in thousands dominates one in [0,1]",
    ],
    code: `from sklearn.cluster import KMeans
import numpy as np

centers = [(2, 2), (8, 3), (5, 8)]
offsets = [(-1,0),(0,1),(1,0),(0,-1),(-0.5,0.5),(0.5,-0.5)]
X = np.array([[cx+dx, cy+dy] for cx, cy in centers for dx, dy in offsets])

for k in [2, 3, 4, 5]:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(k, round(km.inertia_, 1))   # 117.0  15.0  13.5  10.5 -> elbow at k=3`,
    example: "Customer segmentation (group buyers by behaviour, then design offers per segment), document topic discovery, anomaly detection in transactions, compressing images by colour palette (k-means on pixels). Often a first step before supervised modelling.",
    mistakes: [
      "Choosing k by inertia alone: inertia always falls with k (at k = n it is 0). Use the elbow, silhouette, or downstream usefulness.",
      "Forgetting to scale features: Euclidean distance lets the largest-magnitude feature dictate the clusters.",
      "Treating discovered clusters as real categories without validation — k-means partitions even uniform noise.",
      "Expecting cluster IDs to mean something: 'cluster 2' is arbitrary; meaning comes from profiling the members afterwards.",
    ],
    interview: [
      { q: "How do you evaluate clustering with no ground-truth labels?", a: "Internal metrics (silhouette, Davies–Bouldin), elbow on inertia, stability under resampling/seeds, and domain validation — do the groups differ on variables that matter and drive different actions?" },
      { q: "Supervised vs unsupervised — one-line difference and an example each?", a: "Supervised learns x→y from labelled pairs (spam filter); unsupervised finds structure in x alone (customer segmentation). Semi-supervised mixes a few labels with much unlabelled data." },
    ],
    quiz: { q: "Inertia by k: k=2 → 117, k=3 → 15, k=4 → 13.5, k=5 → 10.5. The elbow method picks…", options: ["k = 2", "k = 3", "k = 5, lowest inertia", "k = 18"], answer: 1, why: "The dramatic drop ends at k=3; beyond it, extra clusters only shave inertia slightly by splitting real groups." },
  },
  "ml-regression-vs-classification": {
    id: "ml-regression-vs-classification",
    aliases: [],
    tagline: "Same data, two questions: 'how much?' is regression, 'which category?' is classification.",
    intuition: [
      "The split is about the output type. Regression predicts a continuous number — price, temperature, demand, time-to-failure — and is scored by how far off the number is (MSE, MAE). Classification predicts a discrete label — spam/not, which digit, buy/won't-buy — and is scored by correctness and its trade-offs (accuracy, precision, recall). The algorithms overlap (trees, neural nets do both); the loss function and metrics are what change.",
      "The viz uses one dataset both ways: 8 houses, size (x) vs price in ₹ lakh (y). As regression, least squares fits price = 10.67·size + 12.0 with MSE 5.67, predicting ₹108 lakh at size 9. As classification, define premium = price > 60 (4 premium, 4 standard) and the rule 'premium if size > 4.5' is 100% accurate on these 8. Note what classification threw away: a ₹63 lakh and a ₹98 lakh house are both just 'premium' — magnitude information is gone, which is fine if the decision is binary, wasteful if you need the amount.",
      "Framing is a modelling choice with consequences. Predicting 'will it rain?' (classification) vs 'how many mm?' (regression) leads to different data needs and different errors: classification errors are discrete and asymmetric (missing fraud ≠ false alarm), regression errors scale with distance. A common hybrid: regress a score/probability, then threshold it into a class — logistic regression is exactly that, which is why its name confuses everyone.",
    ],
    dryRun: [
      "Data (size, price): (1,22) (2,35) (3,41) (4,58) (5,63) (6,79) (7,84) (8,98). Means: x̄ = 4.5, ȳ = 60.",
      "Regression: slope = Σ(x−x̄)(y−ȳ)/Σ(x−x̄)² = 448/42 ≈ 10.67; intercept = 60 − 10.67×4.5 = 12.0. Line: price = 10.67·size + 12.",
      "Residuals give MSE = 5.67 (RMSE ≈ 2.38 lakh). Prediction at size 9: 10.67×9 + 12 = ₹108 lakh.",
      "Classification: premium = price > 60 → labels 0,0,0,0,1,1,1,1. Rule size > 4.5 → 8/8 correct, accuracy 100%.",
      "Move the threshold to 3.5 or 5.5 in the viz: accuracy drops to 87.5% (7/8). The classification boundary is a choice; the regression line is a fit.",
    ],
    math: [
      "Regression: ŷ ∈ ℝ, minimise MSE = (1/n) Σ (yᵢ − ŷᵢ)² (or MAE for robustness)",
      "Classification: ŷ ∈ {0,…,C−1}, minimise cross-entropy / maximise accuracy, precision, recall, AUC",
      "Thresholding a score: class = 1 if score > t — t trades precision against recall",
      "Logistic regression: regresses log-odds, outputs P(y=1|x), classified by threshold (usually 0.5)",
    ],
    code: `from sklearn.linear_model import LinearRegression, LogisticRegression

X = [[1],[2],[3],[4],[5],[6],[7],[8]]          # house size
price = [22,35,41,58,63,79,84,98]              # Rs lakh (regression target)
premium = [1 if p > 60 else 0 for p in price]   # class label

reg = LinearRegression().fit(X, price)
print(reg.coef_, reg.intercept_, reg.predict([[9]]))   # [10.67] 12.0 [108.]

clf = LogisticRegression().fit(X, premium)
print(clf.predict([[9]]), clf.predict_proba([[9]]))    # [1] [[~0, ~1]]`,
    example: "Credit: regress expected loss amount vs classify default/no-default. Weather: regress rainfall mm vs classify rain/no-rain. Churn: classify churn, but regress customer lifetime value to decide whom to save. The decision you must make dictates the framing.",
    mistakes: [
      "Reporting accuracy for a regression or MSE for a classification — metrics must match the output type.",
      "Dichotomising a continuous target without need: binning price into premium/standard discards information and makes near-boundary cases arbitrary.",
      "Treating predicted probabilities as hard classes at 0.5 by default: the threshold should reflect error costs (fraud, medical screening).",
      "Assuming classification needs different algorithms entirely: trees, k-NN, and neural nets do both — only the head/loss changes.",
    ],
    interview: [
      { q: "Your target is 'days until a machine fails'. Regression or classification?", a: "Regression (continuous), or survival analysis if censoring exists. Could bin into 'fails within 30 days' classification if the maintenance decision is binary — framing follows the decision." },
      { q: "Why is logistic regression called regression if it classifies?", a: "It regresses the log-odds of the positive class as a linear function, outputs a probability via sigmoid, and classification happens by thresholding that probability." },
    ],
    quiz: { q: "Predicting house price in rupees is regression; predicting premium vs standard is classification. The deciding factor is…", options: ["Dataset size", "Whether the output is a continuous number or a discrete label", "The algorithm used", "Number of features"], answer: 1, why: "Output type defines the task, the loss, and the metrics — continuous → regression, categorical → classification." },
  },
};

Object.assign(CONTENT25, {
  "ai-what-is-artificial-intelligence": {
    id: "ai-what-is-artificial-intelligence",
    aliases: [],
    tagline: "Building agents that perceive their environment and act to maximise a performance measure.",
    intuition: [
      "AI is the broader field of making machines behave intelligently — perceiving, reasoning, planning, learning, acting. The unifying frame (Russell & Norvig) is the rational agent: an agent perceives its environment through sensors, acts through actuators, and is judged by a performance measure. A thermostat, a chess engine, a self-driving car, and ChatGPT are all agents in this sense; they differ in environment complexity and how the action-choosing function is built — hand-coded rules, search, or learned models.",
      "The viz is the textbook vacuum-cleaner world: a 5×5 grid, 8 dirt cells, an agent that senses dirt and moves/sucks. Its policy is greedy — always head to the nearest dirt — and its score is cleaned − 0.1·steps, rewarding cleanliness but penalising dithering. It cleans all 8 cells in 17 steps for a score of 8 − 1.7 = 6.3. No learning happens here: the intelligence is in the policy design. Change the performance measure (say, penalise steps more) and the 'right' behaviour changes — specifying what counts as good is a human decision AI cannot make for you.",
      "Historically AI cycles between paradigms: symbolic AI (logic, expert systems, search — 1950s–80s), statistical ML (1990s–2010s), deep learning (2012–), and now foundation models/agents. Each wave solved problems the previous couldn't and hit its own wall. Modern practice is hybrid: learned perception + search/planning + rules/guardrails, assembled into agents that use tools.",
    ],
    dryRun: [
      "World: 5×5 grid, dirt at 8 cells, agent starts at (0,0). Policy: move toward nearest dirt (Manhattan distance), suck when on dirt. Score = cleaned − 0.1·steps.",
      "Step 1: move to (0,1), suck → cleaned 1. Step 2: (1,1), suck → 2. Steps 3–4: via (2,1) to (2,2), suck → 3.",
      "Steps 5–6: via (3,2) to (4,2), suck → 4. Steps 7–8: via (4,3) to (4,4), suck → 5. Step 9: (3,4), suck → 6.",
      "Steps 10–12: via (2,4), (1,4) to (1,3), suck → 7. Steps 13–17: across and down to (3,0), suck → 8. All clean.",
      "Final: 8 cleaned, 17 steps, score 8 − 0.1×17 = 6.3. A smarter route (better than greedy-nearest) could shave steps — that optimisation is planning/search.",
    ],
    math: [
      "Agent: perceives percepts p, acts a = f(percept history); judged by performance measure over the environment",
      "Rational agent: chooses actions maximising expected performance given its knowledge — not omniscience",
      "PEAS: define Performance, Environment, Actuators, Sensors before building anything",
      "Vacuum score here: cleaned − 0.1·steps; greedy policy reaches 6.3 (8 cells, 17 steps)",
    ],
    code: `# A minimal rational agent: perceive -> decide -> act
dirt = {(0,1),(1,3),(2,2),(3,0),(3,4),(4,2),(1,1),(4,4)}
pos, steps, cleaned = (0, 0), 0, 0

while dirt:
    if pos in dirt:                       # percept: dirt here
        dirt.remove(pos); cleaned += 1    # action: suck
        continue
    tx, ty = min(dirt, key=lambda p: (abs(p[0]-pos[0]) + abs(p[1]-pos[1]), p[1], p[0]))
    if tx != pos[0]:
        pos = (pos[0] + (1 if tx > pos[0] else -1), pos[1])
    else:
        pos = (pos[0], pos[1] + (1 if ty > pos[1] else -1))
    steps += 1                            # action: move

print(cleaned, steps, cleaned - 0.1 * steps)   # 8 17 6.3`,
    example: "Google Maps routing (search over road graphs), spam filters (learned classification), warehouse robots (perception + planning + control), LLM agents booking and coding via tools. All fit perceive → decide → act, scored by some measure.",
    mistakes: [
      "Equating AI with ML or with LLMs: search, planning, logic, and robotics are AI too, and often the right tool.",
      "Skipping the performance measure: without an explicit score, 'intelligent behaviour' is unfalsifiable and optimisation targets the wrong thing (reward hacking).",
      "Anthropomorphising: fluent output ≠ understanding or goals; the agent optimises its measure, nothing more.",
      "Ignoring environment properties (observable? deterministic? static?): they decide which methods can work at all.",
    ],
    interview: [
      { q: "Define AI via the rational-agent frame and give a PEAS spec for a taxi agent.", a: "An agent perceives and acts to maximise expected performance. Taxi PEAS: Performance = safety, speed, legality, comfort, profit; Environment = roads, traffic, pedestrians; Actuators = steering, accelerator, brake, signals; Sensors = cameras, lidar, GPS, speedometer." },
      { q: "How is AI different from ML?", a: "AI is the goal (intelligent behaviour by any means — search, logic, learning); ML is one method family within AI that improves from data. All ML is AI; not all AI is ML." },
    ],
    quiz: { q: "The vacuum agent cleans 8 cells in 17 steps with score = cleaned − 0.1·steps. Its score is…", options: ["8.0", "6.3", "−9", "25"], answer: 1, why: "8 − 0.1×17 = 8 − 1.7 = 6.3. The measure rewards cleaning and penalises wasted motion." },
  },
  "ai-ai-vs-ml-vs-deep-learning-vs-generative-ai": {
    id: "ai-ai-vs-ml-vs-deep-learning-vs-generative-ai",
    aliases: [],
    tagline: "Nested sets: GenAI ⊂ deep learning ⊂ machine learning ⊂ AI. Every GenAI system is all four; not vice versa.",
    intuition: [
      "Artificial Intelligence is the outermost set: any technique making machines act intelligently — search, logic, planning, learning. Machine Learning is the subset that improves from data rather than explicit rules. Deep Learning is the subset of ML using many-layer neural networks that learn their own feature representations from raw input. Generative AI is (mostly) the subset of deep learning that creates new content — text, images, audio, code — by modelling the distribution of its training data and sampling from it.",
      "Classify the viz tasks and the nesting clicks. A chess engine using minimax search: AI, not ML (nothing learned). A learned spam filter or random-forest churn model: ML, not deep. A CNN image classifier or Whisper transcription: deep learning, but discriminative — it labels given input rather than generating new content. ChatGPT writing a poem or a diffusion model painting: generative AI, hence also deep learning, ML, and AI. The common interview trap is treating the four terms as siblings or synonyms; they are layers.",
      "The layers also mark what each era automated. Classical AI: humans encode knowledge. ML: humans engineer features, algorithm fits the mapping. Deep learning: algorithm learns features too, given enough data and compute. GenAI/foundation models: one pretrained model adapts to many tasks via prompting/fine-tuning, shifting work from training models to steering them.",
    ],
    dryRun: [
      "Task: chess engine (minimax search). Learns from data? No → AI only. Layer 0.",
      "Task: random-forest churn model. Learns from labelled data, no neural net → ML (and AI). Layer 1.",
      "Task: CNN image classifier. Many-layer neural net learning features, output is a label → deep learning (and ML, AI). Layer 2.",
      "Task: diffusion image generator. Deep model sampling new images from a learned distribution → generative AI (and DL, ML, AI). Layer 3.",
      "Rule of thumb: ask in order — intelligent behaviour? learned from data? deep neural net? creates new content? Each 'yes' goes one layer deeper; first 'no' stops.",
    ],
    math: [
      "GenAI ⊂ Deep Learning ⊂ Machine Learning ⊂ Artificial Intelligence",
      "Discriminative model: learns P(y|x) — label given input (classifier)",
      "Generative model: learns P(x) or P(x|prompt) — can sample new x (text, image, audio)",
      "Deep = representation learning: features are learned layer by layer, not hand-engineered",
    ],
    code: `def classify(learns_from_data, deep_neural_net, generates_content):
    layer = "AI"
    if learns_from_data:
        layer = "ML"
        if deep_neural_net:
            layer = "Deep Learning"
            if generates_content:
                layer = "Generative AI"
    return layer

print(classify(False, False, False))  # AI              (chess search)
print(classify(True,  False, False))  # ML              (random forest)
print(classify(True,  True,  False))  # Deep Learning   (CNN classifier)
print(classify(True,  True,  True))   # Generative AI   (LLM / diffusion)`,
    example: "A hospital system might use all layers at once: rule-based triage logic (AI), a gradient-boosting risk score (ML), a CNN reading X-rays (DL), and an LLM drafting discharge summaries (GenAI) — each layer where it fits, with human oversight.",
    mistakes: [
      "Calling every ML model 'AI' in a way that implies general intelligence — or every AI system 'ML' when it is rules/search.",
      "Calling a classifier 'generative' because it outputs text labels: generation means synthesising new content from a learned distribution.",
      "Assuming deeper layer = always better: a random forest often beats a neural net on small tabular data, cheaper and more interpretable.",
      "Forgetting non-deep generative models exist historically (n-gram LMs, HMMs) — today's GenAI is deep, the concept is older.",
    ],
    interview: [
      { q: "Place these: expert system, logistic regression, ResNet, GPT. Justify each.", a: "Expert system: AI only (hand-coded rules). Logistic regression: ML, not deep (linear model, hand-made features). ResNet: deep learning, discriminative. GPT: generative AI (deep, autoregressive sampling of new text)." },
      { q: "Discriminative vs generative models — difference and one example each?", a: "Discriminative learns P(y|x), the boundary between classes (logistic regression, CNN classifier). Generative learns the data distribution P(x) (or conditional), so it can sample new examples (diffusion, LLM) and also classify via likelihood." },
    ],
    quiz: { q: "A CNN that labels X-rays as normal/abnormal is best classified as…", options: ["Generative AI", "Deep learning (discriminative)", "AI but not ML", "Not AI at all"], answer: 1, why: "It is a many-layer neural net learned from data, but it labels given input rather than generating new content — DL, not GenAI." },
  },
  "ai-narrow-ai-vs-general-ai": {
    id: "ai-narrow-ai-vs-general-ai",
    aliases: [],
    tagline: "Narrow AI is superhuman at one task and helpless at the next. General AI — flexible across tasks — does not exist yet.",
    intuition: [
      "Narrow (weak) AI is engineered or trained for a specific task distribution: translate French, recognise faces, play Go, predict churn. Within that distribution it can be superhuman — AlphaGo, modern speech recognition, protein folding. Step outside it and performance collapses, often silently: the Go champion cannot play checkers, the face recogniser cannot tell you what a face is. Every AI system deployed today, including LLMs, is narrow in this sense — LLMs are unusually broad narrow systems, trained on text (and increasingly other modalities) with impressive transfer, but still brittle outside their training distribution and without grounded, persistent agency.",
      "General AI (AGI) would match human flexibility: learn a new task from a few examples or instructions, transfer knowledge across domains, reason about novel situations, and improve itself over time. The viz models the trade-off: as specialization s goes 0 → 1, the specialist's accuracy on its one task rises 70% → 98%, but on each other task falls 60% → 5%; averaged over 10 tasks it drops from 61.0% to 14.3%, far below a hypothetical generalist holding 72% everywhere. Breadth vs depth is the core tension current architectures have not resolved.",
      "Why it matters practically: claims about a system must be scoped to its tested distribution. A model with 95% benchmark accuracy may fail on your data, your language, your edge cases. Evaluation should probe transfer and brittleness, not just headline scores — and 'the demo worked' is evidence about the demo distribution only.",
    ],
    dryRun: [
      "Model: specialist accuracy on its task = 70 + 28s; on each of 9 other tasks = 60 − 55s²; generalist = 72% on all 10.",
      "s = 0 (unspecialized): task 70%, others 60%, average (70 + 9×60)/10 = 61.0%.",
      "s = 0.5: task 84%, others 60 − 55×0.25 = 46.25%, average (84 + 9×46.25)/10 = 50.0%.",
      "s = 1 (pure specialist): task 98%, others 5%, average (98 + 45)/10 = 14.3%. Superhuman here, useless elsewhere.",
      "The generalist's flat 72% average beats every specialization level in this model — that breadth is exactly what AGI would add, and what no current system has.",
    ],
    math: [
      "Narrow AI: high performance on a fixed task distribution D; no guarantee outside D",
      "AGI: human-level performance across a wide range of cognitive tasks, with fast transfer to new ones",
      "Viz model: A_task(s) = 70 + 28s, A_other(s) = 60 − 55s², avg(s) = (A_task + 9·A_other)/10",
      "Distribution shift is the practical face of narrowness: accuracy is a property of (model, distribution), not the model alone",
    ],
    code: `def specialist(s):                      # s = specialization in [0, 1]
    task = 70 + 28 * s                  # accuracy on its one task
    other = 60 - 55 * s * s             # accuracy on each other task
    return task, other, (task + 9 * other) / 10

for s in [0, 0.25, 0.5, 0.75, 1.0]:
    t, o, avg = specialist(s)
    print(s, f"task {t:.0f}%  other {o:.0f}%  avg {avg:.1f}%")
# generalist benchmark: 72% on every task -> 72% average, beats all s`,
    example: "Deep Blue beat Kasparov at chess and could do nothing else. A modern LLM writes code, poetry, and summaries — much broader — yet still fails at reliable multi-step arithmetic, novel physical reasoning, and tasks far from its training text. Broad narrow AI is still narrow.",
    mistakes: [
      "Inferring general competence from one benchmark or demo: performance is distribution-scoped.",
      "Calling current LLMs AGI (or dismissing them as 'just autocomplete'): both miss the measured reality of broad-but-brittle transfer.",
      "Deploying a narrow model outside its validated distribution without re-evaluation — the classic silent-failure setup.",
      "Confusing superhuman narrow performance with understanding: AlphaGo's moves were brilliant and entirely Go-bound.",
    ],
    interview: [
      { q: "Is ChatGPT narrow or general AI? Argue both sides briefly.", a: "Narrow by the standard definition: trained on text distributions, brittle outside them, no persistent goals or grounded world model. But unusually broad — transfer across many language tasks via in-context learning is a step toward generality that earlier narrow systems lacked." },
      { q: "What would count as evidence of AGI?", a: "Sustained human-level performance across diverse, novel tasks with few-example learning and cross-domain transfer, evaluated on held-out task families — not a single benchmark, which narrow systems routinely saturate." },
    ],
    quiz: { q: "At full specialization (s=1) the viz specialist averages 14.3% over 10 tasks despite 98% on its own task. This illustrates…", options: ["Specialists are always bad", "Narrow AI: excellence inside its distribution, collapse outside it", "Averaging is unfair", "Generalists exist today"], answer: 1, why: "9 other tasks at 5% drag the average to (98+45)/10 = 14.3%. Narrow systems do not transfer." },
  },
  "ai-classical-ai-search-bfs-dfs": {
    id: "ai-classical-ai-search-bfs-dfs",
    aliases: [],
    tagline: "Exploring a state space systematically: BFS spreads level by level (queue), DFS dives deep first (stack).",
    intuition: [
      "Classical AI search treats problem-solving as finding a path through a graph of states: nodes are states, edges are actions, one node is the start, some are goals. Route-finding, puzzle-solving, planning, and game trees all fit. The two foundational strategies differ only in frontier discipline: breadth-first search (BFS) expands the shallowest node first using a FIFO queue; depth-first search (DFS) expands the deepest node first using a LIFO stack (or recursion).",
      "On the viz graph (A→B,C; B→D,E; C→F; E→G; F→G; goal G): BFS visits A, B, C, D, E, F, G — all 7 nodes, level by level — and finds path A→B→E→G (3 edges, optimal: BFS guarantees the shallowest goal, hence shortest path in unweighted graphs). DFS dives A, B, D, then backtracks to E and reaches G in 5 expansions, same path here by luck. DFS uses memory proportional to depth; BFS memory grows with the frontier width, exponential in depth for branching graphs — the classic time/space/completeness trade-off.",
      "Both are uninformed (blind) search: they use no knowledge about where the goal lies. That is their weakness — BFS explores everything shallower than the goal — and the motivation for informed search (A*, greedy best-first) that uses a heuristic to head toward the goal. Iterative deepening DFS gets BFS's optimality with DFS's memory by re-running depth-limited DFS with increasing limits.",
    ],
    dryRun: [
      "Graph: A→{B,C}, B→{D,E}, C→{F}, D→{}, E→{G}, F→{G}. Start A, goal G.",
      "BFS (queue): expand A → frontier [B,C]. Expand B → [C,D,E]. Expand C → [D,E,F]. Expand D → [E,F]. Expand E → [F,G]. Expand F → [G]. Expand G: goal. Order A B C D E F G, 7 expansions.",
      "BFS parent pointers: G←E←B←A, path A→B→E→G, length 3 — provably shortest (unweighted).",
      "DFS (stack): expand A, push C,B. Expand B, push E,D. Expand D (dead end). Expand E, push G. Expand G: goal. Order A B D E G, 5 expansions.",
      "Same path here, but DFS found it by luck of ordering: it guarantees neither shortest path nor (in infinite graphs) termination, while BFS guarantees both at memory cost.",
    ],
    math: [
      "BFS: FIFO queue; complete, optimal for unweighted graphs; time/space O(b^d), b = branching, d = goal depth",
      "DFS: LIFO stack/recursion; space O(b·m), m = max depth; not optimal; incomplete on infinite branches without cycle checks",
      "Visited set prevents re-expansion: graph search vs tree search (tree search can loop forever on cycles)",
      "Iterative deepening: DFS with depth limit 0,1,2,… — BFS optimality + DFS memory, ~b/(b−1)× node overhead",
    ],
    code: `from collections import deque

graph = {"A": ["B","C"], "B": ["D","E"], "C": ["F"],
         "D": [], "E": ["G"], "F": ["G"], "G": []}

def bfs(start, goal):
    queue, seen, parent = deque([start]), {start}, {start: None}
    order = []
    while queue:
        n = queue.popleft(); order.append(n)      # FIFO: shallowest first
        if n == goal: break
        for m in graph[n]:
            if m not in seen:
                seen.add(m); parent[m] = n; queue.append(m)
    return order, parent

def dfs(start, goal):
    stack, seen, parent, order = [start], set(), {start: None}, []
    while stack:
        n = stack.pop()                            # LIFO: deepest first
        if n in seen: continue
        seen.add(n); order.append(n)
        if n == goal: break
        for m in reversed(graph[n]):
            if m not in seen:
                parent[m] = n; stack.append(m)
    return order, parent

print(bfs("A", "G")[0])   # ['A','B','C','D','E','F','G']
print(dfs("A", "G")[0])   # ['A','B','D','E','G']`,
    example: "BFS: shortest path in unweighted networks, level-order traversal, web crawling by depth, finding connected components. DFS: topological sort, cycle detection, maze solving, backtracking solvers (Sudoku, N-queens), compiler analysis.",
    mistakes: [
      "Forgetting the visited set on graphs with cycles: tree-search DFS loops forever, BFS re-expands exponentially.",
      "Expecting DFS to find shortest paths: it returns the first path found, however long.",
      "Using BFS on huge branching spaces without considering frontier memory — it can exhaust RAM long before time.",
      "Marking visited at expansion vs generation inconsistently, causing duplicate frontier entries and wrong parent paths.",
    ],
    interview: [
      { q: "BFS vs DFS: completeness, optimality, time, space?", a: "BFS: complete and optimal (unweighted), O(b^d) time and space. DFS: space O(bm), time O(b^m), not optimal, incomplete on infinite depth. Iterative deepening combines BFS optimality with DFS space." },
      { q: "Why does BFS guarantee the shortest path in an unweighted graph?", a: "It expands nodes in non-decreasing depth order, so the first time the goal is reached, every unexplored path is at least as long. With weighted edges this breaks — use Dijkstra/A*." },
    ],
    quiz: { q: "On the viz graph, BFS expands 7 nodes and DFS 5, both finding A→B→E→G. BFS's guarantee that DFS lacks is…", options: ["Lower memory", "Shortest path in unweighted graphs", "Faster always", "No visited set needed"], answer: 1, why: "BFS expands by increasing depth, so its first goal path is shortest. DFS may return a longer path and uses less memory instead." },
  },
  "ai-a-search-heuristic": {
    id: "ai-a-search-heuristic",
    aliases: [],
    tagline: "Best-first search guided by f(n) = g(n) + h(n): cost so far plus estimated cost to go.",
    intuition: [
      "A* fixes blind search's waste by ranking frontier nodes with f(n) = g(n) + h(n): g is the exact cost from start to n, h is a heuristic estimate of the remaining cost to the goal. Expand the lowest f first. If h is admissible — never overestimates the true remaining cost — A* is optimal: the first time it expands the goal, that path is a cheapest one. Manhattan distance on a 4-connected grid is admissible because each step changes it by at most 1 and costs 1.",
      "The viz grid (10×7, obstacles, start left-middle, goal right-middle, optimal path 13 steps) shows the weight w in f = g + w·h controlling greediness. w = 0 is Dijkstra: expands 61 nodes, optimal but blind. w = 1 is textbook A*: 31 expansions, still optimal 13. w = 1.5–2 (weighted A*): 18 then 16 expansions, path still 13 here — but optimality is no longer guaranteed in general; weighted A* bounds suboptimality by factor w. That trade — bounded suboptimality for large speedups — is standard in games and robotics.",
      "Heuristic quality is everything: h = 0 degenerates to Dijkstra; a perfect h walks straight to the goal expanding only path nodes. Good heuristics come from relaxed problems (ignore obstacles → Manhattan; ignore other tiles → pattern databases). Consistency (h(n) ≤ cost(n,n') + h(n')) additionally ensures no node needs re-expansion. Inadmissible heuristics (overestimates) break optimality but may still be worth it when speed matters more than the last few percent of path cost.",
    ],
    dryRun: [
      "Grid 10×7, start (0,3), goal (9,3), obstacles form two walls with gaps. Manhattan h(start) = 9, but walls force detours: optimal cost is 13.",
      "w = 0 (Dijkstra, f = g): expands in rings of equal cost — 61 nodes expanded, path cost 13. Optimal, wasteful.",
      "w = 1 (A*, f = g + h): frontier biased toward the goal — 31 expansions, path cost 13. Same optimum, half the work.",
      "w = 1.5: 18 expansions, cost 13. w = 2: 16 expansions, cost 13 on this grid — lucky; in general weighted A* only guarantees cost ≤ w × optimal.",
      "Reading: the heuristic's job is to not waste expansions away from the goal. Admissibility (h ≤ true cost) is the price of the optimality guarantee.",
    ],
    math: [
      "f(n) = g(n) + h(n): estimated total path cost through n; expand min-f frontier node",
      "Admissible: h(n) ≤ h*(n) ∀n ⇒ A* optimal (tree search; graph search also needs consistency)",
      "Consistent: h(n) ≤ c(n,n') + h(n') ⇒ f non-decreasing along any path, no re-expansions",
      "Weighted A*: f = g + w·h, w > 1 ⇒ faster, solution cost ≤ w × optimal; w = 0 ⇒ Dijkstra, h only ⇒ greedy best-first",
    ],
    code: `import heapq

W, H = 10, 7
obs = {(3,1),(3,2),(3,3),(6,3),(6,4),(6,5),(5,5)}
start, goal = (0, 3), (9, 3)
h = lambda p: abs(p[0]-goal[0]) + abs(p[1]-goal[1])   # Manhattan, admissible

def astar(w=1.0):
    open_heap = [(w*h(start), 0, start)]
    g, closed, expanded = {start: 0}, set(), 0
    while open_heap:
        f, gc, p = heapq.heappop(open_heap)
        if p in closed: continue
        closed.add(p); expanded += 1
        if p == goal: break
        for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            q = (p[0]+dx, p[1]+dy)
            if 0 <= q[0] < W and 0 <= q[1] < H and q not in obs and q not in closed:
                if gc + 1 < g.get(q, 10**9):
                    g[q] = gc + 1
                    heapq.heappush(open_heap, (gc + 1 + w*h(q), gc + 1, q))
    return expanded, g[goal]

for w in [0, 0.5, 1, 1.5, 2]:
    print(w, astar(w))   # (61,13) (54,13) (31,13) (18,13) (16,13)`,
    example: "Game pathfinding (grid A* is the industry default), robot motion planning, route planning with admissible geographic heuristics, puzzle solvers (15-puzzle with Manhattan + linear conflict), and as the backbone of weighted variants in navigation systems.",
    mistakes: [
      "Using an inadmissible heuristic while claiming optimality: overestimating h can make A* return suboptimal paths.",
      "Euclidean distance on a 4-connected grid is admissible but weaker than Manhattan; diagonal movement needs octile distance — match h to the movement model.",
      "Forgetting the closed set / g-score updates: a node first reached expensively may later be reached cheaply; stale heap entries must be skipped.",
      "Ignoring memory: A* stores the frontier; on huge spaces IDA*/SMA* trade time for bounded memory.",
    ],
    interview: [
      { q: "Prove sketch: why is A* with admissible h optimal?", a: "Suppose it returned a suboptimal goal path of cost C > C*. Some node n on an optimal path was in the frontier with f(n) = g(n)+h(n) ≤ C* < C, so A* would have expanded n before the goal — contradiction. Hence first goal expansion is optimal." },
      { q: "Dijkstra, greedy best-first, and A* — how do they relate?", a: "All are best-first with different f: Dijkstra f=g (optimal, blind), greedy f=h (fast, suboptimal, incomplete-ish), A* f=g+h (optimal with admissible h, guided). Weighted A* interpolates toward greedy." },
    ],
    quiz: { q: "w=0 expands 61 nodes, w=1 expands 31, both with path cost 13. Increasing w beyond 1…", options: ["Keeps optimality guaranteed and expands more", "Expands fewer nodes but optimality is no longer guaranteed (bounded by w×optimal)", "Makes h admissible", "Turns A* into BFS"], answer: 1, why: "Weighted A* (w>1) is greedier: fewer expansions, solution within w×optimal, but not guaranteed optimal." },
  },
});
