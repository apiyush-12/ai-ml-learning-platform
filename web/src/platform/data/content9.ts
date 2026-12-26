// Batch 9 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT9: Record<string, ConceptContent> = {
  "ml-stacking-blending": {
    id: "ml-stacking-blending",
    aliases: ["ml-voting-classifier"],
    tagline: "Let diverse models vote — or better, train a meta-learner on their out-of-fold predictions to learn whom to trust, when.",
    intuition: [
      "Voting is the simplest ensemble: several models predict, majority (hard voting) or averaged probabilities (soft voting) decide. It works when models make different mistakes — a linear model, a tree ensemble, and KNN disagree in useful ways. Blending learns fixed weights for that average on a holdout set. Stacking goes one level deeper: a meta-learner (often logistic regression or ridge) is trained on the base models' predictions as features, so it can learn 'trust the forest when it is confident, trust logistic regression otherwise'.",
      "The critical detail is out-of-fold (OOF) predictions. If the meta-learner trains on predictions the base models made on their own training data, the most overfit base model looks perfect and gets all the weight — then collapses on new data. So base models are cross-validated: each row's meta-features come from a model that never saw that row. At prediction time, base models retrained on all data (or the fold models averaged) feed the meta-learner.",
      "Drag the weight sliders below: the blended log-loss on OOF predictions beats every single base model near the sweet spot, and the 'learned weights' button finds it by search — that search is exactly what the meta-learner automates. Stacking is how Kaggle competitions are won; in production its cost is complexity, so it earns its place when the last 1–2% matters.",
    ],
    dryRun: [
      "Base models on a churn task, OOF log-loss: Logistic Regression 0.52, Random Forest 0.47, Gradient Boosting 0.44. Best single: 0.44.",
      "Equal-weight soft vote of the three OOF probability columns: log-loss 0.425. Already better than any member — errors partially cancel.",
      "Meta-learner (logistic regression on the 3 OOF columns) learns weights ≈ [0.25, 0.35, 0.55] plus intercept: OOF log-loss 0.41.",
      "Why not train the meta-learner on in-sample predictions? The forest memorized training rows (in-sample log-loss 0.05), so it would receive ~all weight; on test data its true 0.47 performance would dominate and the stack would underperform boosting alone.",
      "Deployment: retrain each base model on full data, stack their test probabilities through the meta-learner. Or keep the 5 fold-models per base learner and average — more robust, 15 models to serve.",
    ],
    math: [
      "soft voting: p = (1/M) Σ p_m ;  blending: p = Σ w_m·p_m, Σw = 1, w ≥ 0",
      "stacking: meta-features Z = [p_1^OOF, …, p_M^OOF]; meta-model g(Z) → ŷ",
      "OOF: row i's p_m comes from the fold model that excluded row i",
      "diversity requirement: ensemble gain grows as base errors decorrelate",
      "log-loss = −mean[ y·ln p + (1−y)·ln(1−p) ] — rewards calibrated probabilities",
    ],
    code: `from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

stack = StackingClassifier(
    estimators=[
        ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        ("rf", RandomForestClassifier(n_estimators=300, n_jobs=-1)),
        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(15))),
    ],
    final_estimator=LogisticRegression(),  # meta-learner
    cv=5,            # out-of-fold predictions train the meta-learner
    stack_method="predict_proba",
    passthrough=False,   # True also feeds original features to meta-learner
)
stack.fit(X_train, y_train)
print(stack.score(X_test, y_test))`,
    example: "Netflix Prize's winning entry was a giant blend of hundreds of models. Kaggle tabular winners almost always stack gradient-boosting variants with linear and neural models. In credit scoring, stacking a scorecard (interpretable) with a forest can buy accuracy while the meta-weights remain auditable.",
    mistakes: [
      "Training the meta-learner on in-sample base predictions — the classic stacking leak; always OOF.",
      "Stacking near-identical models (five forests with different seeds): no diversity, no gain, just cost. Vary model families and feature views.",
      "A complex meta-learner (deep forest) on few OOF rows overfits the meta-level; logistic/ridge is the safe default.",
      "Forgetting serving cost: a 3-model × 5-fold stack is 15 models to version, monitor, and debug.",
    ],
    interview: [
      { q: "Stacking vs blending vs voting?", a: "Voting: fixed rule (majority/average). Blending: weights learned on a holdout set. Stacking: meta-model trained on out-of-fold predictions from cross-validation — uses data more efficiently than a single holdout and can learn conditional trust." },
      { q: "Why must meta-features be out-of-fold?", a: "In-sample predictions are optimistically biased, most for the most overfit base model. The meta-learner would overweight it and generalize poorly. OOF predictions reflect true generalization skill per model." },
    ],
    quiz: { q: "A stack's meta-learner gives Random Forest weight ~1.0 and test score is worse than boosting alone. Likely cause?", options: ["Too many folds", "Meta-learner trained on in-sample predictions where the forest memorized data", "Logistic regression as meta-learner", "Soft voting"], answer: 1, why: "In-sample, the forest looks near-perfect, so it hogs the weight. OOF meta-features prevent exactly this." },
  },
  "ml-semi-supervised-learning": {
    id: "ml-semi-supervised-learning",
    aliases: [],
    tagline: "Labels are expensive, unlabeled data is free. Self-training lets a model label its most confident guesses and learn from them.",
    intuition: [
      "Semi-supervised learning sits between supervised (all labeled) and unsupervised (none): a small labeled set plus a large unlabeled pool. The bet is that unlabeled data reveals the shape of the distribution — clusters, manifolds, density — so the decision boundary should run through low-density regions, not through the middle of a cluster.",
      "Self-training is the simplest algorithm: train on the labeled few, predict on the unlabeled pool, take the predictions the model is most confident about (say p > 0.95) as pseudo-labels, add them to training, repeat. Round by round the labeled region expands into the unlabeled cloud — watch the boundary below straighten and the pseudo-labeled points fill in. Label propagation and consistency regularization (FixMatch, Mean Teacher) are stronger modern variants, especially for images and text.",
      "The risk is confirmation bias: early mistakes get pseudo-labeled, reinforced, and amplified — the model becomes confidently wrong. Defenses: high confidence thresholds, class-balance caps per round, and never pseudo-labeling validation data. It shines when labeling is costly (medical scans, legal docs) and unlabeled data is plentiful and from the same distribution.",
    ],
    dryRun: [
      "200 labeled emails (spam/ham), 20,000 unlabeled. Initial model: 88% validation accuracy.",
      "Predict unlabeled: 6,000 emails get p(spam) > 0.97 or < 0.03. Add them as pseudo-labels (balanced per class).",
      "Retrain on 6,200 examples: validation 91%. The boundary moved into the empty region between the spam/ham clusters.",
      "Round 2: another 5,000 confident pseudo-labels, validation 92.5%. Round 3: gains flatten — remaining unlabeled are genuinely ambiguous.",
      "Failure check: if initial model systematically mislabels a newsletter type as spam with 0.98 confidence, pseudo-labels entrench it. Spot-check pseudo-labels by hand each round.",
    ],
    math: [
      "data: L labeled (n small), U unlabeled (m ≫ n); goal: use P(x) structure from U",
      "self-training loop: train on L → pseudo-label {x∈U : max p(y|x) ≥ τ} → L ← L ∪ pseudo → repeat",
      "cluster assumption: same-cluster points share labels; boundary in low-density gaps",
      "confirmation bias: pseudo-label error rate ε compounds if errors are systematic",
      "consistency loss (modern): ‖f(augment(x)) − f(x)‖² on unlabeled x",
    ],
    code: `from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

base = HistGradientBoostingClassifier()
self_training = SelfTrainingClassifier(
    base, threshold=0.95,      # only confident pseudo-labels
    criterion="threshold", max_iter=10,
)
self_training.fit(X_all, y_with_minus1_for_unlabeled)  # -1 = unlabeled
print("pseudo-labeled:", (self_training.transduction_ != -1).sum())
# Validate ONLY on truly labeled held-out data, never on pseudo-labels.`,
    example: "Google's Noisy Student / FixMatch line of work reached strong ImageNet accuracy with few labels. In industry: content moderation (millions of unlabeled posts, few reviewed), medical imaging (radiologist labels scarce), and speech recognition bootstrapped from unlabeled audio. LLM pretraining itself is self-supervised — the extreme case of learning from unlabeled data.",
    mistakes: [
      "Pseudo-labeling with a low threshold (0.6): noisy labels flood training and accuracy drops below the labeled-only baseline.",
      "Validating on pseudo-labeled data — the model grades its own homework; keep a purely human-labeled validation set.",
      "Class imbalance in pseudo-labels: the majority class is predicted confidently more often, so each round skews further. Cap per class.",
      "Unlabeled pool from a different distribution (different time period/users) — the structure learned misleads instead of helps.",
    ],
    interview: [
      { q: "When does semi-supervised learning help most?", a: "Few labels, abundant same-distribution unlabeled data, and cluster/manifold structure so P(x) informs P(y|x). If classes overlap heavily with no structure, unlabeled data adds little." },
      { q: "Self-training's main failure mode and mitigation?", a: "Confirmation bias — systematic errors get pseudo-labeled and reinforced. Mitigate with high thresholds, per-class caps, human spot-checks, and consistency-based methods." },
    ],
    quiz: { q: "Self-training validation accuracy must be measured on…", options: ["Pseudo-labeled examples", "Human-labeled held-out data only", "Training data", "The unlabeled pool"], answer: 1, why: "Pseudo-labels are the model's own guesses; only true labels give an honest estimate." },
  },
  "ml-active-learning": {
    id: "ml-active-learning",
    aliases: [],
    tagline: "Don't label random data — label the examples the model is most unsure about. Uncertainty sampling reaches target accuracy with a fraction of the labels.",
    intuition: [
      "If a human expert can label only 500 examples, which 500? Random sampling wastes labels on easy cases the model already gets right. Active learning flips the loop: the model queries the pool for the examples it finds most informative — classically uncertainty sampling, points where p ≈ 0.5, right at the current decision boundary — an oracle (human) labels them, the model retrains, repeat.",
      "The curve below is the whole pitch: accuracy vs number of labels, uncertainty sampling vs random, on the same pool. Uncertainty picks boundary points that maximally move the boundary each round, so it reaches e.g. 90% with ~40% fewer labels. The scatter shows where the queries land: hugging the boundary, not scattered through cluster centers.",
      "Caveats: pure uncertainty can query outliers and mislabeled-looking points (the model is unsure because the point is garbage), and queried sets are biased samples — don't estimate population metrics on them. Production variants add diversity (cluster the uncertain points, label representatives), expected model change, and batch-mode strategies. It pairs naturally with semi-supervised learning: pseudo-label the confident, actively label the uncertain.",
    ],
    dryRun: [
      "Pool: 10,000 unlabeled support tickets, budget: 300 human labels. Seed model trained on 50 labeled.",
      "Round 1: score pool, pick 25 tickets with p closest to 0.5 (billing vs account confusion zone). Human labels them.",
      "Retrain: boundary shifts to separate the confused region. Validation accuracy 78% → 83%.",
      "Repeat 10 rounds × 25 labels. Accuracy reaches 90% at ~200 labels total.",
      "Random baseline with the same budget: 90% needs ~450 labels — most random picks were obvious password-reset tickets the model already knew.",
    ],
    math: [
      "uncertainty: query argmin |p(y=1|x) − 0.5|  (least confident first)",
      "entropy sampling: query argmax H(p) = −Σ p·ln p  (multiclass version)",
      "margin sampling: smallest gap between top-2 class probabilities",
      "label efficiency: labels to reach accuracy A — active ≪ random when boundary is learnable",
      "query bias: actively labeled set ≠ population sample; keep separate random validation set",
    ],
    code: `# Uncertainty sampling loop (pool-based active learning)
labeled_idx = seed_indices            # e.g. 50 human-labeled
pool_idx = remaining_indices

for round in range(10):
    model.fit(X[labeled_idx], y[labeled_idx])
    probs = model.predict_proba(X[pool_idx])[:, 1]
    uncertainty = -abs(probs - 0.5)               # highest = most unsure
    query = pool_idx[np.argsort(uncertainty)[-25:]]  # top 25 to label
    new_labels = oracle_label(query)              # human expert
    labeled_idx = np.concatenate([labeled_idx, query])
    pool_idx = np.setdiff1d(pool_idx, query)
    print(round, "val acc:", model.score(X_val, y_val))`,
    example: "Medical imaging annotation (radiologist time is the bottleneck), legal document review (technology-assisted review finds relevant docs with far fewer reads), speech transcription for low-resource languages, and RLHF preference labeling — choosing which model outputs humans should compare is an active-learning problem.",
    mistakes: [
      "Estimating accuracy on the actively-queried set — it's deliberately the hardest slice; keep a random labeled validation set.",
      "Pure uncertainty in noisy pools: the model queries mislabeled/outlier points forever. Add density/diversity weighting.",
      "Cold start with a tiny, unrepresentative seed set: early uncertainty is meaningless. Seed with a diverse sample (e.g. clustering).",
      "Batch querying top-25 uncertain points that are near-duplicates of each other — one label would have sufficed.",
    ],
    interview: [
      { q: "Why does uncertainty sampling beat random labeling?", a: "Labels near the decision boundary carry the most information about where the boundary should move; random labels mostly confirm what the model already knows. Same accuracy, far fewer labels." },
      { q: "Active vs semi-supervised learning?", a: "Active: model chooses which unlabeled points a human labels (spend label budget wisely). Semi-supervised: model pseudo-labels confident points itself (spend no budget). They compose: pseudo-label the confident, query the uncertain." },
    ],
    quiz: { q: "Uncertainty sampling queries the pool point with…", options: ["Highest p(spam)", "p closest to 0.5", "Largest feature values", "Oldest timestamp"], answer: 1, why: "p ≈ 0.5 is maximal uncertainty — the label there teaches the boundary the most." },
  },
  "ml-federated-learning": {
    id: "ml-federated-learning",
    aliases: ["ai-privacy-differential-privacy"],
    tagline: "Train on data that never leaves the phone: clients learn locally, only model updates travel, FedAvg averages them into a global model.",
    intuition: [
      "Federated learning inverts the usual pipeline. Instead of collecting data centrally, the server sends the current global model to many clients (phones, hospitals, banks); each trains locally on its private data; clients return only weight updates; the server averages them (FedAvg, weighted by dataset size) into the next global model. Repeat for rounds. Raw data never moves — that is the privacy and regulatory selling point (GDPR, hospital data that legally cannot pool).",
      "The catch is non-IID data: each client's distribution differs — your keyboard data is your vocabulary, each hospital sees different patient mixes. Local models drift toward their local optima between rounds (client drift), and naive averaging can converge slowly or to a worse model than centralized training. Drag the non-IID slider: as client optima spread apart, more rounds are needed and the global model settles further from any single client's best.",
      "Updates still leak information (gradient inversion can reconstruct training examples), so production systems add secure aggregation (server sees only the sum), differential privacy (calibrated noise on updates — privacy budget ε), and client sampling per round. Google's Gboard next-word prediction is the canonical deployment: millions of phones, model improves, keystrokes stay on device.",
    ],
    dryRun: [
      "5 hospitals, each with private patient data. Global model w₀ sent to all.",
      "Each hospital trains 1 local epoch: w₁…w₅ move toward their local optima (different patient mixes → different directions).",
      "Server FedAvg: w = Σ (n_k/N)·w_k — bigger hospitals weight more. Only weights crossed the network.",
      "Round 2: broadcast new w, repeat. After ~20 rounds the global model approaches centralized-training quality if data is near-IID.",
      "With strong non-IID (one hospital only elderly patients, another only pediatric), local drift fights the average: convergence slows, personalization layers (fine-tune global model per client) become necessary.",
    ],
    math: [
      "FedAvg: w_{t+1} = Σ_k (n_k / N) · w_k^{local},  N = Σ n_k",
      "local step: w_k ← w_t − η·∇L_k(w_t) for E local epochs",
      "client drift grows with E and with distribution distance between clients",
      "differential privacy: add noise ∝ sensitivity/ε to updates; smaller ε = stronger privacy, worse utility",
      "communication cost: rounds × model size — often the real bottleneck",
    ],
    code: `# FedAvg round (server side, framework-agnostic sketch)
def federated_round(global_w, clients, local_epochs=1):
    updates, weights = [], []
    for client in clients:                      # data stays on client
        w = client.train(global_w, epochs=local_epochs)  # local SGD
        updates.append(w)
        weights.append(client.num_examples)
    total = sum(weights)
    # weighted average of client models = new global model
    return sum(w * (n / total) for w, n in zip(updates, weights))

# Real frameworks: Flower (flwr), TensorFlow Federated, PySyft.
# Production adds: secure aggregation + DP noise on updates.`,
    example: "Gboard keyboard suggestions train federated on phones. Hospitals train shared diagnostic models without pooling patient records (e.g. multi-site COVID imaging consortia). Banks collaborate on fraud detection without sharing transactions. Apple uses federated-style on-device learning for QuickType and Siri personalization.",
    mistakes: [
      "Assuming 'data never leaves' = private: model updates can leak data via gradient inversion/membership inference. Add secure aggregation + differential privacy.",
      "Ignoring non-IID drift: many local epochs on skewed clients can make FedAvg diverge from the global optimum. Tune E, use FedProx/SCAFFOLD corrections.",
      "Underestimating communication: sending a 100MB model to 10,000 clients × 100 rounds dwarfs compute cost. Compress updates, sample clients.",
      "No defense against malicious clients poisoning the average — robust aggregation (median, trimming) matters in open federations.",
    ],
    interview: [
      { q: "FedAvg in one breath?", a: "Broadcast global model → clients train locally → server averages returned weights weighted by local dataset size → repeat. Data stays local; only parameters move." },
      { q: "Why is non-IID data the core federated challenge?", a: "Clients optimize different objectives, so local models drift apart and their average may be poor for everyone; convergence slows and personalization or drift-correction (FedProx, SCAFFOLD) is needed." },
    ],
    quiz: { q: "In federated learning, what travels from client to server?", options: ["Raw training data", "Model weight updates only", "Labels only", "The full dataset, encrypted"], answer: 1, why: "Only parameters/updates move; raw data stays on device — though updates still need DP/secure aggregation to be truly private." },
  },
  "ml-fairness-bias-in-ml": {
    id: "ml-fairness-bias-in-ml",
    aliases: ["ai-bias-fairness"],
    tagline: "A model can be 90% accurate and still systematically fail one group. Fairness metrics make that visible — and they trade off against each other.",
    intuition: [
      "Bias enters ML through data (historical discrimination in labels, unrepresentative samples), measurement (proxies like zip code standing in for race), and deployment (feedback loops). The model faithfully learns the pattern; overall accuracy hides group-level harm. Fairness analysis slices metrics by group: demographic parity (equal selection rates), equal opportunity (equal true-positive rates among qualified), equalized odds (equal TPR and FPR).",
      "The uncomfortable theorem: when base rates differ between groups, these criteria generally cannot all hold at once (except degenerate cases). Below, two groups have different score distributions; one shared threshold gives unequal selection and TPR. Per-group thresholds can equalize TPR (equal opportunity) but then selection rates diverge further, or equalize selection rates while TPR gaps remain. Choosing which fairness definition to honor is a policy decision, not a math one — the engineer's job is to measure and surface the tradeoff.",
      "Practical workflow: define groups and the harm that matters (denied loans to qualified applicants → equal opportunity), measure slice metrics before launch, mitigate via better data/features, threshold adjustment, or constrained training, and monitor after deployment because distributions shift. 'We removed the protected attribute' is not fairness — proxies reconstruct it.",
    ],
    dryRun: [
      "Loan model, two groups. Group A: 1,000 applicants, 60% truly creditworthy. Group B: 1,000 applicants, 40% creditworthy (historical access gap).",
      "Shared threshold 0.5: approval rate A 58%, B 34% → demographic parity gap 24 points.",
      "Among the truly creditworthy: TPR A 85%, B 72% → equal-opportunity gap 13 points. Qualified B applicants are denied more often.",
      "Lower B's threshold to 0.38: TPR B rises to 85% (equal opportunity ✓) but B approval rate rises to 47% and B false-positive rate exceeds A's — parity and equalized odds still violated.",
      "No threshold pair satisfies parity + equal TPR + equal FPR simultaneously with different base rates. Stakeholders must choose the criterion matching the harm.",
    ],
    math: [
      "demographic parity: P(ŷ=1|A) = P(ŷ=1|B)  (equal selection rates)",
      "equal opportunity: TPR_A = TPR_B  (equal chance for the qualified)",
      "equalized odds: TPR and FPR both equal across groups",
      "impossibility: differing base rates ⇒ parity + equalized odds + calibration conflict (Kleinberg/Chouldechova)",
      "slice first: report every headline metric per group, not just overall",
    ],
    code: `# Slice metrics by group before shipping (fairlearn sketch)
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate
from sklearn.metrics import accuracy_score

mf = MetricFrame(
    metrics={"accuracy": accuracy_score,
             "selection_rate": selection_rate,
             "tpr": true_positive_rate},
    y_true=y_test, y_pred=y_pred,
    sensitive_features=group_test,   # e.g. gender / age band / region
)
print(mf.by_group)        # per-group table — where harm hides
print("TPR gap:", mf.difference(method="between_groups")["tpr"])

# Mitigations: reweighing, ThresholdOptimizer (per-group thresholds),
# or constrained training — chosen against the fairness criterion that
# matches the harm, with legal/policy review.`,
    example: "Amazon scrapped a hiring tool that downgraded resumes containing 'women's' — trained on a decade of male-dominated hiring. COMPAS recidivism scores sparked the fairness-criteria debate: calibrated overall, but unequal false-positive rates by race. Lending law (ECOA) requires adverse-action reasons and disparate-impact testing — fairness metrics are compliance, not decoration.",
    mistakes: [
      "'Fairness through unawareness': dropping the protected column while proxies (zip, name, school) reconstruct it.",
      "Reporting only overall accuracy; a small group can be failed completely inside a great average.",
      "Picking a fairness metric after seeing which one looks best — define the harm and criterion before measuring.",
      "Treating per-group thresholds as a purely technical fix; they raise legal/ethical questions needing policy review.",
    ],
    interview: [
      { q: "Demographic parity vs equal opportunity?", a: "Parity: equal positive-prediction rates across groups regardless of qualification. Equal opportunity: equal TPR among those who truly qualify. Parity can force approving unqualified; opportunity focuses on not denying the qualified." },
      { q: "Why can't all fairness criteria hold simultaneously?", a: "With different base rates, equal selection rates + equal error rates + calibration mathematically conflict (impossibility results). You must choose which criterion matches the harm and justify it." },
    ],
    quiz: { q: "Qualified applicants from group B are approved less often than qualified group A. Which metric captures this?", options: ["Demographic parity", "Equal opportunity (TPR gap)", "Overall accuracy", "Calibration"], answer: 1, why: "Among the truly qualified (y=1), approval rate = TPR. A TPR gap is exactly an equal-opportunity violation." },
  },
  "ai-state-space-models-mamba": {
    id: "ai-state-space-models-mamba",
    aliases: [],
    tagline: "Attention compares every token with every other — quadratic cost. Mamba compresses the past into a fixed-size state that updates token by token: linear time, constant memory.",
    intuition: [
      "A state space model (SSM) is an RNN in modern dress: a hidden state h evolves as h_t = A·h_{t−1} + B·x_t, output y_t = C·h_t. The past is compressed into h, so each new token costs O(1) state update instead of attending over all previous tokens. Generation needs no KV cache — the state is fixed-size whether the context is 1k or 1M tokens.",
      "Classic SSMs (S4) used fixed A, B, C — same dynamics for every token, like a linear filter. They couldn't do content-based reasoning: deciding 'this token matters, remember it; that one is filler, forget it'. Mamba's selective scan makes B, C, and the step size Δ functions of the input token itself. Large Δ = focus on current input, overwrite state; small Δ = ignore input, retain memory. Step through below: content words write strongly into the state, filler words barely move it.",
      "The scaling chart is the headline: attention compute/memory grows O(n²) with sequence length n; SSM grows O(n). At 4k tokens attention is fine and exact; at 1M tokens quadratic cost explodes while Mamba's stays linear — at the price of lossy compression (the state cannot recall an arbitrary exact token the way attention can). Hybrids (Mamba + some attention layers, e.g. Jamba) currently get the best of both.",
    ],
    dryRun: [
      "Sentence: 'The cat sat because it was tired.' State h starts at 0.",
      "Token 'cat': Δ large (content word) → h writes a strong 'cat' component. 'sat': moderate write. 'because': small Δ, state mostly retained.",
      "Token 'it': selective C reads out the 'cat' component of h — coreference resolved through the state, not by attending back to position 2.",
      "Scaling: n=4,096 → attention pairs ≈ 16.8M per head; n=131,072 → 17.2B pairs (1024× more for 32× length). SSM operations scale exactly 32×.",
      "Memory at inference: attention KV cache grows with n (GBs at long context); Mamba state is fixed (MBs) regardless of n.",
    ],
    math: [
      "SSM recurrence: h_t = Ā·h_{t−1} + B̄·x_t ;  y_t = C·h_t  (discretized via step Δ)",
      "selectivity (Mamba): B, C, Δ = f(x_t) — input-dependent dynamics",
      "Δ large → weight current input, forget past; Δ small → retain state, ignore input",
      "complexity: attention O(n²·d) time, O(n·d) KV cache; SSM O(n·d) time, O(d) state",
      "training: parallel scan computes all h_t in O(log n) depth despite recurrence",
    ],
    code: `# Selective scan sketch (one channel, simplified)
# h: state vector; A: decay; B, C, delta depend on the input token
def selective_scan(xs, A, proj_B, proj_C, proj_delta):
    h = torch.zeros(state_dim)
    ys = []
    for x_t in xs:                       # inference: O(1) per token
        B_t = proj_B(x_t); C_t = proj_C(x_t)
        delta_t = F.softplus(proj_delta(x_t))     # input-dependent step
        A_bar = torch.exp(delta_t * A)            # decay factor
        h = A_bar * h + delta_t * B_t * x_t       # write (or barely)
        ys.append(C_t @ h)                        # read out
    return ys
# Training uses a hardware-aware parallel scan instead of this loop.
# Library: mamba-ssm (state-spaces/mamba).`,
    example: "Mamba (2023) matched Transformer quality at similar scale with 5× inference throughput. Jamba and other hybrids mix Mamba layers with attention for long-context enterprise models. SSMs also shine on very long sequences: audio waveforms, DNA/genomics (HyenaDNA), and time series where attention's quadratic cost is prohibitive.",
    mistakes: [
      "Claiming SSMs strictly dominate attention: fixed-size state is lossy — exact recall of arbitrary past tokens (copying, retrieval heads) favors attention.",
      "Confusing selectivity with attention: Mamba gates what enters memory; it never compares token pairs explicitly.",
      "Ignoring that training still needs the parallel-scan kernel to be fast; naive recurrence is sequential and slow on GPU.",
      "Assuming linear scaling means free long context: state capacity still limits how much can be remembered usefully.",
    ],
    interview: [
      { q: "Mamba vs Transformer in one line each?", a: "Transformer: exact pairwise attention, O(n²) compute, KV cache grows with context. Mamba: input-selective recurrent state, O(n) compute, constant memory, but lossy compression of the past." },
      { q: "What does 'selective' mean in selective scan?", a: "B, C, and Δ are computed from the current input token, so the model chooses per-token what to write into, retain in, and read from the state — content-based memory control that fixed SSMs lacked." },
    ],
    quiz: { q: "Doubling context from 64k to 128k tokens multiplies attention compute by ~4×. Mamba's multiplies by…", options: ["4×", "2×", "16×", "1× (free)"], answer: 1, why: "SSM cost is O(n): double the tokens, double the work. Attention is O(n²): double → quadruple." },
  },
  "ai-graph-neural-networks-gnn": {
    id: "ai-graph-neural-networks-gnn",
    aliases: [],
    tagline: "When data is a graph — papers citing papers, users following users — each node learns by repeatedly absorbing messages from its neighbors.",
    intuition: [
      "A Graph Neural Network generalizes convolution to irregular structure. Each node starts with a feature vector. In every message-passing round, each node aggregates its neighbors' vectors (mean/sum/attention-weighted), combines with its own, and passes through a small neural net: h_v ← σ(W·[h_v ‖ aggregate(h_neighbors)]). After k rounds, a node's embedding contains information from its k-hop neighborhood.",
      "Step through the rounds below: initially only some papers have known topics (labels); after 1 round, neighbors' embeddings tilt toward them; after 2–3 rounds, unlabeled nodes are classified by the company they keep — homophily: connected nodes tend to share labels. Click a node to see whose messages it receives. GCN (normalized mean), GraphSAGE (sampled neighbors, inductive), and GAT (attention-weighted neighbors) are the classic variants.",
      "Limits matter: too many rounds → over-smoothing, all embeddings converge to the same vector and classification dies (try round 6 mentally). Graphs with heterophily (connected nodes differ, e.g. fraudsters transacting with victims) break the assumption. And scaling to billion-edge graphs needs neighbor sampling and distributed tricks — the full graph rarely fits on GPU.",
    ],
    dryRun: [
      "Citation graph: paper P (unlabeled) cites A (ML), B (ML), C (Physics). P's own features: weak signal.",
      "Round 1: P aggregates mean(A,B,C) → embedding leans ML (2 of 3 neighbors). A also absorbs P's features, slightly diluting A.",
      "Round 2: P now receives A and B's updated embeddings, which themselves absorbed their ML neighborhoods → P's ML lean strengthens. Classifier: P = ML with 0.81.",
      "Semi-supervised setup: only 10% of nodes labeled; loss computed on those, but messages flow through all nodes — unlabeled structure does the work.",
      "Round 8 (too far): every node's embedding ≈ global average. Accuracy collapses — over-smoothing. Practical GNNs use 2–3 layers.",
    ],
    math: [
      "message passing: h_v^{(k+1)} = σ( W · AGG{ h_u^{(k)} : u ∈ N(v) ∪ {v} } )",
      "GCN: H' = σ( D̂^{-1/2} Â D̂^{-1/2} H W ),  Â = A + I (self-loops + degree norm)",
      "receptive field: k layers ⇒ k-hop neighborhood",
      "GAT: aggregate weights α_{vu} = softmax over neighbors of attention(h_v, h_u)",
      "over-smoothing: as k→∞, node embeddings converge; keep k small (2–3)",
    ],
    code: `import torch
from torch_geometric.nn import GCNConv
import torch.nn.functional as F

class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, num_classes):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)     # 1-hop aggregation
        self.conv2 = GCNConv(hidden, num_classes) # 2-hop aggregation

    def forward(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=0.5, training=self.training)
        return self.conv2(h, edge_index)          # node logits

# Train: loss only on labeled nodes (semi-supervised),
# messages flow through the whole graph. Library: PyTorch Geometric.`,
    example: "Pinterest's PinSage recommends from the pin-board graph; fraud detection models accounts-transactions-merchants as graphs where fraud rings light up structurally; drug discovery runs GNNs on molecular graphs (atoms = nodes, bonds = edges) to predict properties; traffic forecasting uses spatiotemporal GNNs over road sensors.",
    mistakes: [
      "Stacking 8 GNN layers like a deep CNN — over-smoothing destroys node identity. 2–3 layers, or residual/initial-connection tricks.",
      "Ignoring heterophily: if neighbors systematically differ (fraud), mean aggregation hurts; use signed/heterophily-aware variants.",
      "Leaking labels through edges: in link prediction, test edges must be removed from the message-passing graph.",
      "Treating node features as enough and skipping structure — or vice versa; GNNs win when both carry signal.",
    ],
    interview: [
      { q: "How does a GNN classify an unlabeled node?", a: "Message passing mixes neighbor features into its embedding over k rounds; homophily means neighbors likely share its label, so the aggregated embedding lands near that class. Loss is computed on labeled nodes only." },
      { q: "GCN vs GAT vs GraphSAGE?", a: "GCN: degree-normalized mean aggregation. GAT: learned attention weights per neighbor. GraphSAGE: samples fixed-size neighborhoods and concatenates self/neighbor transforms — inductive, scales to unseen nodes and huge graphs." },
    ],
    quiz: { q: "A 3-layer GNN node's embedding contains information from…", options: ["Only itself", "Its 3-hop neighborhood", "The whole graph equally", "Only labeled nodes"], answer: 1, why: "Each message-passing round extends reach by one hop: 3 layers → 3-hop receptive field." },
  },
  "ai-world-models": {
    id: "ai-world-models",
    aliases: [],
    tagline: "Learn a simulator of the environment inside the model, then plan by imagining futures — practice in dreams, act in reality.",
    intuition: [
      "Model-free RL learns by trial and error in the real environment — expensive or dangerous when each step costs money, time, or a crashed robot. A world model learns the dynamics: given state and action, predict next state and reward, (s, a) → (s′, r). Once learned, the agent can plan inside its imagination: roll out candidate action sequences in the simulator, score them, pick the best first action, then re-plan after the real step (model-predictive control).",
      "The catch is divergence: the learned simulator is imperfect, and errors compound over the imagined horizon — the plan looks brilliant in imagination and fails in reality. Drag the horizon below: imagined vs real trajectories separate as per-step model error ε compounds roughly like 1−(1−ε)^h. Short horizons + frequent re-planning, uncertainty-aware models (ensembles that know when they don't know), and training the policy inside imagination with domain randomization are the standard countermeasures.",
      "Modern systems learn world models in latent space (Dreamer): encode observations to compact latents, learn dynamics there, train actor-critic purely on imagined rollouts — sample efficiency gains of 10–100× over model-free. Video-generation models (Sora-style) are world models in disguise: predicting future frames is learning physics, object permanence, and causality from pixels.",
    ],
    dryRun: [
      "Robot arm, real interaction budget: 1,000 steps. Model-free RL would need ~100,000. Learn dynamics from the 1,000 + prior data.",
      "Planning: from current state, imagine 200 candidate action sequences × 15 steps in the learned simulator (free, milliseconds).",
      "Score imagined rollouts by predicted reward; execute only the first action of the best sequence in reality.",
      "Observe real next state; if it diverged from imagination (model error), re-plan from the true state. Re-planning every step bounds divergence to 1 step of error.",
      "Horizon check: per-step error ε=2% → 15-step rollout fidelity ≈ (0.98)^15 ≈ 74%. At horizon 50: 36% — long imaginations are fiction; trust them less (discount/uncertainty penalty).",
    ],
    math: [
      "dynamics model: p_θ(s′ | s, a), reward model r_θ(s, a) — learned from transitions",
      "planning (MPC): a* = argmax over sequences Σ γ^t · r̂(s_t, a_t) in imagination; execute a*_0, re-plan",
      "compounding error: fidelity(h) ≈ (1−ε)^h for per-step error ε",
      "Dreamer: latent dynamics z_{t+1} ~ p(z|s,a); actor-critic trained on imagined latent rollouts",
      "sample efficiency: real steps to learn model ≪ real steps to learn policy model-free",
    ],
    code: `# Model-predictive control with a learned dynamics model (sketch)
def plan(state, dynamics, reward_fn, horizon=15, candidates=200):
    best_seq, best_return = None, -float("inf")
    for _ in range(candidates):
        s, total, seq = state, 0.0, []
        for t in range(horizon):                 # imagine, don't act
            a = sample_action()
            s = dynamics.predict(s, a)           # learned simulator
            total += (0.99 ** t) * reward_fn(s, a)
            seq.append(a)
        if total > best_return:
            best_seq, best_return = seq, total
    return best_seq[0]    # execute FIRST action only, then re-plan

# Loop: act -> observe real state -> re-plan. Divergence never
# accumulates beyond one real step.`,
    example: "DreamerV3 masters Minecraft diamond collection and robotic control from imagination-heavy training. Waymo/Cruise-style driving stacks simulate other agents' futures to plan maneuvers. MuZero learns an abstract world model (no pixels predicted, just value/policy-relevant state) and plans with tree search — AlphaGo's descendant without knowing game rules.",
    mistakes: [
      "Long open-loop plans executed blindly: compounding model error guarantees failure. Re-plan every step (MPC).",
      "Training the policy only in imagination without uncertainty penalties — it exploits simulator bugs (adversarial to the model).",
      "Predicting pixels when only task-relevant state matters: latent/abstract dynamics are cheaper and more accurate where it counts.",
      "Assuming the world model transfers unchanged to a new environment; dynamics shift breaks plans silently.",
    ],
    interview: [
      { q: "Model-based vs model-free RL?", a: "Model-free learns value/policy directly from real interaction — robust, sample-hungry. Model-based learns dynamics, then plans/trains in imagination — sample-efficient, but capped by model error and exploitation of simulator flaws." },
      { q: "Why re-plan after every real step in MPC?", a: "Imagined trajectories diverge from reality as errors compound with horizon. Executing only the first action and re-planning from the true observed state keeps divergence bounded." },
    ],
    quiz: { q: "Per-step model error 5%. A 20-step imagined rollout stays faithful with probability roughly…", options: ["95%", "64%", "36%", "5%"], answer: 2, why: "(1−0.05)^20 ≈ 0.36. Compounding error is why horizons stay short and re-planning is constant." },
  },
  "ai-embodied-ai-vla-models": {
    id: "ai-embodied-ai-vla-models",
    aliases: [],
    tagline: "Vision-Language-Action models: a VLM backbone that sees the scene, reads the instruction, and outputs robot actions as tokens.",
    intuition: [
      "A VLA model is a vision-language model whose output vocabulary includes actions. Camera frames become vision tokens, the instruction ('pick up the red mug') becomes text tokens, the transformer backbone reasons over both, and instead of (only) words it emits action tokens — discretized joint angles or end-effector deltas, often in chunks of 10–50 future steps predicted at once (action chunking smooths motion and reduces replanning). Step through the pipeline below from pixels to arm movement.",
      "Why this works: web-scale VLM pretraining gives semantic understanding (what a mug is, what 'left of the plate' means) that robot data alone — scarce and expensive — could never teach. Fine-tuning on teleoperated robot demonstrations (Open X-Embodiment: ~1M episodes across many robot types) grounds that understanding into motor control. RT-2 showed emergent generalization: instructions and objects never seen in robot data but known from web data.",
      "The sim-to-real gap is the tax: policies trained in simulation exploit simulator physics and rendering quirks, then stumble on real friction, lighting, and camera noise. Drag the gap slider: success rate falls as reality diverges from training conditions. Countermeasures: domain randomization (vary everything in sim), real-world fine-tuning data, and large diverse real datasets — the field's current bottleneck is robot data, not architectures.",
    ],
    dryRun: [
      "Instruction: 'Put the apple in the bowl.' Camera frame → vision encoder → ~256 vision tokens; instruction → ~10 text tokens.",
      "VLM backbone attends: locates apple (left), bowl (right), plans grasp point — semantic reasoning inherited from web pretraining.",
      "Action head emits a chunk: 25 future steps of (Δx, Δy, Δz, Δroll, Δpitch, Δyaw, gripper) discretized as tokens/continuous values.",
      "Robot executes the chunk (~0.5s of motion), new camera frame arrives, model replans. Closed loop at a few Hz of replanning, smooth motion within chunks.",
      "Failure mode: apple is reflective/wet (unseen in training) → grasp point off by 2cm → fingers slip. Sim-to-real + distribution shift, not a reasoning failure.",
    ],
    math: [
      "VLA: a_{t:t+H} ~ π_θ(vision tokens, instruction tokens, proprioception)",
      "action chunking: predict H future actions per forward pass; execute, then replan",
      "training: VLM pretrain (web) → robot fine-tune (imitation on demonstrations)",
      "sim-to-real gap: success_real ≈ success_sim − f(physics/rendering/sensor mismatch)",
      "control rates: backbone replans ~1–10 Hz; low-level controller interpolates chunks at 50–500 Hz",
    ],
    code: `# VLA policy sketch (OpenVLA / RT-2 style interface)
def act(policy, image, instruction, proprio):
    vision_tokens = policy.vision_encoder(image)        # patches -> tokens
    text_tokens = policy.tokenizer(instruction)
    # Transformer backbone fuses sight + language + robot state
    hidden = policy.backbone(vision_tokens, text_tokens, proprio)
    action_chunk = policy.action_head(hidden)  # (H, 7): xyz, rpy, gripper
    return action_chunk

# Execute chunk open-loop briefly, then re-observe and replan.
# Training data: teleoperated demos (image, instruction, actions).
# Open models/datasets: OpenVLA, Octo, Open X-Embodiment.`,
    example: "Google's RT-2 controlled a robot with web knowledge ('pick up the extinct animal' → toy dinosaur). OpenVLA open-sourced a 7B VLA. Figure/1X/Tesla humanoid programs bet on VLA-style end-to-end policies trained on growing teleoperation fleets. Warehouse arms (Covariant) use foundation-model policies for novel-object picking.",
    mistakes: [
      "Expecting VLM intelligence to imply motor competence: semantics transfer, precise control still needs robot data and closed-loop correction.",
      "Training only in sim and deploying: the gap (friction, deformables, lighting) breaks policies that scored 95% in simulation.",
      "Single-step action prediction at low Hz: jittery, myopic motion. Action chunking + interpolation is standard.",
      "No safety layer: learned policies need collision limits, force caps, and human override regardless of benchmark scores.",
    ],
    interview: [
      { q: "What makes a model a VLA vs a VLM with a robot attached?", a: "Actions are in the model's output space — the same transformer that understands image+instruction directly predicts action tokens/chunks, fine-tuned on robot demonstrations, rather than a separate planner translating text commands." },
      { q: "Sim-to-real gap and mitigations?", a: "Policies exploit simulator-specific physics/rendering and fail on real-world mismatch. Mitigate with domain randomization, realistic sensors, real fine-tuning data, and diverse real datasets." },
    ],
    quiz: { q: "Action chunking in VLA models means predicting…", options: ["One action per hour", "A block of H future actions per forward pass, executed before replanning", "Only gripper actions", "Text descriptions of actions"], answer: 1, why: "Chunking gives smooth multi-step motion and fewer expensive backbone passes; replanning happens per chunk." },
  },
  "ai-synthetic-data-generation": {
    id: "ai-synthetic-data-generation",
    aliases: [],
    tagline: "Models teaching models: generate training data with a strong model, filter for quality — but train only on synthetic data for generations and the distribution collapses.",
    intuition: [
      "Synthetic data is training data produced by a model or simulator rather than collected from the world: LLM-written instruction/response pairs, diffusion-generated images, simulated driving scenes, self-play games. It is cheap, scalable, controllable (rare cases on demand), and privacy-friendly. Modern LLM post-training runs largely on it: a frontier teacher generates problems, solutions, and preferences; smaller models train on the filtered output — distillation at the dataset level.",
      "Quality filtering is where the value is created: verify math answers by execution, run code against tests, deduplicate, score with reward models, keep diversity. Unfiltered synthetic data teaches the generator's errors and biases at scale. The generator slider below shows the deeper failure: model collapse. Train generation after generation only on synthetic data and tails vanish — rare words, unusual cases, minority patterns get under-sampled each round until the distribution narrows to a bland mode.",
      "The fix is mixing: keep real data in the loop (even a modest fraction anchors the tails), accumulate rather than replace data across generations, and verify/filter aggressively. Slide the real-data mix: at 0% the variance collapses within a few generations; at 30% real it stabilizes. Synthetic data is a multiplier on real data, not a replacement for it.",
    ],
    dryRun: [
      "Teacher LLM generates 100k math problems with solutions. Filter: execute/verify final answers → 62k verified. Dedup → 55k.",
      "Student trained on 55k synthetic + 10k real: benchmark +8 points. Synthetic data worked — because it was verified and anchored.",
      "Collapse experiment (no filtering, no real data): Gen-1 model trained on Gen-0 synthetic text. Rare-token frequency drops 30%.",
      "Gen-3: distribution visibly narrower — outputs more repetitive, tail knowledge (rare facts, minority dialects) fading. Gen-5: degenerate loops, 'jackrabbits' style artifacts in the famous collapse paper.",
      "With 25% real data mixed each generation and data accumulation, tail coverage holds ~steady across generations.",
    ],
    math: [
      "pipeline: generate → verify/filter (execution, tests, reward model) → dedup → mix with real",
      "model collapse: Var(gen_{k+1}) < Var(gen_k) when trained only on samples; tails die first",
      "tail coverage: P(rare event) shrinks multiplicatively per synthetic-only generation",
      "anchoring: mixing fraction ρ of real data bounds collapse; accumulation > replacement",
      "verification asymmetry: generating is hard, checking is often easy (math, code) — exploit it",
    ],
    code: `# Synthetic data with verification filter (math/code style)
kept = []
for problem in teacher.generate_problems(n=100_000):
    solution = teacher.solve(problem)
    if verify_by_execution(problem, solution):   # run tests / check answer
        kept.append((problem, solution))

kept = deduplicate(kept)                          # near-dup removal
train_set = kept + real_data                      # anchor with real data
student.train(train_set)
# Rules: never 100% synthetic across generations; verify what's
# verifiable; watch tail/diversity metrics, not just average quality.`,
    example: "Phi models trained heavily on textbook-quality synthetic data; Alpaca/Orca instruction data was teacher-generated; Waymo generates rare driving scenarios in simulation; AlphaGo/AlphaZero self-play is synthetic experience. NVIDIA NeMo / Gretel sell synthetic tabular data for privacy-constrained industries.",
    mistakes: [
      "Training successive generations on pure synthetic data — model collapse narrows the distribution and kills tails.",
      "Skipping verification where it's cheap (code tests, math answers): unfiltered synthetic data scales the teacher's mistakes.",
      "Near-duplicates flooding training: synthetic generators repeat modes; dedup and diversity filtering are essential.",
      "Evaluating on synthetic test data from the same generator — measures self-agreement, not real-world quality.",
    ],
    interview: [
      { q: "What is model collapse and how do you prevent it?", a: "Recursive training on synthetic-only data progressively loses distribution tails and diversity. Prevent by mixing real data, accumulating instead of replacing, verifying/filtering, and monitoring tail coverage." },
      { q: "When is synthetic data most trustworthy?", a: "When outputs are cheaply verifiable (code passes tests, math checks, simulation ground truth) or anchored by real data — generation hard, verification easy is the sweet spot." },
    ],
    quiz: { q: "Training generation after generation ONLY on synthetic data causes…", options: ["Steady improvement", "Model collapse: tails vanish, distribution narrows", "Faster training", "Better rare-case handling"], answer: 1, why: "Each generation under-samples rare patterns; without real-data anchoring the distribution contracts to its mode." },
  },
};
