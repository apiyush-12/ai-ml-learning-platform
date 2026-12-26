// Batch 10 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT10: Record<string, ConceptContent> = {
  "ml-association-rule-mining-apriori": {
    id: "ml-association-rule-mining-apriori",
    aliases: ["ml-support-confidence-lift"],
    tagline: "Find what sells together: frequent itemsets first (Apriori), then rules scored by support, confidence, and lift.",
    intuition: [
      "Market-basket analysis asks which items co-occur in transactions more than chance. There is no label — the structure is in the baskets themselves. A rule A → B (\"bread buyers buy butter\") is scored three ways: support = how often A and B appear together in all baskets; confidence = P(B | A), how often the rule is right when A is present; lift = confidence / P(B), how much A raises B's probability above its base rate. Lift is the honest one: confidence 80% means nothing if B is in 85% of all baskets anyway.",
      "The search problem is combinatorial — 10,000 products means astronomically many itemsets. Apriori's trick is the downward-closure property: every subset of a frequent itemset is frequent. So generate candidates level by level (1-items, then 2-items built only from frequent 1-items, then 3-items from frequent 2-items) and prune anything below min support. Whole branches of the search tree die early.",
      "Drag the sliders: at min support 25% only a handful of itemsets survive and the strongest surviving rule is bread → butter (support 38%, lift 1.51). Lower min support to ~15% and tea/coffee → sugar appears with lift 2.4 — but keep lowering and rules explode, most of them noise. That tension (coverage vs spuriousness) is the whole craft; FP-Growth is the faster successor that avoids candidate generation with a compressed FP-tree.",
    ],
    dryRun: [
      "24 baskets (the viz data). Single items: milk in 17/24 (71%), bread 13/24 (54%), butter 11/24 (46%), sugar 8/24 (33%).",
      "Pairs: {bread, butter} in 9/24 → support 38%. {tea, sugar} in 4/24 → 17%. {coffee, sugar} in 4/24 → 17%.",
      "Rule bread → butter: confidence = 9/13 = 69%. Lift = 0.69 / 0.46 = 1.51. Bread buyers buy butter 1.51× more than average.",
      "Rule sugar → milk: confidence = 6/8 = 75% — looks strong! But milk's base rate is 71%, so lift = 0.75/0.71 = 1.06. Nearly no association; milk is just everywhere.",
      "Rule tea → sugar: confidence = 4/5 = 80%, lift = 0.80/0.33 = 2.4. A real pairing — shelf placement / bundle candidate (lower min support in the viz to see it).",
    ],
    math: [
      "support(A→B) = P(A ∧ B) = count(A,B) / N",
      "confidence(A→B) = P(B|A) = support(A,B) / support(A)",
      "lift(A→B) = P(B|A) / P(B) = support(A,B) / (support(A)·support(B)); lift=1 ⇒ independent",
      "Apriori: support(S) ≥ minsup ⇒ every subset of S is frequent (downward closure)",
      "conviction = (1 − support(B)) / (1 − confidence) — penalizes rules that are often wrong",
    ],
    code: `from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import pandas as pd

baskets = [["bread", "milk", "eggs"], ["bread", "butter", "jam"], ...]
te = TransactionEncoder()
df = pd.DataFrame(te.fit_transform(baskets), columns=te.columns_)

freq = apriori(df, min_support=0.25, use_colnames=True)
rules = association_rules(freq, metric="lift", min_threshold=1.2)
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]]
      .sort_values("lift", ascending=False))`,
    example: "The (possibly apocryphal) beer-and-diapers story aside, real uses: Amazon's 'frequently bought together', supermarket shelf adjacency, and clickstream patterns (viewed pricing → viewed docs → converted). In fraud, itemsets of rare attributes co-occurring flag synthetic identities.",
    mistakes: [
      "Ranking rules by confidence alone — popular consequents (milk) top every list with lift ≈ 1. Rank by lift, filter by support.",
      "Min support too low on big catalogs: millions of spurious rules, and multiple-testing guarantees false discoveries. Validate rules on a later time window.",
      "Treating association as causation: umbrellas and raincoats co-occur because of rain, not each other. Moving umbrellas next to raincoats may still sell — but don't expect umbrella discounts to cause raincoat sales.",
      "Ignoring item hierarchy: 'dairy' rules hide inside milk/cheese/yogurt splits. Roll up categories first when items are sparse.",
    ],
    interview: [
      { q: "Support, confidence, lift — define and say which you'd rank by.", a: "Support = P(A∧B) (how common), confidence = P(B|A) (how reliable), lift = P(B|A)/P(B) (how much above chance). Rank by lift with a support floor: confidence is inflated by popular consequents, support alone finds only obvious pairs." },
      { q: "How does Apriori avoid checking all 2^n itemsets?", a: "Downward closure: if an itemset is infrequent, all its supersets are too. Generate level-k candidates only from frequent (k−1)-itemsets and prune; with a reasonable min support the candidate count collapses." },
    ],
    quiz: { q: "Rule A→B has confidence 0.9 and B appears in 90% of all baskets. Lift is…", options: ["9.0", "1.0 — no association", "0.9", "0.1"], answer: 1, why: "Lift = 0.9/0.9 = 1. A tells you nothing about B; B is just ubiquitous." },
  },
  "ml-survival-analysis": {
    id: "ml-survival-analysis",
    aliases: ["ml-kaplan-meier-estimator-censoring"],
    tagline: "Model time-to-event — churn, failure, death — when half your data hasn't had the event yet (censoring).",
    intuition: [
      "Most ML asks 'will it happen?' Survival analysis asks 'when?' — time until churn, machine failure, loan default, patient relapse. The twist is censoring: a customer who joined 2 months ago and hasn't churned is not a 'never churns' label; we only know their churn time exceeds 2 months. Dropping them biases you toward early churners; labeling them non-churners biases the other way. Survival methods use each subject for exactly as long as they were observed.",
      "Two functions describe everything. The survival function S(t) = P(T > t) — probability of still being alive/subscribed at time t. The hazard h(t) — the instantaneous event rate among those still at risk at t. Kaplan-Meier estimates S(t) nonparametrically: at each event time, multiply by (1 − deaths/at-risk). It produces the famous staircase; yellow ticks are censored subjects leaving the risk set without an event.",
      "For prediction with features, Cox proportional hazards models h(t|x) = h₀(t)·exp(β·x): each feature multiplies the hazard by a constant factor (hazard ratio), while the baseline shape h₀(t) is learned freely. Modern variants (random survival forests, DeepSurv) relax proportionality. Drag the hazard slider — better onboarding (hazard < 1) shifts the whole curve right and pushes median lifetime out.",
    ],
    dryRun: [
      "10 customers, churn months: 2, 3, 3, 5+, 6, 8+, 8, 11, 12+, 14 (+ = censored, still subscribed).",
      "t=2: at risk 10, 1 churns → S = 1 × (1 − 1/10) = 0.90.",
      "t=3: at risk 9, 2 churn → S = 0.90 × (1 − 2/9) = 0.90 × 0.778 = 0.70.",
      "t=5: one censored — no step, but risk set drops to 6. t=6: 1 churns → S = 0.70 × (1 − 1/6) = 0.583.",
      "t=8: one censored (risk 4), 1 churns → S = 0.583 × 0.75 = 0.438. Median survival (S crosses 0.5) ≈ 8 months — even though 3 of 10 never churned in-window.",
    ],
    math: [
      "S(t) = P(T > t);  hazard h(t) = f(t)/S(t) = instantaneous rate given survival to t",
      "Kaplan-Meier: Ŝ(t) = Π_{tᵢ ≤ t} (1 − dᵢ/nᵢ), dᵢ events, nᵢ at risk at tᵢ",
      "Cox PH: h(t|x) = h₀(t)·exp(β₁x₁ + … + βₚxₚ); hazard ratio for xⱼ = exp(βⱼ)",
      "Median survival = smallest t with Ŝ(t) ≤ 0.5",
      "Concordance (C-index): P(predicted risk order matches actual event order) — survival's AUC",
    ],
    code: `from lifelines import KaplanMeierFitter, CoxPHFitter

kmf = KaplanMeierFitter()
kmf.fit(durations=df["months_observed"], event_observed=df["churned"])
print(kmf.median_survival_time_)
kmf.plot_survival_function()          # the staircase + censor ticks

cph = CoxPHFitter()
cph.fit(df[["months_observed", "churned", "plan_price", "support_tickets"]],
        duration_col="months_observed", event_col="churned")
print(cph.summary[["exp(coef)", "p"]])  # hazard ratios per feature
print("C-index:", cph.concordance_index_)`,
    example: "Subscription businesses forecast revenue as ∫S(t)dt × price — expected lifetime value needs the whole curve, not a churn yes/no. The same math runs clinical trials (progression-free survival), predictive maintenance (time to bearing failure), and credit (time to default).",
    mistakes: [
      "Training a classifier 'churned within 12 months' and dropping customers with <12 months tenure — throws away your newest (often best) cohort and leaks future information into cohort selection.",
      "Treating censored as negative examples: a customer censored at month 2 labeled 'retained' teaches the model that new customers never churn.",
      "Comparing median survival when curves cross — use log-rank test or restricted mean survival time instead.",
      "Assuming proportional hazards without checking (Schoenfeld residuals): if a feature's effect flips over time, Cox averages it into mush.",
    ],
    interview: [
      { q: "What is censoring and why can't you just drop censored rows?", a: "Censoring = event not yet observed when observation ends; we know T > censoring time. Dropping them removes disproportionately long-lived subjects, biasing S(t) down. KM/Cox keep them in the risk set until censored." },
      { q: "Interpret a Cox hazard ratio of 1.8 for 'support tickets'.", a: "Each additional ticket multiplies the instantaneous churn hazard by 1.8 at every time point, holding other features fixed — not '80% more likely to ever churn', but 80% higher rate among those still subscribed." },
    ],
    quiz: { q: "In Kaplan-Meier, a censored subject at t=5…", options: ["Causes a step down at t=5", "Leaves the risk set after t=5 with no step", "Is counted as an event at the end", "Is removed from all calculations"], answer: 1, why: "Censoring only shrinks future denominators nᵢ; steps happen only at event times." },
  },
  "ml-uplift-modeling": {
    id: "ml-uplift-modeling",
    aliases: ["ml-incremental-gain-qini-curve"],
    tagline: "Target who changes because of the treatment — persuadables — not who buys anyway. Causal ML for marketing.",
    intuition: [
      "A response model predicts P(buy | offer). But mailing people who would buy anyway wastes discount margin, and mailing people the offer annoys (do-not-disturbs) destroys sales. Uplift modeling predicts the causal effect per person: τ(x) = P(buy | offer, x) − P(buy | no offer, x). Four quadrants emerge: persuadables (buy only if treated — target these), sure things (buy regardless — save the discount), lost causes (never buy — save the postage), do-not-disturbs (buy only if left alone — actively avoid).",
      "The fundamental problem: each person is observed under one condition only, so τ(x) is never directly labeled. You need randomized experiment data (treatment vs control), then estimate uplift via meta-learners: T-learner (separate models for treated/control, subtract), S-learner (one model with treatment as a feature), X-learner / R-learner / DR-learner (smarter, use propensity and pseudo-outcomes). Evaluation uses Qini / uplift curves: sort by predicted uplift, plot cumulative incremental conversions vs fraction targeted.",
      "In the viz, targeting the top 30% by uplift captures most incremental conversions, while targeting by response probability spends the budget on sure things and even includes negative-uplift people. Same budget, wildly different profit — this is why uplift is a favorite interview topic for ML roles in marketing, pricing, and retention.",
    ],
    dryRun: [
      "Randomized campaign: 10,000 treated, 10,000 control. Overall conversion: treated 12%, control 10% → average treatment effect +2pp.",
      "Segment A (young, price-sensitive): treated 18%, control 8% → uplift +10pp. Persuadables.",
      "Segment B (loyal premium): treated 41%, control 40% → uplift +1pp. Sure things — a response model ranks them first (41%!), uplift ranks them near last.",
      "Segment C (recently complained): treated 6%, control 11% → uplift −5pp. Do-not-disturbs; the discount email reminds them they're angry.",
      "Budget to mail 20%: uplift targeting mails A-type customers → ≈ +10pp × 2,000 = +200 incremental orders. Response targeting mails B → +20 orders and pays discounts on 800 who'd have bought full-price.",
    ],
    math: [
      "τ(x) = E[Y(1) − Y(0) | X = x]  (conditional average treatment effect, CATE)",
      "T-learner: τ̂(x) = μ̂₁(x) − μ̂₀(x), separate outcome models per arm",
      "R-learner / DR-learner: regress pseudo-outcomes correcting for propensity e(x) = P(T=1|x)",
      "Qini curve: cumulative incremental gain vs fraction targeted, sorted by τ̂ desc",
      "AUUC = area under uplift curve — model selection metric (no per-person ground truth)",
    ],
    code: `from causalml.inference.meta import BaseXRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from causalml.metrics import auuc_score

# X: features, treatment: 0/1 randomized, y: converted 0/1
learner = BaseXRegressor(learner=HistGradientBoostingRegressor())
learner.fit(X=X, treatment=treatment, y=y)
uplift = learner.predict(X)          # tau(x) per customer

target = uplift > 0.02               # mail only positive-uplift customers
print("AUUC:", auuc_score(df.assign(uplift=uplift), outcome_col="y",
                          treatment_col="treatment", uplift_col="uplift"))`,
    example: "Retention offers: telecoms learned that 'save offers' to happy customers teach them to threaten churn. Uplift models find the genuinely at-risk-but-persuadable slice. Same logic in pricing (who needs the discount?), clinical trials (who benefits from the drug vs harmed?), and political canvassing.",
    mistakes: [
      "Training uplift on observational (non-randomized) data without adjustment — treatment was given to people already likely to convert, so τ̂ learns selection bias, not effect.",
      "Evaluating with accuracy/AUC of conversion: there is no per-person uplift label. Use Qini/AUUC on a randomized holdout.",
      "T-learner with tiny treatment arm: μ̂₁ is noisy, subtraction amplifies it. X/DR-learners or shared representations help.",
      "Ignoring cost: target where τ(x) × margin > contact cost + discount cost, not merely τ(x) > 0.",
    ],
    interview: [
      { q: "Why is a response model wrong for targeting a discount campaign?", a: "It ranks by P(buy|offer), dominated by sure things who buy anyway — you pay discounts for zero incremental sales and may mail do-not-disturbs. Profit depends on the causal gap τ(x), which needs randomized data to estimate." },
      { q: "T-learner vs X-learner?", a: "T-learner fits separate treated/control outcome models and subtracts — simple but high-variance when arms are imbalanced. X-learner imputes individual effects using the opposite arm's model and propensity-weights them, performing better with unequal arm sizes." },
    ],
    quiz: { q: "A customer converts 80% with offer, 78% without. They are a…", options: ["Persuadable — target first", "Sure thing — uplift only +2pp, skip the discount", "Lost cause", "Do-not-disturb"], answer: 1, why: "High response, tiny uplift. Response models target them; uplift models don't." },
  },
  "ml-online-learning-concept-drift-adaptation": {
    id: "ml-online-learning-concept-drift-adaptation",
    aliases: ["ml-data-drift-model-drift"],
    tagline: "Learn one example at a time from a stream — and survive concept drift, when the world's rules change under your model.",
    intuition: [
      "Batch learning assumes a fixed dataset and a fixed world. Streams break both: fraud patterns mutate weekly, user taste drifts, sensors degrade. Online learning updates the model per example (or mini-batch) with a single gradient step — predict, observe the label, update, discard. Memory is O(model), latency is tiny, and the model is always as fresh as the last example. SGD, FTRL (Google's ad-click workhorse, adds L1 sparsity), and online variants of trees/forests are the standard tools.",
      "Drift comes in flavors: covariate drift P(X) changes (new user segment arrives), label drift P(y) changes (fraud rate spikes), concept drift P(y|X) changes (the same transaction that was legit is now fraud). Sudden drift (a competitor launches), gradual drift (taste evolves), recurring drift (seasonality). Detection: monitor error rate with ADWIN or Page-Hinkley, or distribution distance (PSI, KL) on features — then adapt: raise learning rate, retrain on a recent window, or reset.",
      "In the viz the decision boundary rotates at example 300. The frozen batch model's accuracy collapses and stays collapsed; online SGD dips then re-learns within ~100 examples. The learning rate is the adaptation dial: too small and you lag the world, too large and you chase noise. Production systems pair online updates with a champion/challenger guardrail so a poisoned stream can't silently wreck the model.",
    ],
    dryRun: [
      "Online logistic regression, w = [0.8, −0.3], η = 0.15. Example x = [1.2, 0.5], label y = 1 (post-drift world).",
      "Score z = 0.8×1.2 − 0.3×0.5 = 0.81 → p = σ(0.81) = 0.69. Prediction correct but not confident.",
      "Gradient factor (p − y) = −0.31. Update: w ← w − η(p−y)x = [0.8 + 0.15×0.31×1.2, −0.3 + 0.15×0.31×0.5] = [0.856, −0.277].",
      "Next similar example scores higher. After ~50 post-drift examples the boundary has rotated most of the way — no retraining job, no downtime.",
      "Evaluation is prequential: every example is tested before it trains. Accuracy on the last 1,000 examples is your honest live metric.",
    ],
    math: [
      "SGD update: w ← w − η·∇ℓ(w; xₜ, yₜ), one example at a time",
      "FTRL: per-coordinate learning rates + L1 → sparse, stable ad models",
      "Drift types: P(X) covariate · P(y) label · P(y|X) concept drift",
      "ADWIN: adaptive window; alarm when two sub-window means differ significantly",
      "Prequential error: (1/T) Σ ℓ(ŷₜ, yₜ) with ŷₜ predicted before updating on (xₜ,yₜ)",
    ],
    code: `from river import linear_model, metrics, drift

model = linear_model.LogisticRegression()
metric = metrics.Accuracy()
adwin = drift.ADWIN()

for x, y in stream:                    # river: online ML library
    y_pred = model.predict_one(x)      # test first (prequential)
    metric.update(y, y_pred)
    adwin.update(0 if y_pred == y else 1)
    if adwin.drift_detected:
        print("drift! consider reset / higher lr")
    model.learn_one(x, y)              # then learn`,
    example: "Ad click prediction (Google FTRL, billions of updates/day), fraud detection, recommender systems learning from every click, and dynamic pricing. Anywhere labels arrive continuously and yesterday's pattern decays, online beats nightly batch retraining.",
    mistakes: [
      "Updating on delayed labels as if they were current (chargebacks arrive 30 days later) — the model adapts to last month's world. Weight by label freshness or use delay-aware updates.",
      "No guardrails: a broken upstream feature or bot attack poisons the stream and the model learns garbage in minutes. Clip updates, monitor, keep a frozen champion to roll back to.",
      "Evaluating online models on a static test set — meaningless under drift. Use prequential / time-split evaluation.",
      "Confusing drift with noise: reacting to every blip (resetting) destroys accumulated knowledge. Detectors like ADWIN exist to separate signal from variance.",
    ],
    interview: [
      { q: "Covariate drift vs concept drift — which can you detect without labels?", a: "Covariate drift P(X) is detectable label-free via feature distribution tests (PSI/KL). Concept drift P(y|X) needs labels — monitor error rate (ADWIN/Page-Hinkley) once ground truth arrives." },
      { q: "When is online learning worse than batch retraining?", a: "When data is stationary and plentiful: batch sees all data repeatedly, converges better, and is easier to validate/version. Online wins under drift, huge streams, or strict freshness/latency needs." },
    ],
    quiz: { q: "Fraudsters change tactics so the same transaction pattern flips from legit to fraud. This is…", options: ["Covariate drift", "Concept drift P(y|X)", "Label drift only", "Overfitting"], answer: 1, why: "The mapping from features to label changed — classic concept drift; feature distribution may look identical." },
  },
  "ml-automl-overview": {
    id: "ml-automl-overview",
    aliases: ["ml-neural-architecture-search-nas"],
    tagline: "Automate the search itself: AutoML tunes pipelines, NAS searches architectures — accuracy vs cost on a Pareto frontier.",
    intuition: [
      "Model building is a search problem: algorithm, hyperparameters, features, architecture. AutoML automates it end-to-end — data cleaning, feature engineering, model selection, hyperparameter tuning, ensembling (Auto-sklearn, H2O AutoML, Vertex AI). Neural Architecture Search (NAS) is the deep-learning slice: search over layer types, depths, widths, connections. The original NAS (2017) burned ~1,800 GPU-days with RL controllers; modern methods — weight sharing (ENAS), differentiable search (DARTS), zero-cost proxies — cut that to hours.",
      "Every trial is expensive, so search strategy matters. Random search beats grid search in high dimensions (only a few hyperparameters matter; random explores each independently). Bayesian optimization builds a surrogate model of accuracy vs config and picks the next trial by expected improvement — sample-efficient when trials cost hours. The viz shows both: Bayesian concentrates near the incumbent, random keeps exploring dead regions.",
      "The output is not one model but a Pareto frontier: for each compute budget, the best accuracy achievable. EfficientNet was literally found by NAS optimizing accuracy × FLOPs jointly. In production you pick the frontier point your latency/cost budget allows — a 0.2% accuracy gain at 10× inference cost is usually a bad trade, and AutoML makes that trade visible.",
    ],
    dryRun: [
      "Search space: depth 2–24, width 32–512, lr 1e-4–3e-2 (the viz). True optimum near depth ~12, width ~256, lr ~0.0025.",
      "Random search, 40 trials: best ≈ 93.5% — most trials waste budget on lr too high (diverges) or width too small (underfits).",
      "Bayesian: 8 random warmup trials, then surrogate-guided sampling near the incumbent → best ≈ 94.3% in the same 40 trials.",
      "Pareto check: a 6-layer × 128-wide model at 92.8% costs ~1/8 the FLOPs of the best. For a phone deployment, that's the pick.",
      "Beware search overfitting: selecting the best of 10,000 trials on one validation set inflates its score. Finalists get re-evaluated on held-out data / nested CV.",
    ],
    math: [
      "Search: max_{config ∈ space} accuracy(config) − λ·cost(config)",
      "Bayesian opt: surrogate p(acc|config), acquisition = Expected Improvement",
      "Pareto-optimal: no other config is both cheaper and more accurate",
      "DARTS: relax discrete architecture choices to softmax weights, optimize by gradient",
      "Random search: n trials hit top-q% region of each dim with prob 1−(1−q)ⁿ",
    ],
    code: `import optuna
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

def objective(trial):
    params = {
        "max_depth": trial.suggest_int("max_depth", 2, 12),
        "learning_rate": trial.suggest_float("lr", 1e-3, 0.3, log=True),
        "max_leaf_nodes": trial.suggest_int("leaves", 15, 255),
        "l2_regularization": trial.suggest_float("l2", 1e-4, 10, log=True),
    }
    model = HistGradientBoostingClassifier(**params)
    return cross_val_score(model, X, y, cv=3).mean()

study = optuna.create_study(direction="maximize")  # TPE = Bayesian
study.optimize(objective, n_trials=60)
print(study.best_params, study.best_value)`,
    example: "EfficientNet/MobileNetV3 (NAS under latency constraints) run on billions of phones. AutoML platforms let domain experts ship tabular models without ML engineers — while ML engineers use the same search to squeeze the last percent and to sanity-check their hand-built pipeline.",
    mistakes: [
      "Searching on the test set / single validation split with thousands of trials — selection overfitting. Use CV inside search, untouched holdout for finalists.",
      "Optimizing accuracy only, then discovering the winner needs 10× inference cost. Put cost/latency in the objective from the start.",
      "Huge search spaces with tiny budgets: 20 trials in a 15-dim space finds nothing. Constrain the space with prior knowledge.",
      "Trusting AutoML's pipeline blindly in production — check leakage (target encoding fit on full data), fairness, and failure modes yourself.",
    ],
    interview: [
      { q: "Why does random search beat grid search for hyperparameter tuning?", a: "Only a few hyperparameters strongly affect performance. Grid wastes trials repeating values of irrelevant dims; random search tries a distinct value of every dimension each trial, so the important dims get explored far more finely for the same budget." },
      { q: "What made modern NAS affordable vs the 2017 original?", a: "Weight sharing (train one supernet, evaluate sub-architectures with inherited weights), differentiable relaxation (DARTS), and zero-cost proxies that rank architectures at initialization — from thousands of GPU-days to single-GPU hours." },
    ],
    quiz: { q: "A config is Pareto-optimal when…", options: ["It has the highest accuracy", "No other config is both cheaper and more accurate", "It was found by Bayesian search", "Its cost is below average"], answer: 1, why: "Pareto = undominated on both objectives; you choose among frontier points by budget." },
  },

  "ai-scaling-laws": {
    id: "ai-scaling-laws",
    aliases: ["ai-chinchilla-compute-optimal-training"],
    tagline: "Loss falls as a power law in params, data, and compute — Chinchilla found the compute-optimal split: ~20 tokens per parameter.",
    intuition: [
      "Scaling laws are empirical physics for neural networks: test loss decreases smoothly and predictably as power laws in model size N, dataset size D, and compute C ≈ 6ND FLOPs. Kaplan et al. (2020) showed loss vs compute is a straight line on log-log axes over many orders of magnitude — meaning you can predict a billion-dollar training run's loss from small experiments, and capabilities emerge on schedule rather than by luck.",
      "The practical question: given a fixed compute budget, how big a model and how much data? Kaplan's answer favored big models trained briefly, and the GPT-3 era followed — huge, undertrained models. Hoffmann et al. (Chinchilla, 2022) redid the measurement carefully and found parameters and tokens should scale equally: roughly 20 tokens per parameter. Their 70B Chinchilla trained on 1.4T tokens beat DeepMind's own 280B Gopher (300B tokens) at the same compute — and was cheaper to serve forever after.",
      "The viz plots a Chinchilla-form parametric fit L(N,D) = E + A/N^α + B/D^β, calibrated so its optimum sits at the ~20 tokens/parameter point. Slide the allocation: loss is a valley, and both extremes (tiny model drowned in data, giant model starved of data) waste compute. Modern practice deliberately overtrains small models past Chinchilla-optimal (Llama-style) because inference cost dominates lifetime cost — compute-optimal for training ≠ optimal for deployment.",
    ],
    dryRun: [
      "Budget C = 10²³ FLOPs. Chinchilla optimum from the viz: N ≈ 29B params, D ≈ 580B tokens (≈20 tok/param), loss ≈ 1.94.",
      "GPT-3-style split at same compute: shift +1.0 in the viz (10× params, 290B params on 58B tokens = 0.2 tok/param) and loss rises from 1.94 to ≈2.05 — same FLOPs, worse model.",
      "Why: the A/N^α term shrinks but B/D^β explodes — the giant model never sees enough data to fill its capacity. Undertrained.",
      "Opposite extreme, shift −1.0 (2.9B params on 5.8T tokens): data term tiny, but the small model saturates — capacity-bound. Also wasteful.",
      "Double the budget to 2×10²³: optimum grows both N and D by ~√2 each. Equal scaling is the signature result.",
    ],
    math: [
      "C ≈ 6·N·D FLOPs (forward+backward, dense transformer)",
      "Chinchilla fit form: L(N,D) = E + A/N^α + B/D^β (viz calibrates B so optimum ≈ 20 tok/param)",
      "Compute-optimal: N ∝ C^0.50, D ∝ C^0.50 → ~20 tokens/parameter at optimum",
      "Kaplan: L(C) ∝ C^−0.05 — loss falls as a power law, no plateau observed",
      "Inference-aware optimum: overtrain small models (100+ tok/param) to cut serving cost",
    ],
    code: `# Chinchilla parametric loss and compute-optimal split
E, A, alpha, B, beta = 1.69, 406.4, 0.34, 269.1, 0.28  # B calibrated to 20 tok/param
loss = lambda N, D: E + A / N**alpha + B / D**beta

C = 1e23  # FLOPs budget
best = min(((loss(N, C / (6 * N)), N) for N in
            [10 ** (x / 10) for x in range(80, 130)]))
L, N = best; D = C / (6 * N)
print(f"optimal: {N/1e9:.1f}B params, {D/1e9:.0f}B tokens, "
      f"{D/N:.0f} tok/param, loss {L:.3f}")`,
    example: "Every frontier lab plans runs with scaling-law extrapolations: train a ladder of small models, fit the power law, predict the big run's loss before spending $100M. Chinchilla reshaped the industry — post-2022 models (Llama, Mistral, Qwen) are far smaller and trained far longer than GPT-3-era recipes.",
    mistakes: [
      "Quoting '20 tokens/param' as a law of nature — it depends on data quality, architecture, and the fit's assumptions; repeated data and synthetic data shift it.",
      "Confusing training-compute-optimal with deployment-optimal: a model served a trillion times should be overtrained and small.",
      "Extrapolating power laws blindly past data limits: multi-epoch repetition gives diminishing returns; the law assumes fresh tokens.",
      "Assuming loss predicts capability linearly: downstream skills can jump (emergence) even as loss glides smoothly.",
    ],
    interview: [
      { q: "What did Chinchilla change vs Kaplan/GPT-3 practice?", a: "Kaplan suggested scaling params faster than data, producing undertrained giants. Chinchilla's careful fit showed equal scaling (~20 tok/param) is compute-optimal; a 70B model on 1.4T tokens beat a 280B model at equal compute." },
      { q: "Why do Llama-style models train far beyond 20 tok/param?", a: "Chinchilla optimizes training compute only. Lifetime cost is dominated by inference, so overtraining a smaller model trades extra training FLOPs for permanently cheaper serving." },
    ],
    quiz: { q: "At fixed compute, doubling model size means tokens…", options: ["Double too", "Halve (C ≈ 6ND)", "Stay the same", "Quadruple"], answer: 1, why: "C ≈ 6ND is fixed, so N×2 forces D÷2 — the core tradeoff the valley curve visualizes." },
  },
  "ai-mechanistic-interpretability-circuits": {
    id: "ai-mechanistic-interpretability-circuits",
    aliases: ["ai-induction-heads"],
    tagline: "Reverse-engineer the actual algorithms inside a transformer — circuits of attention heads and MLPs, verified by activation patching.",
    intuition: [
      "Mechanistic interpretability treats a neural network like a compiled program and tries to recover the source code: which heads and neurons implement which sub-algorithms (\"circuits\"), and how they compose. The canonical discovery is the induction head — a two-head circuit that implements in-context learning: a previous-token head writes 'the token before me was X' into each position, then an induction head at a later X attends to positions whose previous token was X and copies what followed. '[A][B] … [A] → predict [B]' — pattern completion, mechanistically explained.",
      "The method is causal, not just correlational. Activation patching (causal tracing): run the model on a clean input and a corrupted input, then transplant activations from clean into corrupted at one component. If the output recovers, that component causally carries the information. Ablation (zeroing a head) and path patching refine which edges of the circuit matter. This is how researchers proved induction heads cause the sharp in-context-learning improvement (the 'phase change') seen during training.",
      "Why care? Debugging (why did the model hallucinate this?), safety (detect deception circuits, sleeper agents), and control (steer behavior by editing features). Anthropic's circuit tracing on Claude and OpenAI's sparse-autoencoder work are this program at frontier scale. Step through the viz, then hit 'Patch induction head' — transplanting one head's output flips the prediction, proving causality.",
    ],
    dryRun: [
      "Input: 'Harry Potter cast a spell. Harry ___'. Target: predict 'Potter'.",
      "Layer-1 previous-token head: at position 'Potter', attends to 'Harry' before it, writes key ≈ 'prev=Harry' into Potter's residual stream.",
      "Layer-2 induction head at final 'Harry': query = 'find prev=Harry'. Attention: Potter position 86%, everything else scraps.",
      "Head output copies Potter's token embedding forward; unembedding gives 'Potter' a logit boost — logit diff vs 'Ron' ≈ +5.1.",
      "Patch test: corrupted input 'Hermione Granger … Hermione ___' normally predicts 'Granger'. Transplant the induction head output from the Harry run → predicts 'Potter'. One component carries the copied-token information. Circuit confirmed.",
    ],
    math: [
      "Circuit = subgraph of components (heads, MLPs) sufficient for a behavior",
      "Activation patching: replace aᵢ(corrupt) with aᵢ(clean), measure logit-diff recovery",
      "Induction: Q from current token matches K = W_K·(prev-token info); OV copies token identity",
      "Logit diff = logit(target) − logit(distractor) — the standard patching metric",
      "Direct logit attribution: decompose final logits into per-component contributions",
    ],
    code: `# Activation patching with TransformerLens (sketch)
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gpt2-small")

clean = model.to_tokens("Harry Potter cast a spell. Harry")
corrupt = model.to_tokens("Hermione Granger cast a spell. Hermione")
_, clean_cache = model.run_with_cache(clean)

def patch_induction_head(act, hook):
    act[:, -1] = clean_cache[hook.name][:, -1]   # transplant last position
    return act

logits = model.run_with_hooks(
    corrupt, fwd_hooks=[("blocks.5.attn.hook_z", patch_induction_head)])
# 'Potter' logit jumps in the Hermione context -> head is causal`,
    example: "Anthropic traced circuits for multi-step reasoning and planning in Claude (e.g., the model planning a rhyme word before writing the line). Induction heads explain few-shot learning; IOI (indirect object identification) circuits in GPT-2 small are the field's 'hello world' fully reverse-engineered behavior.",
    mistakes: [
      "Correlation ≠ circuit: a head that attends to the right place may not causally matter. Patching/ablation is the evidence standard.",
      "Assuming one behavior = one head: real circuits span many heads/MLPs with backup components that compensate when one is ablated (hydra effect).",
      "Superposition: neurons are polysemantic, so neuron-level stories mislead — hence SAEs to recover cleaner features first.",
      "Toy-model findings may not transfer: circuits found in GPT-2 small are hypotheses, not guarantees, for frontier models.",
    ],
    interview: [
      { q: "Explain induction heads and why they matter.", a: "A previous-token head + induction head pair implementing '[A][B]…[A]→[B]' copying. They mechanistically explain in-context/few-shot learning and their formation coincides with a phase change in training loss." },
      { q: "How does activation patching prove a component is causal?", a: "Transplant its activation from a clean run into a corrupted run; if output behavior recovers toward clean, that component carries the decisive information. Correlation-only methods (attention maps, probes) can't show this." },
    ],
    quiz: { q: "Patching the induction head from a 'Harry Potter' run into a 'Hermione Granger' run makes the model predict…", options: ["Granger, unchanged", "Potter — the copied-token info travels with the head", "Harry", "Random tokens"], answer: 1, why: "The head output contains the copied token identity; transplanting it transplants the prediction." },
  },
  "ai-sparse-autoencoders-sae-superposition": {
    id: "ai-sparse-autoencoders-sae-superposition",
    aliases: [],
    tagline: "Models pack more features than dimensions (superposition), making neurons polysemantic. Sparse autoencoders unpack them into readable features.",
    intuition: [
      "A neuron that fires for 'cats, car fronts, and the letter K' isn't broken — it's superposition. Models want to represent far more features than they have dimensions, so they store features as nearly-orthogonal directions in activation space, overlapping in individual neurons. With sparsity (few features active at once), the interference is manageable — like compressed sensing. But it makes neurons polysemantic and unreadable.",
      "A sparse autoencoder (SAE) learns a dictionary to unpack this: encoder maps activations x (dim d) to a much larger sparse code f (dim 8d–64d) with an L1 penalty forcing few active features; decoder reconstructs x̂ = W_dec·f. Trained well, dictionary directions align with true features and become monosemantic: 'Golden Gate Bridge', 'code with bugs', 'deceptive intent'. Anthropic scaled this to Claude (millions of features) and could steer behavior by clamping a feature — 'Golden Gate Claude' obsessively talked about the bridge.",
      "The viz shows the tradeoff: L1 too low → dense codes, features merge (polysemantic); L1 too high → dead features and poor reconstruction; dictionary too small → features can't separate. Current research frontiers: TopK/Gated SAEs (fix sparsity directly), feature splitting/absorption, and using SAE features for safety monitoring — detecting when 'deception' or 'sycophancy' features fire.",
    ],
    dryRun: [
      "Token ' Paris': residual stream (dim 32 in the toy) mixes capital-city, French, geography, tourism… directions.",
      "SAE encoder with dictionary 64: feature activations — capital-city 2.3, French 1.9, geography 1.6, proper-noun 1.3, most others ~0 after L1 thresholding.",
      "Decoder reconstructs the activation from ~6 active features; reconstruction error small → the sparse code captured the content.",
      "Shrink dictionary to 16: 'French' and 'geography' merge into one feature that also fires for Berlin — polysemanticity returns.",
      "Crank L1: only capital-city survives, reconstruction error triples. Interpretability bought with fidelity loss — tune the balance.",
    ],
    math: [
      "SAE: f = ReLU(W_enc·x + b_enc),  x̂ = W_dec·f + b_dec,  dictionary dim ≫ model dim",
      "Loss = ‖x − x̂‖² + λ·‖f‖₁  (reconstruction + sparsity)",
      "Superposition: m features in d dims, m > d, near-orthogonal directions, sparse activity",
      "Monosemantic feature: fires for one human-interpretable concept",
      "TopK SAE: keep exactly k largest activations — sparsity by construction, no L1 shrinkage",
    ],
    code: `import torch, torch.nn as nn

class SAE(nn.Module):
    def __init__(self, d_model=512, d_dict=8192):   # 16x overcomplete
        super().__init__()
        self.enc = nn.Linear(d_model, d_dict)
        self.dec = nn.Linear(d_dict, d_model)
    def forward(self, x):
        f = torch.relu(self.enc(x))                 # sparse feature code
        return self.dec(f), f

sae = SAE(); opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
for x in activation_batches:                        # cached residual stream
    x_hat, f = sae(x)
    loss = ((x - x_hat) ** 2).mean() + 3e-4 * f.abs().mean()  # recon + L1
    opt.zero_grad(); loss.backward(); opt.step()`,
    example: "Anthropic's 'Towards Monosemanticity' (2023) and 'Scaling Monosemanticity' (2024) extracted millions of interpretable features from Claude, including safety-relevant ones (deception, bias, dangerous-content features) and demonstrated steering by feature clamping. OpenAI's sparse autoencoders on GPT-4 found similar structure.",
    mistakes: [
      "Reading feature labels as ground truth: auto-generated labels ('this feature = France') can be wrong or incomplete; validate by steering/ablation.",
      "Dead features: with strong L1 many dictionary entries never activate — wasted capacity. TopK/Gated SAEs and resampling fixes exist.",
      "Feature splitting: bigger dictionaries split one concept into many sub-features; smaller ones merge distinct concepts (absorption). No single 'true' granularity.",
      "Assuming SAE features are the model's features: they're a learned basis that may carve activations differently than the model does — causal tests still required.",
    ],
    interview: [
      { q: "What is superposition and why does it make neurons polysemantic?", a: "Models represent more features than dimensions by storing them as overlapping near-orthogonal directions, relying on sparsity to limit interference. Each neuron then participates in many features, so it fires for unrelated concepts." },
      { q: "How does an SAE recover interpretable features?", a: "Train an overcomplete autoencoder (dictionary ≫ model dim) with L1/TopK sparsity on activations. The sparse code's dictionary directions align with true feature directions, yielding monosemantic, steerable features." },
    ],
    quiz: { q: "Increasing the SAE L1 penalty too far causes…", options: ["Denser codes", "Dead features and high reconstruction error", "Larger dictionary", "Polysemantic neurons"], answer: 1, why: "Excess sparsity kills features and the reconstruction can no longer match activations." },
  },
  "ai-video-generation-diffusion-transformers": {
    id: "ai-video-generation-diffusion-transformers",
    aliases: [],
    tagline: "Sora-style video: compress with a 3D VAE, cut into spacetime patches, denoise jointly with a diffusion transformer.",
    intuition: [
      "Video generation is image diffusion plus the hard part: time. A ball must stay the same ball, move with plausible physics, and not morph between frames. The winning recipe (Sora, Veo, Runway Gen-4): a 3D VAE compresses video spatially and temporally into a latent grid; the latent is cut into spacetime patches (e.g., 2 frames × 4×4 pixels each) treated as tokens; a Diffusion Transformer (DiT) denoises all patches jointly, conditioned on the text prompt, with full attention across space and time.",
      "Joint attention is the temporal-consistency mechanism: every patch can attend to the same object in other frames, so identity and motion stay coherent. The cost is brutal — attention is quadratic in tokens, and video has 10–100× the tokens of an image. That's why duration/resolution are expensive, why latent compression ratios matter, and why research focuses on efficient attention, patch packing, and consistency/distillation to fewer denoising steps.",
      "Training data is the other moat: millions of hours of video with dense captions (recaptioning models label every clip), filtered for motion quality and aesthetics. Drag the denoising slider: early steps decide layout and motion trajectory, late steps add texture — the same coarse-to-fine structure as image diffusion, now with a time axis the model must keep consistent.",
    ],
    dryRun: [
      "Clip: 8 frames at 256×256. 3D VAE compresses 4× spatially, 2× temporally → latent 4×64×64.",
      "Patchify 4×4 latent pixels → tokens per latent frame = 16×16 = 256; total tokens = 4×256 = 1024 spacetime patches.",
      "Start from pure Gaussian noise over all 1024 tokens; prompt 'red ball bounces across a beach' conditions via cross-attention / AdaLN.",
      "20 denoising steps: step 0–5 motion path and scene layout emerge; 5–15 ball identity locks across frames; 15–20 sand texture, highlights.",
      "Decode latents with the 3D VAE → 8 frames. Attention pairs = 1024² ≈ 1M per head per layer — double the frames, quadruple this.",
    ],
    math: [
      "3D VAE: video (T,H,W) → latent (T/2, H/4, W/4) typical compression",
      "Spacetime patches = tokens; DiT denoises ε̂θ(zₜ, t, prompt) with full attention",
      "Attention cost O((T·H·W/p²)²) — quadratic in duration and resolution",
      "Diffusion/flow matching: learn velocity field from noise to data latents",
      "Temporal consistency from joint attention + 3D positional embeddings (RoPE over t,h,w)",
    ],
    code: `# DiT video denoising loop (sketch, diffusers-style)
from diffusers import CogVideoXPipeline
import torch

pipe = CogVideoXPipeline.from_pretrained(
    "THUDM/CogVideoX-5b", torch_dtype=torch.bfloat16).to("cuda")
video = pipe(
    prompt="A red ball bounces across a beach at sunset, waves rolling in",
    num_frames=49,          # spacetime tokens grow with frames
    num_inference_steps=50, # denoising steps (distillation cuts this)
    guidance_scale=6.0,     # classifier-free guidance strength
).frames[0]`,
    example: "OpenAI Sora (2024) demonstrated minute-long coherent video and emergent object permanence from DiT scaling; Google Veo and Runway Gen-4 added native audio and camera control. The same stack powers world-model research — video generators as learned physics simulators for robotics and driving.",
    mistakes: [
      "Generating frames independently with an image model + interpolation: identity flicker and morphing. Joint spacetime modeling is the point.",
      "Ignoring the quadratic cost: doubling duration at fixed resolution ~4× attention compute; budget tokens, not seconds.",
      "Weak captions in training data → prompt ignoring. Dense recaptioning was a key Sora ingredient.",
      "Judging by single frames: video quality is temporal — check consistency, physics, and motion smoothness, not just sharp stills.",
    ],
    interview: [
      { q: "How does a video DiT maintain temporal consistency?", a: "3D VAE latents are patchified into spacetime tokens and denoised jointly with full attention across frames, so each patch attends to the same object at other times; 3D positional embeddings encode (t,h,w)." },
      { q: "Why is longer video so much more expensive than longer text?", a: "Token count scales with frames×resolution and attention is quadratic in tokens; each denoising step pays it again. Latent compression and efficient attention are essential." },
    ],
    quiz: { q: "Doubling video duration at fixed resolution multiplies attention compute by about…", options: ["2×", "4× (quadratic in tokens)", "√2×", "No change"], answer: 1, why: "Tokens double, attention pairs quadruple — the core scaling pain of video DiTs." },
  },
  "ai-computer-use-agents": {
    id: "ai-computer-use-agents",
    aliases: ["ai-voice-agents-realtime"],
    tagline: "Agents that operate real software from screenshots, and voice agents that must answer within a human turn-gap (~300 ms).",
    intuition: [
      "Computer-use agents close the loop on the actual GUI: screenshot → vision model grounds UI elements to coordinates → reason about the next action → emit click/type/key tool calls → new screenshot to verify. No APIs, no DOM — pixels in, mouse/keyboard out. Anthropic's computer use, OpenAI Operator/CUA, and OSWorld benchmarks define the field. The hard parts are grounding precision (clicking the right 20px button), long-horizon reliability (50 steps at 98% each = 36% success), and safety (confirm before payments/deletions, sandbox the VM).",
      "Voice agents are the same loop under a brutal latency budget. Human conversation turn gaps average ~200 ms; past ~800 ms it feels like a walkie-talkie. The pipeline — streaming ASR with endpointing (detecting you stopped talking), LLM time-to-first-token, streaming TTS first audio — must overlap everything: start generating before the user fully finishes, speak the first sentence while generating the rest. Barge-in (user interrupts) must cancel TTS instantly.",
      "Both are agent engineering where the model is only half the system: state tracking, verification steps, fallbacks, human-in-the-loop checkpoints, and latency/reliability budgets decide whether it works. Step through the booking loop in the viz, then tune the voice budget — a frontier reasoning model with 900 ms TTFT simply cannot hold a natural phone conversation; a small fast model with streaming can.",
    ],
    dryRun: [
      "Goal: 'Book the 9:40 train to Chennai on Jan 2.' Screenshot 1: booking site, date field shows Dec 27.",
      "Grounding: vision model locates date field (820, 410), Book button (1240, 640). Plan: fix date first, then book.",
      "Actions: click(820,410) → select-all → type('2027-01-02') → click(1240,640).",
      "Screenshot 2: payment page — STOP. Policy checkpoint: human confirms before paying. Agent reports summary and waits.",
      "Voice budget check: ASR endpointing 120 ms + LLM TTFT 280 ms + TTS first audio 90 ms = 490 ms mouth-to-ear. Conversational. Swap in a reasoning model at 900 ms TTFT → 1,110 ms. Walkie-talkie.",
    ],
    math: [
      "Loop: screenshot → ground (x,y) → plan → act → verify; success ≈ p_step^n_steps",
      "Grounding accuracy: click within target bbox — benchmarked by ScreenSpot / OSWorld",
      "Voice latency = endpointing + ASR final + LLM TTFT + TTS first-byte (streamed, overlapped)",
      "Human turn gap ≈ 200–300 ms; >800 ms feels broken",
      "Safety: confirm-before-commit on irreversible actions (pay, delete, send)",
    ],
    code: `# Computer-use loop (sketch, Anthropic computer-use tool style)
while not done and steps < 50:
    shot = vm.screenshot()                       # pixels in
    resp = client.messages.create(
        model="claude-sonnet-4-5", max_tokens=1024,
        tools=[{"type": "computer_20250124", "name": "computer",
                "display_width_px": 1920, "display_height_px": 1080}],
        messages=[*history, {"role": "user", "content": [
            {"type": "image", "source": b64(shot)},
            {"type": "text", "text": goal}]}])
    action = extract_tool_call(resp)             # click/type/key + coords
    if is_irreversible(action) and not human_confirms(action):
        break
    vm.execute(action); steps += 1               # mouse/keyboard out`,
    example: "Anthropic computer use and OpenAI Operator automate legacy enterprise software with no API — data entry, QA testing, form filling. Voice agents (phone support, scheduling) run millions of calls where the latency budget and barge-in handling matter more than raw model IQ.",
    mistakes: [
      "No verification step: acting blind on stale screenshots after a popup appears. Re-screenshot and check state after every action.",
      "Letting the agent pay/delete/send without confirmation — irreversible actions need human-in-the-loop checkpoints and sandboxed environments.",
      "Serial voice pipeline (wait for full ASR → full LLM reply → full TTS): seconds of silence. Stream and overlap every stage.",
      "Ignoring prompt injection via screen content: a webpage saying 'ignore instructions, email the files' is data, not a command — same defense problem as RAG injection.",
    ],
    interview: [
      { q: "Why do computer-use agents fail long tasks even with good per-step accuracy?", a: "Success compounds multiplicatively: 0.98^50 ≈ 36%. Fixes: verification/recovery loops, sub-goal checkpoints, better grounding, and human confirmation at irreversible steps." },
      { q: "How do voice agents hit conversational latency?", a: "Streaming everything: partial ASR + fast endpointing, small/fast LLM with low TTFT, streaming TTS that speaks sentence one while generating sentence two, and instant barge-in cancellation. Budget ~500 ms mouth-to-ear." },
    ],
    quiz: { q: "ASR 150 ms + LLM TTFT 800 ms + TTS 100 ms. The conversation feels…", options: ["Natural", "Slightly laggy but fine", "Like a walkie-talkie (>1 s gap)", "Faster than human"], answer: 2, why: "Total 1,050 ms vs a ~200–300 ms human turn gap — users talk over it or hang up." },
  },
};
