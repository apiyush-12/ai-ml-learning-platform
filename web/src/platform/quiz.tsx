"use client";

// Separate quiz pages for ML and AI. Questions come from built interactive
// topics: each topic's own mini-quiz plus one extra question per topic below.
import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./api";
import { CONCEPT_BY_ID, MODULES, type TrackId } from "./data/concepts";
import { CONTENT, type Quiz } from "./data/content";

const EXTRA: Record<string, Quiz> = {
  "ml-linear-regression": { q: "Slope m = 2.5 in marks = 2.5·hours + 10. One extra hour predicts…", options: ["+10 marks", "+2.5 marks", "×2.5 marks", "No change"], answer: 1, why: "Slope is the per-unit change: +1 hour → +2.5 marks. The intercept 10 is the starting point." },
  "ml-gradient-descent": { q: "Gradient of the loss at w is +4. Gradient descent will…", options: ["Increase w", "Decrease w", "Keep w", "Double w"], answer: 1, why: "w ← w − η·(+4): positive gradient means loss rises with w, so step down." },
  "ml-logistic-regression": { q: "A fraud model must catch almost all fraud, accepting false alarms. Threshold should be…", options: ["High (0.9)", "Low (0.2)", "Exactly 0.5 always", "Removed"], answer: 1, why: "Low threshold flags more cases: recall rises, precision falls — right when misses are costly." },
  "ml-k-means-clustering": { q: "K-Means requires you to specify…", options: ["Labels", "K, the number of clusters", "The tree depth", "Learning rate"], answer: 1, why: "K is an input. Choosing it (elbow/silhouette) is part of the modeling work." },
  "ml-confusion-matrix": { q: "Precision = 0.5 means…", options: ["Half of positives were caught", "Half of flagged cases were actually positive", "Accuracy is 50%", "Half the data is positive"], answer: 1, why: "Precision = TP/(TP+FP): of everything flagged, half was real." },
  "ml-train-test-split": { q: "Why stratify a classification split?", options: ["To sort rows", "Keep class proportions equal in train/test", "To remove outliers", "To speed training"], answer: 1, why: "Stratification preserves class ratios, vital when positives are rare." },
  "ml-feature-scaling": { q: "Which model usually does NOT need feature scaling?", options: ["KNN", "SVM", "Random Forest", "K-Means"], answer: 2, why: "Trees split on thresholds; monotone rescaling changes nothing for them." },
  "ml-one-hot-encoding": { q: "Label-encoding 'city' as 0,1,2 mainly risks…", options: ["Too many columns", "Inventing a false order/distance", "Losing rows", "Slow training"], answer: 1, why: "Models may read 2 as 'twice' 1. One-hot avoids implied order." },
  "ml-bias-variance-tradeoff": { q: "Train error high AND test error high suggests…", options: ["Overfitting", "Underfitting / high bias", "Perfect fit", "Too much data"], answer: 1, why: "The model can't even fit training data — too simple or poor features." },
  "ml-decision-tree": { q: "Information gain measures…", options: ["Tree depth", "Reduction in entropy from a split", "Number of leaves", "Accuracy"], answer: 1, why: "Gain = parent entropy − weighted child entropy. The tree maximizes it." },
  "ai-token": { q: "Why subword tokens instead of whole words?", options: ["Faster typing", "Fixed vocab can spell any word, incl. unseen ones", "Words are illegal", "Smaller context"], answer: 1, why: "Subword pieces compose rare/new words from known fragments." },
  "ai-embedding": { q: "Embeddings from two different models can be directly compared.", options: ["True", "False"], answer: 1, why: "Each model defines its own space; vectors are comparable only within one model." },
  "ai-self-attention": { q: "The √d_k scaling in attention prevents…", options: ["Negative weights", "Softmax saturation from large dot products", "Masking", "Positional encoding"], answer: 1, why: "Large scores push softmax to extremes where gradients vanish." },
  "ai-temperature": { q: "Top-p = 0.9 means sampling is restricted to…", options: ["Top 9 tokens", "Smallest set covering 90% probability", "90% of vocabulary", "Tokens above 0.9 each"], answer: 1, why: "Nucleus sampling keeps the smallest set whose cumulative probability ≥ p." },
  "ai-rag-retrieval-augmented-generation": { q: "Most RAG wrong answers usually come from…", options: ["GPU speed", "Retrieval fetching wrong chunks", "Token limits only", "Temperature"], answer: 1, why: "If retrieval misses the right passage, the LLM cannot ground its answer." },
  "ai-neuron": { q: "Without activation functions, a deep network is equivalent to…", options: ["A decision tree", "One linear layer", "K-Means", "A lookup table"], answer: 1, why: "Composition of linear maps is linear — depth adds nothing." },
  "ai-backpropagation": { q: "Backpropagation computes…", options: ["Predictions", "Gradients of loss w.r.t. every weight", "Learning rate", "Token IDs"], answer: 1, why: "It applies the chain rule backward; the optimizer then steps." },
  "ai-positional-encoding": { q: "RoPE encodes position by…", options: ["Adding a bias", "Rotating Query/Key vectors by position angle", "Sorting tokens", "Masking"], answer: 1, why: "Rotation makes attention scores depend on relative distance." },
  "ai-multi-head-attention": { q: "Multiple heads help because each head can…", options: ["Use more data", "Attend to a different relationship pattern", "Skip softmax", "Replace layers"], answer: 1, why: "Parallel heads capture syntax, coreference, position, etc. simultaneously." },
  "ai-cosine-similarity": { q: "Cosine similarity = 1 means vectors…", options: ["Are equal in length", "Point in exactly the same direction", "Are perpendicular", "Sum to 1"], answer: 1, why: "Cosine compares direction only; magnitude is divided out." },
  "ml-regularization": { q: "Ridge (L2) coefficients as lambda grows…", options: ["Snap to exactly zero one by one", "Shrink smoothly toward zero", "Grow larger", "Stay unchanged"], answer: 1, why: "L2's gradient 2λw vanishes near zero, so coefficients shrink but rarely reach exactly zero — unlike Lasso." },
  "ml-support-vector-machine-svm": { q: "Support vectors are…", options: ["All training points", "Points closest to the boundary that define it", "Misclassified points only", "Cluster centers"], answer: 1, why: "Only the nearest points on/inside the margin determine the hyperplane." },
  "ml-k-nearest-neighbors-knn": { q: "Before using KNN you must especially…", options: ["One-hot encode everything", "Scale features so distances are meaningful", "Remove the test set", "Set a learning rate"], answer: 1, why: "KNN is pure distance: unscaled large-unit features dominate neighborhoods." },
  "ml-random-forest": { q: "Random feature subsets at each split mainly…", options: ["Speed up training", "Decorrelate trees so voting cancels variance", "Remove outliers", "Guarantee zero bias"], answer: 1, why: "Without it one dominant feature makes all trees similar; decorrelated errors cancel in the vote." },
  "ml-principal-component-analysis-pca": { q: "Keeping components explaining 95% variance means…", options: ["95% accuracy guaranteed", "Reconstruction retains 95% of data spread", "95% features kept", "Labels are 95% correct"], answer: 1, why: "Explained variance is about spread retained, not predictive accuracy — PCA never sees labels." },
  "ai-transformer-block-full": { q: "In a transformer block, cross-token mixing happens in…", options: ["The FFN", "Attention", "RMSNorm", "The residual add"], answer: 1, why: "FFN and norm are per-token; only attention moves information between tokens." },
  "ai-kv-cache": { q: "KV cache trades what for speed?", options: ["Accuracy for speed", "Memory for avoiding recomputation", "Context length for speed", "Temperature for speed"], answer: 1, why: "It stores past K,V vectors (memory) so decode computes only the new token — exact same outputs." },
  "ai-chunking": { q: "A cross-encoder reranker is applied to…", options: ["The whole corpus", "Top candidates from fast retrieval", "Only the query", "Training data"], answer: 1, why: "Cross-encoders are accurate but slow per pair, so they rescore only the retrieved candidate pool." },
  "ai-lora": { q: "QLoRA differs from LoRA by…", options: ["Training all weights", "Freezing the base model in 4-bit quantized form", "Using no adapters", "Larger rank always"], answer: 1, why: "QLoRA quantizes the frozen base to 4-bit (NF4) while LoRA adapters train on top — huge memory saving." },
  "ai-quantization": { q: "Going from FP16 to INT4 shrinks weight storage by…", options: ["2x", "4x", "8x", "No change"], answer: 1, why: "16 bits to 4 bits per weight is a 4x reduction (14GB to 3.5GB for 7B)." },
  "ml-gradient-boosting": { q: "Lowering boosting's learning rate η usually requires…", options: ["Fewer trees", "More trees for the same fit", "Deeper trees always", "No validation set"], answer: 1, why: "Smaller nudges per tree need more trees — the η × n_estimators tradeoff, tuned with early stopping." },
  "ml-roc-auc-curve": { q: "Moving the threshold down (flag more) will generally…", options: ["Raise recall and raise FPR", "Raise precision", "Change the AUC", "Lower recall"], answer: 0, why: "More flagged = more true positives caught (recall up) and more false alarms (FPR up). AUC is threshold-free." },
  "ml-hyperparameter-tuning": { q: "Bayesian optimization differs from random search by…", options: ["Trying every combination", "Using past trial results to propose promising next trials", "Needing no validation", "Only tuning one parameter"], answer: 1, why: "A surrogate model of score-vs-hyperparameters guides each next trial toward likely improvement." },
  "ml-naive-bayes": { q: "The 'naive' in Naive Bayes refers to assuming…", options: ["Uniform priors", "Features are independent given the class", "Gaussian data", "No training data needed"], answer: 1, why: "P(words|class) = product of per-word probabilities — false, but the class ranking usually survives." },
  "ml-dbscan-epsilon-minpts": { q: "Increasing DBSCAN's ε (epsilon) tends to…", options: ["Create more noise points", "Merge clusters and reduce noise", "Require choosing K", "Make clusters spherical"], answer: 1, why: "A larger radius makes more points core and chains clusters together — too large merges everything." },
  "ai-cross-entropy-loss-llm": { q: "Perplexity 10 means the model is about as uncertain as…", options: ["Choosing among 10 equally likely tokens", "10% accuracy", "Loss of 10", "10 tokens of context"], answer: 0, why: "PPL = exp(mean loss): effective number of equally-likely choices per token." },
  "ai-adamw": { q: "AdamW's weight decay is 'decoupled' because it…", options: ["Only decays biases", "Applies directly to weights, not through the adaptive gradient scaling", "Needs no learning rate", "Decays the loss"], answer: 1, why: "w ← w − ηλw directly, instead of λw inside the gradient where √v distorts it." },
  "ai-vector-index": { q: "Raising IVF nprobe or HNSW efSearch trades…", options: ["Memory for accuracy", "Latency for higher recall", "Recall for speed", "Nothing"], answer: 1, why: "Broader search explores more candidates: recall rises, queries slow down. It's the runtime dial." },
  "ai-react-pattern-reason-act-observe": { q: "A tool call in an agent loop is executed by…", options: ["The LLM itself", "Your application code, after validating the model's structured request", "The vector database", "The tokenizer"], answer: 1, why: "The model only emits {name, arguments}; your code validates and executes, returning the observation." },
  "ai-rlhf": { q: "The KL penalty in RLHF / β in DPO mainly prevents…", options: ["Slow training", "The policy drifting too far from the SFT model and reward-hacking", "Preference pairs being used", "The reward model training"], answer: 1, why: "It leashes alignment to the reference model, trading preference gains against capability/diversity collapse." },
  "ml-cost-function-loss-function": { q: "Huber loss behaves like…", options: ["MSE everywhere", "MAE everywhere", "MSE for small errors, MAE-like for large errors", "Log-loss"], answer: 2, why: "Quadratic within δ (smooth gradients), linear beyond (outlier-robust) — the MSE/MAE compromise." },
  "ml-data-cleaning": { q: "Median imputation is usually preferred over mean when the column is…", options: ["Categorical", "Skewed / has outliers", "Binary", "Already complete"], answer: 1, why: "The median ignores extreme values; the mean gets dragged by them, so filled values would be unrepresentative." },
  "ml-t-sne": { q: "Perplexity in t-SNE roughly controls…", options: ["Learning rate", "Effective neighborhood size each point preserves", "Number of clusters", "Output dimensions"], answer: 1, why: "Low perplexity fragments clusters; high perplexity merges them. Typical range 5–50." },
  "ml-time-series-data": { q: "Differencing a time series (y_t − y_{t−1}) mainly removes…", options: ["Seasonality", "Trend, helping stationarity", "Noise completely", "Lag features"], answer: 1, why: "First differencing removes a linear trend; seasonal differencing (y_t − y_{t−7}) removes weekly seasonality." },
  "ml-data-drift-model-drift": { q: "Concept drift means…", options: ["Input distribution P(X) changed", "The relationship P(y|X) changed", "The server moved", "Features were renamed"], answer: 1, why: "Same inputs now map to different outcomes (e.g. spam evolves). Input monitors alone can't confirm it — labeled outcomes can." },
  "ai-convolution-operation": { q: "Weight sharing in a CNN means…", options: ["All layers share weights", "The same kernel slides across the whole image", "Weights are shared with the dataset", "No weights are learned"], answer: 1, why: "One 3×3 kernel scans every position — a pattern detector that works anywhere with 9 parameters." },
  "ai-rnn-hidden-state": { q: "LSTM's cell state helps because…", options: ["It is larger", "Additive updates with forget gate ≈1 let information and gradients flow across many steps", "It removes gates", "It parallelizes time"], answer: 1, why: "c_t = f·c_{t−1} + i·candidate: with f≈1 the gradient path multiplier stays near 1 instead of vanishing." },
  "ai-diffusion-models-noise-denoising": { q: "During training, a diffusion network learns to predict…", options: ["The clean image label", "The noise ε that was added at timestep t", "The next token", "The prompt"], answer: 1, why: "Noise prediction with MSE at random timesteps; sampling repeatedly subtracts predicted noise from pure static." },
  "ai-clip-contrastive-learning": { q: "In CLIP training with batch size N, the similarity matrix has…", options: ["N pairs, all correct", "N² pairs, N correct (the diagonal)", "2N pairs", "Only text pairs"], answer: 1, why: "Every image is scored against every caption; cross-entropy pushes the N true pairs above the N²−N mismatches." },
  "ai-prompt-engineering": { q: "Chain-of-thought prompting helps most on…", options: ["Simple fact recall", "Multi-step reasoning (arithmetic, logic, planning)", "Reducing token cost", "Changing model weights"], answer: 1, why: "Intermediate reasoning tokens act as scratchpad compute; simple recall gains little and costs latency." },  "ml-vector-matrix-basics": { q: "Cosine similarity divides the dot product by both lengths in order to…", options: ["Make it negative", "Compare direction only, ignoring magnitude", "Speed up computation", "Convert to degrees"], answer: 1, why: "a·b = |a||b|cos θ; dividing out lengths leaves cos θ, pure directional alignment." },
  "ml-probability-basics": { q: "Data: mean ≈ variance ≈ 6, values are non-negative counts. Likely family?", options: ["Normal", "Bernoulli", "Poisson with λ=6", "Uniform"], answer: 2, why: "Poisson's fingerprint: count data with mean = variance = λ." },
  "ml-hypothesis-testing": { q: "Doubling sample size shrinks the standard error by about…", options: ["2×", "√2×", "4×", "Not at all"], answer: 1, why: "SE ∝ 1/√n, so 2n gives SE/√2. Halving SE needs 4× the data." },
  "ml-feature-selection-filter-methods": { q: "Mutual information beats correlation for feature scoring because it…", options: ["Is always faster", "Catches non-linear dependence, not just linear", "Needs labels less", "Removes outliers"], answer: 1, why: "Y=X² has ~zero correlation with X but high mutual information." },
  "ml-recommender-systems": { q: "Matrix factorization predicts a rating as…", options: ["The global average", "Dot product of learned user and item latent-factor vectors", "The item's popularity rank", "Nearest neighbor's rating only"], answer: 1, why: "r̂ = p_u·q_i (+ biases): users and items embedded in one latent taste space." },
  "ai-gan-generative-adversarial-network": { q: "Mode collapse in a GAN means the generator…", options: ["Stops training", "Produces near-copies of a few outputs, ignoring whole regions of the real distribution", "Becomes the discriminator", "Memorizes the training set exactly"], answer: 1, why: "One accepted output repeated: sharp samples, dead diversity." },
  "ai-vision-transformer-vit-image-patches": { q: "Halving ViT patch size from 16 to 8 multiplies attention cost by roughly…", options: ["2×", "4×", "16×", "No change"], answer: 2, why: "Tokens ×4 (area), attention is O(tokens²), so ×16." },
  "ai-speech-recognition-asr-whisper": { q: "WER (word error rate) counts…", options: ["Only wrong words", "Substitutions + deletions + insertions, divided by reference words", "Audio noise level", "Tokens per second"], answer: 1, why: "WER = (S+D+I)/N — all three edit types against the reference transcript." },
  "ai-instruction-tuning-sft": { q: "SFT mainly changes a base model's…", options: ["Knowledge", "Behavior and format — answering as an assistant", "Tokenizer", "Context window"], answer: 1, why: "Same next-token loss on curated demonstrations; capability was already in the base model." },
  "ai-llm-evaluation-benchmarks": { q: "A known LLM-as-judge bias is preferring…", options: ["Shorter answers", "More verbose answers and its own family's outputs", "Answers with citations", "The second answer always"], answer: 1, why: "Verbosity, self-preference and position bias are documented; calibrate judges against humans." },
  "ml-derivative-partial-derivative": { q: "The gradient ∇L at a point points in the direction of…", options: ["Steepest decrease of L", "Steepest increase of L", "Zero change always", "The nearest data point"], answer: 1, why: "Gradient = steepest ascent; descent steps along −∇L." },
  "ml-eigenvalues-eigenvectors": { q: "Truncated SVD rank-k approximation is special because it is…", options: ["The fastest to compute", "The optimal rank-k approximation (Eckart–Young)", "Exact for all matrices", "Only for square matrices"], answer: 1, why: "No other rank-k matrix is closer in Frobenius/spectral norm." },
  "ml-anomaly-detection": { q: "Setting Isolation Forest contamination higher will…", options: ["Flag fewer points", "Flag more points, including more false alarms", "Change the trees", "Improve score quality"], answer: 1, why: "Contamination sets the threshold quantile: more flagged, more false positives." },
  "ml-text-features-tf-idf": { q: "Word2Vec's king − man + woman ≈ queen works because…", options: ["Words are stored alphabetically", "Relationships become consistent directions in embedding space", "TF-IDF weights align", "Queen is most frequent"], answer: 1, why: "Skip-gram training makes semantic relations approximately linear offsets." },
  "ml-reinforcement-learning-overview": { q: "ε-greedy with ε=0 from the start risks…", options: ["Too much exploration", "Never discovering better actions (no exploration)", "Q-values exploding", "Reward hacking only"], answer: 1, why: "Pure greedy locks onto early mediocre actions; exploration is required to learn." },
  "ai-mixture-of-experts-moe-router": { q: "MoE's balance loss exists to prevent…", options: ["Overfitting to tokens", "Router collapse onto a few experts", "Gradient explosion", "Long contexts"], answer: 1, why: "Without it, winning experts get all tokens/gradient and the rest starve." },
  "ai-speculative-decoding": { q: "Speculative decoding speeds up generation mainly because decode is…", options: ["Compute bound", "Memory-bandwidth bound, so verifying K tokens costs ≈ generating 1", "Tokenizer bound", "Network bound"], answer: 1, why: "One weight load scores K drafted positions in parallel." },
  "ai-grouped-query-attention-gqa-mqa": { q: "GQA shrinks KV cache by…", options: ["Reducing query heads", "Sharing each KV head across a group of query heads", "Quantizing weights", "Shortening context"], answer: 1, why: "Fewer KV heads cached per token; Q heads stay full count." },
  "ai-structured-output-json-mode": { q: "In function calling, the tool is executed by…", options: ["The LLM itself", "Your application code after validating the model's structured arguments", "The tokenizer", "The vector database"], answer: 1, why: "Model proposes {name, arguments}; your code validates, executes, returns the result." },
  "ai-object-detection-yolo-overview": { q: "NMS IoU threshold set very high (0.9) tends to…", options: ["Suppress distinct objects", "Leave duplicate boxes for the same object", "Remove all boxes", "Improve mAP always"], answer: 1, why: "Duplicates with IoU below 0.9 survive suppression." },
  "ml-data-leakage": { q: "Target encoding a category using labels from the full dataset, then cross-validating, is…", options: ["Fine, encoding is unsupervised", "Leakage — encoding must be out-of-fold / inside the pipeline", "Regularization", "Stratification"], answer: 1, why: "The encoding contains each row's own label information; validation becomes optimistic. Compute encodings out-of-fold." },
  "ml-probability-calibration": { q: "Which metric directly penalizes miscalibrated probabilities?", options: ["Accuracy", "AUC", "Brier score / log-loss", "F1"], answer: 2, why: "Brier and log-loss score the probability itself; accuracy/AUC/F1 only care about ranking or thresholded labels." },
  "ml-shap-explainability": { q: "A feature has SHAP +0.4 for one applicant but mean |SHAP| 0.05 globally. That means…", options: ["Contradiction — SHAP is broken", "It strongly pushed this prediction but rarely matters overall", "It causes the outcome", "Base value is 0.4"], answer: 1, why: "Local contribution vs global average magnitude are different quantities; a rare-but-decisive feature looks like this." },
  "ml-bayesian-inference": { q: "Posterior ∝ likelihood × prior. The denominator P(data) serves to…", options: ["Add regularization", "Normalize the posterior so it integrates to 1", "Remove the prior", "Compute the p-value"], answer: 1, why: "P(data) is the evidence/normalizing constant — often intractable, hence MCMC/variational methods in complex models." },
  "ml-causal-inference-confounding": { q: "Adjusting for a mediator on the path X → M → Y when estimating X's total effect…", options: ["Is required", "Blocks part of the effect — biases estimate toward zero", "Fixes confounding", "Increases sample size"], answer: 1, why: "The indirect effect flows through M; conditioning on it removes that path. Adjust for confounders, not mediators." },
  "ai-knowledge-distillation": { q: "The T² factor in distillation loss exists because…", options: ["Teacher is T times bigger", "Soft-target gradients scale as 1/T²; T² restores their magnitude", "It squares accuracy", "Labels are duplicated"], answer: 1, why: "Without it, raising T silently down-weights the distillation term relative to hard-label loss." },
  "ai-pruning": { q: "Iterative prune → fine-tune cycles beat one-shot pruning to 90% because…", options: ["More parameters", "Surviving weights gradually absorb pruned weights' roles", "Learning rate is higher", "Data increases"], answer: 1, why: "Gradual removal + recovery lets the network redistribute function; one-shot amputation shocks it." },
  "ai-reasoning-models-test-time-compute": { q: "Test-time compute helps least when the bottleneck is…", options: ["Multi-step arithmetic", "Missing factual knowledge", "Code with unit tests", "Logic puzzles"], answer: 1, why: "Reasoning manipulates what's known; absent facts need retrieval. Verifiable, decomposable tasks gain most." },
  "ai-multi-agent-systems": { q: "Main reason to prefer a single agent over multi-agent for a simple task?", options: ["Single agents are smarter", "Coordination cost, latency, and compounded handoff failures", "Multi-agent is banned", "Tools don't work with teams"], answer: 1, why: "Each agent/handoff adds calls and failure surfaces. Split only when parallelism, permissions, or context isolation pay." },
  "ai-prompt-injection": { q: "Indirect prompt injection differs from direct because the payload arrives via…", options: ["The system prompt", "Third-party content the model reads (doc/web/tool output)", "A bigger model", "The tokenizer"], answer: 1, why: "The attacker never talks to the model; poisoned content the victim's agent reads carries the instruction." },  "ml-stacking-blending": { q: "Stacking gains most when base models are…", options: ["Identical", "Diverse — different families making different errors", "All linear", "Untrained"], answer: 1, why: "Ensemble gain comes from decorrelated errors; identical models add cost, not accuracy." },
  "ml-semi-supervised-learning": { q: "Pseudo-label threshold too low (0.6) mainly risks…", options: ["Slower training only", "Noisy pseudo-labels flooding training, accuracy below labeled-only baseline", "Too much labeled data", "Perfect calibration"], answer: 1, why: "Low-confidence guesses are often wrong; self-training then reinforces its own errors." },
  "ml-active-learning": { q: "Accuracy estimated on actively-queried examples is…", options: ["Unbiased", "Pessimistic — the queried set is deliberately the hardest slice", "Optimistic", "Exact"], answer: 1, why: "Uncertainty sampling selects boundary cases; keep a separate random validation set for honest metrics." },
  "ml-federated-learning": { q: "FedAvg weights each client's update by…", options: ["Client speed", "Local dataset size n_k / N", "Equal weights always", "Model size"], answer: 1, why: "Larger local datasets contribute proportionally more to the averaged global model." },
  "ml-fairness-bias-in-ml": { q: "Removing the protected attribute column guarantees fairness.", options: ["True", "False — proxies like zip code reconstruct it", "True if accuracy is high", "True for trees only"], answer: 1, why: "Fairness through unawareness fails: correlated proxy features carry the same information." },
  "ai-state-space-models-mamba": { q: "Mamba's inference memory as context grows is…", options: ["Quadratic", "Linear (KV cache)", "Constant — fixed-size state", "Exponential"], answer: 2, why: "The recurrent state size is fixed; there is no growing KV cache." },
  "ai-graph-neural-networks-gnn": { q: "Too many GNN layers cause over-smoothing, meaning…", options: ["Nodes become identical embeddings", "Gradients explode", "Edges disappear", "Labels leak"], answer: 0, why: "Repeated averaging converges all node embeddings; classification signal dies. 2–3 layers typical." },
  "ai-world-models": { q: "Dreamer-style agents train the policy mainly…", options: ["In the real environment", "Inside imagined latent rollouts from the learned dynamics model", "On human demonstrations only", "Without rewards"], answer: 1, why: "Latent imagination gives cheap experience; real steps are spent learning the model." },
  "ai-embodied-ai-vla-models": { q: "VLA models get most semantic understanding from…", options: ["Robot demonstrations alone", "Web-scale VLM pretraining, then robot fine-tuning", "Simulation physics", "Hand-coded rules"], answer: 1, why: "Robot data is scarce; VLM pretraining supplies object/language semantics, demos ground motor control." },
  "ai-synthetic-data-generation": { q: "Synthetic data is most trustworthy when…", options: ["Generated by the same model being trained, unverified", "Outputs are cheaply verifiable (tests/answers) and anchored with real data", "It replaces all real data", "Evaluated on synthetic test sets"], answer: 1, why: "Generation hard, verification easy is the sweet spot; real-data anchoring prevents collapse." },
  "ml-association-rule-mining-apriori": { q: "Apriori can prune a candidate itemset when…", options: ["Its confidence is low", "Any subset is infrequent (downward closure)", "Lift is below 1", "It has more than 3 items"], answer: 1, why: "Every subset of a frequent itemset is frequent; an infrequent subset kills all its supersets." },
  "ml-survival-analysis": { q: "A Cox model hazard ratio of 0.6 for a feature means…", options: ["60% churn probability", "40% lower instantaneous event rate, other features fixed", "60% longer median life guaranteed", "The feature is insignificant"], answer: 1, why: "Hazard ratios multiply the instantaneous rate h(t|x) at every time point." },
  "ml-uplift-modeling": { q: "Uplift models must be trained/evaluated on…", options: ["The largest dataset available", "Randomized treatment/control data", "Only converted customers", "Synthetic data"], answer: 1, why: "τ(x) is causal; without randomization, selection bias masquerades as treatment effect." },
  "ml-online-learning-concept-drift-adaptation": { q: "Prequential evaluation means each example is…", options: ["Tested after training on it", "Predicted first, then used for update", "Held out permanently", "Weighted by age"], answer: 1, why: "Test-then-train on the stream gives an honest live error estimate under drift." },
  "ml-automl-overview": { q: "Bayesian optimization beats random search mainly when…", options: ["Trials are cheap", "Each trial is expensive and budget is small", "The space is 1-dimensional", "Accuracy is noisy-free"], answer: 1, why: "A surrogate model spends expensive trials where improvement is expected, not uniformly." },
  "ai-scaling-laws": { q: "Chinchilla-optimal training for a 10B model uses about…", options: ["20B tokens", "200B tokens (~20 tok/param)", "2T tokens", "10B tokens"], answer: 1, why: "~20 tokens per parameter at the compute-optimal split." },
  "ai-mechanistic-interpretability-circuits": { q: "Activation patching differs from attention-map inspection because it…", options: ["Is faster", "Tests causality by transplanting activations", "Needs no model access", "Only works on MLPs"], answer: 1, why: "Recovery of behavior after transplant is causal evidence, not correlation." },
  "ai-sparse-autoencoders-sae-superposition": { q: "SAE dictionary size is larger than model dimension because…", options: ["Bigger is always better", "Features outnumber dimensions (superposition), so unpacking needs an overcomplete basis", "To match vocabulary size", "L1 requires it"], answer: 1, why: "Overcomplete dictionary + sparsity separates overlapping feature directions." },
  "ai-video-generation-diffusion-transformers": { q: "Temporal consistency in video DiTs mainly comes from…", options: ["Frame interpolation", "Joint spacetime attention across frames during denoising", "Higher FPS", "Post-processing stabilization"], answer: 1, why: "Patches attend to the same object across time while denoising jointly." },
  "ai-computer-use-agents": { q: "A 50-step computer-use task with 98% per-step success succeeds about…", options: ["98% of the time", "36% of the time (0.98^50)", "50% of the time", "100% with retries"], answer: 1, why: "Per-step reliability compounds multiplicatively — verification and recovery loops are essential." },
  "ml-gaussian-processes": { q: "Exact GP inference scales as…", options: ["O(n)", "O(n log n)", "O(n³) — kernel matrix inversion", "O(2^n)"], answer: 2, why: "Inverting the n×n kernel matrix caps exact GPs around 10⁴–10⁵ points; inducing points approximate beyond." },
  "ml-hidden-markov-models-hmm": { q: "Baum-Welch is used to…", options: ["Decode the hidden path", "Learn transition/emission matrices from observations alone (EM)", "Compute P(observations)", "Choose the number of states"], answer: 1, why: "Forward-backward E-step + M-step re-estimation, iterated — unsupervised HMM training." },
  "ml-topic-modeling-lda": { q: "Small Dirichlet α in LDA produces documents that…", options: ["Mix all topics evenly", "Concentrate on few topics", "Have longer words", "Ignore the prior"], answer: 1, why: "α<1 favors sparse θ — documents about one or two themes. Large α smooths toward uniform." },
  "ml-multi-armed-bandits": { q: "UCB's exploration bonus √(2 ln t / nₐ) shrinks when…", options: ["Time passes only", "Arm a is pulled more (nₐ grows)", "Rewards increase", "ε decreases"], answer: 1, why: "More pulls → tighter confidence interval → smaller bonus. Rarely-tried arms stay optimistic." },
  "ml-genetic-algorithms": { q: "Elitism in a GA means…", options: ["Only the best individual reproduces", "Top individuals copy unchanged to the next generation", "Mutation is disabled", "Fitness is normalized"], answer: 1, why: "Guarantees best fitness never regresses while the rest of the population explores." },
  "ai-flashattention": { q: "FlashAttention backward pass avoids storing P by…", options: ["Approximating gradients", "Recomputing attention tiles from stored row statistics (m, ℓ)", "Using a smaller model", "Skipping softmax derivative"], answer: 1, why: "Recomputation in SRAM is cheaper than HBM round-trips; stored softmax statistics make it exact." },
  "ai-pagedattention-vllm": { q: "Copy-on-write in PagedAttention matters for…", options: ["Tokenization", "Beam search / shared prefixes that later diverge", "Gradient checkpointing", "Weight quantization"], answer: 1, why: "Branches share physical blocks until one writes a differing token, then that block is copied." },
  "ai-distributed-training-data-tensor-pipeline-parallel": { q: "Tensor parallelism is usually confined within a node because it…", options: ["Needs more memory", "All-reduces activations every layer — needs NVLink bandwidth", "Cannot shard matrices", "Only works with Adam"], answer: 1, why: "Activation communication per layer is huge; inter-node links would strangle it. PP/DP cross nodes instead." },
  "ai-gpu-cuda-basics-for-ai": { q: "Kernel fusion mainly helps by…", options: ["Increasing FLOPs", "Avoiding HBM round-trips between bandwidth-bound ops", "Using more registers always", "Removing the need for warps"], answer: 1, why: "Norm+activation+residual in one pass: intermediates stay in registers/SRAM instead of HBM." },
  "ai-training-data-curation-deduplication": { q: "Decontamination of training data means removing…", options: ["Toxic content", "Documents overlapping benchmark test sets", "Non-English text", "Duplicate boilerplate"], answer: 1, why: "N-gram overlap with eval items would inflate scores via memorization; decontamination keeps evals honest." },
  "ml-gaussian-mixture-model-gmm": { q: "A GMM component collapses onto a single point with Σ→0. This is…", options: ["Perfect clustering", "A singular covariance — likelihood explodes; regularize Σ", "EM converging correctly", "K too small"], answer: 1, why: "Density at that point →∞. reg_covar / minimum variance prevents the degenerate solution." },
  "ml-spectral-clustering": { q: "The Fiedler vector is…", options: ["The largest eigenvector of W", "The eigenvector of the Laplacian with second-smallest eigenvalue", "The mean of the data", "A K-Means centroid"], answer: 1, why: "λ₁=0 is trivial/constant; the Fiedler vector (λ₂) is the smoothest non-constant signal — it splits the graph at the weakest cut." },
  "ml-quantile-regression": { q: "A P90 demand forecast is used for safety stock because…", options: ["Mean demand is always higher", "Stocking to the 90th percentile covers demand 90% of periods; τ encodes the stockout-vs-holding cost ratio", "P90 is cheaper to compute", "Quantiles ignore data"], answer: 1, why: "Pinball asymmetry = cost asymmetry: τ = stockout cost / (stockout + holding cost) in the newsvendor model." },
  "ml-conformal-prediction": { q: "Calibrating conformal intervals on the training set causes…", options: ["Wider intervals", "Undercoverage — training residuals are optimistically small", "Exact coverage", "Slower inference"], answer: 1, why: "The model fit those points; residuals underestimate true error. Calibration data must be held out." },
  "ml-differential-privacy": { q: "Answering 20 queries at ε=0.1 each gives total privacy loss (basic composition)…", options: ["ε=0.1", "ε=2.0", "ε=0.005", "No loss after the first"], answer: 1, why: "Budgets add: 20×0.1=2.0. DP systems ration queries for exactly this reason." },
  "ai-model-merging-task-arithmetic": { q: "TIES-merging improves on naive task-vector addition by…", options: ["Training longer", "Trimming small updates and resolving per-parameter sign conflicts before merging", "Using a bigger base model", "Averaging tokenizers"], answer: 1, why: "Sign conflicts between task vectors are the main interference source; TIES elects a sign and merges only agreeing updates." },
  "ai-continual-learning-catastrophic-forgetting": { q: "Experience replay fights forgetting by…", options: ["Freezing weights", "Mixing stored old-task examples into new-task training", "Increasing learning rate", "Removing old tasks from evaluation"], answer: 1, why: "Rehearsing old data anchors old decision boundaries while new data teaches the new task — most effective mitigation, at memory/privacy cost." },
  "ai-llm-watermarking-detection": { q: "Paraphrasing watermarked text with another model typically…", options: ["Strengthens the watermark", "Destroys the green-list excess, driving z toward 0", "Changes γ", "Makes detection exact"], answer: 1, why: "Rewritten tokens are chosen without the key, so green fraction returns to γ. Watermarks are provenance aids, not adversary-proof." },
  "ai-early-exit-adaptive-compute": { q: "The main risk of confidence-based early exit is…", options: ["Too much memory", "Miscalibrated intermediate confidence — exiting early on hard, wrong cases", "Slower tokenization", "Larger vocabulary"], answer: 1, why: "Softmax confidence ≠ correctness, especially at intermediate layers. Validate exit accuracy per confidence bucket." },
  "ai-needle-in-a-haystack-evaluation": { q: "In RAG over long context, lost-in-the-middle suggests placing best chunks…", options: ["In the middle", "At the start and end of the prompt (sandwich)", "Randomly", "Only at the end"], answer: 1, why: "Primacy and recency are attended best; burying key evidence mid-context wastes it." },

  "ml-robust-regression-huber-ransac": { q: "Huber's δ → ∞ makes it equivalent to…", options: ["L1 regression", "OLS (pure quadratic loss)", "RANSAC", "Quantile regression"], answer: 1, why: "Infinite δ means residuals never enter the linear regime — squared loss everywhere, i.e. OLS with zero outlier protection. δ→0 approaches L1." },
  "ml-learning-curve": { q: "Validation curve (error vs tree depth) is U-shaped because…", options: ["Deeper trees train slower", "Shallow = bias, deep = variance; optimum balances both", "Depth changes the dataset", "CV folds shrink"], answer: 1, why: "The classic bias–variance tradeoff along one hyperparameter axis; pick depth at the minimum, ideally with the 1-SE rule for simplicity." },
  "ml-target-encoding": { q: "Unseen category at production time in target encoding should get…", options: ["0", "The global mean", "The max encoding", "A random encoding"], answer: 1, why: "No evidence → prior. Global mean is the smoothed encoding with n=0, consistent with the shrinkage formula." },
  "ml-generalized-additive-models-gam": { q: "EBM (Explainable Boosting Machine) is best described as…", options: ["A neural net with attention", "A GAM/GA²M trained by cyclic boosting one feature at a time", "Gradient boosting with SHAP", "Logistic regression with polynomials"], answer: 1, why: "Round-robin shallow-tree boosting per feature yields additive shape functions (plus optional pairwise terms) — glass-box by construction." },
  "ml-kernel-pca-manifold-learning": { q: "Kernel PCA components cannot be interpreted as feature loadings because…", options: ["They are too large", "Components live in kernel feature space, expressed via training points", "Kernels are nonlinear in y", "PCA requires labels"], answer: 1, why: "Scores are Σ αᵢk(xᵢ,x) — no per-original-feature weights exist to read. Interpretability is traded for curved structure." },
  "ai-graphrag": { q: "GraphRAG's indexing cost is dominated by…", options: ["Embedding chunks", "LLM entity/relation extraction per chunk + community summarization", "Leiden clustering", "Vector index builds"], answer: 1, why: "Every chunk goes through LLM extraction, then communities are LLM-summarized hierarchically — orders of magnitude more than embedding alone." },
  "ai-colbert-late-interaction": { q: "ColBERT's main deployment cost vs single-vector dense retrieval is…", options: ["Query encoding latency", "Index storage — one vector per token instead of per document", "Training data", "Tokenizer size"], answer: 1, why: "~100× vectors before compression; ColBERTv2 residual compression + PLAID pruning exist precisely to tame this." },
  "ai-steering-vectors-representation-engineering": { q: "A steering direction derived from poorly matched contrast pairs will…", options: ["Do nothing", "Encode confounds (length, formality) and steer those instead of the target concept", "Always improve coherence", "Become a refusal direction"], answer: 1, why: "Mean-difference captures every systematic difference between the two sets. Matched pairs are what isolate the intended concept." },
  "ai-tree-of-thoughts-search-reasoning": { q: "ToT's evaluator heuristic being weak mainly causes…", options: ["Slower tokenization", "Correct paths pruned early; search explores confident dead ends", "Context overflow", "Lower temperature"], answer: 1, why: "Pruning is only as good as V(s). Weak evaluation + aggressive threshold = solution discarded before exploration." },
  "ai-logit-lens-attention-sinks": { q: "Tuned lens improves on logit lens by…", options: ["Using a bigger unembedding", "Learning per-layer affine maps to correct residual-basis shift", "Removing layer norm", "Averaging layers"], answer: 1, why: "Early-layer residuals aren't in final-layer basis; a learned translator per layer makes intermediate predictions faithful." },
  "ml-polynomial-regression": { q: "With interaction β₁₂x₁x₂ in the model, β₁ alone means…", options: ["Average effect of x₁", "Effect of x₁ when x₂ = 0", "Effect of x₂", "The intercept"], answer: 1, why: "∂ŷ/∂x₁ = β₁ + β₁₂x₂, so β₁ is the slope only at x₂=0 — center x₂ to make that point meaningful." },
  "ml-perceptron": { q: "Why did XOR matter historically for neural networks?", options: ["It needed GPUs", "A single perceptron provably cannot represent it, motivating hidden layers", "It has no labels", "It requires convolution"], answer: 1, why: "Minsky & Papert showed single-layer perceptrons can't do XOR (not linearly separable). Hidden layers + backprop were the answer." },
  "ml-autoencoders-bottleneck": { q: "Anomaly detection with an autoencoder flags points with…", options: ["Small latent norm", "High reconstruction error", "Low reconstruction error", "Large gradients"], answer: 1, why: "Trained on normal data, the AE reconstructs the normal manifold well; off-manifold anomalies reconstruct poorly." },
  "ml-metric-learning-triplet-loss": { q: "Semi-hard negative mining picks negatives that are…", options: ["Closest of all", "Farther than the positive but within the margin", "Random", "Same class"], answer: 1, why: "They still violate the margin (nonzero loss, useful gradient) without being likely label noise like the hardest negatives." },
  "ml-conditional-random-fields-crf-sequence-labeling": { q: "CRF training loss is sequence-level because…", options: ["Tokens are independent", "It normalizes over all possible tag paths via the partition function", "Viterbi is differentiable", "Emissions are probabilities"], answer: 1, why: "P(y|x) = exp(score(y)) / Σ exp(score(y')) over all paths; the forward algorithm computes that sum exactly." },
  "ai-self-supervised-vision-simclr-dino": { q: "DINO avoids representation collapse without negatives via…", options: ["Large batches", "Centering + sharpening of the EMA teacher's distribution", "Labels", "Dropout only"], answer: 1, why: "Centering stops one prototype dominating; sharpening stops uniform output. Together with the EMA teacher they prevent degenerate solutions." },
  "ai-masked-autoencoders-mae": { q: "MAE reconstruction loss is computed on…", options: ["All patches", "Masked patches only", "Visible patches only", "The CLS token"], answer: 1, why: "Visible-patch loss would reward copying. Masked-only loss forces contextual inference." },
  "ai-jepa-latent-prediction": { q: "JEPA's prediction target is…", options: ["Future pixels", "The target encoder's embedding of the future/masked part", "Class labels", "Optical flow"], answer: 1, why: "Predicting representations lets the model ignore unpredictable detail and focus loss on structure." },
  "ai-alphafold-protein-structure-prediction": { q: "PAE (predicted aligned error) tells you…", options: ["Per-residue confidence", "Confidence in relative positions of residue/domain pairs", "Sequence identity", "MSA depth"], answer: 1, why: "pLDDT is per-residue; PAE is pairwise — essential for judging domain packing and interfaces." },
  "ai-nerf-3d-gaussian-splatting": { q: "In 3DGS, each gaussian's shape/orientation is stored as…", options: ["A mesh", "A covariance matrix (scale + rotation)", "A texture", "Spherical harmonics only"], answer: 1, why: "Σ = RSSᵀRᵀ: scale vector S and rotation R define the ellipsoid; spherical harmonics store view-dependent color." },
  "ml-bootstrap-resampling": { q: "In bagging, each bootstrap sample leaves out roughly what fraction of points (the OOB set)?", options: ["10%", "25%", "36.8%", "50%"], answer: 2, why: "(1 − 1/n)ⁿ → 1/e ≈ 36.8% never drawn; those points validate the model trained on that sample." },
  "ml-permutation-importance-pdp-ice": { q: "ICE curves for a feature fan out non-parallel. That indicates…", options: ["No effect", "An interaction with another feature", "Overfitting", "Missing values"], answer: 1, why: "Each row's curve has a different slope because the feature's effect depends on other features' values — the PDP average hides this." },
  "ml-statistical-power-sample-size": { q: "Power = 80%, α = 5%. If a real effect of the designed size exists, P(detecting it) is…", options: ["5%", "50%", "80%", "95%"], answer: 2, why: "Power = 1 − β is exactly the detection probability for the effect size the study was designed for." },
  "ml-fasttext-subword-embeddings": { q: "FastText vectors for 'happy' and 'unhappy' are relatively close mainly because…", options: ["Same sentiment", "They share most character n-grams", "Both are frequent", "Hash collisions"], answer: 1, why: "Subword composition captures form/morphology; antonyms sharing a root land near each other — a known FastText limitation." },
  "ml-n-gram-language-models-smoothing": { q: "Laplace smoothing with very large α makes the model approach…", options: ["The MLE distribution", "A uniform distribution over the vocabulary", "Zero perplexity", "A unigram model with true frequencies"], answer: 1, why: "(count+α)/(total+αV) → 1/V as α→∞; counts wash out and perplexity rises." },
  "ai-in-context-learning-few-shot-effects": { q: "Few-shot examples are 7 positive, 1 negative. Likely side effect?", options: ["Faster inference", "Majority-label bias toward positive", "Better calibration", "No effect"], answer: 1, why: "ICL inherits label priors from the prompt; unbalanced examples skew predictions toward the majority label." },
  "ai-process-vs-outcome-reward-models-prm-orm": { q: "Aggregating PRM step scores by product rather than mean mainly…", options: ["Rewards longer solutions", "Punishes a single fatal step more strongly", "Ignores early steps", "Matches ORM behavior"], answer: 1, why: "One near-zero step drives the product near zero; a mean lets strong steps compensate for a fatal one." },
  "ai-constitutional-ai-rlaif": { q: "RLAIF differs from RLHF in that preference labels come from…", options: ["Crowdworkers", "An AI judge applying written principles", "The reward model itself", "User clicks"], answer: 1, why: "AI feedback: the model judges response pairs against constitutional principles, replacing most human labeling." },
  "ai-reward-hacking-goodhart-s-law": { q: "The KL penalty β in RLHF primarily limits reward hacking by…", options: ["Making the reward model bigger", "Anchoring the policy near the SFT model", "Lowering temperature", "Adding more human labels"], answer: 1, why: "β·KL(π‖π_SFT) prices drift from the initial policy, limiting how far loophole exploitation can run." },
  "ai-best-of-n-sampling-verifiers": { q: "Best-of-N with a random (50%) verifier as N grows gives accuracy…", options: ["Approaching coverage", "Unchanged at base accuracy p", "Below p", "100%"], answer: 1, why: "Random selection among N candidates picks a correct one with probability p regardless of N — coverage is wasted without verification signal." },
  "ml-arima-time-series-decomposition": { q: "Seasonal differencing with period 12 computes…", options: ["y_t - y_{t-1}", "y_t - y_{t-12}", "y_t / 12", "12-month moving average"], answer: 1, why: "Subtracting the same month last year removes the yearly seasonal component (SARIMA's seasonal difference)." },
  "ml-kalman-filter": { q: "Process noise Q set to 0 in a Kalman filter eventually causes…", options: ["Faster convergence", "Gain K collapsing to 0 — sensor ignored, estimate diverges at turns", "Sensor noise to vanish", "Velocity to double"], answer: 1, why: "Without Q, uncertainty P shrinks every update until K≈0; the filter coasts on its model forever." },
  "ml-dynamic-time-warping-dtw": { q: "Before DTW shape matching, series are usually z-normalized to remove…", options: ["Time order", "Amplitude scale/offset differences", "All noise", "The warping path"], answer: 1, why: "Otherwise DTW distance measures scale difference rather than shape similarity." },
  "ml-fourier-features-seasonality": { q: "Integer hour (0-23) as a raw numeric feature is problematic because…", options: ["It is too large", "23 and 0 look far apart though adjacent in time", "Models cannot use integers", "It has no variance"], answer: 1, why: "Sin/cos encoding wraps the circle: 23:00 and 00:00 are neighbors, as they should be." },
  "ml-change-point-detection-cusum": { q: "CUSUM allowance k is typically set to…", options: ["The threshold h", "Half the smallest shift worth detecting (delta/2)", "The process mean", "Zero always"], answer: 1, why: "k = delta/2 makes in-control increments drift negative while a delta shift accumulates positive evidence." },
  "ai-beam-search": { q: "Length penalty in beam search exists because raw log-probability…", options: ["Favors long sequences", "Favors short sequences (each token multiplies by <1)", "Is always positive", "Ignores EOS"], answer: 1, why: "More tokens = more probability factors below 1 = lower score; dividing by length^alpha compensates." },
  "ai-multi-token-prediction-medusa": { q: "Medusa verification by the base model ensures…", options: ["Faster training", "Rejected guesses never reach the user — quality preserved", "Heads are always right", "No KV cache needed"], answer: 1, why: "Only tokens the base model accepts are emitted, plus a bonus token; wrong speculation is discarded." },
  "ai-prompt-caching-prefix-reuse": { q: "Best prompt structure for prefix cache hits?", options: ["User question first, system prompt last", "Static system/tools/docs first, volatile user content last", "Random order each request", "Timestamp at the very top"], answer: 1, why: "The shared static prefix must be byte-identical and come first; volatile content goes after it." },
  "ai-context-compression": { q: "Keeping 50% of tokens with LLMLingua typically retains…", options: ["50% of importance", "Much more than 50% of importance — importance is concentrated in content tokens", "No importance", "Only filler words"], answer: 1, why: "Function words/filler are predictable and low-importance; content tokens carry most of the information." },
  "ai-grammar-constrained-decoding": { q: "At each step, grammar-constrained decoding sets logits of invalid tokens to…", options: ["Zero", "Negative infinity (probability 0 after softmax)", "The mean logit", "A small penalty"], answer: 1, why: "Masking to -inf makes invalid continuations impossible, not merely unlikely." },
  "ml-hdbscan-varying-density-clustering": { q: "In HDBSCAN, mutual reachability distance between a sparse point and a dense point is dominated by…", options: ["Their raw distance", "The sparse point's large core distance", "The dense point's core distance", "min_cluster_size"], answer: 1, why: "d_mreach = max(core_k(a), core_k(b), d(a,b)); the sparse point's core distance is largest, pushing it away and making the MST noise-robust." },
  "ml-local-outlier-factor-lof": { q: "LOF with k larger than a legitimate micro-cluster's size will…", options: ["Flag the micro-cluster points as outliers", "Give them LOF exactly 0", "Merge them into one point", "Have no effect"], answer: 0, why: "Their k neighbours include points from denser regions, so their density looks low by comparison — k must stay below real micro-cluster sizes." },
  "ml-one-class-svm-novelty-detection": { q: "One-class SVM trained on contaminated data (anomalies included) will tend to…", options: ["Ignore them automatically", "Stretch the boundary to include them unless nu allows them outside", "Fail to converge", "Become a two-class SVM"], answer: 1, why: "It assumes clean normal training data; contamination inflates the boundary. Clean the data or raise nu." },
  "ml-mean-shift-clustering": { q: "Mean shift determines the number of clusters by…", options: ["A k parameter", "The number of density modes at bandwidth h", "Silhouette score search", "The elbow method"], answer: 1, why: "Points climb to modes of the KDE; distinct modes = clusters. Bandwidth h controls how many modes exist." },
  "ml-affinity-propagation": { q: "Affinity propagation exemplars are…", options: ["Averages of cluster points", "Actual data points", "Random initial points", "Principal components"], answer: 1, why: "Every point is a candidate exemplar; winners are real data points, unlike K-Means centroids." },
  "ai-mixture-of-depths-conditional-compute": { q: "Mixture of Depths differs from Mixture of Experts in that routing decides…", options: ["Which expert FFN processes a token", "Whether a layer processes a token at all", "Which GPU a token goes to", "The token's embedding"], answer: 1, why: "MoE routes across width (experts); MoD routes across depth (layers), with skipped tokens bypassing via residual." },
  "ai-token-pruning-merging-tome": { q: "ToMe merges tokens based on…", options: ["Lowest importance", "Highest similarity (redundancy)", "Position only", "Attention received"], answer: 1, why: "Similar tokens are redundant; merging them by weighted averaging preserves information better than pruning by importance." },
  "ai-retro-retrieval-augmented-pretraining": { q: "RETRO avoids retrieval leakage by attending to neighbours of…", options: ["The current chunk", "The previous chunk", "The next chunk", "A random chunk"], answer: 1, why: "Neighbours of the previous chunk cannot contain the current chunk's continuation verbatim from the same document." },
  "ai-memory-layers-product-key-memory": { q: "Memory layers decouple parameters from FLOPs because…", options: ["Values are stored in fp8", "Only top-k retrieved values are touched per token", "Keys are shared across layers", "The memory is on CPU"], answer: 1, why: "Sparse retrieval touches a handful of value vectors; the rest of the billion-parameter memory costs no compute for that token." },
  "ai-dynamic-neural-networks-adaptive-depth": { q: "A key risk of confidence-based early exit is…", options: ["Too much memory use", "Overconfident wrong predictions exiting early", "Slower training only", "Needing labels at inference"], answer: 1, why: "Uncalibrated softmax confidence exits hard inputs prematurely; calibration and threshold validation are essential." },
  "ml-extra-trees-extremely-randomized-trees": { q: "Extra Trees trains each tree on…", options: ["A bootstrap sample by default", "The full dataset by default, with random split thresholds", "Half the features only", "Out-of-bag samples"], answer: 1, why: "Default Extra Trees uses all samples; randomness comes from uniformly drawn split thresholds." },
  "ml-lightgbm-leaf-wise-growth-histograms": { q: "Leaf-wise growth risks overfitting more than level-wise because…", options: ["It uses histograms", "It grows deep asymmetric trees chasing max gain", "It has no learning rate", "It bins features"], answer: 1, why: "Always splitting the max-gain leaf creates deep paths that can memorize; control num_leaves and min_data_in_leaf." },
  "ml-catboost-ordered-boosting-target-statistics": { q: "Ordered target encoding encodes a row using…", options: ["All rows including itself", "Only rows before it in a random permutation, plus a prior", "Only the test set", "The category name hash"], answer: 1, why: "Previous-rows-only encoding removes the row's own label from its feature, preventing target leakage." },
  "ml-oblivious-decision-trees": { q: "Oblivious trees regularize because…", options: ["They are always depth 1", "All nodes at a level share one split, limiting distinct decisions to depth", "They use random thresholds", "They have no leaves"], answer: 1, why: "Depth d means d shared split conditions and a 2^d truth table — far fewer degrees of freedom than a regular tree." },
  "ml-dart-dropout-additive-regression-trees": { q: "DART improves boosting mainly by…", options: ["Removing early trees permanently", "Spreading contributions across trees via dropout during training", "Using deeper trees", "Bagging the data"], answer: 1, why: "Dropping trees each round forces every tree to carry signal, preventing early-tree over-specialization." },
  "ai-expert-choice-routing": { q: "Expert-choice routing guarantees…", options: ["Every token gets exactly k experts", "Perfect load balance — each expert gets exactly capacity tokens", "No token is ever unprocessed", "Causal decoding"], answer: 1, why: "Experts pick top-c tokens, so utilization is exact by construction; token coverage varies instead." },
  "ai-moe-load-balancing-auxiliary-loss": { q: "Router collapse in MoE means…", options: ["All experts get equal tokens", "One/few experts get almost all tokens, others starve", "Logits become zero", "Capacity factor is too high"], answer: 1, why: "Rich-get-richer routing starves most experts; the aux loss penalizes uneven fractions to prevent it." },
  "ai-shared-fine-grained-experts-deepseekmoe": { q: "The shared expert in DeepSeekMoE exists to…", options: ["Route tokens", "Capture common knowledge so routed experts can specialize", "Replace the router", "Store the KV cache"], answer: 1, why: "Always-on shared expert absorbs common patterns; fine-grained routed experts specialize without duplicating them." },
  "ai-switch-transformer-capacity-factor": { q: "A token dropped by Switch capacity overflow…", options: ["Is deleted from the sequence", "Skips the expert layer via the residual connection", "Goes to a random expert", "Restarts generation"], answer: 1, why: "Dropped tokens bypass the MoE layer through the residual stream; they lose expert processing, not existence." },
  "ai-router-z-loss-routing-stability": { q: "Router z-loss penalizes…", options: ["Expert imbalance fractions", "Squared logsumexp of router logits", "Task cross-entropy", "KV cache size"], answer: 1, why: "coeff * (log sum exp(z))^2 keeps router logits small and softmax well-conditioned." },
  "ml-momentum-nesterov-accelerated-gradient": { q: "Nesterov differs from classic momentum by evaluating the gradient…", options: ["At the previous point", "At the lookahead point θ + βv", "Twice per step", "Without the learning rate"], answer: 1, why: "Lookahead gradient brakes before overshooting the valley wall, damping oscillation." },
  "ml-learning-rate-schedules-warmup-cosine-decay": { q: "Warmup is most critical when…", options: ["Batch size is tiny", "Peak LR is large and early gradient/Adam statistics are unreliable", "Training is almost done", "Using SGD without momentum"], answer: 1, why: "Large early steps on random weights with unestimated second moments can diverge; ramping LR lets statistics stabilize." },
  "ml-gradient-clipping-exploding-gradients": { q: "Healthy gradient clipping in LLM training typically…", options: ["Clips every step", "Clips occasionally, catching spikes at c ≈ 1.0", "Replaces the optimizer", "Clips activations"], answer: 1, why: "Constant clipping means LR/threshold is mis-set; clipping is a seatbelt for occasional norm spikes." },
  "ml-dropout-regularization": { q: "At test time with inverted dropout you should…", options: ["Keep masks on", "Disable dropout, no rescaling", "Scale activations by (1−p)", "Scale by 1/(1−p) again"], answer: 1, why: "Inverted dropout scaled during training so expectations already match; test uses the full network as-is." },
  "ml-weight-initialization-xavier-he": { q: "Xavier init with ReLU over 20 layers causes σ to…", options: ["Stay ≈ 1", "Shrink by ~2^10 (variance halves per layer)", "Explode", "Become exactly 0.5"], answer: 1, why: "ReLU zeroes half the signal; Xavier lacks He's ×2 compensation, so variance multiplies by ½ per layer." },
  "ai-sliding-window-attention": { q: "Sliding window w=4096 KV cache per layer is…", options: ["Grows with sequence length", "Capped at 4096 entries (rolling buffer)", "Zero", "4096² entries"], answer: 1, why: "Only the last w K/V per layer are retained; older entries roll out of the buffer." },
  "ai-linear-attention-kernel-feature-maps": { q: "Linear attention decoding state size is…", options: ["O(N·d), grows with context", "O(d²), fixed regardless of context", "O(N²)", "Zero"], answer: 1, why: "The φ(K)ᵀV summary is a fixed d×d matrix updated recurrently — no growing KV cache." },
  "ai-sparse-attention-longformer": { q: "In Longformer QA, global attention is usually placed on…", options: ["Random tokens", "The question tokens, so they can search the whole passage", "Only the last token", "Padding tokens"], answer: 1, why: "Global placement is task design: hubs should be the tokens that need document-wide information." },
  "ai-ring-attention": { q: "Ring attention is exact (not approximate) because…", options: ["It uses sparse masks", "Online-softmax merging of KV-block partials equals full softmax", "It drops distant tokens", "Devices share weights"], answer: 1, why: "Every Q block eventually attends to every KV block; partial softmaxes merge exactly via running max/sum rescaling." },
  "ai-cross-attention": { q: "Cross-attention weights matrix shape for T_tgt=7, T_src=6 is…", options: ["6×6", "7×7", "7×6", "1×42"], answer: 2, why: "Rows = decoder positions (queries), columns = encoder positions (keys): T_tgt × T_src, rectangular when lengths differ." },
  "ml-batch-normalization-vs-layernorm-groupnorm": { q: "Which normalization gives identical behavior at train and test time?", options: ["BatchNorm", "LayerNorm", "Both", "Neither"], answer: 1, why: "LayerNorm uses only the sample itself; BatchNorm swaps batch stats for running averages at test." },
  "ml-mixup-cutmix-augmentation": { q: "Mixup λ is typically drawn from…", options: ["Uniform(0,1) always", "Beta(α, α) with small α", "Normal(0.5, 1)", "Fixed 0.5"], answer: 1, why: "Beta(0.2,0.2) is U-shaped: mostly near-pure examples, occasionally strong blends." },
  "ml-label-smoothing": { q: "Label smoothing mainly prevents…", options: ["Underfitting", "Logit inflation / overconfidence", "Data leakage", "Vanishing gradients"], answer: 1, why: "Finite optimal logit gap stops the model pushing confidence to 1.0 indefinitely." },
  "ml-focal-loss": { q: "Focal loss was introduced to fix which detection problem?", options: ["Too few anchors", "Easy background anchors drowning hard positives", "Slow NMS", "Anchor box sizes"], answer: 1, why: "~100k easy negatives dominated summed CE; (1−p)^γ silences them." },
  "ml-test-time-augmentation-tta": { q: "TTA transforms must be…", options: ["Random noise", "Label-preserving for the task", "Only rotations", "Applied in training too"], answer: 1, why: "A flip that changes the label (text, laterality) averages in wrong predictions." },
  "ai-ppo-for-llm-alignment": { q: "In RLHF-PPO, the critic network estimates…", options: ["Reward of full response", "Value V(s) for advantage computation", "KL to reference", "Token probabilities"], answer: 1, why: "Advantages via GAE need a value baseline — the critic GRPO later removes." },
  "ai-grpo-group-relative-policy-optimization": { q: "GRPO's baseline comes from…", options: ["A critic network", "Mean reward of the sampled group", "The reward model", "Human rankings"], answer: 1, why: "A_i = (r_i − group mean)/group std — siblings are the baseline." },
  "ai-rejection-sampling-fine-tuning-rft-star": { q: "RFT absolutely requires…", options: ["A reward model", "A cheap verifier for sampled traces", "Paired preferences", "A critic"], answer: 1, why: "Keeping only correct traces needs automatic verification (exact answer, tests)." },
  "ai-kto-orpo-preference-optimization": { q: "ORPO's loss combines…", options: ["SFT NLL + odds-ratio penalty, no reference model", "PPO clip + KL", "Reward model + critic", "Two DPO stages"], answer: 0, why: "One stage: learn chosen, suppress rejected odds, reference-free." },
  "ai-simpo-length-normalized-rewards": { q: "SimPO's γ is…", options: ["Learning rate", "Target reward margin inside the sigmoid", "KL coefficient", "Length penalty"], answer: 1, why: "Loss keeps pushing until chosen beats rejected by at least γ." },
  "ml-independent-component-analysis-ica": { q: "FastICA finds separating directions by maximizing…", options: ["Variance", "Non-Gaussianity (kurtosis/negentropy)", "Correlation", "Likelihood of labels"], answer: 1, why: "Mixtures are more Gaussian than sources (CLT), so the most non-Gaussian projections are the independent sources." },
  "ml-non-negative-matrix-factorization-nmf": { q: "NMF reconstruction error as rank k grows…", options: ["Increases", "Always decreases — use the elbow/coherence to pick k", "Stays constant", "Hits zero at k=1"], answer: 1, why: "More parts always fit better, including noise; pick k by elbow or topic coherence, not raw error." },
  "ml-factor-analysis": { q: "A feature with communality 12% is…", options: ["The best factor indicator", "88% unique noise, weakly tied to the factor", "Perfectly explained", "Invalid data"], answer: 1, why: "Communality is the shared-variance share; the rest is per-feature uniqueness psi." },
  "ml-linear-discriminant-analysis-lda-classifier": { q: "LDA classifier assumes classes are Gaussian with…", options: ["Different covariances (that's QDA)", "Shared covariance, giving a linear boundary", "No covariance", "Topic distributions"], answer: 1, why: "Shared Sigma makes log-odds linear; per-class Sigma gives QDA's quadratic boundary. Not the topic-model LDA." },
  "ml-kernel-ridge-regression-svr": { q: "Increasing RBF gamma in kernel ridge mainly…", options: ["Widens bumps, smoother fit", "Narrows bumps, more local/complex fit", "Removes regularization", "Makes alpha sparse"], answer: 1, why: "gamma = 1/(2l^2): larger gamma = shorter length-scale = wigglier function; tune with lambda/C." },
  "ai-mc-dropout-bayesian-approximation": { q: "To use MC Dropout at inference you must…", options: ["Call model.eval()", "Keep dropout active (train mode) and average T passes", "Remove dropout layers", "Use temperature scaling"], answer: 1, why: "eval() disables dropout and kills the posterior sampling; keep masks on for T stochastic passes." },
  "ai-deep-ensembles": { q: "Deep ensemble members get their diversity mainly from…", options: ["Different architectures only", "Random init + data order landing in different loss basins", "Dropout masks", "Bagging labels"], answer: 1, why: "Independent runs find different functions fitting the data; their disagreement estimates epistemic uncertainty." },
  "ai-bayesian-neural-networks": { q: "Training a variational BNN maximizes…", options: ["Accuracy", "ELBO = E[loglik] - KL(q||p)", "Margin", "Entropy of predictions"], answer: 1, why: "The ELBO lower-bounds log-evidence: fit data while staying close to the prior." },
  "ai-evidential-deep-learning": { q: "Evidential vacuity u = K/S is high when…", options: ["Evidence is large", "Total evidence is near zero (ignorance)", "Classes conflict strongly", "Softmax is sharp"], answer: 1, why: "S = sum(e_k+1); no evidence gives S=K and u=1 — explicit 'I don't know' in one pass." },
  "ai-selective-prediction-abstention": { q: "Selective accuracy must always be reported with…", options: ["Training loss", "Coverage (fraction answered)", "Model size", "Threshold only"], answer: 1, why: "100% accuracy at 5% coverage is meaningless alone; the risk-coverage pair/curve is the honest summary." },
  "ml-sharpness-aware-minimization-sam": { q: "SAM's main practical cost versus SGD is…", options: ["More parameters", "Two forward/backward passes per step", "Larger dataset", "No gradients"], answer: 1, why: "Climb pass (gradient at w) + descend pass (gradient at w+eps) = 2x compute per step." },
  "ml-loss-landscapes-flat-minima": { q: "Large-batch training often generalizes worse mainly because it finds…", options: ["Flatter minima", "Sharper minima", "No minima", "Smaller models"], answer: 1, why: "Less gradient noise = less flat-seeking bias; large batches settle in sharp basins (the generalization gap)." },
  "ml-double-descent": { q: "Past the interpolation threshold, train error is zero yet test error falls because…", options: ["Labels become clean", "Implicit bias picks smoother interpolating solutions among many", "The model stops learning", "Data increases"], answer: 1, why: "With p >> n many interpolants exist; GD's min-norm/max-margin bias selects ones that generalize." },
  "ml-lottery-ticket-hypothesis": { q: "A winning ticket consists of…", options: ["Mask only", "Mask + original initialization values", "Largest weights only", "Random sparse weights"], answer: 1, why: "Same mask with random re-init trains worse; the lucky initialization is half the ticket." },
  "ml-gradient-noise-critical-batch-size": { q: "Gradient variance when batch size doubles…", options: ["Halves (sd falls by sqrt2)", "Quarters", "Stays same", "Doubles"], answer: 0, why: "Var = sigma^2/B: doubling B halves variance, sd shrinks by 1/sqrt2." },
  "ai-curriculum-learning": { q: "Anti-curriculum (hard examples first) typically…", options: ["Works best", "Performs worst — ordering matters", "Equals curriculum", "Needs no pacing"], answer: 1, why: "Hard-first is the control showing easy-to-hard ordering itself drives the gain." },
  "ai-dataset-distillation-data-pruning": { q: "EL2N score measures…", options: ["Final training loss", "Error-vector norm early in training (difficulty proxy)", "Dataset size", "Label noise directly"], answer: 1, why: "||p - onehot|| early in training identifies hard/informative examples for pruning, cheaply." },
  "ai-self-distillation-born-again-networks": { q: "Dark knowledge in distillation refers to…", options: ["Unlabeled data", "Class-similarity info in softened teacher probabilities", "Hidden layers", "Teacher weights"], answer: 1, why: "Soft targets encode which classes are confusable per example — information hard labels discard." },
  "ai-test-time-training-ttt": { q: "Test-time training adapts using…", options: ["Test labels", "A self-supervised auxiliary task / entropy on unlabeled test inputs", "More training data", "Larger batch size only"], answer: 1, why: "Label-free objectives on the shifted test distribution pull features back into alignment." },
  "ai-model-soups-wise-ft": { q: "Model soups require ingredients to share…", options: ["The same architecture only", "The same pretrained initialization (same basin)", "The same training data order", "Nothing"], answer: 1, why: "Shared init = linear mode connectivity; averaging across basins crosses loss barriers and collapses." },
  "ml-exponential-smoothing-holt-winters": { q: "Holt-Winters adds what over Holt's method?", options: ["A seasonal index per period", "A second trend", "Random restarts", "Fourier terms only"], answer: 0, why: "SES=level, Holt=level+trend, Holt-Winters=level+trend+seasonality (alpha/beta/gamma)." },
  "ml-vector-autoregression-var": { q: "A VAR with k=5 series and p=4 lags has how many slope coefficients?", options: ["20", "45", "100", "625"], answer: 2, why: "k^2 p = 25*4 = 100 coefficients (plus intercepts) - why Bayesian shrinkage matters." },
  "ml-garch-volatility-modeling": { q: "GARCH forecasts primarily...", options: ["Return direction", "Conditional volatility (distribution width)", "The price level", "Trading volume"], answer: 1, why: "sigma^2_t = omega + alpha r^2 + beta sigma^2: risk width, not sign." },
  "ml-walk-forward-validation-backtesting": { q: "Why is shuffled K-fold invalid for time series forecasting?", options: ["Too slow", "Future data leaks into training", "Folds are unequal", "It needs labels"], answer: 1, why: "Training on future points to predict the past leaks regime/trend info, flattering error estimates." },
  "ml-prediction-intervals-for-forecasting": { q: "Interval width vs horizon h grows roughly as...", options: ["Constant", "sqrt(h)", "h^2", "log(h) only"], answer: 1, why: "Error variance accumulates ~linearly in h, so sigma_h = sigma_1 sqrt(h)." },
  "ai-hyde": { q: "HyDE needs what training data?", options: ["Labeled query-doc pairs", "None - it is zero-shot", "Click logs", "Fine-tuned embedder"], answer: 1, why: "An LLM writes a hypothetical answer at query time; no relevance labels or embedder training." },
  "ai-query-decomposition-multi-query-retrieval": { q: "Decomposition mainly improves which metric first?", options: ["Precision@1", "Recall across facets", "Generation speed", "Embedding dimension"], answer: 1, why: "Sub-queries pool candidates from every facet; RRF fusion lifts recall@K before reranking." },
  "ai-self-rag": { q: "Self-RAG reflection tokens include...", options: ["[Retrieve], [Relevant], [Supported]", "[BOS], [EOS], [PAD]", "[Mask], [CLS], [SEP]", "[TopK], [TopP]"], answer: 0, why: "Retrieve/No Retrieval, Relevant/Irrelevant, Supported/Unsupported, Useful - interleaved with text." },
  "ai-corrective-rag-crag": { q: "CRAG's retrieval evaluator decides...", options: ["The temperature", "Correct / Ambiguous / Incorrect evidence handling", "Chunk size", "The embedding model"], answer: 1, why: "Scores branch generation: internal only, internal+web, or web fallback, after strip refinement." },
  "ai-raptor-hierarchical-retrieval": { q: "RAPTOR's tree is built by recursively...", options: ["Sorting chunks by date", "Clustering chunks and summarizing clusters", "Pruning the transformer", "Merging vector indexes"], answer: 1, why: "Embed, soft-cluster, LLM-summarize, repeat on summaries up to a root; retrieve collapsed." },
  "ml-reinforce-policy-gradient": { q: "A baseline in REINFORCE mainly reduces...", options: ["Bias of the gradient", "Variance of the gradient estimate", "The learning rate", "Episode length"], answer: 1, why: "E[b grad log pi]=0, so baseline is unbiased; it centers returns and cuts estimator variance (0.524 to 0.280 in the viz)." },
  "ml-actor-critic-a2c": { q: "The critic in actor-critic estimates...", options: ["The optimal action", "V(s), expected return from a state", "The exploration rate", "The reward function exactly"], answer: 1, why: "Critic learns V(s); advantage A = r + gamma V(s') - V(s) grades the actor's action." },
  "ml-dqn-experience-replay": { q: "Experience replay helps DQN primarily by...", options: ["Increasing epsilon", "Decorrelating training transitions and reusing them", "Removing the target network", "Making Q tabular"], answer: 1, why: "Random minibatches from a buffer break temporal correlation and reuse each transition many times." },
  "ml-td-learning-sarsa": { q: "SARSA is on-policy because its TD target uses...", options: ["max over next actions", "The action actually taken next, exploration included", "The episode return", "A target network"], answer: 1, why: "Q(s,a) target r + gamma Q(s',a') with a' the real next action; Q-learning uses max instead." },
  "ml-exploration-strategies-in-rl": { q: "UCB's exploration bonus for an arm shrinks as...", options: ["Reward grows", "The arm is pulled more (1/sqrt(N))", "Epsilon decays", "Temperature rises"], answer: 1, why: "Bonus c sqrt(ln t / N(a)): more pulls, less uncertainty, smaller bonus - directed exploration." },
  "ai-reflexion-self-reflection": { q: "Reflexion improves retries by storing...", options: ["Gradient updates", "Verbal reflections on failures in episodic memory", "Larger context windows only", "Reward model weights"], answer: 1, why: "Attempt, evaluate, reflect in words, store, retry with reflection in context. No weight updates." },
  "ai-agent-memory-architectures": { q: "Semantic memory differs from episodic memory by storing...", options: ["Raw trajectories", "Distilled facts rather than raw experiences", "Only the current context", "Tool code"], answer: 1, why: "Semantic = compact distilled facts; episodic = stored experiences with context. Hybrid systems use both." },
  "ai-multi-agent-debate": { q: "Debate accuracy saturates with more rounds mainly because...", options: ["Tokens run out", "Agents' errors become correlated (groupthink)", "Majority vote stops working mathematically", "Individual accuracy falls to zero"], answer: 1, why: "Critique raises individual accuracy but convergence correlates errors, eroding the independence voting needs." },
  "ai-tool-learning-toolformer": { q: "Toolformer kept a candidate API call in training data only if it...", options: ["Was syntactically valid", "Reduced model loss on the following text", "Was proposed by a human", "Returned a short result"], answer: 1, why: "Self-supervised filter: execute the call, keep it if the result helps predict subsequent text." },
  "ai-agent-evaluation-benchmarks": { q: "An agent with pass@1 = 30% reporting pass@16 = 99.7% is mainly showing...", options: ["Near-perfect reliability", "Attempt budget compounding: 1-(1-p)^k", "Contamination", "Trajectory quality"], answer: 1, why: "pass@k grows with k even at fixed per-attempt p. Report pass@1, k, and cost together." },
  "ml-what-is-machine-learning": { q: "Mitchell's definition: a program learns if performance P at task T improves with...", options: ["More code", "Experience E (data)", "Faster hardware", "More rules"], answer: 1, why: "T/E/P framing: task, experience, performance measure. Improvement with experience is the definition of learning." },
  "ml-traditional-programming-vs-ml": { q: "Traditional programming flow vs ML flow?", options: ["Both: rules + data -> answers", "Traditional: rules + data -> answers; ML: data + answers -> rules", "ML needs no data", "Traditional learns from examples"], answer: 1, why: "ML inverts the flow: examples with known answers are used to infer the rules (the model)." },
  "ml-supervised-learning": { q: "Supervised learning requires training data with...", options: ["Only inputs", "Inputs paired with correct labels", "Rewards only", "No data"], answer: 1, why: "The teacher signal is the label y for each x; classification and regression are its two forms." },
  "ml-unsupervised-learning": { q: "Which is an unsupervised task?", options: ["Spam classification", "House-price prediction", "Customer segmentation by clustering", "Digit recognition"], answer: 2, why: "Segmentation discovers groups in unlabelled data; the others learn from labelled pairs." },
  "ml-regression-vs-classification": { q: "Predicting tomorrow's temperature in degrees is...", options: ["Classification", "Regression", "Clustering", "Association mining"], answer: 1, why: "Continuous numeric output = regression, scored with MSE/MAE rather than accuracy." },
  "ai-what-is-artificial-intelligence": { q: "In the rational-agent frame, an agent is judged by...", options: ["How human it sounds", "Its performance measure in its environment", "Lines of code", "Whether it learns"], answer: 1, why: "Perceive, act, and maximise expected performance measure - learning is only one way to build the agent function." },
  "ai-ai-vs-ml-vs-deep-learning-vs-generative-ai": { q: "Correct nesting of the four terms?", options: ["ML contains AI contains DL contains GenAI", "GenAI inside DL inside ML inside AI", "They are four separate fields", "DL contains GenAI contains AI"], answer: 1, why: "Every GenAI system is deep learning, ML, and AI; a chess search engine is AI but none of the inner layers." },
  "ai-narrow-ai-vs-general-ai": { q: "AlphaGo beating world champions but unable to play checkers shows...", options: ["General AI", "Narrow AI: superhuman in-distribution, no transfer", "A bug", "Consciousness"], answer: 1, why: "Narrow systems excel on their trained task distribution and do not generalise beyond it." },
  "ai-classical-ai-search-bfs-dfs": { q: "BFS uses a ___ and DFS uses a ___.", options: ["Stack; queue", "Queue (FIFO); stack (LIFO)", "Heap; heap", "Set; set"], answer: 1, why: "Frontier discipline is the whole difference: FIFO expands shallowest first, LIFO deepest first." },
  "ai-a-search-heuristic": { q: "A* expands the frontier node with lowest...", options: ["g(n) only", "h(n) only", "f(n) = g(n) + h(n)", "Depth"], answer: 2, why: "Cost so far plus heuristic estimate to goal; admissible h guarantees optimality." },
};

export interface BankQuestion extends Quiz { topicId: string; topicTitle: string; moduleId: string }

export function questionBank(track: TrackId): BankQuestion[] {
  const out: BankQuestion[] = [];
  for (const c of Object.values(CONTENT)) {
    const concept = CONCEPT_BY_ID.get(c.id);
    if (!concept || concept.track !== track) continue;
    out.push({ ...c.quiz, topicId: c.id, topicTitle: concept.title, moduleId: concept.moduleId });
    const extra = EXTRA[c.id];
    if (extra) out.push({ ...extra, topicId: c.id, topicTitle: concept.title, moduleId: concept.moduleId });
  }
  return out;
}

function shuffled<T>(arr: T[], seed: number): T[] {
  const a = [...arr];
  let s = seed * 9301 + 49297;
  const rand = () => { s = (s * 9301 + 49297) % 233280; return s / 233280; };
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [a[i], a[j]] = [a[j] as T, a[i] as T];
  }
  return a;
}

const TRACK_LABEL: Record<TrackId, string> = { ML: "Machine Learning", AI: "Artificial Intelligence" };

export function QuizPage({ sessionToken, track, goHash, initialSection }: { sessionToken: string; track: TrackId; goHash: (h: string) => void; initialSection?: string }) {
  const queryClient = useQueryClient();
  const bank = useMemo(() => questionBank(track), [track]);
  const sections = useMemo(() => {
    const ids = [...new Set(bank.map((q) => q.moduleId))];
    return MODULES.filter((m) => ids.includes(m.id));
  }, [bank]);
  const [mode, setMode] = useState<"choose" | "run" | "done">("choose");
  const [questions, setQuestions] = useState<BankQuestion[]>([]);
  const [idx, setIdx] = useState(0);
  const [picked, setPicked] = useState<number | null>(null);
  const [answers, setAnswers] = useState<{ q: BankQuestion; picked: number }[]>([]);
  const [attempt, setAttempt] = useState(1);
  const [modeLabel, setModeLabel] = useState("");
  const accent = track === "ML" ? "var(--accent)" : "var(--accent-ai)";

  const bestQuery = useQuery({ queryKey: ["quiz-best", sessionToken], queryFn: () => api.getQuizBest({ sessionToken }) });
  const best = bestQuery.data?.best.find((b) => b.track === track);
  const saveBest = useMutation({
    mutationFn: (args: { track: TrackId; score: number; total: number }) => api.setQuizBest({ sessionToken, ...args }),
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["quiz-best", sessionToken] }),
  });

  const recordAnswer = useMutation({
    mutationFn: (args: { topicId: string; track: TrackId; correct: boolean }) => api.recordQuizAnswer({ sessionToken, ...args }),
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["weak-topics"] }),
  });

  const start = (qs: BankQuestion[], label: string, limit?: number) => {
    setQuestions(shuffled(qs, attempt + qs.length).slice(0, limit ?? qs.length));
    setAttempt((a) => a + 1);
    setModeLabel(label); setIdx(0); setPicked(null); setAnswers([]); setMode("run");
    window.scrollTo({ top: 0 });
  };
  const autoStarted = useRef(false);
  useEffect(() => {
    if (!initialSection || autoStarted.current) return;
    const qs = bank.filter((q) => q.moduleId === initialSection);
    const mod = MODULES.find((m) => m.id === initialSection);
    if (qs.length > 0 && mod) { autoStarted.current = true; start(qs, `${mod.id} · ${mod.title}`); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialSection, bank]);

  const current = questions[idx];
  const score = answers.filter((a) => a.picked === a.q.answer).length;

  const next = () => {
    if (picked === null || !current) return;
    const newAnswers = [...answers, { q: current, picked }];
    setAnswers(newAnswers);
    if (idx + 1 >= questions.length) {
      const finalScore = newAnswers.filter((a) => a.picked === a.q.answer).length;
      saveBest.mutate({ track, score: finalScore, total: questions.length });
      setMode("done");
    } else { setIdx(idx + 1); setPicked(null); }
    window.scrollTo({ top: 0 });
  };

  return (
    <div className="max-w-[760px] mx-auto">
      <nav aria-label="Breadcrumb" className="flex flex-wrap items-center gap-1.5 text-sm text-[var(--dim)]">
        <button type="button" className="underline-offset-2 hover:underline min-h-[36px] px-1 font-medium text-[var(--text)]" onClick={() => goHash("#/")}>Dashboard</button>
        <span aria-hidden>/</span>
        <button type="button" className="underline-offset-2 hover:underline min-h-[36px] px-1 font-medium text-[var(--text)]" onClick={() => goHash(`#/${track.toLowerCase()}`)}>{TRACK_LABEL[track]}</button>
        <span aria-hidden>/</span><span aria-current="page" className="px-1 font-medium">{track} Quiz</span>
      </nav>

      <header className="mt-4 rounded-3xl bg-[var(--stage)] text-[var(--stage-text)] p-6 sm:p-8 shadow-xl">
        <p className="font-mono2 text-xs uppercase tracking-[0.18em]" style={{ color: track === "ML" ? "#2dd4bf" : "#a79bff" }}>
          {track} track · dedicated quiz page
        </p>
        <h1 className="font-display text-4xl sm:text-5xl font-semibold mt-2">{track} Quiz</h1>
        <p className="text-white/70 leading-relaxed mt-2 max-w-[560px]">
          Questions only from the {TRACK_LABEL[track]} interactive topics you've been learning — instant
          feedback, explanation after every answer, and a review of anything you miss.
        </p>
        <div className="flex flex-wrap gap-x-6 gap-y-1 mt-4 font-mono2 text-sm">
          <span><strong>{bank.length}</strong> <span className="text-white/60">questions in bank</span></span>
          {best && <span>best score <strong style={{ color: "#f2c14e" }}>{best.best}/{best.total}</strong></span>}
        </div>
      </header>

      {mode === "choose" && (
        <div className="mt-6 space-y-4">
          <button type="button" onClick={() => start(bank, `Mixed ${track} quiz`, 10)}
            className="topic-card w-full text-left rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-6 shadow-sm">
            <span className="font-mono2 text-xs uppercase tracking-[0.16em]" style={{ color: accent }}>Mode 1</span>
            <span className="font-display text-2xl font-semibold block mt-1">Mixed {track} quiz — 10 questions</span>
            <span className="text-[var(--dim)] block mt-1">A shuffled mix across all interactive {track} subtopics. Best for revision and interview prep.</span>
            <span className="font-medium block mt-3" style={{ color: accent }}>Start mixed quiz →</span>
          </button>
          <section className="rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-6 shadow-sm">
            <p className="font-mono2 text-xs uppercase tracking-[0.16em]" style={{ color: accent }}>Mode 2</p>
            <h2 className="font-display text-2xl font-semibold mt-1">Section quiz</h2>
            <p className="text-[var(--dim)] mt-1">Quiz yourself on one section's subtopics at a time.</p>
            <div className="grid sm:grid-cols-2 gap-3 mt-4">
              {sections.map((m) => {
                const qs = bank.filter((q) => q.moduleId === m.id);
                return (
                  <button key={m.id} type="button" onClick={() => start(qs, `${m.id} · ${m.title}`)}
                    aria-label={`Start section quiz ${m.id} ${m.title}`}
                    className="topic-card text-left rounded-2xl border border-[var(--border)] bg-[var(--bg)] p-4 min-h-[84px]">
                    <span className="font-mono2 text-sm font-semibold" style={{ color: accent }}>{m.id}</span>
                    <span className="font-semibold block mt-0.5 leading-snug">{m.title}</span>
                    <span className="text-sm text-[var(--dim)]">{qs.length} questions →</span>
                  </button>
                );
              })}
            </div>
          </section>
          <button type="button" onClick={() => goHash(track === "ML" ? "#/quiz/ai" : "#/quiz/ml")}
            className="w-full px-5 py-3.5 rounded-full border border-[var(--border)] bg-[var(--surface)] font-medium min-h-[52px]">
            Switch to the {track === "ML" ? "AI" : "ML"} Quiz page →
          </button>
        </div>
      )}

      {mode === "run" && current && (
        <section className="mt-6 rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-6 sm:p-8 shadow-sm">
          <div className="flex items-center justify-between gap-3 font-mono2 text-sm">
            <span style={{ color: accent }}>{modeLabel}</span>
            <span className="text-[var(--dim)]">Question {idx + 1} / {questions.length}</span>
          </div>
          <div className="h-2.5 rounded-full bg-[var(--surface2)] mt-3 overflow-hidden" role="progressbar"
            aria-valuenow={idx + 1} aria-valuemin={1} aria-valuemax={questions.length} aria-label="Quiz progress">
            <div className="h-2.5 rounded-full progress-fill" style={{ width: `${((idx + (picked !== null ? 1 : 0)) / questions.length) * 100}%`, background: accent }} />
          </div>
          <p className="font-mono2 text-xs text-[var(--dim)] mt-5">{current.moduleId} · {current.topicTitle}</p>
          <h2 className="font-display text-[26px] font-semibold leading-snug mt-1.5">{current.q}</h2>
          <div className="mt-5 space-y-2.5" role="group" aria-label="Answer options">
            {current.options.map((opt, i) => {
              const state = picked === null ? "" : i === current.answer ? "correct" : i === picked ? "wrong" : "";
              return (
                <button key={i} type="button" aria-pressed={picked === i} disabled={picked !== null}
                  onClick={() => { setPicked(i); recordAnswer.mutate({ topicId: current.topicId, track, correct: i === current.answer }); }}
                  className="w-full text-left px-4 py-3.5 rounded-2xl border min-h-[52px] card-hover disabled:cursor-default"
                  style={{
                    borderColor: state === "correct" ? "#177245" : state === "wrong" ? "#b42318" : "var(--border)",
                    background: state === "correct" ? "rgba(23,114,69,0.1)" : state === "wrong" ? "rgba(180,35,24,0.08)" : "var(--bg)",
                  }}>
                  <span className="font-mono2 text-sm mr-2">{String.fromCharCode(65 + i)}.</span>{opt}
                  {state === "correct" && <span className="ml-2 font-semibold">✓ correct</span>}
                  {state === "wrong" && <span className="ml-2 font-semibold">✗</span>}
                </button>
              );
            })}
          </div>
          {picked !== null && (
            <div role="status" className="mt-5 rounded-2xl bg-[var(--surface2)] p-4 leading-relaxed">
              <strong>{picked === current.answer ? "Correct. " : "Not quite. "}</strong>{current.why}
              <button type="button" className="block mt-2 underline underline-offset-2 font-medium min-h-[36px]"
                onClick={() => goHash(`#/topic/${current.topicId}`)}>
                Revisit the {current.topicTitle} topic page →
              </button>
            </div>
          )}
          <button type="button" disabled={picked === null} onClick={next}
            className="mt-6 w-full px-5 py-3.5 rounded-full text-white font-semibold min-h-[52px] disabled:opacity-40 card-hover"
            style={{ background: accent }}>
            {picked === null ? "Pick an answer to continue" : idx + 1 >= questions.length ? "See my score →" : "Next question →"}
          </button>
        </section>
      )}

      {mode === "done" && (
        <section className="mt-6">
          <div className="rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-6 sm:p-8 text-center shadow-sm">
            <p className="font-mono2 text-xs uppercase tracking-[0.18em]" style={{ color: accent }}>{modeLabel} · complete</p>
            <p className="font-display text-6xl font-semibold mt-3">{score}<span className="text-[var(--dim)] text-4xl"> / {questions.length}</span></p>
            <p className="text-[var(--dim)] mt-2">
              {score === questions.length ? "Perfect score — interview-ready on this set."
                : score >= questions.length * 0.7 ? "Strong. Review the misses below and you're set."
                : "Good start — revisit the missed topics below, then retry."}
            </p>
            {best && <p className="font-mono2 text-sm mt-3">Best {track} score so far: {Math.max(best.best, score)}/{best.total}</p>}
            <div className="flex flex-wrap justify-center gap-3 mt-6">
              <button type="button" onClick={() => start(questions, modeLabel)}
                className="px-6 py-3.5 rounded-full text-white font-semibold min-h-[52px] card-hover" style={{ background: accent }}>
                Retry this quiz
              </button>
              <button type="button" onClick={() => setMode("choose")}
                className="px-6 py-3.5 rounded-full border border-[var(--border)] font-medium min-h-[52px]">
                Choose another quiz
              </button>
            </div>
          </div>
          {answers.some((a) => a.picked !== a.q.answer) && (
            <div className="mt-5 rounded-3xl border border-[var(--border)] bg-[var(--surface)] p-6 shadow-sm">
              <h2 className="font-display text-2xl font-semibold">Review your misses</h2>
              <div className="space-y-5 mt-4">
                {answers.filter((a) => a.picked !== a.q.answer).map((a, i) => (
                  <div key={i} className="border-l-[3px] pl-4" style={{ borderColor: "#b42318" }}>
                    <p className="font-semibold leading-snug">{a.q.q}</p>
                    <p className="text-sm mt-1"><span className="text-[#b42318]">You picked:</span> {a.q.options[a.picked]}</p>
                    <p className="text-sm"><span className="text-[#177245] font-medium">Correct:</span> {a.q.options[a.q.answer]}</p>
                    <p className="text-[var(--dim)] leading-relaxed mt-1">{a.q.why}</p>
                    <button type="button" className="underline underline-offset-2 font-medium min-h-[36px] mt-1"
                      onClick={() => goHash(`#/topic/${a.q.topicId}`)}>
                      Open {a.q.topicTitle} →
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
