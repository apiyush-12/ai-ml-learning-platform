// Batch 20 interactive topics (5 ML normalization/augmentation/losses +
// 5 AI preference optimization).
import type { ConceptContent } from "./content";

export const CONTENT20: Record<string, ConceptContent> = {
  "ml-batch-normalization-vs-layernorm-groupnorm": {
    id: "ml-batch-normalization-vs-layernorm-groupnorm",
    aliases: [],
    tagline: "Same formula, different axis: normalize across the batch, across features, or across channel groups — the axis decides everything.",
    intuition: [
      "All three compute x̂ = (x − μ)/√(σ² + ε) then rescale with learned γ, β. They differ only in which values share a μ and σ. BatchNorm: one statistic per feature, computed across the batch. LayerNorm: one statistic per sample, across all its features. GroupNorm: one per sample per channel group (e.g. 32 groups), in between.",
      "That axis choice has deep consequences. BatchNorm's output for one sample depends on its batchmates, differs between train (batch stats) and test (running averages), and breaks at tiny batch sizes — but its batch noise also regularizes, and it shines in CNNs with large batches. LayerNorm is per-sample, identical at train and test, batch-size immune — mandatory for transformers where sequence lengths and batch sizes vary. GroupNorm keeps per-sample independence while respecting channel structure, the default when detection/segmentation forces batch 2 per GPU.",
      "In the viz, slide N down to 2: BatchNorm's mean-estimate noise σ/√N hits 0.71, so each sample is normalized by a statistic that's mostly noise. LayerNorm/GroupNorm readouts don't move with N at all.",
    ],
    dryRun: [
      "Feature column across 4 samples: [2, 4, 4, 6]. BatchNorm: μ = 4, σ² = (4+0+0+4)/4 = 2, σ ≈ 1.414.",
      "Normalized column: [(2−4)/1.414, 0, 0, (6−4)/1.414] = [−1.414, 0, 0, +1.414] — mean 0, std 1 by construction.",
      "One sample row [1,2,3,4,5,6]: LayerNorm μ = 3.5, σ ≈ 1.708, normalized row starts (1−3.5)/1.708 ≈ −1.46.",
      "Batch-mean noise σ/√N: N=2 → 0.707, N=8 → 0.354, N=32 → 0.177. Small batches literally normalize by noise.",
      "Test time: BatchNorm swaps batch stats for running averages (viz: feature-0 batch mean 2.20 at N=8 vs running mean 2.02) — a train/test mismatch LayerNorm never has.",
    ],
    math: [
      "x̂ = (x − μ)/√(σ² + ε);  y = γ·x̂ + β  (γ, β learned per feature/channel)",
      "BN: μ, σ² over batch per feature · LN: over features per sample · GN: over channel groups per sample",
      "Running stats: μ_run ← (1−m)·μ_run + m·μ_batch, momentum m ≈ 0.1",
      "RMSNorm (LLM variant): x̂ = x/√(mean(x²)+ε) — no mean subtraction, no β",
    ],
    code: `import torch.nn as nn

bn = nn.BatchNorm2d(64)              # per-channel, across batch (CNNs)
ln = nn.LayerNorm(768)               # per-token, across features (transformers)
gn = nn.GroupNorm(32, 64)            # 32 groups of channels (small-batch vision)
rms = nn.RMSNorm(768)                # LLaMA-style: scale only, no centering`,
    example: "Object detection trains at batch 2 per GPU (huge images), where BatchNorm collapses — Mask R-CNN switched to GroupNorm and gained points. Meanwhile every LLM uses LayerNorm/RMSNorm because autoregressive generation processes one token at a time: there is no batch to normalize over.",
    mistakes: [
      "Using BatchNorm with batch size 1–4 and wondering why training is unstable: statistics are noise (σ/√2 ≈ 0.71).",
      "Forgetting model.eval(): BatchNorm keeps using batch stats at inference, so predictions depend on whatever else is in the batch — a classic silent bug.",
      "Putting BatchNorm in a transformer / RNN: variable lengths and per-token processing make batch statistics ill-defined.",
      "Assuming normalization 'fixes internal covariate shift' as originally claimed — later work shows it mainly smooths the loss landscape and allows larger learning rates.",
    ],
    interview: [
      { q: "Why do transformers use LayerNorm, not BatchNorm?", a: "Sequences vary in length, generation is one token at a time, and batch statistics would leak information across positions/samples. LayerNorm normalizes each token independently — same at train and test." },
      { q: "BatchNorm train vs test behavior?", a: "Train: normalize by current batch μ/σ and update running averages. Test: normalize by the frozen running averages. Forgetting eval() is a top production bug." },
    ],
    quiz: { q: "Your detector trains at batch 2 per GPU and BatchNorm is unstable. Best swap?", options: ["LayerNorm over pixels", "GroupNorm", "No normalization", "Bigger ε"], answer: 1, why: "GroupNorm is per-sample (batch-size independent) while respecting channel structure — designed exactly for small-batch vision." },
  },
  "ml-mixup-cutmix-augmentation": {
    id: "ml-mixup-cutmix-augmentation",
    aliases: [],
    tagline: "Train on blends of two images with blended labels, and the model learns to be linear and humble between examples.",
    intuition: [
      "Standard training only ever shows the model pure examples with one-hot labels, so between training points its behavior is unconstrained — sharp, overconfident boundaries. Mixup fills the gaps: x̃ = λx_A + (1−λ)x_B, ỹ = λy_A + (1−λ)y_B, λ ~ Beta(α, α). The model must output 70% cat / 30% dog for a 70/30 blend, which forces approximately linear behavior between classes.",
      "CutMix keeps pixels natural: cut a patch from image B and paste it onto A, with λ set by the patch area fraction. The label is still mixed, but now the model can't rely on one discriminative part (the cat's face might be covered by dog fur) — it must integrate evidence over the whole object, which also improves localization.",
      "Both are vicinal risk minimization: instead of trusting the empirical distribution of points, train on a smoothed neighborhood around pairs of points. The payoff is better generalization, calibration, robustness to label noise and adversarial examples, for ~zero extra compute.",
    ],
    dryRun: [
      "λ = 0.7: blended pixel = 0.7·x_cat + 0.3·x_dog; soft label = [0.7 cat, 0.3 dog].",
      "Label entropy at λ=0.7: −(0.7·ln0.7 + 0.3·ln0.3) ≈ 0.611 nats — the model is trained to be genuinely uncertain here.",
      "CutMix with λ=0.7: patch covers 1−λ = 30% of the area (side ≈ √0.3 ≈ 55% of image side), label still 0.7/0.3.",
      "Loss = λ·CE(pred, y_A) + (1−λ)·CE(pred, y_B) — implementable with soft targets or weighted hard losses.",
      "λ ~ Beta(0.2, 0.2) is U-shaped: most blends stay near-pure (λ near 0 or 1), occasionally near 0.5.",
    ],
    math: [
      "Mixup: x̃ = λx_i + (1−λ)x_j,  ỹ = λy_i + (1−λ)y_j,  λ ~ Beta(α, α)",
      "CutMix: x̃ = M⊙x_i + (1−M)⊙x_j,  λ = 1 − patch_area/image_area",
      "Loss = λ·L(pred, y_i) + (1−λ)·L(pred, y_j)",
      "α ≈ 0.2 (ImageNet mixup) to 1.0; cutmix α = 1.0 common",
    ],
    code: `import numpy as np, torch

lam = np.random.beta(0.2, 0.2)
perm = torch.randperm(x.size(0))
x_mix = lam * x + (1 - lam) * x[perm]
loss = lam * criterion(model(x_mix), y) + (1 - lam) * criterion(model(x_mix), y[perm])`,
    example: "ImageNet training recipes (ResNet, DeiT, ConvNeXt) stack mixup + CutMix + label smoothing as standard: together they are worth ~1–2 points of top-1 and noticeably better calibration. Speech and NLP variants mix spectrograms and hidden states (manifold mixup).",
    mistakes: [
      "Mixing at test time or mixing validation data — augmentation is train-only; eval must see real distribution.",
      "Using α too large (λ always ≈ 0.5): every example is a ghostly double-exposure, underfitting real features.",
      "Applying mixup to tasks needing precise localization without adjusting boxes/masks — CutMix needs label-area accounting.",
      "Expecting mixed labels to hurt accuracy because 'the label is wrong' — the soft target is the point; it regularizes.",
    ],
    interview: [
      { q: "Why does mixup improve calibration?", a: "The model is trained to output λ-confidence on λ-blends, so confidence tracks actual ambiguity instead of saturating at 1.0 everywhere." },
      { q: "Mixup vs CutMix?", a: "Mixup blends all pixels (unnatural images, linear behavior). CutMix pastes a natural patch (forces whole-object evidence, better localization). Often combined." },
    ],
    quiz: { q: "CutMix pastes a patch covering 25% of the image. The soft label is…", options: ["100% original class", "75% original / 25% patch class", "50/50", "25% original / 75% patch"], answer: 1, why: "λ = 1 − patch fraction = 0.75 for the original image, 0.25 for the patch's class." },
  },
  "ml-label-smoothing": {
    id: "ml-label-smoothing",
    aliases: [],
    tagline: "Stop demanding 100% confidence: soft targets cap certainty at a finite, calibrated level.",
    intuition: [
      "One-hot targets tell the model the true class has probability exactly 1 and everything else exactly 0. Cross-entropy against that target is minimized only as the true-class logit → +∞ relative to others, so training keeps inflating logit gaps long after accuracy saturates — overconfident, poorly calibrated probabilities.",
      "Label smoothing (Szegedy et al., Inception-v3) replaces the target with (1−ε) on the true class and ε/K spread over all K classes. Now the loss-optimal prediction is exactly that soft distribution: confidence caps at 1−ε+ε/K, logit gaps stay finite, and the model is penalized for being more certain than the cap.",
      "It is a regularizer in the same family as mixup (soft labels), and the two stack. The known cost: smoothed models make worse teachers for distillation, because their logits carry less 'dark knowledge' about class similarities — smoothing erases exactly that signal.",
    ],
    dryRun: [
      "K = 5, ε = 0.1: target = [0.92, 0.02, 0.02, 0.02, 0.02] (cap = 1 − 0.1 + 0.1/5 = 0.92).",
      "Optimal logit gap = log(0.92/0.02) = log(46) ≈ 3.83 — finite, versus ∞ for hard targets.",
      "CE at the cap p=0.92 ≈ 0.390; at overconfident p=0.999, CE ≈ 0.664 — smoothing actively punishes excess certainty.",
      "ε = 0.2: cap drops to 0.84, logit gap log(0.84/0.04) ≈ 3.04.",
      "ε = 0 recovers hard targets: CE keeps decreasing as p → 1, no cap.",
    ],
    math: [
      "y_smooth = (1−ε)·y_onehot + ε/K",
      "Confidence cap = 1 − ε + ε/K;  optimal logit gap = log((1−ε+ε/K)/(ε/K))",
      "Loss = (1−ε)·CE(hard) + ε·CE(uniform)  — equivalently a KL penalty toward uniform",
      "Typical ε = 0.1 (ImageNet, transformers: 'label_smoothing=0.1' in original Transformer)",
    ],
    code: `import torch.nn as nn

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
loss = criterion(logits, targets)   # targets stay hard class ids`,
    example: "The original Transformer paper trained with label smoothing ε=0.1: perplexity got worse (the model is penalized for certainty) but BLEU/accuracy improved — a clean demonstration that confidence and correctness are different objectives.",
    mistakes: [
      "Judging smoothing by training loss/perplexity: the loss floor is higher by construction (entropy of soft target).",
      "Using smoothed teacher logits for knowledge distillation — dark knowledge is flattened away.",
      "ε too large (0.3+): under-confident model, accuracy drops; 0.05–0.1 is the usual range.",
      "Smoothing when labels are already probabilistic (distillation targets) — double-smoothing.",
    ],
    interview: [
      { q: "Why does label smoothing help calibration?", a: "It caps optimal confidence at 1−ε+ε/K, preventing the logit inflation that makes softmax probabilities overconfident relative to true accuracy." },
      { q: "Label smoothing vs mixup?", a: "Both soften labels. Smoothing spreads ε uniformly over all classes; mixup puts mass on a specific second class proportional to the input blend. They compose." },
    ],
    quiz: { q: "K=10 classes, ε=0.1. The loss-optimal true-class probability is…", options: ["1.00", "0.91", "0.90", "0.99"], answer: 1, why: "Cap = 1 − ε + ε/K = 0.9 + 0.01 = 0.91." },
  },
  "ml-focal-loss": {
    id: "ml-focal-loss",
    aliases: [],
    tagline: "Multiply cross-entropy by (1−p)^γ so easy examples shut up and hard ones get the gradient.",
    intuition: [
      "Class imbalance has a subtler form than skewed labels: even balanced in count, easy examples dominate the loss by sheer number. In dense object detection, ~100k background anchors are classified correctly with p≈0.99, yet their summed cross-entropy swamps the handful of hard positives — the model spends its gradient polishing what it already knows.",
      "Focal loss (Lin et al., RetinaNet) multiplies CE by a modulating factor (1−p_t)^γ, where p_t is the probability assigned to the true class. Well-classified examples (p_t → 1) get factor → 0; hard examples (p_t small) keep factor ≈ 1. γ controls how aggressively easy examples are silenced; γ=0 is plain cross-entropy.",
      "An α_t class-balancing weight is usually added. The result let one-stage detectors match two-stage accuracy, and focal loss is now standard wherever easy negatives flood training: detection, segmentation, imbalanced classification.",
    ],
    dryRun: [
      "γ = 2. Easy p=0.9: weight (1−0.9)² = 0.01, CE 0.105 → focal 0.0011 (100× smaller).",
      "Hard p=0.1: weight (0.9)² = 0.81, CE 2.303 → focal 1.865 (barely touched).",
      "Relative hard:easy weight = (0.9/0.1)² = 81× at γ=2; at γ=5 it is 9⁵ ≈ 59,049×.",
      "Loss share with 90 easy + 9 medium + 10 hard: cross-entropy gives easy examples a large slice; γ=2 crushes their share to ~0.1% (see viz bars).",
      "p=0.5 (medium): weight 0.25 at γ=2 — partial credit, still trained on.",
    ],
    math: [
      "FL(p_t) = −α_t (1−p_t)^γ log(p_t)",
      "γ = 0 → cross-entropy; γ = 2 RetinaNet default; α ≈ 0.25 for positives",
      "Gradient magnitude scales roughly with (1−p_t)^γ — easy examples stop contributing",
    ],
    code: `import torch, torch.nn.functional as F

def focal_loss(logits, targets, gamma=2.0, alpha=0.25):
    logp = F.log_softmax(logits, dim=-1)
    p_t = logp.exp().gather(1, targets[:, None]).squeeze(1)
    ce = -logp.gather(1, targets[:, None]).squeeze(1)
    return (alpha * (1 - p_t) ** gamma * ce).mean()`,
    example: "RetinaNet: focal loss was the missing piece that let a one-stage detector beat two-stage Faster R-CNN on COCO — the architecture was fine all along; the loss was drowning in easy background.",
    mistakes: [
      "Using focal loss for mild imbalance where plain CE + class weights suffice — γ too high can destabilize and hurt calibration.",
      "Forgetting α balancing: focal handles easy/hard, α handles positive/negative frequency; RetinaNet uses both.",
      "Applying focal loss to label-smoothed or noisy labels: the hardest examples may be mislabeled, and focal amplifies exactly those.",
      "Expecting probabilities to stay calibrated — focal loss distorts the optimum away from true probabilities.",
    ],
    interview: [
      { q: "Focal loss vs oversampling/SMOTE for imbalance?", a: "Resampling changes the data distribution and repeats examples; focal loss reweights the loss by difficulty, keeping all data but silencing easy examples. They address count vs difficulty." },
      { q: "What does γ=0 give?", a: "Plain (α-weighted) cross-entropy. γ smoothly interpolates how much easy examples are down-weighted." },
    ],
    quiz: { q: "γ=2, an example with p_t=0.95 gets modulating weight…", options: ["0.95", "0.05", "0.0025", "1.0"], answer: 2, why: "(1−0.95)² = 0.0025 — nearly silenced, as intended for an easy example." },
  },
  "ml-test-time-augmentation-tta": {
    id: "ml-test-time-augmentation-tta",
    aliases: [],
    tagline: "Predict on flips and crops of the same input, average, and let the noise cancel itself.",
    intuition: [
      "A trained model is not perfectly invariant: flip the image and the prediction shifts a little, crop differently and it shifts again. Each view's error is partly independent noise around the same signal. Test-time augmentation runs the model on k transformed copies (flips, crops, small rotations, scales) and averages the predicted probabilities.",
      "Averaging k views with independent noise variance σ² cuts the noise variance to σ²/k — the same reason ensembles work, except the 'members' are one model seeing perturbed inputs. Gains saturate quickly (most by 4–8 views) while compute grows linearly, so TTA is a latency-for-accuracy trade you dial per deployment.",
      "For segmentation/detection, predictions are inverse-transformed back to the original frame before averaging. The transforms must be label-preserving for the task — a horizontal flip is safe for cats, fatal for reading text or left/right medical anatomy.",
    ],
    dryRun: [
      "Monte Carlo in the viz (300 samples, per-view logit noise σ=1.15): 1 view → 80.0% accuracy.",
      "4 views → 82.7%; 8 views → 85.0%; 16 views → 83.7% (saturated; residual error is signal ambiguity, not view noise).",
      "Mean confidence falls 0.787 → 0.724 as views grow: averaging softens overconfident single views — better calibration.",
      "Noise variance of the average: σ²/k — k=4 quarters it, k=16 only halves it again. Diminishing returns are structural.",
      "Cost is exactly k× forward passes; batching the views keeps wall-clock cost well under k× on GPU.",
    ],
    math: [
      "p̄ = (1/k) Σᵢ f(Tᵢ(x))  over label-preserving transforms Tᵢ",
      "Var(noise of average) = σ²/k if independent; ρ-correlated views: σ²(1+(k−1)ρ)/k",
      "Average probabilities (not logits) usually; geometric mean = average log-probs is the alternative",
    ],
    code: `import torch

views = [x, torch.flip(x, dims=[3])]            # original + hflip
# add 4 corner crops + center crop for classic 10-crop TTA
probs = torch.stack([model(v).softmax(-1) for v in views])
pred = probs.mean(0).argmax(-1)`,
    example: "Kaggle-winning image solutions almost always use TTA (flips + multi-scale) for the final submission: a reliable +0.2–0.5% for 4–8× inference cost, which is free when scoring is offline. Medical segmentation uses flip TTA the same way.",
    mistakes: [
      "Using transforms that change the label (vertical flip for digits/text, flips for laterality-sensitive medical images).",
      "Averaging hard predictions (votes) instead of probabilities — throws away confidence information.",
      "Forgetting inverse transforms for dense outputs (segmentation masks must be flipped back before averaging).",
      "Paying 32× latency for the last 0.05%: measure the accuracy-vs-k curve; 4–8 views is the sweet spot.",
    ],
    interview: [
      { q: "TTA vs model ensemble?", a: "Ensemble averages different models (diverse errors, k× training + inference). TTA averages one model over input transforms (cheaper, less diverse). They stack." },
      { q: "Why do TTA gains saturate?", a: "Noise variance falls as σ²/k, and views are correlated; remaining error is genuine ambiguity no averaging removes." },
    ],
    quiz: { q: "TTA with k=9 independent views reduces prediction-noise variance by…", options: ["9×", "3×", "81×", "Not at all"], answer: 0, why: "Variance of a mean of k independent terms is σ²/k — 9× smaller variance, 3× smaller std." },
  },
  "ai-ppo-for-llm-alignment": {
    id: "ai-ppo-for-llm-alignment",
    aliases: [],
    tagline: "Improve the policy with reward feedback, but clip every update so one batch can't wreck the model.",
    intuition: [
      "RLHF's PPO stage: the SFT model generates responses, a reward model scores them, and PPO updates the policy to make high-reward responses more likely. The naive policy gradient is unstable — one batch can push probabilities so far that the model collapses into gibberish that games the reward model.",
      "PPO's fix is the clipped surrogate objective. For each token, r = π_new/π_old measures how much the update wants to change its probability, and A (advantage, from a value/critic network via GAE) says whether the response was better than expected. The objective min(r·A, clip(r, 1−ε, 1+ε)·A) removes any incentive to move r beyond the clip range in the 'improving' direction — a pessimistic trust region with ε=0.2 standard.",
      "On top, a per-token KL penalty to the frozen SFT reference model (β·KL(π‖π_ref)) keeps the policy fluent and prevents reward hacking drift. The full RLHF stack runs four models: policy, reference, reward, critic — which is exactly the cost GRPO and DPO were invented to avoid.",
    ],
    dryRun: [
      "ε = 0.2, good response A = +1. At r = 1.0 objective = 1.0; r = 1.2 → 1.2; r = 1.5 → clipped to 1.2 (no extra gain, gradient 0 beyond).",
      "Bad response A = −1: r = 0.7 → objective min(−0.7, −0.8) = −0.8; pushing r below 0.8 gains nothing further.",
      "But r = 1.5 with A = −1: objective = min(−1.5, −1.2) = −1.5 — making a bad token MORE likely is fully penalized, never clipped away. The clip only limits improvement, not punishment.",
      "Approx KL at r=1.5: (r−1) − log r ≈ 0.095 per token — the KL term prices this drift.",
      "Multiple epochs over the same batch are safe-ish because r drifts from 1 and clipping progressively switches off stale gradients.",
    ],
    math: [
      "L^CLIP = E[ min(r_t·A_t, clip(r_t, 1−ε, 1+ε)·A_t) ],  r_t = π_θ(a_t|s_t)/π_old(a_t|s_t)",
      "Advantage via GAE with critic V(s): A_t = Σ (γλ)^l δ_{t+l}",
      "RLHF reward shaping: R = RM(response) − β·KL(π_θ ‖ π_ref) per token",
      "ε = 0.2 typical; β ≈ 0.01–0.2 (often adaptively controlled to a KL target)",
    ],
    code: `ratio = (logp_new - logp_old).exp()          # per token
clipped = ratio.clamp(1 - 0.2, 1 + 0.2)
obj = torch.min(ratio * advantages, clipped * advantages)
loss = -obj.mean() + 0.01 * kl_to_reference   # + value loss for critic`,
    example: "InstructGPT/ChatGPT's RLHF used PPO with a reward model trained on human rankings — the step that turned a raw GPT-3 completion engine into an assistant that follows instructions. Modern open recipes (TRL's PPOTrainer) still use it where online exploration matters.",
    mistakes: [
      "Thinking clipping bounds KL: it bounds the objective's incentive, not the actual divergence — hence the separate KL penalty.",
      "β (KL coefficient) too small: reward hacking — verbose, sycophantic outputs that score well and read badly.",
      "Advantage normalization forgotten: raw reward scales vary per prompt; whitening advantages per batch stabilizes updates.",
      "Underestimating the stack: policy + reference + reward + critic in memory, plus generation — PPO-RLHF is the most infra-heavy alignment method.",
    ],
    interview: [
      { q: "What does PPO clipping actually prevent?", a: "Destructively large policy updates from one batch: beyond r=1±ε in the improving direction the objective is flat, so gradient vanishes. It is a pessimistic surrogate, not a hard KL constraint." },
      { q: "Why the KL penalty to the reference in RLHF?", a: "Keeps the policy near the fluent SFT model, preventing drift into reward-model exploits and catastrophic forgetting of language quality." },
    ],
    quiz: { q: "ε=0.2, A=+2, ratio r=1.6. The clipped objective term is…", options: ["3.2", "2.4", "2.0", "0"], answer: 1, why: "min(1.6·2, 1.2·2) = min(3.2, 2.4) = 2.4 — improvement beyond r=1.2 earns nothing." },
  },
  "ai-grpo-group-relative-policy-optimization": {
    id: "ai-grpo-group-relative-policy-optimization",
    aliases: [],
    tagline: "Sample a group of answers to one prompt; the group's own mean replaces the critic network.",
    intuition: [
      "PPO needs a critic (value network) to estimate how good a response is relative to expectation — a second model as large as the policy, hard to train, and a source of instability. GRPO (DeepSeekMath, then DeepSeek-R1) deletes it: for each prompt, sample G responses from the current policy, score them all, and define each response's advantage relative to the group: A_i = (r_i − mean(r))/std(r).",
      "Then it runs PPO's clipped objective with those advantages (plus a KL penalty to the reference, estimated per token). Responses better than their siblings get reinforced; worse ones get suppressed. The baseline is empirical and always on-policy for that prompt's difficulty — a hard prompt where all rewards are low still produces a useful ranking.",
      "It pairs naturally with verifiable rewards (exact answer, unit tests, format checks — RLVR), because scoring G samples needs a cheap reward. That combination is what trained DeepSeek-R1's reasoning: GRPO + rule-based rewards, no human preference data, no critic.",
    ],
    dryRun: [
      "G = 8 rewards: [1, 0, 1, 0.2, 0, 1, 0, 0.6]. Mean = 0.475, std ≈ 0.447.",
      "Advantages: r=1 → (1−0.475)/0.447 ≈ +1.18; r=0 → −1.06; r=0.6 → +0.28; r=0.2 → −0.62.",
      "Advantages sum to ~0 within the group by construction — pure relative signal.",
      "If all 8 rewards equal (all solved or all failed): std = 0, advantages all 0 — that prompt teaches nothing this round.",
      "Memory saved vs PPO: no critic model or its optimizer states — roughly a third of the RLHF stack gone.",
    ],
    math: [
      "A_i = (r_i − mean({r_1..r_G})) / std({r_1..r_G})  — same A for every token of response i",
      "Objective: PPO clip on per-token ratios with A_i, minus β·KL(π_θ‖π_ref)",
      "G = 8–64 typical (R1 used large groups); sampling temperature ~1.0 for diversity",
    ],
    code: `rewards = score(sample_group(prompt, G=16))     # verifiable reward
advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
# then PPO clipped objective per token with these advantages`,
    example: "DeepSeek-R1-Zero: GRPO with accuracy + format rewards directly on the base model (no SFT first) spontaneously produced long chain-of-thought, self-verification, and 'aha moments' — emergent reasoning from group-relative RL.",
    mistakes: [
      "Group too small (G=2–4): mean/std estimates are noisy, advantages unstable.",
      "All-equal rewards wasting compute: filter or down-weight prompts with zero reward variance (dynamic sampling in DAPO).",
      "Reward hacking the verifier: format rewards gamed, answer extraction exploited — verifier design is the real work.",
      "Std normalization bias: dividing by std up-weights low-variance (too easy/hard) prompts — later variants (Dr. GRPO) drop the std term.",
    ],
    interview: [
      { q: "GRPO vs PPO in one line?", a: "Same clipped objective; PPO's advantage comes from a learned critic, GRPO's from the mean/std of G sampled siblings — no value network." },
      { q: "Why does GRPO need verifiable rewards more than PPO does?", a: "It scores G samples per prompt every step, so reward must be cheap and unhackable at scale — exact-match/tests fit; a reward model also works but adds cost." },
    ],
    quiz: { q: "Rewards [1,1,1,1] in a GRPO group give advantages…", options: ["All +1", "All 0 — no learning signal", "All −1", "Undefined, training crashes"], answer: 1, why: "Mean=1, std=0 → advantages are 0 (with epsilon guard). Uniform groups teach nothing." },
  },
  "ai-rejection-sampling-fine-tuning-rft-star": {
    id: "ai-rejection-sampling-fine-tuning-rft-star",
    aliases: [],
    tagline: "Sample many solutions, keep only the verified-correct ones, fine-tune — repeat until pass@1 catches pass@k.",
    intuition: [
      "A model that solves a problem 12% of the time at temperature 1 solves it at least once in 8 tries 64% of the time. The ability is already in the weights; greedy decoding just doesn't find it. Rejection sampling fine-tuning (STaR, RFT) harvests that latent ability: sample K solutions per problem, verify each (exact answer, unit tests), keep the correct reasoning traces, and fine-tune on them with plain SFT.",
      "Iterate: the fine-tuned model has higher pass@1, so the next round's samples are better and cover harder problems, producing better training data. It is a self-distillation flywheel that needs no reward model, no critic, no RL — just a verifier and SFT infrastructure.",
      "The ceiling is pass@K coverage and data diversity: once kept traces become near-duplicates of one solution style, gains flatten, and problems the model never solves (pass@K ≈ 0) contribute nothing — those need hints, decomposition, or a stronger teacher.",
    ],
    dryRun: [
      "Start pass@1 = 12%, K = 8: pass@8 = 1 − (0.88)⁸ ≈ 64% of problems yield at least one verified trace.",
      "Per 1000 prompts, expected kept traces = 1000·8·0.12 = 960 verified solutions for round-1 SFT.",
      "Viz recursion (each round closes 18% of the gap, scaled by coverage): pass@1 12% → 22% → 34% → 46% → 55% over 4 iterations.",
      "Kept traces per 1000 prompts grow 960 → 4,431 by iteration 4 — data volume and quality rise together.",
      "Dedupe/cap traces per problem, else easy problems flood the dataset with near-identical solutions.",
    ],
    math: [
      "pass@K = 1 − (1 − p)^K for per-sample success p (independence approximation)",
      "Dataset D_t = {(prompt, trace) : trace sampled from π_t, verifier(trace) = ✓}",
      "π_{t+1} = SFT(π_t or base, D_t) — STaR retrains from base each round to avoid drift",
    ],
    code: `for prompt in problems:
    traces = model.sample(prompt, n=8, temperature=1.0)
    kept += [t for t in traces if verify(t, prompt.answer)]
model = sft(base_model, kept)   # repeat with the improved model`,
    example: "STaR (Zelikman et al.) bootstrapped commonsense QA reasoning this way; DeepSeek-R1's pipeline used rejection sampling from its RL checkpoint to generate 600k reasoning traces for the SFT stage that produced the final R1. Llama's math/code post-training uses RFT heavily.",
    mistakes: [
      "Keeping traces with correct answers but flawed reasoning (lucky guesses) — verifier checks answers, not logic; filter length/format too.",
      "No per-problem cap: easy problems dominate, hard-problem traces drown.",
      "Fine-tuning repeatedly on own outputs without fresh prompts — diversity collapse / model collapse risk.",
      "Temperature too low when sampling: K near-identical traces, coverage no better than pass@1.",
    ],
    interview: [
      { q: "RFT vs GRPO?", a: "RFT: offline, keep only positives, plain SFT — simple, stable, wastes negative samples. GRPO: online RL using relative ranking of all samples including negatives — more signal, more infra." },
      { q: "What limits RFT?", a: "Verifier availability, pass@K coverage (never-solved problems give no data), and diversity collapse across iterations." },
    ],
    quiz: { q: "pass@1 = 10%. With K=16 samples, pass@16 ≈ …", options: ["16%", "55%", "81%", "99%"], answer: 2, why: "1 − 0.9¹⁶ ≈ 1 − 0.185 ≈ 81% — most problems yield a verified trace despite low single-try success." },
  },
  "ai-kto-orpo-preference-optimization": {
    id: "ai-kto-orpo-preference-optimization",
    aliases: [],
    tagline: "KTO learns from unpaired thumbs-up/down; ORPO merges SFT and preference into a single loss.",
    intuition: [
      "DPO needs paired chosen/rejected responses for the same prompt plus a frozen reference model. Real feedback rarely looks like that — production logs give unpaired binary signals (a regeneration, a thumbs-down), and running SFT then DPO is two pipelines. KTO and ORPO each remove one constraint.",
      "ORPO (Odds Ratio Preference Optimization) removes the reference model and the second stage: during SFT itself, add a penalty on the rejected response's odds. Loss = NLL(chosen) + λ·(−log σ(log[odds(chosen)/odds(rejected)])). The model simultaneously learns to produce the chosen response and to suppress the rejected one's odds — one stage, no reference, no reward model.",
      "KTO (Kahneman-Tversky Optimization) removes the pairs: each response is labeled desirable or undesirable, and a prospect-theory loss acts on the implicit reward r = β·log(π/π_ref) relative to a reference point z₀ (estimated from a KL term). Desirable: 1 − σ(r − z₀); undesirable: 1 − σ(z₀ − r). The loss saturates when the model is already sufficiently right, mimicking human loss aversion — and it trains directly on 👍/👎 logs.",
    ],
    dryRun: [
      "ORPO: chosen avg logp −0.4 → p≈0.67, odds≈2.03; rejected −1.1 → p≈0.33, odds≈0.50.",
      "Log odds ratio = log(2.03/0.50) ≈ 1.405; OR loss = −log σ(1.405) ≈ 0.219.",
      "Total ORPO loss = NLL 0.4 + λ·0.219; at λ=0.1 → 0.422. Raising λ strengthens rejection pressure.",
      "KTO desirable example at r=0: loss 1−σ(0)=0.5; r=+1 → 0.269; r=+2 → 0.119 (saturating).",
      "KTO undesirable at r=+1 (model likes a bad response): loss 1−σ(−1)=0.731 — strong push down.",
    ],
    math: [
      "ORPO: L = −log P(y_w|x) − λ·log σ( log[ odds(y_w)/odds(y_l) ] ),  odds(y)=P(y|x)/(1−P(y|x))",
      "KTO: r = β·log(π_θ(y|x)/π_ref(y|x));  L = 1−σ(r−z₀) desirable, 1−σ(z₀−r) undesirable",
      "z₀ = reference point ≈ KL(π_θ‖π_ref) estimated from mismatched pairs in the batch",
    ],
    code: `from trl import ORPOTrainer, KTOTrainer
# ORPO: dataset of {prompt, chosen, rejected} -> one-stage SFT+preference
# KTO:  dataset of {prompt, completion, label: True/False} -> unpaired binary`,
    example: "ORPO's paper fine-tuned Mistral-7B in one stage to beat multi-stage SFT+DPO baselines on AlpacaEval. KTO matched or beat DPO on several benchmarks using only binary labels — the format real product feedback actually arrives in.",
    mistakes: [
      "λ in ORPO too large: rejected-suppression dominates, chosen NLL suffers, fluency drops. λ≈0.1 is the paper's setting.",
      "KTO class imbalance ignored: mostly-desirable logs need weighting (desirable_weight/undesirable_weight) or the model just drifts up.",
      "Assuming KTO needs no reference model — it does (for implicit reward); ORPO is the reference-free one.",
      "Feeding KTO paired data as-is without splitting into binary examples — the format is per-response labels.",
    ],
    interview: [
      { q: "KTO vs DPO data requirements?", a: "DPO needs chosen/rejected pairs per prompt. KTO needs only per-response binary desirable/undesirable labels — matching production feedback." },
      { q: "What does ORPO eliminate vs SFT+DPO?", a: "The separate preference stage and the reference model: odds-ratio penalty rides along inside SFT." },
    ],
    quiz: { q: "You have 50k thumbs-up/down logs, no pairs. Which method fits directly?", options: ["DPO", "KTO", "PPO with reward model only", "ORPO"], answer: 1, why: "KTO is designed for unpaired binary feedback; DPO/ORPO need chosen/rejected pairs." },
  },
  "ai-simpo-length-normalized-rewards": {
    id: "ai-simpo-length-normalized-rewards",
    aliases: [],
    tagline: "Reward = average logprob, not the sum — so longer answers stop being punished for existing.",
    intuition: [
      "DPO's implicit reward is β·log(π/π_ref) summed over tokens. Sums grow more negative with length, so a long, good answer can score below a short, mediocre one — and DPO training inherits a length bias in both directions (it can also learn to inflate length if chosen responses are longer). SimPO (Simple Preference Optimization) defines reward as the average per-token logprob: r = (β/|y|)·Σ log π(y_t).",
      "Two more simplifications: no reference model at all (the average logprob is already a stable, bounded-ish quantity), and a target reward margin γ inside the sigmoid — the loss −log σ(r_chosen − r_rejected − γ) keeps pushing until chosen beats rejected by at least γ, instead of stopping at any positive margin.",
      "The result is the simplest objective in the DPO family and, in the paper, stronger: +6.4 points over DPO on AlpacaEval 2 length-controlled win rate, with less length exploitation.",
    ],
    dryRun: [
      "Chosen: 50 tokens, avg logp −0.5 → sum −25. Rejected: 20 tokens, avg logp −0.7 → sum −14.",
      "Summed margin = −25 − (−14) = −11: summed reward ranks the worse-per-token rejected answer higher. Length bias in action.",
      "Average margin = −0.5 − (−0.7) = +0.2: correct ranking by per-token quality.",
      "SimPO loss at β=2, γ=0.5: −log σ(2·0.2 − 0.5) = −log σ(−0.1) ≈ 0.744 — still learning, margin below target.",
      "Summed version loss ≈ 22.5 — a huge, length-driven gradient in the wrong direction.",
    ],
    math: [
      "r_SimPO(x, y) = (β/|y|) Σ_t log π_θ(y_t | x, y_<t)",
      "L = −log σ( r(x, y_w) − r(x, y_l) − γ )",
      "β ≈ 2–2.5, γ ≈ 0.5–1.6 in the paper (note: β here scales average logp, unlike DPO's sum)",
    ],
    code: `avg_logp = (logp * mask).sum(1) / mask.sum(1)     # per response
r_chosen, r_rejected = beta * avg_logp[::2], beta * avg_logp[1::2]
loss = -F.logsigmoid(r_chosen - r_rejected - gamma).mean()`,
    example: "SimPO was used in several open post-training recipes (e.g. Llama-3 instruct variants in the paper) beating DPO and ORPO on AlpacaEval2/Arena-Hard while removing the reference model from memory — half the GPU footprint of DPO.",
    mistakes: [
      "Reusing DPO's β (0.1) for SimPO: average logp is ~|y|× smaller than the sum, so β must be ~2+. Wrong β = no learning.",
      "γ = 0: loses the target-margin benefit; the model stops at barely-positive margins.",
      "Thinking length normalization removes all length effects — generation length is still influenced by EOS probability learning.",
      "Applying SimPO where chosen/rejected differ mainly in length by design (summarization brevity) without checking what the margin rewards.",
    ],
    interview: [
      { q: "SimPO vs DPO in one line?", a: "DPO reward = β·summed log-ratio to a reference; SimPO reward = β·average logprob, no reference, plus a target margin γ." },
      { q: "Why does summed logprob bias against length?", a: "Every token adds a negative logprob, so longer sequences accumulate more negative reward regardless of per-token quality." },
    ],
    quiz: { q: "Chosen 100 tokens avg logp −0.4; rejected 10 tokens avg logp −0.9. Summed margin (chosen − rejected) is…", options: ["+0.5", "−31", "+31", "0"], answer: 1, why: "Sums: −40 vs −9, margin −31 — summed reward prefers the short bad answer; average margin is +0.5." },
  },
};
