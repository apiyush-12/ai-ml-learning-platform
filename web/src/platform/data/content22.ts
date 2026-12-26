// Batch 22 interactive topics (5 ML generalization & optimization landscape,
// 5 AI data-centric & adaptation).
import type { ConceptContent } from "./content";

export const CONTENT22: Record<string, ConceptContent> = {
  "ml-sharpness-aware-minimization-sam": {
    id: "ml-sharpness-aware-minimization-sam",
    aliases: [],
    tagline: "Don't just minimize the loss — minimize the worst loss in a neighborhood of your weights, and flat minima win.",
    intuition: [
      "Sharpness-Aware Minimization (Foret et al., 2021) changes the objective from min L(w) to min max_{‖ε‖≤ρ} L(w+ε): find weights whose entire ρ-neighborhood has low loss. A sharp minimum can have the lowest train loss yet sit in a narrow crevice where tiny weight changes explode the loss; SAM's objective prices that fragility in, so it prefers flat basins that generalize better.",
      "Each step is two passes: (1) climb — perturb uphill, ε ≈ ρ·g/‖g‖ where g = ∇L(w) (the first-order worst neighbor); (2) descend — take the gradient step at the perturbed point w+ε, applied to w. That costs 2× forward/backward per step, the main practical price. Variants (ASAM, GSAM, LookSAM) adapt the neighborhood geometry or cut the cost.",
      "In the viz, the sharp well has lower train loss (−0.007 vs 0.050) but at ρ = 0.15 its worst neighbor reaches 0.290 while the flat well's worst neighbor is only 0.072. Plain SGD (ρ = 0) picks sharp; SAM's objective picks flat. Slide ρ and watch the crossover happen around ρ ≈ 0.06.",
    ],
    dryRun: [
      "Toy quadratic L(x,y) = ½(4x² + y²) at w = (1,1): L = 2.5, gradient g = (4,1), ‖g‖ = √17 ≈ 4.123.",
      "Climb step with ρ = 0.1: ε = 0.1·(4,1)/4.123 ≈ (0.097, 0.024), so w+ε ≈ (1.097, 1.024) and L(w+ε) ≈ 2.931 — sharpness ≈ 0.431 above L(w).",
      "Descend step uses ∇L(w+ε) = (4.388, 1.024) instead of (4,1): the update is pulled harder in the sharp x-direction, steering w toward regions where that pull is smaller — flatter ground.",
      "Viz wells: ρ = 0.05 → sharp worst 0.032 vs flat worst 0.052 (sharp still wins); ρ = 0.10 → 0.139 vs 0.060 (flat wins); ρ = 0.15 → 0.290 vs 0.072.",
      "ρ is a real hyperparameter: too small ≈ SGD, too large over-regularizes and underfits. Typical values: 0.05 for ResNets on CIFAR, ~0.01–0.1 scaled by model/dataset; ASAM makes it scale-invariant.",
    ],
    math: [
      "SAM objective: min_w max_{‖ε‖₂≤ρ} L(w+ε)  ≈  min_w [L(w) + ρ‖∇L(w)‖]  (first-order)",
      "Perturbation: ε̂ = ρ·∇L(w)/‖∇L(w)‖;  update: w ← w − η·∇L(w+ε̂)",
      "Sharpness at w: max_{‖ε‖≤ρ} L(w+ε) − L(w) ≈ ρ‖∇L(w)‖ + (ρ²/2)·λ_max(H)",
      "Cost: 2 forward + 2 backward passes per step (LookSAM/ASAM reduce or adapt this)",
    ],
    code: `# SAM optimizer wrapper (PyTorch sketch)
class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        super().__init__(params, dict(rho=rho, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
    @torch.no_grad()
    def first_step(self):
        grad_norm = torch.norm(torch.stack([p.grad.norm() for p in self.param_groups[0]["params"] if p.grad is not None]))
        for p in self.param_groups[0]["params"]:
            if p.grad is None: continue
            e = p.grad * (self.param_groups[0]["rho"] / (grad_norm + 1e-12))
            p.add_(e); p.state["e"] = e          # climb to w + eps
    @torch.no_grad()
    def second_step(self):
        for p in self.param_groups[0]["params"]:
            if p.grad is None: continue
            p.sub_(p.state["e"])                 # back to w, keep grad at w+eps
        self.base_optimizer.step()               # descend with that gradient`,
    example: "SAM famously improved ImageNet generalization (it was a key ingredient in the first model to beat prior SOTA on ImageNet without extra data, via EfficientNet+SAM) and is now a standard trick for ViT training, where it also stabilizes optimization. It is equally used in LLM fine-tuning recipes when generalization to shifted prompts matters.",
    mistakes: [
      "Forgetting the 2× compute: SAM does two forward/backward passes per step. Budget training time accordingly or use LookSAM-style approximations.",
      "Using one global ρ for all layers/scales: layers with larger weight norms get relatively smaller neighborhoods — ASAM's adaptive, scale-invariant perturbation fixes this.",
      "Applying SAM with BatchNorm carelessly: the climb pass updates BN running stats on perturbed weights; freeze BN stats during the first pass (common implementation detail).",
      "Expecting SAM to fix a bad LR schedule or tiny dataset: it biases toward flat minima among reachable ones; it cannot create generalization signal that isn't there.",
    ],
    interview: [
      { q: "What does SAM optimize that SGD doesn't?", a: "Worst-case loss in a ρ-ball around w, not loss at w. First-order that's L(w) + ρ‖∇L(w)‖ — it penalizes gradient norm/sharpness, steering to flat basins that generalize and quantize better." },
      { q: "What's SAM's main cost and one way to cut it?", a: "2× forward/backward per step. LookSAM reuses the ascent direction for several steps; ASAM/GSAM improve geometry; mSAM applies SAM to a subset of parameters." },
    ],
    quiz: { q: "SAM's perturbation ε is approximately…", options: ["Random Gaussian noise", "ρ·g/‖g‖ — uphill along the normalized gradient", "The weight decay term", "−η·g (a descent step)"], answer: 1, why: "First-order worst neighbor in a ρ-ball lies along the gradient direction: ε = ρ·g/‖g‖. Then descend using ∇L(w+ε)." },
  },
  "ml-loss-landscapes-flat-minima": {
    id: "ml-loss-landscapes-flat-minima",
    aliases: [],
    tagline: "Two minima can fit training data equally well — the flat one survives contact with new data, the sharp one doesn't.",
    intuition: [
      "The loss landscape is L(w) over weight space. Near a minimum, curvature is described by the Hessian: large eigenvalues = sharp directions where loss rises steeply, small eigenvalues = flat directions. The flat-minima hypothesis (Hochreiter & Schmidhuber; Keskar et al.) says flat minima generalize better because test data effectively perturbs the loss surface — a minimum that is flat tolerates that shift, a sharp one falls off a cliff.",
      "Evidence: large-batch training tends to find sharper minima and generalize worse (the 'generalization gap'); small batches / label noise / SAM bias toward flat regions. Flatness also predicts robustness to quantization and pruning: if loss barely rises when weights move a little, rounding weights to INT8 or zeroing small ones hurts less.",
      "In the viz both wells have train loss 0. A perturbation δ = 0.4 raises the sharp well (curvature k = 20) to ½·20·0.16 = 1.60, the flat well (k = 2) to only 0.16. Same fit, 10× different fragility — that gap is the whole argument.",
    ],
    dryRun: [
      "Quadratic well L = ½k(w−w*)². Perturbation δ ⇒ ΔL = ½kδ². Sharp k = 20, δ = 0.4: ΔL = ½·20·0.16 = 1.60.",
      "Flat k = 2, same δ: ΔL = ½·2·0.16 = 0.16. Ratio = k_sharp/k_flat = 10, independent of δ.",
      "Halve δ to 0.2: sharp 0.40, flat 0.04 — quadratic in δ, so small shifts are forgiving in both, large shifts separate them fast.",
      "Hessian view: k is the Hessian eigenvalue along that direction. Sharpness measures (λ_max(H), trace(H), SAM's ρ-ball worst case) all estimate this curvature.",
      "Caveat (Dinh et al.): reparameterizing a network (e.g. scaling one layer up, next down) can make the same function look arbitrarily sharp or flat — naive sharpness is not reparameterization-invariant, which is why adaptive measures (ASAM) exist.",
    ],
    math: [
      "Near minimum: L(w*+δ) ≈ L(w*) + ½·δᵀHδ,  H = Hessian; worst direction ΔL = ½·λ_max(H)·‖δ‖²",
      "Sharpness measures: λ_max(H), trace(H), or max_{‖ε‖≤ρ} L(w+ε) − L(w) (SAM)",
      "Generalization intuition: test loss ≈ train loss + curvature × (train/test mismatch)²",
      "Flat-seeking: small batch + noise, SAM, SWA (average weights along trajectory), label smoothing",
    ],
    code: `# Estimate sharpness: worst loss increase under random perturbations
import torch

def sharpness(model, loss_fn, batches, rho=0.05, trials=20):
    base = evaluate(model, loss_fn, batches)
    worst = base
    params = [p for p in model.parameters() if p.requires_grad]
    backup = [p.detach().clone() for p in params]
    for _ in range(trials):
        with torch.no_grad():
            for p in params:
                p.add_(torch.randn_like(p) * rho / (p.norm() + 1e-12) * p.norm().sqrt())
        worst = max(worst, evaluate(model, loss_fn, batches))
        with torch.no_grad():
            for p, b in zip(params, backup): p.copy_(b)
    return worst - base   # larger = sharper minimum`,
    example: "Quantization-aware deployment: models in flat minima survive INT8 rounding with minimal accuracy loss, while sharp-minimum models can collapse — one reason SAM/SWA-trained checkpoints are preferred for edge deployment. The large-batch generalization gap in distributed training is the same phenomenon at scale.",
    mistakes: [
      "Comparing raw sharpness across architectures/parameterizations: rescaling layers changes measured sharpness without changing the function (Dinh et al.). Compare within a fixed parameterization or use adaptive measures.",
      "Treating flatness as the only goal: the flattest minimum of all is a constant model. Flatness helps among minima with comparable train loss.",
      "Confusing flat minima with underfitting: flat refers to curvature at the solution, not to high train loss.",
      "Measuring sharpness in one random direction and declaring victory: use worst-case (gradient/Hessian) directions; random directions mostly probe flat subspaces in high dimensions.",
    ],
    interview: [
      { q: "Why do flat minima generalize better, intuitively?", a: "Test data shifts the effective loss surface. In a flat basin the shifted minimum is nearby with similar loss; in a sharp crevice the same shift moves you up a steep wall. ΔL ≈ ½·curvature·shift²." },
      { q: "What's the strongest criticism of sharpness measures?", a: "Reparameterization: scaling adjacent layers inversely keeps the function identical but changes Hessian eigenvalues arbitrarily (Dinh et al. 2017). Adaptive/normalized sharpness (ASAM) addresses it." },
    ],
    quiz: { q: "Perturbation δ = 0.4 in a well with curvature k = 20 raises loss by…", options: ["0.4", "0.8", "1.6", "8.0"], answer: 2, why: "ΔL = ½kδ² = ½·20·0.16 = 1.6. A k = 2 well would rise only 0.16." },
  },
  "ml-double-descent": {
    id: "ml-double-descent",
    aliases: [],
    tagline: "Test error falls, spikes at the interpolation threshold, then falls again — bigger models can generalize better even at zero train error.",
    intuition: [
      "Classical statistics says test error is U-shaped in model complexity: too simple underfits, too complex overfits. Double descent (Belkin et al., 2019) adds a second descent: as parameters p approach sample size n, test error peaks — the model just barely interpolates (fits) the training data, including label noise, with wild, high-variance solutions. Past that threshold (p > n), many interpolating solutions exist and the optimizer's implicit bias picks smoother, lower-norm ones, so test error falls again, often below the classical minimum.",
      "It reconciles the 'paradox' of modern deep learning: huge networks with p ≫ n and zero train error generalize excellently. The dangerous zone is not 'big model' but 'model just big enough to memorize' — near the interpolation threshold. The phenomenon appears in model size, training time (epoch-wise double descent), and sample size.",
      "In the viz: test error 37.0% at p/n = 0.1, down to 30.9% at 0.3, spiking to 77.0% at p/n = 1, then down to 14.7% at p/n = 5 and 13.4% at 10 — while train error is 0 everywhere past the threshold. Memorizing training data is not the enemy; barely memorizing it is.",
    ],
    dryRun: [
      "Viz model: train error = 0.35·max(0, 1−p/n)^1.5; test = 0.12 + 0.30/(1+2p/n) + 0.55·exp(−(ln p/n)²/(2·0.35²)).",
      "p/n = 0.5: train 12.4%, test 34.7%. p/n = 1: train 0%, test 77.0% — the peak, exactly at interpolation.",
      "p/n = 2: test 25.7%. p/n = 5: test 14.7%. p/n = 10: 13.4% — second descent beats every under-parameterized point.",
      "Why the peak: near p = n the interpolating solution is nearly unique and must contort to fit label noise (variance explodes, like a near-singular linear system).",
      "Why the recovery: for p ≫ n, gradient descent converges to (near) minimum-norm interpolants — implicit regularization — and averaging over many effective solutions reduces variance.",
    ],
    math: [
      "Interpolation threshold: p ≈ n (parameters ≈ samples); train error → 0 there",
      "Risk decomposition near threshold: variance term ∝ σ²·p/|n−p| blows up as p → n (linear-model intuition)",
      "Over-parameterized regime: implicit bias of GD → min-norm / max-margin interpolant",
      "Also: epoch-wise (longer training) and sample-wise (more data can hurt near threshold) double descent",
    ],
    code: `# Double descent with random features / ridge-less interpolation (sketch)
import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
n, d = 200, 50
X = rng.normal(size=(n, d)); y = X @ rng.normal(size=d) + 0.5 * rng.normal(size=n)
X_test = rng.normal(size=(1000, d)); y_test = X_test @ np.zeros(d)  # fill true w in practice

for p in [20, 50, 100, 200, 400, 1000]:          # random feature count = model size
    W = rng.normal(size=(d, p)) / np.sqrt(d)
    feats, feats_test = np.tanh(X @ W), np.tanh(X_test @ W)
    model = LinearRegression().fit(feats, y)      # interpolates when p >= n
    print(p, "train MSE", ((model.predict(feats) - y) ** 2).mean())`,
    example: "Why GPT-scale models keep improving with size despite memorizing training text, and why a mid-size model fine-tuned to exactly fit a small noisy dataset can be the worst choice. Practically: either regularize/early-stop in the classical regime, or go well past the threshold — avoid lingering at p ≈ n with noisy labels.",
    mistakes: [
      "Citing double descent as 'overfitting is impossible': the peak is real and brutal with label noise; without noise the peak shrinks dramatically.",
      "Confusing parameters with effective complexity: architecture, regularization, and training time move the threshold; p is a proxy.",
      "Ignoring epoch-wise double descent: test error can rise mid-training then fall again — early stopping on the first rise can stop too soon (or the rise can be real divergence; validate).",
      "Assuming more data always helps monotonically: sample-wise double descent means adding data can move you toward the threshold and temporarily hurt.",
    ],
    interview: [
      { q: "Where is test error worst in double descent, and why?", a: "At the interpolation threshold p ≈ n: the model barely fits training labels (including noise) with a near-unique, high-variance solution. Past it, many interpolants exist and implicit bias picks smooth ones." },
      { q: "How does double descent resolve the deep-learning generalization paradox?", a: "Zero train error doesn't imply bad generalization in the over-parameterized regime: GD's implicit regularization (min-norm/max-margin bias) selects good interpolants, so test error descends again as p grows." },
    ],
    quiz: { q: "In double descent, the test-error peak occurs when…", options: ["The model is smallest", "Parameters ≈ samples (interpolation threshold)", "Train error is highest", "The model is largest"], answer: 1, why: "At p ≈ n the model just barely interpolates noisy labels with high variance; beyond it, smoother interpolants generalize better." },
  },
  "ml-lottery-ticket-hypothesis": {
    id: "ml-lottery-ticket-hypothesis",
    aliases: [],
    tagline: "Inside every dense network hides a sparse subnetwork that — rewound to its original initialization — trains to full accuracy alone.",
    intuition: [
      "The Lottery Ticket Hypothesis (Frankle & Carbin, 2019): a randomly initialized dense network contains a sparse subnetwork (a 'winning ticket') that, trained in isolation from its original initialization, reaches comparable accuracy in comparable time. Finding it: train the dense net, prune smallest-magnitude weights (say 20%), rewind survivors to their initial values, retrain, repeat — iterative magnitude pruning.",
      "The striking part is that both ingredients matter: the mask (which weights) and the original initialization (their starting values). The same mask with fresh random weights trains noticeably worse, especially at high sparsity. Interpretation: dense training is partly a search over subnetworks/initializations; the ticket was 'lucky' from the start — hence lottery.",
      "In the viz, 8 pruning rounds leave 16.8% of weights: the ticket holds 90.8% vs 92.0% dense, while the same mask re-initialized randomly drops to 79.9%. Past ~6% remaining, even the ticket collapses — there is a sparsity limit.",
    ],
    dryRun: [
      "Each round keeps 80%: remaining after r rounds = 0.8^r. r = 8 ⇒ 0.168 (16.8%); r = 16 ⇒ 0.028 (2.8%).",
      "Viz accuracy model: ticket = 92 − 1.5(1−f) − 14·max(0, 0.06−f)/0.06, f = fraction remaining.",
      "r = 6 (f = 26.2%): ticket 90.9%, random re-init 81.9%. r = 8 (f = 16.8%): ticket 90.8%, re-init 79.9%.",
      "r = 16 (f = 2.8%): ticket falls to ~83% — below the ~6% sparsity floor the subnetwork no longer has capacity/connectivity to fit.",
      "Rewinding matters: later work rewinds to an early-training checkpoint (not initialization) for large networks, where pure init-rewind fails — tickets exist but need 'warmup' to stabilize.",
    ],
    math: [
      "Ticket: mask m ∈ {0,1}^p, subnetwork f(x; m⊙θ₀) trains to ≈ dense accuracy",
      "Iterative magnitude pruning: train → prune smallest |θ| (20%/round) → rewind θ₀ → repeat",
      "Sparsity after r rounds at rate q: remaining fraction (1−q)^r",
      "Related: strong lottery tickets (untrained subnetworks that already work), pruning at initialization (SNIP/GraSP)",
    ],
    code: `# Iterative magnitude pruning + rewind (PyTorch sketch)
import torch, torch.nn.utils.prune as prune

theta0 = {n: p.detach().clone() for n, p in model.named_parameters()}  # save init
for round in range(8):
    train(model, data)                                   # train dense-ish net
    for module in prunable_modules(model):
        prune.l1_unstructured(module, name="weight", amount=0.2)  # drop smallest 20%
    with torch.no_grad():                                # rewind survivors to init
        for n, p in model.named_parameters():
            p.copy_(theta0[n] * mask_of(p))              # keep mask, restore values
# final ticket: ~0.8**8 = 16.8% of weights, retrain once more`,
    example: "Model compression for edge deployment starts from this insight: prune → fine-tune → quantize pipelines ship networks at 10–20% of original size with ~1 point accuracy loss. The hypothesis also motivates pruning-at-initialization methods and sparse training that never materializes the dense network.",
    mistakes: [
      "Pruning once to 90% sparsity and expecting ticket quality: iterative prune-retrain cycles find far better tickets than one-shot pruning at the same final sparsity.",
      "Re-initializing pruned networks randomly and blaming the mask: the original initialization is half the ticket; random re-init is the control that proves it.",
      "Assuming tickets are free: finding one costs many dense trainings — total compute exceeds dense training unless tickets transfer across datasets/tasks (they partially do).",
      "Ignoring structured vs unstructured sparsity: magnitude pruning gives irregular sparsity that needs sparse kernels to speed up real hardware; channel/filter pruning is hardware-friendly but less accurate.",
    ],
    interview: [
      { q: "What exactly is a winning lottery ticket?", a: "A sparse subnetwork (mask) plus its original initialization values, which trained alone matches the dense network's accuracy. Same mask + random init does worse — initialization luck is part of the ticket." },
      { q: "How are tickets found, and what's the catch?", a: "Iterative magnitude pruning with rewinding. Catch: search cost (many dense trainings) and init-rewind failing at large scale without warmup/rewind-to-early-checkpoint." },
    ],
    quiz: { q: "After 8 rounds of pruning 20% each time, weights remaining ≈…", options: ["20%", "16.8%", "40%", "2.8%"], answer: 1, why: "0.8^8 ≈ 0.168. Multiplicative: each round removes 20% of what remains, not of the original." },
  },
  "ml-gradient-noise-critical-batch-size": {
    id: "ml-gradient-noise-critical-batch-size",
    aliases: [],
    tagline: "Bigger batches give cleaner gradients — until the critical batch size, after which you pay more compute for almost no fewer steps.",
    intuition: [
      "A minibatch gradient is a noisy estimate of the full gradient: variance σ²/B for batch size B. Small B = noisy steps but many of them (and noise can even help generalization / escape sharp minima). Large B = accurate steps, parallelizable, but each step costs B examples. The gradient noise scale (McCandlish et al.) B_noise = tr(Σ)/‖G‖² measures how much noise there is relative to signal; the critical batch size ≈ B_noise is where returns diminish.",
      "Steps-to-target scales as (1 + B_crit/B): below B_crit, doubling B nearly halves steps (near-perfect parallelism); above it, steps barely drop while compute per step doubles. This is also why linear LR scaling (double B, double LR) works only up to ~B_crit — beyond it, LR must saturate or training destabilizes / generalizes worse.",
      "In the viz (B_crit = 512): B = 32 → steps factor 17.0; B = 512 → 2.0 (8.5× speedup for 16× batch); B = 8192 → 1.06 (only 1.9× more speedup for another 16× compute). Gradient sd falls as √(32/B): 1.00 → 0.25 → 0.06.",
    ],
    dryRun: [
      "Gradient variance: Var(ĝ) = σ²/B. B: 32 → 512 (16×) cuts variance 16× but sd only 4× (1.00 → 0.25 relative).",
      "Steps factor (1 + 512/B): B=32 ⇒ 17.0; B=128 ⇒ 5.0; B=512 ⇒ 2.0; B=2048 ⇒ 1.25; B=8192 ⇒ 1.0625.",
      "Speedup vs B=32: 512 ⇒ 17/2 = 8.5×; 8192 ⇒ 17/1.0625 = 16.0×. The last 16× of batch bought less than 2×.",
      "Examples processed ∝ B × steps: B=512 ⇒ 1024 units; B=8192 ⇒ 8704 units — 8.5× more data/compute for 1.9× fewer steps.",
      "Linear LR scaling from base (B=32, LR=0.1): B=512 ⇒ LR 1.6; beyond critical, cap LR — viz readout saturates at 1.60.",
    ],
    math: [
      "Minibatch gradient: ĝ = G + noise, Var = Σ/B (Σ = per-example gradient covariance)",
      "Gradient noise scale: B_noise = tr(Σ)/‖G‖² ≈ critical batch size",
      "Steps to target ∝ (1 + B_noise/B); examples ∝ B + B_noise (linear past critical)",
      "LR scaling: η ∝ B while B ≲ B_crit, then saturate (or sqrt scaling as compromise)",
    ],
    code: `# Estimate gradient noise scale from two batch sizes (McCandlish et al.)
# Measure gradient variance at batch B:  Var_B = tr(Sigma)/B
# B_noise = tr(Sigma) / ||G||^2  -- compare with your batch size.
import torch

def grad_stats(model, batches):
    grads = []
    for x, y in batches:                       # per-example or small-batch grads
        loss = loss_fn(model(x), y)
        g = torch.autograd.grad(loss, model.parameters())
        grads.append(torch.cat([t.flatten() for t in g]))
    G = torch.stack(grads)
    mean_g = G.mean(0)
    tr_sigma = ((G - mean_g) ** 2).sum(1).mean()   # trace of covariance
    return tr_sigma / (mean_g.norm() ** 2 + 1e-12)  # B_noise estimate`,
    example: "Distributed LLM training chooses global batch sizes (millions of tokens) by exactly this tradeoff: too small wastes GPU parallelism, too large wastes tokens/compute for negligible step savings and hurts generalization. B_noise also grows during training (signal shrinks), motivating batch-size warmup schedules.",
    mistakes: [
      "Scaling batch 32 → 8192 and expecting 256× speedup: steps saturate at the critical batch size; wall-clock gains flatten while compute explodes.",
      "Linearly scaling LR indefinitely with B: past B_crit the LR must saturate, else instability and the large-batch generalization gap.",
      "Treating gradient noise as pure evil: SGD noise biases toward flat minima and can improve generalization; removing it entirely (full-batch) often hurts.",
      "Measuring B_crit once at initialization: noise scale changes over training (usually grows), so optimal B grows too — batch warmup exploits this.",
    ],
    interview: [
      { q: "What is the critical batch size?", a: "≈ gradient noise scale tr(Σ)/‖G‖²: below it, doubling batch nearly halves steps-to-target; above it, steps barely drop and extra examples are wasted compute." },
      { q: "Why does linear LR scaling break at large batch?", a: "It assumes noise-dominated updates where bigger B ≈ more parallel SGD steps. Past B_crit updates are signal-dominated; LR that large overshoots curvature limits and lands in sharp minima." },
    ],
    quiz: { q: "Steps factor (1 + B_crit/B) with B_crit = 512 at B = 512 equals…", options: ["1.0", "2.0", "17.0", "512"], answer: 1, why: "1 + 512/512 = 2. At B = 32 it's 17, so B = 512 needs 8.5× fewer steps — not 16×." },
  },
  "ai-curriculum-learning": {
    id: "ai-curriculum-learning",
    aliases: [],
    tagline: "Order training data easy → hard, like a syllabus, and the same dataset teaches faster and better.",
    intuition: [
      "Curriculum learning (Bengio et al., 2009) trains on easy examples first and gradually introduces harder ones, mimicking human education. Early in training the model is essentially random; hard/noisy examples produce huge, conflicting gradients that can trap it in bad minima. Easy examples first establish the coarse structure (clean gradients, sensible features), then hard examples refine decision boundaries.",
      "Two ingredients: a difficulty measure (human-designed, loss under a reference model, length for sequences, noise level) and a pacing function (how fast hard examples phase in — linear, exponential, or competence-based where the fraction of data used grows with training progress). Self-paced learning goes further: the model itself selects which examples it is 'ready' for by loss threshold.",
      "In the viz, identical data ordered by curriculum reaches 89.2% at epoch 20 (pacing 0.8, loss 0.32) vs 84.9% (loss 0.54) for random order. The mix bars show the mechanism: epoch 0 is 80% easy / 5% hard; by the pacing horizon the mix reaches the natural 33/34/33 distribution.",
    ],
    dryRun: [
      "Viz accuracy: random = 88 − 38·exp(−e/8); curriculum (pacing 0.8) = 90 − 38·exp(−e/5.2).",
      "Epoch 5: curriculum 75.5% vs random 67.7%. Epoch 10: 84.4% vs 77.1%. Epoch 20: 89.2% vs 84.9%. Epoch 30: 89.9% vs 87.1%.",
      "Loss at epoch 20: curriculum 0.32 vs random 0.54 — same data, same model, only order differs.",
      "Pacing: full data introduced by epoch ≈ pacing×25 (20 epochs at pacing 0.8). Easy share decays 80% → 33%, hard share grows 5% → 33% over that window.",
      "Anti-curriculum control: hard-first ordering usually performs worst of all — evidence that ordering, not just subsetting, drives the gain.",
    ],
    math: [
      "Difficulty score d(x) per example; at step t train on {x : d(x) ≤ λ(t)} or sample ∝ pacing weights",
      "Pacing functions: linear λ(t) ∝ t, exponential, or competence c(t) = min(1, √(t(1−c₀²)/T + c₀²)) (Hacohen & Weinshall)",
      "Self-paced: min over w,v Σ vᵢ·Lᵢ(w) + regularizer(v); vᵢ ∈ [0,1] selected by loss threshold",
      "Related: focal loss (hard-example emphasis late), boosting (hard-example focus), data ordering in LLM pretraining",
    ],
    code: `# Curriculum by difficulty score with linear pacing (PyTorch sketch)
import torch
from torch.utils.data import Dataset, Sampler

class CurriculumSampler(Sampler):
    def __init__(self, difficulty, total_epochs, start_frac=0.2):
        self.order = torch.argsort(difficulty)          # easy -> hard
        self.total_epochs, self.start_frac = total_epochs, start_frac
        self.epoch = 0
    def __iter__(self):
        frac = min(1.0, self.start_frac + (1 - self.start_frac) * self.epoch / self.total_epochs)
        n = int(len(self.order) * frac)                 # easiest n examples this epoch
        idx = self.order[:n]
        return iter(idx[torch.randperm(n)].tolist())    # shuffle within the allowed pool
    def __len__(self):
        return len(self.order)`,
    example: "LLM pretraining data curricula (general web → high-quality books/code → instruction data), speech recognition training short utterances before long ones, and RL environment curricula (easy levels first) all use this idea. In noisy-label regimes, easy-first ordering doubles as noise robustness: mislabeled examples look 'hard' and arrive late, after structure is learned.",
    mistakes: [
      "Pacing too fast (curriculum ≈ random, no benefit) or too slow (hard examples seen too few times; model underfits the tail). Pace is a hyperparameter to validate.",
      "Difficulty = loss under the current model, naively: mislabeled/outlier examples have highest loss and get treated as 'hard but valuable' — use a reference model or robust difficulty measure.",
      "Forgetting to shuffle within the allowed pool: sorted batches create correlated gradients and catastrophic drift between phases.",
      "Assuming curriculum always helps: with clean data, large models, and long training, gains shrink; it shines with noise, small data, or hard optimization landscapes.",
    ],
    interview: [
      { q: "Why does easy-first ordering help optimization?", a: "Early gradients from easy examples are coherent and establish coarse features, guiding the model to a good basin; hard examples then refine boundaries instead of dominating early training with conflicting signals." },
      { q: "Curriculum vs self-paced learning?", a: "Curriculum: difficulty/pacing defined externally in advance. Self-paced: the model selects examples by its own current loss (learn what you're ready for), jointly optimizing weights and example weights." },
    ],
    quiz: { q: "In curriculum learning, the pacing function controls…", options: ["Learning rate decay", "How quickly harder examples are introduced", "Batch size", "Weight decay"], answer: 1, why: "Pacing schedules the difficulty threshold over training: too fast ≈ random order, too slow starves hard examples." },
  },
  "ai-dataset-distillation-data-pruning": {
    id: "ai-dataset-distillation-data-pruning",
    aliases: [],
    tagline: "Most training data is redundant — prune to the informative coreset, or distill a tiny synthetic set that teaches almost as well.",
    intuition: [
      "Data pruning keeps a subset of real examples and discards the rest. The key is which: forgetting scores (Toneva et al.) count how often an example flips from correct to incorrect during training — never-forgotten examples are too easy/redundant, always-misclassified ones are often mislabeled; the informative middle is worth keeping. EL2N scores, GraNd, and memorization scores are cheaper one-shot proxies computed early in training.",
      "Dataset distillation goes further: synthesize a tiny set of artificial examples (pixels optimized directly) such that training on them reproduces full-data performance. Methods match gradients (DC), feature distributions (DM), or training trajectories (MTT) between synthetic and real data. Synthetic examples pack far more signal per image — a few images per class can rival thousands of real ones — but distillation itself is computationally expensive and synthetic data can encode privacy/robustness surprises.",
      "In the viz (50,000 examples, 92.0% full accuracy): pruning to 10% (5,000) retains 88.6%; distilling to 10% retains 91.9%. At 1% (500): pruning 81.4%, distillation 86.5%. At 50% pruning is nearly free (92.0%) — half the dataset was redundant.",
    ],
    dryRun: [
      "Viz curves: pruned acc = 92 − 12·exp(−f/0.08); distilled acc = 92 − 9·exp(−f/0.02), f = keep fraction.",
      "f = 0.5: pruned 92.0% (25,000 examples). f = 0.25: 91.5%. f = 0.1: 88.6%. f = 0.01: 81.4%.",
      "Distilled f = 0.05 (2,500 synthetic): 91.3% — beats pruning at 10% with half the examples. f = 0.01: 86.5%.",
      "Forgetting score example: an example correct at epoch 3, wrong at 5, correct at 7 has 2 forgetting events — borderline/informative. Zero events + always correct = prunable; never learned = suspect label.",
      "Coreset caution: pruning hardest-only can hurt (distribution shift, no easy anchors); state-of-the-art scores keep a difficulty-balanced subset, especially at extreme pruning rates.",
    ],
    math: [
      "Forgetting score: # transitions correct→incorrect across training epochs",
      "EL2N: ‖p(x; θ_t) − onehot(y)‖₂ early in training (epoch ~10) — high = hard/informative",
      "Distillation (gradient matching): min over synthetic S of Σ_t ‖∇θL(θ_t; S) − ∇θL(θ_t; real)‖²",
      "Images-per-class (IPC) measures distilled set size; accuracy vs IPC is the headline curve",
    ],
    code: `# Forgetting-score data pruning (sketch)
import numpy as np

# correct_history[e, i] = was example i classified correctly at epoch e?
correct = np.load("correct_history.npy")              # (epochs, n_examples) bool
forgetting = ((correct[:-1] == 1) & (correct[1:] == 0)).sum(axis=0)
never_learned = correct.sum(axis=0) == 0              # suspect labels: drop or inspect
keep_frac = 0.1
order = np.argsort(-forgetting)                       # most-forgotten = most informative
keep = order[: int(keep_frac * len(forgetting))]
keep = keep[~never_learned[keep]]                     # exclude never-learned noise
print(f"keeping {len(keep)} of {len(forgetting)} examples")`,
    example: "Training-cost reduction for large vision/language corpora: pruning 30–50% of web-scale data with EL2N-style scores often preserves accuracy while halving compute. Distilled datasets are used for continual learning replay buffers, neural architecture search proxies, and privacy-conscious data sharing (share synthetic, not raw).",
    mistakes: [
      "Pruning by difficulty alone at extreme rates: keeping only hardest examples shifts the distribution and can collapse accuracy — balance difficulty or use scores designed for high pruning.",
      "Scoring examples with the final model: forgetting/EL2N need training dynamics or early checkpoints; final loss mostly reflects memorization.",
      "Assuming distilled data is private by construction: synthetic examples optimized on real data can leak membership/attributes; audit before sharing.",
      "Ignoring distillation cost: creating the synthetic set can cost more than training on full data once — it pays off when reused many times (NAS, continual learning).",
    ],
    interview: [
      { q: "Which examples does forgetting-score pruning remove first?", a: "Never-forgotten, always-correct examples (redundant/easy) — and never-learned ones are flagged as likely mislabeled. Informative borderline examples (forgotten sometimes) are kept." },
      { q: "Pruning vs distillation — core difference?", a: "Pruning selects real examples (auditable, cheap scoring, limited compression). Distillation optimizes synthetic examples to match training signal (far higher compression per example, expensive to create, less interpretable)." },
    ],
    quiz: { q: "An example never forgotten and always correct is a good candidate to…", options: ["Keep at all costs", "Prune — it's redundant/easy", "Duplicate", "Relabel"], answer: 1, why: "It contributes little gradient signal after early training. Borderline examples with forgetting events carry the information." },
  },
  "ai-self-distillation-born-again-networks": {
    id: "ai-self-distillation-born-again-networks",
    aliases: [],
    tagline: "Train a network, then retrain an identical twin on its softened outputs — the student beats the teacher, generation after generation.",
    intuition: [
      "Knowledge distillation usually compresses a big teacher into a small student. Self-distillation (Furlanello et al., 'Born-Again Networks', 2018) removes the size difference: the student has the same architecture as the teacher and learns from the teacher's softened probability outputs (dark knowledge — e.g. 'this cat is 70% cat, 25% dog, 5% fox') plus the true labels. Surprisingly, the student generalizes better than the teacher, and iterating generations keeps improving with diminishing returns.",
      "Why it works: soft targets are a regularizer and an information channel. Hard labels say only 'cat'; soft targets encode class similarity structure and example difficulty, smoothing the loss landscape and reducing overconfidence/memorization of label noise. Each generation's targets are slightly better calibrated, so the next student starts from a better teaching signal — a bootstrapping loop bounded by data information.",
      "In the viz: gen 0 (hard labels) 88.0%, gen 1 89.7%, gen 2 90.9%, gen 3 91.8%, gen 5 92.8%, converging toward ~94% as teacher–student KL shrinks (0.85 → 0.16 nats). Gains shrink geometrically — each generation adds about 72% of the previous gain.",
    ],
    dryRun: [
      "Viz model: acc(g) = 94 − 6·0.72^g. g=0: 88.00%; g=1: 89.68% (+1.68); g=2: 90.89% (+1.21); g=3: 91.76% (+0.87); g=5: 92.84%.",
      "Soft target example at temperature T=2: teacher logits [4, 2, 0] → softmax(z/T) ≈ [0.67, 0.24, 0.09] vs hard label [1, 0, 0]. Student loss mixes KL to soft target + CE to label.",
      "Teacher–student KL in viz: 0.85·0.72^g nats — as generations converge, targets stop changing and gains vanish. That convergence is the stopping signal.",
      "Ensemble bonus: born-again generations also ensemble well with each other (diverse errors), sometimes beating the last generation alone.",
      "Cost accounting: each generation is a full training run. Self-distillation trades compute for accuracy at fixed model size — compare against just training longer / bigger.",
    ],
    math: [
      "Student loss: L = α·CE(y, p_student) + (1−α)·T²·KL(p_teacher^T ‖ p_student^T), p^T = softmax(z/T)",
      "Temperature T > 1 softens targets, exposing dark knowledge (class-similarity structure)",
      "Generation loop: θ_{g+1} = train(targets from θ_g); gains decay ~geometrically",
      "Relatives: label smoothing (fixed soft targets), born-again ensembles, self-training/pseudo-labeling (unlabeled data)",
    ],
    code: `# Self-distillation: same-size student learns from teacher's soft targets
import torch, torch.nn.functional as F

teacher.eval()
for x, y in train_loader:
    with torch.no_grad():
        soft = F.softmax(teacher(x) / T, dim=-1)        # dark knowledge, T~2-4
    logits = student(x)                                  # identical architecture
    loss = alpha * F.cross_entropy(logits, y) + \\
           (1 - alpha) * T * T * F.kl_div(F.log_softmax(logits / T, -1), soft, reduction="batchmean")
    loss.backward(); optimizer.step(); optimizer.zero_grad()
# next generation: student becomes the teacher, repeat`,
    example: "Born-again training is a cheap accuracy lever when architecture/latency is fixed (mobile models, deployed checkpoints): retrain the same network on its own soft outputs for +1–2 points. The same bootstrapping idea appears in LLM self-improvement loops (rejection-sampling fine-tuning, self-rewarding models) with verifiers or preference signals as the teacher.",
    mistakes: [
      "Distilling at T = 1 with hard argmax pseudo-labels: that throws away dark knowledge; temperature-softened distributions are the point.",
      "Dropping the true-label CE term entirely: pure self-distillation can drift/amplify teacher errors; the α mix anchors to ground truth.",
      "Expecting unbounded gains: generations converge (KL → 0); budget 2–3 generations and compare against longer training of one model.",
      "Reusing the teacher's exact training data order/augmentation seed: diversity between generations helps; fresh randomness per generation is part of the effect.",
    ],
    interview: [
      { q: "How can a same-size student beat its teacher?", a: "Soft targets regularize and transmit class-similarity/difficulty information hard labels lack, smoothing optimization and reducing label-noise memorization. The student isn't copying the function — it's training with a better loss." },
      { q: "Self-distillation vs label smoothing?", a: "Label smoothing uses fixed uniform soft targets; self-distillation uses data-dependent teacher distributions encoding which classes are confusable for each example — strictly more information." },
    ],
    quiz: { q: "In born-again networks, the student architecture is…", options: ["Much smaller than the teacher", "Identical to the teacher", "An ensemble", "A linear model"], answer: 1, why: "Same size — gains come from soft-target training signal, not compression. That's what makes the result surprising." },
  },
  "ai-test-time-training-ttt": {
    id: "ai-test-time-training-ttt",
    aliases: [],
    tagline: "Adapt the model on the test inputs themselves — no labels needed — using a self-supervised auxiliary task.",
    intuition: [
      "Models degrade under distribution shift (new hospital scanner, foggy weather, different dialect). Test-Time Training (Sun et al., 2020) adapts at inference: the network is trained jointly on the main task and a self-supervised auxiliary task (e.g. predicting image rotation) sharing a feature extractor. At test time, on each shifted batch, you take gradient steps on the auxiliary loss only — no labels — which pulls features back into alignment, improving main-task accuracy.",
      "Variants relax the joint-training requirement: TENT minimizes prediction entropy on test batches (updating only BatchNorm affine parameters); pseudo-labeling/self-training uses confident predictions as targets. All share the principle: the test distribution itself is a training signal, if you have a label-free objective that correlates with the main task.",
      "In the viz, shift severity 0.8 drops accuracy 92.0% → 65.2%. TTT recovers to 77.2% in 10 steps and 82.4% in 20, saturating near 86% — substantial but not full recovery, and it costs inference-time compute per batch.",
    ],
    dryRun: [
      "Viz model: shifted acc = 92 − 35·shift^1.2; recovery ceiling 92 − 4·shift; acc(steps) = base + (ceiling−base)(1−exp(−steps/12))·0.9.",
      "Shift 0.8: base = 92 − 35·0.765 ≈ 65.2%; ceiling 88.8%. Steps 10: 65.2 + 23.6·0.565·0.9 ≈ 77.2%. Steps 20: ≈ 82.4%. Steps 50: ≈ 86.1%.",
      "Shift 0.4: base 80.3%, 20 steps → 87.7%. Shift 1.0: base 57.0%, 20 steps → 79.6% — bigger shift, bigger absolute recovery, lower final accuracy.",
      "Entropy-minimization (TENT) intuition: shifted inputs produce uncertain predictions; pushing entropy down on test batches adapts normalization statistics toward confident, source-like features.",
      "Failure mode: if the auxiliary task doesn't correlate with the main task under shift, adaptation can hurt — validate the auxiliary objective on simulated shifts first.",
    ],
    math: [
      "Joint training: min_θ L_main(θ) + λ·L_aux(θ) with shared encoder; test time: θ ← θ − η∇L_aux(θ; x_test)",
      "TENT: L = entropy of predictions on test batch, update only BN affine (γ, β) parameters",
      "Recovery curve saturates: acc(steps) ≈ base + Δ(1 − exp(−steps/τ))",
      "Risks: catastrophic drift on small/correlated batches, error accumulation in streaming settings — reset or EMA-anchor parameters",
    ],
    code: `# Test-time adaptation by entropy minimization (TENT-style sketch)
import torch, torch.nn.functional as F

model.train()  # enable BN updates; only affine params get gradients
params = [p for n, p in model.named_parameters() if "bn" in n and p.ndim == 1]
opt = torch.optim.SGD(params, lr=1e-3)
for x_test in test_stream:                       # unlabeled, shifted inputs
    logits = model(x_test)
    probs = F.softmax(logits, dim=-1)
    entropy = -(probs * probs.log()).sum(1).mean()
    opt.zero_grad(); entropy.backward(); opt.step()   # adapt, then predict
    predictions = model(x_test).argmax(1)`,
    example: "Medical imaging across hospitals, autonomous driving in new weather/cities, and speech recognition for new speakers/accents — anywhere the deployment distribution drifts from training and labels are unavailable at test time. LLM analogue: test-time adaptation via self-consistency, retrieval, or brief fine-tuning on the prompt distribution.",
    mistakes: [
      "Adapting on tiny or single-class test batches: entropy minimization collapses to predicting one class confidently. Require reasonable batch size/diversity or use per-sample methods carefully.",
      "Updating all parameters with a weak auxiliary signal: drift destroys the main task. Restrict to BN affine / adapter parameters and small LR.",
      "Never resetting in streaming deployment: accumulated adaptation to yesterday's shift hurts today's distribution — anchor with EMA or periodic reset to source weights.",
      "Assuming auxiliary-task improvement guarantees main-task improvement: verify correlation under simulated shift before deploying.",
    ],
    interview: [
      { q: "How can a model adapt at test time without labels?", a: "Optimize a label-free objective on test inputs — self-supervised auxiliary task (rotation prediction) or prediction entropy — that shares features with the main task, pulling representations back toward source-like structure." },
      { q: "TTT vs domain adaptation?", a: "Domain adaptation uses unlabeled target data offline before deployment. TTT adapts online at inference, per batch/stream, handling shifts you couldn't collect in advance — at inference compute cost and drift risk." },
    ],
    quiz: { q: "In TENT-style test-time adaptation, the loss minimized on test data is…", options: ["Cross-entropy with true labels", "Prediction entropy (no labels)", "Weight decay", "Reconstruction of labels"], answer: 1, why: "No test labels exist. Entropy minimization sharpens predictions and adapts BN parameters to the shifted distribution." },
  },
  "ai-model-soups-wise-ft": {
    id: "ai-model-soups-wise-ft",
    aliases: [],
    tagline: "Average the weights of fine-tuned models — or interpolate back toward zero-shot — and robustness comes back for free.",
    intuition: [
      "Model soups (Wortsman et al., 2022): fine-tune the same pretrained model with different hyperparameters/seeds, then average the resulting weights (not predictions). The soup often beats every ingredient on both in-distribution and out-of-distribution accuracy, at zero extra inference cost — weight averaging finds a flatter, more central point in the basin the fine-tunes share. Greedy soup adds ingredients one at a time, keeping only those that improve validation accuracy.",
      "WiSE-FT is the two-ingredient special case: interpolate between zero-shot (pretrained) and fine-tuned weights, θ(α) = (1−α)θ₀ + αθ_FT. Fine-tuning maximizes in-distribution accuracy but damages the pretrained model's robustness; α ≈ 0.5 recovers much of the OOD robustness while keeping most ID gains. Both work because fine-tunes from a shared initialization stay in one linearly-connected basin — averaging doesn't cross loss barriers.",
      "In the viz: α = 0 (zero-shot) ID 70.0% / OOD 80.0%; α = 1 (fine-tuned) ID 90.0% / OOD 60.0%; α = 0.5 gives ID 80.5% / OOD 75.0% and the best average, 77.8% vs 75.0% at either endpoint.",
    ],
    dryRun: [
      "Viz curves: ID(α) = 70 + 22α − 2α²; OOD(α) = 80 − 20α². α=0.25: ID 75.4%, OOD 78.8%, avg 77.1%. α=0.5: 80.5/75.0, avg 77.8%. α=0.75: 85.4/68.8, avg 77.1%.",
      "Weight arithmetic: θ_soup = (θ₁ + θ₂ + θ₃)/3 element-wise. No retraining, no extra inference cost — one model out.",
      "Why averaging works here but not for independently trained nets: shared pretrained init ⇒ fine-tunes in same basin, linear path between them has low loss. Different random inits ⇒ different basins, averaging destroys both (use prediction ensembling instead).",
      "Greedy soup procedure: sort ingredients by validation acc, add one at a time, keep if soup's validation acc improves. Typically 5–10 ingredients suffice; gains saturate.",
      "Soup vs ensemble: ensemble averages predictions (M× inference, usually slightly better); soup averages weights (1× inference). Soup ≈ distilled ensemble for free when ingredients share init.",
    ],
    math: [
      "Soup: θ_soup = (1/M) Σᵢ θᵢ (fine-tunes from shared θ₀); WiSE-FT: θ(α) = (1−α)θ₀ + αθ_FT",
      "Linear mode connectivity: L((1−α)θ₁ + αθ₂) stays low for α ∈ [0,1] when θ₁, θ₂ share initialization",
      "Weight averaging ≈ flat-minimum seeking (related: SWA averages checkpoints along one trajectory)",
      "Task arithmetic generalizes: θ₀ + Σ λᵢ(θᵢ − θ₀) adds/subtracts capabilities as vectors",
    ],
    code: `# Model soup / WiSE-FT weight averaging (PyTorch sketch)
import torch

def soup(state_dicts):
    avg = {k: sum(sd[k].float() for sd in state_dicts) / len(state_dicts)
           for k in state_dicts[0]}
    return avg

def wise_ft(theta_zero_shot, theta_finetuned, alpha=0.5):
    return {k: (1 - alpha) * theta_zero_shot[k].float() + alpha * theta_finetuned[k].float()
            for k in theta_zero_shot}

model.load_state_dict(soup([torch.load(f"ft_seed{s}.pt") for s in range(5)]))
# evaluate: soup usually >= best ingredient on ID and OOD, same inference cost`,
    example: "CLIP fine-tuning is the canonical WiSE-FT case: interpolating toward zero-shot CLIP recovers robustness on distribution-shifted ImageNet variants while keeping most fine-tuning gains. Production teams soup checkpoints from hyperparameter sweeps they'd otherwise discard — turning sunk training cost into a better single model.",
    mistakes: [
      "Averaging models fine-tuned from different pretrained initializations: different basins, loss barrier between them, soup collapses. Shared init is the precondition.",
      "Souping in a bad ingredient blindly: use greedy soup with validation selection; one diverged fine-tune can poison the average.",
      "Expecting soup to beat a prediction ensemble always: ensembles are usually a bit stronger; soup's win is zero extra inference cost.",
      "Choosing α = 0.5 dogmatically in WiSE-FT: optimal α depends on shift severity — validate on a shifted proxy set if robustness matters.",
    ],
    interview: [
      { q: "Why does weight averaging work for fine-tunes but not independent models?", a: "Shared pretrained initialization keeps fine-tunes in one linearly-connected basin — the straight path between them has low loss, so the midpoint is a good model. Independent inits land in different basins separated by loss barriers." },
      { q: "Model soup vs prediction ensemble?", a: "Soup averages weights → one model, 1× inference, needs shared init. Ensemble averages predictions → M× inference, works for any models, usually slightly more accurate." },
    ],
    quiz: { q: "WiSE-FT with α = 0.5 means the deployed weights are…", options: ["Fine-tuned weights only", "Halfway between zero-shot and fine-tuned weights", "An ensemble of two models", "Zero-shot weights only"], answer: 1, why: "θ(0.5) = 0.5θ₀ + 0.5θ_FT — one interpolated model balancing ID accuracy and OOD robustness." },
  },
};
