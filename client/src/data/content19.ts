// Batch 19 interactive topics (5 ML training dynamics + 5 AI attention variants).
import type { ConceptContent } from "./content";

export const CONTENT19: Record<string, ConceptContent> = {
  "ml-momentum-nesterov-accelerated-gradient": {
    id: "ml-momentum-nesterov-accelerated-gradient",
    aliases: [],
    tagline: "A heavy ball rolling downhill: momentum accumulates velocity along consistent directions and cancels oscillation across a ravine.",
    intuition: [
      "Plain gradient descent on an ill-conditioned loss (a long narrow ravine) is trapped: the learning rate is capped by the steep cross-valley curvature, so progress along the valley floor crawls. Momentum keeps a velocity vector v ← βv − η∇L, θ ← θ + v. Gradient components that agree step after step accumulate (effective step × 1/(1−β) along consistent directions), while oscillating components cancel.",
      "Nesterov Accelerated Gradient (NAG) adds lookahead: evaluate the gradient not at θ but at θ + βv, where momentum is about to carry you. If that point is already climbing the far wall, the gradient brakes early. It is the difference between steering by where you are and steering by where you will be — less overshoot, faster convergence, and optimal worst-case rates for convex optimization (Nesterov, 1983).",
      "In the viz, all three use η = 0.04 on ½(x² + 18y²) from (−4, 1). SGD needs 63 steps to reach loss < 0.05; momentum β = 0.9 needs 40, swinging across the valley; Nesterov needs 9, gliding almost straight down the floor.",
    ],
    dryRun: [
      "Loss ½(x² + 18y²), start (−4, 1), η = 0.04, β = 0.9. Start loss = ½(16 + 18) = 17.",
      "SGD step 1: gradient (−4, 18) → (−3.84, 0.28). The y-component nearly vanishes, then x shrinks by only 4% per step: 63 steps to loss < 0.05.",
      "Momentum step 1 identical, but velocity persists: by step 3 it is at (−3.13, −0.92) — overshot across the valley — and keeps oscillating while accelerating along x: 40 steps.",
      "Nesterov evaluates gradient at θ + βv: step 3 lands (−3.15, −0.13), already braking the y-swing. 9 steps to loss < 0.05, loss at step 80 ≈ 6×10⁻⁵.",
      "Slide β → 0: momentum and Nesterov collapse onto SGD. β → 0.95: momentum's oscillation grows and convergence slows again — β trades acceleration against overshoot.",
    ],
    math: [
      "Momentum: v ← βv − η∇L(θ);  θ ← θ + v",
      "Nesterov: v ← βv − η∇L(θ + βv);  θ ← θ + v  (gradient at lookahead)",
      "Effective LR along consistent gradient ≈ η/(1−β) — β=0.9 is a 10× amplifier",
      "PyTorch form: buf ← β·buf + ∇L; θ ← θ − η(buf + β∇L) for nesterov=True",
    ],
    code: `import torch

# Classic heavy-ball / Nesterov SGD
opt = torch.optim.SGD(model.parameters(), lr=0.05,
                      momentum=0.9, nesterov=True)
for x, y in loader:
    opt.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    opt.step()`,
    example: "Image classification training (ResNet-style) still uses SGD + momentum 0.9 + cosine schedule as the gold standard: momentum's velocity smooths noisy mini-batch gradients and powers through ravines that stall plain SGD, often generalizing slightly better than Adam on vision benchmarks.",
    mistakes: [
      "Raising β without lowering η: effective step η/(1−β) explodes — β 0.9→0.99 is a 10× LR increase along consistent directions.",
      "Expecting momentum to fix a too-large LR: it amplifies overshoot across steep directions; stability still needs η below the curvature limit.",
      "Confusing momentum β with Adam's β1: related (EMA of gradients) but Adam also divides by √v̂ per-coordinate; momentum is a single global velocity.",
      "Applying weight decay inside the momentum buffer unintentionally (coupled L2): decay gets amplified by 1/(1−β) too — one reason AdamW decouples it.",
    ],
    interview: [
      { q: "Why does momentum help in ravines specifically?", a: "Cross-valley gradients alternate sign and cancel in the velocity EMA, while along-valley gradients agree and accumulate ×1/(1−β). It effectively raises LR along low-curvature directions without violating stability across steep ones." },
      { q: "Momentum vs Nesterov in one line?", a: "Momentum: gradient at current point, then move with accumulated velocity. Nesterov: gradient at the lookahead point θ+βv, so it brakes before overshooting — better convergence guarantees." },
    ],
    quiz: { q: "With β = 0.9, momentum's effective learning rate along a perfectly consistent gradient direction is about…", options: ["η (unchanged)", "η/0.9", "10η", "0.1η"], answer: 2, why: "Velocity sums a geometric series: η(1 + β + β² + …) = η/(1−β) = 10η for β=0.9." },
  },
  "ml-learning-rate-schedules-warmup-cosine-decay": {
    id: "ml-learning-rate-schedules-warmup-cosine-decay",
    aliases: [],
    tagline: "Start gentle, peak, then anneal to zero: warmup protects early training, cosine decay settles the model into the minimum.",
    intuition: [
      "A constant learning rate faces a dilemma: large steps make fast progress but bounce around the minimum forever (the noise floor in the viz), small steps settle precisely but crawl. A schedule resolves it over time — explore early with a high LR, exploit late with a low one.",
      "Warmup ramps LR from ~0 to peak over the first steps. Early training is fragile: weights are random, gradients large and unrepresentative, and Adam's second-moment estimate v̂ is based on a handful of samples (hence bias correction). A full-size first step can throw the model into a bad region it never recovers from — especially with large batches, where peak LR scales up. Linear warmup over 1–5% of steps is standard for transformers.",
      "Cosine decay then anneals LR smoothly to ~0 following a half-cosine: η(t) = η_min + ½(η_peak − η_min)(1 + cos(π·progress)). It spends more time at high LR than linear decay early and lands gently, typically beating step decay's abrupt drops. In the viz's noisy quadratic, warmup+cosine's final loss is far below constant LR's noise floor.",
    ],
    dryRun: [
      "Noisy quadratic, gradient 2w + N(0, 1.2), peak LR 0.3, 200 steps, warmup 20.",
      "Warmup: LR at step 0 = 0.015, step 9 = 0.15, step 19 = 0.30 (linear ramp).",
      "Cosine: LR at step 100 = 0.180, step 150 = 0.062, step 199 = 0.010 — smooth anneal to the floor.",
      "Final-20-step average loss: constant 0.178 (noise floor), step decay (×0.3 every 70) 0.006, warmup+cosine 0.0022 — 80× below constant.",
      "Warmup 80: peak reached so late that high-LR progress is wasted — cosine final loss worsens to 0.0136. Warmup 0 reaches 0.0013 here (this toy has no fragile early statistics; real nets do). Warmup is insurance, not a virtue in itself.",
    ],
    math: [
      "Warmup: η(t) = η_peak · (t+1)/T_warm for t < T_warm",
      "Cosine: η(t) = η_min + ½(η_peak − η_min)(1 + cos(π (t−T_warm)/(T−T_warm)))",
      "Step decay: η(t) = η_peak · γ^⌊t/step⌋, γ ≈ 0.1–0.5",
      "Constant-LR noise floor ∝ η·σ²: halving final LR roughly halves the bounce radius",
    ],
    code: `from torch.optim.lr_scheduler import LambdaLR
import math

def lr_lambda(step, warmup=500, total=10000):
    if step < warmup:
        return step / warmup                      # linear warmup
    p = (step - warmup) / (total - warmup)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p))  # cosine to 5%

sched = LambdaLR(opt, lr_lambda)  # step every optimizer step, not epoch`,
    example: "LLM pretraining (GPT/Llama recipes): linear warmup over ~2,000 steps to peak LR (e.g. 3e-4), cosine decay to 10% of peak over the run. Skipping warmup at that scale reliably produces loss spikes in the first hundred steps; the cosine tail is where much of the final loss reduction happens.",
    mistakes: [
      "Scheduling per epoch when the recipe means per step (or vice versa): warmup of '500' becomes 500 epochs of near-zero LR.",
      "Cosine decay to exactly 0 too early, then continuing to train: the tail steps do nothing; plan total steps = schedule length.",
      "Restarting a cosine schedule mid-run without warmup: LR jumps back to peak on a settled model and blows it up (unless warm restarts are intended).",
      "Tuning peak LR without the schedule: the same peak behaves completely differently under constant vs cosine — tune them together.",
    ],
    interview: [
      { q: "Why warmup, if small LR is 'safe'?", a: "Early gradients and Adam's v̂ estimate are unreliable, and large-batch peak LR is large; a full-size step can diverge or land in a sharp basin. Warmup lets statistics stabilize while LR ramps — cheap insurance for 1–5% of steps." },
      { q: "Cosine vs step decay?", a: "Cosine anneals continuously, spending more time at useful LRs and landing smoothly; step decay wastes steps just before each drop and shocks the optimizer at drops. Cosine usually wins slightly and has fewer knobs (just total steps + floor)." },
    ],
    quiz: { q: "Warmup 1000 steps, peak LR 3e-4. At step 250 (linear warmup) LR is…", options: ["3e-4", "7.5e-5", "1.5e-4", "3e-5"], answer: 1, why: "Linear ramp: 250/1000 × 3e-4 = 7.5e-5." },
  },
  "ml-gradient-clipping-exploding-gradients": {
    id: "ml-gradient-clipping-exploding-gradients",
    aliases: [],
    tagline: "Cap the gradient's magnitude, keep its direction: one rescale that turns training-killing spikes into ordinary steps.",
    intuition: [
      "Backpropagation through many layers/time-steps multiplies Jacobians. If their typical singular values exceed 1, gradient norms grow exponentially — exploding gradients. In RNNs a single bad batch can produce a norm 100× the median; one SGD step then throws weights so far that loss becomes NaN and training is over. The viz shows exactly this: norms near 1, spikes at steps 13–14 and 28.",
      "Global-norm clipping (Pascanu et al., 2013) computes ‖g‖ over ALL parameters together; if it exceeds threshold c, scale g ← g·(c/‖g‖). Direction is preserved exactly (cosine = 1), magnitude is capped at c. The step still moves the right way, just a sane distance. This is different from per-element value clipping, which distorts direction coordinate-wise.",
      "Clipping is a seatbelt, not a cure: it does not fix the architecture causing explosions (that is initialization, normalization, residual connections, LSTM gates), and if you clip every step your LR/threshold is wrong. But as a seatbelt it is nearly free, which is why LLM training universally clips at c = 1.0.",
    ],
    dryRun: [
      "40 steps, gradient norms mostly ~0.4–2.4 (median 1.00), spikes at steps 13, 14, 28 reaching 10.5, 55.0, 35.3 — up to 55× the median.",
      "η = 0.1 unclipped: the worst step moves parameters by 0.1 × 55.0 = 5.50 — 55× a normal ~0.1 step.",
      "Clip c = 1.0: 50% of steps rescaled (norms straddle 1); max update becomes exactly 0.10, direction unchanged. c = 5 clips only the 3 spikes (7.5%).",
      "Clip c = 0.25: 100% of steps clipped — effective LR shrinks and learning slows; the threshold, not the data, sets step size.",
      "Clip c = 10: spikes pass mostly untouched. The useful range is near the typical norm's upper tail, not its median or its max.",
    ],
    math: [
      "Global norm: ‖g‖ = √(Σ_layers ‖g_layer‖²) over all parameters jointly",
      "Clip: if ‖g‖ > c: g ← g · c/‖g‖  (direction preserved, ‖g‖ becomes c)",
      "Explosion mechanism: ‖∂L/∂h_0‖ ≈ Π_t ‖J_t‖ — exponential in depth/time when ‖J‖ > 1",
      "Typical c: 1.0 (LLMs, RNNs); monitor clip fraction — healthy is occasional, not constant",
    ],
    code: `for x, y in loader:
    opt.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    # global-norm clipping BEFORE the optimizer step
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step()`,
    example: "Training an LSTM language model or fine-tuning a transformer: without clipping, one anomalous batch spikes the norm 50× and the run diverges at step 8,000. With clip_grad_norm_(1.0) the same batch becomes a normal-sized step in the right direction and training survives — the single cheapest stability trick in deep learning.",
    mistakes: [
      "Per-element value clipping (clamp each gradient to [−c, c]) thinking it is the same: it rotates the gradient direction; global-norm preserves it.",
      "Clipping after opt.step() or after zero_grad: order is backward → clip → step.",
      "c far below typical norms: every step clipped means you are really running normalized gradient descent with step ηc — slow and LR tuning stops meaning anything.",
      "Treating clipping as a fix for divergence from too-high LR: if loss explodes every step, lower LR; clipping only tames occasional spikes.",
    ],
    interview: [
      { q: "Why global-norm clipping instead of clipping each gradient element?", a: "Global rescaling preserves the gradient direction exactly — the update is the same descent direction with capped length. Element-wise clipping distorts direction, effectively changing the objective's geometry." },
      { q: "Exploding vs vanishing gradients: same cause?", a: "Yes — products of Jacobians through depth/time. Singular values >1 explode, <1 vanish. Clipping fixes explosions; vanishing needs residual connections, normalization, gating (LSTM), or better initialization." },
    ],
    quiz: { q: "Gradient norm ‖g‖ = 25, clip c = 1.0. The clipped gradient is…", options: ["g with each element capped at 1", "g × (1/25), norm exactly 1, same direction", "Zero", "g × 25"], answer: 1, why: "Global-norm clipping scales the whole vector by c/‖g‖ = 1/25. Direction preserved, norm = c." },
  },
  "ml-dropout-regularization": {
    id: "ml-dropout-regularization",
    aliases: [],
    tagline: "Randomly silence neurons during training so no neuron can rely on any other — an ensemble of 2^n sub-networks in one model.",
    intuition: [
      "Co-adaptation is overfitting's mechanism inside a network: neurons form brittle conspiracies where each only works if its partners are present. Dropout (Srivastava et al., 2014) breaks conspiracies by randomly zeroing each hidden unit with probability p on every training step. A unit cannot rely on any specific partner, so features must become individually useful and redundant — like ridge regression's spreading of weight, but structural.",
      "Each mask defines a thinned sub-network; training samples from 2^n of them with shared weights. At test time, using the full network with appropriately scaled weights approximates the ensemble average of all sub-networks (geometric mean). Inverted dropout moves the scaling into training: survivors multiply by 1/(1−p), so E[train output] = test output exactly and test time needs no change — the viz verifies this Monte Carlo identity at every p.",
      "Dropout's noise is also why it interacts with everything: it slows convergence (train longer), wants larger networks, and its variance grows with p (mask-to-mask σ in the viz). Modern transformers use p ≈ 0.1; classic MLPs p = 0.5 hidden, 0.2 input. With batch/layer norm and huge data, dropout's role shrinks but rarely vanishes.",
    ],
    dryRun: [
      "24 hidden activations, test output sum Σh = 16.52. p = 0.5: each mask keeps ~12 units (first mask: 9 active, train sum 18.57), survivors scale ×2.",
      "Over 400 masks E[train Σ] = 16.46 ≈ test Σ 16.52 — inverted scaling is exact in expectation (Monte Carlo error only).",
      "Mask-to-mask σ grows with p: 1.53 at p = 0.1, 4.52 at p = 0.5, 8.09 at p = 0.75 — that variance is the regularization noise, and the optimization cost.",
      "p = 0: train = test, no regularization. p = 0.9: ~2–3 units survive scaled ×10 — signal drowned in mask noise, underfitting.",
      "Test mode toggle: mask removed, scale 1 — the full network approximating the sub-network ensemble average.",
    ],
    math: [
      "Train (inverted): h̃ = (m ⊙ h)/(1−p), m_i ~ Bernoulli(1−p) resampled each step",
      "E[h̃] = h exactly → test time uses h unscaled",
      "Var(h̃_i) = h_i² · p/(1−p) — noise variance explodes as p → 1",
      "Ensemble view: 2^n thinned networks, shared weights; test net ≈ their average",
    ],
    code: `import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 512), nn.ReLU(), nn.Dropout(p=0.5),
    nn.Linear(512, 10),
)
model.train()   # dropout ACTIVE: random masks each forward
# ... training loop ...
model.eval()    # dropout OFF: full network, no rescaling needed
pred = model(x)`,
    example: "A tabular MLP overfitting 5,000 rows: train accuracy 99%, validation 78%. Adding dropout p=0.3–0.5 between hidden layers (plus weight decay) typically closes much of the gap — validation rises while train accuracy falls to a healthier level, because memorization conspiracies cannot form.",
    mistakes: [
      "Forgetting model.eval() at inference: dropout stays on, predictions become random and worse — a classic silent bug. Check determinism of repeated predictions.",
      "Dropout on the output layer or p = 0.5 on inputs: inputs carry irreplaceable information; input p ≈ 0.1–0.2 max, outputs never.",
      "Expecting dropout + tiny data + small net to help: it is a regularizer that needs capacity and training time to spare; it slows convergence by design.",
      "Stacking dropout with batch norm carelessly: train/test variance shift (dropout changes activation variance BN measured) can hurt — order and rates need care.",
    ],
    interview: [
      { q: "Why inverted dropout instead of scaling at test time?", a: "Mathematically equivalent expectation, but inverted keeps test-time code identical to a plain network and makes train activations match test scale throughout — fewer deployment bugs." },
      { q: "Dropout as ensemble: explain.", a: "Each mask is a thinned sub-network sharing weights; training optimizes the average loss over exponentially many of them. The full test network with scaled weights approximates their ensemble prediction." },
    ],
    quiz: { q: "Inverted dropout p = 0.25: a surviving unit's activation is multiplied by…", options: ["0.75", "1.0", "1.33", "4.0"], answer: 2, why: "Scale = 1/(1−p) = 1/0.75 ≈ 1.33, preserving expected output." },
  },
  "ml-weight-initialization-xavier-he": {
    id: "ml-weight-initialization-xavier-he",
    aliases: [],
    tagline: "Choose initial weight variance so signal variance survives every layer: Xavier for tanh, He for ReLU.",
    intuition: [
      "A deep network at initialization is a variance multiplier chain: each layer scales activation variance by roughly fan_in · Var(W) (for zero-mean independent weights/inputs). If that factor is 0.5, twenty layers shrink signal by 2²⁰ ≈ a million — vanishing. If 2, it explodes by a million. Depth turns small init errors into exponentials, which is why pre-2010 deep nets would not train.",
      "Xavier/Glorot initialization sets Var(W) = 1/fan_in (or 2/(fan_in+fan_out)), making the multiplier ≈ 1 for tanh/sigmoid in their linear regime. But ReLU zeroes half its inputs, halving variance each layer — Xavier + ReLU still vanishes (σ ≈ 0.001 by layer 20 in the viz). He/Kaiming initialization doubles it: Var(W) = 2/fan_in, exactly compensating ReLU's halving.",
      "The viz runs a real forward pass (192 samples, width 128): σ = 0.01 dies by layer ~5, σ = 0.3 saturates tanh/explodes, Xavier keeps tanh alive (σ₂₀ = 0.16), He keeps ReLU healthiest (σ₂₀ = 0.58). Same logic governs gradients backward — healthy forward variance and healthy backward variance are the same condition by symmetry.",
    ],
    dryRun: [
      "Width 128, input σ = 1. Per-layer variance multiplier = 128 · Var(W) (×½ after ReLU).",
      "σ_W = 0.01: multiplier 128 × 0.0001 = 0.0128 — σ shrinks ~9× per layer; signal effectively zero by layer 5.",
      "Xavier Var = 1/128: tanh σ = 0.62 at layer 1, 0.16 at layer 20 (tanh saturation shrinks it, but signal survives). With ReLU multiplier ½ → σ₂₀ = 0.00057.",
      "He Var = 2/128: ReLU multiplier = 128 × (2/128) × ½ = 1 → σ = 0.82 at layer 1, 0.58 at layer 20 (finite-width drift), 50% units dead/active as expected.",
      "σ_W = 0.3: multiplier 128 × 0.09 = 11.5 — tanh saturates (σ caps ≈ 0.86, gradients die), ReLU σ explodes to 2.3×10⁷ by layer 20.",
    ],
    math: [
      "Var(out) ≈ fan_in · Var(W) · Var(in)  (independent zero-mean W, in)",
      "Xavier/Glorot: Var(W) = 2/(fan_in + fan_out)  [tanh/sigmoid]",
      "He/Kaiming: Var(W) = 2/fan_in  [ReLU — extra ×2 for the zeroed half]",
      "Uniform versions: W ~ U(−a, a), a = √(6/(fan_in+fan_out)) Xavier, √(6/fan_in) He",
    ],
    code: `import torch.nn as nn

# Match init to activation
nn.init.xavier_uniform_(layer.weight)          # tanh / sigmoid
nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")  # ReLU
nn.init.zeros_(layer.bias)

# PyTorch Linear default is already Kaiming-uniform based;
# explicit init matters most for custom/deep architectures.`,
    example: "Training a 30-layer MLP from scratch: with default σ=0.01-style init the loss never moves (activations and gradients vanish before reaching early layers). Switching to He init + ReLU makes the same architecture train immediately — initialization, not optimizer tuning, was the blocker.",
    mistakes: [
      "Xavier with ReLU (or He with tanh): the ×2 mismatch compounds exponentially — σ off by 2^(layers/2). Match scheme to activation.",
      "All-zero or identical initialization: every neuron computes the same function and receives the same gradient — symmetry never breaks. Randomness is the point.",
      "Thinking normalization makes init irrelevant: BatchNorm/LayerNorm rescue scale, but residual branches, attention logits, and output layers still depend on init variance.",
      "Huge init 'to break symmetry strongly': saturates tanh/sigmoid (gradient ≈ 0) or explodes ReLU activations and loss on step one.",
    ],
    interview: [
      { q: "Derive He initialization in two steps.", a: "Var(out) = fan_in·Var(W)·Var(in) for linear; ReLU halves variance (zeroes negative half). Setting fan_in·Var(W)·½ = 1 gives Var(W) = 2/fan_in." },
      { q: "Why did deep networks fail to train before ~2010?", a: "Sigmoid/tanh saturation plus naive init made activation/gradient variance shrink or explode exponentially with depth. Xavier/He init, ReLU, residual connections, and normalization each attacked that variance chain." },
    ],
    quiz: { q: "fan_in = 512, ReLU network. He initialization std is…", options: ["1/512", "√(2/512) ≈ 0.0625", "√(1/512) ≈ 0.044", "0.5"], answer: 1, why: "Var(W) = 2/fan_in = 2/512, so std = √(2/512) = 0.0625." },
  },
  "ai-sliding-window-attention": {
    id: "ai-sliding-window-attention",
    aliases: [],
    tagline: "Attend locally, stack layers, and information still travels far — O(N·w) instead of O(N²).",
    intuition: [
      "Full self-attention's N² cost is mostly waste: in language, most tokens mainly need their neighbours. Sliding window attention restricts each token to w tokens around it (causally, the previous w), cutting pairs from N² to N·w and KV cache to a rolling buffer of w entries per layer.",
      "The receptive field argument saves global context: layer 1 mixes w tokens, layer 2 mixes tokens that each already contain w tokens of context, so after L layers information spans 1 + L(w−1) tokens — exactly like stacked CNN kernels. In the viz, w = 8 and 4 layers already reach 29 of 32 tokens while computing only ~26% of pairs.",
      "Mistral-7B uses w = 4096 sliding window in every layer with a rolling KV cache, giving effective context far beyond 4096 through depth. The weakness is exact long-range retrieval (copying a token from 50k positions ago): production models interleave periodic full/global attention layers (e.g. Gemma, Llama-4 hybrids) to cover both regimes.",
    ],
    dryRun: [
      "N = 32 tokens, w = 8 (radius 4): pairs computed = 268 of 1024 full pairs (26%).",
      "Receptive field: 1 layer → 8 tokens, 4 layers → 1 + 4×7 = 29 tokens, 5 layers → full 32.",
      "w = 4: pairs drop to ~154 (15%) but full coverage needs ⌈31/3⌉ = 11 layers.",
      "w = 32: mask becomes full attention — pairs 1024, receptive field 32 in one layer, O(N²) cost returns.",
      "At production scale N = 128k, w = 4096: pairs ≈ N·w = 512M vs N² = 16B — 32× less attention compute, KV cache capped at 4096/layer.",
    ],
    math: [
      "Allowed pairs: |i − j| ≤ w/2 (bidirectional) or i − w < j ≤ i (causal)",
      "Complexity O(N·w·d) time, O(w·d) KV cache per layer (rolling buffer)",
      "Receptive field after L layers: 1 + L(w − 1), capped at N",
      "Full coverage needs L ≥ (N−1)/(w−1) layers",
    ],
    code: `# Sliding-window mask (causal), e.g. Mistral w=4096
# allowed[i, j] = (j <= i) and (i - j < window)
mask = torch.tril(torch.ones(N, N), diagonal=0) * \\
       torch.triu(torch.ones(N, N), diagonal=-(window - 1))
scores = scores.masked_fill(mask == 0, float("-inf"))
# In practice: FlashAttention window_size=(window-1, 0), no mask materialized`,
    example: "Mistral-7B: sliding window 4096 in all 32 layers. KV cache per layer never exceeds 4096 tokens regardless of sequence length, and the theoretical receptive field is 1 + 32×4095 ≈ 131k tokens — long-context behaviour at local-attention cost.",
    mistakes: [
      "Confusing window with context limit: context can exceed w; only direct attention is local, information propagates through layers.",
      "Expecting exact needle retrieval beyond the receptive field: if L(w−1) < distance, the token literally cannot influence the output — hybrids add global layers for this.",
      "Materializing the N×N mask in code: that reintroduces O(N²) memory; use kernel-level window support (FlashAttention window_size).",
      "Forgetting position handling when the KV cache rolls: RoPE positions must keep absolute indices even as old K/V entries are evicted.",
    ],
    interview: [
      { q: "How does sliding window attention retain long-range context?", a: "Stacked layers compound receptive fields: 1 + L(w−1) tokens after L layers, like CNNs. Mistral w=4096 × 32 layers ≈ 131k theoretical field, with O(N·w) cost and capped KV cache." },
      { q: "Sliding window vs full attention: when does window fail?", a: "Exact long-distance retrieval/copying beyond the receptive field, and tasks needing direct token-to-token links. Hybrid models interleave full-attention layers to cover it." },
    ],
    quiz: { q: "w = 512, 16 layers. Theoretical receptive field is about…", options: ["512 tokens", "1024 tokens", "1 + 16×511 ≈ 8177 tokens", "Unlimited"], answer: 2, why: "Field grows by (w−1) per layer: 1 + L(w−1) = 1 + 16×511 = 8177." },
  },
  "ai-linear-attention-kernel-feature-maps": {
    id: "ai-linear-attention-kernel-feature-maps",
    aliases: [],
    tagline: "Replace softmax with a kernel feature map and reassociate the multiplication — the N×N matrix never exists.",
    intuition: [
      "Softmax attention is quadratic because exp(q·k) couples every query-key pair: you must form (or tile) the N×N score matrix. Linear attention (Katharopoulos et al., 2020) replaces the softmax kernel with a feature map φ: sim(q,k) = φ(q)·φ(k), with φ(x) = ELU(x) + 1 keeping values positive. Then associativity does the magic: (φ(Q)φ(K)ᵀ)V = φ(Q)(φ(K)ᵀV). Compute the d×d summary S = φ(K)ᵀV once — O(Nd²) — and every query reads it in O(d²).",
      "Decoding becomes recurrent: maintain state S and normalizer z = Σφ(k); each new token updates S += φ(k)vᵀ and reads φ(q)ᵀS — fixed memory, O(d²) per token, no growing KV cache. This is the conceptual bridge from transformers to state-space models (Mamba) and modern linear-attention hybrids (e.g. gated delta networks).",
      "The cost is fidelity: φ(q)·φ(k) is a low-rank-ish, smoother similarity than softmax. The viz computes both on the same Q/K/V: at moderate Q/K scale cosine similarity is 0.979, but sharpen the softmax (larger scale) and cosine falls to 0.65 — linear attention struggles with sharp, exact retrieval, which is why state-of-the-art hybrids keep a few full-attention layers.",
    ],
    dryRun: [
      "N = 2048, d = 64: full attention ops N²d ≈ 268M; linear Nd² ≈ 8.4M — 32× fewer (= N/d).",
      "N = 8192: full ≈ 4.3B vs linear ≈ 33.6M — 128× fewer. Saving grows linearly with N.",
      "Quality check (N = 32, d = 16, same Q/K/V): Q/K scale 0.5 → cosine vs softmax = 0.979, output MSE 0.0018.",
      "Scale 1.2 (sharp softmax): cosine drops to 0.651, MSE 0.123 — the kernel approximation cannot reproduce near-one-hot attention rows. Scale 0.2: cosine 0.999.",
      "Causal decoding state: S is d×d = 4096 numbers at d = 64, constant whether context is 1k or 1M tokens.",
    ],
    math: [
      "Linear attention: out_i = φ(q_i)ᵀ(Σ_j φ(k_j)v_jᵀ) / φ(q_i)ᵀ(Σ_j φ(k_j)), φ = ELU+1",
      "Reassociation: (φ(Q)φ(K)ᵀ)V = φ(Q)(φ(K)ᵀV) — O(Nd²) instead of O(N²d)",
      "Recurrent form: S_t = S_{t−1} + φ(k_t)v_tᵀ; out_t = φ(q_t)ᵀS_t / φ(q_t)ᵀz_t",
      "Memory: O(d²) state vs O(Nd) KV cache; crossover when N > d",
    ],
    code: `# Linear attention (non-causal sketch), phi = ELU + 1
phi = lambda x: F.elu(x) + 1
Qp, Kp = phi(Q), phi(K)              # (N, d)
S = Kp.T @ V                          # (d, d) summary — no N x N matrix
z = Kp.sum(dim=0)                     # (d,) normalizer
out = (Qp @ S) / (Qp @ z).unsqueeze(-1).clamp(min=1e-6)`,
    example: "Long-context / streaming models (RWKV, Mamba-style hybrids, gated linear attention in Qwen3-Next-style architectures): fixed-size recurrent state gives O(1) memory per token and fast decoding at 100k+ context, while a minority of full-attention layers preserve exact retrieval.",
    mistakes: [
      "Claiming linear attention is 'exact softmax, faster': it is a kernel approximation; quality gaps appear on sharp retrieval / copying tasks.",
      "Forgetting the normalizer denominator φ(q)ᵀΣφ(k): without it outputs scale with sequence length and training destabilizes.",
      "Using φ that can go negative (raw identity/ReLU without care): negative similarities break the probability interpretation and can make denominators vanish — ELU+1 or exp features keep positivity.",
      "Expecting wins at short N: when N < d, O(Nd²) exceeds O(N²d); linear attention pays off at long context.",
    ],
    interview: [
      { q: "Where does the O(N) come from, exactly?", a: "Associativity after replacing softmax with φ(q)·φ(k): compute φ(K)ᵀV (d×d) first in O(Nd²), then φ(Q) reads it. The N×N similarity matrix is never formed." },
      { q: "Linear attention vs sliding window: different trade-offs?", a: "Window: exact softmax but only local pairs, KV cache capped at w. Linear: all positions summarized in a fixed d×d state, O(1) decode memory, but approximate/sharp-retrieval-limited. Hybrids combine both with full layers." },
    ],
    quiz: { q: "N = 4096, d = 64. Linear vs full attention ops ratio is about…", options: ["Equal", "64× fewer for linear (N/d)", "4096× fewer", "Linear is slower"], answer: 1, why: "Full N²d vs linear Nd²: ratio N/d = 4096/64 = 64." },
  },
  "ai-sparse-attention-longformer": {
    id: "ai-sparse-attention-longformer",
    aliases: [],
    tagline: "Local windows for detail, global tokens as hubs: Longformer's recipe for document-length transformers.",
    intuition: [
      "Longformer (Beltagy et al., 2020) combines two sparse patterns. Sliding-window local attention handles nearby context — where most linguistic structure lives — at O(N·w). A small set of global tokens (the [CLS] token for classification, question tokens for QA) attend to all positions and are attended by all positions, creating hub nodes: any two tokens exchange information in at most two hops via a global token.",
      "The mask in the viz makes the structure visible: a diagonal band (local) plus full rows/columns at the globals. At N = 24, w = 5, g = 2 that is 196 of 576 pairs (34%); at document scale N = 4096, w = 512, density falls to ~13% and cost is O(N·w + N·g), linear in N for fixed w, g.",
      "Task design chooses globals: classification puts global attention on [CLS] so its representation aggregates the document; QA puts it on question tokens so they can search the whole passage. Dilated windows (skipping positions, dilation growing per layer) optionally widen local fields. Longformer made 4k–16k token BERT-style encoding practical and its pattern survives in modern sparse/hybrid designs.",
    ],
    dryRun: [
      "N = 24, w = 5, g = 2: pairs = 196 of 576 (34% density). Local band alone (g = 0) would be ~110 pairs.",
      "Each global token adds roughly 2N pairs (its row + column) minus overlap with the band.",
      "Any-token communication: token 20 → global token 0 (1 hop, column) → token 3 (2nd hop, row). Without globals, distance 17 needs ⌈17/2⌉ = 9 layers of w = 5.",
      "w = 9, g = 2: pairs rise to 270 (47%) — wider local detail costs quadratically more band area per token.",
      "Scale check: N = 4096, w = 512, g = 1: pairs ≈ N·w + 2N ≈ 2.1M vs full 16.8M (12.5%).",
    ],
    math: [
      "Allowed(i,j): |i−j| ≤ w/2  OR  i ∈ G  OR  j ∈ G  (G = global token set)",
      "Complexity O(N·w + N·|G|) — linear in N for fixed w, |G|",
      "Graph diameter ≤ 2 hops between any tokens when |G| ≥ 1",
      "Dilated variant: local offsets {−r·d, …, 0, …, r·d} widen field without more pairs",
    ],
    code: `# Longformer-style attention mask construction
allowed = local_window_mask(N, w)          # diagonal band
allowed[global_idx, :] = True              # global rows attend everywhere
allowed[:, global_idx] = True              # everyone attends to globals
scores = scores.masked_fill(~allowed, float("-inf"))
# Production kernels (TVM/Longformer CUDA) skip masked blocks entirely`,
    example: "Document QA / legal contract classification at 8k tokens: question tokens get global attention to search the full document, [CLS] aggregates for classification, and local windows model clause-level structure — full BERT attention at that length would need 64M pairs per head per layer.",
    mistakes: [
      "Making too many tokens global: each costs O(N) pairs; g = N/10 quietly returns you to quadratic cost.",
      "Globals chosen by position habit ([CLS]) when the task needs content hubs (question/instruction tokens) — global placement is a task-design decision.",
      "Implementing sparsity with a dense mask and expecting speed: masked dense attention still computes N²; real gains need sparse kernels/block-sparse execution.",
      "Assuming 2-hop communication equals full attention quality: hub bottleneck compresses through g token vectors — a real information bottleneck for fine-grained cross-document matching.",
    ],
    interview: [
      { q: "Longformer vs sliding-window-only attention?", a: "Longformer adds global hub tokens (full row+column) to the local band, giving ≤2-hop global communication and task-specific aggregation points, at O(N·w + N·g) cost." },
      { q: "Why doesn't a dense mask with −inf give Longformer's speedup?", a: "Dense kernels still multiply the full N×N matrix; sparsity must be exploited by the kernel (block-sparse / custom CUDA) to skip masked regions." },
    ],
    quiz: { q: "N = 8192, w = 512, g = 2. Longformer pairs are roughly…", options: ["67M (full)", "≈ N·w + 2gN ≈ 4.2M", "8192", "512"], answer: 1, why: "Local band N·w ≈ 4.19M plus global rows/columns 2gN ≈ 33k: ~4.2M vs 67M full — 16× fewer." },
  },
  "ai-ring-attention": {
    id: "ai-ring-attention",
    aliases: [],
    tagline: "Shard the sequence across GPUs and rotate KV blocks around a ring — exact full attention at million-token scale.",
    intuition: [
      "Context length is ultimately a memory problem: one device cannot hold KV for a million tokens, and gathering all KV onto each device (all-gather) reintroduces the bottleneck. Ring attention (Liu et al., 2023) shards the sequence: each of D devices owns N/D tokens' Q, K, V. Q stays fixed; KV blocks rotate around a ring of devices, one step at a time. At each step a device computes attention of its Q block against the visiting KV block (a FlashAttention tile) and forwards that KV block to its neighbour.",
      "After D−1 rotations every device has seen every KV block, and online-softmax merging of partial results makes the outcome exactly equal to full attention — no approximation, unlike linear/sparse methods. The systems trick is overlap: while computing on the current KV block, the next block transfers over the network, so communication hides behind compute when per-block compute time exceeds transfer time.",
      "In the viz with 4 devices: step 0 coverage 25% (own block), step 1: 50%, step 2: 75%, step 3: 100% exact. Doubling devices doubles reachable context at fixed per-device memory — the technique behind Gemini's and Llama's long-context training, often combined with FlashAttention tiles inside each step.",
    ],
    dryRun: [
      "D = 4 devices, sequence N sharded into 4 blocks of N/4. Each device: fixed Q block, rotating KV block.",
      "Step 0: attend own KV block — coverage 1/4 = 25%. Simultaneously send KV block to next device, receive neighbour's.",
      "Step 1: coverage 2/4 = 50%. Step 2: 75%. Step 3 (after 3 rotations): 4/4 = 100% — exact full attention via online softmax merge.",
      "D = 8: 7 rotations, coverage grows 12.5% per step; per-device KV memory is N/8 — context scales ×8 at fixed memory.",
      "Overlap condition: compute per block ∝ (N/D)²·d vs transfer ∝ (N/D)·d — compute/transfer ratio grows with N/D, so longer sequences hide communication better.",
    ],
    math: [
      "Per device: Q block (N/D)×d fixed; KV blocks (N/D)×d rotate D−1 steps",
      "Partial results merged with online softmax (running max m, sum ℓ, accumulator)",
      "Memory per device O(N·d/D); total compute still O(N²d) spread over D devices",
      "Communication per step O(N·d/D) per device, overlapped with O((N/D)²d) compute",
    ],
    code: `# Ring attention step (pseudocode, per device)
out, m, l = zeros, -inf, zeros          # online softmax state
kv = my_kv_block
for step in range(num_devices):
    kv_next = send_recv(kv, next_device)  # async: start transfer
    out, m, l = flash_attn_tile(Q, kv, out, m, l)  # compute while transferring
    kv = kv_next
# out == exact full attention over the whole sequence`,
    example: "Training/evaluating 1M-token context models: no single GPU holds the KV, but 8–64 devices in a ring each hold a shard and rotate blocks, achieving exact attention with near-linear scaling — used in Gemini 1.5 and open long-context training stacks (ring-flash-attention).",
    mistakes: [
      "Calling ring attention an approximation: with online-softmax merging it is mathematically exact full attention; the approximation family is sparse/linear attention.",
      "Gathering all KV to every device instead (all-gather): memory per device returns to O(N·d), defeating sequence parallelism.",
      "Ignoring the overlap condition: for short sequences per-block compute is too small to hide transfer, and ring overhead dominates — it is a long-context technique.",
      "Confusing with tensor parallelism: TP shards heads/weights within a layer (all-reduce per layer); ring shards the sequence dimension (KV rotation per attention).",
    ],
    interview: [
      { q: "Ring attention vs sliding window for long context?", a: "Window restricts which pairs compute (approximate global context, capped KV). Ring computes all pairs exactly by sharding sequence across devices and rotating KV blocks — memory scales with device count, compute stays O(N²) total." },
      { q: "How is exactness preserved across partial KV blocks?", a: "Online softmax: each tile updates running max, denominator, and weighted accumulator with rescaling — algebraically identical to one softmax over all keys (FlashAttention's trick, distributed)." },
    ],
    quiz: { q: "Ring attention with 8 devices needs how many KV rotations for exact attention?", options: ["8", "7", "64", "1"], answer: 1, why: "Each device starts with its own block (step 0) and needs the other 7: D−1 = 7 rotations." },
  },
  "ai-cross-attention": {
    id: "ai-cross-attention",
    aliases: [],
    tagline: "Decoder asks, encoder answers: queries from the target sequence, keys and values from the source.",
    intuition: [
      "Self-attention lets a sequence look at itself. Cross-attention connects two sequences: the decoder's current state produces the query Q, while the encoder's output representation of the source provides keys K and values V. Attention weights softmax(QKᵀ/√d) then mix source values into the decoder — a soft, learned alignment between target position and source positions.",
      "Two structural differences from decoder self-attention: no causal mask over the source (the whole input is available at every decoder step — translation, summarization, speech recognition all read the full input before writing), and the attention matrix is rectangular when lengths differ (7 French tokens × 6 English in the viz). In the original Transformer, each decoder layer has masked self-attention first (target history), then cross-attention (source), then FFN.",
      "The alignment heatmap is real softmax over alignment logits: content words align sharply ('chat'→'cat' 89%, 'tapis'→'mat' 89%), function words spread ('était' entropy 1.19 nats). Nobody supervises this alignment — it emerges from translation loss alone, replacing the explicit alignment models of statistical MT. Decoder-only LLMs skip cross-attention by concatenating source into the prompt and using causal self-attention; encoder-decoder models (T5, Whisper, BART) keep it for structured input→output tasks.",
    ],
    dryRun: [
      "Source (encoder): 'The cat sat on the mat' (6 tokens → K, V). Target (decoder): 'Le chat était assis sur le tapis' (7 tokens → Q).",
      "Decoder position 2 'chat': Q·K scores peak at 'cat'; softmax gives 89% to 'cat', ~4% each to 'The'/'mat'.",
      "Position 3 'était' (auxiliary, no direct English counterpart): attention spreads — 'sat' 58%, 'cat'/'assis'-context 17% each, entropy 1.19 nats vs 0.52 for 'chat'.",
      "Position 7 'tapis': 89% on 'mat'. The diagonal-ish band is learned word alignment, unsupervised.",
      "Output at each position = Σ_j α_j v_j: a weighted blend of encoder value vectors, fed to the decoder FFN and next-token head.",
    ],
    math: [
      "Cross-attention: softmax(Q_dec K_encᵀ/√d_k) V_enc",
      "Q ∈ R^(T_tgt×d) from decoder; K, V ∈ R^(T_src×d) from encoder; weights T_tgt×T_src",
      "No causal mask on source; decoder self-attention below it remains causal",
      "Encoder K/V computed once per input and reused at every decoder step (cacheable)",
    ],
    code: `# Cross-attention (PyTorch MultiheadAttention: query != key/value)
attn = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
# decoder state queries the encoder output
out, weights = attn(query=decoder_state,      # (batch, T_tgt, 512)
                    key=encoder_output,       # (batch, T_src, 512)
                    value=encoder_output)
# weights: (batch, T_tgt, T_src) alignment matrix`,
    example: "Whisper speech recognition: the encoder turns audio frames into representations; the text decoder cross-attends to them at every generated token, aligning words to the audio moments they came from. T5 translation/summarization uses the same pattern text→text.",
    mistakes: [
      "Applying a causal mask to cross-attention: the source is fully observed; masking it destroys alignment to later source tokens (a real bug pattern when reusing decoder code).",
      "Swapping Q and K/V sources: Q must come from the sequence being generated (decoder), K/V from the conditioning input (encoder) — reversed, shapes may still run when lengths match but semantics break.",
      "Recomputing encoder K/V every decoder step: they are fixed for the input; cache them (cross-attention KV cache) for efficient decoding.",
      "Expecting alignment weights to be faithful explanations: they often look like alignment but are not guaranteed causal explanations of the prediction.",
    ],
    interview: [
      { q: "Self-attention vs cross-attention in a decoder layer?", a: "Masked self-attention: Q/K/V all from decoder, causal mask, models target history. Cross-attention: Q from decoder, K/V from encoder, no mask, conditions generation on the source. Original Transformer decoder stacks both per layer." },
      { q: "Why do decoder-only LLMs not need cross-attention?", a: "The source is placed in the prompt prefix; causal self-attention lets generated tokens attend back to it. Simpler and unified, at the cost of recomputing/attending over the source as part of one sequence — encoder-decoder keeps source encoding separate and cacheable." },
    ],
    quiz: { q: "In cross-attention, queries come from ___ and keys/values from ___.", options: ["Encoder; decoder", "Decoder; encoder", "Both from decoder", "Both from encoder"], answer: 1, why: "The generating sequence (decoder) asks; the conditioning sequence (encoder) provides keys to match and values to mix." },
  },
};
