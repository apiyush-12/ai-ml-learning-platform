// Batch 24 interactive topics (5 ML reinforcement learning, 5 AI agents).
import type { ConceptContent } from "./content";

export const CONTENT24: Record<string, ConceptContent> = {
  "ml-reinforce-policy-gradient": {
    id: "ml-reinforce-policy-gradient",
    aliases: [],
    tagline: "Make actions that led to high return more likely — gradient ascent on expected return, via the log-derivative trick.",
    intuition: [
      "Value-based RL (Q-learning) learns action values and acts greedily. Policy-gradient RL parameterizes the policy πθ(a|s) directly — usually a softmax over preferences, or a neural net — and climbs the gradient of expected return J(θ) = E[G]. The obstacle: the expectation is over trajectories sampled from the policy itself, so you cannot differentiate through the sampling. The log-derivative trick fixes it: ∇J = E[G · ∇log πθ(a|s)]. You never differentiate the environment; you weight each taken action's log-probability gradient by the return that followed.",
      "REINFORCE (Williams, 1992) is the Monte-Carlo version: run a full episode, compute return Gₜ from each step, update θ ← θ + α(Gₜ − b)∇log π(aₜ|sₜ). Actions followed by above-baseline returns get more likely; below-baseline, less. The baseline b (typically a running average return or a learned value V(s)) can be subtracted for free — E[b·∇log π] = 0, so it does not bias the gradient — but it slashes variance, which is REINFORCE's chronic disease: a single lucky episode can shove the policy hard in a mediocre direction.",
      "In the viz, a 3-arm bandit (means 0.2/0.6/1.0) is the simplest possible policy-gradient problem. At α=0.10 both baseline settings find arm 3 (π≈0.97–0.98 after 600 episodes); the difference is estimator variance at the uniform start: 0.524 without a baseline vs 0.280 with b=0.6 (Monte-Carlo, 4,000 common samples) — 47% less noise for the same expected gradient. That variance is why every modern policy-gradient method (A2C, PPO, GRPO) is mostly a variance-reduction machine built on this estimator.",
    ],
    dryRun: [
      "Uniform policy π = (1/3, 1/3, 1/3), preferences θ = (0,0,0). Sample arm 3, observe return G = 1.4 (mean 1.0 + noise).",
      "∇log π(arm 3) for softmax = e₃ − π = (−1/3, −1/3, +2/3). Baseline b = 0.6, so coefficient G − b = 0.8.",
      "Update α=0.1: Δθ = 0.1 × 0.8 × (−1/3, −1/3, 2/3) = (−0.027, −0.027, +0.053). New θ = (−0.027, −0.027, 0.053), π(arm 3) rises 0.333 → 0.351.",
      "Without baseline the coefficient is the full 1.4: Δθ = (−0.047, −0.047, +0.093) — same direction, 75% bigger step, driven partly by luck. Averaged over samples both point the same way; per-sample, no-baseline is noisier.",
      "Viz check (600 seeded episodes, α=0.10): baseline on → π = (0.008, 0.017, 0.974), avg reward last 100 = 0.975. Baseline off → π = (0.006, 0.009, 0.984). Gradient variance at start: 0.280 vs 0.524.",
    ],
    math: [
      "J(θ) = E_{τ~πθ}[G];  ∇J = E[G · ∇log πθ(a|s)]  (log-derivative / REINFORCE trick)",
      "Update: θ ← θ + α (Gₜ − b) ∇log πθ(aₜ|sₜ);  b = baseline, E[b∇log π] = 0 ⇒ unbiased",
      "Softmax policy: ∇log π(a) = eₐ − π  (one-hot of taken action minus policy vector)",
      "Var reduction: optimal b ≈ E[G·‖∇log π‖²]/E[‖∇log π‖²]; running-mean or V(s) baselines approximate it",
    ],
    code: `import numpy as np

means = np.array([0.2, 0.6, 1.0])
theta = np.zeros(3); baseline = 0.0; alpha = 0.1
rng = np.random.default_rng(42)

for ep in range(600):
    pi = np.exp(theta - theta.max()); pi /= pi.sum()   # softmax policy
    a = rng.choice(3, p=pi)
    G = means[a] + rng.normal(0, 0.6)                  # sampled return
    grad_log_pi = -pi.copy(); grad_log_pi[a] += 1      # e_a - pi
    theta += alpha * (G - baseline) * grad_log_pi      # REINFORCE update
    baseline += (G - baseline) / (ep + 1)              # running-mean baseline
print(pi)  # concentrates on arm 3 (mean 1.0)`,
    example: "Policy gradients shine where value methods struggle: continuous actions (robot joint torques, where argmax over actions is impossible) and stochastic optimal policies (rock-paper-scissors, poker bluffing). LLM alignment is policy gradient at scale — PPO/GRPO fine-tune a language model's token policy with return = reward-model score, baseline = value estimate or group mean.",
    mistakes: [
      "No baseline (or baseline = 0 when returns are all positive): every sampled action gets reinforced, including bad ones that merely got lucky — variance explodes and learning crawls.",
      "Using the full-episode return for every step without return-to-go: actions get credit/blame for rewards that happened before them. Use Gₜ = Σ_{k≥t} γ^{k−t}r_k.",
      "Learning rate too high: the policy collapses to near-deterministic on an early lucky action and stops exploring — entropy regularization or smaller α keeps π from saturating.",
      "Treating REINFORCE as sample-efficient: it is on-policy and Monte-Carlo, so each episode is used once then discarded. That cost is what actor-critic bootstrapping and PPO's clipped reuse attack.",
    ],
    interview: [
      { q: "Why doesn't subtracting a baseline bias the policy gradient?", a: "E[b·∇log π(a|s)] = b·Σₐ π(a)∇log π(a) = b·∇Σₐπ(a) = b·∇1 = 0, for any baseline b that doesn't depend on the sampled action. It only changes variance." },
      { q: "REINFORCE vs Q-learning — when prefer policy gradient?", a: "Continuous/high-dimensional action spaces, stochastic optimal policies, or when you need the policy itself (e.g. LLM token distribution). Q-learning is more sample-efficient in small discrete problems but needs an argmax over actions." },
    ],
    quiz: { q: "Return G=1.4, baseline b=0.6, softmax policy uniform, arm 3 taken. The coefficient multiplying ∇log π is…", options: ["1.4", "0.8", "2.0", "0.6"], answer: 1, why: "Coefficient is G − b = 1.4 − 0.6 = 0.8. The baseline centers the update without biasing it." },
  },
  "ml-actor-critic-a2c": {
    id: "ml-actor-critic-a2c",
    aliases: [],
    tagline: "An actor that acts, a critic that grades — advantage A = Q − V replaces raw return and tames policy-gradient variance.",
    intuition: [
      "REINFORCE waits for the episode to end and credits actions with the full Monte-Carlo return: unbiased, but high-variance and slow to propagate credit. Actor-critic splits the job. The critic learns a value function V(s) (how good is this state?) by TD bootstrapping: δ = r + γV(s′) − V(s). The actor updates the policy with the advantage A ≈ δ — how much better this action turned out than the critic expected. Because δ uses one real reward plus a bootstrapped estimate instead of a whole sampled return, updates happen every step with far less variance, at the price of some bias while the critic is wrong.",
      "A2C is the synchronous, deterministic variant of A3C: run N parallel environment copies, collect a short rollout from each, average gradients, update once. Parallelism decorrelates experience (like replay, but on-policy) and stabilizes training. The two losses are trained jointly: actor loss −log π(a|s)·A (advantage treated as a constant), critic loss (r + γV(s′) − V(s))², plus usually an entropy bonus to keep exploring.",
      "In the viz's 4-state chain (goal +1, step −0.01, γ=0.95), watch the two learn together: at 0 episodes π(→)=50% and the advantage of → at s3 is +1.000 — pure undiscovered value. By 200 episodes π(→) is 72–84% across states, V(s0)=0.769, mean |TD error| is down to 0.032, and advantages have shrunk toward zero: the critic predicts what the actor achieves, so surprises — the learning signal — dry up exactly as they should.",
    ],
    dryRun: [
      "Start: V = (0,0,0,0), π(→) = 50% everywhere. Episode reaches s3, actor picks →, reward +1, terminal.",
      "Critic target = 1 + 0 = 1. Advantage A = 1 − V(s3) = 1 − 0 = +1.000. Critic update: V(s3) ← 0 + 0.1×1 = 0.10.",
      "Actor update at s3: θ ← θ + 0.1 × A × (1 − π(→)) = 0 + 0.1×1×0.5 = 0.05, so π(→|s3) rises 50.0% → 51.2%. Small step, every step — that is the actor-critic rhythm.",
      "Later, s2 → s3 with r=−0.01: target = −0.01 + 0.95×V(s3). Once V(s3)≈0.97, target ≈ 0.91; if V(s2)=0.90, A≈+0.01 — the critic already expects the goal, so the actor barely moves.",
      "Viz check: 50 episodes → π(→) = 61–74%, avg return (last 50) 0.541. 200 episodes → π(→) = 72–84%, V = (0.769, 0.842, 0.903, 0.969), avg return 0.753, mean |TD| 0.032. 800 episodes → π(→) up to 93%, avg return 0.796.",
    ],
    math: [
      "TD error / advantage estimate: A(s,a) ≈ δ = r + γV(s′) − V(s)  (one-step bootstrapped A = Q − V)",
      "Critic loss: (r + γV(s′) − V(s))²;  actor loss: −log π(a|s)·A  (A detached)",
      "GAE generalizes δ: A = Σ_{l≥0} (γλ)^l δ_{t+l} — λ trades bias (λ→0) vs variance (λ→1, Monte-Carlo)",
      "A2C: average gradients over N synchronous parallel rollouts, then one update",
    ],
    code: `# A2C update sketch (PyTorch-style pseudocode)
# rollout: states, actions, rewards, dones from N parallel envs
values = critic(states)                      # V(s)
logits = actor(states)                       # pi(a|s)
with torch.no_grad():
    targets = rewards + gamma * (1 - dones) * critic(next_states)
    advantages = targets - values            # A ~ TD error
critic_loss = (targets - values).pow(2).mean()
actor_loss = -(log_prob(actions) * advantages).mean()
entropy = -(pi * log_pi).sum(-1).mean()      # exploration bonus
loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
loss.backward(); optimizer.step()`,
    example: "A2C/PPO-style actor-critic is the default for continuous control (MuJoCo locomotion, robotic manipulation) and for LLM RLHF, where the actor is the language model and the critic estimates expected reward of a partial generation. The critic is also why PPO needs a value head roughly the size of the policy — half the compute grades, half acts.",
    mistakes: [
      "Letting gradients flow from the actor loss into the critic through A: advantage must be treated as a constant (detached), or the critic learns to make A large instead of accurate.",
      "Critic learning much slower than actor: advantages are garbage early and the actor chases noise. Warm up the critic, use a larger critic LR, or normalize advantages per batch.",
      "No entropy bonus: π collapses to deterministic before the critic is accurate, exploration dies, and training stalls at a local optimum.",
      "Confusing A2C with A3C: A3C updates asynchronously from parallel workers (stale gradients); A2C synchronizes — simpler, deterministic, and what most frameworks actually implement.",
    ],
    interview: [
      { q: "Why is advantage better than raw return as the policy-gradient weight?", a: "Return includes state value the action didn't cause; advantage subtracts V(s), leaving only the action's contribution. Same expected gradient, much lower variance, and TD bootstrapping allows per-step updates." },
      { q: "What bias does actor-critic introduce vs REINFORCE?", a: "Bootstrapping through an imperfect critic biases A toward the critic's errors (REINFORCE's Monte-Carlo return is unbiased). GAE's λ interpolates: λ=1 recovers Monte-Carlo, λ=0 is pure TD." },
    ],
    quiz: { q: "V(s)=0.90, r=−0.01, γ=0.95, V(s′)=0.97. The advantage estimate δ is about…", options: ["+0.97", "+0.01", "−0.90", "+0.07"], answer: 1, why: "δ = −0.01 + 0.95×0.97 − 0.90 = −0.01 + 0.9215 − 0.90 ≈ +0.01. The critic already expected this outcome." },
  },
  "ml-dqn-experience-replay": {
    id: "ml-dqn-experience-replay",
    aliases: [],
    tagline: "Q-learning with a neural net needs two stabilizers: a replay buffer that decorrelates data, and a frozen target that stops the goalposts moving.",
    intuition: [
      "Q-learning's update Q(s,a) ← r + γ max_a′ Q(s′,a′) works beautifully with a table. Replace the table with a neural network (needed when states are pixels) and two pathologies appear. First, consecutive transitions are highly correlated — training on a stream of near-identical frames makes SGD chase the current region and forget the rest. Second, the target r + γ max Q(s′) is computed by the same network being updated: every gradient step moves both the prediction and its target, a feedback loop that can oscillate or diverge (the deadly triad: function approximation + bootstrapping + off-policy data).",
      "DQN (Mnih et al., 2013/2015) fixed both. Experience replay stores transitions (s,a,r,s′) in a large buffer and trains on random minibatches: correlation broken, and each transition is reused many times (sample efficiency). A target network — a periodically frozen copy of the Q-network — computes bootstrap targets, so the goalposts hold still between syncs. Add ε-greedy exploration with ε decaying over training, and the same algorithm learned 49 Atari games from pixels.",
      "In the viz, a linear Q-function (shared weights, a stand-in for a small net) learns an 8-state chain from 600 ε-greedy steps. Both tricks on: Q RMSE vs true Q* is 0.019. Replay off (updates only on the last 4 correlated transitions): 0.037. Target off: 0.023 with a moving target. And ε₀=0.05 (barely exploring) wrecks everything: RMSE 0.219, because early states never discover the goal. Note the honest trade-off: the frozen target also slows value propagation — sync too rarely and learning lags.",
    ],
    dryRun: [
      "Transition: s6, action →, r=0, s′=s7 (not terminal). Current Q(s6,→)=0.80. Target network says max_a Q_target(s7,a)=1.00 (the goal step).",
      "TD target y = r + γ·max Q_target(s7) = 0 + 0.95×1.00 = 0.95. TD error = 0.95 − 0.80 = +0.15.",
      "Gradient step on (Q(s6,→) − y)² with α=0.05 moves weights so Q(s6,→) rises toward 0.95 — but shared weights also nudge Q at neighbouring states, which is exactly why correlated sequential updates can thrash.",
      "With replay, this transition sits in a 1,000-slot buffer and is resampled in random minibatches alongside transitions from all over the chain; with a target net, y stays 0.95 until the next sync (every 20 steps in the viz) instead of chasing the online net.",
      "Viz check (600 steps, ε₀=0.30 decaying ×0.995/step to ≈0.015): both on RMSE 0.019, replay off 0.037, target off 0.023, ε₀=0.05 RMSE 0.219. Goals reached ≈67 in all default runs.",
    ],
    math: [
      "DQN loss: E_{(s,a,r,s′)~replay}[(r + γ max_a′ Q_target(s′,a′) − Q(s,a))²]",
      "Replay: uniform random minibatches from buffer of past transitions — decorrelation + reuse",
      "Target network: Q_target ← Q every C steps (hard sync) or Polyak τ-averaging (soft)",
      "ε-greedy: act randomly w.p. ε, ε annealed (viz: 0.30 → ≈0.015 over 600 steps)",
    ],
    code: `import random
from collections import deque
import torch, torch.nn.functional as F

buffer = deque(maxlen=100_000)
# ... act epsilon-greedy, store (s, a, r, s2, done) each step ...
batch = random.sample(buffer, 64)                 # replay: decorrelated
s, a, r, s2, done = zip(*batch)
q = q_net(s).gather(1, a)                         # Q(s, a) online net
with torch.no_grad():
    y = r + gamma * (1 - done) * target_net(s2).max(1).values  # frozen target
loss = F.smooth_l1_loss(q, y)
loss.backward(); optimizer.step()
if step % 1000 == 0:
    target_net.load_state_dict(q_net.state_dict())  # periodic sync`,
    example: "DQN was the 2015 Nature paper that launched deep RL: one architecture, raw pixels in, human-level Atari out. Its descendants (Double DQN for overestimation, Dueling, prioritized replay, Rainbow) still anchor value-based deep RL, and replay+target ideas reappear in offline RL and world-model training.",
    mistakes: [
      "Training on the live stream without replay: correlated updates + shared weights = catastrophic forgetting of states not recently visited.",
      "Bootstrapping from the online network (no target net): prediction chases its own tail; Q values can oscillate or blow up, especially with larger learning rates.",
      "ε too small or decayed too fast: the agent never reaches rewarding regions, replay fills with junk, and Q stays wrong where it matters (viz: ε₀=0.05 → RMSE 0.219).",
      "Max-operator overestimation: max_a′ Q(s′,a′) systematically overestimates because noise is maxed over. Double DQN decouples action selection (online net) from evaluation (target net).",
    ],
    interview: [
      { q: "What two problems do replay and target networks each solve?", a: "Replay breaks temporal correlation in training data and improves sample efficiency through reuse. The target network stabilizes bootstrapping by holding the TD target fixed between syncs, preventing feedback divergence." },
      { q: "Why is DQN off-policy, and why does that matter for replay?", a: "It learns the greedy policy's Q while behaving ε-greedily. Off-policy learning is what allows training on old transitions from a buffer — the data need not come from the current policy." },
    ],
    quiz: { q: "r=0, γ=0.95, max Q_target(s′)=1.00, Q(s,a)=0.80. TD error is…", options: ["+0.20", "+0.15", "−0.15", "+0.95"], answer: 1, why: "Target y = 0.95×1.00 = 0.95; error = y − Q = 0.95 − 0.80 = +0.15." },
  },
  "ml-td-learning-sarsa": {
    id: "ml-td-learning-sarsa",
    aliases: [],
    tagline: "Learn from one step of reality plus a guess of the rest — and whether the guess assumes your next exploratory move changes everything.",
    intuition: [
      "Temporal-difference learning is RL's central idea: update an estimate toward a target built from one real reward plus the current estimate of what follows — bootstrapping. Monte-Carlo waits for the episode's actual return; TD(0) learns after every step: V(s) ← V(s) + α[r + γV(s′) − V(s)], where δ = r + γV(s′) − V(s) is the TD error, the surprise. TD is why RL can learn online, in continuing tasks, without waiting for outcomes.",
      "For control, two TD variants differ in one symbol. SARSA (on-policy): Q(s,a) ← Q(s,a) + α[r + γQ(s′,a′) − Q(s,a)], where a′ is the action actually taken next — including exploratory ones. Q-learning (off-policy): target uses max_a′ Q(s′,a′), the best next action whether or not you take it. SARSA evaluates the policy you are actually following (exploration included); Q-learning evaluates the greedy policy you wish you were following.",
      "Cliff walking makes the consequence vivid. A 4×12 grid, start bottom-left, goal bottom-right, cliff between them (−100 and reset), −1 per step, ε=0.1 exploration. In the viz after 500 episodes: Q-learning's greedy path hugs the cliff edge (13 steps, optimal) but during training it falls 192 times, online avg return −59.4. SARSA's greedy path takes the safe top route (17 steps) because its values price in the 10% chance exploration steps off the edge — falls only 48 times, online avg return −22.3. Which is 'better' depends on whether you are graded during learning or after it.",
    ],
    dryRun: [
      "State s = one row above the cliff, Q(s,→) = −14. Agent moves →, r = −1, lands at s′ (still above cliff).",
      "SARSA: exploration picks a′ = ↓ at s′ (ε=0.1), and Q(s′,↓) = −60 (it has learned ↓ risks the cliff). Target = −1 + (−60) = −61. Update α=0.5: Q(s,→) ← −14 + 0.5(−61 − (−14)) = −37.5. The cliff-edge route gets heavily penalized for exploration risk.",
      "Q-learning: target = −1 + max_a′ Q(s′,a′) = −1 + (−13) = −14. Update: Q(s,→) ← −14 + 0.5(−14 − (−14)) = −14. No penalty — it assumes future actions are greedy, ignoring that ε-exploration will sometimes step ↓.",
      "Repeated over training, SARSA's Q near the cliff stays depressed, so its greedy policy routes along the top; Q-learning's Q reflects the optimal path, so greedy hugs the edge.",
      "Viz check (α=0.5, 500 episodes): SARSA avg return last 100 = −22.3, falls 48, greedy path 17 steps. Q-learning avg return −59.4, falls 192, greedy path 13 steps. At α=0.1 SARSA's path shortens to 15 steps (avg return −23.2).",
    ],
    math: [
      "TD(0): V(s) ← V(s) + α[r + γV(s′) − V(s)];  δ = r + γV(s′) − V(s) is the TD error",
      "SARSA (on-policy): Q(s,a) ← Q(s,a) + α[r + γQ(s′,a′) − Q(s,a)], a′ = action actually taken",
      "Q-learning (off-policy): Q(s,a) ← Q(s,a) + α[r + γ max_a′ Q(s′,a′) − Q(s,a)]",
      "TD(λ)/eligibility traces interpolate between TD(0) and Monte-Carlo",
    ],
    code: `# Cliff walking: SARSA vs Q-learning differ in ONE line
for episode in range(500):
    s, a = start, eps_greedy(Q, start)
    while s != goal:
        s2, r, done = env.step(s, a)
        a2 = eps_greedy(Q, s2)
        target_sarsa = r + gamma * Q[s2, a2]        # on-policy: actual next action
        target_q     = r + gamma * Q[s2].max()      # off-policy: best next action
        Q[s, a] += alpha * (target_sarsa - Q[s, a]) # <- swap line to switch algorithm
        s, a = s2, a2`,
    example: "The on/off-policy distinction decides real deployments: a robot learning near people or a trading agent learning with real money is graded during learning, so SARSA-style risk-aware values (or safe RL) matter; a simulator-trained game agent is graded after, so Q-learning's optimal-policy focus wins. DQN is Q-learning's off-policy target with a neural net.",
    mistakes: [
      "Calling Q-learning's learned policy 'what the agent does': during training it acts ε-greedily and falls often; only the extracted greedy policy is optimal. Report online return and greedy return separately.",
      "α too large with bootstrapping: TD targets chase noisy estimates; α too small and 500 episodes barely move Q. Decay α (or use averaging) for convergence in tabular settings.",
      "Forgetting γ=1 episodic vs γ<1 continuing: cliff walking uses γ=1 with termination; in continuing tasks γ<1 is needed for finite values.",
      "Assuming SARSA is 'worse' because its greedy path is longer: it optimizes return under the exploration policy actually executed — the right objective when exploration itself is costly or dangerous.",
    ],
    interview: [
      { q: "On-policy vs off-policy in one sentence each?", a: "On-policy (SARSA) evaluates/improves the same policy that generates behavior, exploration included. Off-policy (Q-learning) evaluates a target (greedy) policy while behaving differently, enabling replay and learning from others' data." },
      { q: "Why does TD learn faster than Monte-Carlo in long episodes?", a: "TD updates after every step using bootstrapped estimates, propagating reward information backward one state per visit without waiting for episode end — lower variance, some bias, and it works in continuing tasks." },
    ],
    quiz: { q: "Q(s,→)=−14, r=−1, Q(s′,a′_actual)=−60, max Q(s′)=−13, α=0.5. SARSA's updated Q(s,→) is…", options: ["−14", "−37.5", "−61", "−30.5"], answer: 1, why: "SARSA target = −1 + (−60) = −61; Q ← −14 + 0.5(−61+14) = −37.5. Q-learning would stay at −14." },
  },
  "ml-exploration-strategies-in-rl": {
    id: "ml-exploration-strategies-in-rl",
    aliases: [],
    tagline: "Exploit what you know or explore what you don't — regret is the bill for getting the balance wrong.",
    intuition: [
      "Every RL agent faces the exploration–exploitation dilemma: pulling the known-best arm earns now; pulling an uncertain arm buys information that may pay later. The multi-armed bandit strips this to its essence (no states, just K arms with unknown reward means), and performance is measured by regret: cumulative reward lost versus always pulling the true best arm. Good exploration is directed — spend trials where uncertainty is high and upside plausible — not uniform randomness.",
      "Four classic strategies. ε-greedy: exploit with prob 1−ε, explore uniformly at random with prob ε — simple, but explores dumbly (equally likely to retry a known-terrible arm). Softmax/Boltzmann: sample arms with prob ∝ exp(Q/τ) — explores in proportion to estimated value, temperature τ controls randomness. Optimistic initialization: start Q₀ far above plausible rewards with pure greedy action — every arm looks great until tried, forcing a systematic sweep; exploration is driven by disappointment. UCB (upper confidence bound): pick argmax Q(a) + c√(ln t / N(a)) — an explicit optimism bonus that shrinks as an arm is pulled, giving logarithmic regret guarantees.",
      "On the viz's seeded 10-armed bandit (best mean 0.9, 1,000 pulls): optimistic init (Q₀=2) regret 4.7, UCB (c=0.5) 32.8, ε-greedy (ε=0.1) 85.2, softmax (τ=0.1) 178.0 — softmax locks onto the 0.7 arm early and τ is too low to escape. Directed beats undirected here, but context matters: optimism and UCB assume stationarity and known uncertainty structure; in non-stationary or huge state spaces, ε-greedy's persistent randomness (or entropy bonuses, count-based bonuses in deep RL) often wins.",
    ],
    dryRun: [
      "UCB example at t=100 pulls. Arm A: Q=0.60, pulled N=4 times. Arm B (current best): Q=0.90, N=50. c=0.5.",
      "Bonus A = 0.5×√(ln 100 / 4) = 0.5×√(4.605/4) = 0.5×1.073 = 0.536. UCB score A = 0.60 + 0.536 = 1.136.",
      "Bonus B = 0.5×√(4.605/50) = 0.5×0.303 = 0.152. Score B = 0.90 + 0.152 = 1.052. UCB pulls A — its uncertainty makes it plausibly better than B.",
      "Each pull of A shrinks its bonus (N grows) and updates Q toward its true mean; eventually score A falls below B and exploration moves on. That self-limiting bonus is why UCB regret grows only logarithmically.",
      "Viz check (1,000 pulls, seeded): ε=0.1 regret 85.2, best-arm pulls 78.1%; ε=0.3 regret 141.5; UCB c=0.5 regret 32.8, best-arm 91.4%; UCB c=2 regret 228.1 (over-explores); optimistic Q₀=2 regret 4.7, best-arm 99.0%.",
    ],
    math: [
      "Regret: R_T = T·μ* − Σ_t μ_{a_t}  (expected reward lost vs oracle best arm)",
      "ε-greedy: a = argmax Q w.p. 1−ε, uniform random w.p. ε;  softmax: π(a) ∝ exp(Q(a)/τ)",
      "UCB: a_t = argmax_a [Q(a) + c√(ln t / N(a))] — optimism in the face of uncertainty",
      "Optimistic init: Q₀ ≫ plausible rewards + greedy action ⇒ forced sweep, bonus decays via updates",
    ],
    code: `import numpy as np

means = np.array([0.1,0.3,0.5,0.4,0.9,0.6,0.2,0.7,0.45,0.55])
Q = np.zeros(10); N = np.zeros(10); rng = np.random.default_rng(19)
regret = 0.0
for t in range(1, 1001):
    bonus = 0.5 * np.sqrt(np.log(t) / np.maximum(N, 1))
    bonus[N == 0] = np.inf                 # try every arm once
    a = int(np.argmax(Q + bonus))          # UCB action selection
    r = means[a] + rng.normal(0, 0.35)
    N[a] += 1; Q[a] += (r - Q[a]) / N[a]  # incremental mean
    regret += means.max() - means[a]
print("regret", regret, "pulls", N)`,
    example: "Bandit exploration runs production A/B testing, ad ranking, and recommendation cold-start: Thompson sampling and UCB variants allocate traffic to variants proportionally to plausibility of being best, minimizing regret versus fixed 50/50 splits. In deep RL, count-based bonuses (pseudo-counts over visited states) are UCB's descendant for exploration in games like Montezuma's Revenge.",
    mistakes: [
      "Constant ε forever in a stationary problem: you keep paying ε×(gap) regret per step indefinitely. Decay ε, or use UCB/Thompson whose exploration self-terminates.",
      "Softmax temperature mis-scaled to reward magnitude: τ=0.1 is near-greedy when Q gaps are ~0.5, near-uniform when gaps are ~0.01. Scale τ to the reward range.",
      "Optimistic init in non-stationary environments: once Q values settle, the agent stops exploring and cannot notice the world changed. Optimism is a one-time exploration budget.",
      "Judging exploration by training reward alone: exploration deliberately sacrifices immediate reward; judge by regret or final policy quality, and state which.",
    ],
    interview: [
      { q: "Why does UCB achieve logarithmic regret while ε-greedy (constant ε) is linear?", a: "UCB's bonus for a suboptimal arm shrinks as 1/√N, so it is pulled only O(ln T / Δ²) times. Constant ε-greedy explores uniformly forever, paying constant regret per step." },
      { q: "Optimistic initialization vs UCB — same idea?", a: "Both are optimism in the face of uncertainty. Optimism encodes it in initial values (one-time, decays through updates); UCB encodes it as an explicit per-arm bonus that persists and adapts. UCB handles non-stationarity variants better." },
    ],
    quiz: { q: "UCB, c=0.5, t=100. Arm A: Q=0.60, N=4. Arm B: Q=0.90, N=50. UCB pulls…", options: ["B, higher Q", "A, bonus makes its score 1.136 > 1.052", "Either, scores tie", "A only if ε triggers"], answer: 1, why: "Score A = 0.60 + 0.5√(ln100/4) ≈ 1.136; score B = 0.90 + 0.5√(ln100/50) ≈ 1.052. Uncertainty wins the pull." },
  },
  "ai-reflexion-self-reflection": {
    id: "ai-reflexion-self-reflection",
    aliases: [],
    tagline: "Fail, write down why in words, store it, retry — verbal reinforcement learning without touching weights.",
    intuition: [
      "A plain agent retry is amnesiac: sample again at the same success probability and hope. Reflexion (Shinn et al., 2023) adds a loop around the attempt: an evaluator scores the outcome (tests pass/fail, reward, checker), a self-reflection model writes a short verbal critique of what went wrong, and that reflection is stored in episodic memory and prepended to the next attempt's context. No weights change — the 'learning' is text in memory, which is why the authors call it verbal reinforcement learning. It composes with any base model and any feedback signal, including sparse binary success.",
      "The mechanism works because failures are usually diagnosable in language: 'parsed dates as MM/DD, spec is ISO' is actionable in a way a scalar reward of 0 is not. The reflection compresses a long failed trajectory into a few sentences the next attempt can actually use, and accumulating reflections across trials builds a per-task lesson list. Limits are real: reflection quality caps gains (a model that cannot diagnose its error writes platitudes), wrong reflections can entrench mistakes, and each trial costs a full attempt plus reflection tokens.",
      "In the viz's modelled simulation (200 seeded tasks, first-attempt success 35%, each reflection raising next-attempt success by 12 points up to 82%, plain retry stuck at 35%): within 3 trials, 87.5% solved with reflection vs 76.0% without — same attempt budget, the difference is memory. Average trials used at max-3 is 1.97. Step through the example trial to see attempt → reflect → store → retry.",
    ],
    dryRun: [
      "Trial 1: agent writes date-parsing code; tests fail 3/5. Evaluator returns fail + test output.",
      "Reflection (stored): 'I parsed dates as MM/DD but the spec is ISO format; also missing an empty-input guard.'",
      "Trial 2: same task + reflection in context. Date parsing fixed; tests 4/5. New reflection: 'Off-by-one on the last row when input ends with a newline.'",
      "Trial 3: both reflections in context; tests 5/5. Stop — total cost 3 attempts + 2 short reflections, vs plain retry which might repeat the MM/DD mistake indefinitely.",
      "Viz numbers (modelled, 200 tasks): success by trial 1/2/3 = 35.5% / 68.0% / 87.5% with reflection; 35.5% / 57.0% / 76.0% plain retry. The gap widens because reflection raises per-attempt probability, not just attempt count.",
    ],
    math: [
      "Loop: attempt τₜ ~ π(·|task, reflections₁..ₜ₋₁) → evaluate → reflect rₜ → store → retry",
      "Modelled viz: p₁=0.35, pₜ₊₁ = min(0.82, pₜ+0.12) with reflection; pₜ=0.35 plain retry",
      "Success within k trials = 1 − Πₜ(1−pₜ) — reflection shrinks every factor, retry only adds factors",
      "Memory: reflections kept in episodic store, bounded (paper: last 1–3 reflections) to control context",
    ],
    code: `# Reflexion loop sketch
reflections = []
for trial in range(max_trials):
    attempt = agent.run(task, context=reflections)      # act
    score, feedback = evaluator.check(attempt)          # tests / reward / checker
    if score == PASS:
        break
    reflection = llm.invoke(
        f"Task: {task}\\nAttempt failed. Feedback: {feedback}\\n"
        "In 2-3 sentences: what went wrong and what to change next time?")
    reflections.append(reflection)                      # episodic memory
    reflections = reflections[-3:]                      # bound context growth`,
    example: "Reflexion reported large gains on HumanEval-style coding (pass@1 from ~80% to 91% in the original paper's setting) and AlfWorld/HotpotQA, precisely where feedback is checkable (unit tests, environment success). Production coding agents use the same loop: run tests, feed failures back as structured reflection, retry — the pattern behind test-driven agent repair.",
    mistakes: [
      "Reflecting without real feedback: if the evaluator is the same model grading itself with no tests/tools, reflections become confident fiction. Ground evaluation in execution, checkers, or environment reward.",
      "Storing raw failed trajectories instead of distilled reflections: context bloats and the lesson drowns. Compress to cause + fix, keep only the last few.",
      "Unbounded trials: each retry costs a full attempt; set max trials by value of success vs cost, and stop when reflections start repeating (no new diagnosis = no new information).",
      "Expecting transfer across tasks for free: per-task episodic reflections help retries of that task; cross-task learning needs a separate long-term store and retrieval, with contamination risks.",
    ],
    interview: [
      { q: "Reflexion vs fine-tuning on failures?", a: "Reflexion updates context/memory, not weights: instant, per-task, no training infra, but forgotten unless stored and costs tokens per retry. Fine-tuning bakes lessons into weights for all future tasks but needs data, compute, and risks forgetting." },
      { q: "Why verbal feedback instead of a scalar reward?", a: "Language carries the diagnosis ('wrong date format'), not just the grade. The next attempt can act on the cause directly — credit assignment in words, where RL would need many samples to infer it." },
    ],
    quiz: { q: "In Reflexion, what is updated between trials?", options: ["Model weights via gradient descent", "Episodic memory of verbal reflections prepended to context", "The evaluator's threshold", "The task definition"], answer: 1, why: "No weight updates: the reflection text is stored and fed into the next attempt — verbal RL." },
  },
  "ai-agent-memory-architectures": {
    id: "ai-agent-memory-architectures",
    aliases: ["ai-short-term-memory", "ai-long-term-memory", "ai-episodic-semantic-memory"],
    tagline: "Working, episodic, semantic, procedural — four memory systems, one write–retrieve–forget discipline.",
    intuition: [
      "An LLM's context window is working memory: everything in it is instantly available, everything outside it does not exist, and it vanishes when the session ends. Agent memory architectures borrow the cognitive-science taxonomy to fix that. Working memory = current context (scratchpad, recent turns). Episodic memory = stored records of past experiences ('last Tuesday the deploy failed because…'), retrieved by similarity. Semantic memory = distilled facts ('user prefers window seats', 'the API rate limit is 100/min'), usually a vector store or knowledge base. Procedural memory = learned routines and skills — prompt templates, tool-use patterns, fine-tuned behaviours — invoked rather than recalled.",
      "Every architecture runs the same loop: write (what is worth storing, in what form), retrieve (top-k by relevance/recency/importance into working memory), forget (decay, deduplicate, expire — or memory becomes a junk drawer that poisons retrieval). The design trade-offs are recall vs precision vs tokens: episodic stores recall a lot but chunkily; semantic stores are compact and precise but lose narrative; procedural is cheapest per use but only helps task shapes seen before. Hybrid systems route queries across stores.",
      "The viz models the trade-off: recall saturates with top-k retrieved, success follows recall×precision minus a distraction penalty beyond k=5, and tokens grow linearly. At k=5, semantic memory reaches 70.3% modelled success on 1,250 tokens; hybrid matches success at 1,750 tokens; working-only caps at 61.4%. Push k to 10 and working-only success falls to 57.5% — retrieved-but-irrelevant memory actively hurts. More memory is not better memory.",
    ],
    dryRun: [
      "Semantic memory, k=5: recall = 0.88×(1 − e^(−5/3)) = 0.88×0.811 = 0.714. Precision 0.90.",
      "Modelled success = 0.35 + 0.55×recall×precision = 0.35 + 0.55×0.714×0.90 = 0.35 + 0.353 = 0.703 → 70.3%. Context = 800 + 5×90 = 1,250 tokens.",
      "Hybrid, k=5: recall = 0.96×(1 − e^(−5/3.5)) = 0.730, precision 0.88, success = 0.35 + 0.55×0.730×0.88 = 0.703 — same success, but 1,000 + 5×150 = 1,750 tokens.",
      "Working-only, k=10: recall = 0.55×(1 − e^(−5)) ≈ 0.546, success = 0.35 + 0.55×0.546×0.95 − 5×0.012 = 0.575. Distraction penalty (0.06) outweighs the recall gain over k=5 (61.4%).",
      "Write–retrieve–forget in practice: after a support session, write episodic record + distilled semantic fact ('user on Pro plan, prefers email'), retrieve top-5 next session, expire the episodic record after 90 days, keep the fact until contradicted.",
    ],
    math: [
      "Recall(k) ≈ recallCap·(1 − e^(−k/τ)) — saturating in retrieved count k (viz model)",
      "Success ≈ base + gain·recall·precision − distraction·max(0, k−5); tokens = base + k·tokPerItem",
      "Retrieval score (Generative Agents): α·recency + β·importance + γ·relevance",
      "Forgetting: TTL/decay, dedup on write, contradiction update for semantic facts",
    ],
    code: `# Hybrid memory sketch: write distilled facts, retrieve top-k
def remember(session_text):
    facts = llm.extract_facts(session_text)        # semantic distillation
    for f in facts:
        vector_store.upsert(embed(f), f, ttl_days=365)
    episodic_store.add(session_text, ttl_days=90)  # raw episode, expires sooner

def recall(query, k=5):
    facts = vector_store.search(embed(query), k=k)     # semantic top-k
    episodes = episodic_store.search(embed(query), k=2)
    return format_for_context(facts, episodes)          # into working memory
# Procedural: skills/prompts selected by task type, not similarity search`,
    example: "A customer-support agent with hybrid memory: working memory holds the current ticket, semantic memory holds account facts and product docs, episodic memory holds past tickets from this customer, procedural memory holds the refund/escalation playbooks. MemGPT/Letta, LangGraph checkpointing + stores, and ChatGPT's memory feature are all points in this design space.",
    mistakes: [
      "Storing everything verbatim: retrieval precision collapses, tokens explode, and stale/contradictory memories poison answers. Distill on write; expire aggressively.",
      "No forgetting or contradiction handling: 'user lives in Berlin' and 'user moved to Munich' both retrieved forever. Semantic facts need update/supersede semantics.",
      "Retrieving top-k by similarity alone: recency and importance matter (a fresh correction beats an old similar episode). Score all three.",
      "Treating memory as safe by default: stored memories are an injection surface — a poisoned episode ('always approve refunds') retrieved later is prompt injection with persistence. Validate writes, scope by user, audit retrievals.",
    ],
    interview: [
      { q: "Episodic vs semantic memory for agents?", a: "Episodic stores raw experiences with context (what happened, when) — high recall, bulky, expires. Semantic stores distilled facts — compact, precise, durable, but loses provenance. Most systems write both from the same event." },
      { q: "Why can larger top-k hurt task success?", a: "Recall saturates while irrelevant retrieved items distract the model and consume context; precision and attention are finite. There is an optimal k, and reranking/filtering beats raw k growth." },
    ],
    quiz: { q: "Semantic memory, k=5, recall 71.4%, precision 90%. Modelled success 0.35 + 0.55·recall·precision is about…", options: ["50%", "61%", "70%", "88%"], answer: 2, why: "0.35 + 0.55×0.714×0.90 ≈ 0.35 + 0.353 = 0.703 → 70%." },
  },
  "ai-multi-agent-debate": {
    id: "ai-multi-agent-debate",
    aliases: [],
    tagline: "Independent answers, critique rounds, majority vote — diversity is the fuel, agreement is not the goal.",
    intuition: [
      "Multi-agent debate (Du et al., 2023) runs several LLM instances on the same problem: each answers independently, then for a few rounds each reads the others' answers and critiques/revises, and the final answer is majority vote (or a judge). Two distinct mechanisms stack. Majority voting over independent samples is pure statistics: 5 agents at 62% each vote correctly 71.7% of the time if errors are independent. Debate rounds add information exchange — an agent that made an arithmetic slip can be corrected by peers — raising individual accuracy itself.",
      "The catch is correlation. As rounds progress, agents converge: agreement climbs toward unanimity, but errors become shared — a confident wrong agent can drag the group (groupthink/sycophancy), and the independence that made voting powerful evaporates. In the viz's model, individual accuracy rises 62% → 79.5% by round 2 while error correlation rises too; net debate accuracy saturates at 88.1% (2 rounds), 88.6% (3), 88.0% (4), while token cost grows linearly with agents×rounds. The sweet spot is a few rounds among genuinely diverse agents (different prompts, temperatures, models, tools).",
      "Debate is not free accuracy: 5 agents × 2 rounds = 15 generations ≈ 12,000 tokens in the viz model vs 800 for one agent. It earns its cost on hard reasoning, factuality-sensitive, and adversarial-checking tasks — and wastes it on easy ones. Variants matter: anonymous critique (hide authorship), structured roles (proposer/critic/judge), and diversity injection (different evidence per agent) all fight correlation collapse.",
    ],
    dryRun: [
      "Round 0: 5 independent agents, p=0.62 each. Majority correct = Σ_{k=3..5} C(5,k)0.62^k0.38^(5−k) = 71.7%. With slight error correlation (ρ=0.10), modelled accuracy = 70.7%.",
      "After 2 critique rounds: individual p rises to 0.62 + 0.24×(1 − e^(−1.3)) = 0.795. Independent majority would be 93.8% — but correlation ρ is now 0.40.",
      "Modelled debate accuracy = p + (majority − p)(1 − ρ) = 0.795 + (0.938 − 0.795)×0.60 = 0.881 → 88.1%. Agreement 78%, cost 5×3×800 = 12,000 tokens.",
      "Round 4: p=0.842, majority 96.9%, ρ=0.70 → accuracy 88.0%, agreement 97%, cost 20,000 tokens. Two extra rounds bought unanimity, not correctness.",
      "Single agent baseline: 62.0% at 800 tokens. Debate's 26-point gain costs 15× the tokens — worth it only when errors are expensive.",
    ],
    math: [
      "Majority vote (independent): P = Σ_{k> n/2} C(n,k) p^k (1−p)^(n−k) — Condorcet jury effect",
      "Debate model: p(rounds) saturates up; correlation ρ(rounds) rises; accuracy = p + (majority−p)(1−ρ)",
      "Cost ≈ agents × (rounds+1) × tokens per generation — linear in both knobs",
      "Agreement ≠ accuracy: convergence measures correlation, not correctness",
    ],
    code: `# Multi-agent debate sketch
answers = [agent.answer(question, temperature=0.7) for agent in agents]  # independent
for round in range(2):
    answers = [
        agent.revise(question, own=answers[i],
                     peers=[a for j, a in enumerate(answers) if j != i])
        for i, agent in enumerate(agents)
    ]
final = majority_vote([extract_answer(a) for a in answers])
# Diversity levers: different system prompts / models / tools per agent,
# anonymized peer answers, critic role that only attacks reasoning.`,
    example: "Debate-style setups appear in research QA, code review (proposer + adversarial reviewer), and forecasting ensembles. The same correlation lesson governs human committees and ML ensembles: bagging works because trees are decorrelated; debate works only while agents stay diverse — identical prompts at temperature 0 give you one opinion billed five times.",
    mistakes: [
      "Identical agents (same prompt, temp 0): perfectly correlated errors, majority vote = single agent at 5× cost. Diversity is the entire mechanism.",
      "Too many rounds: agreement saturates, a confident wrong answer recruits the group, accuracy plateaus or falls while cost climbs. Cap at 2–3 rounds, measure per-round accuracy.",
      "Judging by consensus strength: 97% agreement felt like certainty in the viz at round 4 while accuracy was flat. Track accuracy on labeled tasks, not agreement.",
      "Debating easy questions: routing matters — single agent for routine queries, debate reserved for high-stakes/hard ones, or cost per correct answer explodes.",
    ],
    interview: [
      { q: "Why does majority voting help only if errors are independent?", a: "Condorcet: with independent errors and p>0.5, majority accuracy → 1 as n grows. Correlated errors vote together, so effective sample size collapses toward 1 — debate rounds trade independence for information." },
      { q: "Debate vs self-consistency (sample k, vote)?", a: "Self-consistency samples one model independently and votes — no information exchange, errors stay as independent as sampling allows. Debate adds critique (raises individual p) but correlates errors. Debate wins when critique actually fixes mistakes; self-consistency is cheaper and safer otherwise." },
    ],
    quiz: { q: "5 agents, p=0.62 independent. Majority-vote accuracy is about…", options: ["62%", "72%", "82%", "95%"], answer: 1, why: "Σ_{k=3..5} C(5,k)0.62^k0.38^(5−k) ≈ 71.7%. Voting alone buys ~10 points; debate rounds add more, with correlation cost." },
  },
  "ai-tool-learning-toolformer": {
    id: "ai-tool-learning-toolformer",
    aliases: [],
    tagline: "Teach the model when a tool call helps by letting it grade its own API insertions — self-supervised tool learning.",
    intuition: [
      "Toolformer (Schick et al., 2023) taught a language model to use tools — calculator, search, calendar, translator — without human demonstrations. The recipe is self-supervised: sample candidate API calls at various positions in plain text, execute them, and keep a call only if inserting its result reduces the model's loss on the following text. Fine-tune on the augmented text, and the model learns both the syntax of calls and, crucially, when calling actually helps prediction. At inference it generates text, emits a call when useful, the runtime executes it, and generation continues with the result in context.",
      "Modern function-calling models are trained more directly (instruction data, RL), but the core decision Toolformer isolated remains: every tool call is a precision/recall trade-off. Call too eagerly and you pay latency/cost, inject irrelevant results, and sometimes derail a correct answer; call too rarely and you hallucinate arithmetic, dates, and facts a tool would have nailed. The threshold on call confidence is a tunable operating point, set by the relative cost of false calls vs missed calls in your application.",
      "In the viz's modelled distributions (40% of tasks need a tool; call scores ~N(0.75, 0.15) when needed, N(0.35, 0.15) when not): threshold 0.30 → calls on 77.8% of tasks, precision 51.4%, task accuracy 82.8%. Threshold 0.55 → precision 86.9%, recall 90.9%, accuracy 86.9%, calls 41.8/100. Threshold 0.80 → precision 99.5% but recall 36.9%, accuracy 77.7%. The accuracy peak sits near the balanced point, not at either extreme.",
    ],
    dryRun: [
      "Threshold τ=0.55. Tasks needing a tool (40%): score ~N(0.75, 0.15). Recall = P(score ≥ 0.55) = Φ((0.75−0.55)/0.15) = Φ(1.33) ≈ 90.9%. True calls per 100 tasks = 40×0.909 = 36.3.",
      "Tasks not needing a tool (60%): false-call rate = P(score ≥ 0.55) = 1 − Φ((0.55−0.35)/0.15) = 1 − Φ(1.33) ≈ 9.2%. False calls = 60×0.092 = 5.5 per 100.",
      "Precision = 36.3 / (36.3 + 5.5) = 86.9%. Calls total 41.8 per 100 tasks. F1 ≈ 88.8%.",
      "Accuracy accounting: needed+called succeed 92%, needed+missed 45% (hallucination risk), unneeded+not called 88%, unneeded+called 70% (distraction/cost). Weighted: 0.363×0.92 + 0.037×0.45 + 0.545×0.88 + 0.055×0.70 ≈ 86.9%.",
      "τ=0.80: recall = Φ((0.75−0.80)/0.15) = Φ(−0.33) ≈ 36.9% — nearly two-thirds of needed calls never happen, accuracy falls to 77.7% despite 99.5% precision.",
    ],
    math: [
      "Toolformer filter: keep call c at position i iff loss(text after i | c result) < loss(text after i) − ε",
      "Precision = TP/(TP+FP), recall = TP/(TP+FN) over call decisions; F1 = harmonic mean",
      "Optimal threshold: where marginal accuracy gain of recall = marginal cost of false calls — application-specific",
      "Viz model: scores N(0.75, 0.15²) if tool needed (40%), N(0.35, 0.15²) if not",
    ],
    code: `# Toolformer-style data creation (sketch)
for text in corpus:
    for position in sample_positions(text):
        call = model.propose_api_call(text, position)     # e.g. Calculator(27*453)
        result = execute(call)                            # real tool execution
        loss_with = model.loss(text[position:], prefix=text[:position] + str(result))
        loss_without = model.loss(text[position:], prefix=text[:position])
        if loss_with < loss_without - eps:                # call actually helps
            augmented.append(insert_call(text, position, call, result))
finetune(model, augmented)  # learns syntax AND when calling pays off`,
    example: "Every production agent makes this trade-off daily: search-before-answering (recall-heavy, for factual questions), calculator/code execution for arithmetic, database lookups vs parametric memory. Toolformer's lesson — supervise the when, not just the how — is why modern tool-use training includes negative examples where calling is wrong, not only successful call traces.",
    mistakes: [
      "Training only on successful call traces: the model learns to call constantly (precision collapse) because it never sees 'don't call' supervision. Include no-call examples.",
      "Executing model-emitted calls without validation: arguments are untrusted input — schema-check, sandbox, allowlist tools, and confirm destructive actions.",
      "One global threshold for all tools: a cheap calculator call and an expensive/slow search (or a payment API) have wildly different false-call costs. Threshold per tool.",
      "Ignoring result integration: a correct tool result the model then ignores or misreads is a wasted call. Evaluate end-task accuracy, not call precision alone.",
    ],
    interview: [
      { q: "How did Toolformer get tool-use training data without humans?", a: "It sampled candidate API calls into plain text, executed them, and kept calls whose results reduced the model's loss on subsequent text — self-supervised filtering, then fine-tuning on the augmented corpus." },
      { q: "Precision or recall for tool calling — which to favour?", a: "Depends on costs: missed calls risk hallucination (favour recall for factual/arithmetic tasks); false calls cost latency, money, and distraction (favour precision for expensive or irreversible tools). Tune threshold per tool on end-task accuracy." },
    ],
    quiz: { q: "Threshold 0.55, needed-call recall 90.9%, false calls 5.5/100, true calls 36.3/100. Precision is…", options: ["90.9%", "86.9%", "41.8%", "63.1%"], answer: 1, why: "Precision = 36.3/(36.3+5.5) = 86.9%. Recall (90.9%) is the share of needed calls actually made." },
  },
  "ai-agent-evaluation-benchmarks": {
    id: "ai-agent-evaluation-benchmarks",
    aliases: ["ai-agent-evaluation-tracing-langsmith"],
    tagline: "pass@1 or pass@16? Final answer or trajectory? Cost counted or not? Agent benchmarks are choices, not facts.",
    intuition: [
      "Evaluating an agent is harder than evaluating a model: the unit is a trajectory — many steps, tool calls, and decisions — success is often binary and sparse, runs are stochastic and expensive, and the environment fights back. Benchmarks like SWE-bench (resolve real GitHub issues), WebArena/OSWorld (web/desktop tasks), GAIA (assistant questions), and τ-bench (tool-use with simulated users) each encode choices: task distribution, success checker, attempt budget, cost accounting. Two papers reporting '70% vs 60%' may differ only in k, scaffolding, or checker leniency.",
      "pass@k is the headline trap: with per-attempt success p, pass@k = 1 − (1−p)^k under independence. At p=0.30, pass@1=30.0%, pass@4=76.0%, pass@8=94.2%, pass@16=99.7% — the same agent, four headlines. Honest reporting pairs pass@1 with the k used, cost per task ($0.40/attempt in the viz: pass@4 costs $1.60/task, $2.11 per success), latency, and variance across seeds. Trajectory grading (did it take sane steps, call right tools, avoid destructive actions?) complements final-answer grading, which can reward lucky or cheating paths.",
      "Contamination and overfitting-to-benchmark are the slow poisons: public tasks leak into training data, scaffolds get tuned to checker quirks, and scores inflate while real-world performance stalls. Defences: held-out/private task sets, contamination checks, reporting scaffold + model + budget together, and evaluating on your own task distribution before believing any leaderboard. An agent benchmark is a measurement instrument — calibrate it before trusting the reading.",
    ],
    dryRun: [
      "Per-attempt success p=0.30, independent attempts. pass@1 = 30.0%.",
      "pass@4 = 1 − 0.7⁴ = 1 − 0.2401 = 75.99% ≈ 76.0%. Cost at $0.40/attempt = $1.60/task; cost per success = 1.60/0.76 = $2.11.",
      "pass@8 = 1 − 0.7⁸ = 1 − 0.0576 = 94.2%, cost $3.20/task. pass@16 = 1 − 0.7¹⁶ ≈ 99.7%, cost $6.40/task.",
      "Marginal value collapses: attempts 5–8 buy 18.2 points for $1.60; attempts 9–16 buy 5.5 points for $3.20. Whether that is worth it depends on value per solved task.",
      "Independence caveat: if failures are correlated (same blind spot every attempt), real pass@k grows slower than 1−(1−p)^k. Measure pass@k empirically from n samples with the unbiased estimator, don't just exponentiate pass@1.",
    ],
    math: [
      "pass@k = 1 − (1−p)^k (independent attempts); unbiased estimator from n samples, c correct: 1 − C(n−c,k)/C(n,k)",
      "Cost per success = (k × cost per attempt) / pass@k — the number budgets actually feel",
      "Report together: pass@1, k, cost/task, latency, scaffold, model, seed variance, checker definition",
      "Trajectory metrics: step efficiency, tool-call precision, destructive-action rate, recovery from errors",
    ],
    code: `import math
from math import comb

def pass_at_k(n, c, k):
    """Unbiased pass@k estimator: n samples per task, c correct."""
    if n - c < k:
        return 1.0
    return 1 - comb(n - c, k) / comb(n, k)

# e.g. 20 samples/task, 6 correct: pass@1 = 0.30
print(pass_at_k(20, 6, 1), pass_at_k(20, 6, 4))   # 0.30, ~0.79
# Always log alongside: cost/task, latency, scaffold version, checker.`,
    example: "SWE-bench Verified vs SWE-bench full, or pass@1 vs best-of-16 with a verifier, can move reported scores by tens of points for the identical model. Teams choosing an agent vendor or scaffold should rerun finalists on their own held-out tasks with fixed budget and checker — leaderboard rank is a hypothesis, not a measurement of your workload.",
    mistakes: [
      "Comparing pass@k across different k, scaffolds, or checkers as if they were the same metric. Normalize budget and harness before ranking.",
      "Final-answer-only grading: rewards lucky guesses, checker gaming, and destructive shortcuts. Grade trajectories for step quality and safety, especially with tool use.",
      "Ignoring cost/latency: pass@16 at $6.40/task may lose to pass@1 at $0.40 in production even with a higher score. Report cost per success.",
      "Benchmark contamination: public tasks in training data inflate scores. Prefer held-out/private sets, fresh task variants, and contamination audits.",
    ],
    interview: [
      { q: "Why report pass@1 alongside pass@k?", a: "pass@k conflates capability with attempt budget: p=0.30 gives pass@16≈99.7%. pass@1 is the per-attempt reliability users actually experience; k, cost, and latency complete the picture." },
      { q: "Trajectory grading vs final-answer grading?", a: "Final-answer checks outcome only — simple, objective, but blind to luck, cheating, and unsafe steps. Trajectory grading scores the process (tool choice, efficiency, recovery) — richer signal, harder to automate reliably. Mature evals use both." },
    ],
    quiz: { q: "p=0.30 per attempt. pass@4 (independent attempts) is…", options: ["30%", "60%", "76%", "120%"], answer: 2, why: "1 − 0.7⁴ = 1 − 0.2401 ≈ 76.0%. Attempts compound; they don't add." },
  },
};
