// Batch 16 interactive topics (5 ML + 5 AI).
import type { ConceptContent } from "./content";

export const CONTENT16: Record<string, ConceptContent> = {
  "ml-arima-time-series-decomposition": {
    id: "ml-arima-time-series-decomposition",
    aliases: [],
    tagline: "Split a series into trend + seasonality + noise, difference away the trend until it is stationary, then let AR and MA terms forecast the rest.",
    intuition: [
      "Most time series decompose into three parts: trend (long-run direction), seasonality (calendar pattern that repeats — weekly, yearly), and residual noise. In the viz, monthly sales = 50 + 0.8t (trend) + 8·sin(2πt/12) (yearly seasonality) + noise. Decomposition matters because each part needs a different treatment: extrapolate the trend, repeat the seasonality, and admit the noise is unforecastable — it sets the width of the forecast fan.",
      "ARIMA(p,d,q) assumes stationarity: constant mean and variance over time. A trending series violates it (viz sd = 9.05, mostly trend), so the I(d) part differences the series d times: y′ₜ = yₜ − yₜ₋₁. One difference drops sd to 3.88 with mean ≈ 0.79, exactly the trend slope. The AR(p) part then regresses y′ₜ on its own previous p values; MA(q) regresses on the previous q forecast errors. SARIMA adds seasonal differencing (yₜ − yₜ₋₁₂) and seasonal AR/MA terms for the yearly cycle.",
      "The forecast fan widens with horizon h because errors accumulate: interval half-width grows roughly as √h (faster with trend uncertainty). A point forecast without intervals is half an answer — inventory, staffing and capacity decisions all price the uncertainty, not just the mean.",
    ],
    dryRun: [
      "Month 0: trend 50 + season 0 + noise −2.3 = 47.7. Month 3: 52.4 + 8 + (−1.8) = 58.6 — the seasonal peak, not growth.",
      "Original series: mean 64.0, sd 9.05. The rising mean = non-stationary; ARIMA's assumptions fail here.",
      "First difference d=1: values like +6.6, +5.5, −1.3… mean 0.79 (≈ trend slope), sd 3.88. Much closer to stationary.",
      "Second difference d=2: sd rises back to 4.52 — over-differencing amplifies noise. d is chosen by ADF test / AIC, not maximized.",
      "Forecast month 36: trend 78.8 + season 0 = 78.8, with 95% fan ≈ ±2.8 widening to ≈ ±9.8 by month 47 (√h growth).",
    ],
    math: [
      "Decomposition: yₜ = trendₜ + seasonalₜ + residualₜ (additive) or × (multiplicative)",
      "ARIMA(p,d,q): difference d times, then y′ₜ = c + Σᵢ₌₁ᵖ φᵢy′ₜ₋ᵢ + εₜ + Σⱼ₌₁^q θⱼεₜ₋ⱼ",
      "Stationarity: constant mean/variance, autocovariance depends only on lag",
      "Forecast interval half-width ≈ 1.96·σ·√h (grows with horizon h)",
    ],
    code: `from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose

decomp = seasonal_decompose(sales, model="additive", period=12)
# decomp.trend / decomp.seasonal / decomp.resid

model = ARIMA(sales, order=(2, 1, 1)).fit()   # p=2, d=1, q=1
forecast = model.get_forecast(steps=12)
print(forecast.predicted_mean)
print(forecast.conf_int(alpha=0.05))          # the fan, not just the line`,
    example: "Retail demand planning: decompose 3 years of monthly sales, find trend +6%/year and a December seasonal spike of +40%. SARIMA forecasts next December with a fan; the warehouse stocks to the 80th percentile of the fan, not the mean — stockouts cost more than holding.",
    mistakes: [
      "Fitting ARIMA to a trending series with d=0: coefficients chase the trend, forecasts revert to a stale mean.",
      "Over-differencing (d=2 'to be safe'): injects artificial negative autocorrelation and inflates forecast variance.",
      "Shuffling time series into train/test: future leaks into training. Always split by time, validate walk-forward.",
      "Ignoring seasonality and letting AR terms absorb it: use SARIMA or Fourier features for calendar cycles.",
      "Reporting point forecasts without intervals for decisions that depend on uncertainty.",
    ],
    interview: [
      { q: "How do you choose p, d, q?", a: "d from stationarity tests (ADF/KPSS) — smallest d that stationarizes. p/q from ACF/PACF plots, then grid-search by AIC/BIC and walk-forward validation. auto_arima automates the search." },
      { q: "ARIMA vs gradient boosting with lag features?", a: "ARIMA: strong on univariate, linear, seasonal series with little data; principled intervals. GBM: wins with many exogenous features (price, promotions, weather) and nonlinear effects, but needs lag/rolling features engineered and careful time-based validation." },
    ],
    quiz: { q: "A series has a strong upward trend. In ARIMA(p,d,q), the trend is primarily handled by…", options: ["p (AR terms)", "d (differencing)", "q (MA terms)", "The intercept only"], answer: 1, why: "Differencing removes the trend to achieve stationarity; AR/MA terms then model the stationary remainder." },
  },
  "ml-kalman-filter": {
    id: "ml-kalman-filter",
    aliases: [],
    tagline: "Predict where the target should be, then correct toward the sensor by exactly how much you trust it — the Kalman gain is that trust, computed optimally.",
    intuition: [
      "A Kalman filter tracks a hidden state (position + velocity) from noisy measurements. Each step has two phases. Predict: propagate the state through the motion model (position += velocity), and grow the uncertainty covariance P because motion is imperfect (process noise Q). Update: compare the sensor reading with the prediction (the innovation), and shift the estimate toward the reading by the Kalman gain K = P/(P+R), where R is sensor noise variance.",
      "K is the trust dial, but computed, not guessed: uncertain prediction (large P) or precise sensor (small R) → K near 1, follow the sensor. Confident prediction or noisy sensor → K near 0, coast on the model. In the viz, default R=4, Q=0.5 settles K ≈ 0.45 and estimate RMSE 0.91 against raw sensor RMSE 2.53. Trust the sensor too much (R=0.5, K≈0.71) and the estimate chases noise, RMSE 1.52; trust the model too much and it lags real turns.",
      "For linear-Gaussian systems the Kalman filter is provably the optimal estimator — it is Bayesian inference where everything stays Gaussian, so mean + covariance are sufficient statistics. Nonlinear motion/sensors need extensions: Extended KF (linearize with Jacobians), Unscented KF (sigma points), or particle filters (full Monte Carlo). GPS/INS fusion, robotics, tracking and even pairs-trading hedge ratios run on this predict-update loop.",
    ],
    dryRun: [
      "State x = [position, velocity], P = uncertainty. Start x = [0, 0.8], P = diag(4, 1).",
      "Predict: position ← 0 + 0.8 = 0.8; P grows by Q (motion may have changed).",
      "Sensor reads 2.9 (truth ≈ 1.0, noise +1.9). Innovation = 2.9 − 0.8 = 2.1.",
      "Gain K = P_pos/(P_pos + R) ≈ 0.45 → position ← 0.8 + 0.45×2.1 ≈ 1.75. Velocity also nudges up via its covariance with position.",
      "Repeat 40 steps: estimate RMSE 0.91 vs sensor 2.53. The filter averages noise away while still following real turns, because Q keeps P — and therefore K — from collapsing to zero.",
    ],
    math: [
      "Predict: x̂ = F·x̂,  P = F·P·Fᵀ + Q  (F = motion model)",
      "Gain: K = P·Hᵀ / (H·P·Hᵀ + R)  (H = measurement model; scalar case K = P/(P+R))",
      "Update: x̂ ← x̂ + K·(z − H·x̂),  P ← (I − K·H)·P",
      "Optimal (minimum MSE) for linear-Gaussian state-space models",
    ],
    code: `import numpy as np

F = np.array([[1, 1], [0, 1]])       # constant-velocity motion
H = np.array([[1, 0]])               # sensor sees position only
Q = np.diag([0.5, 0.05]); R = np.array([[4.0]])
x = np.array([0.0, 0.8]); P = np.diag([4.0, 1.0])

for z in measurements:
    x = F @ x;  P = F @ P @ F.T + Q                 # predict
    K = P @ H.T / (H @ P @ H.T + R)                 # gain
    x = x + (K @ (z - H @ x)).ravel()               # update
    P = (np.eye(2) - K @ H) @ P`,
    example: "Phone location: GPS gives noisy absolute position (R large in a city canyon), accelerometer/gyroscope give smooth relative motion (small Q short-term, drifting long-term). The Kalman filter fuses them — smooth trajectory, no teleporting blue dot — and the same code lands rockets and tracks aircraft.",
    mistakes: [
      "Setting Q=0 ('my motion model is exact'): P collapses, K→0, filter ignores all future sensors and diverges from reality at the first turn.",
      "Tuning R/Q by vibes instead of measuring sensor noise and motion variability — the ratio Q/R is what sets steady-state K.",
      "Using vanilla KF on strongly nonlinear systems (angle wrapping, range-only sensors) — use EKF/UKF/particle filter.",
      "Forgetting the velocity/state cross-covariance: position innovations should also correct velocity, or turns are tracked late.",
    ],
    interview: [
      { q: "Kalman filter vs moving average smoothing?", a: "A moving average weights past readings equally and lags turns; it has no motion model. KF predicts with dynamics, weights by computed uncertainty, estimates unmeasured state (velocity), and is optimal for linear-Gaussian systems." },
      { q: "What do Q and R represent, and what happens if R is set far too small?", a: "Q = process/motion noise covariance, R = measurement noise covariance. R too small → K near 1 → estimate copies sensor noise, jittery and worse than truth. The Q/R ratio sets the trust balance." },
    ],
    quiz: { q: "Sensor becomes much noisier (R increases). The Kalman gain K will…", options: ["Increase toward 1", "Decrease — trust the motion model more", "Stay the same", "Become negative"], answer: 1, why: "K = P/(P+R): larger R shrinks K, so updates move less toward each noisy reading and the prediction carries more weight." },
  },
  "ml-dynamic-time-warping-dtw": {
    id: "ml-dynamic-time-warping-dtw",
    aliases: [],
    tagline: "Same shape, different speed: DTW warps time to align two series before measuring distance, where Euclidean just compares step i with step i.",
    intuition: [
      "Euclidean distance assumes both series are synchronized: point i vs point i. Real signals rarely are — the same word spoken slower, the same gesture performed lazily, the same ECG at a different heart rate. In the viz, series B is series A delayed by 3 steps with slight amplitude change; Euclidean (after resampling to equal length) calls them very different: 9.82.",
      "Dynamic Time Warping finds the cheapest alignment between the two series via dynamic programming: D(i,j) = |aᵢ − bⱼ| + min(D(i−1,j), D(i,j−1), D(i−1,j−1)). The three predecessors allow stretching (one A point matches several B points), compressing, or advancing together — always monotone, never crossing. Backtracking from D(n,m) gives the warping path drawn in the viz. DTW distance at delay 3 is 4.50, barely above the zero-delay 3.90: the shape matches, only amplitude/noise differs.",
      "DTW is the classic distance for speech recognition (pre-HMM), gesture/signature matching, ECG and activity recognition, and as a k-NN distance for time-series classification. Its costs: O(n·m) time/memory, sensitivity to outliers and amplitude scale (usually z-normalize first), and pathological warping where one point matches a huge stretch — constrained with Sakoe-Chiba bands or slope penalties. FastDTW and lower-bounding (LB_Keogh) make it practical at scale.",
    ],
    dryRun: [
      "A = [0,1,3,6,9,10,9,6,3,1,0,0] (peak at step 5). B = same shape delayed 3 steps, length 15, peak at step 8.",
      "Euclidean after resampling B to 12 points: peaks misalign by 3 steps → distance 9.82, 'different series'.",
      "DTW DP fills the 12×15 cost grid; the optimal path holds A₀ matched to B₀..B₃ (all ≈0, near-zero cost), then advances diagonally through the peaks together.",
      "DTW distance = 4.50 total absolute deviation along the path — mostly the 0.95 amplitude scaling, not the delay.",
      "Delay 0 check: DTW 3.90, Euclidean 1.31. DTW's advantage appears exactly when timing differs; when synchronized, Euclidean is fine and cheaper.",
    ],
    math: [
      "D(i,j) = |aᵢ − bⱼ| + min{ D(i−1,j), D(i,j−1), D(i−1,j−1) }",
      "DTW distance = D(n,m); path recovered by backtracking",
      "Constraints: monotone, continuous, endpoints matched",
      "Complexity O(n·m); Sakoe-Chiba band |i−j| ≤ w reduces to O(w·n)",
    ],
    code: `import numpy as np

def dtw(a, b):
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(a[i - 1] - b[j - 1])
            D[i, j] = cost + min(D[i-1, j], D[i, j-1], D[i-1, j-1])
    return D[n, m]

# pip install dtaidistance  -> fast C implementation with windowing
from dtaidistance import dtw as fast_dtw
print(fast_dtw.distance(a, b, window=5))`,
    example: "Wake-word / gesture unlock: the reference gesture takes 1.2s, the user performs it in 1.8s on a tired evening. Euclidean rejects it; DTW aligns the stretched middle section and accepts — same shape, different tempo. The same logic classifies ECG beats across heart rates.",
    mistakes: [
      "Comparing raw amplitudes without z-normalization: DTW then measures scale difference, not shape.",
      "Unconstrained warping on long series: pathological many-to-one matches and O(n·m) blowup — add a warping window.",
      "Using DTW distance as if it were a metric for indexing: it violates the triangle inequality; use lower bounds (LB_Keogh) for search pruning.",
      "Forgetting endpoints must match: series with different starts/ends need subsequence DTW variants.",
    ],
    interview: [
      { q: "DTW vs Euclidean for time-series k-NN?", a: "DTW handles phase/speed differences and unequal lengths, usually far more accurate for shape-based classes; Euclidean is O(n), indexable, and fine when series are synchronized. DTW needs normalization, windowing and lower-bounding to scale." },
      { q: "How do you speed up DTW search over a large database?", a: "Lower-bounding envelopes (LB_Keogh) prune most candidates cheaply, Sakoe-Chiba band limits the DP grid, FastDTW approximates in linear time, and z-normalization + early abandoning cut constants." },
    ],
    quiz: { q: "Two identical waveforms, one stretched 2× in time. DTW distance vs Euclidean?", options: ["Both large", "DTW near zero, Euclidean large", "DTW large, Euclidean near zero", "Both near zero"], answer: 1, why: "DTW aligns the stretched sections many-to-one at near-zero cost; Euclidean compares misaligned time steps and sees a big difference." },
  },
  "ml-fourier-features-seasonality": {
    id: "ml-fourier-features-seasonality",
    aliases: [],
    tagline: "Seasonality is a sum of sine waves: a handful of sin/cos harmonic features replaces hundreds of calendar one-hots — smoothly.",
    intuition: [
      "Any repeating pattern can be built from sine/cosine waves at multiples of the base frequency (Fourier's theorem). For period P (24 hours, 7 days, 365.25 days), harmonic k contributes two features: sin(2πkt/P) and cos(2πkt/P). A linear model on 2K such features can represent any smooth seasonal shape with K harmonics — the viz reconstructs an hourly demand curve (morning ramp, lunch dip, evening peak) from its DFT coefficients: amplitudes 18, 9, 5, 2.5 for harmonics 1–4.",
      "K is the capacity dial. K=1 is a pure daily sine: RMSE 7.49, it cannot make a double peak. K=2 adds the 12-hour wave: RMSE 3.95. K=4 reconstructs this pattern exactly (it was built from 4 harmonics). In real data, K=3–10 for yearly seasonality (Prophet's default is 10) replaces 365 day-of-year one-hots with 6–20 features that share strength across neighboring days, extrapolate to future years, and cannot memorize one weird Tuesday.",
      "Fourier features slot into any model — linear regression, gradient boosting, neural nets — as ordinary numeric columns computed from the timestamp. Multiple periods stack: daily (P=24) + weekly (P=7) + yearly (P=365.25) harmonics together. The failure mode mirrors polynomial degree: too many harmonics fit noise (a spike for every holiday), too few flatten real structure. Validate K by time-based CV, and add explicit holiday/event indicators for one-off effects Fourier cannot express.",
    ],
    dryRun: [
      "Target: hourly demand, mean 50, built from harmonics with amplitudes 18 (24h), 9 (12h), 5 (8h), 2.5 (6h).",
      "DFT of the 24 hourly values recovers exactly those amplitudes — the bar chart in the viz.",
      "K=0 (mean only): RMSE 14.77. K=1: 7.49. K=2: 3.95. K=3: 1.77. K=4: 0.00.",
      "Feature count at K=4: 2×4 = 8 sin/cos columns (+ intercept) vs 24 hour one-hots — and the 8 generalize to unseen days.",
      "Yearly analogue: K=10 → 20 features instead of 365 day-of-year dummies, smooth across New Year boundary (Dec 31 ≈ Jan 1).",
    ],
    math: [
      "Features for harmonic k, period P: sin(2πkt/P), cos(2πkt/P), k = 1..K",
      "Seasonal(t) = Σₖ [aₖ·sin(2πkt/P) + bₖ·cos(2πkt/P)]",
      "Amplitude of harmonic k = √(aₖ² + bₖ²); phase = atan2(bₖ, aₖ)",
      "2K features replace P one-hot columns; K controls smoothness",
    ],
    code: `import numpy as np

def fourier_features(t, period, K):
    cols = []
    for k in range(1, K + 1):
        cols.append(np.sin(2 * np.pi * k * t / period))
        cols.append(np.cos(2 * np.pi * k * t / period))
    return np.column_stack(cols)

# hourly data: daily + weekly seasonality
X = np.hstack([fourier_features(hours, 24, K=4),
               fourier_features(days, 7, K=3)])
model.fit(np.hstack([X, other_features]), y)`,
    example: "Electricity load forecasting: demand has daily (evening peak), weekly (weekend dip) and yearly (summer AC) cycles. Fourier features for all three periods + temperature feed a gradient boosting model — smooth seasonal curves that extrapolate years ahead, where day-of-year one-hots would need every future date seen in training.",
    mistakes: [
      "Using integer hour/day as a numeric feature: the model sees 23 and 0 as far apart; sin/cos wrap the circle correctly.",
      "Too many harmonics: K=50 for yearly seasonality memorizes noise and specific dates — validate K, prefer smoothness.",
      "Expecting Fourier to capture holidays/events: Diwali/Eid/Christmas move or spike; add explicit event indicators.",
      "One period only when several exist: daily + weekly + yearly patterns need separate harmonic sets.",
    ],
    interview: [
      { q: "Fourier features vs one-hot day-of-year?", a: "Fourier: 2K smooth features, shares strength across nearby days, extrapolates, no discontinuity at year boundary. One-hot: 365 parameters, each day independent, memorizes noise, cannot handle unseen dates gracefully. One-hot only wins with huge data and truly idiosyncratic days." },
      { q: "Why sin AND cos for each harmonic?", a: "Sin alone fixes the phase (peak at a fixed time). The sin/cos pair spans all phases: a·sin + b·cos = A·sin(θ+φ) for any amplitude A and phase φ, so the model can place the peak anywhere." },
    ],
    quiz: { q: "Yearly seasonality with K=10 harmonics needs how many features?", options: ["10", "20", "365", "2"], answer: 1, why: "Each harmonic contributes a sin and a cos feature: 2K = 20, replacing 365 day-of-year one-hots." },
  },
  "ml-change-point-detection-cusum": {
    id: "ml-change-point-detection-cusum",
    aliases: [],
    tagline: "Accumulate small deviations until they prove the process changed: CUSUM alarms on mean shifts long before any single point looks extreme.",
    intuition: [
      "A process mean shifts from 10 to 14 at t=30, but noise (sd ≈ 1.5) means individual points overlap heavily — no single observation screams 'change'. Change point detection asks when the generating distribution changed, either online (alarm as soon as possible: monitoring, fraud, sensor faults) or offline (find the most likely split point in recorded data).",
      "CUSUM (cumulative sum) is the classic online detector: Sₜ = max(0, Sₜ₋₁ + xₜ − μ₀ − k). The allowance k (here 0.5, half the smallest shift worth detecting) makes increments average negative while in-control, so S hugs zero and resets. After a +4 shift, increments average +3.5 and S rockets through threshold h=5 in 1–2 steps (viz alarm at t=31). A small +2 shift with h=8 takes until t=35. That delay-vs-false-alarm tradeoff, tuned via h and k, is the whole engineering problem — CUSUM is provably optimal (minimax detection delay) for iid mean shifts.",
      "Offline, the scan statistic tries every candidate τ, fits separate means before/after, and picks the split minimizing total SSE (equivalently maximizing likelihood) — the viz recovers τ=30 exactly. Real systems extend this: binary segmentation / PELT for multiple change points, EWMA charts, Bayesian online change point detection for run-length posteriors, and drift detectors (ADWIN, Page-Hinkley) in ML monitoring. The same math watches model performance: alarm when error-rate CUSUM crosses h, then retrain.",
    ],
    dryRun: [
      "In-control mean μ₀=10, allowance k=0.5, threshold h=5. Before t=30, xₜ − 10.5 averages −0.5, so S stays pinned near 0.",
      "t=30: x ≈ 14.9 → S = 0 + 14.9 − 10.5 = 4.4. t=31: x ≈ 13.2 → S = 4.4 + 2.7 = 7.1 > 5 → alarm, delay 1.",
      "Shift only +2 (mean 12): increments average +1.5; h=5 alarms at t=33, h=8 at t=35. Smaller shifts need more evidence — unavoidable.",
      "Offline scan: SSE(τ) minimized at τ=30; means before/after = 10.02 / 13.98, recovering the true shift.",
      "False-alarm side: with h=2, ordinary noise runs can push S over threshold pre-shift — average run length (ARL) is how h is chosen in practice.",
    ],
    math: [
      "CUSUM: Sₜ = max(0, Sₜ₋₁ + xₜ − μ₀ − k); alarm when Sₜ > h",
      "k = δ/2 where δ = smallest mean shift worth detecting",
      "Offline scan: τ* = argmin_τ [ SSE(x₁..x_τ) + SSE(x_τ₊₁..xₙ) ]",
      "Tradeoff: detection delay vs average run length to false alarm (ARL₀)",
    ],
    code: `def cusum(x, mu0=10.0, k=0.5, h=5.0):
    S = 0.0
    for t, v in enumerate(x):
        S = max(0.0, S + v - mu0 - k)
        if S > h:
            return t          # alarm: change detected at t
    return None

# Offline: most likely single change point
import numpy as np
def scan_tau(x):
    best, best_sse = None, np.inf
    for tau in range(5, len(x) - 5):
        sse = ((x[:tau] - x[:tau].mean())**2).sum() + ((x[tau:] - x[tau:].mean())**2).sum()
        if sse < best_sse: best, best_sse = tau, sse
    return best`,
    example: "ML model monitoring: daily error rate baseline 4%. A data pipeline bug shifts it to 6% — invisible day to day, but CUSUM on daily errors crosses h within days and pages the team, instead of a monthly review discovering a month of degraded predictions. Same detector watches manufacturing tolerances, server latency, and fraud rates.",
    mistakes: [
      "Thresholding single points (x > μ+3σ): misses small persistent shifts entirely; CUSUM accumulates the evidence single points can't provide.",
      "Setting h by gut feel: choose from desired false-alarm rate (ARL₀) via simulation on in-control data.",
      "Forgetting seasonality/trend in the monitored series: CUSUM on raw seasonal data alarms every December. Monitor residuals.",
      "One-sided CUSUM when shifts can go both ways: run upper and lower CUSUMs in parallel.",
    ],
    interview: [
      { q: "CUSUM vs EWMA control charts?", a: "Both accumulate evidence. CUSUM is optimal for sustained step shifts of known size; EWMA (exponentially weighted average) is simpler to tune and handles gradual drifts and varying shift sizes gracefully. Page-Hinkley is CUSUM's ML-monitoring cousin." },
      { q: "How is this different from anomaly detection?", a: "Anomaly detection flags individual unusual points; change point detection flags a persistent change in the distribution itself. A shift of +0.5σ contains no anomalous points yet is a real change CUSUM catches." },
    ],
    quiz: { q: "In CUSUM, raising threshold h will generally…", options: ["Detect faster with more false alarms", "Detect slower with fewer false alarms", "Have no effect", "Reset S to zero"], answer: 1, why: "More accumulated evidence is required to alarm: longer detection delay, but noise runs rarely reach the higher bar — the core tradeoff." },
  },

  "ai-beam-search": {
    id: "ai-beam-search",
    aliases: [],
    tagline: "Greedy grabs the best next token and can walk into a dead end; beam search keeps the top-B partial sequences alive and picks the best complete one.",
    intuition: [
      "Decoding turns per-token probabilities into a sequence. Greedy decoding (beam width 1) picks the most probable token at each step — locally optimal, globally shortsighted. In the viz toy LM, 'I' (55%) beats 'We' (45%), but 'I' leads to weak continuations (am 50%, happy 40%) for a total sequence probability of 0.110, while 'We are happy' totals 0.45×0.95×0.9 = 0.385. Greedy can never recover, because it discarded 'We' at step 1.",
      "Beam search keeps the B highest-scoring partial hypotheses (by cumulative log-probability) at each step, expands each with candidate next tokens, and prunes back to B. Width 2 already rescues the viz example; translation systems historically used B=4–10. Finished hypotheses (EOS emitted) are collected and finally ranked — usually with length penalty, score = log P / length^α, because raw log-probability always favors short sequences (each extra token multiplies by <1).",
      "Beam search maximizes sequence probability, which is exactly right when there's one correct output (translation, summarization, ASR, code with tests) and wrong for open-ended generation: the most probable text is bland, generic and repetitive ('I don't know' loops), a known pathology — the model probability ≠ human preference. Chat models therefore sample (temperature/top-p); beam search survives in constrained, verifiable decoding and as the search inside Tree-of-Thoughts/PRM-guided reasoning.",
    ],
    dryRun: [
      "Step 1: candidates I (0.55), We (0.45). Greedy keeps only I; beam-2 keeps both.",
      "Step 2: I am (0.275), I was (0.165), We are (0.4275), We were (0.0225). Beam-2 keeps We are, I am.",
      "Step 3: We are happy (0.385), I am happy (0.110), I am here (0.096), We are here (0.043).",
      "Winner: 'We are happy' at 0.385 vs greedy's 'I am happy' at 0.110 — 3.5× the probability, found by keeping one extra hypothesis.",
      "Length penalty α: score = ln P / len^α. Without it, a 2-token finished hypothesis often beats a better 10-token one purely by multiplying fewer fractions.",
    ],
    math: [
      "Hypothesis score: Σₜ log P(tokenₜ | prefix) — sum of log-probs",
      "Each step: expand B hypotheses × vocab, keep top B by score",
      "Length-normalized final score: log P / length^α (α ≈ 0.6–1.0, GNMT-style)",
      "Cost: B× the KV-cache memory and compute of greedy (shared prefixes help)",
    ],
    code: `# Hugging Face generate() with beam search
output = model.generate(
    input_ids,
    num_beams=5,              # beam width B
    length_penalty=0.8,       # alpha: >1 favors longer, <1 shorter
    early_stopping=True,
    no_repeat_ngram_size=3,   # fight repetition loops
    max_new_tokens=128,
)
# Greedy = num_beams=1. Sampling = do_sample=True, temperature/top_p.`,
    example: "Machine translation 'The animal didn't cross the street because it was tired': greedy might commit to a locally frequent word that forces a wrong gender/pronoun later; beam search keeps both readings alive until the disambiguating token arrives, then the globally coherent translation wins. Whisper/ASR decoding uses beams the same way over transcripts.",
    mistakes: [
      "Using beam search for chat/creative writing: highest-probability text is repetitive and dull; sample instead.",
      "No length penalty: outputs truncate early because short sequences win on raw log-probability.",
      "Wider beam always better: beyond ~5, gains flatten, latency/memory grow linearly, and outputs get even more generic (beam search curse).",
      "Comparing hypotheses of different lengths mid-search without normalization — finished vs unfinished handling matters.",
    ],
    interview: [
      { q: "Beam search vs sampling: when each?", a: "Beam: one correct answer exists and probability correlates with quality (translation, ASR, summarization, structured extraction). Sampling: open-ended generation where diversity and human-like variability matter (chat, stories, brainstorming) — top-p/temperature." },
      { q: "Why does beam search produce repetition?", a: "Generic high-probability phrases ('I don't know what to say') form probability attractors; once in a loop, repeating tokens is locally most probable, and beam keeps the loop because its cumulative score stays high. Repetition penalties / no-repeat-ngram are band-aids." },
    ],
    quiz: { q: "Beam width 1 is equivalent to…", options: ["Top-p sampling", "Greedy decoding", "Temperature 1 sampling", "Best-of-N"], answer: 1, why: "Keeping only the single best hypothesis each step is exactly greedy argmax decoding." },
  },
  "ai-multi-token-prediction-medusa": {
    id: "ai-multi-token-prediction-medusa",
    aliases: [],
    tagline: "Extra heads guess tokens +2, +3, +4 in the same forward pass; the base model verifies the whole tree at once — more tokens per pass, same quality.",
    intuition: [
      "Autoregressive decoding emits one token per forward pass, and each pass is memory-bandwidth bound: loading billions of weights to produce a single token. Multi-token prediction (Medusa, 2024) attaches extra lightweight heads to the final hidden state; head k predicts the token k+1 positions ahead. One pass now proposes a whole tree of candidate continuations (top candidates per head, combined via tree attention so candidates don't contaminate each other).",
      "The base model then verifies all candidates in a single pass: walk down the tree accepting tokens that match what the base model would have produced (typical acceptance in Medusa, exact rejection sampling in speculative decoding). Accepted prefix + one bonus token from the verification pass are emitted. Expected tokens per pass = 1 + a₁ + a₁a₂ + a₁a₂a₃ + …, where aᵢ is head i's acceptance rate — each extra token requires every head before it to be right, so returns diminish fast. Viz defaults (75% first-head acceptance, 4 heads): ≈2.79 tokens/pass.",
      "Medusa heads are trained with the base model frozen (or lightly fine-tuned), on the model's own generations, making it a drop-in speedup (~2.2–3.6× reported) without a separate draft model. It sits in the speculative family: draft-model speculation, EAGLE (feature-level drafting), and multi-token prediction as a pretraining objective (Meta, DeepSeek-V3) where extra heads also improve the base model's representations. The limit is acceptance: unpredictable text (creative, high-temperature) rejects most guesses and speedup evaporates.",
    ],
    dryRun: [
      "Prompt: 'The capital of France is'. Base head: 'Paris'. Head+2: '.', head+3: 'It', head+4: 'is', head+5: 'the'.",
      "Verification pass scores the candidate tree; suppose 'Paris . It' all match base-model choices, 'is' doesn't.",
      "Emit accepted 'Paris . It' + bonus token sampled at the rejection point = 4 tokens from 2 forward passes instead of 4.",
      "Expectation at acceptance 0.75, 0.69, 0.63, 0.58: 1 + 0.75 + 0.52 + 0.33 + 0.19 ≈ 2.79 tokens/pass.",
      "At 60% acceptance: ≈2.18. At 90%: ≈3.61. Acceptance rate, not head count, is the lever.",
    ],
    math: [
      "E[tokens/pass] = 1 + Σₖ Πᵢ₌₁ᵏ aᵢ  (aᵢ = head i acceptance rate)",
      "Tree attention: candidate paths attend only to their own ancestors",
      "Verification keeps output distribution (near-)identical to base model",
      "Speedup bounded by acceptance; verify pass costs ≈ 1 normal pass",
    ],
    code: `# Medusa-style inference sketch (heads trained on frozen base model)
hidden = base_model(prompt)                    # one forward pass
candidates = [head(hidden) for head in medusa_heads]   # top-k per head
tree = build_candidate_tree(candidates)        # paths via tree attention
logits = base_model.verify(tree)               # one pass scores all paths
accepted = longest_accepted_prefix(logits, tree)
emit(accepted + [bonus_token])                 # several tokens, 2 passes`,
    example: "Code completion and structured generation are highly predictable — closing brackets, boilerplate, JSON keys — so acceptance rates run 80%+ and Medusa/speculative decoding gives near-3× latency cuts in production serving (vLLM, TensorRT-LLM). The same setup on open-ended poetry at temperature 1.2 accepts little and gains almost nothing.",
    mistakes: [
      "Expecting speedup at high temperature: sampling randomness destroys acceptance; speculation loves greedy/low-temp decoding.",
      "Adding many heads: head +6 acceptance is low and gated behind all previous heads; tree size and verify cost grow for crumbs.",
      "Thinking quality drops: verification by the base model means rejected guesses never reach the user (exactness depends on acceptance rule).",
      "Confusing with parallel decoding that emits all heads unverified — that does change (and usually degrade) output.",
    ],
    interview: [
      { q: "Medusa vs speculative decoding with a draft model?", a: "Same verify-and-accept idea. Draft model: separate small LM proposes tokens, no base-model surgery, but draft quality/latency tradeoffs. Medusa: extra heads on the base model itself, one pass proposes the tree, heads need training on base generations. EAGLE drafts at feature level for higher acceptance." },
      { q: "Why does verification cost only ~one pass for many candidates?", a: "Decode is memory-bandwidth bound: weights are loaded once and can score many positions/candidate paths in parallel (tree attention mask) for little extra time, whereas generating sequentially reloads weights per token." },
    ],
    quiz: { q: "Head acceptance rates 0.8, 0.7, 0.6. Expected tokens per pass ≈", options: ["1.8", "2.7", "3.1", "4.0"], answer: 1, why: "1 + 0.8 + 0.8·0.7 + 0.8·0.7·0.6 = 1 + 0.8 + 0.56 + 0.336 ≈ 2.70 (including the bonus token)." },
  },
  "ai-prompt-caching-prefix-reuse": {
    id: "ai-prompt-caching-prefix-reuse",
    aliases: [],
    tagline: "Identical prompt prefix = identical KV cache: reuse it instead of recomputing prefill, and long system prompts stop costing full price every request.",
    intuition: [
      "Prefill — computing KV vectors for every prompt token — dominates time-to-first-token and input-token cost for long prompts. But most production prompts share a huge static prefix: system instructions, tool definitions, few-shot examples, a document corpus. Prompt caching stores the KV cache for a prefix (keyed by exact token sequence) and reuses it across requests; only the unique suffix is prefilled.",
      "Viz defaults: 8,000-token prompt, 75% shared prefix. TTFT falls 400ms → 110ms; at cached-input pricing of 10% (typical: Anthropic/OpenAI cached tokens billed ~10–25% of normal), cost per 1,000 requests falls $24.00 → $7.80. The savings scale with prefix share and request volume — agents with 20k-token system+tools prompts and short user turns are the extreme case, where caching is the difference between viable and absurd unit economics.",
      "The catch is exactness and structure. Cache keys are prefix-exact: one changed character at position 100 invalidates reuse from there on, so prompt architecture matters — static content first (system, tools, docs), volatile content last (user message, timestamps, IDs). Caches have TTLs (minutes) and minimum lengths (~1k tokens), and multi-turn chat naturally reuses the growing conversation prefix each turn. Self-hosted stacks (vLLM prefix caching, SGLang RadixAttention) do the same with block-hash KV sharing.",
    ],
    dryRun: [
      "Prompt: 6,000-token system+tools+docs prefix + 2,000-token user-specific suffix = 8,000 tokens.",
      "No cache: prefill 8,000 tokens ≈ 400ms TTFT; input cost at $3/1M = $0.024/request.",
      "Cache hit: reuse 6,000 prefix KVs, prefill only 2,000 suffix ≈ 110ms; cost = 2,000×$3 + 6,000×$0.30 per 1M = $0.0078/request.",
      "Per 1,000 requests: $24.00 → $7.80 (67% saved), TTFT −72%.",
      "Anti-pattern: putting 'Current time: …' at the top of the system prompt changes token ~20 every request → prefix match dies → 0% hits, full price forever.",
    ],
    math: [
      "TTFT ≈ suffix_tokens × prefill_ms_per_token + cache_lookup",
      "Cost = suffix × p_in + prefix × p_cached,  p_cached ≈ 0.1 × p_in",
      "Savings fraction ≈ prefix_share × (1 − p_cached/p_in) for cost",
      "Hit requires byte-identical prefix; TTL minutes-scale; min prefix ~1k tokens",
    ],
    code: `# Anthropic-style explicit cache breakpoint
response = client.messages.create(
    model="claude-sonnet-4-5",
    system=[{
        "type": "text",
        "text": LONG_SYSTEM_PROMPT_AND_DOCS,      # static prefix
        "cache_control": {"type": "ephemeral"},   # cache up to here
    }],
    messages=[{"role": "user", "content": user_question}],  # volatile last
)
# response.usage.cache_read_input_tokens -> billed at ~10%
# OpenAI: automatic prefix caching; vLLM: --enable-prefix-caching`,
    example: "A support agent with 15k tokens of product docs + tools in every prompt, 50k requests/day: uncached input cost dominates the bill and TTFT annoys users. Prefix caching cuts both by ~70–90% with zero quality change — the KVs are mathematically identical to recomputing them.",
    mistakes: [
      "Volatile content early in the prompt (timestamps, user names, random IDs) silently killing every cache hit.",
      "Expecting hits across different models/tokenizers or after prompt edits — cache is keyed to exact tokens on one model.",
      "Caching short prompts below the minimum length, or assuming infinite TTL: idle prefixes expire in minutes.",
      "Reordering few-shot examples per request (e.g. retrieved examples first): put retrieved/dynamic blocks after the static prefix.",
    ],
    interview: [
      { q: "Prompt caching vs KV cache — same thing?", a: "KV cache is per-request: past tokens' K/V reused across decode steps. Prompt/prefix caching persists that KV across requests sharing an identical prefix. Same tensors, longer lifetime, keyed by prefix hash." },
      { q: "How do you structure an agent prompt for cache hits?", a: "Static first: system instructions, tool schemas, stable docs/few-shot; then semi-static (conversation history grows append-only); volatile last (current user turn, timestamps, retrieved chunks). Never mutate earlier turns." },
    ],
    quiz: { q: "Cache hit rate is 0% despite identical system prompt. Most likely cause?", options: ["Prompt too long", "A timestamp/user-id near the start changes the prefix every request", "Temperature too high", "Too many output tokens"], answer: 1, why: "Prefix matching is exact and positional: any early difference invalidates reuse of everything after it." },
  },
  "ai-context-compression": {
    id: "ai-context-compression",
    aliases: [],
    tagline: "Prompts are full of predictable filler: score each token's importance with a small model, drop the dead weight, keep the meaning — LLMLingua-style.",
    intuition: [
      "Long prompts cost money and latency linearly, and bury the signal ('lost in the middle'). Context compression prunes tokens that contribute little: LLMLingua (Microsoft, 2023) uses a small LM (GPT-2/LLaMA-7B) to estimate each token's importance via perplexity — tokens the small model predicts easily are redundant — then keeps a budget of the most important tokens, preserving order. The result reads like broken telegram English to humans; the target LLM barely notices.",
      "Importance is concentrated: in the viz prompt, keeping 50% of tokens retains 75% of total importance score; 75% of tokens retains 96%. LLMLingua reports up to 20× compression on some benchmarks with small quality loss, and LLMLingua-2 trains a token-classification compressor for speed and faithfulness. Gains compound: fewer input tokens = lower cost, faster prefill, and sometimes better answers because distracting filler is gone.",
      "Compression is lossy and task-dependent. Numbers, names, negations, code syntax and exact quotes are fragile — a token can be predictable yet critical ('not' before 'eligible'). Production use protects entities/numbers, compresses instructions and retrieved context more aggressively than the question, and validates quality on the real task at the chosen ratio. Alternatives: summarization (abstractive, slower, hallucination risk), retrieval trimming, and prompt caching (lossless but only for shared prefixes) — they compose.",
    ],
    dryRun: [
      "Prompt (28 tokens): 'Please summarize the following quarterly sales report for the leadership team and highlight revenue growth churn risks and next quarter forecast in three bullet points with numbers only'.",
      "Importance scores: content words 0.8–0.95 (summarize, sales, revenue, churn…), filler 0.05–0.3 (the, for, following, please).",
      "Keep 50% (14 tokens): 'summarize quarterly sales report leadership highlight revenue growth churn risks quarter forecast bullet points numbers' — 75% of importance retained, fully actionable.",
      "Keep 25% (7 tokens): only 41% importance retained — 'summarize sales revenue growth churn forecast numbers' loses format/constraints; quality risk climbs.",
      "Cost/latency scale with kept tokens: 50% keep ≈ 50% input cost and prefill time for this prompt.",
    ],
    math: [
      "Importance(token) ≈ perplexity contribution under a small LM (surprising = important)",
      "Keep top-τ fraction by importance, preserve original order",
      "Compression ratio = original_tokens / kept_tokens (2× at 50% keep)",
      "Quality vs ratio: flat then cliff — find the knee per task by validation",
    ],
    code: `from llmlingua import PromptCompressor

compressor = PromptCompressor(model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank")
result = compressor.compress_prompt(
    context=[long_document],
    instruction="Summarize the quarterly sales report.",
    question=user_question,
    target_token=500,          # budget for compressed context
    force_tokens=["\\n", "?", "revenue", "churn"],  # protect critical tokens
)
compressed = result["compressed_prompt"]   # send this to the big LLM`,
    example: "RAG over long contracts: retrieved chunks total 12k tokens, most of it boilerplate. Compressing context 4× before the LLM call cuts input cost ~75% and TTFT similarly, with answer quality validated unchanged on the eval set — while clause numbers and party names are force-kept.",
    mistakes: [
      "Compressing the question/instructions as aggressively as bulk context: constraints ('only', 'not', 'three') are few tokens but load-bearing.",
      "Blindly trusting the ratio from a paper: the quality cliff location is task-specific; measure on your evals.",
      "Compressing code or exact-quote tasks: syntax and verbatim text don't survive token dropping.",
      "Forgetting compressor latency/cost: a slow compressor can eat the savings on short prompts.",
    ],
    interview: [
      { q: "LLMLingua vs summarization for context reduction?", a: "LLMLingua is extractive token pruning: fast, no new text invented, preserves exact terms/numbers that survive. Summarization is abstractive: better compression of narrative, but slower, can hallucinate, and loses exact values. Pruning for RAG context, summarization for conversation history." },
      { q: "Why does dropping half the tokens barely hurt quality?", a: "Natural language is redundant: function words and predictable phrasing carry little information (low surprisal). The LLM reconstructs grammar from content words; importance scoring keeps exactly the high-information tokens." },
    ],
    quiz: { q: "LLMLingua decides which tokens to drop mainly by…", options: ["Token length", "Importance estimated from a small model's perplexity", "Alphabetical order", "Position in the prompt"], answer: 1, why: "Tokens a small LM finds predictable are redundant; surprising, high-information tokens are kept within the budget." },
  },
  "ai-grammar-constrained-decoding": {
    id: "ai-grammar-constrained-decoding",
    aliases: [],
    tagline: "Compile the schema into a finite-state machine and mask every token that would break it — valid JSON by construction, not by hope.",
    intuition: [
      "Ask an LLM for JSON and it usually complies — until it adds 'Sure!', drops quotes, or trails a comma, and your parser crashes in production. Grammar-constrained decoding removes the 'usually': the schema (JSON Schema, regex, EBNF grammar) compiles into a finite-state machine / pushdown automaton that knows, at every generation step, exactly which tokens can legally continue a valid document.",
      "At each step the decoder intersects the vocabulary with the FSM's allowed set and masks every other token's logit to −∞ before sampling; probabilities renormalize over survivors. In the viz, the raw model's favorites are 'Sure!', unquoted city, unquoted Paris — fluent and invalid. With masking on, those get probability exactly 0 and the model chooses among legal continuations: '\"city\"', '\"Paris\"', 21, '}'. The model still decides content — which city, what temperature — grammar only enforces shape.",
      "This is the machinery under OpenAI Structured Outputs, tool/function calling argument generation, and open-source engines (Outlines, XGrammar, llama.cpp GBNF grammars, vLLM guided decoding). Engineering details matter: token-level masking must handle tokens that span grammar boundaries (a token '\"city\":' contains quote+key+colon), so engines precompute token-to-grammar-state transitions; done well, overhead is small. Limits: grammar guarantees syntax/types, never truth — '\"temp\": 999' is valid JSON and wrong. Validate values semantically after parsing.",
    ],
    dryRun: [
      "Schema: {\"city\": string, \"temp\": number}. FSM start state: expect '{'. Raw logits favor 'Sure!' (2.6) over '{' (2.1).",
      "Masking: 'Sure!', 'The', '[' → −∞. Only '{' survives → probability 1.0. Output: {",
      "State expect key: 'city' unquoted (2.9) masked; '\"city\"' (2.4) vs '\"temp\"' (1.6) renormalize to ~69%/31% → pick '\"city\"'.",
      "State expect string value: Paris unquoted (3.1) masked; '\"Paris\"' picked. Then ',', '\"temp\"', ':', number state masks '\"21\"' and 'warm', picks 21, then '}'.",
      "Result: {\"city\": \"Paris\", \"temp\": 21} — parseable with probability 1, while every content choice was still the model's.",
    ],
    math: [
      "Allowed tokens at step t = { v : FSM(stateₜ, v) is a valid transition }",
      "Masked logits: logit(v) = −∞ for v ∉ allowed; softmax renormalizes over allowed",
      "P(invalid output) = 0 by construction (syntax/types only, not truth)",
      "Engines precompute token↔grammar transitions; per-step mask is a vocab-sized bitset",
    ],
    code: `# Outlines: schema-constrained generation with a local model
import outlines
from pydantic import BaseModel

class Weather(BaseModel):
    city: str
    temp: float

model = outlines.from_transformers(hf_model, tokenizer)
result = model("Weather in Paris?", Weather)   # always valid Weather JSON
print(result)  # {"city": "Paris", "temp": 21.0}

# Hosted APIs: response_format={"type": "json_schema", "strict": True}`,
    example: "Tool calling in agents: the model must emit {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}} for your code to execute. Grammar-constrained decoding over the tool schema eliminates malformed calls — the agent loop stops wasting turns on parse errors and retries, a top production reliability win.",
    mistakes: [
      "Believing valid JSON = correct answer: grammar enforces shape; values can still be hallucinated. Validate semantics.",
      "Over-constraining free text fields with tight regexes: the model forced into unnatural phrasing may produce worse content.",
      "Ignoring token-boundary effects in naive implementations: multi-character tokens crossing grammar states need proper transition precomputation.",
      "Prompt-only JSON begging ('respond ONLY with JSON') in production paths where a parse failure is costly — use constrained decoding where available.",
    ],
    interview: [
      { q: "How does constrained decoding guarantee schema validity?", a: "Schema compiles to an FSM/automaton; each step, tokens that cannot continue any valid completion are masked to −∞ before sampling. Every emitted token keeps at least one valid completion reachable, and EOS is only allowed in accepting states — so the final string must parse." },
      { q: "Grammar-constrained vs JSON mode vs prompting?", a: "Prompting: probabilistic compliance. JSON mode: guarantees parseable JSON, not your schema. Strict schema/grammar decoding: guarantees the exact shape/types/enums. Cost: engine support and small overhead; benefit: zero parse failures." },
    ],
    quiz: { q: "Grammar-constrained decoding guarantees the output…", options: ["Is factually correct", "Matches the schema's shape and types", "Is generated faster", "Uses fewer tokens"], answer: 1, why: "Masking enforces syntax and types by construction. Content truth remains the model's responsibility — validate values after parsing." },
  },
};
