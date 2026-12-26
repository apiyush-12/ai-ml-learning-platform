// Batch 23 interactive topics (5 ML forecasting, 5 AI advanced RAG).
import type { ConceptContent } from "./content";

export const CONTENT23: Record<string, ConceptContent> = {
  "ml-exponential-smoothing-holt-winters": {
    id: "ml-exponential-smoothing-holt-winters",
    aliases: [],
    tagline: "Level, trend and seasonality as three exponentially-weighted memories — recent data shouts, old data whispers.",
    intuition: [
      "Exponential smoothing forecasts from a weighted average where weights decay geometrically: ŷ = α·yₜ + α(1−α)·yₜ₋₁ + α(1−α)²·yₜ₋₂ + … With α=0.4, the latest observation gets 40% of the weight, the previous 24%, then 14% — no window to choose, and the whole state is one number (the level ℓ). Simple exponential smoothing (SES) handles level only; Holt added a trend state b; Holt-Winters added a seasonal index per period (12 for monthly, 4 for quarterly).",
      "Each state has its own smoothing constant: α for level, β for trend, γ for seasonality. Small values = long memory, stable but slow to adapt; large values = twitchy, tracks noise. Additive seasonality (seasonal index added) suits swings of constant size; multiplicative (index multiplies level) suits swings that grow with the level, like retail sales.",
      "In the viz, 16 quarters with a Q3 peak: at α=0.4, β=0.1, γ=0.3 the one-step RMSE is 1.16 and next year forecasts 55.9/62.6/70.7/62.4. Slide α to 0.9 and RMSE degrades to 1.57 — the level chases noise. These methods remain brutally hard to beat on short, seasonal business series, which is why they anchor forecasting benchmarks (and Prophet/ETS state-space models formalize them).",
    ],
    dryRun: [
      "SES warm-up: level ℓ₀=50, α=0.4. Observe y=60: ℓ₁ = 0.4×60 + 0.6×50 = 54. Next y=57: ℓ₂ = 0.4×57 + 0.6×54 = 55.2. Forecast = 55.2 for all future periods (flat — no trend/seasonality in SES).",
      "Viz series (quarterly): 42,48,55,47 | 45,51,59,50 | 48,55,63,54 | 52,59,68,58. Init: level = mean of year 1 = 48.0, trend = (51.25−48.0)/4 ≈ 0.81, seasonal indices = (−6, 0, +7, −1).",
      "First one-step forecast (t=5th quarter): ℓ+b+s₁ = 48.0+0.81−6 = 42.81 vs actual 45, error +2.19. Then each state updates toward the observation with its own α/β/γ.",
      "After 16 quarters at α=0.4, β=0.1, γ=0.3: level 60.4, trend +0.95/quarter, seasonal (−5.4, +0.4, +7.4, −1.8), one-step RMSE 1.16.",
      "Forecasts: Q1 = 60.4+0.95−5.4 = 55.9; Q3 (h=3) = 60.4+3×0.95+7.4 = 70.7. The seasonal shape is re-applied on top of the rising level — exactly the pattern in the data.",
    ],
    math: [
      "SES: ℓₜ = α·yₜ + (1−α)·ℓₜ₋₁;  forecast ŷₜ₊ₕ = ℓₜ",
      "Holt: ℓₜ = α·yₜ + (1−α)(ℓₜ₋₁+bₜ₋₁);  bₜ = β(ℓₜ−ℓₜ₋₁) + (1−β)bₜ₋₁;  ŷₜ₊ₕ = ℓₜ + h·bₜ",
      "Holt-Winters additive: ℓₜ = α(yₜ−sₜ₋ₘ) + (1−α)(ℓₜ₋₁+bₜ₋₁);  sₜ = γ(yₜ−ℓₜ) + (1−γ)sₜ₋ₘ;  ŷₜ₊ₕ = ℓₜ + h·bₜ + sₜ₊ₕ₋ₘ",
      "Weights decay as α(1−α)ᵏ — effective memory ≈ 1/α observations",
    ],
    code: `from statsmodels.tsa.holtwinters import ExponentialSmoothing

y = [42,48,55,47, 45,51,59,50, 48,55,63,54, 52,59,68,58]  # quarterly
model = ExponentialSmoothing(y, trend="add", seasonal="add",
                             seasonal_periods=4).fit()
print(model.params)          # fitted alpha, beta, gamma
print(model.forecast(4))     # next year, quarter by quarter
# ETS state-space version adds likelihood + prediction intervals:
from statsmodels.tsa.exponential_smoothing.ets import ETSModel`,
    example: "Retail demand planning: thousands of SKUs, each with weekly seasonality and a slow trend, forecast 13 weeks ahead for inventory. Holt-Winters/ETS per SKU is fast, robust with 2 years of data, and routinely beats a global deep model on short series — the M4 competition's lesson was that exponential smoothing + statistical ensembles are the baseline to beat.",
    mistakes: [
      "Using SES (level only) on trending/seasonal data: forecasts come out flat while reality climbs every Q3 — pick the state components the data actually has.",
      "Additive seasonality when swings scale with level (sales double, December spike doubles too): use multiplicative, or log-transform first.",
      "Hand-tuning α/β/γ by eyeballing the fit instead of optimizing one-step likelihood/RMSE — and forgetting initialization matters on short series.",
      "Forecasting far ahead with an undamped trend: h·b grows without bound. Damped trend (φ<1) is usually safer beyond a few periods.",
    ],
    interview: [
      { q: "SES vs moving average — what's the real difference?", a: "MA weights the last k points equally then drops them abruptly; SES weights decay geometrically with no cutoff and the state is a single number updated recursively. SES adapts smoothly and needs no window choice." },
      { q: "When would you pick Holt-Winters over ARIMA?", a: "Short seasonal series, many series to forecast automatically, need for robustness/interpretability. ARIMA/SARIMA models autocorrelation structure explicitly and gives principled intervals; ETS state-space models blur the line with likelihood-based selection." },
    ],
    quiz: { q: "α=0.4 in SES. The weight on the observation from 2 periods ago is…", options: ["0.40", "0.24", "0.144", "0.064"], answer: 2, why: "Weights are α(1−α)ᵏ: k=2 gives 0.4×0.6² = 0.144. Latest 0.40, previous 0.24." },
  },
  "ml-vector-autoregression-var": {
    id: "ml-vector-autoregression-var",
    aliases: [],
    tagline: "Every series predicts every other series from their shared past — a system of regressions, not one.",
    intuition: [
      "A univariate AR model says yₜ depends on its own lags. A Vector Autoregression generalizes: a vector of series Yₜ = (y₁ₜ, y₂ₜ, …, yₖₜ) depends on p lags of ALL of them: Yₜ = c + A₁Yₜ₋₁ + … + AₚYₜ₋ₚ + εₜ. Each equation is an OLS regression, so estimation is easy; the power is in the cross-coefficients — does yesterday's interest rate help predict today's inflation beyond inflation's own history? That is Granger causality (predictive, not metaphysical, causality).",
      "The signature VAR output is the impulse response function (IRF): shock one variable by 1 unit and trace every variable's path over the next h periods. In the viz, y₁ₜ = 0.7y₁,ₜ₋₁ + c·y₂,ₜ₋₁ and y₂ₜ = 0.6c·y₁,ₜ₋₁ + 0.5y₂,ₜ₋₁. At c=0.3 a unit shock to series 1 lifts series 2 by 0.18 next period, peaking at 0.216 (h=2), cumulative 1.52 — then feedback through c keeps series 1 alive longer too.",
      "Parameter count explodes: k series, p lags = k²p coefficients (k=10, p=4 → 400). That is why Bayesian VARs with shrinkage priors dominate macro forecasting, and why lag order is chosen by information criteria (AIC/BIC) plus residual diagnostics, not vibes. Series should be stationary (or cointegrated → VECM) or IRFs mislead.",
    ],
    dryRun: [
      "System (c=0.3, VAR(1)): y₁ₜ = 0.7y₁,ₜ₋₁ + 0.3y₂,ₜ₋₁; y₂ₜ = 0.18y₁,ₜ₋₁ + 0.5y₂,ₜ₋₁. Shock: Y₀ = (1, 0).",
      "h=1: y₁ = 0.7×1 + 0.3×0 = 0.70; y₂ = 0.18×1 + 0.5×0 = 0.18.",
      "h=2: y₁ = 0.7×0.70 + 0.3×0.18 = 0.544; y₂ = 0.18×0.70 + 0.5×0.18 = 0.216 ← peak response of series 2.",
      "h=3: y₂ = 0.18×0.544 + 0.5×0.216 = 0.206. Response decays as the shock dissipates; cumulative y₂ over 12 periods = 1.52.",
      "Set c=0: y₂ equation becomes y₂ₜ = 0.5y₂,ₜ₋₁, shock never crosses over, IRF identically 0 — series 1 does not Granger-cause series 2. Adding lag 2 (p=2) raises the peak to 0.249 and cumulative to 2.50: longer memory, longer-lived shock.",
    ],
    math: [
      "VAR(p): Yₜ = c + A₁Yₜ₋₁ + A₂Yₜ₋₂ + … + AₚYₜ₋ₚ + εₜ,  εₜ ~ (0, Σ)",
      "Parameters: k(kp+1) for k series — quadratic in k",
      "Granger causality: x → y iff lags of x jointly improve y's equation (F-test on those coefficients)",
      "IRF: ∂Yₜ₊ₕ/∂ε₁ₜ traced over h; stability requires companion-matrix eigenvalues inside unit circle",
    ],
    code: `from statsmodels.tsa.api import VAR

# df: columns = series (e.g. gdp_growth, inflation, policy_rate), stationary
model = VAR(df)
print(model.select_order(maxlags=8).summary())   # AIC/BIC lag choice
res = model.fit(2)                                # VAR(2)
print(res.summary())
print(res.test_causality("inflation", ["policy_rate"], kind="f"))  # Granger
irf = res.irf(12)
irf.plot(orth=False)                              # impulse responses
print(res.forecast(df.values[-2:], steps=4))      # joint forecast`,
    example: "Central-bank macro forecasting: GDP growth, inflation and the policy rate as a VAR — shock the policy rate +1pp and read the IRF to see how much inflation falls over 8 quarters and at what output cost. The same machinery runs in energy (load/price/weather) and marketing-mix models where channels feed back into each other.",
    mistakes: [
      "Feeding non-stationary levels (trending GDP, prices) into a VAR: spurious cross-effects and IRFs that never die. Difference/detrend, or use VECM if cointegrated.",
      "Too many variables/lags for the sample: k²p parameters overfit fast. Shrinkage (Bayesian VAR) or factor models are the fix, not hope.",
      "Reading Granger causality as true causality: it is incremental predictability. A omitted common driver can manufacture 'causation'.",
      "Interpreting raw IRFs when shocks are correlated: orthogonalized IRFs depend on variable ordering (Cholesky) — report the ordering and sensitivity.",
    ],
    interview: [
      { q: "How do you choose VAR lag order p?", a: "Information criteria (AIC tends larger, BIC parsimonious), check residuals are white noise (Portmanteau test), and sanity-check IRF stability. Too few lags leave autocorrelation that biases inference." },
      { q: "VAR vs one big regression with lagged features?", a: "A VAR is exactly that, per equation — but estimated as a system it gives joint forecasts, IRFs, forecast-error variance decomposition, and cross-equation restrictions/tests that a single equation can't." },
    ],
    quiz: { q: "In the viz system with c=0, a shock to series 1 causes series 2 to…", options: ["Peak at 0.216", "Never move (IRF = 0)", "Move after 2 lags", "Move negatively"], answer: 1, why: "c is the only cross-channel. c=0 means no Granger causality from series 1 to series 2 in this system." },
  },
  "ml-garch-volatility-modeling": {
    id: "ml-garch-volatility-modeling",
    aliases: [],
    tagline: "Returns are unpredictable; their volatility isn't — big moves cluster, and GARCH forecasts the clustering.",
    intuition: [
      "Financial returns have near-zero autocorrelation (direction is hard) but strong autocorrelation in squared returns: volatile days follow volatile days. ARCH/GARCH (Engle 1982, Bollerslev 1986) models the conditional variance: σ²ₜ = ω + α·r²ₜ₋₁ + β·σ²ₜ₋₁. Yesterday's squared shock (α) and yesterday's variance itself (β) set today's risk. The return is rₜ = σₜ·zₜ with z standard noise — the model forecasts the width of tomorrow's distribution, not its sign.",
      "Persistence α+β governs memory: at the viz default α=0.12, β=0.82, persistence is 0.94, unconditional vol is √(0.05/(1−0.94)) = 0.91%/day, and a vol shock has a half-life of ln(0.5)/ln(0.94) ≈ 11 days. The simulation uses identical seeded shocks for every slider setting — only the variance recursion changes, so you can watch calm/storm clustering emerge purely from α and β.",
      "GARCH is the workhorse under VaR/Expected Shortfall, option-vol forecasting and risk-parity sizing. Extensions handle asymmetry (GJR/EGARCH: bad news raises vol more than good), fat tails (Student-t innovations), and multivariate spillovers (DCC). If α+β ≥ 1 the process is non-stationary (IGARCH territory) and long-run variance is undefined — the viz caps sliders below that cliff.",
    ],
    dryRun: [
      "Parameters: ω=0.05 (%²), α=0.12, β=0.82. Unconditional variance = ω/(1−α−β) = 0.05/0.06 = 0.833, so unconditional vol = 0.91%/day.",
      "Suppose σ²ₜ₋₁ = 0.833 (σ=0.91%) and yesterday's return was r = −3% (r²=9). Today: σ² = 0.05 + 0.12×9 + 0.82×0.833 = 0.05 + 1.08 + 0.683 = 1.813 → σ = 1.35%. One bad day raised forecast risk by ~48%.",
      "Next day is calm, r = +0.2% (r²=0.04): σ² = 0.05 + 0.12×0.04 + 0.82×1.813 = 1.542 → σ = 1.24%. Vol decays slowly because β=0.82 carries it — clustering.",
      "Half-life of a variance shock: ln(0.5)/ln(0.94) ≈ 11.2 days. After ~11 calm days, half the excess variance is gone.",
      "Viz check (120 seeded days): max conditional vol 1.59%, mean vol 0.91% — matching the unconditional formula, as it should in a long run.",
    ],
    math: [
      "rₜ = σₜ·zₜ,  zₜ ~ N(0,1) or Student-t;  σ²ₜ = ω + α·r²ₜ₋₁ + β·σ²ₜ₋₁  (GARCH(1,1))",
      "Unconditional variance: ω/(1−α−β), requires α+β < 1",
      "h-step variance forecast mean-reverts: E[σ²ₜ₊ₕ] = σ̄² + (α+β)ʰ⁻¹(σ²ₜ₊₁ − σ̄²)",
      "Estimated by maximum likelihood; standardized residuals rₜ/σₜ should be iid",
    ],
    code: `from arch import arch_model   # pip install arch

# returns in percent
am = arch_model(returns_pct, vol="Garch", p=1, q=1, dist="t")
res = am.fit(disp="off")
print(res.summary())                       # omega, alpha[1], beta[1]
fc = res.forecast(horizon=10)
print(fc.variance.iloc[-1] ** 0.5)         # vol forecast path (%)
# 1-day 99% VaR from conditional vol:
sigma = res.conditional_volatility.iloc[-1]
print("99% VaR ≈", 2.33 * sigma, "% of position")`,
    example: "A trading desk sizing positions by volatility targeting: forecast σₜ with GARCH each morning, scale exposure ∝ 1/σₜ so dollar risk stays constant. After a −3% shock day the model lifts σ from 0.91% to 1.35% and the desk automatically cuts size by a third — risk control that reacts to clustering instead of a static historical average.",
    mistakes: [
      "Modeling prices instead of returns, or returns in decimals with ω mis-scaled: GARCH is scale-sensitive in reporting (percent vs decimal changes ω by 10⁴).",
      "Ignoring asymmetry: equity vol reacts more to down moves. Plain GARCH under-forecasts vol after crashes; GJR-GARCH/EGARCH add a leverage term.",
      "Assuming normal innovations for VaR: standardized residuals are fat-tailed; Student-t (or filtered historical simulation) matters at 99%.",
      "Reading α+β≈0.98 as 'almost unit root, fine': near-integrated vol means long-horizon variance forecasts barely mean-revert — check whether that is real or a structural break in disguise.",
    ],
    interview: [
      { q: "What does α+β close to 1 imply?", a: "High persistence: variance shocks decay very slowly (long half-life), unconditional variance is large/unstable, and multi-step vol forecasts stay near current vol. α+β≥1 breaks stationarity." },
      { q: "GARCH vs EWMA (RiskMetrics) volatility?", a: "EWMA is GARCH with ω=0, α+β=1 (λ=0.94 daily): no mean reversion, one parameter. GARCH estimates α, β, ω by likelihood and mean-reverts to a long-run vol — better for multi-day horizons." },
    ],
    quiz: { q: "ω=0.05, α=0.12, β=0.82. Unconditional daily volatility is about…", options: ["0.22%", "0.91%", "1.35%", "2.24%"], answer: 1, why: "Var = 0.05/(1−0.94) = 0.833 (%²); √0.833 ≈ 0.91%/day." },
  },
  "ml-walk-forward-validation-backtesting": {
    id: "ml-walk-forward-validation-backtesting",
    aliases: [],
    tagline: "Validate the way time actually flows: train on the past, test on the future, roll forward — never shuffle.",
    intuition: [
      "Random K-fold CV assumes rows are exchangeable. Time series rows are not: shuffling lets the model train on next month to 'predict' last month, leaking regime, trend and seasonality information that won't exist at forecast time. Walk-forward validation (expanding or rolling origin) respects causality: train on [0, o), test on [o, o+h), advance the origin by a step, repeat. Every test point is genuinely future relative to its training set — the same discipline a backtest must obey.",
      "In the viz, 60 months of trend+seasonality+noise, model = trend + sin/cos regression, horizon 4. Default (initial train 36, step 6) gives 4 folds and honest RMSE 1.78. The leaky twin — identical model and test months, but fit on all 60 months including the future — reports 1.57, flattering itself by ~12%. That gap is pure leakage optimism, before any of the subtler leaks (features using future data, tuning on the test window, survivorship bias) that make real backtests lie much harder.",
      "Design choices matter: expanding window (more data each fold, assumes old data still relevant) vs rolling window (fixed length, adapts to regime change); step size (more folds = less variance in the estimate, more compute, overlapping test sets); horizon matched to the real forecast task; and a final untouched holdout after all tuning. Report error per horizon, not just pooled.",
    ],
    dryRun: [
      "Setup: 60 months, initial train 36, step 6, horizon 4. Origins: 36, 42, 48, 54 → 4 folds. Fold 1 trains months 0–35, tests 36–39; fold 4 trains 0–53, tests 54–57.",
      "Each fold refits the trend+seasonal regression on its past only, forecasts 4 months, records squared errors. Pooled over 16 test points: RMSE = 1.78.",
      "Leaky version: fit once on all 60 months, evaluate the same 16 test points: RMSE = 1.57. Optimism = 1 − 1.57/1.78 ≈ 12% — the model 'knew' the future level/seasonal phase when fitting.",
      "Step 3 instead: origins every 3 months → 7 folds, RMSE 1.93 vs leaky 1.63. More folds, slightly different (more honest) estimate — fold design changes the number, so report the design.",
      "Initial train 24, step 6: 6 folds, RMSE 1.69 vs leaky 1.55 (~8% optimism). Earlier origins test on a lower trend level; pooled RMSE mixes regimes — another reason to inspect per-fold errors.",
    ],
    math: [
      "Expanding origin: train [0, o), test [o, o+h), o ← o + step; rolling: train [o−W, o)",
      "Pooled RMSE = √( mean over folds & horizons of (y − ŷ)² ); also report per-horizon RMSEₕ",
      "Leakage optimism = 1 − RMSE_leaky / RMSE_walk-forward (viz default ≈ 12%)",
      "Embargo: gap between train end and test start when labels/features overlap in time (purged CV)",
    ],
    code: `from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge
import numpy as np

# X: lag/calendar features built ONLY from past data; y: target
tscv = TimeSeriesSplit(n_splits=4, test_size=4, gap=0)  # expanding origin
errors = []
for train_idx, test_idx in tscv.split(X):
    model = Ridge().fit(X[train_idx], y[train_idx])
    pred = model.predict(X[test_idx])
    errors.extend((y[test_idx] - pred) ** 2)
print("walk-forward RMSE:", np.sqrt(np.mean(errors)))
# NEVER: KFold(shuffle=True) on time-ordered data`,
    example: "Backtesting a trading strategy: walk-forward with purging/embargo is the difference between a Sharpe ratio that survives live trading and one manufactured by leakage — overlapping label windows, features normalized with full-sample statistics, and hyperparameter tuning on the test period are the classic silent killers (López de Prado's purged CV exists precisely for this).",
    mistakes: [
      "Shuffled K-fold on time series: future leaks into training; error estimates are optimistically biased, worst when trend/regimes are strong.",
      "Feature leakage inside walk-forward: rolling means, scalers or target encodings computed on the full series before splitting. Fit every transform inside each fold's past.",
      "Tuning hyperparameters on walk-forward test folds repeatedly, then reporting the same folds as final performance — that's selection bias; keep a final holdout.",
      "One origin, one test window: a single split's RMSE is high-variance and regime-specific. Multiple origins + per-fold inspection, always.",
    ],
    interview: [
      { q: "Expanding vs rolling window — when each?", a: "Expanding when the process is stable and data is scarce (more training data wins). Rolling when regimes drift and old data misleads (fixed recent window adapts). Often report both." },
      { q: "What is purging/embargo in backtesting?", a: "Removing training samples whose label window overlaps the test period (purge) plus a buffer gap after test (embargo), so serial correlation/overlapping labels can't leak test information into training." },
    ],
    quiz: { q: "Walk-forward RMSE 1.78, leaky-fit RMSE 1.57 on the same test points. The leaky estimate is…", options: ["12% pessimistic", "About 12% optimistic", "Unbiased, just lower variance", "Invalid only for classification"], answer: 1, why: "1 − 1.57/1.78 ≈ 0.12: fitting on the future flatters the error estimate by ~12%." },
  },
  "ml-prediction-intervals-for-forecasting": {
    id: "ml-prediction-intervals-for-forecasting",
    aliases: [],
    tagline: "A point forecast is a guess; a prediction interval is a calibrated promise about where reality will land.",
    intuition: [
      "A prediction interval (PI) covers a future observation: ŷ ± z·σₕ, where σₕ is the forecast-error standard deviation at horizon h. It is wider than a confidence interval for the mean, because it must absorb both parameter uncertainty and the irreducible noise of the future itself. For random-walk-like accumulation, error variance grows linearly with h, so σₕ = σ₁√h and interval width grows with √h — quadrupling the horizon only doubles the width.",
      "In the viz, point forecast 100+1.5h, σ₁=2. At h=9, σ₉=6 and a 95% interval is 113.5 ± 11.76. Drop to 80% and z falls from 1.96 to 1.28, half-width 7.69 — narrower but misses 1 time in 5 by design. Empirical coverage on 400 seeded errors tracks the nominal level (95% → ~93% in this sample); that coverage check on held-out data is how you know an interval is calibrated rather than decorative.",
      "Ways to build PIs: analytic (ETS/ARIMA state-space variance), quantile regression (predict the 2.5%/97.5% quantiles directly, no normality assumption), bootstrapped residuals, and conformal prediction (distribution-free coverage guarantee from calibration residuals — the modern default when the model is a black box). Asymmetric intervals are normal when errors are skewed; forcing symmetry wastes width.",
    ],
    dryRun: [
      "Given σ₁=2, horizon h=9: σ₉ = 2×√9 = 6. Point forecast = 100 + 1.5×9 = 113.5.",
      "95% interval: z=1.96, half-width = 1.96×6 = 11.76 → [101.7, 125.3], full width 23.5.",
      "80% interval at same h: z=1.28, half-width = 7.69 → [105.8, 121.2]. Narrower, but expect ~20% of actuals outside.",
      "95% at h=24: σ=2×√24≈9.80, half-width = 19.2 → width 38.4. Horizon ×2.67 vs h=9, width only ×1.63 (=√2.67) — the √h law.",
      "Coverage audit: 400 seeded standardized errors, fraction inside ±1.96 ≈ 92.8% (sampling noise around 95%); inside ±1.28 ≈ 76.5%. If real holdout coverage were 70% at nominal 95%, intervals are far too narrow — recalibrate σ or use conformal quantiles of residuals.",
    ],
    math: [
      "PI: ŷₜ₊ₕ ± z₁₋α/2 · σₕ,  σₕ ≈ σ₁√h (random-walk accumulation)",
      "z: 80% → 1.28, 90% → 1.645, 95% → 1.96, 99% → 2.576",
      "Coverage = P(y ∈ PI) should equal nominal level on held-out data; width trades against coverage",
      "Conformal: PI = ŷ ± quantile₁₋α of |calibration residuals| (finite-sample corrected)",
    ],
    code: `import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

res = ExponentialSmoothing(y, trend="add", seasonal="add",
                           seasonal_periods=4).fit()
fc = res.get_prediction(start=len(y), end=len(y) + 8)
print(fc.summary_frame(alpha=0.05))   # mean + 95% prediction interval

# Model-agnostic conformal interval from walk-forward residuals:
resid = np.abs(y_true_oof - y_pred_oof)          # out-of-fold errors
q = np.quantile(resid, np.ceil((len(resid) + 1) * 0.95) / len(resid))
lo, hi = point_forecast - q, point_forecast + q  # ~95% coverage, no normality`,
    example: "Inventory safety stock is a prediction interval in disguise: stock to the 95th percentile of lead-time demand and you accept a 5% stockout risk. Retailers who plan to the point forecast (the mean) stock out ~50% of cycles — the interval, not the point, is the decision-relevant output. Same logic in energy load forecasting and hospital bed planning.",
    mistakes: [
      "Reporting a confidence interval for the mean as if it covered future observations: it ignores observation noise and is far too narrow.",
      "Constant-width intervals across horizons: uncertainty accumulates with h (√h at least); flat bands are miscalibrated at every horizon except one.",
      "Assuming normality with skewed/heavy-tailed errors: use quantile or conformal intervals and verify coverage on holdout, per horizon.",
      "Judging intervals by width alone: a zero-width interval is 'sharpest' and useless. Score coverage + width together (e.g. Winkler/interval score, pinball loss).",
    ],
    interview: [
      { q: "Prediction interval vs confidence interval?", a: "CI covers a parameter/mean (uncertainty shrinks with n). PI covers a future observation (includes irreducible noise, never shrinks to zero). Forecasts need PIs." },
      { q: "How does conformal prediction guarantee coverage?", a: "Under exchangeability, the rank of a future residual among calibration residuals is uniform, so taking the corrected (1−α) quantile of |residuals| gives ≥1−α marginal coverage — distribution-free, model-agnostic." },
    ],
    quiz: { q: "σ₁=2, h=9, 95% interval. Half-width is…", options: ["3.92", "7.69", "11.76", "35.28"], answer: 2, why: "σ₉=2√9=6; 1.96×6=11.76. (3.92 would be h=1; 7.69 is the 80% half-width.)" },
  },

  "ai-hyde": {
    id: "ai-hyde",
    aliases: [],
    tagline: "Don't embed the question — hallucinate an answer, embed that, and let documents match documents.",
    intuition: [
      "Dense retrieval has an asymmetry problem: queries are short, vague and interrogative ('refund??'), documents are long, specific and declarative. Their embeddings live in different neighborhoods, so nearest-neighbor search returns keyword lookalikes instead of answers. HyDE (Hypothetical Document Embeddings, Gao et al. 2022) fixes the shape mismatch: prompt an LLM to write a hypothetical answer document, embed THAT, and retrieve real documents similar to the fake one. The hallucination is a feature — factual errors in the fake doc barely matter because embedding similarity cares about topic, style and vocabulary, and the retrieved real docs ground the final answer.",
      "In the viz's 2-D embedding slice, the raw query sits next to keyword-spam D3 (cos 0.995) and shipping D4 (0.945); only 1 of 2 relevant docs makes the top-3. The hypothetical answer ('You may return items within 30 days of delivery…') lands beside returns-eligibility D2 (0.994) and refund-policy D1 (0.988) — 2/2 relevant, spam demoted to 0.536. Same index, same cosine math; only the embedded text changed.",
      "HyDE shines zero-shot: no labeled query-doc pairs needed, works across languages/domains where fine-tuning an embedder is impractical. Costs: one LLM generation per query (latency + tokens), and risk when the LLM's hypothetical is off-topic for niche/internal corpora — mitigate by averaging embeddings of several hypotheticals, or combining HyDE retrieval with raw-query/BM25 results via RRF.",
    ],
    dryRun: [
      "Query: 'refund??' → embedding q=(0.20, 1.00). Docs: D1 refund policy (0.95,0.30), D2 returns eligibility (0.85,0.55), D3 keyword spam (0.10,0.98), D4 shipping (0.50,0.85).",
      "Cosine with raw query: D3 = 0.995, D4 = 0.945, D2 = 0.697, D1 = 0.482. Top-3 = {D3, D4, D2}: only 1 of 2 relevant docs, and top-1 is spam.",
      "LLM writes hypothetical answer: 'Items may be returned within 30 days for a full refund if unused…' → embedding h=(0.90, 0.45).",
      "Cosine with h: D2 = 0.994, D1 = 0.988, D4 = 0.839, D3 = 0.536. Top-3 = {D2, D1, D4}: both relevant docs, ranked 1–2.",
      "Final generation uses retrieved D2+D1 (real text) as context — the hypothetical doc is discarded after retrieval, so its invented details never reach the user.",
    ],
    math: [
      "HyDE: d̂ = LLM(query)  →  retrieve argmax_d cos(embed(d̂), embed(d))",
      "cos(a,b) = a·b / (‖a‖‖b‖) — viz: cos(h, D1) = 0.988 vs cos(q, D1) = 0.482",
      "Multi-sample variant: embed mean of k hypothetical docs to reduce variance",
      "No training: zero-shot dense retrieval without relevance labels",
    ],
    code: `# HyDE retrieval sketch (any LLM + embedder + vector store)
hypo = llm.invoke(
    "Write a short passage that answers this question, "
    f"as if from a help-center article:\\n\\n{question}").content

# Embed the HYPOTHETICAL document, not the question
docs = vectorstore.similarity_search(hypo, k=4)

context = "\\n\\n".join(d.page_content for d in docs)   # real docs only
answer = llm.invoke(f"Answer from this context only:\\n{context}\\n\\nQ: {question}")
# Production: fuse with raw-query + BM25 rankings via RRF for safety`,
    example: "Support search over a help center: users type fragments ('charged twice', 'cancel??') that embed poorly. HyDE expands each fragment into a plausible help-article paragraph first, and retrieval quality jumps without retraining the embedder or collecting click labels — the original paper showed HyDE beating supervised dense retrievers on several zero-shot benchmarks.",
    mistakes: [
      "Showing the hypothetical document to users or using it as context: it is invented text for retrieval only. Final answers must cite retrieved real docs.",
      "HyDE on corpora the LLM knows nothing about (internal codenames, fresh incidents): the hypothetical drifts off-topic and retrieval follows. Blend with BM25/raw-query results.",
      "One hypothetical sample at high temperature: variance in generation = variance in retrieval. Use low temperature or average several samples.",
      "Paying LLM latency on every query when queries are already document-like (long, specific): HyDE helps most for short/vague queries — route conditionally.",
    ],
    interview: [
      { q: "Why does embedding a fake answer work better than the question?", a: "Document-document similarity is the embedder's native geometry: same register, length and vocabulary distribution. The hypothetical moves the query vector into the answer neighborhood; its factual errors are second-order for similarity." },
      { q: "HyDE vs query rewriting/expansion?", a: "Rewriting produces a better question (still question-shaped); HyDE produces a fake answer (document-shaped). They compose: rewrite for clarity, HyDE for retrieval geometry, RRF to fuse." },
    ],
    quiz: { q: "In HyDE, the hypothetical document is used…", options: ["As the final answer", "Only to embed for retrieval; real docs ground the answer", "To fine-tune the embedder", "As a reranker"], answer: 1, why: "It is discarded after retrieval. Generation is grounded in the real retrieved documents." },
  },
  "ai-query-decomposition-multi-query-retrieval": {
    id: "ai-query-decomposition-multi-query-retrieval",
    aliases: [],
    tagline: "One complex question, several focused sub-queries, parallel retrieval, rank fusion — recall is a team sport.",
    intuition: [
      "Complex questions ('Why did the outage happen, who was affected, and what changed?') embed as a blurry average of several information needs; single-vector retrieval returns docs about the dominant facet and misses the rest. Query decomposition splits the question into atomic sub-queries (LLM-generated), retrieves for each in parallel, and fuses the ranked lists. Multi-query retrieval is the sibling: paraphrase the same question several ways to cover vocabulary variation. Both trade extra retrievals for recall.",
      "Fusion is usually Reciprocal Rank Fusion: score(d) = Σ_lists 1/(60 + rank in list). RRF uses only ranks, so lists from different retrievers/sub-queries combine without score calibration, and docs appearing in several lists get boosted. In the viz, 10 relevant docs hide across 5 facets: one sub-query's list alone gives recall@10 = 40%; fusing 3 sub-queries lifts it to 70%; all 5 reach 100%, with recall@5 rising 30% → 50%.",
      "Decomposition also enables multi-hop reasoning (sub-answers feed later sub-queries, as in IRCoT/Least-to-Most) and per-facet reranking. Costs scale with sub-query count: LLM decomposition call + n retrievals + larger candidate pool to rerank. Guardrails: cap sub-queries (3–5), dedupe, and keep the original query as one of the lists so decomposition failures can't lose the baseline.",
    ],
    dryRun: [
      "Corpus: relevant R1–R10 across 5 facets, plus noise X-docs. Sub-query 1 retrieves [R1, R2, X1, R3, X2, X3, R4, X4]: relevant in top-10 = 4 → recall@10 = 40%, recall@5 = 30%.",
      "RRF score example: R1 is rank 1 in list 1 and rank 2 in list 2 → 1/61 + 1/62 = 0.0325. A doc ranked 1st in one list only scores 1/61 = 0.0164 — consensus across sub-queries wins.",
      "Fuse 3 sub-queries: top-5 = [R1, R5, R3, R2, R8], recall@5 = 50%, recall@10 = 70% (7 of 10 relevant pooled).",
      "Fuse all 5: R10 appears in lists 3, 4, 5 → score 0.0467, top of the fused ranking; recall@10 = 100%. Every facet's docs now reach the context/reranker.",
      "Fusion off in the viz = first list only, regardless of sub-query slider: recall@10 stuck at 40%. Decomposition without fusion throws away the pooled candidates.",
    ],
    math: [
      "RRF: score(d) = Σ_{lists L} 1/(k + rank_L(d)),  k = 60 (standard constant)",
      "Recall@K = |relevant ∩ top-K| / |relevant| — viz: 40% (1 list) → 70% (3) → 100% (5)",
      "Cost ≈ 1 decomposition call + n retrievals + rerank of pooled candidates",
      "Multi-query (paraphrases) vs decomposition (facets): same fusion machinery, different split",
    ],
    code: `# Decomposition + parallel retrieval + RRF fusion
sub_queries = llm.invoke(
    f"Split into 3-5 atomic search queries, one per line:\\n{question}"
).content.strip().splitlines()

rankings = [vectorstore.similarity_search(q, k=8) for q in sub_queries]

def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc.id] = scores.get(doc.id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

top_ids = rrf(rankings)[:10]      # pooled, consensus-boosted candidates
# then: cross-encoder rerank top_ids -> context for generation`,
    example: "Enterprise research assistant over incident postmortems: 'Compare the March and June outages — causes, blast radius, fixes.' Decomposition retrieves per-incident, per-facet docs that a single blended query misses, and RRF pooling is what lets the answer cite both incidents' root causes instead of whichever dominated the embedding.",
    mistakes: [
      "Decomposing simple questions: extra latency/cost and facet drift for zero recall gain. Route: decompose only multi-part/comparative questions.",
      "Fusing with raw similarity scores from different sub-queries/retrievers: scales aren't comparable. RRF (rank-based) or score normalization first.",
      "Dropping the original query from the pool: if decomposition mangles intent, baseline retrieval is lost. Always include it as a list.",
      "Uncapped sub-queries (10+): candidate pool explodes, reranker/context drowns in near-duplicates. 3–5 sub-queries, dedupe by doc/chunk id.",
    ],
    interview: [
      { q: "Why RRF instead of averaging similarity scores?", a: "Scores from different queries/retrievers aren't calibrated to a common scale; ranks are. RRF is parameter-light (k=60), robust, and rewards cross-list consensus." },
      { q: "Decomposition vs HyDE — when each?", a: "HyDE fixes query shape for a single information need; decomposition fixes coverage for multi-facet needs. They compose: decompose, HyDE each sub-query, fuse all lists." },
    ],
    quiz: { q: "A doc ranks 1st in one list and 3rd in another. Its RRF score (k=60) is…", options: ["1/61", "1/61 + 1/63 ≈ 0.0323", "2/62 ≈ 0.0323 exactly by averaging", "1.0"], answer: 1, why: "RRF sums 1/(60+rank) over lists: 1/61 + 1/63 ≈ 0.0164 + 0.0159 = 0.0323." },
  },
  "ai-self-rag": {
    id: "ai-self-rag",
    aliases: [],
    tagline: "The model decides when to retrieve, grades what it got, and checks its own claims — reflection tokens inside generation.",
    intuition: [
      "Standard RAG retrieves on every query, blindly stuffs top-k into context, and generates without checking whether the docs were relevant or the claims supported. Self-RAG (Asai et al., 2023) trains the LM itself to emit reflection tokens interleaved with text: [Retrieve]/[No Retrieval] (is evidence needed for this segment?), [Relevant]/[Irrelevant] per passage, [Supported]/[Unsupported] for its own claim, and [Useful] overall. Retrieval and self-critique become part of generation, segment by segment, instead of a fixed pipeline around it.",
      "Step through the viz: segment 1 retrieves, doc relevant (0.88), claim supported (0.91) — keep. Segment 2's first doc is irrelevant (0.31) → reject and re-retrieve. Segment 3's claim ('exactly $2.4M') is unsupported (0.38) → revise to a hedged range. Segment 4 needs no retrieval at all. With reflection: 2 interventions, 3/3 claims grounded. Toggle reflection off and the same draft ships 1/3 grounded — the failure mode of naive RAG, made visible.",
      "At inference, reflection-token probabilities also give control knobs: bias toward [Retrieve] for citation-heavy tasks, or weight segments by support score. The price is training (critic model labels reflection tokens via GPT-4-style supervision, then fine-tune) — prompt-only imitations ('check your work') capture part of the benefit without the training run, at extra latency per check.",
    ],
    dryRun: [
      "Q: 'Summarize the outage postmortem.' Segment 1: 'The outage began at 14:02 UTC…' [Retrieve 0.92] → doc [Relevant 0.88] → claim [Supported 0.91]. Keep.",
      "Segment 2: 'It affected checkout and search for 47 minutes.' [Retrieve 0.85] → first doc [Irrelevant 0.31] → discard, re-retrieve → relevant doc, claim supported (0.84). Intervention #1.",
      "Segment 3: 'Revenue loss was exactly $2.4M.' [Retrieve 0.78] → doc [Relevant 0.82] but claim [Unsupported 0.38] → revise to 'an estimated $2–3M' (support 0.86). Intervention #2.",
      "Segment 4: 'Here is what changed afterwards.' [No Retrieval 0.18] — transition text, no factual claim, skip retrieval and its latency.",
      "Scoreboard: reflection on → groundedness 3/3 = 100%, 2 interventions, 3 retrievals. Reflection off → same draft, groundedness 1/3 = 33%, 0 interventions. The checks, not the base model, made the difference.",
    ],
    math: [
      "Reflection tokens: [Retrieve]/[No Retrieval], [Relevant]/[Irrelevant], [Supported]/[Unsupported], [Useful]",
      "Segment score at inference: weighted sum of reflection-token log-probs (tunable per task)",
      "Groundedness = supported claims / total factual claims (viz: 3/3 on vs 1/3 off)",
      "Training: critic LM labels reflection tokens offline; generator fine-tuned on text+tokens jointly",
    ],
    code: `# Prompt-level Self-RAG pattern (no fine-tuning): check each claim
for segment in draft_segments:
    if not needs_evidence(segment):            # [No Retrieval]
        keep(segment); continue
    docs = retrieve(segment, k=4)              # [Retrieve]
    docs = [d for d in docs if relevant(segment, d)]   # [Relevant] filter
    if not docs:
        docs = retrieve(rewrite(segment), k=4)         # re-retrieve once
    if supported(segment, docs):               # [Supported]
        keep(segment)
    else:
        keep(revise(segment, docs))            # hedge / correct from evidence
# Fine-tuned Self-RAG does all of this with reflection tokens in one pass.`,
    example: "Long-form grounded generation — research reports, medical/financial summaries — where one unsupported number destroys trust. Self-RAG-style checks catch the 'exactly $2.4M' class of error at generation time and either fix or hedge it, and [No Retrieval] segments stop the system wasting latency (and context) retrieving for connective text.",
    mistakes: [
      "Retrieving for every segment including transitions/opinions: wasted latency and irrelevant context that can derail generation. Need-based retrieval is half the win.",
      "Checking relevance but not support (or vice versa): a relevant doc can still fail to support the specific claim — segment 3 in the viz is exactly that trap.",
      "Treating reflection scores as calibrated probabilities without validation: threshold them on labeled data for your domain.",
      "Prompt-only self-critique with the same model and no evidence change: models rubber-stamp themselves. Ground checks in retrieved text, ideally a separate critic.",
    ],
    interview: [
      { q: "Self-RAG vs standard RAG — the core difference?", a: "Standard RAG: fixed retrieve-then-generate pipeline, no quality control. Self-RAG: the model adaptively retrieves per segment and critiques relevance/support with trained reflection tokens, revising or re-retrieving when checks fail." },
      { q: "What do reflection tokens buy at inference time?", a: "Controllability: bias retrieval frequency, filter/rank segments by support score, and expose groundedness signals — without retraining, by adjusting token weights in decoding." },
    ],
    quiz: { q: "A retrieved doc is relevant to the segment but the claim's numbers aren't in it. Self-RAG should…", options: ["Keep the claim — relevance is enough", "Mark [Unsupported] and revise/hedge the claim", "Retrieve more of the same doc", "Delete the segment always"], answer: 1, why: "Relevance ≠ support. The support check exists for exactly this: revise the claim to what the evidence actually says." },
  },
  "ai-corrective-rag-crag": {
    id: "ai-corrective-rag-crag",
    aliases: [],
    tagline: "Grade your retrieval before you generate: trust it, supplement it, or throw it away and search the web.",
    intuition: [
      "Retrieval fails silently: top-k always returns something, even when the corpus has no answer, and the generator then hallucinates around irrelevant context. Corrective RAG (CRAG, Yan et al. 2024) inserts a retrieval evaluator — a lightweight model scoring each retrieved doc's relevance to the query — and branches on confidence: Correct (trust docs, refine them into knowledge strips), Incorrect (discard docs, fall back to web search), Ambiguous (combine refined internal strips with web results). Generation only proceeds once the evidence source is decided.",
      "Knowledge refinement is the second half: retrieved docs are segmented into strips, each scored, irrelevant strips filtered, survivors recomposed — so even 'correct' retrieval doesn't flood context with off-topic paragraphs. In the viz, doc scores are 0.62/0.55/0.41/0.28 (top 0.62). Threshold 0.50 → Correct, but modeled quality only 62% (trusting weak evidence). Threshold 0.70 → Ambiguous, internal+web, 78%. Threshold 0.90 → Incorrect, pure web fallback, 74% at highest cost. The threshold is a calibrated decision boundary, not a vibe.",
      "CRAG is plug-and-play: it wraps any retriever/generator, and the evaluator can be a small fine-tuned model (the paper uses T5-large) far cheaper than the generator. It pairs naturally with Self-RAG (CRAG grades retrieval up front; Self-RAG critiques during generation) and with abstention: 'incorrect + web also weak' should mean 'I don't know', not confident invention.",
    ],
    dryRun: [
      "Query arrives; retriever returns 4 docs. Evaluator scores: A=0.62, B=0.55, C=0.41, D=0.28. Top score = 0.62.",
      "Threshold T=0.70, lower bound T−0.25=0.45. Top 0.62 is below T but above the lower bound → Ambiguous: refine internal docs to strips (keep A, B, C strips scoring >0.4 → 3/4 docs contribute), run web search, generate from both. Modeled quality 78%, cost 2.5×.",
      "Slide T down to 0.50: top 0.62 ≥ T → Correct: internal only, no web. Cheaper (1.0×) but modeled quality drops to 62% — the system trusted mediocre evidence because the bar was low.",
      "Slide T up to 0.90: top 0.62 < 0.65 lower bound → Incorrect: discard all docs, web-only fallback. Quality 74%, cost 3.0× — strictness also has a price when internal docs were partly useful.",
      "Lesson: evaluator calibration on labeled relevance data sets T; the ambiguous band width trades web-search cost against hallucination risk. Quality numbers here are a modeled illustration, not benchmark results.",
    ],
    math: [
      "Evaluator: sᵢ = relevance(query, docᵢ) ∈ [0,1]; branch on max sᵢ vs thresholds (upper T, lower T−band)",
      "Correct: max ≥ T → internal strips only; Incorrect: max < lower → web only; Ambiguous: between → both",
      "Knowledge refinement: doc → strips → score strips → filter → recompose context",
      "Expected cost = P(correct)·1 + P(ambiguous)·c_web+internal + P(incorrect)·c_web — tune T on validation data",
    ],
    code: `# CRAG control flow (evaluator = small relevance model)
docs = retriever.search(query, k=4)
scores = [evaluator.score(query, d) for d in docs]   # e.g. fine-tuned T5
top = max(scores)

if top >= UPPER:                    # Correct
    context = refine_to_strips(docs, scores)          # filter weak strips
elif top < LOWER:                   # Incorrect
    context = web_search(query)                       # discard retrieval
else:                               # Ambiguous
    context = refine_to_strips(docs, scores) + web_search(query)

answer = llm.invoke(f"Answer from this evidence:\\n{context}\\n\\nQ: {query}")
# Calibrate UPPER/LOWER on labeled (query, doc, relevant?) validation data`,
    example: "Customer-support RAG over a help center that doesn't cover every product: for covered questions CRAG answers from docs (fast, citable); for uncovered ones the evaluator scores collapse, CRAG routes to web search or abstains with a ticket handoff — instead of the classic failure of confidently answering from the nearest irrelevant article.",
    mistakes: [
      "No evaluator at all: top-k always returns docs, so 'no answer in corpus' is indistinguishable from 'answer found' — the root cause CRAG exists to fix.",
      "Threshold copied from a paper without calibration: evaluator score distributions are domain-specific. Label a validation set and set T/band from it.",
      "Web fallback without source filtering: trading internal irrelevance for web misinformation. Apply the same strip refinement to web results.",
      "Skipping knowledge refinement: even correct docs carry irrelevant paragraphs that dilute context and invite hallucination. Strip-level filtering is half the method.",
    ],
    interview: [
      { q: "CRAG vs Self-RAG — how do they differ and compose?", a: "CRAG grades retrieval before generation and branches (internal/web/both) with strip refinement. Self-RAG critiques during generation per segment. Compose: CRAG decides the evidence source, Self-RAG checks claims against it." },
      { q: "Why an ambiguous band instead of a single threshold?", a: "Evaluator scores near the boundary are uncertain; forcing a binary trust/discard wastes partly-useful docs or trusts weak ones. The band spends web-search cost exactly where uncertainty is highest." },
    ],
    quiz: { q: "Top evaluator score 0.62, upper threshold 0.70, lower bound 0.45. CRAG action?", options: ["Correct — internal only", "Ambiguous — internal strips + web", "Incorrect — web only", "Abstain immediately"], answer: 1, why: "0.62 sits between lower bound and upper threshold: the ambiguous band combines refined internal evidence with web search." },
  },
  "ai-raptor-hierarchical-retrieval": {
    id: "ai-raptor-hierarchical-retrieval",
    aliases: [],
    tagline: "Cluster chunks, summarize clusters, summarize summaries — a tree you can retrieve from at any altitude.",
    intuition: [
      "Flat chunk retrieval answers pinpoint questions ('what was Q3 revenue?') but fails thematic ones ('what are the main risks across this 200-page report?') — no single chunk contains the answer, and top-k chunks give fragments without the big picture. RAPTOR (Sarthi et al. 2024) builds a tree offline: embed chunks, cluster them (GMM soft clustering), summarize each cluster with an LLM, then recursively cluster+summarize the summaries up to a root. Retrieval then searches the collapsed tree — leaves and summaries at all levels compete in one top-k, so the context mixes detail and overview as the query demands.",
      "In the viz, leaves-only retrieval (flat RAG) tops out at avg relevance 0.740 with 4 chunks/480 tokens and zero overview. Searching up to level 2 returns 2 leaves + 2 cluster summaries + 1 section summary: avg relevance 0.836, 840 tokens. The full tree adds the root summary (0.77) into the top-5. Note the mechanism: summaries aren't a separate index you choose between — collapsed-tree retrieval lets relevance decide the altitude per query.",
      "Costs are front-loaded: clustering + LLM summarization at index time (and re-summarization when docs change), in exchange for much better multi-hop/thematic QA (the paper reports large gains on QuALITY/NarrativeQA-style tasks). Watch summary faithfulness — a hallucinated summary poisons every query that retrieves it — and keep leaf provenance so answers can cite source chunks, not just summaries.",
    ],
    dryRun: [
      "Index build: 4 leaf chunks (A1, A2, B1, C1) embedded and clustered → cluster summaries A, B, C → section summaries AB, C → root summary. Each node embedded into one collapsed index.",
      "Query (thematic + specific mix). Leaves only: top-4 = A1 (0.91), A2 (0.88), B1 (0.62), C1 (0.55); avg relevance 0.740, 480 tokens. Specifics yes, overview no.",
      "Search to level 1: cluster A summary (0.86) and B summary (0.74) enter; top-5 avg relevance 0.802, 720 tokens, mix 3 leaves/2 summaries.",
      "Search to level 2 (default): section AB summary (0.79) displaces leaf B1; top-5 = A1, A2, cluster A, section AB, cluster B; avg 0.836, 840 tokens, mix 2/2/1.",
      "Full tree: root summary (0.77) joins top-5 (avg 0.842, 920 tokens). Each level trades tokens for altitude — collapsed retrieval spends them only when summaries actually out-rank leaves for this query.",
    ],
    math: [
      "Build: embed chunks → GMM cluster → LLM-summarize clusters → recurse on summaries until root",
      "Collapsed-tree retrieval: top-k over ALL nodes (leaves + summaries) by cosine similarity",
      "Viz: avg relevance 0.740 (L0) → 0.802 (L1) → 0.836 (L2) → 0.842 (L3); tokens 480 → 920",
      "Soft clustering: a chunk can belong to multiple clusters (multi-topic chunks aren't forced into one)",
    ],
    code: `# RAPTOR build + collapsed-tree retrieval (sketch)
nodes = chunks                                    # level 0 leaves
all_nodes = list(chunks)
while len(nodes) > 1:
    clusters = gmm_cluster(embed(nodes))          # soft clustering
    summaries = [llm_summarize(c) for c in clusters]
    all_nodes += summaries                        # summaries join the index
    nodes = summaries                             # recurse upward

index.add(all_nodes)                              # ONE collapsed index
context = index.similarity_search(query, k=5)     # leaves+summaries compete
answer = llm.invoke(f"Answer from:\\n{context}\\n\\nQ: {query}")
# Keep leaf provenance on summary nodes for citations.`,
    example: "Legal/financial document QA over 10-K filings and contracts: 'What are the principal risk factors and how did they change?' needs section-level synthesis, while 'exact covenant threshold?' needs a leaf chunk. One RAPTOR index serves both altitudes; flat chunk RAG forces you to choose chunk size and lose one end.",
    mistakes: [
      "Summaries without provenance: answers citing a summary that hallucinated a detail, with no leaf to verify against. Store source chunk ids on every summary node.",
      "Rebuilding the whole tree on every doc update: summarization is the expensive step. Version trees per document/section and rebuild incrementally.",
      "Hard clustering multi-topic chunks into one cluster: their other topics vanish from summaries. Soft (GMM) assignment exists for this reason.",
      "Using RAPTOR for purely pinpoint QA: index-time cost and summary dilution buy nothing when every answer lives in one chunk. Match structure to question type.",
    ],
    interview: [
      { q: "Collapsed-tree vs tree-traversal retrieval in RAPTOR?", a: "Traversal descends level by level (root → children), risking early wrong turns. Collapsed puts all nodes in one index and takes global top-k — simpler and lets leaves out-rank summaries when specifics matter. The paper finds collapsed at least as good." },
      { q: "RAPTOR vs GraphRAG?", a: "Both add structure above chunks. RAPTOR: hierarchical summaries (altitude). GraphRAG: entity/relation graph + community summaries (connections). Thematic overview → RAPTOR; multi-hop entity reasoning → GraphRAG; they can stack." },
    ],
    quiz: { q: "In collapsed-tree retrieval, a leaf chunk and the root summary…", options: ["Leaf always wins", "Compete in one top-k by similarity", "Root always wins", "Are retrieved in separate calls and concatenated"], answer: 1, why: "All nodes share one index; relevance to the query decides the altitude mix per query." },
  },
};
