# Credit Risk Strategy — LendingClub

Credit risk analysis and strategy built on the LendingClub loan dataset.

**[Read the full business report](https://claude.ai/artifact/AHNNSnJkcNLyyvvoyozjZL)** — scorecard performance, approval-cutoff strategy, risk-based pricing, and loan-amount guidance, written up for a non-technical audience.

**New here? Start with [`notebooks/00_summary.ipynb`](notebooks/00_summary.ipynb)**: the approval flow, the scorecard, four example applicants and the results on one page.

## How a loan gets approved

```mermaid
flowchart TD
    A["1. Score the borrower<br/>9 borrower features"] --> B{"2. Risk cap by term<br/>Default risk 20% or less?<br/>Score 518+ (36 months), 546+ (60 months)"}
    B -- Yes --> C["3. Amount and income checks<br/>Limit by score band, proof of income"]
    B -- No --> D{"60-month request<br/>with score 518+?"}
    D -- Yes --> E["Offer 36 months"]
    D -- No --> X["Decline"]
    C --> F{"4. Price check<br/>NPV at least 1% of the loan?"}
    F -- Yes --> G["Approve"]
    F -- No --> H["Raise to the minimum price,<br/>or decline"]
```

The cap comes before price, so a high price cannot buy approval for a borrower who is too risky. The score, the cap and the NPV check (as approve or decline) were backtested. Loan limits, proof of income, the 36-month offer and repricing are proposed and not yet tested. Cutoffs shown use loans issued in 2007–2015.

## The scorecard: 9 borrower features

| Group | Features |
|---|---|
| Debt load | `loan_to_income`, `dti` |
| Credit record | `fico_percentile` |
| Recent credit seeking | `acc_open_past_24mths`, `num_tl_op_past_12m`, `mths_since_recent_inq`, `mths_since_recent_bc` |
| Financial cushion | `bc_open_to_buy`, `home_ownership` |

**Loan term, loan amount and income verification are not features.** They are underwriting levers applied after the score: a stricter cutoff for 60-month loans, loan limits by score band, and a proof-of-income rule.

## Results against the loans LendingClub actually funded

Each year uses only what was known on 1 January (see [`npv_underwriting.ipynb`](notebooks/npv_underwriting.ipynb), Section 7).

| Policy | Test years | LendingClub actual | Proposed | Loans kept |
|---|---|---|---|---|
| Risk cap by term, 12% target (profit) | 2016–2018 | -$335.1M | **-$49.7M** | 71–80% |
| Risk cap + NPV (NPV at 8%) | 2013–2014 | -$92.4M | **+$22.2M** | 18–48% |

These are backtests on finished individual loans, and much of the NPV gain comes from lending less. The 9 features, the 12% target and the NPV rule were chosen using data from some of these years. From 2015 on, adding NPV picked worse loans than the risk cap alone.

## Data

Dataset is pulled from Kaggle via `kagglehub` (see `download_data.py`):

```
wordsforthewise/lending-club
```

## Notebooks

- `notebooks/00_summary.ipynb`: high-level summary of the approval flow, scorecard and results. It reads `results/summary.json`, so it runs in seconds.
- `notebooks/eda.ipynb` — exploratory analysis of loan volume, default rates by grade/term/purpose, and key risk drivers.
- `notebooks/scorecard.ipynb` — the final WOE/logistic-regression credit scorecard (9 features, out-of-time validated, Individual applications only), plus four business applications built on it: approval-cutoff strategy, risk-based pricing, loan-amount/exposure guidance, and term-specific cutoffs.
- `notebooks/challenger_lightgbm.ipynb` — an explainable LightGBM challenger to the scorecard: monotonic constraints, walk-forward comparison, swap-set analysis, SHAP explanations, adverse-action reason codes, and PSI monitoring. (On macOS, LightGBM needs `brew install libomp`.)
- `notebooks/macro_early_warning.ipynb`: tests whether macro/sentiment data (FRED) or the lender's own early-vintage performance would have caught the 2016–2017 deterioration, for PD calibration and cutoff strategy.
- `notebooks/npv_underwriting.ipynb`: expected NPV at approval by score, term and price, tested against the risk cap by term for 2013–2018, with a leakage-free test that uses only what was known on each decision date.

## Scorecard design decisions

- **Out-of-time validation, not random split.** Model trains on loans issued 2007–2015 and is validated on loans issued in 2016. 2017–2018 vintages are left out of this main test and appear only in the year-by-year tests: LendingClub loans that are still current or freshly charged off skew the resolved-loan mix for recent vintages (many haven't had time to reach a final outcome yet), which biases any out-of-sample read on those periods.

- **No LendingClub-assigned risk fields.** `grade`, `sub_grade`, `int_rate`, and `installment` are excluded from the feature set — those are LendingClub's own underwriting output, and including them would leak the answer into the model rather than building an independent risk view.

- **The score describes the borrower only.** Three inputs that belong to underwriting were taken out of the score and moved to policy:

  | Input (not in the score) | Why | Where it is used |
  |---|---|---|
  | `term_months` | Product parameter set by the lender | PD by term, with a stricter cutoff for 60-month loans |
  | `loan_amnt` | Product parameter; its risk is already in `loan_to_income` | Loan limits by score band |
  | `verification_status` | A lender process step; verified borrowers default *more*, most likely because LendingClub checked riskier applicants | Proof-of-income rule |

  `loan_to_income` stays in the score as a measure of affordability.

- **Redundant features were removed.** Of the 19 borrower features left, 10 added almost nothing. They were dropped one at a time using only pre-2016 data (fit on 2007–2014, compared on 2015) until every coefficient had the expected sign. See `scorecard.ipynb`, Section 17.

  | Test Gini | 22 features (original) | 21 (no term) | 19 (no underwriting inputs) | **9 (final)** |
  |---|---|---|---|---|
  | 2016 | 0.3867 | 0.3579 | 0.3531 | **0.3504** |
  | 2017 | 0.3694 | 0.3592 | 0.3540 | **0.3501** |
  | 2018 | 0.3572 | 0.3475 | 0.3378 | **0.3320** |

- **FICO is included as a rolling percentile, not a raw score.** Bureau scoring models get revamped periodically (e.g. FICO 8 → 9 → 10), and the dataset has no field indicating which score version was used or when it changed — so there's no way to detect a revamp from the data directly. Using a fixed score cutoff (e.g. "FICO < 667") risks going stale silently if the bureau shifts its scale.

  The mitigation: each loan's FICO is converted to its **percentile rank against a trailing 6-month window of prior originations** (`fico_percentile`) before it's WOE-binned into the model. Score revamps typically preserve relative ordering between borrowers even when they shift the absolute point scale, so a percentile rank stays meaningful across a version change in a way a fixed bin edge does not.

  This came at effectively no performance cost — in the first version of the scorecard, the percentile version matched (out-of-sample, even slightly beat) the raw-FICO version:

  | | Raw FICO | No FICO | FICO-percentile |
  |---|---|---|---|
  | Train Gini | 0.3795 | 0.3475 | 0.3785 |
  | Test Gini (out-of-time, 2016) | 0.3520 | 0.3186 | **0.3527** |

  Trade-off worth tracking: this requires maintaining a live rolling reference distribution at scoring time, and because the percentile is always relative to a moving population, it would mask a genuine population-wide credit-quality shift (everyone getting riskier just re-centers the percentiles). The raw score's own trend/PSI should still be monitored separately as a signal, even though it isn't a model input.

- **This completes the systematic sweep — full field-by-field results for borrower fields (underwriting inputs are listed separately above):**

  | Field | IV | Verdict |
  |---|---|---|
  | `loan_to_income` | 0.125 | Selected |
  | `fico_percentile` | 0.110 | Selected |
  | `acc_open_past_24mths` | 0.083 | Selected |
  | `dti` | 0.075 | Selected |
  | `num_tl_op_past_12m` | 0.058 | Selected |
  | `bc_open_to_buy` | 0.055 | Selected |
  | `mo_sin_rcnt_tl` | 0.043 | Removed: redundant |
  | `total_bc_limit` | 0.041 | Removed: redundant |
  | `tot_hi_cred_lim` | 0.040 | Removed: redundant |
  | `mths_since_recent_inq` | 0.040 | Selected |
  | `mo_sin_rcnt_rev_tl_op` | 0.033 | Removed: redundant |
  | `percent_bc_gt_75` | 0.033 | Removed: redundant |
  | `num_actv_rev_tl` | 0.032 | Removed: redundant |
  | `num_rev_tl_bal_gt_0` | 0.031 | Removed: redundant |
  | `annual_inc` | 0.031 | Removed: redundant |
  | `mths_since_recent_bc` | 0.029 | Selected |
  | `mort_acc` | 0.027 | Removed: redundant |
  | `revol_util` | 0.022 | Removed: redundant |
  | `home_ownership` | 0.021 | Selected |
  | `purpose` | 0.020 | Not selected |
  | `inq_last_6mths` | 0.018 | Not selected |
  | `num_op_rev_tl` | 0.014 | Not selected |
  | `num_sats` | 0.012 | Not selected |
  | `num_actv_bc_tl` | 0.012 | Not selected |
  | `mo_sin_old_il_acct` | 0.008 | Not selected |
  | `open_acc` | 0.008 | Not selected |
  | `total_bal_ex_mort` | 0.007 | Not selected |
  | `emp_length_years` | 0.006 | Not selected |
  | `total_il_high_credit_limit` | 0.006 | Not selected |
  | `num_bc_sats` | 0.006 | Not selected |
  | `num_bc_tl` | 0.005 | Not selected |
  | `pct_tl_nvr_dlq` | 0.005 | Not selected |
  | `num_accts_ever_120_pd` | 0.005 | Not selected |
  | `num_tl_30dpd` | 0.004 | Not selected |
  | `revol_bal` | 0.003 | Not selected |
  | `mths_since_recent_bc_dlq` | 0.002 | Not selected |
  | `mths_since_recent_revol_delinq` | 0.002 | Not selected |
  | `delinq_2yrs` | 0.001 | Not selected |
  | `num_tl_120dpd_2m` | 0.001 | Not selected |
  | `pub_rec`, `pub_rec_bankruptcies`, `tax_liens` | ~0.001 | Not selected |
  | `total_acc` | 0.0004 | Not selected |
  | `chargeoff_within_12_mths` | 0.00002 | Not selected |
  | `delinq_to_loan` | ~0.000000 | Not selected |
  | `bc_util` | 0.029 | Not selected |
  | `addr_state`, `credit_history_years`, `acc_now_delinq` | — | Not selected |
  | `total_rev_hi_lim`, `num_rev_accts`, `num_il_tl`, `mo_sin_old_rev_tl_op`, `num_tl_90g_dpd_24m`, `avg_cur_bal` | — | Not selected |
  | `open_act_il`, `il_util`, `open_acc_6m`, `open_il_12m/24m`, `open_rv_12m/24m`, `total_bal_il`, `all_util`, `inq_fi`, `total_cu_tl`, `inq_last_12m`, `mths_since_rcnt_il` | — | Not selected |
  | `grade`, `sub_grade`, `int_rate`, `installment` | — | Not selected |
  | `total_pymnt`, `recoveries`, `hardship_*`, `settlement_*`, etc. | — | Not selected |

  Final model: 9 features, out-of-time test Gini = **0.3504** (AUC 0.6752, KS 0.2514).

## Benchmark: our scorecard vs. LendingClub's own risk assessment

Everything above was built without `grade`, `sub_grade`, or `int_rate` as model inputs — those are LendingClub's own underwriting output, and using them would be leakage. Purely as an **evaluation-only benchmark** (never fed into the model), here's how our from-scratch scorecard compares against LC's own risk measures, scored on the exact same out-of-time (2016) test population:

| | AUC | Gini | KS |
|---|---|---|---|
| LC `grade` (A–G, ordinal) | 0.6818 | 0.3635 | 0.2726 |
| LC `sub_grade` (A1–G5, ordinal) | 0.6912 | 0.3824 | 0.2761 |
| LC `int_rate` (continuous) | 0.6912 | 0.3823 | 0.2776 |
| Our scorecard (9 features) | 0.6752 | 0.3504 | 0.2514 |

**Our scorecard ranks slightly below LendingClub's `grade` and clearly below `sub_grade` and `int_rate` on this population.** The comparison is not like for like: LendingClub's grade and rate describe a specific loan, including its term, while our score describes the borrower only. The original 22-feature version, which included term, reached a Gini of 0.3867, marginally ahead of all three on Gini and AUC, though not on KS. (Caveat: this is one test window, the 2016 vintage.)

## Challenger model: explainable LightGBM (`notebooks/challenger_lightgbm.ipynb`)

The standard next question for any production scorecard: does a gradient-boosted model earn its extra complexity, and can it be made explainable enough to deploy? The challenger uses the **same 9 features and the same out-of-time design**, with hyperparameters tuned on a 2015 validation year only (2016+ untouched until final evaluation).

**Monotonic constraints.** Every numeric feature is constrained to move risk in the direction credit logic says it should (e.g. higher DTI can never lower predicted risk). All 8 constraints were set from domain logic and then verified against the training data. The champion scorecard now passes the same test: with redundant features removed, none of its coefficients is reversed.

**Result: the challenger ranks better in every walk-forward year, by a modest margin that widens over time.** The smaller feature set costs it more than the scorecard: with 21 features its Gini was 0.377, 0.387 and 0.400.

| Test year | Champion Gini | Monotonic LightGBM Gini | Uplift | Profit uplift at 50% approval |
|---|---|---|---|---|
| 2016 | 0.3504 | **0.3602** | +0.010 | **+$3.0M** |
| 2017 | 0.3501 | **0.3626** | +0.013 | **+$3.0M** |
| 2018 | 0.3320 | **0.3646** | +0.033 | **+$3.2M** |

- **vs. LendingClub's own pricing:** on 2016 the challenger (0.360) is just below LC's `grade` (0.364) and below its `int_rate` (0.382).
- **Swap set (2016, 50% approval):** only 3.9% of applicants change decision. The applicants the challenger swaps in default at **19.9%** and made +$2.2M; those it swaps out default at **22.8%** and lost $0.8M.
- **Cost of explainability:** monotonic constraints cost at most 0.010 Gini vs. an unconstrained LightGBM, which is a small price for guaranteed, defensible feature behaviour.
- **SHAP + reason codes:** TreeSHAP contributions sum exactly to the model's log-odds; each declined applicant gets three plain-language adverse-action reasons (e.g. "Loan amount is high relative to income").
- **Monitoring, and what PSI misses:** score PSI stays below 0.04 every year, a fully "stable" population, yet the default rate jumped from 18.4% to 23.3%. PSI tracks *who applies*, not *how they perform*, so outcome-based monitoring (early delinquency, predicted vs. actual PD) has to sit alongside it. `loan_to_income` PSI is trending up (0.014 → 0.088) and is the first input heading for the 0.10 watch threshold.

## Leading indicators: macro data vs. early-warning signals (`notebooks/macro_early_warning.ipynb`)

The walk-forward backtest showed that backward-looking cutoffs kept losing money as 2016–2017 deteriorated, and concluded that production use needs leading indicators. This notebook tests two candidates on a consistent **12-month default** measure, which counts every loan and avoids the right-censoring in the resolved-only rate (2016 looks like 23% resolved-only, and is 3.3% on a 12-month basis):

- **Macro & sentiment (FRED):** state unemployment matched on `addr_state`, University of Michigan consumer sentiment, St. Louis Fed financial stress, and bank consumer-loan delinquency, each lagged by its publication delay.
- **Early warning:** how fast recently issued loans stop paying, relative to what the model expected for their mix. A first-payment-default read is available about 3 months after issue.

**Macro data would not have helped.** Defaults rose while the economy improved: the quarterly default rate correlates −0.55 with unemployment and +0.49 with sentiment, the opposite of what macro forecasting assumes. Adding macro features changed out-of-time Gini by no more than about 0.003 and made the level drift slightly worse.

**The early-warning signal would have.** It reached about 1.5× expected in 2016Q3, and cut the 2017 PD calibration error from −33% to −1%.

| Cutoff policy (2015–2017) | Approval | Approved 12-month default |
|---|---|---|
| Static | 72.1% | 2.13% |
| Macro-aware | 73.3% | 2.16% |
| **Early-warning, tighten-only** | 56.3% | **1.80%** (−34% defaults approved) |
| Hindsight static at the same approval | 56.3% | 1.78% |

The trigger doesn't find better borrowers. It tells you how much to tighten, and when, without hindsight. For IFRS 9 this argues for putting early-vintage monitoring alongside macro scenario overlays, since the macro overlays miss lender- and segment-specific shifts such as LendingClub's 2016 funding crisis. Caveats: `bad12` is reconstructed from an end-of-data snapshot, the approval-volume trade-off isn't priced, and 2009–2017 contains no recession.

## Business applications (see `notebooks/scorecard.ipynb`, sections 8–10 and 16)

- **Approval cutoffs.** Accepting every 2016 applicant would have realized a **$71.5M loss** (real historical cash flow). A score-based cutoff (score ≥ 531.0, 52.7% approval rate, 14.8% bad rate among approved) turns that into a **+$50.8M profit** — a **$122.3M swing**. That cutoff is picked with hindsight on 2016 itself; the walk-forward below is the honest version. The swing is achieved purely by applying the scorecard to the accept/decline line LendingClub already draws.

  **Robustness check — applied unchanged to 2017 vintage loans** (never seen in training or in choosing the cutoff): the scorecard itself holds up — same cutoff produces a similar approval rate (58.5%) and bad rate (15.3%), and the swing vs. accept-all is even larger (+$147.4M vs. +$122.3M). But 2017 was a structurally worse vintage overall (accept-all loss more than doubled, to -$186.8M), so even with the cutoff applied, 2017 is still a **net loss** (-$39.3M) — not the clear profit 2016 showed. Takeaway: the cutoff is a genuine, transferable risk-ranking tool, but a fixed cutoff isn't guaranteed to hit breakeven in every future vintage — it should be re-validated as each new vintage matures, not deployed once and left alone.

  **Second forward test — re-optimize on 2017, apply to 2018.** 2017's harsh economics push the profit-maximizing cutoff much higher (score ≥ 559.4, only a 10.5% approval rate) than 2016's more lenient 531.0. Applied forward to 2018 — a much smaller, more right-censored sample (49,230 resolved loans, 15.2% bad rate vs. ~23% for 2016/2017, a clear immaturity artifact, not real improvement) — that conservative cutoff comes close to breakeven (-$0.88M) while the older 2016 cutoff loses considerably more on the same population (-$23.6M) despite approving ~5.3x more loans. Given the tiny, skewed 2018 sample this is **suggestive, not statistically conclusive** — but it's directionally consistent with the same lesson: re-calibrate the cutoff to current conditions rather than freezing it.

  **The definitive version — a proper walk-forward backtest (`notebooks/scorecard.ipynb`, Section 12).** The two checks above both had a subtle look-ahead problem: their cutoffs were chosen using the same year they were then evaluated on. Section 12 removes most of this — for each year Y, both the scorecard *and* the cutoff are refit using only loans issued strictly before Y (an expanding window), then applied unchanged to year Y. One limit remains: some of those loans finished only after year Y began, so a lender would not yet have known their outcome, and the walk-forward results here are somewhat optimistic. The headline results at the top of this README remove that leak.

  | Test year | Trained on | Cutoff (backward-only) | Approval rate | Bad rate | Accept-all profit | Cutoff profit |
  |---|---|---|---|---|---|---|
  | 2016 | 2007–2015 | 503.6 | 94.8% | 21.8% | -$71.5M | **-$28.7M** |
  | 2017 | 2007–2016 | 504.4 | 94.7% | 21.4% | -$186.8M | **-$149.3M** |
  | 2018 | 2007–2017 | 510.7 | 88.8% | 13.3% | -$76.9M | **-$53.8M** |

  Train AUC stays remarkably stable across all three refits (0.670 → 0.672 → 0.671) — the scorecard's underlying relationships aren't drifting. But **every year, the cutoff set on earlier loans still loses money**, just less than accept-all. A cutoff picked purely from blended historical experience is far more lenient (504–511) than one picked with hindsight on the specific bad year ahead (531–559) — it can't know in advance that conditions are about to worsen. This is likely a mix of a real credit-cycle deterioration in LendingClub's 2015–2018 vintages and the right-censoring selection bias described elsewhere in this README. **The honest conclusion: a purely backward-optimized cutoff is not sufficient during a deteriorating cycle — production use needs a deliberate safety margin beyond the historical optimum, plus leading indicators, not trailing data alone.**

  **This deterioration is documented history, not a data artifact.** In May 2016, LendingClub's founder/CEO Renaud Laplanche and three other executives were forced out after the board found loans sold with falsified origination dates and other governance failures — the stock fell 35% in a day, market cap fell from $8.5B to ~$1.6B, and the shock spread industry-wide (rival Prosper cut 170 jobs). LendingClub tightened underwriting in response (max DTI cut from 40% to 35% in June 2016), and vintage performance did improve quarter-over-quarter after that. But per LendingClub's own SEC filings, loan fair value kept declining through mid-2017 due to *both* rising investor-required yields *and* rising expected credit losses — a classic post-crisis pattern that matches this notebook's own finding that 2017 was worse than 2016 in dollar terms. Sources: [CNBC](https://www.cnbc.com/2016/05/10/lendingclub-founders-abrupt-departure-tarnishes-emerging-industry.html), [TechCrunch](https://techcrunch.com/2016/05/09/lending-club-shares-are-crashing-after-its-ceo-resigns), [SEC 10-Q Q3 2017](https://www.sec.gov/Archives/edgar/data/0001409970/000140997017001382/q31710q.htm), [SEC 8-K June 2016](https://www.sec.gov/Archives/edgar/data/0001409970/000140997016002239/form8-kon6716interestrate.htm), [SEC 10-K FY2018](https://www.sec.gov/Archives/edgar/data/1409970/000140997019000222/a201810-k.htm).

  **Bad-rate-target cutoffs vs. profit-maximization (`notebooks/scorecard.ipynb`, Section 13) — profit-maximization wins.** Tested an alternative to Section 12's approach: instead of maximizing dollar profit, find the empirical bad-rate/return relationship in closed contracts (strong negative correlation, -0.92 to -0.97 across the three windows) and set the cutoff at the breakeven point instead. Getting this right took two rounds of catching real mistakes — a global linear extrapolation that overshot the achievable bad-rate range entirely, then a subtler mismatch between a single decile's own ("marginal") bad rate and what a cutoff can actually deliver ("cumulative"). Once fixed properly, the honest result: because every training window is *already net-profitable overall* (only the worst-scoring decile is at or below breakeven), "the most lenient cutoff that still breaks even" always resolves to **approving everyone** — identical to accept-all, and worse than Section 12's cutoffs in all three years. Breakeven-seeking stops tightening the instant it crosses zero, with no regard for how much more profit further tightening would capture. **Takeaway: a bad-rate target only adds value as an independent risk-appetite policy choice (a credit committee deciding "no worse than 15% expected bad rate," for instance) — not as something purely derived from historical breakeven, which will always be too lenient when history is net-positive.**

  **Testing that policy choice for real: a fixed 15% bad-rate ceiling (Section 14) — and it wins outright.** Translating a deliberately-chosen 15% cap into a cutoff via each training window's own curve (hit exactly, no clipping, on every window) and applying it to the next year beats *both* data-derived methods above, in all three years:

  | Test year | Profit-max (Sec. 12) | Historical breakeven (Sec. 13) | **Policy 15% target (Sec. 14)** |
  |---|---|---|---|
  | 2016 | -$28.7M | -$71.5M | **+$24.6M** |
  | 2017 | -$149.3M | -$186.8M | **-$84.8M** |
  | 2018 | -$53.8M | -$76.9M | **-$38.5M** |

  2016 is the standout: of these three methods, it's the *only* one that turns a genuine profit on a forward year, not just a smaller loss. The reason it wins: it sidesteps both prior methods' failure modes at once — profit-maximization under-tightens by chasing a noisy historical dollar optimum, and breakeven under-tightens by stopping the instant it crosses zero; a fixed, deliberately conservative ceiling has neither weakness. Caveat: 15% was chosen informally here (clearly below every window's accept-all rate) with the benefit of already knowing these were tough years — a real deployment would stress-test several candidate targets against multiple historical windows first, rather than validating one number after the fact.

  **Was 15% cherry-picked? A sensitivity sweep (Section 15) says no — if anything it was too lenient.** Swept fixed bad-rate targets from 3% to 22% across all three years. Every target from 8% to 12% beats 15% in all three years (2016 peaks at 12%: +$50.0M; 2017 peaks much tighter, around 6-7%: +$1.9M; 2018 never quite breaks even, coming closest at 3-4%). There's no single universally-optimal target — each year peaks at a different point. But the broader claim holds up well: **every target from 3% to 15% beats Section 12's profit-maximizing cutoff in all three years simultaneously** — a wide, 12-point-wide band with a fully consistent pattern. Only at 18%+ does the advantage disappear (18% loses to Section 12 in every year; 20%/22% collapse to the same "approve everyone" result as Section 13). **The sturdier conclusion: it's not that 15% specifically is right — any reasonably conservative fixed ceiling in roughly the 3-15% range reliably beats optimizing directly on historical profit or breakeven.**
- **Risk-based pricing.** Splitting each LendingClub grade into thirds by our score reveals default-rate gaps of up to 19 points that LC's actual rate charged barely reflects — e.g. within grade C, the worst third defaults at 33.0% vs. 19.8% for the best third, while the rate charged differs by well under half a point. The worst third of grades C–G is a **net loss** historically, even at rates up to 28.8%.
- **Loan-amount / exposure guidance.** Loan size amplifies whatever the score predicts: for the worst-scoring fifth of applicants, losses grow from -$637/loan (small) to -$2,865/loan (large); for the best-scoring fifth, profit grows from +$193/loan to +$955/loan. Exposure limits should scale with score, not just the approve/decline line.

### Term-specific cutoffs

Loan term is an underwriting lever here (Section 16). PD is calibrated separately for 36- and 60-month loans, and policy sets one maximum PD for both. The same cap gives a score cutoff 24 to 28 points higher for 60-month loans. The cap is set on past data so the approved book meets a target bad rate, then applied to the next year. Leakage-free results (`npv_underwriting.ipynb`, Section 7):

| Target | Test year | Approval | LendingClub actual | PD cap by term | Single cutoff, same approval |
|---|---|---|---|---|---|
| 10% | 2016 | 62.6% | -$71.5M | **+$63.4M** | +$45.6M |
| 10% | 2017 | 57.9% | -$186.8M | **-$29.9M** | -$45.9M |
| 10% | 2018 | 52.2% | -$76.9M | **-$15.5M** | -$20.8M |
| 12% | 2016 | 80.0% | -$71.5M | **+$46.9M** | +$19.0M |
| 12% | 2017 | 75.6% | -$186.8M | **-$66.8M** | -$86.3M |
| 12% | 2018 | 70.8% | -$76.9M | **-$29.7M** | -$36.0M |
| 15% | 2016 | 95.3% | -$71.5M | **-$18.8M** | -$34.9M |
| 15% | 2017 | 92.9% | -$186.8M | **-$135.0M** | -$145.4M |
| 15% | 2018 | 90.1% | -$76.9M | **-$54.2M** | -$58.7M |

The PD cap by term does better in all nine tests at the same approval rate. The 24 to 28 point gap and the comparisons below come from `scorecard.ipynb`, Section 16, which learns from some outcomes that came later. Against a single cutoff at the same *target*, it approves more loans every time and earns more at 10% and 12%, but at 15% it is slightly behind in 2016 and level in 2017. PD by term also corrects most of the 60-month gap: for 2016 the score alone implies 22% default, PD by term 32%, actual 36%.

Two other inputs were tested in the PD and left out. Loan amount came out with a reversed sign and lowered profit in all three years, so it is used for loan limits instead. Verification status changed profit by less than $1M a year, so it is better used as a proof-of-income rule.

Caveats: the design was chosen after seeing these years; results use resolved loans only, which makes recent 60-month results the least reliable; and moving a declined 60-month applicant to a 36-month loan is not modelled.

### NPV underwriting

[`notebooks/npv_underwriting.ipynb`](notebooks/npv_underwriting.ipynb) asks whether each loan is worth making at its price and term. Expected NPV at approval combines PD (from score, term and price), payment timing, recoveries, an assumed 8% discount rate (funding included) and 1% servicing cost. Leakage-free results:

| Test year | Approved | LendingClub actual | Risk cap + NPV | Against the risk cap at the same approval rate |
|---|---|---|---|---|
| 2013 | 48% | +$10.1M | **+$22.8M** | **+$26.3M** |
| 2014 | 18% | -$102.5M | **-$0.6M** | **+$10.0M** |
| 2015 | 14% | -$410.4M | -$43.0M | -$18.9M |
| 2016 | 16% | -$448.2M | -$62.1M | -$34.7M |
| 2017 | 16% | -$319.3M | -$45.0M | -$29.2M |
| 2018 | 11% | -$99.5M | -$8.4M | -$5.5M |

**NPV with a risk cap picked better loans in 2013 and 2014, and worse ones once defaults rose.** The last column removes the effect of simply lending less. In 2013 the cap rejected nobody, so that gain is NPV alone. NPV favours high-priced loans, and from 2015 those defaulted more than past data implied. The combined rule has the same signs at 4% and 6%. NPV therefore suits minimum pricing and declining underpriced loans, with the risk cap kept as the main control.

**Calibrating NPV to recent loans did not fix this (Section 8).** Scaling default and payoff rates by term and price band, using the latest 12 observable months, made expected NPV slightly less accurate in 2014 and 2015, when recent loans still looked good. It closed only a small part of the gap in 2016–2018. The factors are more useful for monitoring which price bands are drifting.

Caveats: 2016–2018 cover finished loans only; payment timing is estimated from totals and last payment dates; the combined rule was designed after an exploratory test on these years; recovery amounts are final totals because the data has no recovery dates.

Full detail, caveats, and recommendations are in the [business report](https://claude.ai/artifact/AHNNSnJkcNLyyvvoyozjZL) linked at the top.
