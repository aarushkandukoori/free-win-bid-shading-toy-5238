# Free wins and bid shading in a toy first price channel

On synthetic data, the demo shows how a free-win probability changes the surplus-optimal first-price bid, and how much surplus a bidder loses when its price model leaves free wins out.

Inspired by Li et al., HOB: A Holistically Optimized Bidding Strategy under Heterogeneous Bidding Environments (arXiv:2510.15238). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/free-win-bid-shading-toy-5238/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers. The robust follow-up is
`python3 src/run_robust.py` and the hard-budget follow-up is `python3 src/run_budget_monitor.py` (sections below).

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Rate of the exponential competing price (lam) | 2.0 |
| Held-out synthetic requests used for evaluation | 200000 |
| Reference free-win probability | 0.5 |
| Estimated free-win probability at the reference | 0.501 |
| Share of requests with a zero bid (reference) | 0.1293 |
| Surplus ratio, zero-inflated fit (reference) | 0.9999 |
| Surplus ratio, drop free wins fit (reference) | 0.8826 |
| Surplus ratio, pool free wins fit (reference) | 0.935 |
| Lowest surplus ratio, zero-inflated fit | 0.9995 |
| Lowest surplus ratio, drop free wins fit | 0.7034 |
| Lowest surplus ratio, pool free wins fit | 0.8557 |

- In this toy run with lam = 2.0, the share of requests where the best bid is zero rose from 0.000 at a free-win probability of 0.0 to 0.949 at 0.8.
- A zero-inflated exponential fit to 5,000 synthetic logged prices earned almost the same surplus as bidding with the true toy parameters at every free-win level, with its lowest ratio at 0.9995.
- An exponential fit that dropped the free wins lost more surplus as free wins became common, falling to a ratio of 0.703 at a free-win probability of 0.8.
- An exponential fit that pooled free wins as zero prices did better than dropping them but still fell to 0.856 at a free-win probability of 0.8.
- At the reference free-win probability of 0.5, the fitted estimate was 0.501, 0.1293 of requests got a zero bid, and the drop and pool models reached ratios of 0.8826 and 0.935.

## Limits

- All prices and requests are synthetic data that the code generates from a simple toy model (exponential competing prices with a fixed free-win mass), not real auction logs or the paper's data.
- The run uses one setting of lam and one random draw per free-win level, so the numbers show one toy example and come with no error bars.
- This is a small illustration of the idea only. It is not a test or reimplementation of the paper's method and says nothing about its published results.

## Robust bidding when the free-win estimate is off

A follow-up asks what a bidder can guarantee when its free-win estimate p_hat is only known to lie within a band
[p_hat - eps, p_hat + eps]. Run it with

    python3 src/run_robust.py

It writes `results/robust_results.json` and `results/robust_figure.png` in about 15 seconds, with fixed seeds.
Surplus and spend are computed in closed form per request and averaged over 20,000 synthetic values, so there is
no price noise. Settings: lam = 2.0, p_hat = 0.5, bands of 0.1 and 0.2.

- In this toy, expected surplus is linear in the free-win rate for any fixed bid. So every rule tested here (max-min
  surplus, min-max regret) is the ordinary optimal bid with a shifted plug-in rate, and the worst regret over the
  band sits at one of its two ends (`src/robust.py` has the argument; the run checks the end claim numerically).
- One channel. The min-max regret plug-in is 0.5038 for a band of 0.1 and 0.5135 for a band of 0.2, close to
  p_hat. Worst mean regret over the band falls from 1.224% to 1.139% of the best surplus (band 0.1) and from
  5.063% to 4.479% (band 0.2). Bidding with the min-max regret rule costs nothing measurable when the estimate is
  right (ratio 1.0000 for band 0.1, 0.9998 for band 0.2). The max-min surplus rule (plug in p_hat - 0.1) is much
  more lopsided: ratio 0.9905 when right and 0.9627 when the true rate is 0.1 higher.
- Two channels, one shared budget (budget = 0.7 of unconstrained spend; channel A has the error, channel B's free-win
  rate of 0.2 is known; both bid with one shared multiplier mu, a toy stand-in for a shared marginal cost target).
  With the nominal plan, an error of +0.1 in channel A pushes true spend to 1.0326 of the budget, and 1.0977 at
  +0.3. The error also moves the shared multiplier: the oracle's mu is 0.1362 at +0.1 and 0.3768 at -0.1, while the
  nominal plan keeps 0.2579. Channel B's surplus then ranges from 0.9908 to 1.0123 of the oracle's within the band,
  even though channel B is estimated exactly.
- A budget-safe plan (same bids, mu set so spend planned at p_hat + 0.1 meets the budget) keeps true spend at or
  under the budget for every error in the band. When the estimate is right it gives up 0.17% of total surplus
  (ratio 0.9983) and leaves 3.15% of the budget unspent (spend 0.9685 of budget).
- Takeaway for this toy: the surplus loss from a wrong free-win rate is second order and robust shading buys little,
  while the budget and the shared multiplier react to the error at first order.

Limits of this follow-up: synthetic toy model only, one lam, one value distribution, closed-form expected values
rather than auction logs, and the "oracle" in the budget part stops spending the full budget once the unconstrained
spend falls below it (errors above about +0.22). It says nothing about the HOB paper's method or results.

## Hard budget: value lost inside the budget, and an early error monitor

If running out of budget takes the campaign offline, the budget comes first. This follow-up asks how much value a
conservative plan gives up inside the budget when the free-win estimate is off, and whether a simple monitor can spot
the error early. Run it with

    python3 src/run_budget_monitor.py

It takes a few minutes on a laptop with fixed seeds and writes `results/budget_monitor.json` and
`results/budget_monitor_figure.png` (`--figure-only` redraws the figure from the JSON). Same toy and settings as the
robust follow-up (lam = 2.0, p_hat = 0.5, channel B known at 0.2, budget = 0.7 of unconstrained spend), but each day
is simulated request by request (10,000 requests per channel, real price draws, 40 days per error level) and the
budget is hard: when a win would push spend over it, the campaign goes offline for the rest of the day. Value is
realized surplus over the oracle's expected surplus for the day.

- The monitor uses only channel A's own wins and losses. A request with bid b is lost with probability
  (1 - p) exp(-lam b), so p_est = 1 - losses / sum exp(-lam b_i). Every 2% of the day it flags when p_est is more than
  3 standard errors from p_hat, then re-plans the rest of the day: bids use p_est, and the shared multiplier is set so
  spend planned at p_est + 2 standard errors meets the budget left.
- Inside the band (error of 0.1 or less), the budget-safe plan keeps between 0.9817 and 0.9922 of the oracle's
  value. The nominal plan drops to 0.9703 at +0.1, runs out on all 40 days there and is offline 2.1% of the day on
  average. The budget-safe plan is offline 2.3% of the day at +0.2, outside its band.
- At an error of 0.1 the monitor flags on every day after a median of 4% of the day (10 to 12% at 0.05). With the
  estimate right it flagged on 2 of 40 days. After re-planning, value stays at 0.9912 or more of the oracle's for every
  error up to 0.2, and mean time offline is at most 0.07% of the day. It still reaches the budget close to the end of
  the day on 20 to 40% of days, so an end-of-day reserve is the next thing to add.

Limits of this follow-up: synthetic toy only, one lam, one value distribution, one budget level, 40 simulated days per
error level (differences of about 0.1% are within noise), and the price shape is known apart from the free-win rate.
A two-page note is in `docs/budget_note.pdf`.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
