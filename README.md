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
`python3 src/run_robust.py` (section below).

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

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
