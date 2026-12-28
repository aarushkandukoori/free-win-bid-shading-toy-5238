# Free wins and bid shading in a toy first price channel

On synthetic data, the demo shows how a free-win probability changes the surplus-optimal first-price bid, and how much surplus a bidder loses when its price model leaves free wins out.

Inspired by Li et al., HOB: A Holistically Optimized Bidding Strategy under Heterogeneous Bidding Environments (arXiv:2510.15238). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/free-win-bid-shading-toy-5238/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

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

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
