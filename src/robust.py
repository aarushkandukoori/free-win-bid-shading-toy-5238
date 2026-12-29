"""Robust bid shading when the free-win probability is only known up to a band.

Toy illustration on synthetic data. Same toy model as toy_bidding.py:
    W(b; p) = p + (1 - p) * (1 - exp(-lam * b))      (win probability)
    S(b; v, p) = (v - b) * W(b; p)                    (expected surplus)

The bidder has an estimate p_hat of the free-win probability and only knows
that the true value lies in the band [p_hat - eps, p_hat + eps]. The true p is
shared by every request in the channel.

A useful fact of this toy model: S is linear in p for any fixed bid. So for
any mix q of free-win rates, the q-average surplus equals the surplus at the
average rate, and the best reply to q is the nominal bid at that average.
Because S is concave in b, the minimax theorem then says the min-max regret
rule over the band is itself a nominal bid at one plug-in rate p_bar inside
the band. Regret, as a function of the true p for fixed bids, is convex
(S* is a max of linear functions, S is linear), so its worst case over the
band sits at one of the two ends. p_bar is the plug-in that makes the worse
end as small as possible.

Three bid rules, all plug-ins of the nominal optimal bid:
  * nominal        - plug in p_hat.
  * max-min surplus - plug in p_hat - eps (S rises with p, so this is the
                      worst case for surplus).
  * min-max regret  - plug in p_bar, found by a 1-D search below.

These assumptions belong to this toy, not to the HOB paper.
"""

import numpy as np

from toy_bidding import optimal_bid, win_prob


def expected_surplus(values, bids, p, lam):
    """Expected surplus per request under the toy model (no sampling)."""
    return (values - bids) * win_prob(bids, p, lam)


def expected_spend(bids, p, lam):
    """Expected first-price payment per request: the bid is paid on every win."""
    return bids * win_prob(bids, p, lam)


def total_regret(values, bids, p, lam):
    """Mean regret per request against the best bids for the true p."""
    best = optimal_bid(values, p, lam)
    return float(np.mean(expected_surplus(values, best, p, lam)) -
                 np.mean(expected_surplus(values, bids, p, lam)))


def band_ends(p_hat, eps):
    return max(0.0, p_hat - eps), min(0.99, p_hat + eps)


def maxmin_plugin(p_hat, eps):
    """Best worst-case surplus over the band: plug in the low end."""
    return band_ends(p_hat, eps)[0]


def minmax_regret_plugin(values, p_hat, eps, lam, n_grid=801):
    """Plug-in rate p_bar whose bids have the smallest worst-case regret.

    Worst case over the band is at an end (regret is convex in the true p),
    so we score each candidate by the larger of the two end regrets.
    Returns (p_bar, worst-case mean regret per request).
    """
    lo, hi = band_ends(p_hat, eps)
    best_p, best_r = p_hat, np.inf
    for pb in np.linspace(lo, hi, n_grid):
        bids = optimal_bid(values, pb, lam)
        r = max(total_regret(values, bids, lo, lam),
                total_regret(values, bids, hi, lam))
        if r < best_r:
            best_p, best_r = float(pb), r
    return best_p, best_r
