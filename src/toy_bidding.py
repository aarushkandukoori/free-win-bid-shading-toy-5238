"""Toy helpers for first-price bidding when some impressions are won for free.

This is a toy illustration on synthetic data only.
Inspired by Li et al., HOB: A Holistically Optimized Bidding Strategy under
Heterogeneous Bidding Environments (arXiv:2510.15238).

Toy model (these assumptions belong to this toy, not to the paper):
  * With probability p0 the ad wins the impression for free (competing price 0).
  * Otherwise the competing price is Exponential with rate lam.
  * First-price payment: the bidder pays its own bid whenever it wins.
  * Win probability for a bid b >= 0:
        W(b) = p0 + (1 - p0) * (1 - exp(-lam * b))
  * Expected surplus for value v:
        S(b) = (v - b) * W(b)
    W is increasing and concave, so S is concave on [0, v] with one maximiser.
"""

import numpy as np


def win_prob(bids, p0, lam):
    """Toy win probability W(b) under the zero-inflated exponential price."""
    return p0 + (1.0 - p0) * (1.0 - np.exp(-lam * np.asarray(bids, float)))


def zero_bid_threshold(lam_v):
    """Free-win probability above which a zero bid is optimal.

    S'(0) = -p0 + v * (1 - p0) * lam, so the zero bid is optimal when
    lam * v * (1 - p0) <= p0, that is p0 >= lam*v / (1 + lam*v).
    """
    return lam_v / (1.0 + lam_v)


def optimal_bid(values, p0, lam, iters=60):
    """Surplus-maximising first-price bid in the toy model (vectorised).

    Setting S'(b) = 0 and writing x = 1 + lam * (v - b) gives
        (1 - p0) * x * exp(x) = exp(1 + lam * v),
    which is x + log(x) = c with c = 1 + lam*v - log(1 - p0).
    We solve it with Newton steps. The start x0 = c - log(c) lies left of
    the root, and Newton on this concave increasing function then converges
    monotonically. The bid is b = v + (1 - x) / lam, clipped to [0, v].
    The clip at 0 is the corner solution described in zero_bid_threshold.
    """
    values = np.asarray(values, float)
    p0 = np.asarray(p0, float)
    c = 1.0 + lam * values - np.log(1.0 - p0)
    x = c - np.log(np.maximum(c, 1.0))
    x = np.maximum(x, 1e-9)
    for _ in range(iters):
        x = x - (x + np.log(x) - c) / (1.0 + 1.0 / x)
        x = np.maximum(x, 1e-12)
    bids = values + (1.0 - x) / lam
    return np.clip(bids, 0.0, values)


def realized_surplus(values, bids, prices):
    """Total realized first-price surplus on synthetic requests.

    A request is won when the bid is at least the competing price. Free wins
    have competing price 0, so they are won by any bid, including 0.
    """
    wins = bids >= prices
    return float(np.sum((values - bids) * wins))


# ---- Three ways to fit a price model to logged competing prices ----------
# The toy assumes the competing price of every logged request is observed.

def fit_zero_inflated(prices):
    """Maximum likelihood fit of the zero-inflated exponential."""
    zero = prices <= 0.0
    p0_hat = float(np.mean(zero))
    lam_hat = 1.0 / float(np.mean(prices[~zero]))
    return p0_hat, lam_hat


def fit_exp_drop_free(prices):
    """Plain exponential fit on paid prices only. Free wins are ignored."""
    lam_hat = 1.0 / float(np.mean(prices[prices > 0.0]))
    return 0.0, lam_hat


def fit_exp_pooled(prices):
    """Plain exponential fit that pools free wins in as zero prices."""
    lam_hat = 1.0 / float(np.mean(prices))
    return 0.0, lam_hat
