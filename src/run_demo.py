"""Toy illustration on synthetic data: first-price bidding with free wins.

Inspired by Li et al., HOB: A Holistically Optimized Bidding Strategy under
Heterogeneous Bidding Environments (arXiv:2510.15238).

What this script does:
  1. Left panel. For four values of lam*v, it plots the surplus-optimal bid
     (as a fraction of value) against the free-win probability p0, and marks
     the analytic point where a zero bid becomes optimal.
  2. Right panel. For p0 from 0 to 0.8 it fits three price models to
     synthetic logged prices and measures, on held-out synthetic requests,
     the realized surplus of each model's bids divided by the surplus of
     bids computed from the true toy parameters.

All settings (rate, value distribution, sample sizes, grid, seeds) are this
toy's own choices. Nothing here reproduces or evaluates the paper.

Run from the repo root:  python3 src/run_demo.py
"""

import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toy_bidding import (  # noqa: E402
    fit_exp_drop_free,
    fit_exp_pooled,
    fit_zero_inflated,
    optimal_bid,
    realized_surplus,
    zero_bid_threshold,
)

# ---- Toy settings ---------------------------------------------------------
LAM = 2.0                    # rate of the paid competing price (mean 0.5)
VALUE_MU = -0.125            # lognormal values with mean exp(mu + s^2/2) = 1
VALUE_SIGMA = 0.5
N_FIT = 5_000                # synthetic logged requests used for fitting
N_EVAL = 200_000             # synthetic held-out requests used for scoring
P0_GRID = np.round(np.linspace(0.0, 0.8, 9), 2)
P0_REF = 0.5                 # reference point reported in results.json
BASE_SEED = 7

FITTERS = {
    "zi": ("Zero-inflated exponential fit", fit_zero_inflated, "-", "o"),
    "drop": ("Exponential fit, free wins dropped", fit_exp_drop_free, "--", "s"),
    "pool": ("Exponential fit, free wins pooled as 0", fit_exp_pooled, ":", "^"),
}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")


def simulate(rng, n, p0):
    """Draw n synthetic requests: advertiser values and competing prices."""
    values = rng.lognormal(VALUE_MU, VALUE_SIGMA, n)
    free = rng.random(n) < p0
    paid = rng.exponential(1.0 / LAM, n)
    prices = np.where(free, 0.0, paid)
    return values, prices


def run_sweep():
    """Fit each price model at each p0 and score its bids on held-out data."""
    rows = []
    for i, p0 in enumerate(P0_GRID):
        rng = np.random.default_rng(BASE_SEED + i)
        _, fit_prices = simulate(rng, N_FIT, p0)
        values, prices = simulate(rng, N_EVAL, p0)

        # Reference: bids computed from the true toy parameters.
        ref_bids = optimal_bid(values, p0, LAM)
        ref_surplus = realized_surplus(values, ref_bids, prices)
        row = {"p0": float(p0),
               "zero_share": float(np.mean(ref_bids <= 1e-12))}

        # Same held-out requests for every model (common random numbers).
        for key, (_, fitter, _, _) in FITTERS.items():
            p0_hat, lam_hat = fitter(fit_prices)
            bids = optimal_bid(values, p0_hat, lam_hat)
            row[key] = realized_surplus(values, bids, prices) / ref_surplus
            if key == "zi":
                row["p0_hat"] = p0_hat
        rows.append(row)
    return rows


def make_figure(rows, path):
    """Two-panel black and white figure, 900x540 px at dpi 120."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.5), dpi=120)

    # Left: optimal bid / value against p0 for several lam*v.
    p0_fine = np.linspace(0.0, 0.95, 300)
    styles = ["-", "--", "-.", ":"]
    for lam_v, ls in zip([0.5, 1.0, 2.0, 4.0], styles):
        v = lam_v / LAM
        bids = optimal_bid(np.full_like(p0_fine, v), p0_fine, LAM)
        ax1.plot(p0_fine, bids / v, color="black", ls=ls,
                 label=f"lam*v = {lam_v:g}")
        ax1.plot([zero_bid_threshold(lam_v)], [0.0], marker="x",
                 color="black", ms=7)
    ax1.set_xlabel("Free-win probability p0")
    ax1.set_ylabel("Surplus-optimal bid / value")
    ax1.set_title("Bid shrinks to 0 at x marks", fontsize=9)
    ax1.legend(fontsize=7, frameon=False)

    # Right: realized surplus ratio of each fitted price model.
    p0s = [r["p0"] for r in rows]
    for key, (label, _, ls, mk) in FITTERS.items():
        ax2.plot(p0s, [r[key] for r in rows], color="black", ls=ls,
                 marker=mk, mfc="white", ms=5, label=label)
    ax2.set_xlabel("True free-win probability p0")
    ax2.set_ylabel("Realized surplus / surplus with true model")
    ax2.set_title("Surplus when bidding with a fitted model", fontsize=9)
    ax2.legend(fontsize=7, frameon=False, loc="lower left")

    fig.suptitle("Toy first-price bidding with free wins (synthetic data)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = run_sweep()
    ref = next(r for r in rows if np.isclose(r["p0"], P0_REF))

    results = {
        "lam": LAM,
        "n_eval": N_EVAL,
        "p0_ref": P0_REF,
        "p0_hat_ref": round(ref["p0_hat"], 4),
        "zero_bid_share_ref": round(ref["zero_share"], 4),
        "ratio_zi_ref": round(ref["zi"], 4),
        "ratio_drop_ref": round(ref["drop"], 4),
        "ratio_pool_ref": round(ref["pool"], 4),
        "ratio_zi_min": round(min(r["zi"] for r in rows), 4),
        "ratio_drop_min": round(min(r["drop"] for r in rows), 4),
        "ratio_pool_min": round(min(r["pool"] for r in rows), 4),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    make_figure(rows, os.path.join(OUT_DIR, "figure.png"))

    print("Toy first-price bidding with free wins (synthetic data)")
    print(f"lam = {LAM}, fit n = {N_FIT}, eval n = {N_EVAL}")
    print("Surplus ratio vs bidding with the true toy model:")
    print("  p0    zero-bid share   ZI fit   drop free   pool free")
    for r in rows:
        print(f"  {r['p0']:.1f}   {r['zero_share']:14.3f}   {r['zi']:6.3f}"
              f"   {r['drop']:9.3f}   {r['pool']:9.3f}")
    print(f"Wrote {os.path.join('results', 'results.json')} and "
          f"{os.path.join('results', 'figure.png')}")


if __name__ == "__main__":
    main()
