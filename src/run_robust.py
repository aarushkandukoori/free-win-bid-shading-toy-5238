"""Robust bid shading under free-win estimation error (toy, synthetic data).

Inspired by Li et al., HOB: A Holistically Optimized Bidding Strategy under
Heterogeneous Bidding Environments (arXiv:2510.15238), and by the direction of
asking for bids with worst-case guarantees when the free-win estimate is off.

Part 1, one channel. The bidder's free-win estimate is p_hat = 0.5 and the
true free-win probability is p_hat + delta. For each delta it scores the bid
rules by expected surplus divided by the surplus of the best bid for the true
p (1.0 = no loss):
    nominal, max-min surplus (band 0.1), min-max regret (band 0.1 and 0.2).
In this toy every one of these rules is the nominal bid at a plug-in rate
(see robust.py), so the script also reports that plug-in rate.

Part 2, two channels with one shared budget. Channel A has free wins and the
error, channel B has a correctly known free-win rate. Both channels bid
b = rule(v / (1 + mu)) with one shared multiplier mu, a toy stand-in for a
shared marginal cost target. mu is set so planned spend meets the budget.
  * oracle  - knows the true p in channel A.
  * nominal - plans with p_hat.
  * budget-safe - the same nominal bids, but mu is set so that spend
              planned at p_hat + 0.1 (the top of the band, where spend is
              largest) meets the budget. This guarantees spend <= budget for
              any true p in the band.
It reports total surplus over the oracle's, true spend over the budget, and
channel B's surplus over the oracle's (how far the error in A spills into B).

Expected surplus and spend are computed in closed form for each request, then
averaged over 20,000 synthetic values (fixed seed), so there is no price noise.
All settings are this toy's own choices. Nothing here reproduces the paper.

Run from the repo root:  python3 src/run_robust.py
"""

import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toy_bidding import optimal_bid  # noqa: E402
from robust import (  # noqa: E402
    expected_spend,
    expected_surplus,
    maxmin_plugin,
    minmax_regret_plugin,
    total_regret,
)

# ---- Toy settings ---------------------------------------------------------
LAM = 2.0
VALUE_MU, VALUE_SIGMA = -0.125, 0.5     # lognormal values with mean 1
N_VALUES = 20_000
SEED = 11
P_HAT = 0.5                              # estimated free-win rate, channel A
DELTAS = np.round(np.arange(-0.30, 0.30001, 0.025), 3)
EPS_MAIN, EPS_WIDE = 0.1, 0.2
P_B = 0.2                                # channel B free-win rate, known
BUDGET_SHARE = 0.7                       # budget = 0.7 x unconstrained spend

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")


def ratio(values, bids, p):
    best = optimal_bid(values, p, LAM)
    return float(np.mean(expected_surplus(values, bids, p, LAM)) /
                 np.mean(expected_surplus(values, best, p, LAM)))


def part_one(values, plugins):
    bids = {k: optimal_bid(values, pb, LAM) for k, pb in plugins.items()}
    rows = []
    for d in DELTAS:
        p = P_HAT + d
        row = {"delta": float(d), "p_true": round(float(p), 3)}
        for k, b in bids.items():
            row[k] = ratio(values, b, p)
        rows.append(row)
    return rows


def solve_mu(spend_fn, budget):
    """Smallest mu >= 0 with spend_fn(mu) <= budget (spend falls as mu grows)."""
    if spend_fn(0.0) <= budget:
        return 0.0
    lo, hi = 0.0, 1.0
    while spend_fn(hi) > budget:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if spend_fn(mid) > budget:
            lo = mid
        else:
            hi = mid
    return hi


def part_two(va, vb):
    def bids_a(mu, p_plan):
        return optimal_bid(va / (1.0 + mu), p_plan, LAM)

    def bids_b(mu):
        return optimal_bid(vb / (1.0 + mu), P_B, LAM)

    def spend(ba, pa, bb):
        return float(np.mean(expected_spend(ba, pa, LAM)) +
                     np.mean(expected_spend(bb, P_B, LAM)))

    budget = BUDGET_SHARE * spend(bids_a(0.0, P_HAT), P_HAT, bids_b(0.0))

    # Nominal and budget-safe plans do not depend on the true p, so solve them once.
    mu_nom = solve_mu(lambda m: spend(bids_a(m, P_HAT), P_HAT, bids_b(m)),
                      budget)
    p_top = P_HAT + EPS_MAIN
    mu_rob = solve_mu(lambda m: spend(bids_a(m, P_HAT), p_top, bids_b(m)),
                      budget)

    rows = []
    for d in DELTAS:
        p = P_HAT + d
        mu_or = solve_mu(lambda m: spend(bids_a(m, p), p, bids_b(m)), budget)
        out = {"delta": float(d), "mu_oracle": mu_or}
        plans = {"oracle": (bids_a(mu_or, p), bids_b(mu_or)),
                 "nominal": (bids_a(mu_nom, P_HAT), bids_b(mu_nom)),
                 "safe": (bids_a(mu_rob, P_HAT), bids_b(mu_rob))}
        surplus = {}
        for k, (ba, bb) in plans.items():
            sa = float(np.mean(expected_surplus(va, ba, p, LAM)))
            sb = float(np.mean(expected_surplus(vb, bb, P_B, LAM)))
            surplus[k] = (sa, sb)
            out[f"spend_over_budget_{k}"] = spend(ba, p, bb) / budget
        for k in ("nominal", "safe"):
            out[f"surplus_ratio_{k}"] = sum(surplus[k]) / sum(surplus["oracle"])
            out[f"b_surplus_ratio_{k}"] = surplus[k][1] / surplus["oracle"][1]
        rows.append(out)
    return rows, {"budget": budget, "mu_nominal": mu_nom, "mu_safe": mu_rob}


def make_figure(rows1, rows2, path):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), dpi=120)
    d1 = [r["delta"] for r in rows1]
    style = {"nominal": ("Nominal (uses p_hat)", "#000000", "-", "o"),
             "maxmin_0.1": ("Max-min surplus, band 0.1", "#E69F00", ":", "v"),
             "mmr_0.1": ("Min-max regret, band 0.1", "#0072B2", "--", "s"),
             "mmr_0.2": ("Min-max regret, band 0.2", "#009E73", "-.", "^")}
    ax = axes[0]
    for k, (lab, c, ls, mk) in style.items():
        ax.plot(d1, [r[k] for r in rows1], color=c, ls=ls, marker=mk, ms=3.5,
                mfc="white", label=lab)
    ax.axvspan(-EPS_MAIN, EPS_MAIN, color="#dddddd", zorder=0)
    ax.set_xlabel("Error in free-win estimate (true p - p_hat)")
    ax.set_ylabel("Surplus / surplus with true p")
    ax.set_title("One channel, p_hat = 0.5", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="lower center")

    d2 = [r["delta"] for r in rows2]
    ax = axes[1]
    for k, c, ls, mk, lab in (("nominal", "#000000", "-", "o", "Nominal"),
                              ("safe", "#0072B2", "--", "s",
                               "Budget-safe (band 0.1)")):
        ax.plot(d2, [r[f"surplus_ratio_{k}"] for r in rows2], color=c, ls=ls,
                marker=mk, ms=3.5, mfc="white", label=lab + ", both channels")
        ax.plot(d2, [r[f"b_surplus_ratio_{k}"] for r in rows2], color=c,
                ls=":", lw=1, label=lab + ", channel B only")
    ax.axvspan(-EPS_MAIN, EPS_MAIN, color="#dddddd", zorder=0)
    ax.set_xlabel("Error in channel A's free-win estimate")
    ax.set_ylabel("Surplus / oracle surplus")
    ax.set_title("Two channels, one shared budget", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="lower center")

    ax = axes[2]
    for k, c, ls, mk, lab in (("oracle", "#999999", "-", None, "Oracle"),
                              ("nominal", "#000000", "-", "o", "Nominal"),
                              ("safe", "#0072B2", "--", "s",
                               "Budget-safe (band 0.1)")):
        ax.plot(d2, [r[f"spend_over_budget_{k}"] for r in rows2], color=c,
                ls=ls, marker=mk, ms=3.5, mfc="white", label=lab)
    ax.axhline(1.0, color="#999999", lw=0.8)
    ax.axvspan(-EPS_MAIN, EPS_MAIN, color="#dddddd", zorder=0)
    ax.set_xlabel("Error in channel A's free-win estimate")
    ax.set_ylabel("True spend / budget")
    ax.set_title("Budget use, two channels", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")

    fig.suptitle("Robust bid shading under free-win estimation error "
                 "(toy, synthetic data; shaded = band 0.1)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    va = rng.lognormal(VALUE_MU, VALUE_SIGMA, N_VALUES)
    vb = rng.lognormal(VALUE_MU, VALUE_SIGMA, N_VALUES)
    pbar_main, wr_main = minmax_regret_plugin(va, P_HAT, EPS_MAIN, LAM)
    pbar_wide, wr_wide = minmax_regret_plugin(va, P_HAT, EPS_WIDE, LAM)
    plugins = {"nominal": P_HAT,
               "maxmin_0.1": maxmin_plugin(P_HAT, EPS_MAIN),
               "mmr_0.1": pbar_main, "mmr_0.2": pbar_wide}

    # Check that the worst regret over the whole band sits at an end.
    end_check = {}
    for k, pb in plugins.items():
        b = optimal_bid(va, pb, LAM)
        grid = np.linspace(P_HAT - EPS_WIDE, P_HAT + EPS_WIDE, 81)
        regs = [total_regret(va, b, p, LAM) for p in grid]
        end_check[k] = bool(int(np.argmax(regs)) in (0, len(grid) - 1))

    # Worst mean regret per request over the band, nominal vs min-max regret,
    # also as a share of the best possible surplus at p_hat.
    s_ref = float(np.mean(expected_surplus(va, optimal_bid(va, P_HAT, LAM),
                                           P_HAT, LAM)))
    worst_regret = {}
    for eps, pb in ((EPS_MAIN, pbar_main), (EPS_WIDE, pbar_wide)):
        lo, hi = P_HAT - eps, P_HAT + eps
        b_nom = optimal_bid(va, P_HAT, LAM)
        r_nom = max(total_regret(va, b_nom, lo, LAM),
                    total_regret(va, b_nom, hi, LAM))
        r_mmr = wr_main if eps == EPS_MAIN else wr_wide
        worst_regret[f"band_{eps}"] = {
            "nominal": round(r_nom, 5), "minmax_regret": round(r_mmr, 5),
            "nominal_pct_of_best_surplus": round(100 * r_nom / s_ref, 3),
            "minmax_regret_pct_of_best_surplus": round(100 * r_mmr / s_ref, 3)}

    rows1 = part_one(va, plugins)
    rows2, info = part_two(va, vb)

    def at(rows, d):
        return next(r for r in rows if np.isclose(r["delta"], d))

    def worst(rows, key, eps):
        return min(r[key] for r in rows if abs(r["delta"]) <= eps + 1e-9)

    def most(rows, key, eps):
        return max(r[key] for r in rows if abs(r["delta"]) <= eps + 1e-9)

    summary = {"lam": LAM, "p_hat": P_HAT, "n_values": N_VALUES,
               "band_main": EPS_MAIN, "band_wide": EPS_WIDE, "p_b": P_B,
               "budget_share": BUDGET_SHARE,
               "plugin_rates": {k: round(v, 4) for k, v in plugins.items()},
               "worst_regret_at_band_end": end_check,
               "best_surplus_per_request_at_p_hat": round(s_ref, 5),
               "worst_mean_regret": worst_regret,
               "one_channel": {}, "two_channel": {}}
    for k in ("nominal", "maxmin_0.1", "mmr_0.1", "mmr_0.2"):
        summary["one_channel"][k] = {
            "ratio_when_right": round(at(rows1, 0.0)[k], 4),
            "worst_ratio_band_0.1": round(worst(rows1, k, 0.1), 4),
            "worst_ratio_band_0.2": round(worst(rows1, k, 0.2), 4),
            "worst_ratio_band_0.3": round(worst(rows1, k, 0.3), 4),
            "ratio_at_minus_0.1": round(at(rows1, -0.1)[k], 4),
            "ratio_at_plus_0.1": round(at(rows1, 0.1)[k], 4),
        }
    for k in ("nominal", "safe"):
        summary["two_channel"][k] = {
            "surplus_ratio_when_right": round(at(rows2, 0.0)[f"surplus_ratio_{k}"], 4),
            "worst_surplus_ratio_band_0.1": round(worst(rows2, f"surplus_ratio_{k}", 0.1), 4),
            "max_spend_over_budget_band_0.1": round(most(rows2, f"spend_over_budget_{k}", 0.1), 4),
            "max_spend_over_budget_band_0.3": round(most(rows2, f"spend_over_budget_{k}", 0.3), 4),
            "spend_over_budget_when_right": round(at(rows2, 0.0)[f"spend_over_budget_{k}"], 4),
            "worst_b_surplus_ratio_band_0.1": round(worst(rows2, f"b_surplus_ratio_{k}", 0.1), 4),
        }
    summary["two_channel"]["mu_nominal"] = round(info["mu_nominal"], 4)
    summary["two_channel"]["mu_safe"] = round(info["mu_safe"], 4)
    summary["two_channel"]["mu_oracle_at_minus_0.1"] = round(at(rows2, -0.1)["mu_oracle"], 4)
    summary["two_channel"]["mu_oracle_at_plus_0.1"] = round(at(rows2, 0.1)["mu_oracle"], 4)

    with open(os.path.join(OUT_DIR, "robust_results.json"), "w") as f:
        json.dump({"summary": summary, "one_channel": rows1,
                   "two_channel": rows2}, f, indent=2)
    make_figure(rows1, rows2, os.path.join(OUT_DIR, "robust_figure.png"))

    print("Robust bid shading under free-win estimation error (synthetic toy)")
    print(f"lam = {LAM}, p_hat = {P_HAT}, values = {N_VALUES}")
    print("Plug-in free-win rates:", {k: round(v, 4) for k, v in plugins.items()})
    print("One channel: surplus / surplus with true p")
    print("  delta   nominal   maxmin0.1   mmr0.1   mmr0.2")
    for r in rows1:
        print(f"  {r['delta']:+.3f}   {r['nominal']:.4f}    {r['maxmin_0.1']:.4f}"
              f"     {r['mmr_0.1']:.4f}   {r['mmr_0.2']:.4f}")
    print("Two channels, shared budget (A has the error, B is known):")
    print("  delta   surplus/oracle nom  safe   spend/budget nom  safe  oracle"
          "   B surplus/oracle nom  safe")
    for r in rows2:
        print(f"  {r['delta']:+.3f}   {r['surplus_ratio_nominal']:.4f} "
              f"{r['surplus_ratio_safe']:.4f}   "
              f"{r['spend_over_budget_nominal']:.4f} "
              f"{r['spend_over_budget_safe']:.4f} "
              f"{r['spend_over_budget_oracle']:.4f}   "
              f"{r['b_surplus_ratio_nominal']:.4f} {r['b_surplus_ratio_safe']:.4f}")
    print(json.dumps(summary, indent=2))
    print("Wrote results/robust_results.json and results/robust_figure.png")


if __name__ == "__main__":
    main()
