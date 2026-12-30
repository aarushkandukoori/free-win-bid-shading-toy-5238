"""Hard budget, value loss and an early error monitor (toy, synthetic data).

Follow-up to run_robust.py. Same toy model and settings: channel A has free
wins with estimated rate p_hat = 0.5, channel B has a known free-win rate 0.2,
both channels bid the optimal bid for v / (1 + mu) with one shared multiplier
mu, and the budget is 0.7 of unconstrained spend.

What changes here is that the budget is HARD and the day is simulated request
by request with real price noise. One day = N_STEPS steps, each with one
request in channel A and one in channel B. When a win would push spend over
the budget, the campaign goes offline and serves nothing for the rest of the
day. True free-win rate in channel A is p_hat + delta.

Plans compared:
  * nominal          - plan with p_hat, mu set so planned spend = budget.
  * budget-safe      - nominal bids, mu set so spend planned at p_hat + 0.1
                       (top of the band) = budget.
  * safe + monitor   - start budget-safe. Every CHECK_EVERY steps the monitor
                       estimates channel A's free-win rate from its own wins
                       and losses (see estimate_rate). It raises a flag when the
                       estimate is more than Z_FLAG standard errors from p_hat.
                       After a flag it re-plans the rest of the day: bids use
                       the new estimate, and mu is set so spend planned at the
                       estimate + Z_PLAN standard errors meets the budget left.
                       It re-plans again every REPLAN_EVERY checks.
  * nominal + monitor - the same monitor, starting from the nominal plan.

Value is reported as realized surplus over the oracle's expected surplus for
the day (the oracle knows the true rate and plans its spend to the budget).

Monitor estimate. A request with bid b is lost only when it is not a free win
and the competing price is above b, which has probability (1 - p) exp(-lam b).
So E[losses] = (1 - p) * sum exp(-lam b_i), and
    p_est = 1 - losses / sum exp(-lam b_i),
with standard error from the Bernoulli variance of each loss. It uses only
win/loss outcomes of channel A's own bids, no competing prices.

All settings are this toy's own choices. Nothing here reproduces the HOB paper
(Li et al., arXiv:2510.15238), which inspired the toy.

Run from the repo root:  python3 src/run_budget_monitor.py
(a few minutes; add --figure-only to redraw the figure from the saved JSON)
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
from robust import expected_spend, expected_surplus  # noqa: E402

# ---- Toy settings (same model as run_robust.py) ----------------------------
LAM = 2.0
VALUE_MU, VALUE_SIGMA = -0.125, 0.5      # lognormal values with mean 1
P_HAT = 0.5
P_B = 0.2
BUDGET_SHARE = 0.7
EPS = 0.1                                 # error band used by the safe plan

N_PLAN = 2_000                            # fixed value sample used for planning
N_STEPS = 10_000                          # requests per channel per day
N_DAYS = 40                               # simulated days per error level
CHECK_EVERY = 200                         # monitor check every 2% of the day
REPLAN_EVERY = 5                          # re-plan every 5 checks after a flag
Z_FLAG = 3.0
Z_PLAN = 2.0
DELTAS = np.round(np.arange(-0.20, 0.20001, 0.05), 3)
SEED = 23

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")


def bids_for(values, mu, p_bid, p_known=None):
    return optimal_bid(values / (1.0 + mu), p_bid if p_known is None else p_known, LAM)


class Planner:
    """Expected per-step spend and surplus on a fixed planning sample."""

    def __init__(self, rng):
        self.va = rng.lognormal(VALUE_MU, VALUE_SIGMA, N_PLAN)
        self.vb = rng.lognormal(VALUE_MU, VALUE_SIGMA, N_PLAN)

    def spend(self, mu, p_bid, p_spend):
        ba = optimal_bid(self.va / (1.0 + mu), p_bid, LAM, iters=25)
        bb = optimal_bid(self.vb / (1.0 + mu), P_B, LAM, iters=25)
        return float(np.mean(expected_spend(ba, p_spend, LAM)) +
                     np.mean(expected_spend(bb, P_B, LAM)))

    def surplus(self, mu, p_bid, p_true):
        ba = optimal_bid(self.va / (1.0 + mu), p_bid, LAM)
        bb = optimal_bid(self.vb / (1.0 + mu), P_B, LAM)
        return float(np.mean(expected_surplus(self.va, ba, p_true, LAM)) +
                     np.mean(expected_surplus(self.vb, bb, P_B, LAM)))

    def solve_mu(self, p_bid, p_spend, per_step_budget):
        """Smallest mu >= 0 with planned per-step spend <= per_step_budget."""
        f = lambda m: self.spend(m, p_bid, p_spend)  # noqa: E731
        if f(0.0) <= per_step_budget:
            return 0.0
        lo, hi = 0.0, 1.0
        while f(hi) > per_step_budget:
            hi *= 2.0
            if hi > 1e6:
                return hi
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if f(mid) > per_step_budget:
                lo = mid
            else:
                hi = mid
        return hi


def estimate_rate(bids, won):
    """Free-win rate from win/loss outcomes of known bids (see module doc)."""
    e = np.exp(-LAM * bids)
    s = float(np.sum(e))
    losses = float(np.sum(~won))
    q = min(max(losses / s, 1e-6), 1.0)
    var = float(np.sum(q * e * (1.0 - q * e)))
    return 1.0 - q, np.sqrt(var) / s


def simulate_day(rng, planner, p_true, budget_step, start, monitor):
    """One day. start = 'nominal' or 'safe'. Returns a dict of outcomes."""
    budget = budget_step * N_STEPS
    va = rng.lognormal(VALUE_MU, VALUE_SIGMA, N_STEPS)
    vb = rng.lognormal(VALUE_MU, VALUE_SIGMA, N_STEPS)
    free_a = rng.random(N_STEPS) < p_true
    free_b = rng.random(N_STEPS) < P_B
    price_a = np.where(free_a, 0.0, rng.exponential(1.0 / LAM, N_STEPS))
    price_b = np.where(free_b, 0.0, rng.exponential(1.0 / LAM, N_STEPS))

    p_bid = P_HAT
    p_spend = P_HAT if start == "nominal" else P_HAT + EPS
    mu = planner.solve_mu(p_bid, p_spend, budget_step)

    spent, value = 0.0, 0.0
    hist_b, hist_w = [], []
    flag_step, offline_step = None, None
    checks_since_flag = 0
    t = 0
    while t < N_STEPS:
        seg = slice(t, min(t + CHECK_EVERY, N_STEPS))
        ba = optimal_bid(va[seg] / (1.0 + mu), p_bid, LAM)
        bb = optimal_bid(vb[seg] / (1.0 + mu), P_B, LAM)
        wa, wb = ba >= price_a[seg], bb >= price_b[seg]
        pay = np.stack([ba * wa, bb * wb], axis=1).ravel()   # A then B each step
        gain = np.stack([(va[seg] - ba) * wa, (vb[seg] - bb) * wb], axis=1).ravel()
        cum = spent + np.cumsum(pay)
        over = np.nonzero(cum > budget + 1e-12)[0]
        if over.size:                                       # budget hit: go offline
            k = int(over[0])
            value += float(np.sum(gain[:k]))
            spent = float(cum[k - 1]) if k > 0 else spent
            offline_step = t + k // 2
            break
        spent = float(cum[-1])
        value += float(np.sum(gain))
        hist_b.append(ba)
        hist_w.append(wa)
        t = seg.stop
        if not monitor or t >= N_STEPS:
            continue
        p_est, se = estimate_rate(np.concatenate(hist_b), np.concatenate(hist_w))
        if flag_step is None and abs(p_est - P_HAT) > Z_FLAG * se:
            flag_step = t
            checks_since_flag = REPLAN_EVERY                # re-plan right away
        if flag_step is not None:
            if checks_since_flag >= REPLAN_EVERY:
                left = N_STEPS - t
                p_bid = min(max(p_est, 0.0), 0.98)
                p_spend = min(p_bid + Z_PLAN * se, 0.99)
                mu = planner.solve_mu(p_bid, p_spend, (budget - spent) / left)
                checks_since_flag = 0
            checks_since_flag += 1
    return {"value": value, "spend_share": spent / budget,
            "offline_share": 0.0 if offline_step is None
            else 1.0 - offline_step / N_STEPS,
            "went_offline": offline_step is not None,
            "flag_share": None if flag_step is None else flag_step / N_STEPS}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    planner = Planner(rng)
    budget_step = BUDGET_SHARE * planner.spend(0.0, P_HAT, P_HAT)

    plans = {"nominal": ("nominal", False), "safe": ("safe", False),
             "safe_monitor": ("safe", True), "nominal_monitor": ("nominal", True)}
    rows = []
    for d in DELTAS:
        p = float(P_HAT + d)
        mu_or = planner.solve_mu(p, p, budget_step)
        oracle_value = planner.surplus(mu_or, p, p) * N_STEPS
        row = {"delta": float(d), "p_true": round(p, 3)}
        for name, (start, mon) in plans.items():
            day_rng = np.random.default_rng([SEED, int(round(d * 1000)) + 500])
            out = [simulate_day(day_rng, planner, p, budget_step, start, mon)
                   for _ in range(N_DAYS)]
            flags = [o["flag_share"] for o in out if o["flag_share"] is not None]
            row[name] = {
                "value_ratio": float(np.mean([o["value"] for o in out]) / oracle_value),
                "offline_days": float(np.mean([o["went_offline"] for o in out])),
                "offline_before_90pct": float(np.mean(
                    [o["offline_share"] > 0.10 for o in out])),
                "mean_offline_share": float(np.mean([o["offline_share"] for o in out])),
                "mean_spend_share": float(np.mean([o["spend_share"] for o in out])),
                "flag_rate": len(flags) / N_DAYS,
                "median_flag_share": float(np.median(flags)) if flags else None,
            }
        rows.append(row)
        print(f"delta {d:+.3f} done", flush=True)

    def r(d):
        return next(x for x in rows if np.isclose(x["delta"], d))

    def band(name, key, eps, fn):
        return fn(x[name][key] for x in rows if abs(x["delta"]) <= eps + 1e-9)

    summary = {"lam": LAM, "p_hat": P_HAT, "p_b": P_B, "budget_share": BUDGET_SHARE,
               "band": EPS, "n_steps": N_STEPS, "n_days": N_DAYS,
               "check_every": CHECK_EVERY, "z_flag": Z_FLAG, "z_plan": Z_PLAN,
               "replan_every_checks": REPLAN_EVERY, "seed": SEED}
    for name in plans:
        summary[name] = {
            "value_ratio_when_right": round(r(0.0)[name]["value_ratio"], 4),
            "worst_value_ratio_band": round(band(name, "value_ratio", EPS, min), 4),
            "worst_value_ratio_band_0.2": round(band(name, "value_ratio", 0.2, min), 4),
            "value_ratio_at_plus_0.1": round(r(0.1)[name]["value_ratio"], 4),
            "value_ratio_at_minus_0.1": round(r(-0.1)[name]["value_ratio"], 4),
            "value_ratio_at_plus_0.2": round(r(0.2)[name]["value_ratio"], 4),
            "offline_before_90pct_at_plus_0.1": r(0.1)[name]["offline_before_90pct"],
            "offline_before_90pct_at_plus_0.2": r(0.2)[name]["offline_before_90pct"],
            "max_offline_before_90pct_band": band(name, "offline_before_90pct", EPS, max),
            "mean_offline_share_at_plus_0.1": round(r(0.1)[name]["mean_offline_share"], 4),
            "flag_rate_when_right": r(0.0)[name]["flag_rate"],
        }
        if name.endswith("monitor"):
            summary[name]["median_flag_share"] = {
                f"{x['delta']:+.3f}": x[name]["median_flag_share"] for x in rows}
            summary[name]["flag_rate"] = {
                f"{x['delta']:+.3f}": x[name]["flag_rate"] for x in rows}

    with open(os.path.join(OUT_DIR, "budget_monitor.json"), "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    make_figure(rows, os.path.join(OUT_DIR, "budget_monitor_figure.png"))

    print("Hard budget + early error monitor (synthetic toy)")
    print("delta   value/oracle: nom  safe  safe+mon  nom+mon | offline<90%: nom  safe  safe+mon  nom+mon"
          " | flag rate, median flag point (safe+mon)")
    for x in rows:
        v = [x[k]["value_ratio"] for k in plans]
        o = [x[k]["offline_before_90pct"] for k in plans]
        fr, fs = x["safe_monitor"]["flag_rate"], x["safe_monitor"]["median_flag_share"]
        print(f"{x['delta']:+.3f}   " + "  ".join(f"{a:.4f}" for a in v) + "  |  " +
              "  ".join(f"{a:.2f}" for a in o) +
              f"  |  {fr:.2f}  {'-' if fs is None else f'{fs:.2f}'}")
    print(json.dumps(summary, indent=2))
    print("Wrote results/budget_monitor.json and results/budget_monitor_figure.png")


def make_figure(rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), dpi=120)
    d = [x["delta"] for x in rows]
    style = {"nominal": ("Nominal", "#000000", "-", "o"),
             "safe": ("Budget-safe (band 0.1)", "#0072B2", "--", "s"),
             "safe_monitor": ("Budget-safe + monitor", "#D55E00", "-", "^"),
             "nominal_monitor": ("Nominal + monitor", "#999999", ":", "v")}
    ax = axes[0]
    for k, (lab, c, ls, mk) in style.items():
        ax.plot(d, [x[k]["value_ratio"] for x in rows], color=c, ls=ls, marker=mk,
                ms=3.5, mfc="white", label=lab)
    ax.axvspan(-EPS, EPS, color="#dddddd", zorder=0)
    ax.set_xlabel("Error in channel A's free-win estimate")
    ax.set_ylabel("Value / oracle value (mean of 40 days)")
    ax.set_title("Value under a hard budget", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")

    ax = axes[1]
    for k, (lab, c, ls, mk) in style.items():
        ax.plot(d, [100 * x[k]["mean_offline_share"] for x in rows], color=c,
                ls=ls, marker=mk, ms=3.5, mfc="white", label=lab)
    ax.axvspan(-EPS, EPS, color="#dddddd", zorder=0)
    ax.set_xlabel("Error in channel A's free-win estimate")
    ax.set_ylabel("Share of the day offline (%, mean)")
    ax.set_title("Budget exhausted, campaign offline", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")

    ax = axes[2]
    for k in ("safe_monitor",):
        xs = [x["delta"] for x in rows if x[k]["median_flag_share"] is not None]
        ys = [100 * x[k]["median_flag_share"] for x in rows
              if x[k]["median_flag_share"] is not None]
        ax.plot(xs, ys, color="#D55E00", marker="^", ms=3.5, mfc="white",
                label="Median point of flag")
        ax.plot(d, [100 * x[k]["flag_rate"] for x in rows], color="#0072B2",
                ls="--", marker="s", ms=3.5, mfc="white", label="Days flagged (%)")
    ax.axvspan(-EPS, EPS, color="#dddddd", zorder=0)
    ax.set_xlabel("Error in channel A's free-win estimate")
    ax.set_ylabel("Percent (of the day / of days)")
    ax.set_title("Monitor - how early, how often", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="center right")

    fig.suptitle("Hard budget and an early free-win error monitor "
                 "(toy, synthetic data; shaded = band 0.1)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    if "--figure-only" in sys.argv:          # redraw from the saved results
        with open(os.path.join(OUT_DIR, "budget_monitor.json")) as f:
            make_figure(json.load(f)["rows"],
                        os.path.join(OUT_DIR, "budget_monitor_figure.png"))
    else:
        main()
