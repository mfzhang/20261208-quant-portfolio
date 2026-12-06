"""
Value + momentum observation books (registered in README, "가치·모멘텀 관찰 북",
2026-11-21). An observation, with no adoption rule and no backtest. Three books on the
H1 universe, recorded side by side with KODEX 200 on the sessions after the 2026-11-20
close:

  h1    the H1 book of paper/h1_paper.py, unchanged (quarterly)
  mom   12-1 momentum, monthly: on the last session of each month, the return from the
        close 252 sessions before to the close 21 sessions before (compounded
        corporate-action-adjusted daily returns) of the names of the latest quarterly
        H1 eligible universe listed through the whole window; top 20%, equal weight,
        traded at the next session's close
  mix   two sleeves in one portfolio. At each quarterly trade: half in the H1 names and
        half in the momentum names, each half equal weight. Between quarters the H1
        sleeve drifts untouched and the momentum sleeve is re-picked every month inside
        its own value. Costs on the net trades of the combined portfolio.

Costs and dividend accrual are those of H1. Run after paper/h1_paper.py: it reads the
quarter-end signal files that script builds.

  paper/vm/snapshot_YYYYMMDD.csv   holdings of the mix after that session's close
  paper/vm/track.csv               daily returns after the start: h1, mom, mix and
                                   eligible EW (net of costs, price-only and
                                   dividend-accrued), KODEX 200 close-to-close, and
                                   cumulative returns from the 2026-11-20 close

The h1 cumulative here starts on 2026-11-20; paper/h1/track.csv starts on 2026-10-23.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import h1_paper as h1p
import run_kr_largecap_experiment as lc
import run_kr_value_experiment as base
from kr.data import krx_daily
from strategies.composite_value import composite_scores, quantile_sets

OUT = ROOT / "paper" / "vm"
START = pd.Timestamp("2026-11-20")
LOOKBACK, SKIP = 252, 21
BOOKS = ("h1", "mom", "mix", "ew")


def month_ends(days: pd.DatetimeIndex, first: pd.Timestamp) -> list[pd.Timestamp]:
    """Last session of each month from `first` on that already has a next session."""
    ends = days.to_series().groupby(days.to_period("M")).max()
    return [d for d in ends if first <= d < days[-1]]


def momentum(ret: pd.DataFrame, d: pd.Timestamp, names: set) -> pd.Series:
    """Close[t-252] -> close[t-21] return for names listed on every session of the window."""
    i = ret.index.get_loc(d)
    win = ret.iloc[i - LOOKBACK + 1: i - SKIP + 1].reindex(columns=sorted(names))
    return ((1.0 + win).prod() - 1.0)[win.notna().all()]


def run_mix(value: dict, momo: dict, ret: pd.DataFrame, div_daily: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`value` / `momo`: execution day -> names (every value day is also a momentum day).
    The accounting of base.run_book for two sleeves held as one portfolio: on a value day
    both sleeves are set to half of the book, equal weight; on the other momentum days
    only the momentum sleeve is re-picked, equal weight inside its own value. A name
    that stops being listed is sold at its last close and stays in its sleeve's cash.
    Returns the daily frame and the weights (value, momentum) after the last close."""
    days, cols = ret.index, ret.columns
    R = ret.to_numpy()
    D = div_daily.reindex(index=days, columns=cols).fillna(0.0).to_numpy() if div_daily is not None else None
    ix = {t: i for i, t in enumerate(cols)}
    w, cash = np.zeros((2, len(cols))), np.zeros(2)
    out = np.zeros((len(days), 4))  # gross, cost, turnover, value sleeve share
    started = False

    def equal(names, size: float, r: np.ndarray) -> np.ndarray:
        live = [ix[n] for n in names if n in ix and not np.isnan(r[ix[n]])]
        v = np.zeros(len(cols))
        if live:
            v[live] = size / len(live)
        return v

    for t, day in enumerate(days):
        r = R[t]
        cost = turn = gross = 0.0
        if started:
            gone = (w > 0) & np.isnan(r)
            if gone.any():
                sold = (w * gone).sum(axis=1)
                cost += sold.sum() * (base.TRADE_BPS + base.sell_tax(day))
                turn += sold.sum()
                cash += sold
                w[gone] = 0.0
            rr = np.nan_to_num(r)
            dv = D[t] if D is not None else 0.0
            gross = float((w.sum(axis=0) * (rr + dv)).sum())
            w = w * (1.0 + rr + dv) / (1.0 + gross)
            cash = cash / (1.0 + gross)
        if day in momo:
            size = np.array([0.5, 0.5]) if day in value else w.sum(axis=1) + cash
            target = w.copy()
            if day in value:
                target[0] = equal(value[day], size[0], r)
            elif not started:
                raise ValueError("the first momentum trade must be a value trade")
            target[1] = equal(momo[day], size[1], r)
            diff = target.sum(axis=0) - w.sum(axis=0)
            buy, sell = diff.clip(min=0).sum(), (-diff).clip(min=0).sum()
            cost += (buy + sell) * base.TRADE_BPS + sell * base.sell_tax(day)
            turn += buy + sell
            w = target
            cash = np.where([day in value, True], size - w.sum(axis=1), cash)
            started = True
        out[t] = (gross, cost, turn, w[0].sum() + cash[0])
    df = pd.DataFrame(out, index=days, columns=["gross", "cost", "turnover", "value_share"])
    df["net"] = df["gross"] - df["cost"]
    return df, pd.DataFrame(w.T, index=cols, columns=["value", "momentum"])


def build(s: dict) -> dict:
    """Signal date -> names for h1 / ew (quarterly) and mom (monthly), with the scores,
    and the monthly execution days."""
    days, panel = s["days"], s["panel"]
    ret = panel["ret"]
    hist = h1p._read(base.OUT / "metrics_quarterly.csv")
    metrics = {h1p.BASE_SIGNAL: hist[hist["date"] == h1p.BASE_SIGNAL]}
    for d in (d for d in s["sigs"] if d > h1p.BASE_SIGNAL):
        path = h1p.SIG_DIR / f"metrics_{d:%Y%m%d}.csv"
        metrics[d] = h1p._read(path) if path.exists() else h1p.build_signal(d, panel, days)

    out = {k: {} for k in ("h1", "mom", "ew", "value_score", "mom_score", "universe")}
    for d, m in metrics.items():
        g = m.set_index("ticker")
        out["value_score"][d] = composite_scores(g, base.VALUE_METRICS, method="geometric", min_metrics=4)
        out["h1"][d] = quantile_sets(out["value_score"][d])[-1]
        out["ew"][d] = set(g.index)
    for d in month_ends(days, h1p.BASE_SIGNAL):
        q = max(x for x in metrics if x <= d)
        out["universe"][d] = q
        out["mom_score"][d] = momentum(ret, d, out["ew"][q])
        out["mom"][d] = quantile_sets(out["mom_score"][d])[-1]
    out["exec_m"] = {d: days[days.get_loc(d) + 1] for d in out["mom"]}
    return out


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    s = lc.load(None)
    days, panel, exec_q = s["days"], s["panel"], s["exec_day"]
    latest = days[-1]
    if latest < START:
        raise SystemExit(f"latest session {latest.date()} is before the start {START.date()}")
    ret = panel["ret"]
    b = build(s)
    exec_m = b["exec_m"]
    value = {exec_q[d]: names for d, names in b["h1"].items()}
    momo = {exec_m[d]: names for d, names in b["mom"].items()}

    nets, weights = {}, None
    for var, dd in (("total", s["div_daily"]), ("price", None)):  # snapshot weights: price drift, as in H1
        for book, ex in (("h1", exec_q), ("mom", exec_m), ("ew", exec_q)):
            nets[(book, var)] = base.run_book(b[book], ex, ret, dd)["net"]
        mix, weights = run_mix(value, momo, ret, dd)
        nets[("mix", var)] = mix["net"]
    nets = {(book, var): nets[(book, var)] for book in BOOKS for var in ("price", "total")}

    vsig = max(d for d in b["h1"] if exec_q[d] <= latest)
    msig = max(d for d in b["mom"] if exec_m[d] <= latest)
    held = weights[weights.sum(axis=1) > 0]
    names = list(held.index)
    snap = pd.DataFrame({"date": latest.date(), "ticker": names, "name": panel["name"].loc[latest, names].to_numpy(),
                         "in_h1": (held["value"] > 0).to_numpy(), "in_mom": (held["momentum"] > 0).to_numpy(),
                         "composite": b["value_score"][vsig].reindex(names).to_numpy(),
                         "momentum_12_1": b["mom_score"][msig].reindex(names).to_numpy(),
                         "h1_weight": held["value"].to_numpy(), "mom_weight": held["momentum"].to_numpy(),
                         "current_weight": held.sum(axis=1).to_numpy(),
                         "h1_signal": vsig.date(), "h1_trade": exec_q[vsig].date(),
                         "mom_signal": msig.date(), "mom_trade": exec_m[msig].date()})
    snap = snap.sort_values("current_weight", ascending=False)
    path = OUT / f"snapshot_{latest:%Y%m%d}.csv"
    snap.to_csv(path, index=False, encoding="utf-8-sig")

    etf = krx_daily.benchmark_prices(base.PRICE_START)["종가"].reindex(days).ffill().pct_change()
    m = days > START
    track = pd.DataFrame({f"{book}_{var}_return": r[m] for (book, var), r in nets.items()})
    track["kodex200_return"] = etf[m]
    for c in [c[: -len("_return")] for c in track.columns]:
        track[f"{c}_cumulative"] = (1.0 + track[f"{c}_return"]).cumprod() - 1.0
    track.index.name = "date"
    track.to_csv(OUT / "track.csv", encoding="utf-8-sig")

    both = int((snap["in_h1"] & snap["in_mom"]).sum())
    print(f"VM paper snapshot {latest.date()}: mix {len(snap)} names "
          f"(H1 {int(snap['in_h1'].sum())}, momentum {int(snap['in_mom'].sum())}, in both {both}); "
          f"H1 signal {vsig.date()} traded {exec_q[vsig].date()}, "
          f"momentum signal {msig.date()} traded {exec_m[msig].date()} "
          f"(ranked {len(b['mom_score'][msig])} of {len(b['ew'][b['universe'][msig]])} eligible)")
    print(snap.head(10)[["ticker", "name", "in_h1", "in_mom", "momentum_12_1", "current_weight"]].to_string(index=False))
    if len(track):
        last = track.iloc[-1]
        print(f"Since the {START.date()} close ({len(track)} sessions, dividend-accrued): "
              + ", ".join(f"{book} {last[f'{book}_total_cumulative']:+.2%}" for book in BOOKS)
              + f", KODEX 200 {last['kodex200_cumulative']:+.2%} (price)")
    else:
        print(f"Start snapshot only: returns are recorded from the first session after {START.date()}")
    print(f"Saved {path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
