"""
Phase 5: asset-level trend following (pre-registered in README, "Phase 5 계획", commit
2738891). Run once.

  signal    at each month end, an asset's trailing 12-month total return minus the
            cumulative 1-month T-bill return over the same months; positive -> hold
            next month, otherwise that slot is cash
  weights   1/N slots over the N assets with 12 monthly returns; no vol scaling, no
            leverage
  benchmark the same assets at 1/N every month (always held)
  cash      Ken French RF
  sample 1  21 Ken French country market portfolios (USD, with dividends) + US
            (Mkt-RF + RF), 1975 onward; 10bps per side on turnover
  sample 2  31 ETFs (Tiingo adjusted closes, month ends), held months from 2003-01;
            5bps per side
  split     2009-12 (end of the Moskowitz, Ooi and Pedersen 2012 sample)
Decision: sample 1 trend - hold full-period t >= 2.5 with both halves positive;
sample 2 trend - hold full-period mean > 0. Net of costs. Both samples end at the last
month with RF in the French file.
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.providers import load_price_frame

OUT = ROOT / "output" / "asset_trend"
CACHE = ROOT / "data" / "cache" / "french"
FF = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
LOOKBACK = 12
SPLIT = pd.Timestamp("2009-12-31")
T_MIN = 2.5
COUNTRY_START = pd.Timestamp("1975-01-31")
ETF_HELD_FROM = pd.Timestamp("2003-01-31")
BPS = {"countries": 10.0, "etfs": 5.0}
ETFS = {
    "country": ["EWJ", "EWG", "EWU", "EWC", "EWA", "EWH", "EWS", "EWW", "EWL", "EWQ", "EWP", "EWI", "EWN", "EWD",
                "EWY", "EWT", "EWZ"],
    "equity": ["SPY", "EFA", "EEM"],
    "bond": ["SHY", "IEF", "TLT", "LQD", "TIP", "EMB", "BWX"],
    "real": ["GLD", "SLV", "DBC", "USO", "IYR"],
}

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


# --- data ----------------------------------------------------------------------------------

def _zip(name: str) -> zipfile.ZipFile:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if not path.exists():
        r = requests.get(FF + name, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    return zipfile.ZipFile(path)


def _month_end(yyyymm: pd.Series) -> pd.DatetimeIndex:
    return pd.to_datetime(yyyymm.astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)


def french_factors() -> pd.DataFrame:
    with _zip("F-F_Research_Data_Factors_CSV.zip") as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    rows = [ln.split(",") for ln in text.splitlines()]
    rows = [r for r in rows if len(r) >= 5 and r[0].strip().isdigit() and len(r[0].strip()) == 6]
    df = pd.DataFrame(rows).iloc[:, :5]
    df.columns = ["ym", "mkt_rf", "smb", "hml", "rf"]
    df.index = _month_end(df["ym"].str.strip())
    return df[["mkt_rf", "rf"]].astype(float) / 100.0


def french_countries() -> pd.DataFrame:
    """'Mkt' column of the first (monthly) table of each country file."""
    out = {}
    with _zip("F-F_International_Countries.zip") as z:
        for info in z.infolist():
            lines = z.read(info).decode("latin-1").splitlines()
            rows, started = [], False
            for ln in lines:
                tok = ln.split()
                if tok and tok[0].isdigit() and len(tok[0]) == 6:
                    rows.append((tok[0], float(tok[1])))
                    started = True
                elif started:
                    break
            s = pd.Series([v for _, v in rows], index=_month_end(pd.Series([k for k, _ in rows])))
            out[info.filename.rsplit(".", 1)[0]] = s.where(s > -99.0) / 100.0
    return pd.DataFrame(out).sort_index()


def etf_returns() -> pd.DataFrame:
    tickers = [t for group in ETFS.values() for t in group]
    px = load_price_frame(tickers, "1993-01-01")
    month = px.resample("ME").last()
    return month.pct_change(fill_method=None)


# --- books -------------------------------------------------------------------------------------

def run(ret: pd.DataFrame, rf: pd.Series, bps: float, held_from: pd.Timestamp) -> dict:
    """Trend and always-held books on monthly returns. Signal at month end t uses the 12
    returns ending at t and decides month t+1."""
    ret = ret.reindex(rf.index)
    have = ret.notna().rolling(LOOKBACK).sum() == LOOKBACK
    past = (1.0 + ret).rolling(LOOKBACK).apply(np.prod, raw=True) - 1.0
    cash12 = (1.0 + rf).rolling(LOOKBACK).apply(np.prod, raw=True) - 1.0
    signal = past.sub(cash12, axis=0) > 0.0
    months = [m for m in rf.index[1:] if m >= held_from]
    rows, slots = [], []
    w_prev = {"trend": None, "hold": None}
    cols = list(ret.columns) + ["cash"]
    for m in months:
        prev = rf.index[rf.index.get_loc(m) - 1]
        elig = [a for a in ret.columns if have.at[prev, a] and pd.notna(ret.at[m, a])]
        if not elig:
            continue
        n = len(elig)
        r = ret.loc[m].reindex(cols).fillna(0.0)
        r["cash"] = rf[m]
        rec = {"month": m, "n": n}
        for book in ("trend", "hold"):
            w = pd.Series(0.0, index=cols)
            on = [a for a in elig if book == "hold" or signal.at[prev, a]]
            w[on] = 1.0 / n
            w["cash"] = 1.0 - w[on].sum()
            drifted = w_prev[book]
            turn = float((w - drifted).abs().sum()) if drifted is not None else float(w.drop("cash").sum())
            gross = float((w * r).sum())
            rec[f"{book}_gross"] = gross
            rec[f"{book}_net"] = gross - turn * bps / 10_000.0
            rec[f"{book}_turnover"] = turn
            after = w * (1.0 + r)
            w_prev[book] = after / after.sum()
        rec["cash_share"] = 1.0 - sum(signal.at[prev, a] for a in elig) / n
        rec["rf"] = rf[m]
        rows.append(rec)
        for a in elig:
            off = not signal.at[prev, a]
            slots.append({"month": m, "asset": a, "off": off,
                          "timing": (rf[m] - ret.at[m, a]) / n if off else 0.0})
    return {"monthly": pd.DataFrame(rows).set_index("month"), "slots": pd.DataFrame(slots)}


def _stats(r: pd.Series, rf: pd.Series) -> dict:
    eq = (1.0 + r).cumprod()
    years = len(r) / 12.0
    ex = r - rf
    return {"cagr": float(eq.iloc[-1] ** (1 / years) - 1), "vol": float(r.std() * np.sqrt(12)),
            "sharpe": float(ex.mean() / r.std() * np.sqrt(12)), "mdd": float((eq / eq.cummax() - 1).min())}


def _t(d: pd.Series) -> float:
    return float(d.mean() / d.std() * np.sqrt(len(d))) if d.std() > 0 else np.nan


def report(label: str, res: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = res["monthly"]
    rows, spread = [], []
    for name, w in (("full", m), ("pre2010", m[m.index <= SPLIT]), ("post2010", m[m.index > SPLIT])):
        if w.empty:
            continue
        for book in ("trend", "hold"):
            rows.append({"sample": label, "window": name, "book": book, "start": w.index[0].date(),
                         "end": w.index[-1].date(), "months": len(w), **_stats(w[f"{book}_net"], w["rf"]),
                         "turnover_yr": float(w[f"{book}_turnover"].mean() * 12),
                         "cash_share": float(w["cash_share"].mean()) if book == "trend" else 0.0})
        d = w["trend_net"] - w["hold_net"]
        spread.append({"sample": label, "window": name, "months": len(d), "excess_yr": float(d.mean() * 12),
                       "t": _t(d), "se_yr": float(d.std() / np.sqrt(len(d)) * 12)})
    return pd.DataFrame(rows), pd.DataFrame(spread)


def years(res: dict, label: str) -> pd.DataFrame:
    m = res["monthly"]
    y = (1.0 + m[["trend_net", "hold_net"]]).groupby(m.index.year).prod() - 1.0
    y["sample"] = label
    return y


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ff = french_factors()
    rf = ff["rf"]
    ctry = french_countries()
    ctry["US"] = ff["mkt_rf"] + ff["rf"]
    ctry = ctry[ctry.index >= COUNTRY_START]
    end = min(rf.dropna().index[-1], ctry.dropna(how="all").index[-1])
    print(f"French data through {end.date()}; countries: {', '.join(ctry.columns)}")
    etf = etf_returns()
    end = min(end, etf.dropna(how="all").index[-1])
    rf = rf[rf.index <= end]

    first_held = ctry.index[LOOKBACK]
    res = {"countries": run(ctry[ctry.index <= end], rf[rf.index >= COUNTRY_START], BPS["countries"], first_held),
           "etfs": run(etf[etf.index <= end], rf, BPS["etfs"], ETF_HELD_FROM)}

    tables, spreads, yrs = [], [], []
    for label, r in res.items():
        t, s = report(label, r)
        tables.append(t)
        spreads.append(s)
        yrs.append(years(r, label))
    table, spread, yearly = pd.concat(tables), pd.concat(spreads), pd.concat(yrs)

    s1 = spread[spread["sample"] == "countries"].set_index("window")
    s2 = spread[spread["sample"] == "etfs"].set_index("window")
    decision = pd.DataFrame([{
        "s1_t": s1.at["full", "t"], "s1_pre2010": s1.at["pre2010", "excess_yr"],
        "s1_post2010": s1.at["post2010", "excess_yr"],
        "s1_pass": bool(s1.at["full", "t"] >= T_MIN and s1.at["pre2010", "excess_yr"] > 0
                        and s1.at["post2010", "excess_yr"] > 0),
        "s2_full": s2.at["full", "excess_yr"], "s2_pass": bool(s2.at["full", "excess_yr"] > 0),
    }])
    decision["meets_rule"] = decision["s1_pass"] & decision["s2_pass"]

    group = {t: g for g, ts in ETFS.items() for t in ts}
    contrib = []
    for label, r in res.items():
        sl = r["slots"]
        sl["group"] = sl["asset"].map(group).fillna("country index") if label == "etfs" else "country index"
        for key in ("group", "asset"):
            c = sl.groupby(key).agg(timing_yr=("timing", lambda x: x.sum() / len(r["monthly"]) * 12),
                                    off_share=("off", "mean"))
            c["sample"], c["level"] = label, key
            contrib.append(c.reset_index().rename(columns={key: "name"}))
    contrib = pd.concat(contrib, ignore_index=True)

    table.to_csv(OUT / "trend_comparison.csv", index=False)
    spread.to_csv(OUT / "trend_spreads.csv", index=False)
    decision.to_csv(OUT / "trend_decision.csv", index=False)
    yearly.to_csv(OUT / "trend_yearly.csv")
    contrib.to_csv(OUT / "trend_contrib.csv", index=False)
    for label, r in res.items():
        r["monthly"].to_csv(OUT / f"trend_monthly_{label}.csv")

    fmt = lambda x: f"{x:.4f}"
    print(table.to_string(index=False, float_format=fmt))
    print("\n=== trend - hold (monthly, net) ===")
    print(spread.to_string(index=False, float_format=fmt))
    print("\n=== decision ===")
    print(decision.to_string(index=False, float_format=fmt))
    print("\n=== 2008 and 2022 ===")
    print(yearly[yearly.index.isin([2008, 2022])].to_string(float_format=fmt))
    print("\n=== timing contribution by group ===")
    print(contrib[contrib["level"] == "group"].to_string(index=False, float_format=fmt))
    plot(res)


def plot(res: dict) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    for ax, (label, title) in zip(axes, (("countries", "국가 주식 지수 22개 (1976~)"),
                                          ("etfs", "다자산 ETF 31개 (2003~)"))):
        m = res[label]["monthly"]
        for book, lab, color in (("trend", "추세(12개월, 롱 또는 현금)", "#c33"), ("hold", "상시 보유 1/N", "black")):
            eq = (1.0 + m[f"{book}_net"]).cumprod()
            ax.plot(eq.index, eq, label=lab, color=color, lw=1.6)
        ax.set_yscale("log")
        ax.axvline(SPLIT, color="grey", ls="--", lw=1)
        ax.set_title(f"{title}: 누적 (로그, 비용 차감)")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "trend.png", dpi=110)
    print(f"\nSaved {OUT / 'trend.png'}")


if __name__ == "__main__":
    main()
