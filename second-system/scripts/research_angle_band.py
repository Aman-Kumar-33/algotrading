"""Follow-up to research_angle_filter.py: the one pattern that repeated in both periods was that the MIDDLE fifth of the crossing angle
(d1, and the MACD slope m1) had the best net per trade, while steep crosses were not better. That was seen AFTER the main grid, so it is a hypothesis.
This script tests exactly two band rules, fixed before running, on the three windows:
  - Oct 1-Nov 27 (the requested 2 months)   - May 18-Sep 30 (the validation period)   - Apr 20-May 15 (UNTOUCHED: not looked at by any earlier step)
Bands use the pre-October p50/p75 of each measure (the same thresholds as the main grid):  take the cross only if  p50 <= d1 < p75  (or m1).
    python scripts/research_angle_band.py     # -> reports/angle_band_check_2026-12-05.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_angle_filter as AF  # noqa: E402

LC = AF.LC
D = lambda s: pd.Timestamp(s).date()      # noqa: E731
WINDOWS = {"Apr20-May15 (untouched)": (D("2026-04-20"), D("2026-05-15")), "May18-Sep30 (validation)": (D("2026-05-18"), D("2026-09-30")),
           "Oct1-Nov27 (requested)": (D("2026-10-01"), D("2026-11-27"))}


def main():
    syms = sorted(p.name.replace("_AND_", "&") for p in LC.A1M.iterdir() if p.is_dir())
    stocks = {s: LC.Stock(s) for s in syms}
    feats = {s: AF.bar_features(S) for s, S in stocks.items()}
    th, _ = AF.thresholds(stocks, feats)
    q = th["q"]
    cells = {"BAND d1 p50-p75": [("d1", ">=", q["d1"][50]), ("d1", "<", q["d1"][75])],
             "BAND m1 p50-p75": [("m1", ">=", q["m1"][50]), ("m1", "<", q["m1"][75])],
             "OUTSIDE d1 p50-p75 (the other crosses)": None}
    rng = np.random.default_rng(7)
    out = []
    for wname, (a, b) in WINDOWS.items():
        for S in stocks.values():
            real = S.df1[~S.df1["synthetic"]]
            rows = real.groupby(real["ts"].dt.date).size()
            S.eval_days = {d for d in S.days_all if a <= d <= b and rows[d] >= LC.MIN_ROWS}
        days = sorted({d for S in stocks.values() for d in S.eval_days})
        fires = {"BASELINE": {}, **{n: {} for n in cells}}
        raw = {m: {n: [] for n in fires} for m in ("intraday", "delivery")}
        for sym, S in stocks.items():
            F = feats[sym]
            base_ok = AF.bar_mask(S, F, 0.0, [])
            for n in fires:
                if n == "BASELINE":
                    ok = base_ok
                elif cells[n] is None:
                    ok = base_ok & ~AF.bar_mask(S, F, 0.0, cells["BAND d1 p50-p75"])
                else:
                    ok = AF.bar_mask(S, F, 0.0, cells[n])
                f = AF.bar_fires(S, ok, False)
                for m in raw:
                    raw[m][n].extend(LC.run_machine(S, f, m))
        for m in raw:
            Bt = LC.finish(raw[m]["BASELINE"], stocks, m)
            perm = np.argsort(rng.random((AF.N_DRAWS, len(Bt))), axis=1)
            for n in fires:
                T = Bt if n == "BASELINE" else LC.finish(raw[m][n], stocks, m)
                r = LC.metrics(n, m, T, Bt, days)
                if n != "BASELINE":
                    r.update(AF.thin_stats(T, Bt, perm, Bt["net"].to_numpy()))
                r["window"] = wname
                out.append(r)
    df = pd.DataFrame(out)
    df.to_csv(LC.OUT / "angle_band_check_2026-12-05.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df[["window", "mode", "variant", "n", "keep_%", "gross_%/trade", "net_Rs/trade", "win_%", "edge_z", "thin_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
