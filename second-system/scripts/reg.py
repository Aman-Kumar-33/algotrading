"""Read the backtest registry (research only)."""
import json, pandas as pd
import research_lab as L

def load(tag_prefix=None) -> pd.DataFrame:
    rows=[]
    for ln in open(L.REGISTRY, encoding="utf-8"):
        r=json.loads(ln)
        if tag_prefix and not r["tag"].startswith(tag_prefix): continue
        m=r["m"]
        d=dict(tag=r["tag"], mode=r["cfg"].get("mode"), cfg=json.dumps(r["cfg"],default=str), passed=r["passed"])
        for w in ("DEV","VAL","HOLD"):
            for q in ("n","per","gross","net","net_slip","mpos","mn","t","wins"):
                d[f"{w}_{q}"]=m.get(w,{}).get(q)
        rows.append(d)
    return pd.DataFrame(rows)
