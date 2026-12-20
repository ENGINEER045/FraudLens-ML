"""Reproducible, fictional transactions. No account identifiers or card data."""
import numpy as np
import pandas as pd

FIELDS = ["amount", "hour", "distance_km", "transactions_1h", "amount_ratio",
          "account_days", "new_device", "international", "online"]
BENCHMARK = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
BOUNDS = [(0,1e9),(0,23),(0,50000),(0,100000),(0,1e6),(0,100000),(0,1),(0,1),(0,1)]
INTEGER = {1,3,5,6,7,8}


def generate(n=20000, seed=42):
    rng = np.random.default_rng(seed)
    # A mixture of routine and unusual contexts, including legitimate outliers.
    unusual = rng.random(n) < .09
    hour = np.where(rng.random(n)<.75, rng.integers(7,23,n), rng.integers(0,24,n))
    online = rng.random(n)<.60
    new = rng.random(n)<(.08+.38*unusual+.05*online)
    foreign = rng.random(n)<(.055+.23*unusual)
    distance = rng.exponential(20+130*unusual+1400*foreign).clip(0,18000)
    ratio = rng.lognormal(-.2+.85*unusual,.85,n).clip(.01,40)
    amount = (ratio*rng.lognormal(3.65,.85,n)).clip(.01,50000)
    count = rng.poisson(1.2+4.0*unusual,n)
    days = rng.exponential(850,n).astype(int)
    logit = (-6.85+1.45*new+.85*foreign+.8*(hour<6)+.44*online
             +.32*count.clip(0,10)+.48*np.log1p(ratio)+.62*(days<60)
             +1.55*(new & (count>=4))+1.25*(foreign & (ratio>2))
             +.65*(distance>350)+rng.normal(0,.75,n))
    labels = rng.binomial(1,1/(1+np.exp(-logit)))
    df = pd.DataFrame(dict(zip(FIELDS,[amount.round(2),hour,distance.round(1),count,
                         ratio.round(2),days,new.astype(int),foreign.astype(int),online.astype(int)])))
    df["Class"] = labels
    return df


def validate(df, fields, labeled=False):
    required = fields + (["Class"] if labeled else [])
    if df.empty or sorted(df.columns) != sorted(required):
        raise ValueError("Expected exactly these columns: " + ", ".join(required))
    try:
        clean = df[required].apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as ex:
        raise ValueError("All fields must be numeric.") from ex
    if not np.isfinite(clean.to_numpy(dtype=float)).all():
        raise ValueError("Missing or infinite values are not permitted.")
    if fields == FIELDS:
        for i,(col,(low,high)) in enumerate(zip(fields,BOUNDS)):
            x = clean[col]
            if not x.between(low,high).all() or (i in INTEGER and (x%1!=0).any()):
                raise ValueError(f"Invalid {col}. Range {low} to {high}" + (" (whole numbers)." if i in INTEGER else "."))
    elif (clean[["Amount","Time"]]<0).any().any():
        raise ValueError("Amount and Time must be nonnegative.")
    if labeled and not clean.Class.isin([0,1]).all():
        raise ValueError("Class must contain only 0 and 1.")
    return clean


if __name__ == "__main__":
    from pathlib import Path
    folder = Path(__file__).resolve().parent / "data"
    folder.mkdir(exist_ok=True)
    data = generate()
    data.to_csv(folder/"demo.csv",index=False)
    generate(25,123).drop(columns="Class").to_csv(folder/"sample_batch.csv",index=False)
