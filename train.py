"""Select the model and decision threshold on validation data only."""
import argparse
import json
import platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from data_tools import FIELDS, BENCHMARK, validate

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
VERSION = [sklearn.__version__,platform.python_version(),np.__version__]


def split(df):
    a,b = int(len(df)*.6),int(len(df)*.8)
    chunks = df.iloc[:a],df.iloc[a:b],df.iloc[b:]
    if any(c.Class.nunique()!=2 for c in chunks):
        raise ValueError("Each sequential split needs examples of both classes.")
    return chunks


def threshold_for(y, scores):
    precision,recall,cut = precision_recall_curve(y,scores)
    f2 = 5*precision*recall/(4*precision+recall+1e-15)
    i = int(np.argmax(f2[:-1]))
    return float(cut[i]),float(f2[i])


def evaluate(y, scores, cutoff):
    tn,fp,fn,tp = map(int,confusion_matrix(y,scores>=cutoff,labels=[0,1]).ravel())
    p,r,_ = precision_recall_curve(y,scores)
    keep = np.linspace(0,len(p)-1,min(len(p),220)).astype(int)
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,precision=tp/max(tp+fp,1),
                recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),
                accuracy=(tp+tn)/len(y),ap=float(average_precision_score(y,scores)),
                auc=float(roc_auc_score(y,scores)),
                curve=[[float(r[i]),float(p[i])] for i in keep])


def fit(df, source="Synthetic demo"):
    fields = BENCHMARK if source=="Time / V1–V28" else FIELDS
    df = validate(df,fields,True)
    if fields==BENCHMARK:
        df = df.sort_values("Time",kind="stable")
    tr,val,te = split(df)
    candidates = {
        "Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(
            class_weight="balanced",max_iter=1000,random_state=42)),
        "Random forest":RandomForestClassifier(n_estimators=100,min_samples_leaf=4,
            max_depth=15,class_weight="balanced_subsample",n_jobs=2,random_state=42)
    }
    stats=[]
    for name,model in candidates.items():
        print("Training",name,flush=True)
        model.fit(tr[fields],tr.Class)
        score=model.predict_proba(val[fields])[:,1]
        cutoff,f2=threshold_for(val.Class,score)
        stats.append(dict(name=name,ap=float(average_precision_score(val.Class,score)),
                          threshold=cutoff,f2=f2))
    best=max(stats,key=lambda s:s["ap"])
    model=candidates[best["name"]]
    test=evaluate(te.Class,model.predict_proba(te[fields])[:,1],best["threshold"])
    # Display threshold trade-offs on validation only. No row-level data is exported.
    val_score=model.predict_proba(val[fields])[:,1]
    cuts=sorted(set(np.linspace(0,1,101).tolist()+[best["threshold"]]))
    positive=np.sort(val_score[val.Class.to_numpy()==1])
    negative=np.sort(val_score[val.Class.to_numpy()==0])
    tradeoffs=[]
    for cut in cuts:
        fn=int(np.searchsorted(positive,cut))
        fp=len(negative)-int(np.searchsorted(negative,cut))
        tradeoffs.append(dict(cut=cut,missed=fn,false_alarms=fp,caught=len(positive)-fn))
    report=dict(tradeoffs=tradeoffs,source=source,fields=fields,rows=len(df),frauds=int(df.Class.sum()),
                sizes=[len(tr),len(val),len(te)],models=stats,winner=best,test=test,
                versions=VERSION)
    return model,report


def train(path=None, output=OUT):
    df=pd.read_csv(path or ROOT/"data/demo.csv")
    source=("Time / V1–V28" if "V1" in df else "User CSV") if path else "Synthetic demo"
    with threadpool_limits(limits=1):
        model,report=fit(df,source)
    output.mkdir(exist_ok=True,parents=True)
    tmp=output/"model.tmp"
    joblib.dump((model,report),tmp,compress=3)
    tmp.replace(output/"model.joblib")
    (output/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Selected",report["winner"]["name"],"| Test AP",round(report["test"]["ap"],4))
    return model,report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--csv",type=Path,help="Labeled CSV in demo or Time/V1..V28/Amount/Class format")
    train(parser.parse_args().csv)
