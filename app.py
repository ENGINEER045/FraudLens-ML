"""Loopback-only dashboard. No transaction uploads are stored on disk by the app."""
import io
import argparse
import threading
import webbrowser
import joblib
import pandas as pd
from flask import Flask,request,Response,render_template,jsonify
from werkzeug.serving import make_server
from data_tools import validate,FIELDS
from train import train,OUT,VERSION

app=Flask(__name__)
app.config.update(TRUSTED_HOSTS=["127.0.0.1"],MAX_CONTENT_LENGTH=4*1024*1024)
model=report=None


def load(force=False):
    global model,report
    path=OUT/"model.joblib"
    if force or not path.exists():
        model,report=train()
    else:
        model,report=joblib.load(path)
        if report["versions"]!=VERSION:
            raise RuntimeError("Python or package version changed. Run train.py again with your chosen dataset.")


@app.get("/")
def home():
    return render_template("index.html",report=report,demo=report["fields"]==FIELDS)


@app.get("/metrics.json")
def metrics():
    return jsonify(report)


def score(frame):
    data=validate(frame,report["fields"])
    scores=model.predict_proba(data)[:,1]
    threshold=report["winner"]["threshold"]
    return [dict(score=float(s),review=bool(s>=threshold)) for s in scores]


@app.errorhandler(413)
def too_large(error):
    return {"error":"CSV exceeds 4 MB."},413


@app.post("/score")
def predict():
    if request.headers.get("X-FraudLens")!="local":
        return {"error":"Use the local dashboard."},403
    try:
        if request.is_json:
            row=request.get_json(silent=True)
            if not isinstance(row,dict) or not all(isinstance(v,(int,float,str)) for v in row.values()):
                raise ValueError("Expected one transaction.")
            return score(pd.DataFrame([row]))[0]
        frame=pd.read_csv(io.BytesIO(request.data),nrows=10001)
        if len(frame)>10000:
            raise ValueError("Limit each batch to 10,000 rows.")
        return {"rows":score(frame)}
    except (ValueError,TypeError,OverflowError,UnicodeError) as exc:
        message=str(exc)
        if not message.startswith(("Expected","Invalid ","Missing ","Amount and","All fields","Limit ")):
            message="Use a UTF-8 CSV file with a header and numeric rows."
        return {"error":message},400


@app.get("/template.csv")
def template():
    return Response(",".join(report["fields"])+"\n",mimetype="text/csv",
                    headers={"Content-Disposition":"attachment; filename=template.csv"})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--demo",action="store_true",help="Retrain on included data")
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    load(args.demo)
    server=make_server("127.0.0.1",0,app)
    url=f"http://127.0.0.1:{server.server_port}/"
    print("Open",url," | Press Ctrl+C to quit",flush=True)
    if not args.no_browser:
        threading.Timer(.5,webbrowser.open,args=(url,)).start()
    server.serve_forever()
