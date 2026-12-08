"""Run the published models, compare archived dates, or verify this distribution."""
import argparse
import csv
import hashlib
import json
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "examples/round1399.parquet"

def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def archive():
    def keyed(path, count):
        result = {}
        for row in read_rows(path):
            key = (row["split"], row["date"])
            if key in result: raise ValueError(f"Duplicate key: {key}")
            result[key] = (float(row["CORR"]), int(row[count]))
        return result
    base = keyed(ROOT/"baseline_checkpoint/per_date_CORR.csv", "n_rows")
    final = keyed(ROOT/"Q79/evidence/Q79_per_date_CORR.csv", "rows")
    if base.keys() != final.keys() or any(base[k][1] != final[k][1] for k in base):
        raise ValueError("Archive dates or stock counts differ")
    return {k:(base[k][0], final[k][0], base[k][1]) for k in sorted(base)}

def scores():
    results = archive()
    for split in ("tuning","holdout"):
        pairs = [v for k,v in results.items() if k[0]==split]
        base,final = (statistics.mean(x[i] for x in pairs) for i in (0,1))
        print(f"{split:8}  dates={len(pairs)}  Baseline={base:.10f}  Q79={final:.10f}  delta={final-base:+.10f}  Q79 higher={sum(q>b for b,q,n in pairs)}")

def verify():
    manifest = json.loads((ROOT/"SHA256.json").read_text(encoding="utf-8"))
    for rel,spec in manifest.items():
        p = ROOT/rel
        if not p.is_file() or p.stat().st_size!=spec["bytes"]:
            raise ValueError(f"Missing file or size mismatch: {rel}")
        with p.open("rb") as h:
            if hashlib.file_digest(h,"sha256").hexdigest()!=spec["sha256"]:
                raise ValueError(f"Hash mismatch: {rel}")
    print(f"OK: {len(manifest)} package files verified")

def learning_modules():
    sys.path.insert(0,str(ROOT/"Q79/scripts"))
    import lightgbm as lgb
    import pandas as pd
    from predict import BestModel
    baseline=lgb.Booster(model_file=str(ROOT/"Baseline/results/xinchen_baseline_20261030/models/B0_small_main.txt"))
    plan=json.loads((ROOT/"Q79/model.json").read_text(encoding="utf-8"))
    return pd,baseline,BestModel,plan

def live(args,dest):
    import numpy as np
    pd,base,BestModel,plan=learning_modules()
    frame=pd.read_parquet(args.input,columns=["date","numerai_ticker","feature_country",*plan["features"]])
    # The published predictor validates keys, input quarter and constituent hashes.
    q=BestModel(ROOT/"Q79",device=args.device).predict(frame)
    raw=base.predict(frame[base.feature_name()],num_threads=4)
    b=pd.DataFrame({"numerai_ticker":q.numerai_ticker,"prediction":pd.Series(raw).rank(pct=True,method="average").to_numpy()})
    for name,table in (("baseline",b),("q79",q)):
        preds=table[["numerai_ticker","prediction"]]
        if not (np.isfinite(preds.prediction).all() and preds.prediction.between(0,1).all() and preds.prediction.nunique()>1):
            raise ValueError(f"Invalid {name} scores")
        preds.to_csv(dest/f"{name}.csv",index=False,float_format="%.17g")
    with args.input.open("rb") as h: input_sha=hashlib.file_digest(h,"sha256").hexdigest()
    meta={"quarter":plan["quarter"],"date":str(q.date.iloc[0].date()),"rows":len(q),"input_sha256":input_sha,"device":args.device}
    if input_sha=="eb3804799fc2ee904c9058bf2b6f1114bfb2d50c7b802e430a4e8f831827af1e":
        old=pd.read_csv(ROOT/"examples/expected_q79_round1399.csv")
        if set(old.numerai_ticker)!=set(q.numerai_ticker): raise ValueError("Round 1399 ticker set mismatch")
        merged=q.merge(old,on="numerai_ticker",validate="one_to_one")
        meta["max_rank_difference_vs_archived_gpu"]=float((merged.prediction_x-merged.prediction_y).abs().max())
    (dest/"run.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps(meta,indent=2))

def historical(args,dest):
    import pyarrow.parquet as pq
    from scipy.stats import norm, rankdata
    import numpy as np
    pd,base,BestModel,plan=learning_modules()
    routes=json.loads((ROOT/"historical/routes.json").read_text())
    saved=archive()
    dates={k[1]:v for k,v in saved.items() if args.all or k[1]==args.date}
    if not dates: raise ValueError("Choose one of the archived evaluation dates")
    src=ROOT/"Baseline/data/raw/v6.0/validation.parquet"
    cols=["numerai_ticker","date","feature_country",*plan["features"],"target_jupiter_60"]
    def corr(p,y):
        v=norm.ppf((rankdata(p)-0.5)/len(p))
        y=y-y.mean()
        return float(np.corrcoef(np.sign(v)*abs(v)**1.5,np.sign(y)*abs(y)**1.5)[0,1])
    previous=None; rows=[]
    # Read each involved row group once. Map dates to physical row groups via Parquet statistics.
    pf=pq.ParquetFile(src)
    ix=pf.schema_arrow.get_field_index("date")
    groups=[]
    for i in range(pf.num_row_groups):
        s=pf.metadata.row_group(i).column(ix).statistics
        groups.append((s.min,s.max))
    cached_index=None; cached_frame=None
    for date,(saved_b,saved_q,count) in dates.items():
        chunks=[]
        for i,(start,end) in enumerate(groups):
            if not start<=date<=end: continue
            if cached_index!=i:
                cached_frame=pf.read_row_group(i,columns=cols,use_threads=False).to_pandas()
                cached_index=i
            chunks.append(cached_frame.loc[cached_frame.date==date])
        frame=pd.concat(chunks,ignore_index=True).sort_values("numerai_ticker").reset_index(drop=True)
        if len(frame)!=count or frame.target_jupiter_60.isna().any(): raise ValueError(f"Wrong universe: {date}")
        qr=str(pd.Timestamp(date).to_period("Q"))
        if qr!=previous:
            artifacts={k:dict(path="Q79/"+v["path"],sha256=v["sha256"]) for k,v in plan["artifacts"].items()}
            artifacts.update(routes[qr])
            model=BestModel(ROOT,manifest={**plan,"quarter":qr,"artifacts":artifacts},device=args.device)
            previous=qr
        y=frame.target_jupiter_60.to_numpy()
        p=base.predict(frame[base.feature_name()],num_threads=4)
        result=model.predict(frame)
        bs,qs=corr(p,y),corr(result.signal.to_numpy(),y)
        rows.append([date,count,bs,qs,saved_b,saved_q,bs-saved_b,qs-saved_q])
        if len(rows)==1 or len(rows)%25==0: print(f"{len(rows)}/{len(dates)}: {date}  Baseline={bs:.8f}  Q79={qs:.8f}",flush=True)
    with (dest/"scores.csv").open("w",newline="",encoding="utf-8") as h:
        w=csv.writer(h);w.writerow(["date","rows","Baseline","Q79","archive_baseline","archive_q79","difference_baseline","difference_q79"]);w.writerows(rows)
    print("Largest absolute score differences vs archive:",*[max(abs(row[i]) for row in rows) for i in (6,7)])

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    sub.add_parser("verify"); sub.add_parser("scores")
    p=sub.add_parser("predict");p.add_argument("--input",type=Path,default=DEFAULT_INPUT)
    h=sub.add_parser("history")
    choice=h.add_mutually_exclusive_group(required=True)
    choice.add_argument("--date");choice.add_argument("--all",action="store_true")
    for parser in (h,p):
        parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
        parser.add_argument("--out",required=True,type=Path,help="New output directory")
    args=cli.parse_args()
    if args.action=="verify": return verify()
    if args.action=="scores": return scores()
    out=args.out.resolve()
    if out.exists(): cli.error(f"Choose a new output folder: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(dir=out.parent,prefix=out.name+".tmp-"))
    try:
        (live if args.action=="predict" else historical)(args,stage)
        stage.rename(out)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    print("Saved to",out)
if __name__=="__main__": main()
