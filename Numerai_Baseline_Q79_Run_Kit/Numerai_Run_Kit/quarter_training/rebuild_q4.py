"""Rebuild the four updated 2026Q4 components from their original warm states."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"Q79/scripts"))
from neural_core import NeuralArtifact, configure_training, nn_features, torch
from tree_continuation import continue_booster

def digest(path):
    with path.open("rb") as h: return hashlib.file_digest(h,"sha256").hexdigest()

def record(name):
    return json.loads((HERE/"recorded"/(name+"_training.json")).read_text())

def read_window(plan,selected,temp):
    dates=plan["training"]["tree_window"]["training_dates"]
    if dates!=plan["training"]["neural_window"]["training_dates"] or len(set(dates))!=208:
        raise ValueError("Invalid archived training schedule")
    cutoff=pd.Timestamp("2026-10-01")-pd.offsets.BDay(65)
    if pd.Timestamp(max(dates))>cutoff: raise ValueError("Training date beyond label cutoff")
    n=record("T79_2026Q4_D03_rows1m_slow")["rows"]
    # A disk-backed array keeps the Python allocation bounded for the tree window.
    x=np.lib.format.open_memmap(temp/"x.npy",mode="w+",dtype=np.float32,shape=(n,len(selected)))
    y=np.empty(n,np.float32);mixed=np.empty_like(y);codes=np.empty(n,np.int16)
    mapping={d:i for i,d in enumerate(dates)}; cursor=0
    target="target_jupiter_60"; aux="target_jupiter_20"
    p=ROOT/"Baseline/data/raw/v6.0/validation.parquet"
    pf=pq.ParquetFile(p); col=pf.schema_arrow.get_field_index("date")
    for i in range(pf.num_row_groups):
        bounds=pf.metadata.row_group(i).column(col).statistics
        if bounds.max<min(dates) or bounds.min>max(dates): continue
        for batch in pf.iter_batches(row_groups=[i],columns=["date",target,aux,*selected],batch_size=8192,use_threads=False):
            df=batch.to_pandas()
            df=df.loc[df.date.isin(mapping)&np.isfinite(df[target])&np.isfinite(df[aux])]
            if df.empty: continue
            end=cursor+len(df)
            x[cursor:end]=df[selected].to_numpy(dtype=np.float32)
            a=df[target].to_numpy(dtype=np.float64);b=df[aux].to_numpy(dtype=np.float64)
            y[cursor:end]=a;mixed[cursor:end]=.75*a+.25*b
            codes[cursor:end]=df.date.map(mapping).to_numpy(dtype=np.int16);cursor=end
    if cursor!=n or len(set(codes.tolist()))!=208: raise ValueError("Wrong training universe")
    if hashlib.sha256(y.tobytes()).hexdigest()!=record("T79_2026Q4_D03_rows1m_slow")["labels_sha256"]:
        raise ValueError("Original observation order/labels differ")
    x.flush()
    return x,y,mixed,[np.flatnonzero(codes==i) for i in range(208)]

def neural(seed,values,labels,groups,plan,device,dest):
    configure_training(seed)
    warm=HERE/"warm"/f"A34_gain300_s{seed}_e2.npz"
    name=f"C76_2026Q4_s{seed}"
    rec=record(name)
    if digest(warm)!=rec["source_model_sha256"]: raise ValueError("Warm checkpoint differs")
    art=NeuralArtifact.load(warm,device=device);model=art.model
    idx=np.asarray(art.config["active_indices"]); idx_tensor=torch.as_tensor(idx,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.05)
    order=torch.randperm(208,generator=torch.Generator().manual_seed(seed)).tolist()
    if order!=rec["date_order"]: raise ValueError("Random date order differs")
    for i in order:
        ids=groups[i]
        a=nn_features(values[ids],art.mean[idx],art.scale[idx])
        x=torch.zeros((len(ids),len(art.features)),dtype=torch.float32,device=device)
        x[:,idx_tensor]=torch.from_numpy(a).to(device)
        y=torch.from_numpy(labels[ids]).to(device)
        model.train();opt.zero_grad(set_to_none=True)
        pred=model(x); pred=pred-pred.mean()
        y=y-y.mean(); tail=y.sign()*y.abs().pow(1.5);tail=tail-tail.mean()
        denom=(pred.square().sum()*tail.square().sum()).clamp_min(1e-12).sqrt()
        loss=1-(pred*tail).sum()/denom
        if not torch.isfinite(loss): raise ValueError("Nonfinite training loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
    dates=plan["training"]["neural_window"]["training_dates"]
    cfg={**art.config,"seed":seed,"lr":.0001,"weight_decay":.05,"date_updates":208,
         "training_objective":"pearson_tail","row_mode":"full_chronological","quarter":"2026Q4",
         "quarter_start":"2026-10-01","training_dates":dates,"auxiliary_weight":.25,"warm_start":True}
    art.config=cfg
    out=dest/(name+".npz");art.save(out)
    expected=ROOT/"Q79"/plan["artifacts"][f"recent_nn_{seed}"]["path"]
    with np.load(expected) as ref,np.load(out) as got:
        delta=max(float(np.abs(got[k]-ref[k]).max()) for k in ref.files if k.startswith("state::"))
    return {"model":name,"max_absolute_parameter_difference":delta,"sha256":digest(out)}

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--part",choices=["trees","neural"],required=True)
    cli.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args();dest=args.out.resolve()
    if dest.exists():cli.error("Use a new output folder")
    dest.mkdir(parents=True)
    plan=json.loads((ROOT/"Q79/model.json").read_text());features=plan["features"]
    if args.part=="neural":
        warm=NeuralArtifact.load(HERE/"warm/A34_gain300_s7_e2.npz",device="cpu")
        selected=[features[i] for i in warm.config["active_indices"]]
        del warm
    else:selected=features
    results=[]
    with tempfile.TemporaryDirectory(dir=dest) as name:
        x,y,mixed,groups=read_window(plan,selected,Path(name))
        try:
            if args.part=="neural":
                for seed in (7,19): results.append(neural(seed,x,mixed,groups,plan,args.device,dest))
            else:
                for source in plan["tree_sources"]:
                    warm=HERE/"warm"/(source+".txt")
                    rec=record("T79_2026Q4_"+source)
                    if digest(warm)!=rec["source_model_sha256"]: raise ValueError("Warm checkpoint differs")
                    booster=continue_booster(warm,x,y,features,50)
                    path=dest/f"T79_2026Q4_{source}.txt";booster.save_model(str(path))
                    results.append({"model":source,"trees":booster.num_trees(),"sha256":digest(path),
                                    "matches_archive":digest(path)==rec["model_sha256"]})
                    del booster
        finally:
            del x
    (dest/"comparison.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2))
if __name__=="__main__":main()
