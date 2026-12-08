"""Predict only the selected Q79 rolling composite; no target columns or upload."""
import argparse,hashlib,json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from neural_core import configure_training
from stable_neural_inference import FixedShapeNeural
from masked_neural_inference import MaskedFixedShapeNeural
from tree_reference_refresh import reference_swap_recipes
from constants import KEYS

class BestModel:
    def __init__(self,root,manifest=None,device=None):
        self.root=Path(root);self.plan=manifest or json.loads((self.root/'model.json').read_text());self.device=device
        configure_training(7);self.models={}
        for name,spec in self.plan['artifacts'].items():
            path=self.root/spec['path']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:raise ValueError('Checkpoint hash mismatch: '+name)
            if path.suffix=='.txt':model=lgb.Booster(model_file=str(path));features=model.feature_name()
            else:
                model=(MaskedFixedShapeNeural if name.startswith('recent_nn_') else FixedShapeNeural).load(path,device=device);features=model.features
            if not set(features)<=set(self.plan['features']):raise ValueError('Unexpected component feature names')
            self.models[name]=model
    def predict(self,frame):
        plan=self.plan;frame=frame.copy()
        if frame.empty or frame[KEYS].isna().any().any():raise ValueError('Empty input or missing stock/date keys')
        frame['date']=pd.to_datetime(frame.date,errors='raise').dt.normalize();frame['numerai_ticker']=frame.numerai_ticker.astype(str).str.strip()
        if frame.date.nunique()!=1 or frame.duplicated(KEYS).any() or frame.numerai_ticker.eq('').any():raise ValueError('Supply one complete unique stock/date cross-section')
        if str(frame.date.iloc[0].to_period('Q'))!=plan['quarter']:raise ValueError('No audited snapshot for this input quarter; shipped snapshot is '+plan['quarter'])
        caller=frame[KEYS].copy();frame=frame.sort_values(KEYS,kind='stable').reset_index(drop=True)
        if np.isinf(frame[plan['features']].to_numpy(dtype=np.float32)).any():raise ValueError('Infinite feature value')
        def tree(name):
            model=self.models[name]
            return model.predict(frame[model.feature_name()],num_threads=8)
        work=frame.copy()
        for name in plan['recipe_finalists']+['S19','S42']:work[name]=tree(name)
        seed_members=[plan['seed_base'],'S19','S42']
        work['E_seed_mean']=work.groupby('date')[seed_members].rank(method='average',pct=True).mean(axis=1)
        work['E_recipe_mean']=work.groupby('date')[plan['recipe_finalists']].rank(method='average',pct=True).mean(axis=1)
        work['C2_seed_recipe_half']=work.groupby('date')[['E_seed_mean','E_recipe_mean']].rank(method='average',pct=True).mean(axis=1)
        for name in ['J8a','J8b']:work[name]=self.models[name].predict(frame)
        ranks=work.groupby('date')[['C2_seed_recipe_half','J8a','J8b']].rank(method='average',pct=True)
        work['_stable_nn_mean']=.5*(ranks.J8a+ranks.J8b)
        work['S8_stable']=.5*ranks.C2_seed_recipe_half+.5*work.groupby('date')._stable_nn_mean.rank(method='average',pct=True)
        for seed in [7,19]:work[f'NN76_rolling_s{seed}']=self.models[f'recent_nn_{seed}'].predict(frame)
        columns=[]
        # S8 uses C2 above; refreshed L3 uses the continued tree pair.
        for source in plan['tree_sources']:
            col='BT79_rolling_'+source;work[col]=tree('recent_'+source);columns.append(col)
        values=reference_swap_recipes(work,plan['legacy_plan']['feature_groups'],plan['legacy_plan']['matrix'],plan['continuous_features'],columns,'S8_stable',plan['fixed_neural_columns'])
        result=work[KEYS].copy();result['signal']=values['adjusted']
        result=caller.merge(result,on=KEYS,how='left',sort=False,validate='one_to_one')
        if not np.isfinite(result.signal).all():raise ValueError('Nonfinite signal')
        result['prediction']=result.signal.rank(method='average',pct=True)
        return result

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--device',choices=['cpu','cuda']);args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    root=Path(__file__).resolve().parents[1];model=BestModel(root,device=args.device)
    frame=pd.read_parquet(args.input,columns=KEYS+model.plan['features']+['feature_country']);pred=model.predict(frame)
    args.output.parent.mkdir(parents=True,exist_ok=True);pred[['numerai_ticker','prediction']].to_csv(args.output,index=False,float_format='%.17g')
    manifest=dict(model=model.plan['model'],quarter=model.plan['quarter'],rows=len(pred),date=str(pred.date.iloc[0].date()),input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),csv_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),uploaded=False)
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(manifest))

if __name__=='__main__':main()
