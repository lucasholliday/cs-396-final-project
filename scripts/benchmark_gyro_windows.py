"""Matched-window ablation with training-golfer-only window selection."""
from pathlib import Path
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from studio.catalog import archive
from carry_estimators import QualityRoutedRegressor

OUT=ROOT/'experiments/gyro_windows_v1'
OUT.mkdir(exist_ok=True)
rows=pd.DataFrame([r for r in archive().values() if r['used_primary_model']]).set_index('id')
manifest=pd.read_csv(ROOT/'data/manifests/shot_manifest.csv').set_index('shot_id').loc[rows.index]
geometry=pd.read_csv(ROOT/'data/processed/launch_geometry_features.csv').set_index('shot_id').loc[rows.index]
video=geometry[['proj_vy','proj_depth_rate','proj_vx','proj_fit_rmse','proj_angle','proj_shift','fit_dx_030','fit_rise_030','fit_dx_100','fit_rise_100']].to_numpy()
gyro=pd.read_csv(ROOT/'data/processed/club_fusion_features.csv').set_index('shot_id').loc[rows.index]
existing=gyro[['roll_ratio_mean','path_tilt_ratio','roll_closure_ratio']].to_numpy()
windows={'early_down':(-250,-80),'delivery':(-80,-15),'near_peak':(-25,25),'release100':(0,100),'follow400':(0,400),'late_follow':(100,400)}
features={k:[] for k in windows}
coverage=[]
sessions={p:pd.read_csv(ROOT/p) for p in manifest.club_candidate.unique()}
for key,row in manifest.iterrows():
    imu=sessions[row.club_candidate]
    ms=(imu.t_ns.to_numpy()*1e-9-row.club_peak_candidate_s)*1000
    for name,(lo,hi) in windows.items():
        section=imu.loc[(ms>=lo)&(ms<=hi),['gx_rad_s','gy_rad_s','gz_rad_s']].to_numpy()
        coverage.append((key,name,len(section)))
        if len(section)<4:
            features[name].append([np.nan]*5)
            continue
        speed=np.linalg.norm(section,axis=1)
        direction=section/np.maximum(speed[:,None],.001)
        features[name].append([*direction.mean(axis=0),np.quantile(speed,.9),speed[-1]-speed[0]])
features={k:np.array(v) for k,v in features.items()}
sets={'video':np.empty((len(rows),0)),'current65':existing,**features}
for name,parts in {'current_plus100':['release100'],'current_plus400':['follow400'],
                   'split_release':['release100','late_follow'],'swing_sequence':['early_down','near_peak','release100','late_follow']}.items():
    sets[name]=np.column_stack([existing]+[features[p] for p in parts])
targets=['curve_ft','carry_side_ft','total_side_ft','carry']
truth=rows[targets].to_numpy()
golfers=rows.golfer.to_numpy()
people=sorted(set(golfers))
# Same regression and video inputs for every window within each target.
# Carry follows the deployed two-input SVR; direction/endpoint regressions use ridge shrinkage.
pred={}
for size in [len(people)-2,len(people)-1]:
    for train in combinations(people,size):
        mask=np.isin(golfers,train)
        for name,club in sets.items():
            design=np.column_stack([video,club])
            model=make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=10))
            lateral=model.fit(design[mask],truth[mask,:3]).predict(design)
            design=np.column_stack([video[:,:2],club])
            carry=QualityRoutedRegressor.branch('svr10').fit(design[mask],truth[mask,3]).predict(design)
            pred[train,name]=np.column_stack([lateral,carry])
outer={name:np.empty_like(truth) for name in [*sets,'nested']}
choices=[]
for held in people:
    train=tuple(g for g in people if g!=held)
    test=golfers==held
    scores=[]
    for name in sets:
        outer[name][test]=pred[train,name][test]
        fold_errors=[]
        for val in train:
            inner=tuple(g for g in train if g!=val)
            m=golfers==val
            fold_errors.append(np.abs(pred[inner,name][m]-truth[m]).mean(axis=0))
        scores.append(np.mean(fold_errors,axis=0))
    for j,target in enumerate(targets):
        chosen=list(sets)[np.argmin(np.array(scores)[:,j])]
        outer['nested'][test,j]=outer[chosen][test,j]
        choices.append((held,target,chosen))
outer['deployed']=rows[['best_curve_ft','best_carry_side_ft','best_total_side_ft','best_prediction']].to_numpy()
# A retrospective target-specific blend; retain deployed forward predictions.
candidate=outer['deployed'].copy()
candidate[:,0]=(candidate[:,0]+outer['current65'][:,0])/2
candidate[:,1:3]=(candidate[:,1:3]+outer['late_follow'][:,1:3])/2
outer['target_blend']=candidate
outer['training_mean']=np.array([truth[golfers!=g].mean(axis=0) for g in golfers])
records=[]
for name,v in outer.items():
    for i,(shot,r) in enumerate(rows.iterrows()):
        errs=abs(v[i]-truth[i])
        # Hold deployed forward endpoints constant to isolate lateral effects.
        landing=np.hypot(errs[1]/3,r.best_prediction-r.carry)
        final=np.hypot(errs[2]/3,r.best_total_yd-r.total_actual)
        records.append([shot,r.golfer,name,*v[i],*errs,landing,final])
metrics=[t+'_mae' for t in targets]+['landing_fixed_forward','final_fixed_forward']
df=pd.DataFrame(records,columns=['shot','golfer','method',*targets,*metrics])
df.to_csv(OUT/'predictions.csv',index=False)
df.groupby('method')[metrics].mean().to_csv(OUT/'metrics.csv')
df.groupby(['method','golfer'])[metrics].mean().to_csv(OUT/'by_golfer.csv')
pd.DataFrame(choices,columns=['held_out','target','training_choice']).to_csv(OUT/'selections.csv',index=False)
pd.DataFrame(coverage,columns=['shot','window','samples']).to_csv(OUT/'coverage.csv',index=False)
print(df.groupby('method')[metrics].mean().round(2).to_string())
