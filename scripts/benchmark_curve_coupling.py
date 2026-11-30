"""Curvature timing and signed lateral endpoint decomposition, golfer-held-out."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from studio.catalog import archive

OUT=ROOT/'experiments/curve_coupling_v1'
OUT.mkdir(exist_ok=True)
r=pd.DataFrame([row for row in archive().values() if row['used_primary_model']]).set_index('id')
manifest=pd.read_csv(ROOT/'data/manifests/shot_manifest.csv').set_index('shot_id').loc[r.index]
geom=pd.read_csv(ROOT/'data/processed/launch_geometry_features.csv').set_index('shot_id').loc[r.index]
video=geom[['proj_angle','proj_vx','proj_vy','proj_depth_rate']].to_numpy()
sessions={p:pd.read_csv(ROOT/p) for p in manifest.club_candidate.unique()}
groups=r.golfer.to_numpy()
people=tuple(sorted(set(groups)))
truth=r[['curve_ft','carry_side_ft','total_side_ft']].to_numpy()
deployed=r[['best_curve_ft','best_carry_side_ft','best_total_side_ft']].to_numpy()
windows={'early':(-180,-80),'delivery':(-80,-15),'close':(-50,-10),'broad':(-140,-15),
         'straddle':(-40,40),'release':(0,100),'late':(100,400)}
features={name:[] for name in windows}
counts=[]
for key,row in manifest.iterrows():
    sensor=sessions[row.club_candidate]
    ms=(sensor.t_ns.to_numpy()*1e-9-row.club_peak_candidate_s)*1000
    for name,(lo,hi) in windows.items():
        keep=(ms>=lo)&(ms<=hi)
        g=sensor.loc[keep,['gx_rad_s','gy_rad_s','gz_rad_s']].to_numpy()
        assert len(g)>=4
        counts.append((key,name,len(g)))
        n=np.linalg.norm(g,axis=1)
        feats=[np.mean(g[:,2]/(n+.001)),np.mean(g[:,0]/(g[:,1]+.001)),(g[-1,2]-g[0,2])/(n.max()+.001)]
        axis=g/np.maximum(n[:,None],.001)
        feats.extend([np.median(axis[:,2]),np.median(axis[:,0]),np.trapezoid(g[:,2],ms[keep]/1000),np.median(n)])
        features[name].append(feats)
features={k:np.array(v) for k,v in features.items()}
# Fixed estimator and transform in the single-window sweep.
design={'video':video}
for name,f in features.items():
    design[name]=np.column_stack([video,f[:,:3]])
design['delivery_only']=features['delivery'][:,:3]
design['delivery_roll']=features['delivery'][:,[0]]
design['delivery_integral']=np.column_stack([video,features['delivery'][:,3:]])
design['split_pre']=np.column_stack([video,features['early'][:,3:],features['delivery'][:,3:]])
design['pre_post']=np.column_stack([video,features['delivery'][:,3:],features['release'][:,3:]])
design['pre_late']=np.column_stack([video,features['delivery'][:,3:],features['late'][:,3:]])

@lru_cache(None)
def forecast(training,name):
    m=np.isin(groups,training)
    X=design[name]
    model=make_pipeline(StandardScaler(),Ridge(alpha=10))
    return model.fit(X[m],truth[m,0]).predict(X)

def choose(training):
    scores={}
    for name in design:
        scores[name]=np.mean([np.abs(forecast(tuple(g for g in training if g!=val),name)[groups==val]-truth[groups==val,0]).mean() for val in training])
    return min(scores,key=scores.get)

records=[]
choices=[]
for held in people:
    tr=tuple(g for g in people if g!=held)
    mask=groups==held
    chosen=choose(tr)
    choices.append((held,chosen))
    # Predict the part of each lateral coordinate remaining after subtracting signed curve.
    # No held-out curvature or TrackMan launch direction enters any prediction.
    base=make_pipeline(StandardScaler(),Ridge(alpha=10))
    side=truth[:,1:]
    direct=base.fit(video[~mask],side[~mask]).predict(video[mask])
    origin=base.fit(video[~mask],side[~mask]-truth[~mask,:1]).predict(video[mask])
    curves={name:forecast(tr,name)[mask] for name in design}
    curves['pre_average']=(curves['early']+curves['delivery']+curves['broad'])/3
    curves['conservative']=(curves['broad']+deployed[mask,0])/2
    curves['nested']=curves[chosen]
    curves['training_mean']=np.full(sum(mask),truth[~mask,0].mean())
    for name,c in curves.items():
        # Pair substitutions: each preserves the rest of its own endpoint estimator.
        modes={'deployed endpoints':deployed[mask,1:],
               'replace curve':deployed[mask,1:]+(c-deployed[mask,0])[:,None],
               'half correction':deployed[mask,1:]+.5*(c-deployed[mask,0])[:,None],
               'separate start line':origin+c[:,None]}
        if name=='video':modes['direct video']=direct
        if name=='nested':
            modes['decomposition control']=origin+deployed[mask,:1]
        for mode,s in modes.items():
            for i,key in enumerate(r.index[mask]):
                records.append((key,held,name,mode,c[i],*s[i]))
df=pd.DataFrame(records,columns=['id','golfer','curve_model','endpoint_model','curve','land_side','rest_side'])
base=r[['golfer','best_curve_ft','best_carry_side_ft','best_total_side_ft']].reset_index().set_axis(['id','golfer','curve','land_side','rest_side'],axis=1)
df=pd.concat([df,base.assign(curve_model='deployed',endpoint_model='deployed endpoints')],ignore_index=True)
data=r.loc[df.id]
for target,field in [('curve','curve_ft'),('land_side','carry_side_ft'),('rest_side','total_side_ft')]:
    df[target+'_ae']=abs(df[target].to_numpy()-data[field].to_numpy())
df['landing']=np.hypot(df.land_side_ae/3,(data.best_prediction-data.carry).to_numpy())
df['resting']=np.hypot(df.rest_side_ae/3,(data.best_total_yd-data.total_actual).to_numpy())
df['correct_sign']=np.where(data.curve_ft.to_numpy()!=0,np.sign(df.curve)==np.sign(data.curve_ft.to_numpy()),np.nan)
metrics=['curve_ae','correct_sign','land_side_ae','rest_side_ae','landing','resting']
df.to_csv(OUT/'predictions.csv',index=False)
df.groupby(['curve_model','endpoint_model'])[metrics].mean().to_csv(OUT/'metrics.csv')
df.groupby(['curve_model','endpoint_model','golfer'])[metrics].mean().to_csv(OUT/'per_golfer.csv')
pd.DataFrame(choices,columns=['held','inner_choice']).to_csv(OUT/'selections.csv',index=False)
pd.DataFrame(counts,columns=['id','window','samples']).to_csv(OUT/'support.csv',index=False)
print(df[df.endpoint_model=='replace curve'].groupby('curve_model')[metrics].mean().round(2).sort_values('curve_ae'))
print(choices)
