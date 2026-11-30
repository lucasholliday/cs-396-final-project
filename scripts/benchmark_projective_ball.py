"""Evaluate source-timed detections, frozen recipes and matched LOGO cohorts."""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark_joint_landing import AUX, COORDS, VIDEO, GYRO
from carry_estimators import QualityRoutedRegressor
from track_projective_ball import ROOT, OUT as TRACKS
from launch_geometry_features import fit

sys.path.insert(0,str(ROOT))
from studio.catalog import TARGETS

OUT=ROOT/'experiments/projective_ball_v1'
fields=[next(v[3] for v in TARGETS.values() if v[2]==col) for col in COORDS+AUX]
core=VIDEO[:2]
wide=VIDEO+['proj_angle','proj_shift','fit_dx_030','fit_rise_030','fit_dx_100','fit_rise_100']
recipes=[(core,'rf3'),(wide+GYRO,'svr1'),(core,'gbr2'),(wide+GYRO,'ridge10'),
         (core,'ridge10'),(core,'svr1'),(wide,'ridge10'),(core,'rf3'),(core,'gbr2'),
         (core,'rf3'),(wide+GYRO,'ridge10')]


def holdouts(frame, carry_recipe=None):
    methods=list(recipes)
    if carry_recipe: methods[0]=carry_recipe
    trainable=frame.dropna(subset=COORDS+AUX)
    golfers=tuple(sorted(trainable.Golfer.unique()))
    @lru_cache(None)
    def base(groups):
        train=trainable[trainable.Golfer.isin(groups)]
        return pd.DataFrame({field:QualityRoutedRegressor.branch(recipe).fit(train[cols].values,train[target])
                             .predict(frame[cols].values) for (cols,recipe),field,target in zip(methods,fields,COORDS+AUX)},index=frame.index)
    results=[]
    for held in golfers:
        groups=tuple(g for g in golfers if g!=held)
        train=trainable[trainable.Golfer!=held]
        test=frame[frame.Golfer==held]
        pred=base(groups).loc[test.index].copy()
        inner=pd.concat([base(tuple(g for g in groups if g!=val)).loc[train.index[train.Golfer==val]] for val in groups]).loc[train.index]
        idx=[fields[i] for i in (0,4,5,7,8,9)]
        model=make_pipeline(StandardScaler(),Ridge(alpha=20)).fit(inner[idx],train[COORDS[2]]-train[COORDS[0]])
        pred[fields[2]]=pred[fields[0]]+np.maximum(0,model.predict(pred[idx]))
        # Physics-coupled lateral carry and rollout
        def lat_feats(df_in):
            aim=3.0*df_in[fields[0]]*np.tan(np.radians(df_in[fields[6]]))
            roll=3.0*(df_in[fields[2]]-df_in[fields[0]])*np.tan(np.radians(df_in[fields[6]]))
            return np.column_stack([aim,df_in[fields[10]],roll])
        in_lat=lat_feats(inner);pr_lat=lat_feats(pred)
        cs_model=Ridge(alpha=50).fit(in_lat[:,:2],train[COORDS[1]])
        in_cs=cs_model.predict(in_lat[:,:2])
        pred[fields[1]]=cs_model.predict(pr_lat[:,:2])
        ts_model=Ridge(alpha=50).fit(np.column_stack([in_cs,in_lat[:,2],inner[fields[10]]]),train[COORDS[3]]-in_cs)
        pred[fields[3]]=pred[fields[1]]+ts_model.predict(np.column_stack([pred[fields[1]],pr_lat[:,2],pred[fields[10]]]))
        results.append(pred)
    return pd.concat(results)


def evaluate():
    before=pd.DataFrame(json.loads((OUT/'before.json').read_text())).set_index('id')
    tracks={p.stem:json.loads(p.read_text()) for p in TRACKS.glob('*.json')}
    assert set(tracks)==set(before.index)
    refs=pd.read_csv(ROOT/'annotations/contact_ball_points.csv')
    rows=[]
    for p in refs.itertuples():
        for stage,track in [('before',before.at[p.shot_id,'ball_track']),('after',tracks[p.shot_id]['observations'])]:
            err=np.nan
            dt=np.nan
            if track:
                q=min(track,key=lambda v:abs(v['playback_s']-p.playback_s))
                dt=abs(q['playback_s']-p.playback_s)
                if dt<=.006:err=np.hypot(q['x']-p.x,q['y']-p.y)
            rows.append(dict(stage=stage,shot_id=p.shot_id,panel=p.panel,time_error_s=dt,error_px=err))
    pd.DataFrame(rows).to_csv(OUT/'point_errors.csv',index=False)
    labels=pd.read_csv(ROOT/'data/manifests/trackman_labels.csv').set_index('Shot ID')
    imu=pd.read_csv(ROOT/'data/processed/club_fusion_features.csv').set_index('shot_id')
    usable=before.club_available & imu.has_club_imu & imu[GYRO].notna().all(axis=1)
    common=labels.reindex(before.index).drop(columns='Golfer').join(before.golfer.rename('Golfer')).join(imu[GYRO])
    new=pd.DataFrame({k:d['geometry'] for k,d in tracks.items()}).T
    new=common.join(new).loc[usable].dropna(subset=wide)
    old=common.join(pd.read_csv(ROOT/'data/processed/launch_geometry_features.csv').set_index('shot_id')).loc[before.used_primary_model & usable]
    # Short windows can be noisy or unavailable. Keep a single 150 ms observation set;
    # compare stable projection coordinates instead of extrapolating speed back to impact.
    candidates=[(core,'svr10'),(core,'svr1'),(['fit_rise_030','fit_rise_100'],'svr1'),
                (['log_vy','log_depth','rise60'],'svr10')]
    def enrich(frame):
        frame=frame.copy()
        frame['log_vy']=np.log1p(frame.proj_vy.clip(lower=0))
        frame['log_depth']=np.log1p(frame.proj_depth_rate)
        frame['rise60']=.06*frame.proj_vy/(1+.06*frame.proj_depth_rate)
        return frame
    def nested(frame):
        frame=enrich(frame)
        parts=[];choices={}
        for held in sorted(frame.Golfer.unique()):
            train=frame[(frame.Golfer!=held)&frame[COORDS[0]].notna()]
            losses=[]
            for cols,recipe in candidates:
                errors=[]
                for val in train.Golfer.unique():
                    inside=train[train.Golfer!=val];valid=train[train.Golfer==val]
                    model=QualityRoutedRegressor.branch(recipe).fit(inside[cols].values,inside[COORDS[0]])
                    errors.extend(abs(model.predict(valid[cols].values)-valid[COORDS[0]]))
                losses.append(np.mean(errors))
            selected=candidates[np.argmin(losses)]
            choices[held]=selected
            parts.append(holdouts(frame,selected).loc[frame.index[frame.Golfer==held]])
        return pd.concat(parts),choices
    fixed=holdouts(new)
    early_features={}
    for key in new.index:
        item=tracks[key];t0=item['seed']['playback_s']
        early_features[key]=fit([p for p in item['observations'] if p['playback_s']-t0<=.080],item['seed'])
    early=common.join(pd.DataFrame(early_features).T).loc[new.index].dropna(subset=wide)
    assert set(early.index)==set(new.index)
    early_nested,_=nested(early)
    nested_full,_=nested(new)
    after=fixed
    choices={golfer:recipes[0] for golfer in new.Golfer.unique()}
    (OUT/'recipes.json').write_text(json.dumps(choices,indent=2))
    after.to_csv(OUT/'predictions.csv',index_label='shot_id')
    new[wide].to_csv(OUT/'geometry_used.csv',index_label='shot_id')
    paired=old.index.intersection(new.index)
    audit=before[['golfer','carry']].copy()
    audit['before_frames']=before.ball_track.str.len()
    audit['after_frames']=[len(tracks[k]['observations']) for k in audit.index]
    audit['club']=before.club_available
    audit['before']=before.used_primary_model
    audit['after']=audit.index.isin(after.index)
    audit['radar']=audit.carry.notna()
    audit['reason']=np.select([audit.after,~audit.club,audit.after_frames.eq(0)],
                              ['','Aligned club IMU unavailable','No unambiguous projective departure'],
                              default='Incomplete club features')
    audit['model_points']=[len(tracks[k]['model_points']) if k in after.index else 0 for k in audit.index]
    audit['before_yd']=before.best_prediction
    audit['after_yd']=after.best_prediction
    audit.to_csv(OUT/'shot_audit.csv',index_label='shot_id')
    summaries=[]
    for name,frame,pred in [('deployed_before',old,before[fields]),('strict_before',old,holdouts(old)),
                            ('nested_150ms',new,nested_full),('nested_80ms',early,early_nested),('strict_after',new,after),('paired_before',old.loc[paired],None),('paired_after',new.loc[paired],None),('paired_nested_after',new.loc[paired],nested(new.loc[paired])[0])]:
        if pred is None:pred=holdouts(frame)
        truth=frame.dropna(subset=COORDS+AUX)
        for which in ['model','training_mean']:
            estimates=pred.loc[truth.index,fields].to_numpy() if which=='model' else np.stack([truth.loc[truth.Golfer!=g,COORDS+AUX].mean().values for g in truth.Golfer])
            delta=estimates-truth[COORDS+AUX].to_numpy()
            metrics=dict(zip(COORDS+AUX,abs(delta).mean(axis=0)))
            for i,key in [(0,'2D landing yd'),(2,'2D rest yd')]:
                metrics[key]=np.hypot(delta[:,i],delta[:,i+1]/3).mean()
            summaries.append(dict(cohort=name,method=which,n=len(truth),**metrics))
    summary=pd.DataFrame(summaries)
    summary.to_csv(OUT/'metrics.csv',index=False)
    print(summary[['cohort','method','n',COORDS[0],COORDS[2],'2D landing yd','2D rest yd']].to_string(index=False))


if __name__=='__main__':evaluate()
