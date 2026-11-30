"""Rank inputs of each displayed winner by held-golfer permutation MAE increase."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor,GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from video_launch_benchmark import build_regressor
from benchmark import load_data
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from studio.catalog import benchmarks,TARGETS

def nested(name):
    if name=='mean':return DummyRegressor()
    est={'ridge10':Ridge(alpha=10),'ridge100':Ridge(alpha=100),'trees':ExtraTreesRegressor(n_estimators=150,min_samples_leaf=4,random_state=396,n_jobs=1),
         'gbr':GradientBoostingRegressor(n_estimators=100,max_depth=3,min_samples_leaf=4,random_state=396),
         **{f'svr{c}':TransformedTargetRegressor(regressor=SVR(C=c),transformer=StandardScaler()) for c in (1,10)}}[name]
    return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),est)

def main():
    from club_fusion_benchmark import build_pipeline
    _,base=load_data();base=base.set_index('shot_id')
    def read(file):return pd.read_csv(ROOT/'data/processed'/file).set_index('shot_id')
    base=base.join(read('launch_geometry_features.csv')).join(read('audited_launch_features.csv').add_prefix('launch_'),rsuffix='_audit')
    core=['proj_vy','proj_depth_rate'];compact=core+['proj_vx','proj_angle','proj_fit_rmse']
    rich=core+['proj_vx','proj_shift','proj_fit_rmse','proj_angle','proj_asymptote_y']+[f'fit_{k}_{t}' for t in ['030','050','100'] for k in ['dx','rise']]
    fixed=[f'launch_{k}_{t}' for t in ['020','040','060','080'] for k in ['dx','rise']]+['launch_tracked']
    watch=[c for c in base.select_dtypes('number') if c.startswith('watch_') and c not in ['watch_impact_s','watch_peak_candidate_s']]
    club=[c for c in base.select_dtypes('number') if c.startswith(('club_gyro','club_accel'))]
    sets={'core2':core,'core2_angle':core+['proj_vx','proj_angle'],'video_all':rich+fixed,'video_fixed_time':fixed,'video_fusion':compact+watch+club}
    selected=json.loads((ROOT/'experiments/all_targets_v1/selections.json').read_text())
    families={(r['target'],r['features'],r['held_golfer']):r['selected'] for r in selected if 'held_golfer' in r and 'selected' in r}
    outputs={};rng=np.random.default_rng(396)
    vision=read('video_launch_features.csv').join(read('club_fusion_features.csv'),rsuffix='_imu')
    v=['ball_angle_deg','ball_speed_px_s','ball_rise_px','ball_lateral_dx_px']
    c=['dynamic_face_angle_deg','roll_ratio_mean','path_tilt_ratio','roll_closure_ratio']
    for short,entry in zip(TARGETS,benchmarks()):
        for source,directory in [('All targets · nested LOGO','all_targets_v1'),('Club fusion · LOGO','club_fusion_v1'),('Launch video · LOGO','video_launch_v1')]:
            opts=[r for r in entry['runs'] if r['source']==source]
            if not opts:continue
            best=opts[0]['family'];pred=pd.read_csv(ROOT/'experiments'/directory/'predictions.csv')
            if directory=='all_targets_v1':
                pred=pred[(pred.target==short)&(pred.features==best)&(pred.method=='nested')]
                data=base;cols=[col for col in sets[best] if col in base]
            else:
                pred=pred[pred.target==TARGETS[short][2]];data=vision
                if directory=='club_fusion_v1':
                    pred=pred[pred.model_name==best];cols=c if 'IMU Only' in best else v+c if 'Fusion' in best else v[:1] if 'Single' in best else v
                else:
                    pred=pred[pred.model==best];cols=v+['ball_duration_s','abs_angle_deg','mishit_push_flag','club_speed_px_s','smash_factor_proxy']
            pred=pred.set_index('shot_id');X=data.loc[pred.index,cols];total=np.zeros(len(cols))
            for golfer in pred.golfer.unique():
                test=pred.golfer==golfer
                if directory=='all_targets_v1':model=nested(families[short,best,golfer])
                elif directory=='club_fusion_v1':model=build_pipeline(alpha=10 if len(cols)==1 else 5)
                else:model=build_regressor(best)
                model.fit(X.loc[~test],pred.actual[~test]);xt=X.loc[test];truth=pred.actual[test].to_numpy()
                original=abs(model.predict(xt)-truth)
                for j,col in enumerate(cols):
                    for _ in range(3):
                        changed=xt.copy();changed[col]=rng.permutation(changed[col]);total[j]+=(abs(model.predict(changed)-truth)-original).sum()/3
            outputs[entry['target']+'|'+source]=[{'feature':cols[j],'increase':round(total[j]/len(X),3)} for j in np.argsort(-total)[:3]]
    (ROOT/'models/studio_camera/feature_ranks.json').write_text(json.dumps(outputs,indent=2))
if __name__=='__main__':main()
