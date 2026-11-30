"""Read-only archive adapter and matched-cohort benchmark summaries."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT/'data/processed/studio_live'
TARGETS = {
    'carry_yd': ('Flat carry','yd','Carry flat (yd)','best_prediction'),
    'total_yd': ('Total distance','yd','Total (yd)','best_total_yd'),
    'ball_speed_mph': ('Ball speed','mph','Ball speed (mph)','best_ball_speed'),
    'launch_angle_deg': ('Launch angle','°','Launch angle (deg)','best_launch_angle'),
    'launch_dir_deg': ('Launch direction','°','Launch direction (deg; R+)','best_launch_direction'),
    'curve_ft': ('Curve','ft','Curve signed (ft; R+)','best_curve_ft'),
    'carry_side_ft': ('Carry side','ft','Carry side (ft; R+)','best_carry_side_ft'),
    'height_ft': ('Apex height','ft','Height (ft)','best_height_ft'),
    'landing_angle_deg': ('Landing angle','°','Landing angle (deg)','best_landing_angle'),
    'hang_time_s': ('Hang time','s','Hang time (s)','best_hang_time'),
}

@lru_cache(maxsize=1)
def archive():
    html=(ROOT/'outputs/research_viewer/index.html').read_text()
    rows=json.loads(html.split('const data=',1)[1].split(';const $',1)[0])
    labels=pd.read_csv(ROOT/'data/manifests/trackman_labels.csv').set_index('Shot ID')
    sensors=pd.read_csv(ROOT/'data/manifests/shot_manifest.csv').set_index('shot_id')
    for r in rows:
        key=r['id']
        accepted=bool(r['used_primary_model'] and r['best_prediction'] is not None and r['club_available'] and not r.get('ball_rejection'))
        r['used_primary_model']=accepted
        r['model_source']='Primary launch geometry' if accepted else 'Prediction withheld'
        land=labels.at[key,'Landing angle (deg)'] if key in labels.index else None
        r['landing_angle']=float(land) if pd.notna(land) else None
        if not accepted:
            r['fallback_reason']=r.get('ball_rejection') or r.get('fallback_reason') or ('Club recording unavailable for full prediction' if not r['club_available'] else 'No accepted launch geometry')
            for field in list(r):
                if field.startswith('best_') or field in ('prediction','assisted_prediction'):
                    r[field]=None
        r.update(input_url=f'/api/video/{key}',has_trackman=r['carry'] is not None,
                 watch_available=bool(pd.notna(sensors.at[key,'watch_candidate'])),live=False)
        for field in ['club_native','ball_forecasts','reviewed_points','clubhead_track','clubhead_frame_map']:
            r.pop(field,None)
    return {r['id']:r for r in rows}

def summary(r):
    fields=['id','golfer','session','has_trackman','live','watch_available','club_available','model_source',
            'used_primary_model','fallback_reason','launch_frames_used',
            'carry','total_actual','carry_side_ft','total_side_ft','launch_direction','best_total_side_ft']
    out={k:r.get(k) for k in fields+[v[3] for v in TARGETS.values()]}
    out['track_frames']=len(r.get('ball_track') or [])
    out['has_ball_track']=bool(r.get('ball_track'))
    cv=_stratified_cv_predictions()
    if r['id'] in cv.index:
        row_cv=cv.loc[r['id']]
        out['cv_prediction']=float(row_cv['best_prediction'])
        out['cv_total_yd']=float(row_cv['best_total_yd'])
        out['cv_carry_side_ft']=float(row_cv['best_carry_side_ft'])
        out['cv_total_side_ft']=float(row_cv['best_total_side_ft'])
    return out

def row(key):
    if key in archive(): return archive()[key]
    if not key.startswith('live_') or not key.replace('_','').isalnum(): raise KeyError(key)
    file=LIVE/key/'shot.json'
    if not file.is_file(): raise KeyError(key)
    result=json.loads(file.read_text())
    if not (result.get('club_available') and result.get('used_primary_model')
            and result.get('launch_geometry') and not result.get('ball_rejection')
            and 'fallback' not in result.get('model_source','').lower()):
        for field in list(result):
            if field.startswith('best_') or field in ('prediction','assisted_prediction','gate_probability'):
                result[field]=None
        result.update(model_source='Prediction withheld',prediction_status='withheld',used_primary_model=False,
                      flight_continuation=None,fallback_reason=result.get('fallback_reason') or 'Clean tracking and aligned club IMU required')
    return result


TRUTH=['carry','total_actual','ball_speed','launch','launch_direction','curve_ft','carry_side_ft','height_ft','landing_angle','hang_time_s','total_side_ft']
TARGETS['total_side_ft']=('Total side','ft','Total side (ft; R+)','best_total_side_ft')

MODEL_META={
    'Flat carry':('Camera (240 fps)','Random Forest (150 trees, min_leaf=3)',
        ['proj_vy (vertical launch rate)','proj_depth_rate (1/z perspective shrink)'],
        'Fits 150 decision trees on upward pixel speed and perspective shrink rate from the first 150 ms of ball flight. Tree splits isolate low-launch mishits from full iron shots without blending them together.'),
    'Total distance':('Camera (Coupled)','Random Forest Carry + Ridge(20) Rollout',
        ['Predicted carry','Ball speed','Launch angle','Apex height','Landing angle','Hang time'],
        'Predicts flat carry first, then adds a non-negative rollout distance learned by Ridge(20) from the six cross-fitted flight parameters so Total distance stays physically consistent with Carry.'),
    'Ball speed':('Camera (240 fps)','Ridge Regression (α=10)',
        ['proj_vy (vertical launch rate)','proj_depth_rate (1/z perspective shrink)'],
        'Linearly combines standardized upward pixel velocity and perspective depth-shrink rate to estimate true exit speed off the clubface.'),
    'Launch angle':('Camera (240 fps)','SVR (RBF kernel, C=1)',
        ['proj_vy (vertical launch rate)','proj_depth_rate (1/z perspective shrink)'],
        'Maps the ratio and scale of early vertical rise rate vs. perspective shrink rate into vertical launch elevation using a smooth Gaussian-kernel SVR.'),
    'Launch direction':('Camera (240 fps)','Ridge Regression (α=10)',
        ['proj_vx','proj_vy','proj_depth_rate','proj_angle (atan2)','proj_shift','fit_dx_030 / 100','fit_rise_030 / 100'],
        'Uses early horizontal-vs-vertical image departure angle and 30–100 ms displacement offsets to predict initial horizontal start line (right positive).'),
    'Curve':('Camera + Club IMU','Ridge Regression (α=10)',
        ['Camera trajectory (9 features)','roll_ratio_mean (−80..−15 ms)','roll_closure_ratio','path_tilt_ratio','dynamic_face_angle_deg'],
        'Fuses camera start-line geometry with hosel gyro shaft-roll and face-closure ratios during the 65 ms before impact to predict fade/draw aerodynamic curve.'),
    'Carry side':('Camera + Club IMU (Coupled)','Ridge Regression (α=50)',
        ['3 · Carry · tan(LaunchDir) (start-line aim)','Predicted Curve (ft, from Camera + Club IMU)'],
        'Combines predicted carry distance and start-line direction into a geometric aim offset, then adds predicted aerodynamic curve so sideways landing stays consistent with launch direction and gyro curvature.'),
    'Total side':('Camera + Club IMU (Coupled)','Carry Side + Ridge(50) Lateral Rollout',
        ['Predicted Carry Side','3 · Rollout · tan(LaunchDir)','Predicted Curve (ft)'],
        'Starts from predicted Carry Side and adds a coupled lateral rollout term based on forward rollout distance, start-line direction, and curve—preventing physically impossible side-to-side reversals after landing.'),
    'Apex height':('Camera (240 fps)','Random Forest (150 trees, min_leaf=3)',
        ['proj_vy (vertical launch rate)','proj_depth_rate (1/z perspective shrink)'],
        'Uses 150 decision trees on early vertical launch rate and perspective shrink rate to predict peak trajectory height.'),
    'Landing angle':('Camera (240 fps)','Gradient Boosting (depth=2, 80 trees)',
        ['proj_vy (vertical launch rate)','proj_depth_rate (1/z perspective shrink)'],
        'Boosted shallow trees capture the nonlinear relationship between initial climb/depth rates and descent steepness at landing.'),
    'Hang time':('Camera (240 fps)','Random Forest (150 trees, min_leaf=3)',
        ['proj_vy (vertical launch rate)','proj_depth_rate (1/z perspective shrink)'],
        'Uses 150 decision trees on upward launch rate and perspective depth rate to estimate total airborne duration.'),
}

@lru_cache(maxsize=1)
def _stratified_cv_predictions():
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import sys
    if str(ROOT/'scripts') not in sys.path:
        sys.path.insert(0,str(ROOT/'scripts'))
    from benchmark_joint_landing import AUX,COORDS,GYRO
    from benchmark_projective_ball import recipes,fields
    from carry_estimators import QualityRoutedRegressor

    rows=[r for r in archive().values() if r['used_primary_model'] and r['has_trackman']]
    pids=[r['id'] for r in rows]
    labels=pd.read_csv(ROOT/'data/manifests/trackman_labels.csv').set_index('Shot ID')
    geo=pd.read_csv(ROOT/'experiments/projective_ball_v1/geometry_used.csv').set_index('shot_id')
    club=pd.read_csv(ROOT/'data/processed/club_fusion_features.csv').set_index('shot_id')
    df=labels.loc[pids].join(geo).join(club[GYRO])
    targets=COORDS+AUX

    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=396)
    base=pd.DataFrame(index=df.index,columns=fields,dtype=float)
    for tr_i,te_i in skf.split(df,df['Golfer']):
        tr,te=df.iloc[tr_i],df.iloc[te_i]
        for (cols,rname),f,t in zip(recipes,fields,targets):
            m=QualityRoutedRegressor.branch(rname).fit(tr[cols].values,tr[t].values)
            base.loc[te.index,f]=m.predict(te[cols].values)

    # Coupled Total, Carry Side, and Total Side out-of-fold
    out=base.copy()
    for tr_i,te_i in skf.split(df,df['Golfer']):
        tr_idx,te_idx=df.index[tr_i],df.index[te_i]
        idx=[fields[i] for i in (0,4,5,7,8,9)]
        rm=make_pipeline(StandardScaler(),Ridge(alpha=20)).fit(base.loc[tr_idx,idx],df.loc[tr_idx,COORDS[2]]-df.loc[tr_idx,COORDS[0]])
        out.loc[te_idx,fields[2]]=out.loc[te_idx,fields[0]]+np.maximum(0,rm.predict(base.loc[te_idx,idx]))
        def lat_feats(f_df):
            aim=3.0*f_df[fields[0]]*np.tan(np.radians(f_df[fields[6]]))
            roll=3.0*(f_df[fields[2]]-f_df[fields[0]])*np.tan(np.radians(f_df[fields[6]]))
            return np.column_stack([aim,f_df[fields[10]],roll])
        tr_lat=lat_feats(out.loc[tr_idx]);te_lat=lat_feats(out.loc[te_idx])
        cs_m=Ridge(alpha=50).fit(tr_lat[:,:2],df.loc[tr_idx,COORDS[1]])
        in_cs=cs_m.predict(tr_lat[:,:2])
        out.loc[te_idx,fields[1]]=cs_m.predict(te_lat[:,:2])
        ts_m=Ridge(alpha=50).fit(np.column_stack([in_cs,tr_lat[:,2],out.loc[tr_idx,fields[10]]]),df.loc[tr_idx,COORDS[3]]-in_cs)
        out.loc[te_idx,fields[3]]=out.loc[te_idx,fields[1]]+ts_m.predict(np.column_stack([out.loc[te_idx,fields[1]],te_lat[:,2],out.loc[te_idx,fields[10]]]))
    return out

@lru_cache(maxsize=1)
def benchmarks():
    frame=pd.DataFrame([r for r in archive().values() if r['used_primary_model'] and r['club_available']]).set_index('id',drop=False)
    cv=_stratified_cv_predictions().reindex(frame.index)
    l2d=np.hypot(frame['best_prediction']-frame['carry'],(frame['best_carry_side_ft']-frame['carry_side_ft'])/3.0).dropna()
    r2d=np.hypot(frame['best_total_yd']-frame['total_actual'],(frame['best_total_side_ft']-frame['total_side_ft'])/3.0).dropna()
    ep_logo=dict(landing_2d=float(l2d.mean()),landing_2d_med=float(l2d.median()),rest_2d=float(r2d.mean()),rest_2d_med=float(r2d.median()),n=int(len(l2d)))
    cv_l2d=np.hypot(cv['best_prediction']-frame['carry'],(cv['best_carry_side_ft']-frame['carry_side_ft'])/3.0).dropna()
    cv_r2d=np.hypot(cv['best_total_yd']-frame['total_actual'],(cv['best_total_side_ft']-frame['total_side_ft'])/3.0).dropna()
    ep_cv=dict(landing_2d=float(cv_l2d.mean()),landing_2d_med=float(cv_l2d.median()),rest_2d=float(cv_r2d.mean()),rest_2d_med=float(cv_r2d.median()),n=int(len(cv_l2d)))
    result=[]
    for (name,unit,_,pred),truth in zip(TARGETS.values(),TRUTH):
        g=frame.dropna(subset=[pred,truth])
        error=(g[pred]-g[truth]).abs()
        mean=g.golfer.map({who:g.loc[g.golfer!=who,truth].mean() for who in g.golfer.unique()})
        sensors,model_name,feats,how=MODEL_META[name]
        cv_err=(cv.loc[g.index,pred]-g[truth]).abs()
        cv_base=(g[truth]-g[truth].mean()).abs().mean()
        result.append(dict(target=name,unit=unit,runs=[
            dict(source='Leave-One-Golfer-Out (LOGO)',family=model_name,sensors=sensors,model_name=model_name,
                 features=feats,how_it_works=how,n=len(g),mae=float(error.mean()),median=float(error.median()),
                 rmse=float(np.sqrt((error**2).mean())),baseline=float((g[truth]-mean).abs().mean()),endpoints=ep_logo),
            dict(source='5-Fold Stratified CV',family=model_name,sensors=sensors,model_name=model_name,
                 features=feats,how_it_works=how+' Evaluated with 5-fold CV stratified by golfer so all ball-speed ranges appear in training.',
                 n=len(g),mae=float(cv_err.mean()),median=float(cv_err.median()),
                 rmse=float(np.sqrt((cv_err**2).mean())),baseline=float(cv_base),endpoints=ep_cv),
        ]))
    return result
