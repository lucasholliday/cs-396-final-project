"""Read the recorded launch fit and original IMU samples for the selected shot."""
from functools import lru_cache
import json

import numpy as np
import pandas as pd

from studio.catalog import ROOT


@lru_cache(maxsize=8)
def table(path):
    return pd.read_csv(ROOT/path)


@lru_cache(maxsize=1)
def _carry_space_rows():
    labels=table('data/manifests/trackman_labels.csv').set_index('Shot ID')
    geo=table('experiments/projective_ball_v1/geometry_used.csv').set_index('shot_id')
    joined=labels[['Golfer','Carry flat (yd)']].join(geo[['proj_vy','proj_depth_rate']]).dropna()
    return [dict(id=k,golfer=str(r['Golfer']),carry=round(float(r['Carry flat (yd)']),1),
                 vy=round(float(r['proj_vy']),3),depth=round(float(r['proj_depth_rate']),3))
            for k,r in joined.iterrows()]


@lru_cache(maxsize=76)
def evidence(key):
    source=ROOT/'data/processed/projective_ball'/f'{key}.json'
    track=json.loads(source.read_text()) if source.exists() else {}
    points=track.get('model_points',[])
    features=track.get('geometry',{})
    shot=table('data/manifests/shot_manifest.csv').set_index('shot_id').loc[key]
    samples=[]
    limits=None
    if pd.notna(shot.club_peak_candidate_s):
        imu=table(shot.club_candidate)
        time=imu.t_ns*1e-9-shot.club_peak_candidate_s
        mask=time.between(-3.5,3.5)
        gyro=np.rad2deg(imu.loc[mask,['gx_rad_s','gy_rad_s','gz_rad_s']].abs().max(axis=1))
        accel=imu.loc[mask,['ax_m_s2','ay_m_s2','az_m_s2']].abs().max(axis=1)/9.80665
        meta=json.loads((ROOT/shot.club_candidate).with_name('imu_metadata.json').read_text())
        limits=[meta['gyro_range_dps'],meta['accel_range_g']]
        samples=np.column_stack([time[mask],gyro,accel,imu.loc[mask,'near_gyro_limit'],imu.loc[mask,'near_accel_limit']]).round(5).tolist()
    cache=ROOT/'data/processed/studio_carry_explanations.json'
    explanation=json.loads(cache.read_text()).get(key) if cache.is_file() else None
    timing=ROOT/'outputs/full_ball_review'/f'{key}.json'
    shot_golfer=str(shot['golfer']) if 'golfer' in shot.index and pd.notna(shot['golfer']) else ''
    svr_space=[p for p in _carry_space_rows() if p['golfer']!=shot_golfer]
    return dict(seed=track.get('seed'),points=points,geometry=features,samples=samples,axis_limits=limits,carry_kernel=explanation,
                svr_space=svr_space,full_review=json.loads(timing.read_text()) if timing.is_file() else None)
