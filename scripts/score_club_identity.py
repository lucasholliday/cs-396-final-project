"""Compare signed image-plane grip-to-head directions at native presentation times."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from studio_shaft import assisted_heads, shaft

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/pose_identity_v1'
existing = pd.read_csv(ROOT / 'experiments/native_swing_shaft_v2/pilot_comparison.csv')
rows = []
for shot, marks in existing[existing.method == 'first'].groupby('shot'):
    def read(folder):
        return json.loads((ROOT / 'data/processed' / folder / f'{shot}.json').read_text())
    times = np.array(read('native_swing_shaft')['times'])[marks.source_frame]
    pf = read('poseformer_v2')
    motion = read('range_club_motion')
    skeleton = np.array(pf['skeleton_3d'])
    arm = skeleton[:, [13,16]].mean(axis=1) - skeleton[:, [12,15]].mean(axis=1)
    observations = [('forearm', arm[:, :2], pf['fps']),
                    ('range display', np.array(motion['direction'])[:, :2]*[1,-1], motion['fps'])]
    for method, directions, fps in observations:
        time = np.arange(len(directions)) / fps
        x, y = (np.interp(times,time,directions[:,axis]) for axis in (0,1))
        estimate = np.degrees(np.arctan2(y,x))
        rows.append(marks.assign(method=method, estimate=estimate, error=abs((estimate-marks.dir_deg+180)%360-180)))
    pose = read('pose')
    rig = shaft(shot, pose, skeleton)
    direction = np.asarray(rig['clubhead_3d']) - skeleton[:,[13,16]].mean(axis=1)
    sample = np.arange(len(direction)) / pf['fps']
    x,y = [np.interp(times,sample,col) for col in direction[:,:2].T]
    predicted = np.degrees(np.arctan2(y,x))
    rows.append(marks.assign(method='studio reconstruction', estimate=predicted, error=abs((predicted-marks.dir_deg+180)%360-180)))
    grip = np.array(pose['landmarks'])[:,[15,16],:2].mean(axis=1) * [540,960]
    grips = np.column_stack([np.interp(times,sample,col) for col in grip.T])
    images = assisted_heads(shot,times,grips)
    estimates = []
    for obs in images:
        delta = np.subtract(obs['head'],obs['grip']) if obs else [np.nan,np.nan]
        estimates.append(np.degrees(np.arctan2(*delta[::-1])))
    estimate = np.array(estimates)
    rows.append(marks.assign(method='assisted image', estimate=estimate, error=abs((estimate-marks.dir_deg+180)%360-180)))
    # Compare high-resolution image detection alone and supplemented by the display prior.
    hi = existing[(existing.shot==shot)&(existing.method=='higher resolution')].set_index('source_frame')
    current = next(row for row in reversed(rows) if row.method.iloc[0]=='range display').copy()
    current['estimate'] = current.source_frame.map(hi.estimate).fillna(current.estimate)
    current['method'] = 'high resolution with display fallback'
    current['error'] = abs((current.estimate-current.dir_deg+180)%360-180)
    rows.append(current)
samples = pd.read_csv(OUT/'rendered_club.csv')
video = samples[samples.source_frame.str.startswith('pose_')].copy()
video['frame'] = video.source_frame.str.slice(5).astype(int)
marks = pd.concat([pd.read_csv(OUT/'shaft_review.csv').assign(cohort='development'),
                   pd.read_csv(OUT/'shaft_confirmation.csv').assign(cohort='confirmation')])
validation = video.merge(marks,on=['shot','frame'])
truth = np.degrees(np.arctan2(validation.shaft_y-validation.grip_y,validation.shaft_x-validation.grip_x))
validation['error'] = abs((validation.estimate-truth+180)%360-180)
validation.to_csv(OUT/'shaft_render_validation.csv',index=False)
rendered = samples[~samples.source_frame.str.startswith('pose_')].copy()
rendered['source_frame'] = rendered.source_frame.astype(int)
rendered = rendered.merge(existing[existing.method=='first'][['shot','source_frame','dir_deg']],on=['shot','source_frame'])
rendered['error'] = abs((rendered.estimate-rendered.dir_deg+180)%360-180)
data = pd.concat([existing,*rows,rendered,pd.read_csv(OUT/'radial_scores.csv')],ignore_index=True)
data.to_csv(OUT/'club_scores.csv',index=False)
print(data.groupby(['method','shot']).error.agg(['size','count',lambda s:(s<=10).sum(),'median']))
