"""Count abrupt relative ankle turns across every reviewed post-impact sequence."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from avatar_motion import complete

ROOT = Path(__file__).resolve().parents[1]
intervals = pd.read_csv(ROOT/'annotations/impact_intervals.csv')
rows = []
for row in intervals.itertuples():
    def read(folder):
        return json.loads((ROOT/f'data/processed/{folder}/{row.shot_id}.json').read_text())
    pose = read('pose')
    t0 = int(np.ceil((row.midpoint_s - pose['clip_start_playback_s']) * pose['fps']))
    pf = np.array(read('poseformer_v2')['skeleton_3d'])
    for method, coordinates, pair in [
        ('World', np.array(pose['estimated_world_landmarks']), [27,28]),
        ('Avatar', np.array(complete(pose, image_guidance=False,facing=False)['frames']), [27,28]),
        ('Guided avatar', np.array(complete(pose,image_guidance=True,facing=False)['frames']), [27,28]),
        ('PoseFormer', pf, [6,3])]:
        axis = coordinates[t0:,pair[0]] - coordinates[t0:,pair[1]]
        length = np.linalg.norm(axis,axis=1)
        valid = (length[1:]>.05)&(length[:-1]>.05)
        unit = axis / np.maximum(length[:,None],1e-9)
        angle = np.degrees(np.arccos(np.clip((unit[1:]*unit[:-1]).sum(axis=1),-1,1)))[valid]
        for step,value in zip(np.where(valid)[0],angle):
            rows.append(dict(shot=row.shot_id,frame=t0+step+1,method=method,angle=value))
out = pd.DataFrame(rows)
out.to_csv(ROOT/'experiments/pose_identity_v1/turn_scores.csv',index=False)
print(out.groupby('method').angle.agg(['count','max',lambda a: a.quantile(.95),lambda a: (a>45).sum()]))
