"""Flag image-relative lower body turns for review, without treating every turn as an identity error."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
intervals=pd.read_csv(ROOT/'annotations/impact_intervals.csv').set_index('shot_id')
rows=[]
for path in sorted((ROOT/'data/processed/pose').glob('*.json')):
    pose=json.loads(path.read_text())
    avatar=json.loads((ROOT/'data/processed/avatar_motion'/path.name).read_text())
    first=intervals.at[path.stem,'midpoint_s']-pose['clip_start_playback_s'] if path.stem in intervals.index else None
    for name,j in [('hips',23),('knees',25),('ankles',27)]:
        for source,coords in [('world',pose['estimated_world_landmarks']),('avatar',avatar['frames'])]:
            body=np.array(coords)
            horizontal=(body[:,j]-body[:,j+1])[:,[0,2]]
            radius=np.linalg.norm(horizontal,axis=1)
            angles=np.arctan2(horizontal[:,1],horizontal[:,0])
            turn=np.abs((np.degrees(np.diff(angles))+180)%360-180)
            for i in np.flatnonzero((turn>=60)&(radius[:-1]>.05)&(radius[1:]>.05)):
                rows.append(dict(shot=path.stem,frame=i+1,source=source,pair=name,turn_deg=turn[i],
                                 reviewed_follow=(i+1)/pose['fps']>=first if first is not None else None))
df=pd.DataFrame(rows)
df.to_csv(ROOT/'experiments/pose_identity_v1/reversal_candidates.csv',index=False)
print(df.groupby(['source','pair']).size())
print(df[df.reviewed_follow==True].groupby(['source','pair']).size())
