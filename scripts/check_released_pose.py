"""Check facing and ankle assignments on the ordinary follow-through review frames."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from avatar_motion import complete

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/pose_identity_v1'
targeted={'andrew_1_08','lucas_1_12','lucas_1_09','andrew_1_01','sid_1_10','lucas_1_03'}
rows=[]
for file,cohort in [('ankle_review.csv','comparison'),('ankle_confirmation.csv','confirmation')]:
    for shot,marks in pd.read_csv(OUT/file).groupby('shot'):
        pose=json.loads((ROOT/f'data/processed/pose/{shot}.json').read_text())
        old=complete(pose,facing=False)
        new=complete(pose)
        assert old['bone_lengths']==new['bone_lengths']
        for name,rig in [('prior',old),('released',new)]:
            body=np.array(rig['frames'])
            for m in marks.itertuples():
                follow=getattr(m,'follow',m.frame!=marks.frame.iloc[0])
                delta=(body[m.frame,27]-body[m.frame,28])[:2]
                axis=body[m.frame,24]-body[m.frame,23]
                rows.append(dict(shot=shot,frame=m.frame,follow=int(follow),cohort=cohort,targeted=shot in targeted,
                                 method=name,ankles=int(delta@[m.left_x-m.right_x,m.left_y-m.right_y]>0),
                                 back_facing=int(axis[0]>0)))
df=pd.DataFrame(rows)
df.to_csv(OUT/'released_body_checks.csv',index=False)
print(df[df.follow==1].groupby(['cohort','method']).ankles.agg(['sum','count']))
print(df[(df.follow==1)&~df.targeted].groupby('method').back_facing.agg(['sum','count']))
