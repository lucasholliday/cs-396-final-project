"""Compare the selected rig and its alternatives on six additional clips."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from avatar_motion import complete

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/pose_identity_v1'
rows=[]
for shot,marks in pd.read_csv(OUT/'ankle_confirmation.csv').groupby('shot'):
    pose=json.loads((ROOT/f'data/processed/pose/{shot}.json').read_text())
    old=complete(pose,image_guidance=False,facing=False)
    new=complete(pose,image_guidance=True,facing=False)
    assert old['bone_lengths']==new['bone_lengths']
    lifted=json.loads((ROOT/f'data/processed/poseformer_v2/{shot}.json').read_text())
    for method,frames,pair in [('Previous',old['frames'],[27,28]),('Guided',new['frames'],[27,28]),
                               ('PoseFormer',lifted['skeleton_3d'],[6,3])]:
        for m in marks.itertuples():
            delta=np.array(frames[m.frame])[pair[0],:2]-np.array(frames[m.frame])[pair[1],:2]
            truth=np.array([m.left_x-m.right_x,m.left_y-m.right_y])
            rows.append(dict(shot=shot,frame=m.frame,follow=m.follow,method=method,identified=int(delta@truth>0)))
data=pd.DataFrame(rows)
data.to_csv(OUT/'pose_confirmation.csv',index=False)
print(data.groupby(['method','follow']).identified.agg(['sum','count']))
