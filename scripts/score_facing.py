"""Compare facing stabilization against video and count large one-frame hip turns."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from avatar_motion import complete

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/pose_identity_v1'
review={'andrew_1_08':[69,72,75],'lucas_1_12':[78,81,85],'lucas_1_09':[75,77,80],
        'andrew_1_01':[79,83,86],'sid_1_10':[85,88,91],'lucas_1_03':[77,80,84]}
rows=[]
for path in sorted((ROOT/'data/processed/pose').glob('*.json')):
    pose=json.loads(path.read_text())
    pf=np.array(json.loads((ROOT/'data/processed/poseformer_v2'/path.name).read_text())['skeleton_3d'])
    for method,use,lift in [('original',False,None),('sequence','sequence',None),('temporal',True,None),('lift assisted',True,pf)]:
        result=complete(pose,facing=use,lifted=lift)
        body=np.array(result['frames'])
        v=(body[:,24]-body[:,23])[:,[0,2]]
        length=np.linalg.norm(v,axis=1)
        u=v/np.maximum(1e-9,length[:,None])
        degrees=np.degrees(np.arccos(np.clip((u[1:]*u[:-1]).sum(axis=1),-1,1)))
        valid=(length[1:]>.05)&(length[:-1]>.05)
        times=review.get(path.stem,[])
        rows.append(dict(shot=path.stem,method=method,flagged=len(result['facing_repaired_frames']),
                         turns60=int(((degrees>=60)&valid).sum()),max_turn=degrees[valid].max(),
                         facing_correct=int((v[times,0]>0).sum()),reviewed=len(times)))
table=pd.DataFrame(rows)
table.to_csv(OUT/'facing_scores.csv',index=False)
print(table.groupby('method').agg({'flagged':'sum','turns60':'sum','max_turn':'max','facing_correct':'sum','reviewed':'sum'}))
