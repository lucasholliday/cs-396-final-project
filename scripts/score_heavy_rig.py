"""Pass Heavy image and world landmarks through the identical avatar reconstruction."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from avatar_motion import complete

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/pose_identity_v1'
rows = []
for file,cohort in [('ankle_review.csv','comparison'),('ankle_confirmation.csv','confirmation')]:
    for shot,marks in pd.read_csv(OUT/file).groupby('shot'):
        pose = json.loads((ROOT/f'data/processed/pose/{shot}.json').read_text())
        heavy = np.load(OUT/f'{shot}.npz')
        for detector,record in [('Full',pose),('Heavy',{**pose,'landmarks':heavy['landmarks'],'estimated_world_landmarks':heavy['world']})]:
            for guidance in [False,True]:
                rig = np.array(complete(record,image_guidance=guidance,facing=False)['frames'])
                for m in marks.itertuples():
                    delta = rig[m.frame,27,:2]-rig[m.frame,28,:2]
                    truth = [m.left_x-m.right_x,m.left_y-m.right_y]
                    follow = getattr(m,'follow',m.frame!=marks.frame.iloc[0])
                    rows.append(dict(shot=shot,frame=m.frame,follow=int(follow),cohort=cohort,
                                     detector=detector,guidance=guidance,identified=int(delta@truth>0)))
df = pd.DataFrame(rows)
df.to_csv(OUT/'detector_rig_scores.csv',index=False)
print(df[df.follow==1].groupby(['cohort','detector','guidance']).identified.agg(['sum','count']))
