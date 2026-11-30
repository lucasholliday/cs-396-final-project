"""Score anatomical ankle assignment on reviewed images, independent of joint scale."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from stance_identity import stance_swaps
from avatar_motion import complete

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/pose_identity_v1'
rows = []
for shot, marks in pd.read_csv(OUT / 'ankle_review.csv').groupby('shot'):
    def read(folder):
        return json.loads((ROOT / 'data/processed' / folder / f'{shot}.json').read_text())
    full = np.asarray(read('pose')['landmarks'])
    heavy = np.load(OUT / f'{shot}.npz')['landmarks']
    lifted = np.asarray(read('poseformer_v2')['skeleton_3d'])
    world = np.array(read('pose')['estimated_world_landmarks'])
    avatar = np.array(complete(read('pose'), image_guidance=False,facing=False)['frames'])
    guided = np.array(complete(read('pose'),image_guidance=True,facing=False)['frames'])
    corrected = full[:, [27, 28], :2].copy()
    swaps = stance_swaps(full, read('pose')['fps'])
    corrected[swaps] = corrected[swaps, ::-1]
    apple = np.full((len(full), 2, 2), np.nan)
    observed = pd.read_csv(OUT / 'apple_ankles.csv')
    for rec in observed[observed.shot == shot].itertuples():
        apple[rec.frame] = [[rec.left_x,rec.left_y],[rec.right_x,rec.right_y]]
    for row in marks.itertuples():
        truth = np.array([[row.left_x, row.left_y], [row.right_x, row.right_y]])
        for method, ankles in [('Full', full[:, [27, 28], :2] * [216, 384]),
                               ('Apple Vision', apple),
                               ('World', world[:, [27,28], :2]),
                               ('Guided avatar', guided[:, [27,28], :2]),
                               ('Avatar', avatar[:, [27,28], :2]),
                               ('Stance', corrected * [216, 384]),
                               ('Heavy', heavy[:, [27, 28], :2] * [216, 384]),
                               ('PoseFormer', lifted[:, [6, 3], :2])]:
            points = ankles[row.frame]
            axis = points[0] - points[1]
            expected = truth[0] - truth[1]
            dot = axis @ expected
            error = np.linalg.norm(points - truth, axis=1).mean() if method in ('Full','Heavy','Stance','Apple Vision') else np.nan
            rows.append(dict(shot=shot, frame=row.frame, finish=row.frame!=marks.frame.iloc[0],
                             method=method, identified=float(dot>0) if np.isfinite(dot) else np.nan,
                             ankle_error_px=error))
results = pd.DataFrame(rows)
results.to_csv(OUT / 'pose_scores.csv', index=False)
print(results.groupby(['method','finish']).agg({'identified':['sum','count'],'ankle_error_px':'mean'}))
