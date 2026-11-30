"""Freeze the prior solver on the six confirmation clips with identical avatar geometry."""
import json
from pathlib import Path
import pandas as pd

from smooth_range_club import SAMPLES, grip_offsets, solve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/pose_identity_v1'
path = OUT/'prior_club_motion.json'
priors = json.loads(path.read_text())
for shot in pd.read_csv(OUT/'shaft_confirmation.csv').shot.unique():
    record = json.loads((SAMPLES/f'before/{shot}.json').read_text())
    direction, used = solve(record,shot,use_contrast=False)
    priors[shot] = dict(fps=record['fps'],direction=direction.round(7).tolist(),
                        hand_offset=grip_offsets(record['frames'],direction).round(7).tolist(),native_cues=used)
path.write_text(json.dumps(priors,separators=(',',':')))
