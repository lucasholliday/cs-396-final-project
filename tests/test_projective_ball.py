"""Product boundary checks for source-timed tracks and strict abstention."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from studio import catalog
from studio.sensing import evidence


class ProjectiveBallTests(unittest.TestCase):
    def test_legacy_live_camera_estimate_is_withheld(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(catalog,'LIVE',Path(tmp)):
            folder=Path(tmp)/'live_cached'
            folder.mkdir()
            (folder/'shot.json').write_text(json.dumps(dict(model_source='Camera ensemble',
                club_available=False,used_primary_model=True,best_prediction=123,prediction=123,
                flight_continuation={'distance':123})))
            row=catalog.row(folder.name)
            self.assertFalse(row['used_primary_model'])
            self.assertIsNone(row['best_prediction'])
            self.assertIsNone(row['prediction'])
            self.assertIsNone(row['flight_continuation'])

    def test_predictions_match_eligible_inputs_and_video_clock(self):
        imu=pd.read_csv(catalog.ROOT/'data/processed/club_fusion_features.csv').set_index('shot_id')
        for key,row in catalog.archive().items():
            d=json.loads((catalog.ROOT/f'data/processed/projective_ball/{key}.json').read_text())
            self.assertEqual(row['used_primary_model'],bool(d['geometry'] and row['club_available'] and imu.at[key,'has_club_imu']))
            times=json.loads((catalog.ROOT/f'outputs/full_ball_review/{key}.json').read_text())['source_pts']
            for p in d['observations']:
                self.assertLess(abs(p['playback_s']-times[p['frame']]),.002)
            if row['used_primary_model']:
                offsets=[p['playback_s']-d['seed']['playback_s'] for p in d['model_points']]
                self.assertTrue(0<min(offsets)<=max(offsets)<=.15)
                self.assertGreaterEqual(np.ptp(offsets),.03)
                self.assertEqual(row['launch_frames_used'],len(offsets))
            else:
                self.assertTrue(all(row[field] is None for _,_,_,field in catalog.TARGETS.values()))

    def test_recovered_model_matches_displayed_evidence(self):
        key='andrew_1_07'
        r=catalog.row(key)
        e=evidence(key)
        model_frames={p['frame'] for p in e['points']}
        self.assertTrue(model_frames.issubset({p['frame'] for p in r['ball_track']}))
        preds=pd.read_csv(catalog.ROOT/'experiments/projective_ball_v1/predictions.csv').set_index('shot_id')
        self.assertAlmostEqual(r['best_prediction'],float(preds.at[key,'best_prediction']),places=4)
        self.assertTrue(np.isfinite(e['geometry']['proj_vy']) and np.isfinite(e['geometry']['proj_depth_rate']))
