import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from shaft_contrast import timed_rays
from stance_identity import guide_legs, continuous_facing


class RangeTrackingTests(unittest.TestCase):
    def test_native_direction_is_missing_across_tracking_gaps(self):
        rays = timed_rays({'samples':[[.10,-90],[.15,45]]},np.array([.099,.12,.155,.18]))
        np.testing.assert_allclose(rays,[-90,np.nan,45,np.nan],equal_nan=True)

    def test_unobserved_hips_cannot_set_image_scale(self):
        world = np.ones((12,33,3))
        landmarks = np.full((12,33,4),np.nan)
        np.testing.assert_array_equal(guide_legs(world,landmarks,16/9),world)

    def test_transient_torso_reversal_preserves_limb_endpoints(self):
        pose = np.zeros((26,33,3))
        pose[:,24,0] = .2
        pose[:,12,0] = .35
        for left,right in [(23,24),(11,12)]:
            pose[9:13,[left,right]] = pose[9:13,[right,left]]
        result,mask = continuous_facing(pose,30)
        self.assertTrue((result[:,24,0]>result[:,23,0]).all())
        np.testing.assert_array_equal(np.flatnonzero(mask[:,23]),np.arange(9,13))
        np.testing.assert_array_equal(result[:,25:],pose[:,25:])

    def test_smooth_real_turn_is_preserved(self):
        angles = np.linspace(0,np.pi,30)
        pose = np.zeros((30,33,3))
        pose[:,24,0],pose[:,24,2] = np.cos(angles)*.2,np.sin(angles)*.2
        result,mask = continuous_facing(pose,30)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(result,pose)


if __name__=='__main__':
    unittest.main()
