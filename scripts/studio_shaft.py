"""Shaft display from time-aligned range motion and available image observations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shaft_contrast import timed_rays

ROOT = Path(__file__).resolve().parents[1]


def assisted_heads(shot, times, grip):
    """Return pixel endpoints in the 540x960 review image; gaps stay missing."""
    result = [None] * len(times)
    display = ROOT / f'data/processed/club_display/{shot}.json'
    if display.exists():
        frames = json.loads(display.read_text())['frames']
        for i, t in enumerate(times):
            j = int(round(t * 30))
            if 0 <= j < len(frames) and frames[j]:
                result[i] = {k: frames[j][k] for k in ('grip','head','status')}
        return result
    track = ROOT / 'experiments/native_swing_shaft_v2' / f'{shot.split("_")[0]}_assisted_gated.csv'
    # This pilot's seeds and timestamps belong specifically to Lucas shot 02.
    if shot != 'lucas_1_02' or not track.exists():
        return result
    native = json.loads((ROOT / f'data/processed/native_swing_shaft/{shot}.json').read_text())
    points = pd.read_csv(track)
    observed = np.asarray(native['times'])[points.source_frame]
    for i, t in enumerate(times):
        j = np.abs(observed-t).argmin()
        if abs(observed[j]-t) <= .005 and np.isfinite(grip[i]).all():
            result[i] = dict(grip=grip[i].tolist(), head=points.iloc[j][['x','y']].tolist(),
                             status='seeded optical flow')
    return result


def shaft(shot, pose, joints):
    times = np.arange(len(joints)) / pose['fps']
    grip = joints[:, [13,16]].mean(axis=1)
    motion_path = ROOT / f'data/processed/range_club_motion/{shot}.json'
    direction = grip - joints[:, [12,15]].mean(axis=1)
    source = 'forearm estimate'
    if motion_path.exists():
        motion = json.loads(motion_path.read_text())
        values = np.array(motion['direction']) * [1,-1,-1]
        time = np.arange(len(values)) / motion['fps']
        direction = np.column_stack([np.interp(times,time,col) for col in values.T])
        source = 'range reconstruction'
    grip_px = np.asarray(pose['landmarks'])[:,[15,16],:2].mean(axis=1) * [540,960]
    images = assisted_heads(shot, times, grip_px)
    sources = [source] * len(times)
    ray_path = ROOT / f'data/processed/shaft_contrast/{shot}.json'
    rays = timed_rays(json.loads(ray_path.read_text()),times) if ray_path.exists() else np.full(len(times),np.nan)
    for i, angle in enumerate(rays):
        if np.isfinite(angle):
            radians = np.deg2rad(angle)
            direction[i,:2] = np.array([np.cos(radians),np.sin(radians)]) * np.linalg.norm(direction[i,:2])
            sources[i] = 'shaft contrast'
    for i, obs in enumerate(images):
        if obs:
            xy = np.subtract(obs['head'],obs['grip'])
            norm = np.linalg.norm(xy)
            if norm > 15:
                direction[i,:2] = xy / norm * np.linalg.norm(direction[i,:2])
                sources[i] = obs['status']
    direction /= np.maximum(1e-9,np.linalg.norm(direction,axis=1,keepdims=True))
    return dict(clubhead_3d=(grip + .946 * direction).round(4).tolist(),
                shaft_sources=sources, shaft_image=images,
                shaft_ray_deg=[float(a) if np.isfinite(a) else None for a in rays])
