"""Evaluate a second image detector on complete clips and write label-free review frames."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/pose_identity_v1'

def run(weights, confirmation_only=False):
    import mediapipe as mp
    intervals = pd.read_csv(ROOT/'annotations/impact_intervals.csv').set_index('shot_id')
    OUT.mkdir(parents=True, exist_ok=True)
    confirmation = pd.read_csv(OUT/'ankle_confirmation.csv').shot.unique()
    shots = list(confirmation) if confirmation_only else list(confirmation) + list(intervals.index)
    for sid in shots:
        p=json.loads((ROOT/f'data/processed/pose/{sid}.json').read_text())
        if sid in confirmation:
            indices=np.array([25,55,75,92])
        else:
            t=intervals.loc[sid,'midpoint_s']-p['clip_start_playback_s']
            indices=np.clip(np.rint((t+np.array([-.5,.20,.55,.90]))*p['fps']).astype(int),0,len(p['landmarks'])-1)
        cap=cv2.VideoCapture(str(ROOT/f'outputs/pose/{sid}_input.mp4'))
        options=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(weights)),running_mode=mp.tasks.vision.RunningMode.VIDEO)
        frames=[]; world=[]; reviews=[]
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as model:
            while True:
                ok,img=cap.read()
                if not ok:break
                i=len(frames)
                if i in indices:
                    tile=cv2.resize(img,(216,384))
                    cv2.putText(tile,str(i),(4,18),0,.58,(255,255,255),2)
                    reviews.append(tile)
                result=model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)),round(1000*i/p['fps']))
                world.append([[q.x,q.y,q.z] for q in result.pose_world_landmarks[0]] if result.pose_world_landmarks else np.full((33,3),np.nan))
                frames.append([[q.x,q.y,q.z,q.visibility] for q in result.pose_landmarks[0]] if result.pose_landmarks else np.full((33,4),np.nan))
        cap.release()
        np.savez_compressed(OUT/f'{sid}.npz',landmarks=frames,world=world,review=indices)
        cv2.imwrite(str(OUT/f'{sid}.jpg'),np.hstack(reviews))
        print(sid,len(frames),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',type=Path)
    parser.add_argument('--confirmation-only',action='store_true')
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'outputs/cache/matplotlib'))
    args=parser.parse_args()
    run(args.model,args.confirmation_only)
