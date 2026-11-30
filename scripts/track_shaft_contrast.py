"""Extract native-time shaft directions for the range's fixed-camera recordings."""
import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from shaft_contrast import estimate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/processed/shaft_contrast'


def track(item):
    shot, source = item
    cv2.setNumThreads(1)
    pose = json.loads((ROOT/f'data/processed/pose/{shot}.json').read_text())
    trace = json.loads((ROOT/f'data/processed/native_swing_shaft/{shot}.json').read_text())
    times = np.array(trace['times'])
    hands = np.asarray(pose['landmarks'])[:, [15,16]]
    body_times = np.arange(len(hands))/pose['fps']
    center = hands[:,:,:2].mean(axis=1)*[540,960]
    # Limit rays to frames with a detected grip. Optical blur can still hide the shaft.
    valid = np.isfinite(center).all(axis=1) & (hands[:,:,3].mean(axis=1)>.25)
    good = np.interp(times,body_times,valid.astype(float)) > .99
    if valid.any():
        grips = np.column_stack([np.interp(times,body_times[valid],axis[valid]) for axis in center.T])
    cmd = ['ffmpeg','-v','error','-threads','2','-ss',str(trace['start']),'-i',str(ROOT/source),
           '-t','3.5','-an','-filter_threads','1','-vf','scale=540:960','-vsync','0',
           '-f','rawvideo','-pix_fmt','gray','-']
    degrees = np.full(len(times),np.nan)
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as process:
        for i,t in enumerate(times):
            pixels = process.stdout.read(540*960)
            if len(pixels)!=540*960:
                raise ValueError(f'{shot} missing native frame {i}')
            if good[i]:
                angle, score, ratio = estimate(np.frombuffer(pixels,np.uint8).reshape(960,540),grips[i])
                if score>=8 and ratio>=1.4:
                    degrees[i]=angle
        if process.stdout.read(1) or process.wait():
            raise ValueError(f'{shot} frame count or decoding mismatch')
    samples=[]
    for i in np.flatnonzero(np.isfinite(degrees)):
        lo,hi=np.searchsorted(times,[times[i]-.025,times[i]+.025])
        delta=np.abs((degrees[lo:hi]-degrees[i]+180)%360-180)
        if np.count_nonzero(delta<15)>=3:
            samples.append([float(times[i]),int(round(degrees[i]))])
    path=OUT/f'{shot}.json'
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(frames=len(times),samples=samples,pose_signature=pose['signature'])))
    temp.replace(path)
    return shot,len(samples),len(times)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('shots',nargs='*')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    manifest=pd.read_csv(ROOT/'data/manifests/shot_manifest.csv')
    if args.shots:
        manifest=manifest[manifest.shot_id.isin(args.shots)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(track,zip(manifest.shot_id,manifest.video_candidate)):
            print(*result,flush=True)
