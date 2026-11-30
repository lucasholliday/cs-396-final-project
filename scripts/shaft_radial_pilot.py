"""Test narrow shaft contrast along rays from the grip on reviewed native frames."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/pose_identity_v1'
from shaft_contrast import estimate


def run():
    marks = pd.read_csv(ROOT/'experiments/native_swing_shaft_v2/pilot_comparison.csv')
    rows=[]
    for shot, review in marks[marks.method=='first'].groupby('shot'):
        def read(folder):
            return json.loads((ROOT/f'data/processed/{folder}/{shot}.json').read_text())
        trace,pose = read('native_swing_shaft'),read('pose')
        source=pd.read_csv(ROOT/'data/manifests/shot_manifest.csv').set_index('shot_id').at[shot,'video_candidate']
        cmd=['ffmpeg','-v','error','-ss',str(trace['start']),'-i',str(ROOT/source),'-t','3.5','-an',
             '-vf','scale=540:960','-vsync','0','-f','rawvideo','-pix_fmt','gray','-']
        images=np.frombuffer(subprocess.check_output(cmd),np.uint8).reshape(-1,960,540)
        assert len(images)==len(trace['times'])
        hands=np.asarray(pose['landmarks'])[:,[15,16],:2].mean(axis=1)*[540,960]
        time=np.arange(len(hands))/pose['fps']
        for mark in review.itertuples():
            t=trace['times'][mark.source_frame]
            grip=np.array([np.interp(t,time,col) for col in hands.T])
            angle,score,ratio=estimate(images[mark.source_frame],grip)
            rows.append(dict(shot=shot,source_frame=mark.source_frame,method='radial contrast',
                             score=score,ratio=ratio,dir_deg=mark.dir_deg,estimate=angle,error=abs((angle-mark.dir_deg+180)%360-180)))
    data=pd.DataFrame(rows)
    data.to_csv(OUT/'radial_scores.csv',index=False)
    print(data.groupby('shot').error.agg(['median',lambda e:(e<=10).sum()]))


def validation():
    marks = pd.read_csv(OUT/'shaft_review.csv')
    rows=[]
    for shot,group in marks.groupby('shot'):
        pose=json.loads((ROOT/f'data/processed/pose/{shot}.json').read_text())
        motion=json.loads((ROOT/f'data/processed/range_club_motion/{shot}.json').read_text())
        cap=cv2.VideoCapture(str(ROOT/f'outputs/pose/{shot}_input.mp4'))
        for m in group.itertuples():
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(m.frame))
            ok,img=cap.read()
            assert ok
            h,w=img.shape[:2]
            grip=np.array(pose['landmarks'][m.frame])[[15,16],:2].mean(axis=0)*[w,h]
            angle,score,ratio=estimate(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),grip)
            truth=np.degrees(np.arctan2(m.shaft_y-m.grip_y,m.shaft_x-m.grip_x))
            dx,dy,_=motion['direction'][m.frame*4]
            display=np.degrees(np.arctan2(-dy,dx))
            rows.append(dict(shot=shot,frame=m.frame,dir_deg=truth,radial=angle,display=display,
                             score=score,ratio=ratio,accepted=score>=8 and ratio>=1.4))
        cap.release()
    result=pd.DataFrame(rows)
    result['gated']=np.where(result.accepted,result.radial,result.display)
    for name in ['radial','display','gated']:
        result[name+'_error']=abs((result[name]-result.dir_deg+180)%360-180)
    result.to_csv(OUT/'shaft_validation.csv',index=False)
    print(result[['radial_error','display_error','gated_error']].agg(['median',lambda x:sum(x<=10)]))
    print('accepted',result.accepted.sum(),'of',len(result))


if __name__=='__main__':
    run()
    validation()
