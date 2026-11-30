"""Find visible shaft segments in the actual 540x960 presentation frames.

These candidates belong to the coaching display only. Save the actual detected
segment, not a pose-generated clubhead. Omit weak and ambiguous candidates.
"""
import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio.catalog import ROOT, archive
from studio.coach import packet

DEST=ROOT/'data/processed/ai_coach/club'
lsd=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)

def candidates(gray,bg,lm,setup):
    hands=lm[[15,16]]
    visible=hands[hands[:,3]>.48,:2]
    if not len(visible):return []
    grip=np.mean(visible,axis=0)*[540,960]
    segments=lsd.detect(gray)[0]
    if segments is None:return []
    result=[]
    for a in segments.reshape(-1,4):
        v=a.reshape(2,2)
        if np.linalg.norm(v[1]-grip)<np.linalg.norm(v[0]-grip):v=v[::-1]
        near,far=v; delta=far-near
        length=np.linalg.norm(delta)
        if length<42 or np.linalg.norm(near-grip)>68:continue
        u=delta/length;norm=np.array([-u[1],u[0]])
        gap=np.dot(near-grip,u)
        if abs(np.dot(near-grip,norm))>18 or gap < -18:continue
        if setup and (u[0]<.25 or u[1]<.52 or u[1]>.95):continue
        xx=np.linspace(near,far,24)[2:-1]
        def pix(im,pts):
            xy=np.rint(pts).astype(int)
            return im[xy[:,1].clip(0,959),xy[:,0].clip(0,539)].astype(float)
        flank=(pix(gray,xx+norm*4)+pix(gray,xx-norm*4))/2
        # A thin shaft has a narrow contrasting ridge along most of its length.
        ridge=np.max([abs(pix(gray,xx+norm*d)-flank) for d in (-1,0,1)],axis=0)
        narrow=np.mean(abs(pix(gray,xx+norm*4)-pix(gray,xx-norm*4))<ridge*1.6+4)
        moved=np.mean(np.max([abs(pix(gray,xx+norm*d)-pix(bg,xx+norm*d)) for d in (-1,0,1)],axis=0)>9)
        if narrow<.63 or np.median(ridge)<7 or (not setup and moved<.60):continue
        score=min(length,190)*narrow/(1+max(0,gap)/150)/(1+abs(np.dot(near-grip,norm))/22)
        if score<36:continue
        result.append((score,np.rint(v).astype(int).tolist(),u))
    result.sort(key=lambda x:-x[0])
    if len(result)>1 and any(s>result[0][0]*.8 and np.dot(result[0][2],u)<.94 for s,_,u in result[1:]):return []
    return result

def build(key,r):
    video=ROOT/'outputs/pose'/f'{key}_input.mp4'
    cap=cv2.VideoCapture(str(video));frames=[]
    while True:
        ok,im=cap.read()
        if not ok:break
        frames.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(frames)!=len(r['landmarks']):raise ValueError(key)
    bg=np.median(frames[:3],axis=0).astype('uint8')
    result={}
    for i,gray in enumerate(frames):
        anchor=((r.get('club_display') or {}).get('frames') or [None]*len(frames))[i]
        if anchor and anchor['status']=='approximate_visual_anchor':
            result[i]=dict(line=[anchor['grip'],anchor['head']],source='visual anchor')
            continue
        found=candidates(gray,bg,np.asarray(r['landmarks'][i],float),i==0)
        if found:result[i]=dict(line=found[0][1],source='image segment')
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/f'{key}.json').write_text(json.dumps(dict(source_sha256=r['sha256'],segments=result)))
    return result

if __name__=='__main__':
    cv2.setNumThreads(1)
    for k,r in archive().items():build(k,r)
