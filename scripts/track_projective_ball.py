"""Seeded, image-only consensus and guided continuation on source-timed review frames."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from ball_recovery_evidence import exits_field, isolated, late_confirmation, streak_components
from early_ray_recovery import consensus
from launch_geometry_features import fit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/processed/projective_ball'
MEDIA = ROOT / 'outputs/full_ball_review'


def blobs(diff, threshold, aspect=3.5):
    """Round or moderately motion-blurred compact components in review pixels."""
    count, _, stats, centers = cv2.connectedComponentsWithStats((diff > threshold).astype('uint8'))
    for (_, _, w, h, area), (x, y) in zip(stats[1:count], centers[1:]):
        if 3 <= area <= 320 and max(w,h) <= aspect*min(w,h) and area/(w*h) >= .38:
            yield float(x), float(y), int(area), int(w), int(h)


def find_seed(grays, times, scale):
    # Local background contrast tolerates a dim ball. Require a persistent change at its address.
    h,w = grays[0].shape
    x0,x1,y0,y1 = int(.36*w),int(.91*w),int(.68*h),int(.94*h)
    patches=np.array([im[y0:y1,x0:x1] for im in grays])
    options=[]
    for i in range(8,len(times)-8,6):
        before=np.median(patches[i-8:i:2],axis=0).astype('uint8')
        after=np.median(patches[i:i+8:2],axis=0).astype('uint8')
        loss=cv2.subtract(before,after)
        contrast=cv2.subtract(before,cv2.medianBlur(before,21))
        for x,y,area,bw,bh in blobs(np.minimum(loss,contrast),15):
            if area<9 or max(bw,bh)>2*min(bw,bh):continue
            xx,yy=round(x),round(y)
            if min(xx,yy)<2:continue
            values=patches[:,yy-2:yy+3,xx-2:xx+3].mean(axis=(1,2))
            b=np.median(values[i-8:i]);e=np.median(values[i:i+8])
            if b-e<22:continue
            window=(times>=times[i]-.18)&(times<times[i]-.04)
            later=(times>times[i]+.04)&(times<times[i]+.18)
            if not window.any() or not later.any():continue
            midpoint=(b+e)/2
            if (values[window]>midpoint).mean()<.95 or (values[later]<midpoint).mean()<.95:continue
            j=i-6+int(np.argmax(values[i-6:i+8]<midpoint))
            options.append((b-e,dict(x=(xx+x0)*scale,y=(yy+y0)*scale,playback_s=times[j])))
    return [s for _,s in sorted(options,key=lambda item:-item[0])[:6]]


def extract(images,times,seed,scale,prior,mode="standard"):
    t0=seed['playback_s']
    pre=np.flatnonzero((times<t0-.015)&(times>t0-.12))
    if len(pre)<3: return [],{}
    bg=np.median([images[i] for i in pre[::max(1,len(pre)//6)]],axis=0).astype('uint8')
    frames=[]
    extended=mode!="standard"
    for i in np.flatnonzero((times>t0+.0001)&(times<=t0+(.15 if extended else .08))):
        # Symmetric horizontal search, widening with time from the stationary ball.
        reach=30000*(times[i]-t0)/scale+10
        x,y=seed['x']/scale,seed['y']/scale
        l,r=max(0,int(x-reach)),min(bg.shape[1],int(x+reach+1))
        top,bottom=max(0,int(y-reach)),min(bg.shape[0],int(y+1))
        diff=cv2.subtract(images[i][top:bottom,l:r],bg[top:bottom,l:r])
        if mode=="exit":
            components=list(streak_components(cv2.subtract(images[i],bg),np.array([x,y]),scale))
            frames.append(dict(frame=int(i),playback_s=times[i],candidates=components))
            continue
        current=images[i][top:bottom,l:r]
        if mode=="isolated":
            prev=images[i-1][top:bottom,l:r]
            nxt=images[min(i+1,len(times)-1)][top:bottom,l:r]
            diff=np.maximum(np.minimum(cv2.subtract(current,prev),cv2.subtract(current,nxt)),
                            np.minimum(cv2.subtract(prev,current),cv2.subtract(nxt,current)))
        cs=[]
        for cx,cy,a,w,h in blobs(diff,14,aspect=9):
            dx,dy=l+cx-x,top+cy-y
            # Motion blur is admissible only along the seed-to-component bearing.
            if max(w,h)>3*min(w,h) and ((w>h)!=(abs(dx)>abs(dy))):continue
            if mode=="isolated" and times[i]-t0>.045 and not isolated(current,cx,cy,.75*max(w,h)+2):continue
            cs.append(dict(x=(l+cx)*scale,y=(top+cy)*scale,area=a*scale**2,
                           width=w,height=h,polarity=1,aligned_blur=True))
        frames.append(dict(frame=int(i),playback_s=times[i],candidates=cs))
    geo,ray=consensus(frames,seed,extended=extended)
    proposals=[]
    if geo:proposals.append(ray)
    # Native-resolution component links retain faint, fast motion lost to review encoding.
    # They are hypotheses only. Strip up to two contaminated onset samples, refit, and verify.
    for trim in range(3):
        prefix=[p for p in prior[trim:] if 0<p['playback_s']-t0<=.08]
        if len(prefix)>=5:
            proposals.append([{**p,'frame':int(np.argmin(abs(times-p['playback_s'])))} for p in prefix])
    solutions=[]
    for ray in proposals:
        geo=fit(ray,seed)
        if not geo:continue
        def position(t):
            u=t-t0+geo['proj_shift']
            z=u/(1+geo['proj_depth_rate']*u)
            return np.array([seed['x']+1080*geo['proj_vx']*z,seed['y']-1920*geo['proj_vy']*z])
        clean=[p for p in ray if np.linalg.norm(position(p['playback_s'])-[p['x'],p['y']])<=14]
        if not clean or clean[0]['playback_s']-t0>.025 or len(clean)<max(5,.75*len(ray)):continue
        geo=fit(clean,seed)
        if not geo:continue
        xy=np.array([[p['x'],p['y']] for p in clean])
        direction=xy[-1]-xy[0]
        length=np.linalg.norm(direction)
        steps=np.diff(xy,axis=0)
        if length<80 or np.any(steps@direction/length < -2):continue
        # At this down-the-line camera a ray skimming the mat needs separate evidence;
        # the shaft and trouser edges can mimic such an image track.
        if -direction[1]<.24*length:continue
        if mode=="exit" and not exits_field(clean,times,images,scale):continue
        result=clean if mode=="exit" else continue_ray(images,times,clean.copy(),seed,scale,bg,geo,direction)
        # Prefer a free-flight trajectory that persists beyond the club motion at impact.
        if mode=="isolated" and not late_confirmation(result,seed,images,scale):continue
        span=result[-1]['playback_s']-t0
        score=min(.25,span)*100+len(clean)/2-geo['proj_fit_rmse']*1920/3
        solutions.append((score,result))
    if not solutions:return [],{}
    solutions.sort(key=lambda item:-item[0])
    score,track=solutions[0]
    for other,alt in solutions[1:]:
        # If two similarly supported departures diverge, their smoothness cannot establish identity.
        if score-other>5:break
        end=min(track[-1]['playback_s'],alt[-1]['playback_s'])
        def at(path):
            ts=[p['playback_s'] for p in path]
            return np.array([np.interp(end,ts,[p[k] for p in path]) for k in ('x','y')])
        if np.linalg.norm(at(track)-at(alt))>32:return [],{}
    geo=fit(track,seed)
    if geo.get('proj_fit_rmse',1)*1920>6:return [],{}
    return track,geo


def continue_ray(images,times,clean,seed,scale,bg,geo,direction):
    t0=seed['playback_s']
    # Correct the projected continuation with observed local velocity as perspective/curvature evolve.
    for i in range(clean[-1]['frame']+1,len(times)):
        t=times[i]
        last=clean[-1]
        dt=t-last['playback_s']
        if dt>.025 or t-t0>.55: break
        prev=clean[-min(4,len(clean))]
        vel=(np.array([last['x']-prev['x'],last['y']-prev['y']])/(last['playback_s']-prev['playback_s']))
        rate=geo['proj_depth_rate']
        slowing=(1+rate*max(0,prev['playback_s']-t0))/(1+rate*max(0,t-t0))
        pred=(np.array([last['x'],last['y']])+vel*dt*slowing)/scale
        radius=max(5.,14/(1+geo['proj_depth_rate']*(t-t0)))+min(6.,.12*np.linalg.norm(vel)*dt/scale)
        l,top=np.maximum(0,np.floor(pred-radius)).astype(int)
        r,bottom=np.minimum([bg.shape[1],bg.shape[0]],np.ceil(pred+radius+1)).astype(int)
        if r<=l or bottom<=top:break
        patch=images[i][top:bottom,l:r];base=bg[top:bottom,l:r]
        opts=[]
        for delta in (cv2.subtract(patch,base),cv2.subtract(base,patch)):
            for cx,cy,a,w,h in blobs(delta,12):
                pt=np.array([l+cx,top+cy]);err=np.linalg.norm(pt-pred)
                step=pt*scale-[last['x'],last['y']]
                if err<=radius*.8 and np.dot(step,direction)>0 and np.linalg.norm(step)>max(.8,dt*180):
                    opts.append((err,pt))
        if opts:
            _,pt=min(opts,key=lambda v:v[0])
            clean.append(dict(frame=i,playback_s=t,x=pt[0]*scale,y=pt[1]*scale))
    return clean


def native_measurements(track,seed,frames):
    """Refine accepted detections using source-resolution centroids at the same instant."""
    times=np.array([f['playback_s'] for f in frames])
    refined=[]
    for point in track:
        if point['playback_s']-seed['playback_s']>.15:break
        frame=frames[np.argmin(abs(times-point['playback_s']))]
        if abs(frame['playback_s']-point['playback_s'])>.002:continue
        near=[c for c in frame['candidates'] if c['polarity']==1 and
              np.hypot(c['x']-point['x'],c['y']-point['y'])<8]
        if near:
            c=min(near,key=lambda c:np.hypot(c['x']-point['x'],c['y']-point['y']))
            refined.append({**point,**c,'playback_s':frame['playback_s']})
    geo=fit(refined,seed)
    if geo and geo['proj_fit_rmse']*1920<=6:return refined,geo
    used=[p for p in track if 0<p['playback_s']-seed['playback_s']<=.15]
    return used,fit(used,seed)


def process(path):
    cv2.setNumThreads(1)
    key=path.stem
    times=np.array(json.loads(path.read_text())['source_pts'])
    saved=json.loads((ROOT/f'data/processed/ball_v7/{key}.json').read_text())
    cap=cv2.VideoCapture(str(path.with_suffix('.mp4')))
    images=[]
    while True:
        ok,frame=cap.read()
        if not ok:break
        images.append(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(times)!=len(images):raise ValueError(f'{key}: frame clock mismatch')
    scale=1080/images[0].shape[1]
    seeds=[s for s in saved['seeds'] if s['score']>=25 and s['persistence']>=.85][:2]
    source=ROOT/f"data/processed/ball_launch_tracks/{key}.json"
    old=json.loads(source.read_text()) if source.exists() else {}
    rays=[]
    seeds=seeds or find_seed(images,times,scale)
    for mode in ("standard","isolated","exit"):
        for seed in seeds:
            prior=old.get("observations",[]) if mode=="standard" and old.get("seed")==seed else []
            track,geo=extract(images,times,seed,scale,prior,mode)
            if geo:rays.append((track,geo,seed))
        if rays:break
    rays.sort(key=lambda v:-len(v[0]))
    # Two spatially distinct stationary balls supporting comparable departures are ambiguous.
    if len(rays)>1 and len(rays[1][0])>=.8*len(rays[0][0]) and abs(rays[1][2]['x']-rays[0][2]['x'])>24:rays=[]
    track,geo,seed=rays[0] if rays else ([],{},None)
    used,geo=native_measurements(track,seed,saved['frames']) if track else ([],{})
    updated={p['frame']:p for p in used}
    track=[updated.get(p['frame'],p) for p in track]
    (OUT/path.name).write_text(json.dumps(dict(seed=seed,observations=track,geometry=geo,model_points=used,evidence_mode=mode if geo else None)))
    return key,len(track)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(process,sorted(MEDIA.glob('*.json'))): print(*result,flush=True)
