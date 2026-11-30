"""Live swing review. All derived files belong to an isolated upload directory."""
import json
import re
import subprocess
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from .catalog import ROOT

def gray(video,start,duration,filters,w,h):
    cmd=['ffmpeg','-nostdin','-hide_banner','-ss',str(start),'-i',str(video),'-t',str(duration),'-an','-vf',filters+',showinfo','-vsync','0','-pix_fmt','gray','-f','rawvideo','-']
    res=subprocess.run(cmd,capture_output=True,check=True,timeout=80)
    frames=np.frombuffer(res.stdout,np.uint8).reshape(-1,h,w)
    times=[float(t)+start for t in re.findall(r'\bn:\s*\d+.*?pts_time:([\d.eE+\-]+)',res.stderr.decode(errors='replace'))]
    return frames,np.asarray(times[:len(frames)])

def early_track(video,start,duration,key):
    from ball_tracking_v6 import candidates,seed_departures
    from link_ball_v6 import link
    from launch_geometry_features import fit
    cfg=json.loads((ROOT/'configs/ball_tracking_v7.json').read_text())
    # Find disappearance of a stationary bright ball before decoding the full launch crop.
    x,y,w,h=500,1330,500,480
    patch,pts=gray(video,start,duration,f'fps=60,scale=1080:1920,crop={w}:{h}:{x}:{y}',w,h)
    if len(patch)<20:return {},[],None
    cfg.update(native_crop=[x,y,w,h],seed_bounds_native=[x+8,y+8,x+w-8,y+h-8],background_frames=8)
    bg=np.median(patch[:8],axis=0).astype('uint8')
    seeds=[s for s in seed_departures(patch,pts,bg,cfg) if s['score']>=40]
    for seed in seeds[:2]:
        t=seed['playback_s']; begin=max(start,t-.09)
        x,y,w,h=220,520,860,1320
        frames,times=gray(video,begin,.27,f'scale=1080:1920,crop={w}:{h}:{x}:{y}',w,h)
        background=frames[times<t-.025]
        if len(background)<2:continue
        bg=np.median(background[:8],axis=0).astype('uint8'); steps=[]
        for i,(time,im) in enumerate(zip(times,frames)):
            cs=candidates(im,bg,cfg)
            for c in cs:c['x']+=x;c['y']+=y
            steps.append(dict(frame=i,playback_s=float(time),candidates=cs))
        track=link(dict(shot_id=key,frames=steps,seeds=[seed]),8)
        features=fit(track['observations'],track['seed'])
        if features:return features,track['observations'],seed
    return {},[],None

@lru_cache(maxsize=1)
def lifter():
    from process_poseformer_v2 import load_poseformer_model
    return load_poseformer_model()

def lift(key,p):
    import torch
    from process_poseformer_v2 import mediapipe_to_h36m_2d,H36M_JOINTS,BONES_17
    from studio_shaft import shaft
    lm=mediapipe_to_h36m_2d(np.asarray(p['landmarks']),p['image_width'],p['image_height'])
    padded=np.pad(lm,((13,13),(0,0),(0,0)),mode='edge')
    with torch.inference_mode():
        windows=torch.tensor(np.stack([padded[i:i+27] for i in range(len(lm))]),dtype=torch.float32)
        a=torch.cat([lifter()(batch) for batch in windows.split(16)]).squeeze(1).numpy()
    grip=a[:,[13,16]].mean(1);speed=np.r_[0,np.linalg.norm(np.diff(grip,axis=0),axis=1)*p['fps']]
    def tilt(i,j):
        d=a[:,i]-a[:,j];return np.degrees(np.arctan2(d[:,1],np.hypot(d[:,0],d[:,2]))).tolist()
    return dict(num_frames=len(a),fps=p['fps'],joints_17_names=H36M_JOINTS,bones_17=BONES_17,skeleton_3d=a.tolist(),grip_3d=grip.tolist(),wrist_speeds_mps=speed.tolist(),peak_wrist_speed_mps=float(max(speed)),thorax_tilt_deg=tilt(11,14),hip_tilt_deg=tilt(4,1),**shaft(key,p,a))

def process_upload(directory,key,start):
    from process_pose import process
    from pose_observations import observations
    from avatar_motion import complete
    from viewer_payload import encode_display_data
    video=directory/'source.mov'
    duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(video)],timeout=20))
    if not np.isfinite(duration) or duration-start<.7:raise ValueError('Choose a start time with at least 0.7 seconds of footage remaining.')
    duration=min(3.5,duration-start)
    cfg=json.loads((ROOT/'configs/vision.json').read_text())
    cfg.update(pose_output_dir=str(directory),pose_cache_dir=str(directory/'pose'),clip_before_candidate_s=0,clip_after_candidate_s=duration)
    features=process(SimpleNamespace(shot_id=key,video_candidate=str(video),video_peak_candidate_s=start),cfg)
    p=json.loads((directory/'pose'/f'{key}.json').read_text())
    geo,track,seed=early_track(video,start,duration,key)
    r=dict(id=key,golfer='Live demo',session='Net session',live=True,has_trackman=False,carry=None,club_available=False,watch_available=False,
           attachments=[k for k in ['watch','club'] if (directory/(k+'.csv')).exists()],model_source='Prediction withheld', used_primary_model=False,
           fallback_reason='Live sensor attachments have no aligned club IMU window.',
           input_url='/api/video/'+key,start=start,fps=p['fps'],world=p['estimated_world_landmarks'],landmarks=p['landmarks'],
           avatar_motion=complete(p),poseformer_v2=lift(key,p) if features['pose_detection_fraction']>.1 else None,
           observations=observations(p),departure_interval={'lower_s':seed['playback_s'],'upper_s':seed['playback_s']} if seed else None,
           ball_track=track,launch_geometry=geo,flight_continuation=None,
           prediction_status='withheld')
    tmp=directory/'shot.tmp';tmp.write_text(encode_display_data(r));tmp.replace(directory/'shot.json')
    return json.loads((directory/'shot.json').read_text())
