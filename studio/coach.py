"""Phase estimates, grounded coaching and private server-side Gemini generation."""
import hashlib
import json
import os
import tempfile
import subprocess
from pathlib import Path
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from .catalog import ROOT
from .film import geometry, make_lesson

PHASES=['Setup','Backswing','Top','Downswing','Impact','Finish']
CACHE=ROOT/'data/processed/ai_coach'

class Card(BaseModel):
    model_config=ConfigDict(extra='allow')
    headline:str
    feedback:str
    metric_callout:str

class Coaching(BaseModel):
    model_config=ConfigDict(extra='allow')
    phases:list[Card]=Field(min_length=6,max_length=6)
    positive_note:str=''
    shot_shape_summary:str
    strengths:list[str]=Field(min_length=1,max_length=3)
    top_focus:str
    drills:list[str]=Field(min_length=2,max_length=3)

def packet(r):
    fps=r['fps']; n=len(r['world'])
    interval=r.get('departure_interval')
    hit=(interval['lower_s']+interval['upper_s'])/2-r['start'] if interval else 2
    origin='automatic departure estimate' if r.get('live') else 'reviewed departure interval'
    if not interval:
        origin='approximate clip timing'
        track=r.get('ball_track') or []
        if track and track[0].get('playback_s') is not None:
            candidate=track[0]['playback_s']-r['start']
            if .2<candidate<(n-2)/fps:
                hit=candidate
                origin='automatic ball-track estimate'
    hit=int(np.clip(round(hit*fps),4,n-2))
    hands=np.asarray(r['landmarks'],float)[:,[15,16]]
    height=hands[:hit-1,:,1].mean(axis=1)
    ids=np.flatnonzero(np.isfinite(height)&(hands[:hit-1,:,3].mean(axis=1)>.5)&(np.arange(hit-1)>=2))
    top=int(ids[height[ids].argmin()]) if len(ids) else hit//2
    top=int(np.clip(top,2,hit-2))
    xy=hands[:top+1,:,:2].mean(axis=1)
    start_xy=np.nanmedian(xy[:min(3,len(xy))],axis=0)
    disp=np.linalg.norm(xy-start_xy,axis=1)
    moved=np.flatnonzero(np.isfinite(disp)&(disp>0.025)&(np.arange(len(disp))>=2))
    takeaway=int(moved[0]) if len(moved) and moved[0]<top-2 else max(1,top//2)
    backswing=min(top-1,(takeaway+top)//2)
    # Locate the descending grip near belt height. The midpoint in time can
    # still show the change of direction, especially in a long transition.
    trail=hands[:,1]
    visible=np.isfinite(trail[:,1]) & (trail[:,3]>=.55)
    delivery=max(top+1,hit-2)
    if visible[top] and visible[hit] and trail[hit,1]-trail[top,1]>.04:
        target=trail[top,1]+.85*(trail[hit,1]-trail[top,1])
        available=[i for i in range(top+1,hit) if visible[i] and trail[i,1]>=target]
        if available:delivery=available[0]
    frames=[0,backswing,top,delivery,hit,n-1]
    marks=geometry(r,frames)
    if marks['reviewed_delivery']:origin='delivery frame reviewed on 30 fps film'
    phases=[dict(phase=name,frame=i,seconds=round(i/fps,4)) for name,i in zip(PHASES,frames)]
    return dict(shot=r['id'],phases=phases,marks=marks,impact_source=origin)

def offline(p):
    return Coaching.model_validate(make_lesson(p))

def film_review(r):
    p=packet(r)
    lesson=make_lesson(p)
    pilot_path=CACHE/'ai'/f"{r['id']}.json"
    if pilot_path.exists():
        try:
            saved=json.loads(pilot_path.read_text())
            if saved.get('source')=='AI film coach' and 'report' in saved:
                return {'source':'AI film coach','report':merge_ai_into_lesson(lesson,saved['report'])}
        except (ValueError,KeyError):
            pass
    if r.get('live'):
        return coach(r,ROOT/'data/processed/studio_live'/r['id']/(r['id']+'_input.mp4'),True)
    fingerprint=hashlib.sha256(json.dumps([p,'shot-focus-2'],sort_keys=True).encode()).hexdigest()
    path=CACHE/'film'/f"{r['id']}.json"
    if path.exists():
        try:
            saved=json.loads(path.read_text())
            if saved['signature']==fingerprint:
                return saved
        except (ValueError, KeyError):
            pass
    saved=dict(signature=fingerprint,source='Local film review',report=lesson)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,mode='w',delete=False) as f:
        json.dump(saved,f,allow_nan=False)
    Path(f.name).replace(path)
    return saved

def predicted_metrics(r):
    keys=[
        ('predicted_carry_yd','best_prediction'),
        ('predicted_total_yd','best_total_yd'),
        ('predicted_ball_speed_mph','best_ball_speed'),
        ('predicted_launch_angle_deg','best_launch_angle'),
        ('predicted_launch_direction_deg','best_launch_direction'),
        ('predicted_curve_ft','best_curve_ft'),
        ('predicted_carry_side_ft','best_carry_side_ft'),
        ('predicted_total_side_ft','best_total_side_ft'),
        ('predicted_apex_height_ft','best_height_ft'),
        ('predicted_landing_angle_deg','best_landing_angle'),
        ('predicted_hang_time_s','best_hang_time'),
    ]
    out={}
    for label,src in keys:
        v=r.get(src)
        out[label]=round(float(v),2) if v is not None and np.isfinite(v) else None
    return out

def merge_ai_into_lesson(lesson,ai):
    merged=json.loads(json.dumps(lesson))
    ai_phases=ai.get('phases',[])
    for i,ph in enumerate(merged.get('phases',[])):
        if i<len(ai_phases):
            ap=ai_phases[i]
            ph['headline']=ap.get('headline',ph.get('headline',''))
            ph['feedback']=ap.get('feedback',ph.get('feedback',''))
            ph['metric_callout']=ap.get('metric_callout',ph.get('metric_callout',''))
            if ph.get('tools'):
                t0=ph['tools'][0]
                t0['overlay']=ap.get('headline',t0.get('overlay',''))
                t0['feedback']=ap.get('feedback',t0.get('feedback',''))
                t0['metric_callout']=ap.get('metric_callout',t0.get('metric_callout',''))
    if ai.get('positive_note'):merged['positive_note']=ai['positive_note']
    merged['shot_shape_summary']=ai.get('shot_shape_summary',merged.get('shot_shape_summary',''))
    merged['strengths']=ai.get('strengths',merged.get('strengths',[]))
    merged['top_focus']=ai.get('top_focus',merged.get('top_focus',''))
    if ai.get('issues'):merged['issues']=ai['issues']
    merged['related']=ai.get('shot_shape_summary',merged.get('related',''))
    drills=ai.get('drills',[])
    if drills:
        merged['drills']=drills
        base_practice=merged.get('practice',[])
        new_practice=[]
        for i,d in enumerate(drills):
            ref=base_practice[i] if i<len(base_practice) else (base_practice[0] if base_practice else {'phase':4,'tool':0})
            if isinstance(d,dict):
                new_practice.append(dict(title=d.get('title',f'Drill {i+1}'),body=d.get('body',''),check=d.get('check',''),phase=d.get('phase',ref.get('phase',4)),tool=d.get('tool',ref.get('tool',0)),url=d.get('url'),link_title=d.get('link_title')))
            else:
                parts=str(d).split(':',1)
                title=parts[0].strip() if len(parts)==2 else f'Practice step {i+1}'
                body=parts[1].strip() if len(parts)==2 else str(d)
                new_practice.append(dict(title=title,body=body,check=merged.get('shot_shape_summary',''),phase=ref.get('phase',4),tool=ref.get('tool',0)))
        merged['practice']=new_practice
    return merged

def coach(r,video,online=True):
    p=packet(r)
    lesson=make_lesson(p)
    pilot_path=CACHE/'ai'/f"{r['id']}.json"
    if pilot_path.exists():
        try:
            saved=json.loads(pilot_path.read_text())
            if saved.get('source')=='AI film coach' and 'report' in saved:
                return {'source':'AI film coach','report':merge_ai_into_lesson(lesson,saved['report'])}
        except (ValueError,KeyError):
            pass
    preds=predicted_metrics(r)
    film_obs=[dict(phase=ph['phase'],frame=ph['frame'],seconds=ph['seconds'],
                   findings=[dict(topic=t['overlay'],observation=t['feedback'],detail=t['metric_callout'])
                             for t in lesson['phases'][i].get('tools',[])])
              for i,ph in enumerate(p['phases'])]
    clean_p=dict(shot=p['shot'],impact_source=p['impact_source'],marks=p['marks'],
                 predicted_metrics=preds,checkpoints=film_obs)
    digest=hashlib.sha256(json.dumps(['film-video-v3',clean_p,r.get('sha256')],sort_keys=True).encode()).hexdigest()[:16]
    path=CACHE/f"{r['id']}-{digest}.json"
    if path.exists():
        try:return {'source':'Gemini · cached','report':merge_ai_into_lesson(lesson,Coaching.model_validate_json(path.read_text()).model_dump())}
        except ValueError:pass
    error_msg=None
    if (online or r.get('live')) and os.getenv('GEMINI_API_KEY'):
        try:
            from google import genai
            from google.genai import types
            speed=max(1,len(r['world'])/r['fps']/3)
            with tempfile.NamedTemporaryFile(suffix='.mp4',delete=False) as tmp_vid:
                tmp_path=Path(tmp_vid.name)
            try:
                proc=subprocess.run(['ffmpeg','-y','-v','error','-i',str(video),'-vf',f'setpts=PTS/{speed},fps=30,scale=-2:640','-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp_path)],capture_output=True,check=True,timeout=30)
                clip=tmp_path.read_bytes() or proc.stdout
            finally:
                tmp_path.unlink(missing_ok=True)
            prompt=(
                'You are an honest, conversational PGA swing coach reviewing a right-handed 7-iron swing on video with a beginner/intermediate golfer. '
                'Write like a real human coach talking on the range—keep it natural, warm, and easy to understand, with zero robotic jargon. '
                'For the 6 checkpoints, keep each note to 1-2 clear sentences referencing what is visible (using natural terms like "top blue line", "lower blue line", "white hip line", "head ring"). '
                'For the practice plan: (1) write `positive_note` as 2-3 casual, encouraging sentences focused strictly on what went well in this specific swing; '
                '(2) write `shot_shape_summary` as 2-3 clear sentences explaining what to work on, why it matters, and how it caused the predicted ball flight; '
                '(3) give 2-3 beginner-friendly `drills` where each drill clearly states right up front what it helps fix (e.g., stopping early extension, shallowing the club, or staying down through impact). '
                'Do NOT invent flaws that are not visible or fake joint angle numbers. '
                'Packet timestamps are original clip seconds; divide by '+str(speed)+' to locate each frame in the attached video. '+json.dumps(clean_p)
            )
            with genai.Client(api_key=os.environ['GEMINI_API_KEY'],http_options=types.HttpOptions(timeout=45000)) as client:
                response=client.models.generate_content(
                    model='gemini-3-flash-preview',
                    contents=[types.Part.from_bytes(data=clip,mime_type='video/mp4'),prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type='application/json',
                        response_schema=Coaching,
                        thinking_config=types.ThinkingConfig(thinking_budget=0),
                    ),
                )
            raw=json.loads(response.text)
            if isinstance(raw.get('strengths'),list):raw['strengths']=raw['strengths'][:3]
            if isinstance(raw.get('drills'),list):raw['drills']=raw['drills'][:3]
            result=Coaching.model_validate(raw)
            CACHE.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=CACHE,mode='w',delete=False) as f:f.write(result.model_dump_json())
            Path(f.name).replace(path)
            return {'source':'Gemini','report':merge_ai_into_lesson(lesson,result.model_dump())}
        except Exception as exc:
            error_msg=str(exc)
            print(f'[coach] Gemini error for {r.get("id")}: {exc!r}',flush=True)
    out={'source':'Local telemetry coach','report':lesson}
    if error_msg:out['error']=error_msg
    return out
