"""Launch the independent Swing Lab presentation at http://localhost:8000."""
import csv
import os
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
from dotenv import load_dotenv
from fastapi import FastAPI,File,Form,HTTPException,UploadFile
from fastapi.responses import FileResponse,JSONResponse
from urllib.parse import urlsplit
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from studio.catalog import archive,benchmarks,row,summary,LIVE
from studio.coach import coach,packet,film_review
from studio.sensing import evidence
from studio.live import process_upload
from studio.film import playback_segments
load_dotenv(ROOT/'.env')
app=FastAPI(title='Swing Lab',docs_url=None,redoc_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','[::1]','testserver'])
app.mount('/assets',StaticFiles(directory=ROOT/'studio/static'),name='assets')
busy=threading.Lock()

@app.middleware('http')
async def require_local_origin(request,call_next):
    origin=request.headers.get('origin')
    if request.method=='POST' and origin and urlsplit(origin).netloc!=request.headers.get('host'):
        return JSONResponse({'detail':'Use the local Swing Lab page.'},status_code=403)
    return await call_next(request)

@app.get('/')
def index(): return FileResponse(ROOT/'studio/static/index.html')

@app.get('/engine/{name}')
def engine(name:str):
    files={'three.js':ROOT/'vendor/three/three.min.js','range.js':ROOT/'scripts/range_scene.js','pose.js':ROOT/'scripts/poseformer_scene.js'}
    if name not in files:raise HTTPException(404)
    return FileResponse(files[name],media_type='application/javascript')

def lookup(key):
    try:return row(key)
    except KeyError:raise HTTPException(404,'Unknown shot')

@app.get('/api/shots')
def shots():
    data=[summary(r) for r in archive().values()]
    for f in sorted(LIVE.glob('live_*/shot.json')):data.append(summary(lookup(f.parent.name)))
    return data

@app.get('/api/shots/{key}')
def detail(key:str):
    r=lookup(key);return {**r,'telemetry':packet(r),'club_playback_segments':playback_segments(r)}

def video_path(r):
    return (LIVE/r['id'] if r.get('live') else ROOT/'outputs/pose')/(r['id']+'_input.mp4')

@app.get('/api/evidence/{key}')
def shot_evidence(key:str):
    r=lookup(key)
    if r.get('live'):
        return dict(points=[],geometry=r.get('launch_geometry') or {},samples=[])
    return evidence(key)

@app.get('/api/native/{key}')
def native_clip(key:str,full:bool=False):
    r=lookup(key)
    native=r.get('native')
    if not native:raise HTTPException(404)
    if full:
        clip=ROOT/'outputs/full_ball_review'/(key+'.mp4')
        if not clip.is_file():raise HTTPException(404)
        return FileResponse(clip,media_type='video/mp4')
    return FileResponse(ROOT/'outputs'/native.get('media_directory','native_review')/(key+'.mp4'),media_type='video/mp4')

@app.get('/api/video/{key}')
def video(key:str):return FileResponse(video_path(lookup(key)),media_type='video/mp4')

@app.get('/api/filmstrip/{key}')
def filmstrip(key:str):
    r=lookup(key)
    path=ROOT/'data/processed/ai_coach/strips'/f"{r['id']}.jpg"
    if not path.is_file():raise HTTPException(404,'No checkpoint preview')
    return FileResponse(path,media_type='image/jpeg')

@app.post('/api/coach/{key}')
def feedback(key:str,online:bool=False):
    r=lookup(key);return coach(r,video_path(r),True) if online else film_review(r)

@app.get('/api/benchmarks')
def models():return benchmarks()

def save_upload(file,path,limit):
    size=0
    with path.open('wb') as dest:
        while chunk:=file.file.read(1024*1024):
            size+=len(chunk)
            if size>limit:raise HTTPException(413,'File exceeds the upload limit.')
            dest.write(chunk)
    if size==0:raise HTTPException(422,'The uploaded file is empty.')

@app.post('/api/uploads',status_code=201)
def upload(video:UploadFile=File(...),start:float=Form(0,ge=0),watch:UploadFile|None=File(None),club:UploadFile|None=File(None)):
    if Path(video.filename or '').suffix.lower() not in {'.mov','.mp4','.m4v'}:raise HTTPException(422,'Choose a MOV or MP4 video.')
    if not busy.acquire(blocking=False):raise HTTPException(409,'Another swing is processing.')
    key='live_'+uuid.uuid4().hex[:10];directory=LIVE/key
    try:
        directory.mkdir(parents=True);save_upload(video,directory/'source.mov',512*1024**2)
        for name,file in [('watch',watch),('club',club)]:
            if not file:continue
            path=directory/(name+'.csv');save_upload(file,path,16*1024**2)
            with path.open(encoding='utf-8-sig') as f:
                reader=csv.reader(f)
                if len(next(reader,[]))<2 or not next(reader,[]):raise ValueError('Sensor CSV needs column headers and samples.')
        return summary(process_upload(directory,key,start))
    except Exception as exc:
        shutil.rmtree(directory,ignore_errors=True)
        if isinstance(exc,HTTPException):raise
        if isinstance(exc,(ValueError,subprocess.SubprocessError)):raise HTTPException(422,'Unable to process the clip. Check its duration, start time and video format.') from exc
        raise
    finally:busy.release()

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000)
