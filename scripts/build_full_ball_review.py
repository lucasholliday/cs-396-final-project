"""Build full-field, native-cadence shot reviews and map their encoded frames to detector time."""
import csv
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/full_ball_review'


def encode(row):
    key=row['shot_id']
    start=float(row['video_peak_candidate_s'])-1.25
    dst=OUT/(key+'.mp4')
    meta=dst.with_suffix('.json')
    tmp=dst.with_suffix('.tmp.mp4')
    proc=subprocess.run(['ffmpeg','-hide_banner','-threads','2','-ss',str(start),'-i',str(ROOT/row['video_candidate']),
        '-map','0:v:0','-an','-t','2.8','-vf','scale=720:1280,showinfo','-vsync','0','-enc_time_base','-1',
        '-video_track_timescale','60000','-c:v','libx264','-preset','ultrafast','-crf','18','-threads','2','-bf','0',
        '-movflags','+faststart','-y',str(tmp)],capture_output=True,text=True,check=True)
    decoded=[float(v) for v in re.findall(r'\bn:\s*\d+\s+pts:\s*\d+\s+pts_time:([\d.e+-]+)',proc.stderr)]
    output=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'frame=best_effort_timestamp_time','-of','json',str(tmp)]))
    times=[float(f['best_effort_timestamp_time']) for f in output['frames']]
    assert len(times)<=len(decoded) and times,key
    assert max(abs((t-times[0])-(d-decoded[0])) for t,d in zip(times,decoded))<.0001,key
    tmp.replace(dst)
    meta.write_text(json.dumps(dict(review_pts=times,source_pts=[start+d for d in decoded[:len(times)]])))
    return key


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with (ROOT/'data/manifests/shot_manifest.csv').open() as f,ThreadPoolExecutor(4) as pool:
        print('Encoded',len(list(pool.map(encode,csv.DictReader(f)))),'full-frame reviews')
