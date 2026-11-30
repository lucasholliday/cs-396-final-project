"""Build offline coaching and the six-frame navigation strip for every archive shot."""
import hashlib
import subprocess
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio.catalog import ROOT, archive
from studio.coach import film_review, packet
from studio.film import reviewed

def main():
    dest=ROOT/'data/processed/ai_coach/strips'
    dest.mkdir(parents=True,exist_ok=True)
    for key,r in archive().items():
        video=ROOT/'outputs/pose'/f'{key}_input.mp4'
        marks=reviewed().get(key)
        if marks and hashlib.sha256(video.read_bytes()).hexdigest()!=marks['clip_sha256']:
            raise ValueError(f'Review clip has changed for {key}. Recheck the club marks before rebuilding.')
        film_review(r)
        frames=[p['frame'] for p in packet(r)['phases']]
        select='+'.join(f'eq(n,{i})' for i in frames)
        filters=f"select='{select}',crop=iw:ih*0.76:0:ih*0.17,scale=-2:90,pad=156:90:(ow-iw)/2:0:color=0x132126,tile=6x1"
        subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(video),
                        '-vf',filters,'-frames:v','1',str(dest/f'{key}.jpg')],check=True)
    print(f'{len(archive())} film reviews and checkpoint strips built')

if __name__=='__main__':
    main()
