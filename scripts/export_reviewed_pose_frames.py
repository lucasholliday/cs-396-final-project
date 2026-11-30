"""Write the full-resolution reviewed frames for the independent Vision detector."""
import sys
from pathlib import Path
import cv2
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
for shot, marks in pd.read_csv(root/'experiments/pose_identity_v1/ankle_review.csv').groupby('shot'):
    source = cv2.VideoCapture(str(root/f'outputs/pose/{shot}_input.mp4'))
    for frame in marks.frame:
        source.set(cv2.CAP_PROP_POS_FRAMES,int(frame))
        ok,img=source.read()
        if not ok or not cv2.imwrite(str(out/f'{shot}_{frame}.png'),img):
            raise ValueError((shot,frame))
    source.release()
