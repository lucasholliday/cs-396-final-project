"""Plot the source frames and signed pelvis headings for the largest prior reversal."""
import json
from pathlib import Path
import os

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'outputs/cache/matplotlib'))
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from avatar_motion import complete

shot='andrew_1_08'
pose=json.loads((ROOT/f'data/processed/pose/{shot}.json').read_text())
fig=plt.figure(figsize=(8.4,5.6),layout='constrained')
grid=fig.add_gridspec(2,3,height_ratios=[1.35,1])
cap=cv2.VideoCapture(str(ROOT/f'outputs/pose/{shot}_input.mp4'))
for col,i in enumerate([69,72,75]):
    cap.set(cv2.CAP_PROP_POS_FRAMES,i)
    ok,img=cap.read()
    assert ok
    ax=fig.add_subplot(grid[0,col])
    h,w=img.shape[:2]
    ax.imshow(cv2.cvtColor(img[int(.25*h):int(.89*h),:int(.76*w)],cv2.COLOR_BGR2RGB))
    ax.set_title(f'Frame {i}',fontsize=11)
    ax.axis('off')
cap.release()
ax=fig.add_subplot(grid[1,:])
for label,mode,color in [('Previous avatar',False,'#93622d'),('Updated avatar','sequence','#16667d')]:
    body=np.asarray(complete(pose,facing=mode)['frames'])
    axis=body[:,24]-body[:,23]
    yaw=np.degrees(np.arctan2(axis[:,2],axis[:,0]))
    x=np.arange(64,83)
    ax.plot(x,yaw[x],'.-',label=label,color=color,linewidth=2)
ax.set(xlabel='Video frame at 30 fps',ylabel='Hip heading (degrees)',ylim=(-50,200),xticks=[64,66,69,72,75,78,82])
ax.spines[['top','right']].set_visible(False)
ax.legend(frameon=False)
ax.grid(axis='y',alpha=.2)
fig.suptitle('Andrew 08  |  Follow-through',fontsize=15)
fig.savefig(ROOT/'experiments/pose_identity_v1/andrew_facing.png',dpi=150)
