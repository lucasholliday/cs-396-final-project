"""Additional image evidence for isolated flying balls and motion blur at field exit."""
import cv2
import numpy as np


def isolated(image,x,y,radius):
    angles=np.arange(8)*np.pi/4
    xx=np.clip(np.rint(x+radius*np.cos(angles)).astype(int),0,image.shape[1]-1)
    yy=np.clip(np.rint(y+radius*np.sin(angles)).astype(int),0,image.shape[0]-1)
    contrast=float(image[round(y),round(x)])-image[yy,xx].astype(float)
    return max((contrast>8).sum(),(contrast< -8).sum())>=7


def streak_components(delta,origin,scale):
    contours,_=cv2.findContours((delta>18).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        (x,y),(w,h),angle=cv2.minAreaRect(contour)
        length,width=max(w,h),min(w,h)
        if not (2<=width<=18 and 1.6*width<=length<=65 and cv2.contourArea(contour)>=.45*w*h):continue
        a=np.deg2rad(angle+(90 if h>w else 0))
        displacement=np.array([x,y])-origin
        distance=np.linalg.norm(displacement)
        if distance<12 or abs(displacement@np.array([np.cos(a),np.sin(a)]))<.95*distance:continue
        yield dict(x=x*scale,y=y*scale,width=w,height=h,area=w*h*scale**2,polarity=1,aligned_blur=True)


def exits_field(track,times,images,scale):
    """Require outward speed that carries the last centroid across a boundary within two frames."""
    if len(track)<5:return False
    first,last=track[-3],track[-1]
    span=last['playback_s']-first['playback_s']
    pos=np.array([last['x'],last['y']])/scale
    velocity=(pos-np.array([first['x'],first['y']])/scale)/span
    i=last['frame']
    if i+2>=len(times):return False
    future=pos+velocity*(times[i+2]-times[i])
    h,w=images[i].shape
    return bool(np.any(future<0) or np.any(future>=[w,h]))


def late_confirmation(track,seed,images,scale):
    points=[p for p in track if p['playback_s']-seed['playback_s']>=.15]
    if len(points)<6 or points[-1]['playback_s']-points[0]['playback_s']<.05:return False
    sampled=points[::max(1,len(points)//12)]
    return sum(isolated(images[p['frame']],p['x']/scale,p['y']/scale,7) for p in sampled)>=.7*len(sampled)
