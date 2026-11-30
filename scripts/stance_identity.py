"""Estimate lower-leg label reversals in a fixed-camera, right-handed range clip."""
import numpy as np
from scipy.ndimage import median_filter


def stance_swaps(landmarks, fps):
    """Prefer the anatomical lead foot's address location when the trail foot pivots.

    Use both heel and ankle to reduce motion from a rotating shoe. Require a
    visible, separated address stance and a sustained advantage before relabeling.
    """
    feet = landmarks[:, [27, 28, 29, 30]]
    centers = (feet[:, :2, :2] + feet[:, 2:, :2]) * [0.5, 0.5 * 16 / 9]
    reliable = (feet[:, :, 3] >= .6).all(axis=1) & np.isfinite(centers).all(axis=(1, 2))
    count = min(len(feet), max(1, round(.3 * fps)))
    start = centers[:count][reliable[:count]]
    if len(start) < 3:
        return np.zeros(len(feet), dtype=bool)
    lead, trail = np.median(start, axis=0)
    width = np.linalg.norm(lead - trail)
    if width < .035:
        return np.zeros(len(feet), dtype=bool)
    distance = np.linalg.norm(centers - lead, axis=2)
    reverse = reliable & (distance[:, 1] < width * .65) & (distance[:, 0] - distance[:, 1] > width * .30)
    reverse[:count] = False
    return median_filter(reverse.astype(int), size=5, mode='nearest').astype(bool)


def guide_legs(world, landmarks, aspect):
    """Constrain camera-plane leg positions to the observed pixels, retaining estimated depth."""
    image_xy = landmarks[:, :, :2] * [1., aspect]
    hips = image_xy[:, [23, 24]].mean(axis=1)
    shoulders = image_xy[:, [11, 12]].mean(axis=1)
    image_height = np.linalg.norm(hips - shoulders, axis=1)
    world_height = np.linalg.norm(world[:, [11,12], :2].mean(axis=1) -
                                  world[:, [23,24], :2].mean(axis=1), axis=1)
    visible = (landmarks[:, [11,12,23,24], 3] > .7).all(axis=1)
    valid = visible & np.isfinite(world_height) & (image_height > .03)
    if valid.sum() < 4:
        return world
    scale = np.median(world_height[valid] / image_height[valid])
    result = world.copy()
    for j in range(23, 33):
        target = (image_xy[:, j] - hips) * scale
        weight = np.clip((landmarks[:, j, 3] - .45) / .4, 0, 1)
        good = np.isfinite(target).all(axis=1) & np.isfinite(weight)
        result[good,j,:2] += weight[good,None] * (target[good] - world[good,j,:2])
    return result


def stabilize_facing(world, fps, lifted=None):
    """Repair transient torso reversals bracketed by consistent anatomical headings.

    The window and jump are measured in playback time. Real sustained turns pass
    through. Only the orientation of the hip/shoulder pairs is reconstructed.
    """
    fixed = world.copy()
    evidence = np.zeros((len(world),33),dtype=bool)
    for left,right,lift_left,lift_right in [(23,24,4,1),(11,12,11,14)]:
        axis = world[:,right]-world[:,left]
        horizontal = axis[:,[0,2]]
        radius = np.linalg.norm(horizontal,axis=1)
        valid = np.isfinite(radius) & (radius>.05)
        unit = horizontal/np.maximum(radius[:,None],1e-9)
        jump = np.r_[False,(unit[1:]*unit[:-1]).sum(axis=1)<.5] & valid & np.r_[False,valid[:-1]]
        if not jump.any():
            continue
        if lifted is not None:
            reference = (lifted[:,lift_right]-lifted[:,lift_left])[:,[0,2]]
        else:
            # A componentwise median is robust to a brief front/back ambiguity.
            reference = np.zeros_like(unit)
            half = max(3,round(.45*fps))
            for i in range(len(unit)):
                lo,hi = max(0,i-half),min(len(unit),i+half+1)
                nearby = unit[lo:hi][valid[lo:hi]]
                if len(nearby):
                    reference[i] = np.median(nearby,axis=0)
        length=np.linalg.norm(reference,axis=1)
        same=(unit*reference).sum(axis=1)/np.maximum(1e-9,length)
        suspect=(~valid) | ((length>.05) & (same<.68))
        changes=np.diff(np.r_[False,suspect,False].astype(int))
        for start,stop in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
            a,b=start-1,stop
            if a<0 or b>=len(axis) or b-a>max(4,round(.55*fps)):
                continue
            if not jump[start:b+1].any() or not (valid[a] and valid[b]) or unit[a]@unit[b]<.55:
                continue
            weight=(np.arange(start,stop)-a)[:,None]/(b-a)
            direction=(1-weight)*axis[a]+weight*axis[b]
            direction/=np.maximum(1e-9,np.linalg.norm(direction,axis=1,keepdims=True))
            delta=direction*np.linalg.norm(axis[start:stop],axis=1,keepdims=True)/2
            center=(world[start:stop,left]+world[start:stop,right])/2
            fixed[start:stop,left]=center-delta
            fixed[start:stop,right]=center+delta
            evidence[start:stop,left]=evidence[start:stop,right]=True
    return fixed,evidence


def continuous_facing(world, fps):
    """Select a continuous anatomical left/right assignment for each torso axis."""
    fixed = world.copy()
    changed = np.zeros((len(world),33),dtype=bool)
    for left,right in [(23,24),(11,12)]:
        axis = world[:,right]-world[:,left]
        horizontal = axis[:,[0,2]]
        norm = np.linalg.norm(horizontal,axis=1)
        valid = np.flatnonzero(np.isfinite(norm)&(norm>.04))
        if len(valid)<3:
            continue
        u=horizontal[valid]/norm[valid,None]
        signs=np.array([1.,-1.])
        predecessors=np.zeros((len(valid),2),dtype=int)
        cost=np.array([0.,2.])
        for j in range(1,len(valid)):
            # A sign change has a cost, and accumulating evidence is needed
            # to override the detector for a prolonged stretch or after a gap.
            gap=valid[j]-valid[j-1]
            turn=1-(u[j]@u[j-1])*np.outer(signs,signs)
            transition=cost[:,None]+turn/min(gap,6)+.18*(signs[:,None]!=signs)
            predecessors[j]=transition.argmin(axis=0)
            cost=transition.min(axis=0)+[0.,min(.5,.06*gap*30/fps)]
        states=np.zeros(len(valid),dtype=int)
        states[-1]=cost.argmin()
        for j in range(len(valid)-1,0,-1):
            states[j-1]=predecessors[j,states[j]]
        flip=np.interp(np.arange(len(world)),valid,states)>.5
        changes=np.diff(np.r_[False,flip,False].astype(int))
        for start,stop in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
            lo,hi=max(0,start-1),min(len(axis)-1,stop)
            local=u[(valid>=lo-1)&(valid<=hi+1)]
            if len(local)<2 or not ((local[:-1]*local[1:]).sum(axis=1)<.5).any():
                continue
            corrected=-axis[start:stop]
            # A compact glitch with matching boundary poses can be bridged.
            if start>0 and stop<len(axis) and stop-start<=round(.55*fps) and norm[lo]>.04 and norm[hi]>.04:
                agree=(horizontal[lo]@horizontal[hi])/(norm[lo]*norm[hi])
                if agree>.55:
                    weight=(np.arange(start,stop)-lo)[:,None]/(hi-lo)
                    direction=axis[lo]*(1-weight)+axis[hi]*weight
                    corrected=direction/np.maximum(1e-9,np.linalg.norm(direction,axis=1,keepdims=True))*np.linalg.norm(corrected,axis=1,keepdims=True)
            center=(world[start:stop,left]+world[start:stop,right])/2
            fixed[start:stop,left]=center-corrected/2
            fixed[start:stop,right]=center+corrected/2
            changed[start:stop,[left,right]]=True
    return fixed,changed
