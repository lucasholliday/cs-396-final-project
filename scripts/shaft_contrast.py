"""Native-frame image-plane shaft direction with contrast and ambiguity scores."""
import cv2
import numpy as np

# Fixed candidate grid. Accept either a bright or dark shaft against its surround.
angles = np.radians(np.arange(-180,180,2))
unit = np.stack([np.cos(angles), np.sin(angles)],axis=1)
normal = unit[:,::-1].copy()
normal[:,0] *= -1
radii = np.arange(22,193,2)
base = unit[:,None,:] * radii[None,:,None]


def estimate(image, grip):
    best = np.zeros(len(unit))
    for offset in [-8,-4,0,4,8]:
        center = base + grip + normal[:,None,:]*offset
        def sample(offset):
            points = (center+normal[:,None,:]*offset).astype(np.float32)
            return cv2.remap(image, points[:,:,0],points[:,:,1],cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE).astype(float)
        mid = sample(0)
        a,b = mid-sample(-4),mid-sample(4)
        contrast = np.maximum(np.minimum(a,b),np.minimum(-a,-b))
        # Require a narrow ridge across multiple successive shaft sections.
        sections = np.maximum(0,np.clip(contrast[:,:84],-32,48)).reshape(len(unit),7,12).mean(axis=2)
        scores = np.maximum.reduce([np.quantile(sections[:,:n],.35,axis=1) for n in (4,5,7)])
        best = np.maximum(best,scores)
    k = best.argmax()
    competing = best[(unit @ unit[k]) < np.cos(np.radians(15))].max()
    return np.degrees(angles[k]), best[k], best[k]/max(1.,competing)


def timed_rays(record, times):
    """Nearest corroborated native direction within one typical source-frame gap."""
    result = np.full(len(times), np.nan)
    samples = np.asarray(record['samples'], dtype=float)
    if len(samples):
        pts = samples[:,0]
        right = np.minimum(np.searchsorted(pts,times),len(samples)-1)
        left = np.maximum(right-1,0)
        idx = np.where(abs(times-pts[right]) < abs(times-pts[left]),right,left)
        near = abs(pts[idx]-times) <= .0085
        result[near] = samples[idx[near],1]
    return result
