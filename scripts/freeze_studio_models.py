"""Freeze camera-only ridge folds for inference on unseen net-demo golfers."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from studio.catalog import TARGETS

def freeze():
    cols=['proj_vy','proj_depth_rate','proj_vx','proj_angle','proj_fit_rmse']
    data=pd.read_csv(ROOT/'data/processed/launch_geometry_features.csv').merge(pd.read_csv(ROOT/'data/manifests/trackman_labels.csv'),left_on='shot_id',right_on='Shot ID').dropna(subset=cols)
    # Exclude clips already rejected by the released primary tracking model.
    from studio.catalog import archive
    data=data[data.shot_id.isin([k for k,v in archive().items() if v.get('used_primary_model')])]
    targets={v[2]:v[3] for v in TARGETS.values()}
    targets['Total side (ft; R+)']='best_total_side_ft'
    data=data.dropna(subset=list(targets))
    folds={}
    for golfer in sorted(data.Golfer.unique()):
        tr=data[data.Golfer!=golfer]
        folds[golfer]=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(tr[cols],tr[list(targets)])
    out=ROOT/'models/studio_camera';out.mkdir(exist_ok=True)
    joblib.dump(dict(columns=cols,targets=list(targets.values()),folds=folds,shots=data.shot_id.tolist()),out/'geometry_logo.joblib')
    print(len(data),'shots;',len(folds),'frozen folds')
if __name__=='__main__':freeze()
