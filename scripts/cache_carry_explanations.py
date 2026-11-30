"""Reproduce the deployed primary carry kernel sum for each held-out golfer."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carry_estimators import QualityRoutedRegressor

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from studio.catalog import archive

labels=pd.read_csv(ROOT/'data/manifests/trackman_labels.csv').set_index('Shot ID')
results=ROOT/'experiments/projective_ball_v1'
geo=pd.read_csv(results/'geometry_used.csv').set_index('shot_id')
geo['log_vy']=np.log1p(geo.proj_vy.clip(lower=0))
geo['log_depth']=np.log1p(geo.proj_depth_rate)
geo['rise60']=.06*geo.proj_vy/(1+.06*geo.proj_depth_rate)
data=geo.join(labels[['Golfer','Carry flat (yd)']])
recipes=json.loads((results/'recipes.json').read_text())
rows=archive()
output={}
for golfer,(cols,recipe) in recipes.items():
    train=data[data.Golfer!=golfer].dropna(subset=['Carry flat (yd)'])
    pipeline=QualityRoutedRegressor.branch(recipe).fit(train[cols].values,train['Carry flat (yd)'])
    model=pipeline[-1]
    svr=model.regressor_
    scale=model.transformer_.scale_[0]
    intercept=float(model.transformer_.mean_[0]+scale*svr.intercept_[0])
    for key,r in data[data.Golfer==golfer].iterrows():
        if not rows[key]['used_primary_model']:continue
        x=pipeline[:-1].transform(r[cols].to_numpy(float).reshape(1,-1))[0]
        kernel=np.exp(-svr._gamma*np.square(svr.support_vectors_-x).sum(axis=1))
        adjustment=float(scale*(svr.dual_coef_[0]@kernel))
        assert abs(intercept+adjustment-rows[key]['best_prediction'])<.001,key
        output[key]=dict(intercept=intercept,adjustment=adjustment,support=len(kernel),features=cols)
path=ROOT/'data/processed/studio_carry_explanations.json'
path.write_text(json.dumps(output,indent=2)+'\n')
print('Verified',len(output),'held-out kernel sums')
