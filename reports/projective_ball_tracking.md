# Projective ball recovery and strict prediction eligibility

## Current 65-shot release

All 65 radar-labeled shots with aligned club IMU now have predictions. Seven further radar-labeled shots lack aligned club data. Three eligible unregistered strikes have predictions for replay. In total 75 of the 76 shots have a display track.

When standard tracking abstains, the detector looks for compact objects that brighten or darken relative to both neighboring frames, requires late-flight contrast around the ball, and fits a projective ray. A separate acquisition path identifies a motion-blurred ball exiting the image by measuring each component along its rotated major axis, requiring its orientation to agree with travel, and checking that its observed speed takes it past the image boundary within two frames. Both paths feed the same prediction models. No shot IDs, radar labels, or reference points enter acquisition.

Recovered Sid 11 and 14 (73 and 75 detections) and Eduardo 03, 11, 12 and 13 (67, 6, 67 and 6). Six-frame tracks on Eduardo 11 and 13 end at the frame boundary. See the [source-pixel crop review](../experiments/departure_recovery_v2/recovered_frames.jpg). No existing reference points cover these six shots. Across the whole reference set, matches within 32 px increased from 69/78 to 70/78.

The published carry model uses the existing fixed two-feature SVR after the adaptive recipe scored 16.54 yd across the 65 shots. The fixed recipe scored 12.73 yd, 11.10 yd total, 18.25 yd landing miss and 18.01 yd final miss. The corresponding mean baselines were 41.60, 30.68, 47.31 and 38.87 yd. Among the previous 59 shots carry MAE increased from 12.26 to 13.25 yd. On the six newly scored shots it was 7.58 yd. These are leave-one-golfer-out results on the development archive. The choice between recipes was informed by their performance here. Reproduction commands below rebuild the current release. Frozen previous-release metrics are in `experiments/departure_recovery_v2/before_metrics.csv`.

## Previous 59-shot release


The studio publishes 62 estimates across 76 archived swings. Of these, 59 have radar labels and enter the five-golfer benchmark. The previous studio scored 54. Eight labeled shots gained an estimate and three lost one. The previous display had at least one proposal on 72 swings. The new display accepts trajectories on 68. Tracking-only shots remain available for replay. Uploaded sensor CSVs are attachments until aligned, so the live demo withholds estimates.

## Failure mechanisms and changes

- The old initial linker favored upward motion close to the seed and limited how far left an onset candidate could be. A local velocity gate could follow a sequence of club fragments. The new detector tests image components against competing departure trajectories, checks compactness or compatible motion blur, removes isolated residuals, and checks forward progress. Native links can propose a trajectory with up to two suspect onset samples stripped. Similar support for divergent paths causes abstention. Very shallow image trajectories can be rejected along with moving shaft edges.
- Rohan 1 04 had **no stationary seed** in either cached candidate pass. The new seed search tests rolling before/after windows for a compact, locally bright object that stays put before disappearing. Lucas 02 had a strong seed but its old link changed direction after the opening two observations and was rejected in review. The new straight, receding path is visible in the pixels even after the ball darkens against the sky.
- The old geometry fitter already used soft-L1. Some failure banners attributed missing feature rows to a nonlinear-fit failure without testing that explanation. The new tracker builds a consensus first, checks its residuals, then refits. After a stable onset it predicts the next position using recent velocity corrected for perspective slowdown. It reduces the search radius with distance and accepts local bright or dark evidence. Model measurements preferentially use source-resolution component centroids that agree with the selected path at the same time. A review-space centroid is used when too few native centroids support a fit. All shots use the same eligibility and model-selection protocol.
- Displayed positions are measured detections on source timestamps. The search ends after a gap of 25 ms or 550 ms from departure. The model uses only measured points in the first 150 ms. Tracks use the available frame cadence, which varies within the recordings. The full-field review video is 720 pixels wide and the source coordinate system is 1080 pixels wide.

## Tracking evidence

Across the same 78 approximate review points on 31 shots, a timestamp match within 6 ms and a position within 32 source pixels rose from **44 to 69**. Within 16 pixels, matches rose from **43 to 68**. The old trace was present near 48 reference timestamps, with four misses outside 32 pixels. The new trace was present near 69, all within 32 pixels. The other nine are missing and count against recall. Median error among time-matched points was 1.88 vs 1.71 pixels. The differing sets of time matches matter. These points are sparse, recorded as provisional AI review with 16-pixel uncertainty. The detector reads neither the reference file nor radar values. Its design was iterated on this archive, including review-point diagnostics, so a new blinded collection is needed for independent generalization claims.

| Swing | Old → new display detections | Outcome |
|---|---:|---|
| Lucas 02 | 0 → 65 | Recovered downrange path and estimate |
| Rohan 1 02 | 10 → 86 | Recovered geometry and estimate |
| Rohan 1 04 | 0 → 86 | Rightward path recovered. Club IMU unavailable |
| Andrew 07 | 14 → 43 | Recovered geometry and estimate |
| Sid 04 / 09 / 10 | 8 → 80 / 6 → 78 / 8 → 78 | Longer accepted tracks |
| Sid 11 / 14 | 12 → 0 / 9 → 0 | Club-like or unsupported departure withheld |
| Sid 18 | 69 → 61 | Tracking only, no aligned club IMU |
| Rohan 1 05 | 0 → 0 | Departure remains ambiguous |
| Eduardo 01 | 7 → 9 | Limited extension |

Unmarked early, middle and late frame crops were also inspected for Lucas 02, Rohan 1 02 and 04, Andrew 04, Sid 09 and Rohan 2 06. Some early samples are elongated from blur or include the nearby shaft. The later sky samples show a distinct small ball. This spot check does not establish every frame's identity.

## Model evaluation

All new estimates exclude the shot's golfer from fitting. Only eligible labeled training swings are used. Scaling is fold-local. Carry chooses between fixed projection recipes on inner training golfers. Forward rollout uses other golfers' cross-fitted first-stage predictions. Three eligible strikes without radar have predictions but contribute neither labels nor benchmark rows. Each mean baseline is fitted using the eligible labeled training golfers. All four errors below are yards. The endpoint errors are mean Euclidean misses, with signed lateral feet converted to yards.

| Evaluation | N | Carry | Total | Landing 2D | Rest 2D |
|---|---:|---:|---:|---:|---:|
| Previous product | 54 | 12.03 | 10.16 | 17.91 | 17.18 |
| New product | 59 | 12.26 | 10.87 | 18.22 | 17.98 |
| Training mean on new cohort | 59 | 43.20 | 31.29 | 48.51 | 39.15 |
| Previous published predictions, shared shots | 51 | 11.01 | 9.64 | 16.82 | 16.14 |
| New published predictions, shared shots | 51 | 10.99 | 9.72 | 17.04 | 16.83 |

There is a second, stricter feature comparison. When both training and scoring are restricted to the identical 51 shots and the regression recipes are held fixed, old geometry scores **11.92** carry MAE and new geometry **14.10**. The expanded training set helps the published model. Improved point localization alone does not establish better launch-speed or depth estimates. These two parameters can compensate for one another on a short monocular track. The 80 ms nested experiment gave 14.34 carry MAE over the expanded cohort. A rejected variant that preferred previously linked native centroids gave 16.63. The adopted 150 ms native-centroid fit gave 12.26. These comparisons are exploratory after repeated archive development.

New carry MAE by held-out golfer is 5.81 yards for Sid (15), 9.69 for Eduardo (16), 14.10 for Andrew (8), 14.47 for Rohan (9), and 21.64 for Lucas (11). Lucas 04 has close reference-point agreement but only 26 yards of recorded carry. Checking the shot-to-radar alignment and adding independent launch-speed or camera-scale measurements would help distinguish causes. The current evidence does not establish a mislabeled shot.

## Reproduction

Run from the project root, in this order.

```sh
.venv/bin/python scripts/track_projective_ball.py
.venv/bin/python scripts/benchmark_projective_ball.py
.venv/bin/python scripts/build_research_viewer.py
.venv/bin/python scripts/cache_carry_explanations.py
.venv/bin/python -m unittest discover -s tests
```

The frozen before snapshot, point errors, fold recipes, all 11 target errors, per-shot predictions and coverage audit are in `experiments/projective_ball_v1/`. Frame-level evidence is in `data/processed/projective_ball/`.
