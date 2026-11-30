# Pose and club tracking decision

Use MediaPipe Full with temporal facing correction for the range avatar. Use native-video shaft evidence for the club and a continuous 3D reconstruction across gaps. The archived 76-shot viewer uses both changes. The existing new-recording importer also uses the facing correction. The native shaft batch currently depends on the research clips’ source timestamps and portrait-camera setup.

## Why the legs appeared to switch

Andrew 08 holds his finish while the previous reconstruction rotates his hips by 175° in a single pose frame. The shoulders reverse with the hips even though both hips retain nearly 100% visibility. Lucas 12 has repeated reversals. The video shows the golfer's back throughout both examples. [Andrew 08 with before/after headings](../experiments/pose_identity_v1/andrew_facing.png) · [Six reviewed sequences](../experiments/pose_identity_v1/facing_review.jpg)

The released correction evaluates both anatomical assignments for the hip and shoulder lines across the clip. It penalizes abrupt changes of heading, switching sides, and prolonged disagreement with the original detections. Only a reversal accompanied by a large measured turn can trigger a repair. Short glitches bounded by consistent headings use their surrounding orientation. This preserves the original pair centers and individual segment lengths. The display cache records the repaired frames and inferred joints.

| Facing check | Previous avatar | Released avatar |
|---|---:|---:|
| One-frame hip heading changes of at least 60°, across 76 clips | 31 | 3 |
| Largest one-frame hip heading change | 175.2° | 82.6° |
| Correct facing on 18 frames chosen for suspected reversals | 11/18 | 18/18 |
| Correct facing on ordinary follow-through frames from other clips | 38/43 | 39/43 |
| Correct ankle ordering on all 48 reviewed follow-through frames | 43/48 | 43/48 |

Heading is the horizontal angle of the directed left-to-right hip line. The count requires at least 0.05 pose units of horizontal separation on both frames. It measures discontinuity, not anatomical truth. The visual checks use a single reviewer's reading of original footage. The 18 targeted frames concentrate known failures. The correction touched hips or shoulders on 108 of 7,980 frames across 25 shots. Three large steps remain, one each on Andrew 04, Lucas 11 and Sid 09. Some crossed or overlapping ankles remain ambiguous. A separate check of projected shoe centers after grounding correctly orders 28/36 on the initial cohort, both before and after. The shoe pivot adds another approximation between the reconstructed joints and the final mesh.

## Estimator comparison

The first comparison uses 12 swings covering five golfers and six sessions, with independently reviewed ball-departure intervals. Frames were selected 0.5 playback seconds before departure and 0.20, 0.55 and 0.90 seconds after it. Six additional swings supplied 24 fixed-time frames including 12 follow-throughs. Ankle marks were placed on video contact sheets without prediction overlays. The direction from the right ankle to the left ankle was scored against the manual direction in the camera plane. The absolute point-error check uses 216 × 384 review-image pixels.

| Reconstructed skeleton | First 36 follow-throughs | Additional 12 |
|---|---:|---:|
| Full through the original avatar pipeline | 31/36 | 12/12 |
| Full plus the released facing correction | 31/36 | 12/12 |
| Heavy through the original avatar pipeline | 33/36 | 11/12 |
| PoseFormerV2 using Gemini's cached checkpoint outputs | 31/36 | 11/12 |
| Full with stronger 2D leg-position guidance | 33/36 | 10/12 |

Heavy detected ankles more precisely in the first image comparison, averaging 6.03 px per ankle after impact, versus 6.94 px for Full. Apple's independent Vision detector scored 33/36 and 6.83 px on these same frames. It was evaluated as a 2D detector. Heavy gained one correct 3D-rig assignment overall. The sample is too small to justify changing the underlying detector or the existing feature pipeline on that basis. The stronger leg guidance and a planted-foot reassignment rule stayed experimental.

Gemini's implementation loads a genuine 27-frame PoseFormerV2 checkpoint and lifts the existing MediaPipe image detections to 17 estimated joints. The upstream demo also averages mirrored and unmirrored predictions. This assessment used Gemini's actual cached outputs. The comparison does not establish the best possible configuration of the upstream model. Its ankle motion was smoother, and its occasional incorrect limb assignments still mattered. Using it as an auxiliary direction reference for local repairs recovered 15/18 targeted facing labels. Whole-clip assignment using Full alone recovered 18/18. [PoseFormerV2 implementation](https://github.com/QitaoZhao/PoseFormerV2) · [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) · [Apple Vision](https://developer.apple.com/documentation/vision/vndetecthumanbodyposerequest)

## Club tracking

The detector searches for narrow, signed lines radiating from the image-space grip. It measures contrast on both sides, compares competing directions, and requires agreement on at least three nearby native frames. Accepted directions enter the range solver as a camera-plane angular constraint. The solver estimates depth, maintains motion continuity and avoids the approximate body volumes. Reviewed or optically followed clubheads take priority where available. The 2D overlay draws a dashed segment for a direction-only observation and a solid segment for an assisted grip-to-head estimate.

Across the archive, 22,816 of 42,367 native frames supplied a corroborated direction (53.9%). This is detection coverage. A range shaft continues to animate across the remaining frames. A direction alone gives neither the exact endpoint nor calibrated clubhead speed. The studio now reports the evidence source in place of the old wrist-speed multiplier, uses the shared timestamped reconstruction, and omits the hard-coded jitter-reduction percentages and fixed 65%-of-clip impact assumption.

| Absolute direction error of the club held by the range avatar | Median before | Median after | Within 10° before | Within 10° after |
|---|---:|---:|---:|---:|
| Six development swings, 22 visible-shaft frames | 71.3° | 7.0° | 2/22 | 14/22 |
| Six additional swings, 23 visible-shaft frames | 69.1° | 7.5° | 6/23 | 13/23 |
| Lucas 02, 18 native review frames | 62.1° | 2.8° | 7/18 | 15/18 |

The direction goes from grip toward clubhead, so a backward shaft scores a 180° error. The comparison samples the actual animated grip and clubhead at the review time. The additional cohort uses the same six sessions and different shots. One foreshortened frame was excluded before scoring. These are selected frames with readable shafts, including address and finish. Fast impact frames are underrepresented. The six-swing confirmation mean fell from 69.9° to 31.9°, with a 179° miss on Rohan session 2 shot 05, frame 92. Lucas 02 uses five previously reviewed optical-flow seeds. Across the other 13 Lucas frames, its median fell from 69.3° to 3.0°. Sid 01 already uses reviewed shaft anchors and is unsuitable as an independent test. Giving those anchors priority reduced its median rendered error from 6.8° to 3.0° (13/23 to 20/23 within 10°).

Scene-graph checks passed on 7,980 poses. The 31,692 subframe samples had a maximum shaft turn of 13.9° per 1/120 playback second. In 38 samples the shaft intersected an approximate head, torso or pelvis volume. These tests use the actual scene geometry without a WebGL browser. All 49 unit tests passed.

The next high-value review set is consecutive native frames around delivery and impact, with signed shaft direction, visible clubhead position and explicit occlusion labels. Include the wrong-end cases on Rohan and Eduardo. Metric clubhead speed and true 3D depth would require geometry and independent reference measurements. This work changed the displays and tracking only. Carry and landing predictions were not retrained or scored.

## Reproduction

Run from the project root with the existing Python environment and cached source clips. Heavy checkpoint SHA-256 is `64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b`. The review marks, estimator results, shaft directions, before/after predictions and image sheets are in [the experiment directory](../experiments/pose_identity_v1/).

```sh
curl -L --fail https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task -o /tmp/swing-pose-heavy.task
.venv/bin/python scripts/pose_identity_pilot.py /tmp/swing-pose-heavy.task
.venv/bin/python scripts/export_reviewed_pose_frames.py /tmp/swing-vision-frames
swift -module-cache-path /tmp/swing-swift-modules scripts/score_vision_ankles.swift /tmp/swing-vision-frames
.venv/bin/python scripts/score_pose_identity.py
.venv/bin/python scripts/confirm_pose_identity.py
.venv/bin/python scripts/score_heavy_rig.py
.venv/bin/python scripts/score_pose_turns.py
.venv/bin/python scripts/score_facing.py
.venv/bin/python scripts/check_released_pose.py
.venv/bin/python scripts/plot_facing_review.py
.venv/bin/python scripts/shaft_radial_pilot.py
.venv/bin/python scripts/track_shaft_contrast.py
.venv/bin/python scripts/avatar_motion.py
.venv/bin/python scripts/build_research_viewer.py
node scripts/sample_range_club.js
.venv/bin/python scripts/club_confirmation_baseline.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/smooth_range_club.py
.venv/bin/python scripts/process_poseformer_v2.py --refresh-shaft
.venv/bin/python scripts/build_research_viewer.py
node scripts/sample_reviewed_club.js
.venv/bin/python scripts/score_club_identity.py
node scripts/sample_range_club.js --check
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/smooth_range_club.py --check
node scripts/verify_range_scene.js
.venv/bin/python -m unittest discover -s tests -q
```
