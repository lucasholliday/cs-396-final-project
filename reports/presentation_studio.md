# Swing Lab presentation

Run `.venv/bin/python scripts/app_server.py` from the project root and open **http://localhost:8000**. The FastAPI server binds to loopback. The existing research viewer is a separate entry point. The studio reads its built archive payload and serves individual clips from the local pose cache.

## Presenting the five tabs

- **At the Range** opens with the selected golfer at address. Replay the swing and flight, change cameras or inspect the delivery arc and plane under **Camera & layers**. The plane passes through three reconstructed clubhead positions during the final quarter-second. The PiP can be moved or collapsed.
- **Sky-View Map** compares signed lateral displacement and downrange distance in yards. Hover near a point or connecting line to reveal the curved flight. Select a shot to carry it into the range or coach. All 72 labeled shots are included. The three missing current-model endpoint pairs use the earlier video-plus-watch structured joint LOGO predictions. The KPI tooltip identifies their source.
- **AI Swing Coach** uses the recorded clip, a six-frame checkpoint selector and locally cached club and impact observations. Play to the next checkpoint or inspect individual review frames. The practice plan includes a linked drill. Reviewed and automatically estimated departures are labeled in the impact card.
- **Live Net Demo** accepts MOV and MP4. Use a portrait, down-the-line view with the ball in the lower part of the frame. A window start can be selected for a longer recording. Outputs persist atomically under data/processed/studio_live. The two CSV slots store attachments for the new shot. Camera inference uses a five-fold geometry ensemble fitted to the archived primary cohort. Without a usable launch track, the app uses the saved body-video reference models if the pose coverage allows it. Both paths lack validation on independent net recordings. The original raw directories are never write targets.
- **Models & Sensors** reports within-study winners by MAE, median error, fold training-mean baseline, reduction and cohort size. Click any target to see how its leading inputs ranked by change in held-out MAE after within-golfer shuffling. Study selection is retrospective. The archive tables use different cohorts and are separate from the new live ensemble. IMU face rotation is a proxy; the coach receives an actual face-to-path value only if supplied by its source.

## Reproduction and checks

The workspace needs ffmpeg, ffprobe, the existing MediaPipe task, PoseFormerV2 vendor code and checkpoint, and the archived research assets. Backend dependencies are in requirements.txt.

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/freeze_studio_models.py
.venv/bin/python scripts/studio_feature_ranks.py
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python scripts/app_server.py
```

The native smoke test uploaded a 3.5-second excerpt from Sid 01 through the FastAPI multipart endpoint with a watch CSV. It generated 105 skeleton frames, a 33-point ball candidate, image-space continuation and a selectable live shot without TrackMan truth. Carry was 34.8 yd versus the archive label of 126 yd. The API/cache tests mock the Gemini SDK. Real remote video generation was not exercised. The presentation browser checks use a separate headless Chrome profile.

### Club-focused film review

The reference folder contains a narrated demonstration of a shaft-to-shoulder corridor, a phase-by-phase Koivun breakdown and a swing-coach app demonstration. The local coach adopts the fixed two-line guide, changing marks at each checkpoint, and on-golfer callouts. Coaching consumes visible club segments and a head comparison at delivery. Wrist positions help locate time in the clip; shoulder position anchors the upper guide. The coaching packet excludes derived body metrics, IMU metrics and predicted shot outcomes.

The address guide, reviewed shaft marks and coach-only frame corrections live in `annotations/coach_address_guides.json`. The two address rays start at the hosel and toe. The lower ray follows the address shaft and the upper ray passes through the right shoulder of these right-handed golfers. The reviewed shaft shows only the segment visible in the image. Separate dashed moving proposals require a compatible native contrast direction and a neighboring image segment. These guides support a down-the-line comparison; crossing a guide by itself does not establish a swing fault.

The zoomed player, frame scrubber, clean view, fullscreen and mobile checkpoint selector use the same video coordinates as the annotations. Each practice plan links back to relevant review frames, sets a rehearsal and a three-ball test, and includes instructor demonstrations. Live uploads without reviewed club marks fall back to film inspection and the available impact head evidence.

Choose **Play breakdown** for a sequence of held frames with one diagram at a time. Within a checkpoint, the named topic buttons select the same drawing and commentary manually. Green joint lines indicate the visible limb, the blue corridor shows the opening club reference, and dashed posture/head marks refer to address. Scrubbing away from the checkpoint clears the drawing. Practice instructions and links appear on the practice plan.
