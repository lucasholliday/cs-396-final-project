"""Build a self-contained local review UI from persisted research outputs; no service/upload."""
import json
import subprocess
from pathlib import Path
import pandas as pd
from viewer_payload import encode_display_data
from ball_continuation import forecast
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/research_viewer';out.mkdir(parents=True,exist_ok=True)
m=pd.read_csv(ROOT/'data/manifests/shot_manifest.csv')
labels=pd.read_csv(ROOT/'data/manifests/trackman_labels.csv').set_index('Shot ID')
results=ROOT/'experiments/projective_ball_v1'
predictions=pd.read_csv(results/'predictions.csv').set_index('shot_id',verify_integrity=True)
phase=pd.read_csv(ROOT/'annotations/phase_candidates.csv').set_index('shot_id')
inventory=pd.read_csv(ROOT/'data/manifests/file_inventory.csv').set_index('path')
intervals=pd.read_csv(ROOT/'annotations/impact_intervals.csv').set_index('shot_id')
reviewed_points=pd.read_csv(ROOT/'annotations/contact_ball_points.csv')
rows=[]
(out/'videos').mkdir(exist_ok=True)
for r in m.itertuples():
 source=ROOT/f'outputs/pose/{r.shot_id}_overlay.mp4'
 target=out/f'videos/{r.shot_id}_overlay.mp4'
 if not target.exists() or target.stat().st_mtime_ns<source.stat().st_mtime_ns:
  subprocess.run(['ffmpeg','-v','error','-i',str(source),'-an','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart','-y',str(target)],check=True,capture_output=True)
 p=json.loads((ROOT/f'data/processed/pose/{r.shot_id}.json').read_text())
 observations=json.loads((ROOT/f'data/processed/pose_observations/{r.shot_id}.json').read_text())
 native=json.loads((ROOT/f'outputs/native_review/{r.shot_id}.json').read_text())
 avatar=json.loads((ROOT/f'data/processed/avatar_motion/{r.shot_id}.json').read_text())
 separated_path=ROOT/f'data/processed/ball_club_v2/{r.shot_id}.json'
 separated=json.loads(separated_path.read_text()) if separated_path.exists() else None
 head_path=ROOT/f'outputs/native_club/{r.shot_id}.json'
 head_data=json.loads(head_path.read_text()) if head_path.exists() else {}
 head_track=head_data.get('observations',[])
 track=json.loads((ROOT/f'data/processed/projective_ball/{r.shot_id}.json').read_text())
 display_track=track['observations']
 used_primary=bool(display_track and track['geometry'] and pd.notna(r.club_peak_candidate_s) and r.shot_id in predictions.index)
 used_obs=track['model_points'] if used_primary else []
 used_count=len(used_obs)
 used_range=f"{used_obs[0]['frame']}–{used_obs[-1]['frame']}" if used_obs else None
 ball_rejection=None if display_track else 'No unambiguous projective departure'
 fallback_reason=None if used_primary else ('Aligned club IMU unavailable' if pd.isna(r.club_peak_candidate_s) else ball_rejection or 'Incomplete club features')
 separated_status='projective_departure' if display_track else 'withheld'
 values=predictions.loc[r.shot_id].to_dict() if used_primary else {k:None for k in predictions.columns}
 c_curve=float(labels.loc[r.shot_id,'Curve signed (ft; R+)']) if r.shot_id in labels.index and pd.notna(labels.loc[r.shot_id,'Curve signed (ft; R+)']) else None
 c_side=float(labels.loc[r.shot_id,'Carry side (ft; R+)']) if r.shot_id in labels.index and pd.notna(labels.loc[r.shot_id,'Carry side (ft; R+)']) else None
 c_height=float(labels.loc[r.shot_id,'Height (ft)']) if r.shot_id in labels.index and pd.notna(labels.loc[r.shot_id,'Height (ft)']) else None
 c_hang=float(labels.loc[r.shot_id,'Hang time (s)']) if r.shot_id in labels.index and pd.notna(labels.loc[r.shot_id,'Hang time (s)']) else None
 c_carry=float(labels.loc[r.shot_id,'Carry flat (yd)']) if r.shot_id in labels.index and pd.notna(labels.loc[r.shot_id,'Carry flat (yd)']) else None
 fc_flat=forecast(display_track,1100.,curve_ft=values['best_curve_ft'],carry_side_ft=values['best_carry_side_ft'],height_ft=values['best_height_ft'],hang_time_s=values['best_hang_time'],carry_yd=values['best_prediction']) if used_primary else None
 forecasts={str(y):fc_flat for y in [1000,1100,1200]}

 club_path=ROOT/f'data/processed/club_display/{r.shot_id}.json'
 club_display=json.loads(club_path.read_text()) if club_path.exists() else None
 fusion_path=ROOT/f'data/processed/club_fusion/{r.shot_id}.json'
 club_fusion=json.loads(fusion_path.read_text()) if fusion_path.exists() else None
 pf_path=ROOT/f'data/processed/poseformer_v2/{r.shot_id}.json'
 poseformer_v2=json.loads(pf_path.read_text()) if pf_path.exists() else None
 motion_path = ROOT/f'data/processed/range_club_motion/{r.shot_id}.json'
 motion = json.loads(motion_path.read_text()) if motion_path.exists() else None
 alternate = motion_path.with_stem(motion_path.stem+'_alternate')
 if motion and alternate.exists():
  alternate_motion=json.loads(alternate.read_text())
  motion['alternate']=alternate_motion['direction']
  motion['alternate_hand_offset']=alternate_motion.get('hand_offset')
 rows.append(dict(club_motion=motion,clubhead_frame_map=head_data.get('review_frame_map',[]),ball_forecasts=forecasts,clubhead_track=head_track,club_native=separated['club_frames'] if separated else [],ball_separation_status=separated_status,ball_rejection=ball_rejection,club_display=club_display,club_fusion=club_fusion,poseformer_v2=poseformer_v2,avatar_motion=avatar,native=native,ball_track=display_track,ball_motion_stop=None,reviewed_points=reviewed_points[reviewed_points.shot_id==r.shot_id][['playback_s','x','y']].to_dict('records'),departure_interval=intervals.loc[r.shot_id,['lower_s','upper_s','width_ms']].to_dict() if r.shot_id in intervals.index else None,observations=observations,id=r.shot_id,golfer=r.golfer,session=r.session,start=p['clip_start_playback_s'],fps=p['fps'],world=p['estimated_world_landmarks'],landmarks=p['landmarks'],
  carry=labels.loc[r.shot_id,'Carry flat (yd)'],
  total_actual=float(labels.loc[r.shot_id,'Total (yd)']) if r.shot_id in labels.index and pd.notna(labels.loc[r.shot_id,'Total (yd)']) else None,
  ball_angle_deg=track['geometry'].get('proj_angle'),
  launch_direction=labels.loc[r.shot_id,'Launch direction (deg; R+)'] if r.shot_id in labels.index else None,
  ball_speed=labels.loc[r.shot_id,'Ball speed (mph)'],launch=labels.loc[r.shot_id,'Launch angle (deg)'],
  curve_ft=c_curve,carry_side_ft=c_side,height_ft=c_height,hang_time_s=c_hang,
  **values,total_side_ft=labels.loc[r.shot_id,'Total side (ft; R+)'],
  model_frames=[o["frame"] for o in used_obs],launch_frames_used=used_count,launch_frames_range=used_range,
  used_primary_model=used_primary,fallback_reason=fallback_reason,
  club_available=bool(pd.notna(r.club_peak_candidate_s)),alignment_residual=r.club_watch_residual_s,
  workbook_row=int(r.workbook_row),
  gate_probability=None,assisted_prediction=None,gate_error=False,prediction=None,
  top=phase.loc[r.shot_id,'top_candidate_s'],top_status=phase.loc[r.shot_id,'top_status'],source=r.video_candidate,sha256=inventory.loc[r.video_candidate,'sha256']))
summary=pd.read_csv(results/'metrics.csv').query("cohort=='strict_after'").set_index('method')
cols=['Carry flat (yd)','Total (yd)','2D landing yd','2D rest yd']
summary_html=[f"<h3>Accepted shots with aligned club IMU · {int(summary.iloc[0].n)} labeled shots</h3>",
              summary[cols].T.rename(columns={'model':'Model (yd)','training_mean':'Training average (yd)'}).to_html(border=0,float_format=lambda v:f'{v:.2f}')]
payload=encode_display_data(rows)
template=(ROOT/'scripts/viewer_template.html').read_text().replace('__THREE__','/* '+(ROOT/'vendor/three/LICENSE').read_text()+' */\n'+(ROOT/'vendor/three/three.min.js').read_text()).replace('__SCENE__',(ROOT/'scripts/range_scene.js').read_text()).replace('__POSEFORMER_SCENE__',(ROOT/'scripts/poseformer_scene.js').read_text())
# The immutable notebook template predates strict abstention. Render its live labels
# from the current payload, while preserving the historical experiment sections.
start=template.index('  if (!hasRadar) {',template.index("const banner = $('strikeQualityBanner')"))
end=template.index("  $('ball').href",start)
template=template[:start]+"""  banner.textContent=current.used_primary_model
    ? current.launch_frames_used+' launch measurements · aligned club IMU'
    : 'Prediction withheld · '+current.fallback_reason;
"""+template[end:]
template=template.replace('Fallback Model Used','Prediction withheld').replace(
    "'Camera missed ball departure · prediction omitted'","current.fallback_reason")
template=template.replace('current.ball_track.filter(o => o.playback_s - t0 <= 0.150)',
                          'current.ball_track.filter(o => current.model_frames.includes(o.frame))')
start=template.index('<p>The 58-shot research cohort')
end=template.index('</p>',start)+4
template=template[:start]+'<p>Only shots with accepted launch geometry, aligned club IMU and a radar label enter these scores.</p>'+template[end:]
for old,new in [('Primary launch model (58)','Published predictions'),('Fallback model (14)','Withheld with radar label'),
                ('Camera tracked swings (73)','Accepted ball tracks'),('Camera missed swings (3)','No accepted track')]:
 template=template.replace(old,new)
template=template.replace('<option value="assisted">Reviewed ball pilot (31)</option>','')
(out/'index.html').write_text(template.replace('__DATA__',payload).replace('__ROLLOUT_SUMMARY__',''.join(summary_html)))
print('Built local viewer for',len(rows),'shots:',out/'index.html')
