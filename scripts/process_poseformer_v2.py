"""Run PoseFormerV2 (CVPR 2023) frequency-domain spatio-temporal 3D pose lifting on all 76 golf swing clips.
Saves 17-joint 3D kinematic skeletons and attached golf club trajectories for 3D visualization.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from studio_shaft import shaft

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'vendor/PoseFormerV2'))
from common.model_poseformer import PoseTransformerV2
from common.camera import normalize_screen_coordinates

H36M_JOINTS = [
    'Pelvis', 'R_Hip', 'R_Knee', 'R_Ankle',
    'L_Hip', 'L_Knee', 'L_Ankle',
    'Spine', 'Thorax', 'Nose', 'Head',
    'L_Shoulder', 'L_Elbow', 'L_Wrist',
    'R_Shoulder', 'R_Elbow', 'R_Wrist'
]

BONES_17 = [
    (0, 1), (1, 2), (2, 3),      # Right leg
    (0, 4), (4, 5), (5, 6),      # Left leg
    (0, 7), (7, 8), (8, 9), (9, 10), # Spine, thorax, neck, head
    (8, 11), (11, 12), (12, 13), # Left arm
    (8, 14), (14, 15), (15, 16)  # Right arm
]

def load_poseformer_model():
    args = argparse.Namespace()
    args.layers, args.channel, args.d_hid, args.frames = 4, 512, 1024, 27
    args.pad = (args.frames - 1) // 2
    args.n_joints, args.out_joints = 17, 17
    args.number_of_kept_frames, args.number_of_kept_coeffs = 3, 3
    args.embed_dim_ratio = 32
    args.depth = 4

    model = PoseTransformerV2(
        num_frame=27, num_joints=17, in_chans=2,
        num_heads=8, mlp_ratio=2., qkv_bias=True,
        drop_path_rate=0, args=args
    )
    chk_path = ROOT / 'vendor/PoseFormerV2/checkpoint/poseformerv2_27_f3_n3.bin'
    chk = torch.load(chk_path, map_location='cpu', weights_only=False)
    state_dict = chk.get('model_pos', chk.get('model', chk))
    new_state_dict = {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict, strict=True)
    model.eval()
    return model

def mediapipe_to_h36m_2d(landmarks, width=1080, height=1920):
    kps2d_px = landmarks[:, :, :2] * np.array([width, height])
    kps2d_norm = normalize_screen_coordinates(kps2d_px, width, height)

    n_frames = len(landmarks)
    h36m = np.zeros((n_frames, 17, 2), dtype=np.float32)
    h36m[:, 0] = (kps2d_norm[:, 23] + kps2d_norm[:, 24]) / 2  # Pelvis
    h36m[:, 1] = kps2d_norm[:, 24]  # R_Hip
    h36m[:, 2] = kps2d_norm[:, 26]  # R_Knee
    h36m[:, 3] = kps2d_norm[:, 28]  # R_Ankle
    h36m[:, 4] = kps2d_norm[:, 23]  # L_Hip
    h36m[:, 5] = kps2d_norm[:, 25]  # L_Knee
    h36m[:, 6] = kps2d_norm[:, 27]  # L_Ankle
    thorax = (kps2d_norm[:, 11] + kps2d_norm[:, 12]) / 2
    h36m[:, 8] = thorax  # Thorax
    h36m[:, 7] = (h36m[:, 0] + thorax) / 2  # Spine
    h36m[:, 9] = kps2d_norm[:, 0]   # Nose
    h36m[:, 10] = (kps2d_norm[:, 7] + kps2d_norm[:, 8]) / 2  # Head
    h36m[:, 11] = kps2d_norm[:, 11] # L_Shoulder
    h36m[:, 12] = kps2d_norm[:, 13] # L_Elbow
    h36m[:, 13] = kps2d_norm[:, 15] # L_Wrist
    h36m[:, 14] = kps2d_norm[:, 12] # R_Shoulder
    h36m[:, 15] = kps2d_norm[:, 14] # R_Elbow
    h36m[:, 16] = kps2d_norm[:, 16] # R_Wrist

    # Impute any missing/NaN with linear interp
    for j in range(17):
        for c in range(2):
            vals = h36m[:, j, c]
            valid = np.isfinite(vals)
            if not np.all(valid) and np.any(valid):
                idx = np.flatnonzero(valid)
                vals[~valid] = np.interp(np.flatnonzero(~valid), idx, vals[idx])
            elif not np.any(valid):
                vals[:] = 0.0
            h36m[:, j, c] = vals

    return h36m

def process_all_shots():
    out_dir = ROOT / 'data/processed/poseformer_v2'
    out_dir.mkdir(parents=True, exist_ok=True)

    pose_dir = ROOT / 'data/processed/pose'
    pose_files = sorted(pose_dir.glob('*.json'))
    print(f'Found {len(pose_files)} pose records to process with PoseFormerV2...')

    model = load_poseformer_model()

    pad = 13  # (27 - 1) // 2
    count = 0

    for path in pose_files:
        sid = path.stem
        pose_data = json.loads(path.read_text())
        landmarks = np.array(pose_data.get('landmarks', []))
        if len(landmarks) == 0:
            continue

        fps = float(pose_data.get('fps', 30.0))
        h36m_2d = mediapipe_to_h36m_2d(landmarks)

        # Pad sequence for 27-frame window
        padded = np.pad(h36m_2d, ((pad, pad), (0, 0), (0, 0)), mode='edge')
        windows = []
        for i in range(len(h36m_2d)):
            windows.append(padded[i:i + 27])
        windows_t = torch.tensor(np.array(windows), dtype=torch.float32)

        with torch.no_grad():
            out3d_t = model(windows_t)  # (N, 1, 17, 3)

        out3d = out3d_t.squeeze(1).numpy().astype(float)  # (105, 17, 3)

        grip_positions = out3d[:, [13, 16]].mean(axis=1)
        wrist_speeds = np.r_[0., np.linalg.norm(np.diff(grip_positions, axis=0), axis=1) * fps].round(2).tolist()

        # Kinematic angles across swing
        # Thorax tilt (angle between shoulder line and horizontal)
        shoulder_diff = out3d[:, 11] - out3d[:, 14]
        thorax_tilt = np.degrees(np.arctan2(shoulder_diff[:, 1], np.hypot(shoulder_diff[:, 0], shoulder_diff[:, 2])))

        # Hip tilt
        hip_diff = out3d[:, 4] - out3d[:, 1]
        hip_tilt = np.degrees(np.arctan2(hip_diff[:, 1], np.hypot(hip_diff[:, 0], hip_diff[:, 2])))

        result = {
            'shot_id': sid,
            'fps': fps,
            'num_frames': len(out3d),
            'joints_17_names': H36M_JOINTS,
            'bones_17': BONES_17,
            'skeleton_3d': out3d.round(4).tolist(),
            'grip_3d': [list(np.round(g, 4)) for g in grip_positions],
            **shaft(sid, pose_data, out3d),
            'wrist_speeds_mps': wrist_speeds,
            'peak_wrist_speed_mps': float(max(wrist_speeds)),
            'thorax_tilt_deg': [round(float(t), 1) for t in thorax_tilt],
            'hip_tilt_deg': [round(float(t), 1) for t in hip_tilt],
            'model_architecture': 'PoseFormerV2 (CVPR 2023)',
            'frequency_domain': 'DCT Receptive Field = 27 frames (f=3, n=3)',
        }

        (out_dir / f'{sid}.json').write_text(json.dumps(result, indent=2))
        count += 1
        if count % 15 == 0 or count == len(pose_files):
            print(f'Processed {count}/{len(pose_files)} shots with PoseFormerV2...')

    print(f'Done! Successfully saved {count} PoseFormerV2 3D skeleton models in data/processed/poseformer_v2/')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh-shaft', action='store_true', help='Reuse cached 3D joints')
    if parser.parse_args().refresh_shaft:
        for path in sorted((ROOT/'data/processed/poseformer_v2').glob('*.json')):
            result = json.loads(path.read_text())
            pose = json.loads((ROOT/'data/processed/pose'/path.name).read_text())
            result.update(shaft(path.stem, pose, np.asarray(result['skeleton_3d'])))
            result.pop('has_club_imu_sync', None)
            result.pop('jitter_reduction_pct', None)
            path.write_text(json.dumps(result, indent=2))
    else:
        process_all_shots()
