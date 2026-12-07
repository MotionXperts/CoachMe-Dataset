# CoachMe Dataset: raw HybrIK output for figure skating (SMPL and camera parameters)

The released figure-skating skeletons (22 SMPL joints per frame, 66 numbers) were taken from the output of HybrIK. This folder holds the SMPL parameters and camera parameters from the same HybrIK run, so that you can recover the full pose, project it back onto the image, or use your own SMPL tools.

Only figure skating is covered. The two boxing parts come without parameters (see "Boxing parts" below).

## Coverage (figure skating)

| Content | Count | Difference from the released skeletons |
|---|---|---|
| Train and test clips | 351 clips from 217 videos | bit-identical (max difference 0.0) |
| Standard motions (Single_Axel, Double_Axel, Loop, Lutz) | 4 | bit-identical |

## Files

```
README_SMPL_CAM.md
figure_skating/
  hybrik_raw_train_1.npz    first half of the training videos (about 32 MB)
  hybrik_raw_train_2.npz    second half of the training videos (about 24 MB)
  hybrik_raw_test.npz       test videos (about 13 MB)
  standard_hybrik_raw.npz   the 4 standard motions (about 0.6 MB)
  index.json                maps each clip to its source video, file and frame range, with verification errors
```

The training set is split into two files only to keep each file under 50 MB. Videos were sorted by id and cut in half; all clips of one video are in the same file.

Keys in the `.npz` files are `<source key>__<field>`, for example `468401272673533989__betas`. The source key is the video id in the clip files and the standard name (`Lutz` and so on) in the standards file. When one video gives several clips, the clips share one set of parameters, so parameters are stored per video (217) rather than per clip (351).

`index.json` has `clips`, one entry per clip in the order of the released files (train, then test), and `standards`, one entry per standard motion. Fields:

- `clip`: the `video_name` in the released files
- `split`: `train`, `test`, or `standard`
- `source_key`: the source key in the npz file
- `file`: the npz file that holds this source key
- `frame_start`, `frame_end`: the source frame range of the clip, start-inclusive and end-exclusive. Every clip covers its whole source video (0 to T); the released skeletons were not cut further.
- `num_frames`: T
- `max_err_stored_joints`, `mean_err_stored_joints`: max and mean absolute difference between the released skeleton and the first 22 joints of `joints24`
- `max_err_smpl_recompute`, `mean_err_smpl_recompute`: max and mean absolute difference between the released skeleton and the joints recomputed with SMPL from the rotation matrices and betas
- `has_params`: whether the clip has parameters (true for all figure-skating clips)

## Fields

The first dimension of every field is the number of frames T, equal to T of the released skeleton. All fields are float32 except `image_hw`, which is int32.

| Field | Shape | Meaning |
|---|---|---|
| `pose_rotmat` | (T, 24, 3, 3) | Rotation matrices of the 24 SMPL joints. Joint 0 is the pelvis (global orientation relative to the camera); the others are relative to their parent joint. This is HybrIK's `pred_thetas`. |
| `pose_axis_angle` | (T, 24, 3) | The same rotations as axis-angle vectors, for SMPL code that expects them. Computed from `pose_rotmat`, not stored by HybrIK. |
| `betas` | (T, 10) | SMPL shape parameters (neutral body model), estimated per frame and not averaged over frames. |
| `phi` | (T, 23, 2) | HybrIK's predicted twist angle per joint (cos, sin), used by its inverse kinematics. Rarely needed. |
| `joints24` | (T, 24, 3) | The 24 SMPL joints from HybrIK (`pred_xyz_24_struct`). The released skeleton is its first 22 joints. Pelvis at the origin. |
| `joints29` | (T, 29, 3) | The 29 joints predicted by the network (24 SMPL joints plus 5 extremities). Pelvis at the origin, same unit as `joints24`. |
| `uvd29` | (T, 29, 3) | The 29 joints as 2D position in the crop plus depth (direct network output). u and v are in units of the crop width with the crop center as origin; d is depth. |
| `scores29` | (T, 29) | Confidence of each of the 29 joints. |
| `cam_scale` | (T,) | HybrIK's predicted weak-perspective camera scale (`pred_camera` in its output). |
| `transl` | (T, 3) | Pelvis position in the camera frame, in meters. |
| `cam_root` | (T, 3) | `pred_cam_root` in HybrIK's output. Identical to `transl` in every figure-skating file. |
| `transl_camsys` | (T, 3) | `transl × 256 / bbox width`, saved by the HybrIK demo script; `transl` expressed in the crop frame. Rarely needed. |
| `bbox_xyxy` | (T, 4) | The crop box HybrIK ran on, in image pixels `[x1, y1, x2, y2]`. This is the detection box enlarged to HybrIK's aspect ratio and scale (square), not the raw detector box. |
| `image_hw` | (T, 2) | Image height and width in pixels. |

Not included: HybrIK's `pred_xyz_17` (17 joints) and `img_path` (frame paths on the machine that ran it).

## Coordinate frame and units

- The frame is HybrIK's camera frame: x points to the image right, y points down, z points away from the camera.
- `joints24` and `joints29` are in meters divided by 2.2 (HybrIK's depth factor). The released skeletons keep this scale, so head to foot is about 0.6, not meters. Multiply by 2.2 for meters.
- `transl` and `cam_root` are in meters.
- The absolute joint positions in the camera frame, in meters, are `joints24 × 2.2 + transl` (add `transl` to every joint). The released skeletons put the pelvis at the origin and therefore carry no global position.

## Camera model

HybrIK uses a fixed pinhole camera. To project camera-frame coordinates in meters `(X, Y, Z)` onto the original image:

```
f = 1000 / 256 × (bbox_xyxy[2] - bbox_xyxy[0])   # focal length in pixels, changes with the crop width per frame
u = f × X / Z + image_width / 2
v = f × Y / Z + image_height / 2
```

The principal point is the image center. This is the camera the HybrIK demo uses to draw meshes (focal length 1000 for a 256-pixel crop). It is not a calibration of the real camera: the true focal length of the phone and lens distortion are not modeled.

We checked this projection against `uvd29`. For the 24 joints in all 217 videos, the per-video median distance between the projected position and the network's direct 2D output has a median of 1.6 pixels (95th percentile 3.3 pixels). The gap is expected, because `joints24` is solved by inverse kinematics while `uvd29` is predicted directly by the network.

## Recovering the released 22-joint skeleton

The simplest way is to take the stored joints:

```python
import json, numpy as np
index = json.load(open('figure_skating/index.json'))
clip = next(c for c in index['clips'] if c['clip'] == '468401272673533989_0')
raw = np.load('figure_skating/' + clip['file'])
key = clip['source_key']
skeleton = raw[f'{key}__joints24'][:, :22].reshape(-1, 66)
# identical to `coordinates` of video_name 468401272673533989_0 in figure_skating/train.pkl
```

To recompute from the SMPL parameters, use the SMPL layer from the HybrIK repository (`hybrik/models/layers/smpl/SMPL.py`) with the neutral model file `basicModel_neutral_lbs_10_207_0_v1.0.0.pkl`. The model file comes from the official SMPL site under its own license and is not included here.

```python
import numpy as np, torch
from hybrik.models.layers.smpl.SMPL import SMPL_layer

smpl_layer = SMPL_layer('model_files/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl',
                        h36m_jregressor=np.load('model_files/J_regressor_h36m.npy'),  # shipped with HybrIK; does not affect the 24 SMPL joints
                        dtype=torch.float32)

aa = raw[f'{key}__pose_axis_angle'].reshape(-1, 72)
out = smpl_layer(pose_axis_angle=torch.tensor(aa[:, 3:]),
                 betas=torch.tensor(raw[f'{key}__betas']),
                 global_orient=torch.tensor(aa[:, :3]),
                 transl=None, return_verts=False)       # with transl=None the pelvis is moved to the origin
skeleton = (out.joints / 2.2)[:, :22].reshape(-1, 66)   # first 22 of the 24 joints
```

This is how `max_err_smpl_recompute` was computed.

## Verification

Errors are absolute differences in the unit of the released skeletons (head to foot about 0.6).

- For all 351 clips and 4 standards, the released skeleton is bit-identical to the first 22 joints of `joints24` (max difference 0.0).
- Recomputed with SMPL from the rotation matrices and betas: 350 clips have a max difference below 7e-6, the 4 standards below 2e-6.
- One exception: clip `485958815259558181_0` (Lutz, train, 41 frames). Recomputed with torch 2.1.0, the max difference from the stored joints is 0.707 (the same in three runs); with torch 2.7.1 it is 1.6e-6. The largest rotation angle in this clip is 3.12 rad, close to π, so the cause may be numerical issues in the rotation-matrix to axis-angle conversion (not confirmed). The stored joints are the released skeleton; for this clip use `joints24`, not a recomputation.

Not verified: rendered meshes were not compared with the original videos; HybrIK's output does not record which config file and weights were used (the fields show it was a version with camera prediction); the camera model was only checked for consistency with `uvd29`, not against the real camera.

## Boxing parts

No SMPL or camera parameters are included for `boxing_v1_2023/` or `boxing_v2_2025/`.

## Known gaps (figure skating)

1. Clip `485958815259558181_0` does not recompute correctly from the rotation matrices with torch 2.1.0 (it does with torch 2.7.1; cause not confirmed, see above). Use `joints24`.
2. HybrIK's config file and weights were not recorded.
3. The camera is HybrIK's fixed pinhole model, not a calibration of the real camera, and has no lens distortion.
4. Figure-skating clips are skeletons of whole videos. The coach-marked error intervals (`gt_start_frame`, `gt_end_frame`) index frames of the video, which are the same frame indices as in this folder.
