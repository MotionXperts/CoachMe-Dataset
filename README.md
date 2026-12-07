# CoachMe Dataset

This dataset pairs 3D skeleton sequences of learners with the instructions a coach gave them. It has three parts:

| Folder | Sport | Recorded | Learners | Clips (train / test) | Coach sentences per clip |
|---|---|---|---|---|---|
| `figure_skating/` | Figure skating jumps | unknown | 1 | 287 / 64 | 1 |
| `boxing_v1_2023/` | Boxing, jab and cross | July 2023 | 10 | 163 / 41 | 3 |
| `boxing_v2_2025/` | Boxing, six punch types | 18 March 2025 | 1 | 112 / 28 (plus 4 unlabeled) | 1 |

The first two parts are the data used in the CoachMe paper (ACL 2025). The same clips were published earlier in the `dataset/` folder of the GitHub repository `MotionXperts/MotionExpert` for training. This package is the raw version of them: skeletons and the coach's words, without the alignment results and sequence lengths that the paper's pipeline added. Align and resample the motions yourself. The third part was recorded after the paper and is released here for the first time.

No videos are included. Only skeletons and text.

There is no separate validation set in any part. If you need one, hold out part of the training set.

Version: 1.0 (December 2026).

For figure skating, the HybrIK outputs the skeletons were taken from (SMPL parameters and camera parameters) are in `hybrik_raw/`; see `hybrik_raw/README_SMPL_CAM.md`. The two boxing parts have no such parameters (see below).

## Which files need PyTorch

The `.pkl` files in `figure_skating/` and `boxing_v1_2023/` store the skeletons as `torch.Tensor`, so `pickle.load` needs PyTorch installed (`pip install torch`; tested with PyTorch 2.5.1, and any recent version should work). They were kept unchanged on purpose. Everything in `boxing_v2_2025/` is NumPy (`.npz`) or JSON and needs no PyTorch. The `.json` files in all folders hold the text only and can be read with any JSON reader.

`tools/load_example.py` reads all three parts, checks that they are consistent, and can draw a stick figure:

```
python tools/load_example.py                 # summary and checks
python tools/load_example.py --plot clip.png # also save a 4-frame stick figure
```

Without PyTorch it skips the two `.pkl` parts and still reads `boxing_v2_2025/`.

## Skeleton format (all three parts)

Figure skating and boxing 2023: estimated from video with HybrIK. Boxing 2025: only the 22 joint coordinates were kept; no SMPL or camera parameters. Each frame has 22 SMPL joints with x, y, z, stored flat as 66 numbers (`reshape(T, 22, 3)` to get joints). The joint order is:

```
0 pelvis  1 left_hip  2 right_hip  3 spine1  4 left_knee  5 right_knee  6 spine2
7 left_ankle  8 right_ankle  9 spine3  10 left_foot  11 right_foot  12 neck
13 left_collar  14 right_collar  15 head  16 left_shoulder  17 right_shoulder
18 left_elbow  19 right_elbow  20 left_wrist  21 right_wrist
```

The pelvis is at the origin in every frame, so the skeletons carry no global translation. For figure skating, the pelvis position in the camera frame is `transl` (meters) in `hybrik_raw/`. The axes follow HybrIK's camera frame for the view the skeleton came from: x points to the image right, y points down (the head has a smaller y than the feet), z points away from the camera. The scale is HybrIK's output scale and was not converted to meters: head to foot is about 0.5 to 0.6 units in all three parts.

Data types: the figure-skating clips and standards are float64; both boxing parts are float32.

Frame rates: figure skating is 30 fps, both boxing parts are 60 fps. The 2025 videos measure 59.9 fps; use 60 unless you need sub-percent timing. The 2025 standard motions are 24 fps (see below). The frame rate of the standards of the two paper sets was not recorded.

All frame intervals in this dataset are start-inclusive and end-exclusive (`end - start` equals the stored length).

For figure skating, the 22 joints are the first 22 of the 24 SMPL joints that HybrIK outputs as `pred_xyz_24_struct`. The same HybrIK output also contains the SMPL pose (rotation matrices), shape (betas), the predicted camera, the crop box and the image size. These are released in `hybrik_raw/figure_skating/`, aligned clip by clip with the skeletons. Units: the skeleton is in meters divided by 2.2 (HybrIK's depth factor); multiply by 2.2 for meters.

## Standard motions

Each part has one standard (reference) motion per motion type. CoachMe compares a learner's motion with the standard of the same type. A clip is matched to its standard by its motion type:

- `figure_skating/standard.pkl`: a list of dicts with only `video_name` and `coordinates` (a `torch.Tensor` of shape (T, 66)), 4 entries whose `video_name` is `Single_Axel`, `Double_Axel`, `Loop`, `Lutz`. A clip uses the entry whose `video_name` equals its `motion_type`.
- `boxing_v1_2023/standard.pkl`: 2 entries, `Jab` and `Cross`, matched the same way.
- `boxing_v2_2025/standard.npz`: 6 arrays `std_1` to `std_6`, one per punch type (`std_1` Jab, `std_2` Cross, `std_3` Lead Hook, `std_4` Rear Hook, `std_5` Lead Uppercut, `std_6` Rear Uppercut). Each clip's `standard` field in `annotations.json` names its array. `standard.json` lists the same mapping.

Sources of the four figure skating standards (identified by the dataset authors in December 2026; for the other standards no source was recorded):

| `video_name` | Jump actually performed | Source |
|---|---|---|
| `Single_Axel` | single Axel | a private video, no public link |
| `Double_Axel` | double Axel | https://www.youtube.com/watch?v=u6f2poAAF94 |
| `Loop` | double Loop | https://www.instagram.com/reels/C6ruor7SOgb/ |
| `Lutz` | double Lutz | a private video, no public link |

How they were chosen: for the two paper sets, the paper states that the reference videos were coaching videos checked by a professional coach. Outside the four skating sources above, no links were kept with the data. For the 2025 set, the six standards are one person performing each punch, filmed separately from the learner recording (a phone video at 30 fps, re-encoded to 24 fps before pose estimation). We have no record of who performed them or how they were checked. The standards keep their own frame rate, which differs from the learner clips (24 fps against 60 fps), so resample if your method needs equal rates.

## figure_skating/

Four jumps (Single Axel, Double Axel, Loop, Lutz) by one skater, annotated by one coach.

- `train.pkl`, `test.pkl`: lists of records. Each record is one error interval that the coach marked in one jump video, with the coach's sentence for it. The skeleton is the whole jump video, not a cut-out of the interval. A video in which the coach marked several intervals therefore gives several records, and they all carry the same skeleton (85 of the 177 training videos have more than one). The suffix of `video_name` (`<video id>_<k>`) is the k-th interval of that video.
- `standard.pkl`: the four standard motions.
- `train.json`, `test.json`: the same records without skeletons.

Fields per clip:

| Field | Meaning |
|---|---|
| `video_name` | `<video id>_<interval index>` |
| `motion_type` | jump type, also the name of its standard |
| `coordinates` | skeleton of the whole jump video, `torch.Tensor` of shape (T, 66); the same for all records of one video |
| `labels` | the coach's sentence (one) |
| `augmented_labels` | five rewrites of the coach sentence by GPT-4o |
| `gt_start_frame`, `gt_end_frame` | the coach-marked error interval, in frames of `coordinates`, start-inclusive and end-exclusive; different for each record of one video |

Split: by video, about 4:1. All intervals of one video are on the same side. Train has 287 clips from 177 videos (Lutz 113, Single Axel 64, Loop 60, Double Axel 50). Test has 64 clips from 40 videos.

Differences from the paper: Table 1 of the paper lists 449 training clips for "FS (GT clips)", and Appendix A.1 mentions 292 training videos. The files have 287 training clips from 177 videos. The test numbers (64 clips, 40 videos) and the 177 training videos match the paper. The files are what the released models were trained on; please count from the files.

The coach wrote the sentences in English, and they contain typos kept as written, for example "Aira" for "air" and "Alex" for "Axel". In a few GPT-4o rewrites "Aira" was taken as a name ("Aira, your ankles ..."). These are not names of people.

The coach's sentence for `485956853852012791_0` (train) is a remark about the video rather than coaching ("Sorry, this video have some problems, She do lutz jump but in the Up side way."), and its GPT-4o rewrites follow it ("Apologies, there are some issues with the video ..."). It is kept as in the paper's data; you may want to exclude it. Clip `485956970453663973_0` (train) has four `augmented_labels` instead of five.

## boxing_v1_2023/

Ten beginners (numbered 0 to 9) throwing jabs and crosses, recorded in July 2023 with four cameras. Each clip uses one camera view and is trimmed to the punch (32 to 96 frames).

- `train.pkl`, `test.pkl`, `standard.pkl`, `train.json`, `test.json`: same layout as figure skating.
- `video_name` is `<learner>_<hand>_<n>`: `front` is the lead hand (Jab), `back` the rear hand (Cross).

Fields per clip:

| Field | Meaning |
|---|---|
| `video_name`, `motion_type`, `coordinates` | as above |
| `camera_view` | which camera the skeleton was estimated from, a string "1" to "3" (camera 4 does not appear in the released clips; why was not recorded) |
| `labels` | three sentences, one from each of three coaches |
| `augmented_labels` | three rewrites by GPT-4o |

The boxing coaches did not mark error intervals. The alignment intervals that the earlier public files carried were model output, not labels, and are not included here.

Split: 163 train, 41 test (Jab 103 and Cross 101 in total). The split is by clip, not by learner, so all ten learners appear in both train and test. This is the split used in the paper.

Coaches: the paper reports three boxing coaches and each clip has three coach sentences. The original annotation round had four annotators; as in the paper, the fourth annotator's sentences are not included. The coaches wrote in Chinese; the sentences here are English translations.

No SMPL or camera parameters are released for this part (see `hybrik_raw/README_SMPL_CAM.md`).

## boxing_v2_2025/

One learner throwing six punch types, recorded on 18 March 2025 with four cameras at the same time. One recorded punch is called a take, named `<punch id>-<n>`; each take gives four clips, one per camera, named `<take>_cam<k>`. There are 36 takes (Jab 10, Cross 6, the other four types 5 each) and 144 clips. Clips are not trimmed to the punch and run 145 to 638 frames (about 2.4 to 10.6 seconds).

Files:

- `skeletons.npz`: one float32 array of shape (T, 66) per clip, keyed by clip name.
- `annotations.json`: a list with one record per clip: `clip`, `take`, `punch_id` (1-6), `punch_type`, `camera_view` (an integer 1-4, unlike the string in boxing_v1_2023), `num_frames`, `standard`, `labels`, `augmented_labels`, `note`. For the unlabeled clips `labels` and `augmented_labels` are empty lists.
- `annotations_zh.json`: a dict from take (for example `"1-7"`) to the coach's original Chinese sentence (34 takes).
- `split.json`: a dict with `unit`, `seed`, `train_takes`, `test_takes`, `unlabeled_takes` (lists of take names) and `train`, `test`, `unlabeled` (lists of clip names).
- `standard.npz`, `standard.json`: the six standard motions and their punch types.

Annotations: the coach gave one sentence per take, in Chinese. The English `labels` are GPT-4o translations, and `augmented_labels` are five GPT-4o rewrites of the English sentence. All four clips of a take share the same sentence. A few translations are loose; when in doubt, use `annotations_zh.json`. For example, 6-5 "身體直，出拳動作過大" says the body is too upright, while the English reads "Keep your body upright".

Split: by take, so the four camera views of one punch are always on the same side. In each punch type about one take in five went to test (two for Jab, one for the others), chosen at random with seed 0 among takes that have a Chinese source sentence. Train has 28 takes (112 clips), test has 7 takes (28 clips).

Known gaps:

- Take 2-6 (Cross) has no coach sentence. Its labels are empty and its four clips are listed under `unlabeled` in `split.json`.
- Take 3-2 has an English sentence but no Chinese source, and where the English came from is not recorded. It is kept, in train, with a note in `annotations.json`.
- Only the 22 joint coordinates were kept; no SMPL or camera parameters.

## Text written by GPT-4o

`labels` are coach sentences (for the boxing parts, translated). `augmented_labels` are always machine rewrites by GPT-4o and were used for data augmentation in the paper. Report results on `labels` unless you state otherwise.

## hybrik_raw/

For figure skating: the SMPL and camera parameters of the HybrIK run that produced the skeletons, in `.npz` (NumPy, no PyTorch needed), with an `index.json` that maps each released clip to its source file and frame range. Fields, shapes, units, the camera model and how to recover the 22-joint skeleton are in `hybrik_raw/README_SMPL_CAM.md`.

| Part | Parameters released | Notes |
|---|---|---|
| `figure_skating/` | 351 of 351 clips, 4 of 4 standards | The released skeletons are bit-identical to the stored joints. One clip (`485958815259558181_0`) does not recompute correctly from the SMPL parameters with torch 2.1.0; use the stored joints. |
| `boxing_v1_2023/` | none | No parameters are included. |
| `boxing_v2_2025/` | none | Only the 22 joint coordinates were kept; no SMPL or camera parameters. |

## Checksums

`MD5SUMS` lists the MD5 of every file. Check with `md5sum -c MD5SUMS` from the dataset folder.

## License

The dataset is released under the Creative Commons Attribution-NonCommercial 4.0 International license (CC BY-NC 4.0): https://creativecommons.org/licenses/by-nc/4.0/. You may share and adapt it for non-commercial purposes if you give credit (please cite the paper below) and say if you changed anything. Commercial use is not allowed. The full text is in `LICENSE`. This license is different from the Apache 2.0 license of the code repository `MotionXperts/MotionExpert`.

Copyright (c) 2025-2026 the CoachMe authors (MotionXperts), the licensor of this dataset.

Third-party material, which the license above does not cover:

- The standard motions of figure skating were estimated from videos made by other people. Their sources are listed under "Standard motions". Two of the four are private videos without a public link.
- The SMPL parameters in `hybrik_raw/` describe a body in the SMPL model, which is not included here. To turn the parameters into a mesh you need the SMPL model files, which come under their own license from https://smpl.is.tue.mpg.de/.
- The coach sentences were written by the coaches who took part in the recordings.

## Citation

```
@inproceedings{yeh-etal-2025-coachme,
    title = "{C}oach{M}e: Decoding Sport Elements with a Reference-Based Coaching Instruction Generation Model",
    author = "Yeh, Wei-Hsin  and Su, Yu-An  and Chen, Chih-Ning  and Lin, Yi-Hsueh  and
      Ku, Calvin  and Chiu, Wen-Hsin  and Hu, Min-Chun  and Ku, Lun-Wei",
    booktitle = "Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.acl-long.1413/",
    pages = "29126--29151"
}
```

Project page: https://motionxperts.github.io/

## Contact

For questions or problems with the data, please open an issue at https://github.com/MotionXperts/CoachMe-Dataset/issues.
