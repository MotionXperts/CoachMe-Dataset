"""Read every part of the CoachMe dataset and print a short summary.

Usage:
    python tools/load_example.py [DATASET_ROOT] [--plot OUT.png]

DATASET_ROOT defaults to the folder that contains this tools/ folder.
The figure_skating and boxing_v1_2023 .pkl files store skeletons as torch tensors,
so reading them needs PyTorch. boxing_v2_2025 needs only NumPy.
"""
import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

# SMPL joint order of the 22 joints (each frame is 22 x 3 = 66 numbers).
JOINTS = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


def to_numpy(x):
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def load_pkl_set(folder):
    """Load train/test/standard pkl of the two sets published with the paper."""
    try:
        import torch  # noqa: F401  (needed to unpickle the tensors)
    except ImportError:
        print(f"  skip {folder.name}: these .pkl files hold torch tensors, install PyTorch to read them")
        return None
    data = {}
    for split in ["train", "test", "standard"]:
        with open(folder / f"{split}.pkl", "rb") as f:
            data[split] = pickle.load(f)
    standards = {s["video_name"]: to_numpy(s["coordinates"]) for s in data["standard"]}
    for split in ["train", "test"]:
        clips = data[split]
        lens = [c["coordinates"].shape[0] for c in clips]
        print(f"  {split}: {len(clips)} clips, frames {min(lens)}-{max(lens)}, "
              f"types {dict(Counter(c['motion_type'] for c in clips))}")
        # every clip's motion_type names its standard motion
        assert all(c["motion_type"] in standards for c in clips)
        # the .json file holds the same sentences as the .pkl
        js = {c["video_name"]: c for c in json.loads((folder / f"{split}.json").read_text(encoding="utf8"))}
        assert all(js[c["video_name"]]["labels"] == c["labels"] for c in clips)
    print(f"  standard: {[(k, v.shape[0]) for k, v in standards.items()]}")
    c = data["train"][0]
    print(f"  example {c['video_name']} ({c['motion_type']}): {c['labels'][0]!r}")
    return to_numpy(c["coordinates"])


def load_sixpunch(folder):
    skel = np.load(folder / "skeletons.npz")
    std = np.load(folder / "standard.npz")
    ann = {a["clip"]: a for a in json.loads((folder / "annotations.json").read_text(encoding="utf8"))}
    split = json.loads((folder / "split.json").read_text())
    assert set(skel.files) == set(ann)
    for name in ["train", "test", "unlabeled"]:
        clips = split[name]
        print(f"  {name}: {len(clips)} clips from {len(split[name + '_takes'])} takes, "
              f"types {dict(Counter(ann[c]['punch_type'] for c in clips))}")
    # no take (one punch) appears in both train and test
    assert not set(split["train_takes"]) & set(split["test_takes"])
    for a in ann.values():
        assert skel[a["clip"]].shape == (a["num_frames"], 66)
        assert a["standard"] in std.files
    print(f"  standard: {[(k, std[k].shape[0]) for k in std.files]}")
    a = ann[split["train"][0]]
    print(f"  example {a['clip']} ({a['punch_type']}, standard {a['standard']}): {a['labels'][0]!r}")
    return skel[a["clip"]]


def plot(coords, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    j = coords.reshape(-1, 22, 3)
    fig, axes = plt.subplots(1, 4, figsize=(12, 4))
    for ax, t in zip(axes, np.linspace(0, len(j) - 1, 4).astype(int)):
        p = j[t]
        for k, par in enumerate(PARENTS):
            if par >= 0:
                ax.plot([p[k, 0], p[par, 0]], [-p[k, 1], -p[par, 1]], "k-")  # y points down, flip for display
        ax.set_title(f"frame {t}")
        ax.set_aspect("equal")
        ax.axis("off")
    fig.savefig(out, dpi=80)
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=Path(__file__).resolve().parent.parent, type=Path)
    ap.add_argument("--plot", type=Path, help="save a 4-frame stick figure of one clip")
    args = ap.parse_args()
    last = None
    for name in ["figure_skating", "boxing_v1_2023"]:
        print(name)
        c = load_pkl_set(args.root / name)
        last = c if c is not None else last
    print("boxing_v2_2025")
    last = load_sixpunch(args.root / "boxing_v2_2025")
    if args.plot:
        plot(last, args.plot)
    print("all checks passed")


if __name__ == "__main__":
    main()
