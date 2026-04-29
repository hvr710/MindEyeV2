from __future__ import annotations

import argparse
from pathlib import Path

import h5py

from coco80_common import SUBJECTS, add_path_args, parse_subjects, resolve_paths, subject_tag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect cached COCO80 MindEye2 feature files.")
    add_path_args(parser)
    parser.add_argument("--subjects", nargs="+", type=int, default=list(SUBJECTS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = resolve_paths(args)
    subjects = parse_subjects(args.subjects)
    print(f"[inspect] features_dir={paths.features_dir}")
    for subject in subjects:
        path = Path(paths.features_dir) / f"{subject_tag(subject)}_features.hdf5"
        if not path.exists():
            print(f"[inspect] missing {path}")
            continue
        print(f"\n[inspect] {path}")
        with h5py.File(path, "r") as f:
            for key in f.keys():
                obj = f[key]
                shape = getattr(obj, "shape", "")
                dtype = getattr(obj, "dtype", "")
                print(f"  {key:18s} shape={shape} dtype={dtype}")
            if "is_shared1000" in f:
                print(f"  shared1000 N={int(f['is_shared1000'][:].sum())}")
            for key in [
                "subject",
                "feature_layer",
                "checkpoint_name",
                "num_voxels",
                "feature_dim",
                "valid_non_shared",
                "valid_shared1000",
            ]:
                if key in f.attrs:
                    print(f"  attr.{key}={f.attrs[key]}")


if __name__ == "__main__":
    main()

