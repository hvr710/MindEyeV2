from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


SUBJECTS = (1, 2, 5, 7)
CHECKPOINT_TEMPLATE = "final_subj{subj:02d}_pretrained_40sess_24bs"


@dataclass(frozen=True)
class Coco80Paths:
    platform: str
    repo_root: Path
    nsd_root: Path
    stim_info: Path
    checkpoint_root: Path
    labels_dir: Path
    features_dir: Path
    mlp_output_dir: Path

    @property
    def train_instances(self) -> Path:
        return self.nsd_root / "instances_train2017.json"

    @property
    def val_instances(self) -> Path:
        return self.nsd_root / "instances_val2017.json"

    @property
    def labels_hdf5(self) -> Path:
        return self.labels_dir / "nsd_coco80_labels.hdf5"

    @property
    def category_mapping_json(self) -> Path:
        return self.labels_dir / "category_mapping.json"


def subject_tag(subject: int) -> str:
    return f"subj{int(subject):02d}"


def checkpoint_name(subject: int) -> str:
    return CHECKPOINT_TEMPLATE.format(subj=int(subject))


def checkpoint_path(checkpoint_root: Path, subject: int) -> Path:
    return checkpoint_root / checkpoint_name(subject) / "last.pth"


def subject_hdf5_path(nsd_root: Path, subject: int) -> Path:
    return nsd_root / f"{subject_tag(subject)}_nsdgeneral.hdf5"


def _default_paths(platform: str) -> dict[str, Path]:
    platform = platform.lower()
    if platform == "local_win":
        repo_root = Path(r"X:\nzh\ffm\MindEyeV2_coco80")
        nsd_root = Path(r"Y:\DATASETS\fmri_pretraining\fmri_dataset\voxel\NSD")
        stim_info = nsd_root / "nsddata" / "experiments" / "nsd" / "nsd_stim_info_merged.csv"
        checkpoint_root = repo_root / "pretrain_weights" / "train_logs"
    elif platform == "linux_nas":
        repo_root = Path("/mnt/dataset3/nzh/ffm/MindEyeV2_coco80")
        nsd_root = Path("/mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD")
        stim_info = nsd_root / "nsddata" / "experiments" / "nsd" / "nsd_stim_info_merged.csv"
        checkpoint_root = repo_root / "pretrain_weights" / "train_logs"
    elif platform == "huoshan2":
        repo_root = Path("/vePFS-0x0d/nzh/repo/MindEyeV2_coco80")
        nsd_root = Path("/vePFS-0x0d/nzh/data/nsd/fmri_pretraining/fmri_dataset/voxel/NSD")
        stim_info = nsd_root / "nsd_stim_info_merged.csv"
        checkpoint_root = Path("/vePFS-0x0d/nzh/pretrain_weights/nsd/mindeyev2/train_logs")
    elif platform == "custom":
        repo_root = Path.cwd()
        nsd_root = Path.cwd()
        stim_info = Path.cwd() / "nsd_stim_info_merged.csv"
        checkpoint_root = repo_root / "pretrain_weights" / "train_logs"
    else:
        raise ValueError(f"Unknown platform: {platform}")

    return {
        "repo_root": repo_root,
        "nsd_root": nsd_root,
        "stim_info": stim_info,
        "checkpoint_root": checkpoint_root,
        "labels_dir": repo_root / "outputs" / "coco80_labels",
        "features_dir": repo_root / "features" / "mindeye2_coco80",
        "mlp_output_dir": repo_root / "outputs" / "coco80_mindeye2_mlp",
    }


def add_path_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--platform",
        default=os.environ.get("PLATFORM", "local_win" if os.name == "nt" else "linux_nas"),
        choices=("local_win", "linux_nas", "huoshan2", "custom"),
        help="Path preset for the current machine.",
    )
    parser.add_argument("--repo_root", type=Path, default=None)
    parser.add_argument("--nsd_root", type=Path, default=None)
    parser.add_argument("--stim_info", type=Path, default=None)
    parser.add_argument("--checkpoint_root", type=Path, default=None)
    parser.add_argument("--labels_dir", type=Path, default=None)
    parser.add_argument("--features_dir", type=Path, default=None)
    parser.add_argument("--mlp_output_dir", type=Path, default=None)


def resolve_paths(args: argparse.Namespace) -> Coco80Paths:
    defaults = _default_paths(args.platform)
    repo_root_override = getattr(args, "repo_root", None)
    if repo_root_override is not None:
        repo_root = Path(repo_root_override)
        defaults["repo_root"] = repo_root
        if getattr(args, "labels_dir", None) is None:
            defaults["labels_dir"] = repo_root / "outputs" / "coco80_labels"
        if getattr(args, "features_dir", None) is None:
            defaults["features_dir"] = repo_root / "features" / "mindeye2_coco80"
        if getattr(args, "mlp_output_dir", None) is None:
            defaults["mlp_output_dir"] = repo_root / "outputs" / "coco80_mindeye2_mlp"
        if getattr(args, "checkpoint_root", None) is None and args.platform in {
            "local_win",
            "linux_nas",
            "custom",
        }:
            defaults["checkpoint_root"] = repo_root / "pretrain_weights" / "train_logs"

    values = {}
    for key, value in defaults.items():
        override = getattr(args, key, None)
        values[key] = Path(override) if override is not None else value
    return Coco80Paths(platform=args.platform, **values)


def parse_subjects(values: Sequence[int] | None) -> list[int]:
    subjects = list(SUBJECTS if values is None else values)
    invalid = [s for s in subjects if int(s) not in SUBJECTS]
    if invalid:
        raise ValueError(f"Unsupported subject(s): {invalid}. Expected subset of {list(SUBJECTS)}")
    return [int(s) for s in subjects]


def bool_series(series):
    values = series.astype(str).str.strip().str.upper()
    return values.isin(("1", "TRUE", "T", "YES", "Y"))


def require_files(paths: Iterable[Path], context: str) -> None:
    missing = [str(path) for path in paths if not Path(path).exists()]
    if missing:
        joined = "\n  ".join(missing)
        raise FileNotFoundError(f"Missing {context} file(s):\n  {joined}")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")


def dataclass_to_jsonable(paths: Coco80Paths) -> dict[str, str]:
    raw = asdict(paths)
    return {key: str(value) for key, value in raw.items()}
