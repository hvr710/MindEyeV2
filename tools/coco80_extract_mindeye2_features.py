from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from coco80_common import (
    add_path_args,
    bool_series,
    checkpoint_name,
    checkpoint_path,
    dataclass_to_jsonable,
    ensure_dir,
    parse_subjects,
    require_files,
    resolve_paths,
    subject_hdf5_path,
    subject_tag,
    write_json,
)
from coco80_mindeye_lite import load_frozen_mindeye, pool_feature


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frozen MindEye2 features for COCO80.")
    add_path_args(parser)
    parser.add_argument("--subjects", nargs="+", type=int, default=[1, 2, 5, 7])
    parser.add_argument(
        "--feature_layer",
        default="retrieval",
        choices=("retrieval", "backbone_output", "shared_latent_4096"),
    )
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "fp32", "fp16", "bf16"),
        help="Model/input dtype. auto uses fp16 on CUDA and fp32 on CPU.",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_samples_per_subject", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_tokens", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--heartbeat_interval",
        type=int,
        default=30,
        help="Seconds between 'still alive' messages during checkpoint loading. Set 0 to disable.",
    )
    return parser.parse_args()


def torch_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    return {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[name]


def load_label_cache(labels_hdf5: Path) -> dict[str, np.ndarray]:
    start = time.time()
    print(f"[extract] loading label cache {labels_hdf5}", flush=True)
    with h5py.File(labels_hdf5, "r") as f:
        cache = {
            "nsd_ids": f["nsd_ids"][:].astype(np.int64),
            "labels": f["labels"][:].astype(np.uint8),
            "coco_ids": f["coco_ids"][:].astype(np.int64),
            "coco_splits": f["coco_splits"][:].astype(str),
            "shared1000": f["shared1000"][:].astype(bool),
        }
    print(f"[extract] label cache loaded in {time.time() - start:.1f}s", flush=True)
    return cache


def choose_smoke_indices(
    valid_indices: np.ndarray,
    is_shared: np.ndarray,
    max_samples: int | None,
    seed: int,
) -> np.ndarray:
    if max_samples is None or len(valid_indices) <= max_samples:
        return np.sort(valid_indices)
    rng = np.random.default_rng(seed)
    valid_shared = valid_indices[is_shared[valid_indices]]
    valid_nonshared = valid_indices[~is_shared[valid_indices]]
    shared_n = min(len(valid_shared), max_samples // 2)
    nonshared_n = min(len(valid_nonshared), max_samples - shared_n)
    if shared_n + nonshared_n < max_samples:
        leftover = max_samples - shared_n - nonshared_n
        if len(valid_shared) - shared_n > len(valid_nonshared) - nonshared_n:
            shared_n = min(len(valid_shared), shared_n + leftover)
        else:
            nonshared_n = min(len(valid_nonshared), nonshared_n + leftover)
    chosen = []
    if nonshared_n:
        chosen.append(rng.choice(valid_nonshared, size=nonshared_n, replace=False))
    if shared_n:
        chosen.append(rng.choice(valid_shared, size=shared_n, replace=False))
    return np.sort(np.concatenate(chosen))


def build_subject_index(
    stim: pd.DataFrame,
    subject: int,
    num_hdf5_rows: int,
    max_samples: int | None,
    seed: int,
) -> dict[str, np.ndarray | int]:
    subject_col = f"subject{subject}"
    rep_cols = [f"subject{subject}_rep{i}" for i in range(3)]
    required = [subject_col, "shared1000", "nsdId", "cocoId", "cocoSplit", *rep_cols]
    missing = [col for col in required if col not in stim.columns]
    if missing:
        raise ValueError(f"Stim info missing columns for subject {subject}: {missing}")

    present = bool_series(stim[subject_col]).to_numpy()
    shared = bool_series(stim["shared1000"]).to_numpy()
    reps_raw = stim[rep_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    reps_raw = np.nan_to_num(reps_raw, nan=0.0)
    rep_rows = reps_raw.astype(np.int64) - 1
    valid_reps = present[:, None] & (reps_raw > 0) & (rep_rows >= 0) & (rep_rows < num_hdf5_rows)
    invalid_reps = present[:, None] & (reps_raw > 0) & (rep_rows >= num_hdf5_rows)
    valid_id = present & valid_reps.any(axis=1)

    requested_train = int(np.sum(present & ~shared))
    requested_shared = int(np.sum(present & shared))
    valid_train = int(np.sum(valid_id & ~shared))
    valid_shared = int(np.sum(valid_id & shared))
    no_valid = int(np.sum(present & ~valid_id))
    invalid_rep_cells = int(np.sum(invalid_reps))

    selected_df_indices = choose_smoke_indices(
        np.flatnonzero(valid_id), shared, max_samples=max_samples, seed=seed + subject
    )
    selected_rep_rows = np.full((len(selected_df_indices), 3), -1, dtype=np.int64)
    selected_rep_count = np.zeros(len(selected_df_indices), dtype=np.int16)
    sample_indices = []
    hdf5_rows = []
    for sample_pos, df_idx in enumerate(selected_df_indices):
        rows = rep_rows[df_idx]
        valid = valid_reps[df_idx]
        valid_rows = rows[valid].astype(np.int64)
        selected_rep_rows[sample_pos, : len(valid_rows)] = valid_rows
        selected_rep_count[sample_pos] = len(valid_rows)
        for row in valid_rows:
            sample_indices.append(sample_pos)
            hdf5_rows.append(int(row))

    return {
        "selected_df_indices": selected_df_indices.astype(np.int64),
        "selected_rep_rows": selected_rep_rows,
        "valid_rep_count": selected_rep_count,
        "sample_indices": np.asarray(sample_indices, dtype=np.int64),
        "hdf5_rows": np.asarray(hdf5_rows, dtype=np.int64),
        "requested_train": requested_train,
        "requested_shared": requested_shared,
        "valid_train": valid_train,
        "valid_shared": valid_shared,
        "no_valid": no_valid,
        "invalid_rep_cells": invalid_rep_cells,
    }


def read_hdf5_rows(dataset, rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) == 0:
        return np.empty((0,) + dataset.shape[1:], dtype=dataset.dtype)
    if np.all(np.diff(rows) > 0):
        return dataset[rows]
    return np.stack([dataset[int(row)] for row in rows], axis=0)


def write_subject_features(
    output_path: Path,
    feature_sums: np.ndarray,
    token_sums: np.ndarray | None,
    rep_count: np.ndarray,
    metadata: dict[str, np.ndarray],
    attrs: dict[str, object],
) -> None:
    ensure_dir(output_path.parent)
    features = feature_sums / np.maximum(rep_count[:, None], 1)
    token_features = None
    if token_sums is not None:
        token_features = token_sums / np.maximum(rep_count.reshape(-1, 1, 1), 1)

    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(output_path, "w") as f:
        f.create_dataset("nsd_ids", data=metadata["nsd_ids"], compression="gzip")
        f.create_dataset("features_pooled", data=features.astype(np.float32), compression="gzip")
        if token_features is not None:
            f.create_dataset("features_tokens", data=token_features.astype(np.float32), compression="gzip")
        f.create_dataset("labels", data=metadata["labels"].astype(np.uint8), compression="gzip")
        f.create_dataset("is_shared1000", data=metadata["is_shared1000"].astype(np.uint8), compression="gzip")
        f.create_dataset("coco_ids", data=metadata["coco_ids"], compression="gzip")
        f.create_dataset("coco_splits", data=metadata["coco_splits"].astype(object), dtype=string_dtype)
        f.create_dataset("valid_rep_count", data=rep_count.astype(np.int16), compression="gzip")
        f.create_dataset("valid_rep_rows", data=metadata["valid_rep_rows"], compression="gzip")
        f.create_dataset("split", data=metadata["split"].astype(object), dtype=string_dtype)
        f.create_dataset("feature_layer", data=np.asarray(attrs["feature_layer"], dtype=object), dtype=string_dtype)
        f.create_dataset("checkpoint_name", data=np.asarray(attrs["checkpoint_name"], dtype=object), dtype=string_dtype)
        for key, value in attrs.items():
            f.attrs[key] = value


def main() -> None:
    args = parse_args()
    subjects = parse_subjects(args.subjects)
    paths = resolve_paths(args)
    output_dir = args.output_dir or paths.features_dir
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    dtype = torch_dtype(args.dtype, device)

    require_files([paths.stim_info, paths.labels_hdf5], context="feature extraction input")
    require_files([subject_hdf5_path(paths.nsd_root, s) for s in subjects], context="subject HDF5")
    require_files([checkpoint_path(paths.checkpoint_root, s) for s in subjects], context="MindEye2 checkpoint")
    ensure_dir(output_dir)

    print(f"[extract] platform={paths.platform} device={device} dtype={dtype} feature_layer={args.feature_layer}")
    print(f"[extract] output_dir={output_dir}")
    labels_cache = load_label_cache(paths.labels_hdf5)
    label_row_by_nsd = {int(nsd): i for i, nsd in enumerate(labels_cache["nsd_ids"])}
    stim = pd.read_csv(paths.stim_info)
    run_config = {
        "paths": dataclass_to_jsonable(paths),
        "output_dir": str(output_dir),
        "subjects": subjects,
        "feature_layer": args.feature_layer,
        "device": str(device),
        "dtype": str(dtype),
        "batch_size": args.batch_size,
        "max_samples_per_subject": args.max_samples_per_subject,
        "seed": args.seed,
        "save_tokens": args.save_tokens,
    }
    write_json(output_dir / "extract_config.json", run_config)

    for subject in subjects:
        tag = subject_tag(subject)
        out_path = output_dir / f"{tag}_features.hdf5"
        if out_path.exists() and not args.force:
            print(f"[extract] skip existing {out_path} (use --force to overwrite)")
            continue

        hdf5_path = subject_hdf5_path(paths.nsd_root, subject)
        ckpt_path = checkpoint_path(paths.checkpoint_root, subject)
        start_time = time.time()
        with h5py.File(hdf5_path, "r") as h5:
            voxels_dset = h5["voxels"]
            num_hdf5_rows, num_voxels = voxels_dset.shape
            print(
                f"[extract:{tag}] opened {hdf5_path} rows={num_hdf5_rows} voxels={num_voxels}",
                flush=True,
            )
            index = build_subject_index(
                stim,
                subject=subject,
                num_hdf5_rows=num_hdf5_rows,
                max_samples=args.max_samples_per_subject,
                seed=args.seed,
            )
            selected_df = index["selected_df_indices"]
            nsd_ids = pd.to_numeric(stim.iloc[selected_df]["nsdId"], errors="raise").to_numpy(np.int64)
            label_rows = np.asarray([label_row_by_nsd[int(nsd)] for nsd in nsd_ids], dtype=np.int64)
            is_shared = labels_cache["shared1000"][label_rows]
            metadata = {
                "nsd_ids": nsd_ids,
                "labels": labels_cache["labels"][label_rows],
                "is_shared1000": is_shared,
                "coco_ids": labels_cache["coco_ids"][label_rows],
                "coco_splits": labels_cache["coco_splits"][label_rows],
                "valid_rep_rows": index["selected_rep_rows"],
                "split": np.where(is_shared, "shared1000", "non_shared"),
            }

            print(
                f"[extract:{tag}] requested non_shared={index['requested_train']} valid={index['valid_train']} | "
                f"requested shared1000={index['requested_shared']} valid={index['valid_shared']} | "
                f"no_valid={index['no_valid']} invalid_rep_cells={index['invalid_rep_cells']} | "
                f"selected={len(nsd_ids)} rep_rows={len(index['hdf5_rows'])}",
                flush=True,
            )

            model = load_frozen_mindeye(
                ckpt_path,
                device=device,
                dtype=dtype,
                heartbeat_interval=args.heartbeat_interval,
                log_prefix=f"[extract:{tag}]",
            )
            if model.config.num_voxels != num_voxels:
                raise ValueError(
                    f"Checkpoint voxel dim {model.config.num_voxels} != HDF5 voxel dim {num_voxels} for {tag}"
                )
            print(
                f"[extract:{tag}] checkpoint={checkpoint_name(subject)} "
                f"hidden={model.config.hidden_dim} clip={model.config.clip_seq_dim}x{model.config.clip_emb_dim}",
                flush=True,
            )

            order = np.argsort(index["hdf5_rows"], kind="mergesort")
            sorted_rows = index["hdf5_rows"][order]
            sorted_sample_indices = index["sample_indices"][order]
            feature_sums = None
            token_sums = None
            autocast_enabled = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)

            for start in tqdm(
                range(0, len(sorted_rows), args.batch_size),
                desc=f"extract {tag}",
                unit="batch",
                dynamic_ncols=True,
            ):
                end = min(start + args.batch_size, len(sorted_rows))
                batch_rows = sorted_rows[start:end]
                batch_sample_indices = sorted_sample_indices[start:end]
                voxel_np = read_hdf5_rows(voxels_dset, batch_rows)
                voxel = torch.as_tensor(voxel_np, device=device, dtype=dtype)
                with torch.inference_mode():
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
                        feature = model.extract(voxel, args.feature_layer)
                        pooled = pool_feature(feature)
                pooled_np = pooled.detach().float().cpu().numpy()
                if feature_sums is None:
                    feature_sums = np.zeros((len(nsd_ids), pooled_np.shape[-1]), dtype=np.float32)
                np.add.at(feature_sums, batch_sample_indices, pooled_np.astype(np.float32))

                if args.save_tokens:
                    token_np = feature.detach().float().cpu().numpy()
                    if token_np.ndim == 2:
                        token_np = token_np[:, None, :]
                    if token_sums is None:
                        token_sums = np.zeros(
                            (len(nsd_ids), token_np.shape[1], token_np.shape[2]), dtype=np.float32
                        )
                    np.add.at(token_sums, batch_sample_indices, token_np.astype(np.float32))

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if feature_sums is None:
            raise RuntimeError(f"No valid repetitions found for {tag}")

        attrs = {
            "subject": tag,
            "feature_layer": args.feature_layer,
            "checkpoint_name": checkpoint_name(subject),
            "checkpoint_path": str(ckpt_path),
            "hdf5_path": str(hdf5_path),
            "num_hdf5_rows": int(num_hdf5_rows),
            "num_voxels": int(num_voxels),
            "requested_non_shared": int(index["requested_train"]),
            "valid_non_shared": int(index["valid_train"]),
            "requested_shared1000": int(index["requested_shared"]),
            "valid_shared1000": int(index["valid_shared"]),
            "no_valid_nsd_ids": int(index["no_valid"]),
            "invalid_rep_cells": int(index["invalid_rep_cells"]),
            "feature_dim": int(feature_sums.shape[-1]),
            "elapsed_sec": float(time.time() - start_time),
        }
        write_subject_features(
            out_path,
            feature_sums=feature_sums,
            token_sums=token_sums,
            rep_count=index["valid_rep_count"],
            metadata=metadata,
            attrs=attrs,
        )
        print(
            f"[extract:{tag}] wrote {out_path} "
            f"N={len(metadata['nsd_ids'])} feature_dim={feature_sums.shape[-1]} "
            f"elapsed={attrs['elapsed_sec']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
