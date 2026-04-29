from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import h5py
import numpy as np
import pandas as pd

from coco80_common import add_path_args, bool_series, ensure_dir, require_files, resolve_paths, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build NSD -> COCO80 multi-hot labels.")
    add_path_args(parser)
    parser.add_argument("--force", action="store_true", help="Rebuild even if outputs already exist.")
    return parser.parse_args()


def load_coco_instances(path):
    start = time.time()
    print(f"[labels] loading {path}", flush=True)
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    image_to_categories = defaultdict(set)
    for ann in payload.get("annotations", []):
        image_to_categories[int(ann["image_id"])].add(int(ann["category_id"]))
    categories = sorted(payload.get("categories", []), key=lambda item: int(item["id"]))
    print(
        f"[labels] loaded {path} in {time.time() - start:.1f}s "
        f"images={len(payload.get('images', []))} anns={len(payload.get('annotations', []))}",
        flush=True,
    )
    return categories, image_to_categories, payload


def main() -> None:
    args = parse_args()
    paths = resolve_paths(args)
    output_h5 = paths.labels_hdf5
    output_mapping = paths.category_mapping_json

    if output_h5.exists() and output_mapping.exists() and not args.force:
        with h5py.File(output_h5, "r") as f:
            print(
                "[labels] existing labels found:",
                output_h5,
                "labels_shape=",
                f["labels"].shape,
                flush=True,
            )
        return

    require_files(
        [paths.stim_info, paths.train_instances, paths.val_instances],
        context="label input",
    )
    ensure_dir(paths.labels_dir)

    train_categories, train_image_to_categories, train_payload = load_coco_instances(paths.train_instances)
    val_categories, val_image_to_categories, val_payload = load_coco_instances(paths.val_instances)
    if [(c["id"], c["name"]) for c in train_categories] != [
        (c["id"], c["name"]) for c in val_categories
    ]:
        raise ValueError("COCO train/val category metadata do not match.")

    categories = train_categories
    category_id_to_index = {int(cat["id"]): idx for idx, cat in enumerate(categories)}
    category_mapping = {
        "num_classes": len(categories),
        "categories": [
            {
                "class_index": int(idx),
                "category_id": int(cat["id"]),
                "name": cat["name"],
                "supercategory": cat.get("supercategory", ""),
            }
            for idx, cat in enumerate(categories)
        ],
        "category_id_to_index": {str(k): int(v) for k, v in category_id_to_index.items()},
        "sources": {
            "instances_train2017": str(paths.train_instances),
            "instances_val2017": str(paths.val_instances),
            "stim_info": str(paths.stim_info),
        },
    }
    if len(categories) != 80:
        raise ValueError(f"Expected 80 COCO categories, found {len(categories)}")

    start = time.time()
    print(f"[labels] loading stim info {paths.stim_info}", flush=True)
    stim = pd.read_csv(paths.stim_info)
    print(f"[labels] stim info loaded in {time.time() - start:.1f}s rows={len(stim)}", flush=True)
    required_columns = {"nsdId", "cocoId", "cocoSplit", "shared1000"}
    missing = sorted(required_columns.difference(stim.columns))
    if missing:
        raise ValueError(f"Stim info missing required columns: {missing}")

    nsd_ids = pd.to_numeric(stim["nsdId"], errors="raise").astype(np.int64).to_numpy()
    coco_ids = pd.to_numeric(stim["cocoId"], errors="raise").astype(np.int64).to_numpy()
    coco_splits = stim["cocoSplit"].astype(str).to_numpy()
    shared1000 = bool_series(stim["shared1000"]).to_numpy(dtype=np.bool_)
    labels = np.zeros((len(stim), len(categories)), dtype=np.uint8)

    unknown_splits = set()
    no_annotation_count = 0
    for i, (coco_id, split) in enumerate(zip(coco_ids, coco_splits)):
        split = str(split)
        if split == "train2017":
            cats = train_image_to_categories.get(int(coco_id), set())
        elif split == "val2017":
            cats = val_image_to_categories.get(int(coco_id), set())
        else:
            unknown_splits.add(split)
            cats = set()
        if not cats:
            no_annotation_count += 1
        for category_id in cats:
            if category_id in category_id_to_index:
                labels[i, category_id_to_index[category_id]] = 1

    if unknown_splits:
        print(f"[labels] warning: unknown cocoSplit values: {sorted(unknown_splits)}")

    split_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(output_h5, "w") as f:
        f.create_dataset("nsd_ids", data=nsd_ids, compression="gzip")
        f.create_dataset("labels", data=labels, compression="gzip")
        f.create_dataset("coco_ids", data=coco_ids, compression="gzip")
        f.create_dataset("coco_splits", data=coco_splits.astype(object), dtype=split_dtype)
        f.create_dataset("shared1000", data=shared1000.astype(np.uint8), compression="gzip")
        f.attrs["num_classes"] = len(categories)
        f.attrs["instances_train2017"] = str(paths.train_instances)
        f.attrs["instances_val2017"] = str(paths.val_instances)
        f.attrs["stim_info"] = str(paths.stim_info)
        f.attrs["no_annotation_count"] = int(no_annotation_count)

    write_json(output_mapping, category_mapping)
    positives = labels.sum(axis=0)
    print(f"[labels] wrote {output_h5}", flush=True)
    print(f"[labels] wrote {output_mapping}", flush=True)
    print(
        f"[labels] rows={len(stim)} classes={len(categories)} "
        f"empty_label_rows={no_annotation_count} "
        f"min_pos={int(positives.min())} max_pos={int(positives.max())}",
        flush=True,
    )
    print(
        "[labels] COCO json sizes:",
        f"train images={len(train_payload.get('images', []))}",
        f"train anns={len(train_payload.get('annotations', []))}",
        f"val images={len(val_payload.get('images', []))}",
        f"val anns={len(val_payload.get('annotations', []))}",
    )


if __name__ == "__main__":
    main()
