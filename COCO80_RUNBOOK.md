# COCO80 MindEye2 Frozen Feature Baseline Runbook

## Script Order

1. Build labels once:

```bash
python -u tools/coco80_build_labels.py --platform huoshan2
```

Output:

```text
outputs/coco80_labels/category_mapping.json
outputs/coco80_labels/nsd_coco80_labels.hdf5
```

2. Extract frozen MindEye2 features.

Run one or more subjects per GPU. This loads the subject checkpoint, freezes MindEye2, extracts `retrieval` features, and writes cached HDF5 features.

```bash
PLATFORM=huoshan2 SUBJECTS=1 CUDA_VISIBLE_DEVICES=1 bash scripts/run_coco80_mindeye2_extract_all.sh
PLATFORM=huoshan2 SUBJECTS=2 CUDA_VISIBLE_DEVICES=2 bash scripts/run_coco80_mindeye2_extract_all.sh
PLATFORM=huoshan2 SUBJECTS="5 7" CUDA_VISIBLE_DEVICES=3 bash scripts/run_coco80_mindeye2_extract_all.sh
```

Output:

```text
features/mindeye2_coco80/subj01_features.hdf5
features/mindeye2_coco80/subj02_features.hdf5
features/mindeye2_coco80/subj05_features.hdf5
features/mindeye2_coco80/subj07_features.hdf5
```

3. Inspect cached features:

```bash
python -u tools/coco80_inspect_features.py --platform huoshan2
```

4. Train MLP folds from cached features only.

```bash
PLATFORM=huoshan2 FOLDS="1 2" CUDA_VISIBLE_DEVICES=2 bash scripts/run_coco80_mindeye2_mlp_allfolds.sh
PLATFORM=huoshan2 FOLDS="5 7" CUDA_VISIBLE_DEVICES=3 bash scripts/run_coco80_mindeye2_mlp_allfolds.sh
```

After parallel jobs finish, aggregate:

```bash
python -u tools/coco80_train_mlp.py --platform huoshan2 --aggregate_only
```

Output:

```text
outputs/coco80_mindeye2_mlp/results_per_fold.csv
outputs/coco80_mindeye2_mlp/results_summary.json
outputs/coco80_mindeye2_mlp/fold_sub1/best.pt
outputs/coco80_mindeye2_mlp/fold_sub2/best.pt
outputs/coco80_mindeye2_mlp/fold_sub5/best.pt
outputs/coco80_mindeye2_mlp/fold_sub7/best.pt
```

## Smoke Test

Use this before full extraction:

```bash
PLATFORM=huoshan2 SUBJECTS=1 MAX_SAMPLES=8 CUDA_VISIBLE_DEVICES=1 bash scripts/run_coco80_mindeye2_feature_smoke.sh
```

The smoke script builds labels, extracts tiny cached features, inspects them, then trains heldout sub1 for 1 epoch.

## Progress Output

Long steps print explicit progress:

- COCO JSON/stim CSV loading prints start, end, elapsed time.
- Checkpoint loading prints checkpoint path, size, elapsed heartbeat every `HEARTBEAT_INTERVAL` seconds.
- Feature extraction uses tqdm over batches.
- MLP training prints every epoch.

Change heartbeat interval:

```bash
HEARTBEAT_INTERVAL=60 PLATFORM=huoshan2 SUBJECTS=1 CUDA_VISIBLE_DEVICES=1 bash scripts/run_coco80_mindeye2_extract_all.sh
```

## Platform Presets

- `local_win`: Windows mapped NAS paths, repo at `X:\nzh\ffm\MindEyeV2_coco80`
- `linux_nas`: lab Linux NAS mount paths under `/mnt/dataset3` and `/mnt/dataset4`
- `huoshan2`: local HuoShan2 paths under `/vePFS-0x0d/nzh/...`

