#!/usr/bin/env bash
set -euo pipefail

PLATFORM="${PLATFORM:-linux_nas}"
PYTHON_BIN="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
SUBJECTS="${SUBJECTS:-1 2 5 7}"
FEATURES_DIR="${FEATURES_DIR:-features/mindeye2_coco80_smoke}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/coco80_mindeye2_mlp_smoke}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_SAMPLES="${MAX_SAMPLES:-64}"
HEARTBEAT_INTERVAL="${HEARTBEAT_INTERVAL:-30}"

echo "[smoke] PLATFORM=${PLATFORM} DEVICE=${DEVICE} SUBJECTS=${SUBJECTS}"
echo "[smoke] building/checking COCO80 labels"
"${PYTHON_BIN}" -u tools/coco80_build_labels.py --platform "${PLATFORM}"

echo "[smoke] extracting tiny frozen MindEye2 feature cache"
"${PYTHON_BIN}" -u tools/coco80_extract_mindeye2_features.py \
  --platform "${PLATFORM}" \
  --subjects ${SUBJECTS} \
  --feature_layer retrieval \
  --output_dir "${FEATURES_DIR}" \
  --device "${DEVICE}" \
  --batch_size "${BATCH_SIZE}" \
  --max_samples_per_subject "${MAX_SAMPLES}" \
  --heartbeat_interval "${HEARTBEAT_INTERVAL}" \
  --force

echo "[smoke] inspecting feature cache"
"${PYTHON_BIN}" -u tools/coco80_inspect_features.py \
  --platform "${PLATFORM}" \
  --features_dir "${FEATURES_DIR}" \
  --subjects ${SUBJECTS}

echo "[smoke] training one heldout fold for one epoch"
"${PYTHON_BIN}" -u tools/coco80_train_mlp.py \
  --platform "${PLATFORM}" \
  --features_dir "${FEATURES_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --heldout_subjects 1 \
  --epochs 1 \
  --batch_size 128 \
  --device "${DEVICE}"

echo "[smoke] done"
