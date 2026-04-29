#!/usr/bin/env bash
set -euo pipefail

PLATFORM="${PLATFORM:-linux_nas}"
PYTHON_BIN="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
SUBJECTS="${SUBJECTS:-1 2 5 7}"
FEATURES_DIR="${FEATURES_DIR:-features/mindeye2_coco80}"
BATCH_SIZE="${BATCH_SIZE:-8}"
DTYPE="${DTYPE:-auto}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
HEARTBEAT_INTERVAL="${HEARTBEAT_INTERVAL:-30}"

echo "[extract-all] PLATFORM=${PLATFORM} DEVICE=${DEVICE} SUBJECTS=${SUBJECTS}"
echo "[extract-all] building/checking COCO80 labels"
"${PYTHON_BIN}" -u tools/coco80_build_labels.py --platform "${PLATFORM}"

echo "[extract-all] extracting frozen MindEye2 features"
"${PYTHON_BIN}" -u tools/coco80_extract_mindeye2_features.py \
  --platform "${PLATFORM}" \
  --subjects ${SUBJECTS} \
  --feature_layer retrieval \
  --output_dir "${FEATURES_DIR}" \
  --device "${DEVICE}" \
  --dtype "${DTYPE}" \
  --batch_size "${BATCH_SIZE}" \
  --heartbeat_interval "${HEARTBEAT_INTERVAL}" \
  ${EXTRA_ARGS}

echo "[extract-all] done"
