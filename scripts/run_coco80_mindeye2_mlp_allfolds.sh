#!/usr/bin/env bash
set -euo pipefail

PLATFORM="${PLATFORM:-linux_nas}"
PYTHON_BIN="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
FOLDS="${FOLDS:-1 2 5 7}"
FEATURES_DIR="${FEATURES_DIR:-features/mindeye2_coco80}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/coco80_mindeye2_mlp}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-512}"
HIDDEN_DIM="${HIDDEN_DIM:-1024}"
LR="${LR:-1e-3}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

echo "[mlp-allfolds] PLATFORM=${PLATFORM} DEVICE=${DEVICE} FOLDS=${FOLDS}"
"${PYTHON_BIN}" -u tools/coco80_train_mlp.py \
  --platform "${PLATFORM}" \
  --features_dir "${FEATURES_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --heldout_subjects ${FOLDS} \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --hidden_dim "${HIDDEN_DIM}" \
  --lr "${LR}" \
  --device "${DEVICE}" \
  ${EXTRA_ARGS}

echo "[mlp-allfolds] aggregation command for after parallel tmux jobs:"
echo "${PYTHON_BIN} -u tools/coco80_train_mlp.py --platform ${PLATFORM} --output_dir ${OUTPUT_DIR} --aggregate_only"
echo "[mlp-allfolds] done"

