# 给 Codex 的任务说明：实现 MindEye2 frozen feature + COCO80 MLP baseline

## 0. 当前任务目标

这次任务已经不是 MindEye2 原论文里的 **retrieval**，也不是 **reconstruction**。

现在的新任务是：

> 使用冻结的 MindEye2 作为 fMRI feature extractor，先把每个 fMRI 样本提成 feature 并缓存下来，然后在这些 cached features 上训练一个 MLP，完成 COCO80 多标签分类任务。

整体流程是：

```text
fMRI voxels
→ frozen MindEye2
→ brain feature
→ 保存 feature
→ MLP classification head
→ 80-dim COCO logits
```

师兄已经明确说了：

```text
冻结 MindEye2
先把特征提出来
然后再 MLP
不要一直 backbone 推理
```

所以请注意：

- 不要全量微调 MindEye2。
- 不要把 MindEye2 和分类头一起 end-to-end 训练。
- 不要在 MLP 每个 epoch 的训练过程中反复调用 MindEye2 backbone。
- 正确做法是：**先离线提 feature，保存下来；后续 MLP 训练只读取 feature。**
- 这次不做 retrieval。
- 这次不做 reconstruction。
- 不需要 SDXL。
- 不需要 diffusion prior 参与下游训练。
- 不需要 image-side OpenCLIP target embedding。
- 不需要计算 brain-image cosine similarity retrieval。

---

## 1. 当前 repo 和数据路径

repo 根目录：

```bash
/mnt/dataset3/nzh/ffm/MindEyeV2
```

NSD voxel 数据根目录：

```bash
/mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD
```

这次只做 4 个 full-session subjects：

```text
subj01
subj02
subj05
subj07
```

对应 HDF5 文件：

```bash
/mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD/subj01_nsdgeneral.hdf5
/mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD/subj02_nsdgeneral.hdf5
/mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD/subj05_nsdgeneral.hdf5
/mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD/subj07_nsdgeneral.hdf5
```

这些 HDF5 文件里主要有：

```text
images
voxels
```

本任务真正作为模型输入的是：

```text
voxels
```

不是 `images`。

COCO instance annotation 文件在：

```bash
/mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD/instances_train2017.json
/mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD/instances_val2017.json
```

`nsd_stim_info_merged.csv` 在：

```bash
/mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD/nsddata/experiments/nsd/nsd_stim_info_merged.csv
```

这个 CSV 是把 NSD 图片和 COCO 标注串起来的关键表。

---

## 2. 本任务到底预测什么？

本任务是 **COCO80 多标签分类**。

样本单位：

```text
一个 nsdId = 一张 NSD stimulus image
```

每个样本有一个 80 维 multi-hot label。

例如一张图里有：

```text
person + surfboard
```

那么它的 80 维标签里：

```text
person = 1
surfboard = 1
其他类别 = 0
```

所以这是 **multi-label classification**，不是 one-hot 单分类。

模型输出：

```text
80 维 logits
```

每一维对应 COCO 一个 object category，例如：

```text
person
car
dog
chair
surfboard
...
```

训练 loss 使用：

```python
BCEWithLogitsLoss(pos_weight=...)
```

因为每个类别都是一个独立的二分类问题：这张图有没有 person、有没有 dog、有没有 car 等等。

---

## 3. instance / instances_train2017.json 是什么？

这里的 `instance` 不是实验样本 instance，而是 COCO object detection 里的 **object instance annotation**。

当前目录里已经有：

```bash
instances_train2017.json
instances_val2017.json
```

它们记录的是：

```text
COCO image id
这张图中有哪些 object instances
每个 object instance 属于哪个 category
```

本任务只需要其中的 object category 信息，用来生成 80 维 multi-hot label。

注意：不一定存在一个叫 `instance/` 的文件夹。师兄说的 “instance 这里有 80 类标签”，大概率指的就是这两个 `instances_*.json` 文件。

---

## 4. nsdId、cocoId、cocoSplit 怎么串起来？

关键表：

```bash
/mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD/nsddata/experiments/nsd/nsd_stim_info_merged.csv
```
这个表里每张 NSD 图片都有：

```text
nsdId
cocoId
cocoSplit
shared1000
```

含义：

```text
nsdId     = NSD 里这张 stimulus image 的编号
cocoId    = 这张图在 COCO 里的 image id
cocoSplit = 这张图来自 train2017 还是 val2017
shared1000 = 是否属于所有被试都看过的 shared1000 test images
```

标签生成逻辑：

```text
拿一个 nsdId
↓
去 nsd_stim_info_merged.csv 查 cocoId 和 cocoSplit
↓
如果 cocoSplit == train2017：
    去 instances_train2017.json 找这个 cocoId 的标注
如果 cocoSplit == val2017：
    去 instances_val2017.json 找这个 cocoId 的标注
↓
收集这张图中出现过的 object categories
↓
转换成 80 维 multi-hot label
```

注意：

- COCO 原始 `category_id` 不一定是连续的 0..79。
- 需要建立稳定映射：

```text
COCO category_id → contiguous class_index 0..79
```

建议保存：

```bash
outputs/coco80_labels/category_mapping.json
outputs/coco80_labels/nsd_coco80_labels.hdf5
```

`nsd_coco80_labels.hdf5` 至少包括：

```text
nsd_ids       shape = (N,)
labels        shape = (N, 80)
coco_ids      shape = (N,)
coco_splits   shape = (N,)
shared1000    shape = (N,)
```

---

## 5. image 本体在本任务中的作用

这次任务里，**image pixels 不作为模型输入**。

也就是说：

- 不要把图片像素输入 MLP。
- 不要用 image embedding 作为训练 target。
- 不要做 brain-image retrieval。
- 不要做 reconstruction。

image 的作用只是生成标签：

```text
nsdId
→ 对应 COCO image
→ COCO annotation
→ 80 维 multi-hot label
```

因此本任务的真正训练对是：

```text
MindEye2 brain feature → COCO80 multi-hot label
```

而不是：

```text
brain embedding → image embedding
```

---

## 6. MindEye2 预训练权重（权重这一部分我会在另一个文件里重新说明当前情况）❌️🌿

这次使用官方 MindEye2 已训练好的 subject checkpoint 作为 frozen feature extractor。

主线使用 40-session 版本：

```text
final_subj01_pretrained_40sess_24bs
final_subj02_pretrained_40sess_24bs
final_subj05_pretrained_40sess_24bs
final_subj07_pretrained_40sess_24bs
```

每个 checkpoint 目录里应该有：

```text
last.pth
```

建议本地 checkpoint root：

```bash
/mnt/dataset3/nzh/ffm/MindEyeV2/pretrained/mindeye2/train_logs
```

期望目录结构：

```bash
/mnt/dataset3/nzh/ffm/MindEyeV2/pretrained/mindeye2/train_logs/final_subj01_pretrained_40sess_24bs/last.pth
/mnt/dataset3/nzh/ffm/MindEyeV2/pretrained/mindeye2/train_logs/final_subj02_pretrained_40sess_24bs/last.pth
/mnt/dataset3/nzh/ffm/MindEyeV2/pretrained/mindeye2/train_logs/final_subj05_pretrained_40sess_24bs/last.pth
/mnt/dataset3/nzh/ffm/MindEyeV2/pretrained/mindeye2/train_logs/final_subj07_pretrained_40sess_24bs/last.pth
```

如果权重不存在，请写清楚缺少哪些文件，并提供只下载这 4 个 checkpoint 的脚本或命令。

不要默认整个 HuggingFace train_logs 都已经下载好了。也不要一上来下载整个 115GB 目录。

### 重要口径说明

如果使用：

```text
final_subjXX_pretrained_40sess_24bs
```

这说明这个 subject 的 MindEye2 checkpoint 已经在该 subject 的数据上 fine-tuned 过。

所以本实验是：

```text
official pretrained frozen-feature baseline
```

不是 strict no-target-data cross-subject zero-shot。

但这符合师兄当前要求：冻结 MindEye2，先提 feature，再训练 MLP。

---

## 7. 提取 MindEye2 哪一层 feature？

默认优先提取：

```text
retrieval submodule output / image-space brain embedding
```

原因：

MindEye2 的 retrieval submodule 本来就是为了产生语义化的 CLIP-fMRI embedding，用于 image retrieval。因此这一层最适合拿来做 COCO80 object category 分类。

请把 feature layer 做成参数：

```bash
--feature_layer retrieval
```

可选 feature layer：

```text
retrieval
backbone_output
shared_latent_4096
```

第一版主线优先实现 `retrieval`。

如果 feature 是 token 形式，例如：

```text
(N, tokens, dim)
```

需要额外保存 pooled feature：

```text
mean over token dimension → (N, dim)
```

第一版 MLP 使用 pooled feature，不要直接 flatten 巨大 token 矩阵。

建议保存：

```text
features_pooled
```

如果方便，也可以保存：

```text
features_tokens
```

但 MLP 默认读取 `features_pooled`。

---

## 8. 样本单位和 fMRI repetition 处理

师兄明确说样本单位是：

```text
一个 nsdId，也就是一张 NSD stimulus image
```

所以最终样本不是 trial-level，而是 unique nsdId-level。

对于每个 subject + nsdId：

```text
subject + nsdId
↓
从 nsd_stim_info_merged.csv 找 subjectX_rep0 / subjectX_rep1 / subjectX_rep2
↓
转换为 HDF5 row index
↓
读取 subjXX_nsdgeneral.hdf5 里的 voxels
↓
聚合 repetition
↓
得到一个 nsdId-level feature
```

聚合方式第一版用：

```text
mean over valid repetitions
```

当前 HDF5 只有 27750 rows，不是完整 30000 rows，所以有些 rep row 可能超出 HDF5 长度。必须过滤掉无效 row，并记录统计。

每个 subject 都要打印：

```text
subject
num train nsdId requested
num train nsdId valid
num test/shared1000 nsdId requested
num test/shared1000 nsdId valid
num missing due to invalid rep rows
```

如果 shared1000 过滤后只剩 982 个有效样本，就报告：

```text
N=982
```

不要硬写 1000。

⚠️这里具体数值需要你去检查一下，然后标注出来
---

## 9. Feature extraction 阶段

请实现一个离线 feature extraction 脚本：

```bash
tools/coco80_extract_mindeye2_features.py
```

功能：

1. 读取 subject 的 HDF5 voxels。
2. 读取对应的官方 MindEye2 checkpoint。
3. 冻结 MindEye2。
4. 提取指定 feature layer。
5. 按 nsdId 聚合 repetitions。
6. 附上 COCO80 labels。
7. 保存 feature 和 metadata。

命令可参考（不应照搬，你根据自己的思考，我需要手动指定GPU，并且我还需要尽可能降低显存，所以可能四个sub分开弄更好？我也不清楚，你自己思考）：

```bash
python tools/coco80_extract_mindeye2_features.py \
  --repo_root /mnt/dataset3/nzh/ffm/MindEyeV2 \
  --nsd_root /mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD \
  --stim_info /mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/voxel/NSD/nsddata/experiments/nsd/nsd_stim_info_merged.csv \
  --checkpoint_root /mnt/dataset3/nzh/ffm/MindEyeV2/pretrained/mindeye2/train_logs \
  --subjects 1 2 5 7 \
  --feature_layer retrieval \
  --output_dir /mnt/dataset3/nzh/ffm/MindEyeV2/features/mindeye2_coco80 \
  --device cuda
```

建议输出：

```bash
features/mindeye2_coco80/subj01_features.hdf5
features/mindeye2_coco80/subj02_features.hdf5
features/mindeye2_coco80/subj05_features.hdf5
features/mindeye2_coco80/subj07_features.hdf5
```

每个 HDF5 至少包括：

```text
nsd_ids
features_pooled
labels
is_shared1000
coco_ids
coco_splits
valid_rep_count
split
feature_layer
checkpoint_name
```

请加 smoke 模式：

```bash
--max_samples_per_subject 64
```

用于快速验证链路。

---

## 10. MLP 下游训练阶段

请实现一个只读取 cached features 的训练脚本：

```bash
tools/coco80_train_mlp.py
```

这个脚本不能加载或运行 MindEye2。

输入：

```bash
features/mindeye2_coco80/subjXX_features.hdf5
```

模型结构建议：

```text
features_pooled
→ LayerNorm
→ Linear(feature_dim, hidden_dim)
→ GELU 或 ReLU
→ Dropout
→ Linear(hidden_dim, 80)
```

默认超参建议：

```text
hidden_dim = 1024 或 2048
dropout = 0.2
optimizer = AdamW
lr = 1e-3
batch_size = 256 或 512
loss = BCEWithLogitsLoss(pos_weight=...)
threshold = 0.5
best checkpoint by val mAP
```

`pos_weight` 从 training labels 统计：

```python
pos_weight[c] = num_negative[c] / max(num_positive[c], 1)
```

注意：只能用 train labels 统计，不能用 val/test。

---

## 11. train / val / test split

做 4 个 heldout fold：

```text
heldout sub1: train sub2/sub5/sub7 → test sub1
heldout sub2: train sub1/sub5/sub7 → test sub2
heldout sub5: train sub1/sub2/sub7 → test sub5
heldout sub7: train sub1/sub2/sub5 → test sub7
```

每个 fold：

### Train

使用 source subjects 的 non-shared images：

```text
is_shared1000 == False
```

即 3 个 source subjects 的 subject-specific train images。

### Val

从 source train 里随机抽 5%：

```text
val_ratio = 0.05
seed = 42
```

用于选择 best MLP checkpoint。

### Test

使用 heldout subject 的 shared1000：

```text
is_shared1000 == True
```

如果有效样本数不足 1000，就用实际过滤后的 N，并记录在结果里。

---

## 12. Metrics

每个 fold 计算并保存：

```text
mAP
micro-F1
weighted-F1
label accuracy
subset accuracy
```

解释：

```text
mAP:
多标签任务中常用的排序指标，看模型是否给真实正类更高分。

micro-F1:
把所有样本、所有类别混在一起算 F1。

weighted-F1:
每个类别分别算 F1，再按类别 support 加权平均。

label accuracy:
80 个标签逐项判断对不对，然后整体平均。

subset accuracy:
最严格，要求一张图的 80 个标签全部预测正确才算这张图正确。
```

计算方式：

- 对 logits 先 sigmoid 得到 probabilities。
- F1 和 accuracy 默认 threshold = 0.5。
- mAP 使用 probabilities。
- 如果某个类别在某个 split 没有 positive，不要崩溃，要记录 warning。

---

## 13. 结果保存

输出目录：

```bash
outputs/coco80_mindeye2_mlp/
```

保存：

```bash
outputs/coco80_mindeye2_mlp/results_per_fold.csv
outputs/coco80_mindeye2_mlp/results_summary.json
outputs/coco80_mindeye2_mlp/config.json
outputs/coco80_mindeye2_mlp/fold_sub1/best.pt
outputs/coco80_mindeye2_mlp/fold_sub2/best.pt
outputs/coco80_mindeye2_mlp/fold_sub5/best.pt
outputs/coco80_mindeye2_mlp/fold_sub7/best.pt
```

`results_per_fold.csv` 至少包含：

```text
baseline
feature_layer
heldout_subject
train_subjects
n_train
n_val
n_test
mAP
micro_f1
weighted_f1
label_accuracy
subset_accuracy
threshold
checkpoint_used
feature_dim
```

最后在终端打印一个 compact table，方便直接截图/汇报。

---

## 14. 需要创建的脚本

请创建或更新以下文件：

```bash
tools/coco80_build_labels.py
tools/coco80_extract_mindeye2_features.py
tools/coco80_train_mlp.py
scripts/run_coco80_mindeye2_feature_smoke.sh
scripts/run_coco80_mindeye2_extract_all.sh
scripts/run_coco80_mindeye2_mlp_allfolds.sh
```

可选工具：

```bash
tools/coco80_inspect_features.py
```

Smoke 脚本要完成：

1. 构建或检查 COCO80 labels。
2. 对每个 subject 提取很小一部分 feature，比如 32 或 64 个 nsdId。
3. 跑一个 heldout fold，例如 heldout sub1。
4. MLP 只训练 1 epoch。
5. 打印 metrics，并确认不会 crash。

不要在 smoke 通过前直接启动完整任务。

---

## 15. 禁止事项

请不要做以下事情：

- 不要训练 MindEye2。
- 不要 full fine-tune MindEye2。
- 不要更新 MindEye2 backbone 参数。
- 不要做 retrieval。
- 不要做 reconstruction。
- 不要加载 SDXL。
- 不要使用 diffusion prior 做下游训练。
- 不要计算 brain-image cosine retrieval。
- 不要把 image pixels 作为 MLP 输入。
- 不要在 MLP 每个 epoch 里重复跑 MindEye2。
- 不要默认 test N 一定是 1000，必须记录实际有效样本数。
- 不要默认 COCO category_id 是连续 0..79。

---

## 16. 期望命令流程

### Smoke

```bash
cd /mnt/dataset3/nzh/ffm/MindEyeV2
source /home/ningzh/activate_mindeye2_4090.sh

bash scripts/run_coco80_mindeye2_feature_smoke.sh
```

### 完整 feature extraction

```bash
cd /mnt/dataset3/nzh/ffm/MindEyeV2
source /home/ningzh/activate_mindeye2_4090.sh

bash scripts/run_coco80_mindeye2_extract_all.sh
```

### 训练四个 heldout fold

```bash
cd /mnt/dataset3/nzh/ffm/MindEyeV2
source /home/ningzh/activate_mindeye2_4090.sh

bash scripts/run_coco80_mindeye2_mlp_allfolds.sh
```

---

## 17. 最终实验一句话总结

请实现：

```text
MindEye2 frozen feature + COCO80 MLP baseline
```

使用：

```text
subjects:
  1, 2, 5, 7

checkpoints:
  final_subj01_pretrained_40sess_24bs
  final_subj02_pretrained_40sess_24bs
  final_subj05_pretrained_40sess_24bs
  final_subj07_pretrained_40sess_24bs

input:
  subjXX_nsdgeneral.hdf5 / voxels

label:
  COCO80 multi-hot labels generated from instances_train2017.json / instances_val2017.json
  using nsd_stim_info_merged.csv

feature:
  frozen MindEye2 retrieval submodule output, pooled if token-shaped

classifier:
  MLP → 80 logits

loss:
  BCEWithLogitsLoss(pos_weight)

folds:
  heldout sub1, sub2, sub5, sub7

metrics:
  mAP, micro-F1, weighted-F1, label accuracy, subset accuracy
```

核心原则：

> MindEye2 只用于离线提取 cached fMRI features；真正的 COCO80 训练只在 cached features 上训练一个小 MLP。
