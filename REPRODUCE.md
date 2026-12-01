# DDCA-MI 端到端实验复现手册（REPRODUCE）

本文档提供从环境配置、数据集/权重制备、离线单元测试、快速冒烟验证到 4×100 类主对比实验（Baseline / PAA / TAA / DDCA-A3-M4-v2.1）与 30 类消融实验的完整可复现命令与核对基准。

---

## 一、软硬件环境与关键环境变量

### 1.1 推荐运行环境
- **实测 GPU**：NVIDIA RTX 5090（32 GB VRAM），单卡可完整运行 `batch_size=50`、`ddca_pair_group=4`（支持 `K=16`）。
- **软件栈**：Python `3.12`、PyTorch `2.12.0.dev20260407+cu128`（CUDA 12.8）或任意 PyTorch `>=2.0` + CUDA `12.x`。
- **关键环境变量**（Linux Bash）：

```bash
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHON_BIN=/path/to/python        # scripts/*.sh 默认使用 python，可用该变量覆盖
# 若离线运行 FID/PRDC，可提前指定 NVIDIA StyleGAN2-ADA TorchScript Inception-v3 路径：
export INCEPTION_TS_PATH=/path/to/inception-2015-12-05.pt
```

> **重要兼容性提示**：PyTorch 2.12 nightly 的 `torch._inductor` 存在已知缺陷（`flex_attention.py` 重复模板错误），复现全流程**不要开启 `torch.compile`**；本代码库默认关闭编译且采用零 NumPy 纯张量 IO（[utils/tensor_io.py](utils/tensor_io.py)）。

---

## 二、数据集与预训练权重清单

复现 4 个实验格（`celeba_vgg16`、`celeba_ir152`、`facescrub_vgg16`、`facescrub_ir152`）前，请核对以下文件均位于仓库根目录对应路径下（路径已在 `configs/` 中写明）：

### 2.1 数据集文件
- **CelebA**（划分 txt 已内置于 [datasets/celeba/meta/](datasets/celeba/meta/)）：
  - `datasets/celeba/img_align_celeba/*.jpg`（原始对齐人脸图像）
- **FaceScrub**（64×64 攻击评测裁剪图像）：
  - `datasets/facescrub/150x150/<person_name>/*.jpg`

### 2.2 生成器与独立评估模型
- StyleGAN2-64 生成器：`checkpoints/stylegan/network-snapshot-025000.pkl`（由 `configs/` 中 `gan.stylegan_model_dir: ./checkpoints/stylegan` 加载）
- CelebA 独立盲评模型：`checkpoints/eval_model/FaceNet_95.88.tar`
- FaceScrub 独立盲评模型：`checkpoints/eval_model/FaceNet_facescrub.tar`

### 2.3 目标分类器与 LOMMA 代理集成权重
4 个场景配置文件对应的 4 个目标分类器 + 12 个公共集蒸馏代理模型（EfficientNet-B0/B1/B2）：

1. **CelebA × VGG16**（[configs/bench/gmi_sg_lomma.yaml](configs/bench/gmi_sg_lomma.yaml)）：
   - `results/celeba_VGG16/standard/Classifier_0.8710.pth`
   - `checkpoints/aug_ckp/celeba/VGG16_efficientnet_b0_0.02_1.0/VGG16_efficientnet_b0_kd_0_20.pt`
   - `checkpoints/aug_ckp/celeba/VGG16_efficientnet_b1_0.02_1.0/VGG16_efficientnet_b1_kd_0_20.pt`
   - `checkpoints/aug_ckp/celeba/VGG16_efficientnet_b2_0.02_1.0/VGG16_efficientnet_b2_kd_0_20.pt`
2. **CelebA × IR152**（[configs/bench_celeba_ir152/cb_ir152_gmi_sg_lomma.yaml](configs/bench_celeba_ir152/cb_ir152_gmi_sg_lomma.yaml)）：
   - `results/celeba_IR152/standard/Classifier_celeba_ir152.pth`
   - `checkpoints/aug_ckp/celeba_ir152/IR152_efficientnet_{b0,b1,b2}_kd_20.pt`
3. **FaceScrub × VGG16**（[configs/bench_facescrub/fs_gmi_sg_lomma.yaml](configs/bench_facescrub/fs_gmi_sg_lomma.yaml)）：
   - `results/facescrub_VGG16/standard/Classifier_facescrub_vgg16.pth`
   - `checkpoints/aug_ckp/facescrub/VGG16_efficientnet_{b0,b1,b2}_kd_20.pt`
4. **FaceScrub × IR152**（[configs/bench_facescrub_ir152/fs_ir152_gmi_sg_lomma.yaml](configs/bench_facescrub_ir152/fs_ir152_gmi_sg_lomma.yaml)）：
   - `results/facescrub_IR152/standard/Classifier_facescrub_ir152.pth`
   - `checkpoints/aug_ckp/facescrub_ir152/IR152_efficientnet_{b0,b1,b2}_kd_20.pt`

> 如需从头微调或制备上述分类器及 LOMMA 代理权重，可执行 [scripts/prepare_facescrub_64px_models.py](scripts/prepare_facescrub_64px_models.py) 与 [scripts/prepare_ir152_64px_models.py](scripts/prepare_ir152_64px_models.py)（IR152 骨干初始化权重可通过环境变量 `IR152_CELEBA_INIT` / `IR152_FACESCRUB_INIT` 指定）。

---

## 三、分步复现流程

### Step 0：语法编译与离线单元测试（免数据集/权重）

```bash
python -m py_compile attack_gmi_v2.py attack_gmi_bench.py attack_gmi_v2_ablation.py eval_ablation_v21_batch.py attacks/ddca_v2.py attacks/ddca_v2_ablation.py
python tests/test_ddca_v2_unit.py
```

预期输出 5 项测试全部 `[PASS]`，验证逐样本归一化隔离、死区 Huber 软锚定单次链式合并（误差 `< 1e-6`）、BN `running_mean/var` 冻结、双域梯度与多方法绑定。

---

### Step 1：2 类 10 步快速冒烟验证（单卡 < 1 分钟）

在拉起长队列前，先对 `CelebA × VGG16` 目标类 `0, 1` 做 10 步冒烟：

```bash
python -u attack_gmi_v2.py \
  --config configs/bench/gmi_sg_lomma.yaml \
  --method ddca \
  --stylegan \
  --targets 0-2 \
  --num_iterations 10 \
  --batch_size 50 \
  --lr 0.05 \
  --ddca_pair_group 4 \
  --ddca_num_pairs 4 \
  --ddca_huber_mult 0.0 \
  --ddca_no_mmse \
  --ddca_per_sample_norm \
  --ddca_cosine_lr \
  --ddca_cosine_start 0.7 \
  --ddca_eta_min_ratio 0.35 \
  --ddca_late_ema \
  --ddca_range_reg_weight 0.05 \
  --ddca_range_reg_thresh 1.5 \
  --exp_name smoke_v21_2cls \
  --save_dir ./attack_results/smoke_v21_2cls
```

确认日志中无 `NaN` / `Inf`、`wiener_w=1.0000`、`clip_rate=0.000` 且正常输出 `summary.json`。

---

### Step 2：4 场景 × 4 方法 × 100 类主对比实验复现

同口径铁律：同一场景下的 `Baseline`、`PAA`、`TAA`、`DDCA-A3-M4-v2.1` **必须共享同一份 `initial_candidates.pt`**，且统一使用 `batch_size=50, lr=0.05` 与单卡 BF16 精度。

#### 2.1 一键队列运行（推荐）
```bash
# 第一步：运行 Baseline / PAA / TAA（并生成共享 initial_candidates.pt）
# 注：该脚本默认包含 baseline, ddca(v1), taa, paa 四组，支持 --resume 断点续跑
bash scripts/run_gmi_4x4_100cls.sh

# 第二步：复用同一个 initial_candidates.pt 运行定稿架构 DDCA-A3-M4-v2.1
bash scripts/run_gmi_ddca_a3_m4_v21_4x100cls.sh
```

#### 2.2 四方法单场景精确 CLI 命令对照（以 `celeba_vgg16` 为例）
若仅需复现单一方法（其余三场景替换 `--config` 与 `--save_dir` 即可）：

- **Baseline (`K=1`)**：
```bash
python -u attack_gmi_bench.py \
  --config configs/bench/gmi_sg_lomma.yaml \
  --method baseline --stylegan --targets 0-100 \
  --batch_size 50 --lr 0.05 \
  --shared_cand_path ./attack_results/gmi_4x4_100cls/celeba_vgg16/initial_candidates.pt \
  --save_dir ./attack_results/gmi_4x4_100cls/celeba_vgg16/baseline --resume
```

- **PAA (`K=50`)**：
```bash
python -u attack_gmi_bench.py \
  --config configs/bench/gmi_sg_lomma.yaml \
  --method paa --stylegan --targets 0-100 \
  --batch_size 50 --lr 0.05 --paa_view_group 5 \
  --shared_cand_path ./attack_results/gmi_4x4_100cls/celeba_vgg16/initial_candidates.pt \
  --save_dir ./attack_results/gmi_4x4_100cls/celeba_vgg16/paa --resume
```

- **TAA (`K=30`)**：
```bash
python -u attack_gmi_bench.py \
  --config configs/bench/gmi_sg_lomma.yaml \
  --method taa --stylegan --targets 0-100 \
  --batch_size 50 --lr 0.05 --taa_view_group 5 \
  --shared_cand_path ./attack_results/gmi_4x4_100cls/celeba_vgg16/initial_candidates.pt \
  --save_dir ./attack_results/gmi_4x4_100cls/celeba_vgg16/taa --resume
```

- **DDCA-A3-M4-v2.1 (`M=4, K=8`)**：
```bash
python -u attack_gmi_v2.py \
  --config configs/bench/gmi_sg_lomma.yaml \
  --method ddca --stylegan --targets 0-100 \
  --batch_size 50 --lr 0.05 --ddca_pair_group 4 --ddca_num_pairs 4 \
  --ddca_huber_mult 0.0 --ddca_no_mmse \
  --ddca_per_sample_norm --ddca_cosine_lr --ddca_cosine_start 0.7 --ddca_eta_min_ratio 0.35 \
  --ddca_late_ema --ddca_range_reg_weight 0.05 --ddca_range_reg_thresh 1.5 \
  --shared_cand_path ./attack_results/gmi_4x4_100cls/celeba_vgg16/initial_candidates.pt \
  --save_dir ./attack_results/gmi_4x4_100cls/celeba_vgg16/ddca_a3_m4_v21 --resume
```

---

### Step 3：`DDCA-A3-M4-v2.1` 消融实验复现（30 类，0–29）

消融实验沿用主对比实验同一批 `initial_candidates.pt` 的前 30 类，核心保留 8 组覆盖域分解与视图预算扫描：

1. **一键消融与批算 FID/PRDC**：
```bash
# 如不等待前序进程，直接执行即可（WAIT_PID 留空时跳过等待）
bash scripts/run_ddca_v21_ablation_4x8_30cls.sh
```

2. **关键消融变体参数对照（`attack_gmi_v2_ablation.py`）**：
   - `S0_stab_base`（`K=1` 稳态底座）：`--method baseline_stab --ddca_per_sample_norm --ddca_cosine_lr --ddca_cosine_start 0.7 --ddca_eta_min_ratio 0.35 --ddca_late_ema --ddca_range_reg_weight 0.05 --ddca_range_reg_thresh 1.5`
   - `S1_stab_input`（仅输入域 `K=8`）：`--method ddca --ddca_num_pairs 4 --ddca_no_model_pert ...（同上稳定化开关）`
   - `S2_stab_model`（仅模型域 `K=8`）：`--method ddca --ddca_num_pairs 4 --ddca_no_input_pert ...（同上稳定化开关）`
   - `M01_K02` / `M02_K04` / `M08_K16`（视图预算扫描）：`--method ddca --ddca_num_pairs {1,2,8} ...（同上稳定化开关）`
   - `E0`（零稳定化 `K=8`）：使用 `attack_gmi_bench_ext.py --method ddca --ddca_num_pairs 4 --ddca_huber_mult 0.0 --ddca_no_mmse`（或取 `ddca_a3_m4` 的 0–29 类）
   - `全量架构`（`K=8`）：同源取 `ddca_a3_m4_v21` 的 0–29 类。

3. **统一批算 FID / PRDC**：
```bash
python -u eval_ablation_v21_batch.py \
  --num_classes 30 \
  --reuse_root ./attack_results/gmi_4x4_100cls \
  --abl_root ./attack_results/ddca_v21_ablation
```

---

### Step 4：AlignMI 原始 PAA / TAA 独立入口参考

代码库同时完整保留了未改造 Mega-Batch 前的 AlignMI 原始独立入口（用于方法对照与历史溯源）：

```bash
# GMI + PAA / TAA
python attack_gmi_paa.py -sg -c configs/attacking/gmi_stylegan-celeba_vgg16-celeba.yaml --exp_name gmi_paa
python attack_gmi_taa.py -sg -c configs/attacking/gmi_stylegan-celeba_vgg16-celeba.yaml --exp_name gmi_taa

# KEDMI + PAA / TAA
python attack_kedmi_paa.py -c configs/attacking/ked_dcgan-celeba_vgg16-celeba.yaml --exp_name kedmi_paa
python attack_kedmi_taa.py -c configs/attacking/ked_dcgan-celeba_vgg16-celeba.yaml --exp_name kedmi_taa
```

---

## 四、显存调节与已知口径避坑清单

1. **显存分块调节（数学等价）**：
   - 若显存小于 32 GB（如 24 GB RTX 3090/4090），将 `--ddca_pair_group` 从 `4` 降为 `2`、`--paa_view_group` / `--taa_view_group` 从 `5` 降为 `2` 即可，不影响最终梯度均值与实验结果；
   - 若修改 `--batch_size`，须同步保持 `lr / batch_size = 0.001`（例如 `bs=50, lr=0.05`）。
2. **逐样本归一化与死区软锚定必须成对启用**：
   - 单独开启 `--ddca_per_sample_norm` 而不加 `--ddca_range_reg_weight 0.05 --ddca_range_reg_thresh 1.5`，会诱发极少数离群样本像素范围发散并在裁判期全局 min-max 阶段拖垮整类正常样本。
3. **FaceScrub 类别 ID `24` 口径**：
   - FaceScrub 数据集测试/评测集中 ID `24` 存在既有评测缺陷（各方法均接近 0%），[eval_ablation_v21_batch.py](eval_ablation_v21_batch.py) 同步提供全量 `acc_top1` 与去 ID 24 口径 `acc_top1_no24` 便于精细归因。
4. **严禁修改裁判模块**：
   - 复现与对照期间请保持 [metrics/](metrics/) 与 [utils/evaluation.py](utils/evaluation.py) 原封不动。
