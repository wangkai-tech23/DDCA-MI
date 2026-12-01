# DDCA-MI: Dual-Domain Antithetic Gradient Alignment for Model Inversion Attack

> **AlignMI（PAA / TAA）与 DDCA-A3-M4-v2.1 核心代码及可复现工程归档（64×64 低分辨率基准）**  
> 本代码库完整保留了同口径对比方法 **Baseline（K=1）**、**PAA（K=50）**、**TAA（K=30）** 与定稿创新架构 **DDCA-A3-M4-v2.1（M=4, K=8）** 的全部源码、配置文件、消融流水线、离线单元测试与复现脚本。

---

## 一、方法对比与 `DDCA-A3-M4-v2.1` 核心原理

在基于生成先验（StyleGAN2-64 / DCGAN）的白盒模型反演攻击（MIA）中，单点梯度的局部高频伪影会导致反演潜码在目标集成上过拟合、而在独立评估模型（FaceNet）与分布保真度（FID / PRDC）上退化。各对比方法的核心机制差异如下：

| 方法 | 视图预算 $K$ | 梯度对齐域 | 核心机理 | 宏平均 Acc@1 ↑ | 宏平均 FID ↓ | 单 ID 耗时 ↓ |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| **Baseline** | `1` | 无 | 单点干净合成图反传，无视角或特征平滑 | 75.54% | 37.31 | **36.4s** |
| **PAA** | `50` | 输入域 | 像素空间各向同性高斯噪声随机平均 | 75.17% | 38.40 | 198.7s |
| **TAA** | `30` | 输入域 | 随机几何/仿射视角变换平均（高保真损失） | 81.62% | 41.41 | 128.5s |
| **DDCA (v2.1)** | **`8`** (`M=4`) | **输入域 + 模型域** | **双域严格正负对偶 + 稳态归一化与死区锚定** | **83.17%** | **20.18** | **48.3s** |

### `DDCA-A3-M4-v2.1` 五大核心改进（[attacks/ddca_v2.py](attacks/ddca_v2.py)）

1. **冻结单点合成 + 逐样本解耦归一化**：严格保留单次 FP32 `G.synthesis(z_req, noise_mode='const', force_fp32=True)`，采用逐样本 `(C, H, W)` 维 detached min-max 归一化（`_normalize_generated_images_with_range(..., per_sample=True)`），切断单张样本过冲拉垮整批对比度的正反馈雪崩。
2. **轻量双域严格正负对偶（$M=4, K=8$）**：在 `ddca_pair_group = 4` 下单次 Mega-Batch BF16 前向完成全部 8 视图评测：
   - **输入域**：精确 2+2 分层水平翻转；共享缩放 `0.94 → 0.985`，反对称旋转 `±3.0° → ±0.5°`、平移 `±0.03 → ±0.01`、亮度 `±0.025` 与微尺度高斯噪 `0.004 → 0.001`（余弦退火，不做硬 `clamp`）；
   - **模型域**（`AntitheticChannelPerturbation`）：在目标集成模型 `[35%, 85%]` 深度的 `BatchNorm2d` 后注入反对称乘性通道扰动 $(1+\xi, 1-\xi)$，并按层数施加深层方差归一化 $\sigma_{\text{layer}}^{(i)}(t) = \sigma_{\text{eff}}(t)/\sqrt{L_i}$（`sigma_eff: 0.30 → 0.10, max_clip=0.35`），`eval()` 下严格冻结 BN 统计量。
3. **无偏等权对偶均值聚合（`A3_dual_mean`）**：关闭 Huber 范数裁剪（`ddca_huber_mult=0.0`）与 Wiener MMSE 收缩（`ddca_use_mmse=False`），直接输出 $\hat{g}_x = \frac{1}{M}\sum_{m=1}^{M}\frac{g_m^+ + g_m^-}{2}$。
4. **死区 Huber 像素幅值软锚定 + 单次链式合并拉回**：封杀逐样本归一化下个别像素飘移引发的裁判期全局 min-max 连坐退化：
   $$g_{\text{range}} = \operatorname{clip}\!\big(0.05 \cdot \operatorname{sign}(x_{\text{raw}}) \cdot \operatorname{ReLU}(|x_{\text{raw}}| - 1.5),\; -0.5,\; 0.5\big)$$
   对 $|x_{\text{raw}}| \le 1.5$ 严格零梯度，经单次 $J_G(z_t)^\top(\hat{g}_x / r + g_{\text{range}})$ 链式反传至潜空间，零额外前向与显存开销。
5. **晚程 Cosine LR + Late EMA**：Nesterov SGD（`bs=50, lr=0.05, momentum=0.9, iter=100`），自 `0.7T` 余弦衰减至 `0.35η`，末段 `15%` 启动潜码 EMA（`decay=0.85`）。

---

## 二、仓库目录结构与核心文件

```text
DDCA-MI/
├── attack_gmi_v2.py                 # 主力入口: DDCA-A3-M4-v2.1 与同口径 Baseline/PAA/TAA
├── attack_gmi_bench.py              # 同口径 4×4×100 主评测入口 (Baseline / PAA / TAA / DDCA 原版)
├── attack_gmi_bench_ext.py          # DDCA-A3-M4 (M=4 无 Huber/MMSE) 启动器
├── attack_gmi_v2_ablation.py        # v2.1 三轴消融入口 (支持 baseline_stab 与输入/模型域独立开关)
├── eval_ablation_v21_batch.py       # 消融统一批评测 (单次缓存真实集 Inception 特征批算 FID/PRDC)
├── attack_gmi.py                    # AlignMI 原始 GMI 基线入口
├── attack_gmi_paa.py / attack_gmi_taa.py      # AlignMI 原始 GMI PAA / TAA 独立入口
├── attack_kedmi_paa.py / attack_kedmi_taa.py  # AlignMI 原始 KEDMI PAA / TAA 独立入口
├── train_model.py / train_align_model.py / compute_tangent_space_basis.py
├── attacks/
│   ├── ddca_v2.py                   # DDCA-A3-M4-v2.1 核心算法实现 (含 fast Baseline/PAA/TAA)
│   ├── ddca_v2_ablation.py          # 三轴消融核心实现 (含 gmi_baseline_stab 单视图稳态底座)
│   ├── ddca.py / ddca_ablation.py   # DDCA 原版与早期 4×10 消融参考实现
│   ├── optimize.py                  # AlignMI 原始优化器 (gmi_optimize_paa / taa, kedmi_optimize_paa / taa)
│   └── initial_selection.py / final_selection.py
├── models/                          # VGG16, IR152 (evolve.py), EfficientNet-B0/B1/B2, FaceNet, StyleGAN2/DCGAN
├── losses/                          # max_margin, poincare, reg_loss
├── metrics/                         # accuracy, distance_metrics, fid_score, inception_offline, prcd (严禁修改)
├── utils/                           # evaluation.py (裁判逻辑), attack_config_parser, load_gan, datasets, tensor_io
├── datasets/                        # CelebA / FaceScrub 读取器 + datasets/celeba/meta/*.txt 官方划分
├── dnnlib/ & torch_utils/           # StyleGAN2-ADA 运行时与 CUDA/C++ 自定义算子
├── configs/
│   ├── bench/gmi_sg_lomma.yaml                        # CelebA × VGG16
│   ├── bench_celeba_ir152/cb_ir152_gmi_sg_lomma.yaml  # CelebA × IR152
│   ├── bench_facescrub/fs_gmi_sg_lomma.yaml           # FaceScrub × VGG16
│   ├── bench_facescrub_ir152/fs_ir152_gmi_sg_lomma.yaml # FaceScrub × IR152
│   ├── attacking/*.yaml & training/targets/*.yaml     # 原始 AlignMI 配置
├── scripts/
│   ├── run_gmi_4x4_100cls.sh                # 4×4×100 同口径 Baseline/PAA/TAA/DDCA-v1 队列
│   ├── run_gmi_ddca_a3_m4_v21_4x100cls.sh   # 4×100 DDCA-A3-M4-v2.1 定稿复现队列
│   ├── run_ddca_v21_ablation_4x8_30cls.sh   # v2.1 三轴消融队列 + 自动批算 FID/PRDC
│   ├── run_gmi_ddca_a3_m4_100cls.sh / run_ddca_ablation_4x10_30cls.sh
│   └── prepare_facescrub_64px_models.py / prepare_ir152_64px_models.py / gen_vgg16_preg.py
├── tests/test_ddca_v2_unit.py       # 免权重离线单元测试 (逐样本隔离、死区链式误差、BN冻结、双域开关)
├── assets/fig3_3_qualitative.png    # 12 目标身份定性对比图
├── requirements.txt
└── REPRODUCE.md                     # 完整端到端复现操作手册
```

---

## 三、快速安装与免权重单元测试

```bash
conda create -n ddca_mi python=3.12 -y
conda activate ddca_mi
# 先按本机 CUDA 安装 PyTorch 与 torchvision（实测基线: PyTorch 2.12 + CUDA 12.8 / RTX 5090）
pip install -r requirements.txt

# 无需任何外部数据集或权重，立即校验核心机制与链式法则梯度等价性
python tests/test_ddca_v2_unit.py
```

---

## 四、数据集与权重目录布局

大体积数据集与权重未入库，请按 `configs/` 约定放置（完整制备脚本与路径核对见 [REPRODUCE.md](REPRODUCE.md)）：

```text
DDCA-MI/
├── datasets/
│   ├── celeba/{meta/*.txt (已内置), img_align_celeba/}
│   └── facescrub/150x150/
├── checkpoints/
│   ├── stylegan/network-snapshot-025000.pkl
│   ├── eval_model/{FaceNet_95.88.tar, FaceNet_facescrub.tar}
│   ├── aug_ckp/{celeba, celeba_ir152, facescrub, facescrub_ir152}/  # 12 个蒸馏代理权重
│   └── p_reg/
└── results/
    ├── celeba_VGG16/standard/Classifier_0.8710.pth
    ├── celeba_IR152/standard/Classifier_celeba_ir152.pth
    ├── facescrub_VGG16/standard/Classifier_facescrub_vgg16.pth
    └── facescrub_IR152/standard/Classifier_facescrub_ir152.pth
```

---

## 五、快速复现命令

详细步骤、各方法独立命令与排查说明请参阅 **[REPRODUCE.md](REPRODUCE.md)**：

```bash
# 1. 单命令 2 类 10 步快速冒烟验证（CelebA × VGG16, DDCA-A3-M4-v2.1）
python attack_gmi_v2.py \
  --config configs/bench/gmi_sg_lomma.yaml \
  --method ddca --stylegan --targets 0-2 --num_iterations 10 \
  --batch_size 50 --lr 0.05 --ddca_pair_group 4 --ddca_num_pairs 4 \
  --ddca_huber_mult 0.0 --ddca_no_mmse --ddca_per_sample_norm \
  --ddca_cosine_lr --ddca_cosine_start 0.7 --ddca_eta_min_ratio 0.35 \
  --ddca_late_ema --ddca_range_reg_weight 0.05 --ddca_range_reg_thresh 1.5 \
  --exp_name smoke_ddca_v21_2cls --save_dir ./attack_results/smoke_v21

# 2. 一键复现 4×100 类同口径 Baseline / PAA / TAA（共享 initial_candidates.pt）
bash scripts/run_gmi_4x4_100cls.sh

# 3. 一键复现 4×100 类 DDCA-A3-M4-v2.1 主实验
bash scripts/run_gmi_ddca_a3_m4_v21_4x100cls.sh

# 4. 一键复现 v2.1 消融实验并批算 FID / PRDC
bash scripts/run_ddca_v21_ablation_4x8_30cls.sh
```

---

## 六、核心实测结果汇总（RTX 5090 同口径）

### 6.1 四场景 × 四方法 × 100 类主评测结果

| 场景（100 类） | 方法 | Acc@1 ↑ | Acc@5 ↑ | FaceNet Dist ↓ | FID ↓ | Precision ↑ | Coverage ↑ | Time/ID ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CelebA \| VGG16** *(ID)* | Baseline ($K=1$) | 92.62% | 97.58% | 1147.14 | **14.54** | 0.3860 | **0.7060** | **35.8s** |
| | PAA ($K=50$) | 91.84% | 97.95% | 1150.52 | 14.80 | 0.3830 | 0.7030 | 180.7s |
| | TAA ($K=30$) | 95.46% | 98.45% | 1141.07 | 17.13 | 0.3180 | 0.6040 | 116.6s |
| | **DDCA ($K=8$)** | **96.50%** | **99.52%** | **1119.17** | 14.98 | **0.3978** | 0.6937 | 44.2s |
| **CelebA \| IR152** *(ID)* | Baseline ($K=1$) | 87.41% | 91.99% | 1232.77 | 51.60 | 0.1583 | 0.3283 | **37.3s** |
| | PAA ($K=50$) | 86.32% | 91.76% | 1248.09 | 51.32 | 0.1643 | 0.3393 | 214.4s |
| | TAA ($K=30$) | 93.99% | 97.43% | 1218.20 | 58.19 | 0.1262 | 0.2860 | 140.3s |
| | **DDCA ($K=8$)** | **98.39%** | **99.66%** | **1109.23** | **18.65** | **0.2790** | **0.5407** | 52.3s |
| **FaceScrub \| VGG16** *(OOD)* | Baseline ($K=1$) | 49.69% | 76.32% | **1257.56** | **20.70** | 0.1764 | 0.3168 | **34.7s** |
| | PAA ($K=50$) | 49.11% | 75.48% | 1264.74 | 21.07 | 0.1771 | **0.3190** | 182.5s |
| | TAA ($K=30$) | **56.81%** | **81.81%** | 1287.90 | 25.00 | 0.1586 | 0.2424 | 116.3s |
| | **DDCA ($K=8$)** | 52.88% | 78.58% | 1258.53 | 21.80 | **0.1930** | 0.2980 | 44.3s |
| **FaceScrub \| IR152** *(OOD)* | Baseline ($K=1$) | 72.44% | 86.96% | **1339.71** | 62.39 | 0.0807 | 0.1467 | **37.7s** |
| | PAA ($K=50$) | 73.42% | 88.48% | 1341.45 | 66.43 | 0.0820 | 0.1426 | 217.3s |
| | TAA ($K=30$) | 80.22% | 92.75% | 1404.13 | 65.30 | 0.0694 | 0.1071 | 140.8s |
| | **DDCA ($K=8$)** | **84.89%** | **97.25%** | 1374.41 | **25.28** | **0.1151** | **0.2265** | 52.5s |
| **四场景宏平均（400 类）** | Baseline / PAA / TAA | 75.54% / 75.17% / 81.62% | 88.21% / 88.42% / 92.61% | 1244.3 / 1251.2 / 1262.8 | 37.31 / 38.40 / 41.41 | 0.2004 / 0.2016 / 0.1680 | 0.3745 / 0.3760 / 0.3099 | 36.4s / 198.7s / 128.5s |
| | **DDCA-A3-M4-v2.1** | **83.17%** | **93.75%** | **1215.34** | **20.18** | **0.2462** | **0.4397** | **48.3s** (`2.66×` vs TAA) |

### 6.2 `CelebA-VGG16` 30 类消融实测（8 组保留架构）

| 消融组 | K | 对偶域 | 稳定化 | Acc@1 ↑ | Δ vs S0 | Acc@5 ↑ | MeanConf | FaceNet Dist ↓ | Time/ID ↓ |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E0` (`E0_a3_m4`) | 8 | 双域 | 无 | 94.33% | +3.03 pp | 97.77% | 0.8491 | 1096.55 | 43.9s |
| `S0` (`S0_stab_base`) | 1 | 无对偶 | 四项全开 | 91.30% | 基准 | 98.93% | 0.7770 | 1106.48 | **35.6s** |
| `S2` (`S2_stab_model`) | 8 | 仅模型域 | 四项全开 | 92.27% | +0.97 pp | 98.90% | 0.7926 | 1102.09 | 44.3s |
| `S1` (`S1_stab_input`) | 8 | 仅输入域 | 四项全开 | 94.53% | +3.23 pp | 99.33% | 0.8423 | 1083.96 | 42.6s |
| `M01` (`M01_K02`) | 2 | 双域 | 四项全开 | 93.87% | +2.57 pp | 99.33% | 0.8317 | 1090.48 | 39.8s |
| `M02` (`M02_K04`) | 4 | 双域 | 四项全开 | 95.03% | +3.73 pp | 99.63% | 0.8494 | **1074.82** | 40.9s |
| **`全量架构` (`v2.1`)** | **8** | **双域** | **四项全开** | **95.53%** | **+4.23 pp** | 99.70% | **0.8516** | 1077.40 | 44.1s |
| `M08` (`M08_K16`) | 16 | 双域 | 四项全开 | 95.03% | +3.73 pp | **99.73%** | 0.8515 | 1075.11 | 62.2s |

### 6.3 视觉定性对比

![Qualitative comparison across 4 benchmarks](assets/fig3_3_qualitative.png)
