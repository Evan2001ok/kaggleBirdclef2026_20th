# BirdCLEF+ 2026 · 第 20 名 / 4,094（银牌）

[English](README.md) | **简体中文**

这是我在 Kaggle 比赛 [BirdCLEF+ 2026 – Acoustic Species Identification in the Pantanal](https://www.kaggle.com/competitions/birdclef-2026)（主办方康奈尔鸟类学实验室，2026 年 3 月至 6 月）中的训练和推理 notebook。

**亮点**
- 最佳单模 **LB 0.889 → 0.935**（加时间移位 TTA 后 0.938）。提升主要来自两方面：把 Perch v2 的嵌入蒸馏到 CNN 学生模型；用三阶段自蒸馏利用约 21K 个无标注声景片段。
- CPU 推理耗时：早期 HGNetV2-B4 基线约 **30 分钟**，最终的 EfficientNetV2-S 模型约 **6–7 分钟**（PyTorch → ONNX → OpenVINO 导出，加异步推理队列）。其中一部分提速来自更换骨干网络，不全是导出优化的功劳。

## 比赛简介

- **任务**：巴西潘塔纳尔湿地的野外录音每段 1 分钟，要求对其中每个 5 秒窗口，预测 **234 个物种**（鸟类、两栖、哺乳、爬行、昆虫）各自出现的概率。
- **数据**：
  - `train_audio/`：来自 xeno-canto 和 iNaturalist 的单物种焦点录音，已重采样到 32 kHz，只有文件级的弱标签。
  - `train_soundscapes/`：与测试集同一批站点的录音，其中一部分有专家逐 5 秒片段的标注。
  - 隐藏测试集约有 600 段 1 分钟的声景录音。
  - 有些物种**只**出现在有标注的声景里；声景录音和焦点录音之间的域差异很大。
- **评估指标**：宏平均 ROC-AUC，跳过没有正样本的类别。
- **限制**：代码赛，推理只能用 CPU，且有时间上限。

## 流程

```
焦点录音（评分 ≥ 2.5 或来自 iNat）+ 有标注声景 + 无标注声景（每个文件随机取 K=2 个 5 秒片段）
        │
        ▼
32 kHz、5 秒 → 对数 mel 谱（128 mel，n_fft 2048，hop 512）→ BN → CNN 骨干
        │                                                    ├─► GeM1d → AttBlock SED 头 → 片段级 / 帧级 logits
        │                                                    └─► DistillHead → 1536 维嵌入 ◄── 冻结的 Perch v2（ONNX）
        ▼
阶段 1：基线 → 阶段 2：自蒸馏 → 阶段 3：加入无标注声景
        ▼
.pt → ONNX → OpenVINO IR → AsyncInferQueue（16 个并发请求）+ ±2.5 秒移位 TTA
```

### 模型与损失
- **骨干**：`tf_efficientnetv2_s.in21k`（用 vladimirsydor 在 BirdCLEF-2025 XC 数据上预训练的 SWA 权重初始化，**+0.007**）；另外训练了 `hgnetv2_b4` 和 `tf_efficientnet_b3.ns` 作为集成候选。
- **头部**：先沿频率轴取均值，再接可学习的 **GeM1d** 池化，最后是 `AttBlock`：`clipwise = Σ softmax(att(x)) · cla(x)`（SED 注意力头）。
- **损失**：
  ```
  cls  = 0.5·BCE(clipwise, y) + 0.5·BCE(max_t framewise, y)
  dist = 1 − cos(student_emb, perch_emb)       # 冻结的 Perch v2 教师；做 MixUp 时教师嵌入同步混合
  loss = cls + 0.1·dist
  ```
- **数据增强**：MixUp（α=1.0）、FilterAugment（随机 3–6 个 mel 频带各加 ±6 dB 增益）、CoarseDropout（1 个 37.5% × 37.5% 的遮挡块，p=0.7）、水平翻转（p=0.5）；关闭了 SpecAugment。
- **训练**：4 折，30 个 epoch（含 5 个 warmup），batch 64，AdamW lr 4e-4，OneCycle，AMP，EMA。验证集只用焦点录音，这样所有有标注的声景都能放进训练集。

### 三阶段自蒸馏
| 阶段 | 改动 | LB |
|---|---|---:|
| S1 | 基线，加 Perch 蒸馏 | 0.925 |
| S2 | 冻结的 S1 模型在线给训练数据打软标签，再与真实标签混合 | 0.928 |
| S3 | 加入约 21K 个**无标注**声景片段（每个文件 K=2 个，在整个文件范围内随机裁剪） | **0.935** |

```
p = sigmoid(teacher(x));  p = p·[p > 0.4] + p²;  y' = 0.5·p + 0.5·y
```

### 分数演进
| 版本 | LB |
|---|---:|
| 公开的 20 秒 HGNetV2-B4 kernel（起点） | 0.895 |
| 5 秒 HGNetV2-B4 基线（推理约 30 分钟） | 0.889–0.904 |
| EffB0 + EMA | 0.900 |
| + Perch v2 蒸馏 | 0.911 |
| HGNetV2-B1 + GeM1d | 0.916 |
| EffV2-S + MixUp + 高斯平滑后处理 | 0.923 |
| + XC 预训练、CoarseDropout、翻转 | 0.925 |
| + S2 / S3 自蒸馏 | 0.928 / **0.935** |
| EffV2-S + ±2.5 秒移位 TTA | **0.938** |
| 其他候选：HGNetV2-B4 S3 / EffV2-S 10 秒 S3 / EffB3 S2 | 0.934 / 0.931 / 0.920 |

**没有效果的尝试（10 秒版本）**：减少 epoch、把 Perch 改成两段分别蒸馏、改成中心裁剪 5 秒、调小学习率。有效的是：在注意力分支里加入深度可分离 Conv1d（k=5），以及加强数据增强。

### 推理
- 在 notebook 里用 `torch.onnx.export` 导出 `.pt` 模型（batch 维和时间维设为动态），再转换成 OpenVINO IR。
- mel 谱用 `joblib` 开 4 个进程并行计算；推理用 `ov.AsyncInferQueue(model, 16)`，回调函数按原始索引把结果写回。
- **移位 TTA**：额外跑一遍偏移 2.5 秒的窗口。每个窗口的最终分数 = `0.25·前移位 + 0.5·原始 + 0.25·后移位`，在概率上平均；各折之间可以选择秩平均。

## 文件说明
- `birdclep (1).ipynb`：所有训练版本（公开的 20 秒 kernel、5 秒基线、EffB0、EffV2-S、HGNetV2-B4、EffB3、10 秒版本，以及 S1、S2、S3 三个阶段），每个版本的 LB 分数写在对应 cell 开头的文档字符串里。
- `birdfinal_inference (1).ipynb`：模型库、伪标签阶段，以及各骨干的 OpenVINO 推理。
