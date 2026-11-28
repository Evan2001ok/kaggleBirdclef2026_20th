# BirdCLEF+ 2026 · 20th / 4,094 (Silver)

**English** | [简体中文](README.zh-CN.md)

My training and inference notebooks for the Kaggle competition [BirdCLEF+ 2026 – Acoustic Species Identification in the Pantanal](https://www.kaggle.com/competitions/birdclef-2026) (Cornell Lab of Ornithology, Mar – Jun 2026).

**Highlights**
- Best single model: **LB 0.889 → 0.935** (0.938 with time-shift TTA). The gains came from distilling Perch v2 embeddings into a CNN student and from three-stage self-distillation over about 21K unlabeled soundscape chunks.
- CPU inference took about **30 min with the early HGNetV2-B4 baseline** and about **6–7 min with the final EfficientNetV2-S model**, exported PyTorch → ONNX → OpenVINO and run through an async inference queue. Part of this speed-up comes from the change of backbone, not only from the export.

## The competition

- **Task:** for every 5-second window of 1-minute field recordings from Brazil's Pantanal wetlands, predict the probability that each of **234 species** (birds, amphibians, mammals, reptiles, insects) is calling.
- **Data:**
  - `train_audio/`: focal recordings from xeno-canto and iNaturalist, resampled to 32 kHz, with weak labels at the file level.
  - `train_soundscapes/`: recordings from the same sites as the test set; a subset has expert labels for each 5 s segment.
  - The hidden test set has about 600 one-minute soundscapes.
  - Some species appear *only* in the labeled soundscapes, and the soundscape domain differs a lot from the focal recordings.
- **Metric:** macro ROC-AUC that skips classes with no positive labels.
- **Constraints:** code competition; inference on CPU only, within a fixed time budget.

## Pipeline

```
focal (rating ≥ 2.5 or iNat) + labeled soundscapes + unlabeled soundscapes (K=2 random 5 s chunks per file)
        │
        ▼
32 kHz, 5 s → log-mel (128 mels, n_fft 2048, hop 512) → BN → CNN backbone
        │                                                  ├─► GeM1d → AttBlock SED head → clipwise / framewise logits
        │                                                  └─► DistillHead → 1536-d embedding ◄── frozen Perch v2 (ONNX)
        ▼
Stage 1: baseline → Stage 2: self-distillation → Stage 3: + unlabeled soundscapes
        ▼
.pt → ONNX → OpenVINO IR → AsyncInferQueue (16 requests) + ±2.5 s shift TTA
```

### Model and loss
- **Backbones:** `tf_efficientnetv2_s.in21k` (initialised from vladimirsydor's BirdCLEF-2025 XC pre-trained SWA checkpoint, **+0.007**), plus `hgnetv2_b4` and `tf_efficientnet_b3.ns`, which were trained as ensemble candidates.
- **Head:** frequency-mean → learnable **GeM1d** → `AttBlock`, where `clipwise = Σ softmax(att(x)) · cla(x)` (a SED attention head).
- **Loss:**
  ```
  cls  = 0.5·BCE(clipwise, y) + 0.5·BCE(max_t framewise, y)
  dist = 1 − cos(student_emb, perch_emb)       # frozen Perch v2 teacher, MixUp-consistent targets
  loss = cls + 0.1·dist
  ```
- **Augmentation:** MixUp (α=1.0), FilterAugment (±6 dB random gain on 3–6 mel bands), CoarseDropout (one hole of 37.5% × 37.5%, p=0.7), horizontal flip (p=0.5). SpecAugment is turned off.
- **Training:** 4 folds, 30 epochs (5 warm-up), batch 64, AdamW lr 4e-4, OneCycle, AMP, EMA. Validation uses focal recordings only, so that all labeled soundscapes can go into training.

### Three-stage self-distillation
| Stage | What changes | LB |
|---|---|---:|
| S1 | Baseline with Perch distillation | 0.925 |
| S2 | The frozen S1 model labels the training data online; its soft labels are blended with the ground truth | 0.928 |
| S3 | Adds about 21K **unlabeled** soundscape chunks (K=2 per file, random crops across the full file) | **0.935** |

```
p = sigmoid(teacher(x));  p = p·[p > 0.4] + p²;  y' = 0.5·p + 0.5·y
```

### Score progression
| Version | LB |
|---|---:|
| Public 20 s HGNetV2-B4 kernel (starting point) | 0.895 |
| 5 s HGNetV2-B4 baseline (about 30 min inference) | 0.889–0.904 |
| EffB0 + EMA | 0.900 |
| + Perch v2 distillation | 0.911 |
| HGNetV2-B1 + GeM1d | 0.916 |
| EffV2-S + MixUp + Gaussian-smoothing post-processing | 0.923 |
| + XC pre-training, CoarseDropout and flip | 0.925 |
| + S2 / S3 self-distillation | 0.928 / **0.935** |
| EffV2-S + ±2.5 s shift TTA | **0.938** |
| Other candidates: HGNetV2-B4 S3 / EffV2-S 10 s S3 / EffB3 S2 | 0.934 / 0.931 / 0.920 |

**Things that did not help (10 s variant):** fewer epochs, two-segment Perch distillation, centre-cropping 5 s, a lower learning rate. What did help: a depthwise Conv1d (k=5) in the attention branch, and stronger augmentation.

### Inference
- Inside the notebook, the `.pt` model is exported with `torch.onnx.export` (dynamic batch and time axes) and converted to OpenVINO IR.
- Mel spectrograms are computed in parallel (`joblib`, 4 workers), and inference runs through `ov.AsyncInferQueue(model, 16)`, whose callbacks write each result back to its original index.
- **Shift TTA:** a second pass uses windows shifted by 2.5 s. The final score for each window is `0.25·prev_shift + 0.5·orig + 0.25·next_shift`, averaged as probabilities; folds can optionally be rank-averaged.

## Files
- `birdclep (1).ipynb`: all training variants (the public 20 s kernel, the 5 s baseline, EffB0, EffV2-S, HGNetV2-B4, EffB3, the 10 s variant, and stages S1, S2 and S3). The LB score of each variant is noted in its cell docstring.
- `birdfinal_inference (1).ipynb`: model zoo, pseudo-label stage, and OpenVINO inference for each backbone.
