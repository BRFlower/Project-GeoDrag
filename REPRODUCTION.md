# GeoDrag 复现报告

日期：2026-11-29

## 结论

在本地 DragBench（205 例）上完成了从推理到评测的全流程复现。**使用官方 `environment.yml` 对应的 py3.8 + torch 2.0.0 环境时，指标与论文 Table 1 高度一致**：

| 指标 | 论文值 | 官方环境（torch 2.0.0） | 快捷环境（torch 2.3.1） |
|---|---:|---:|---:|
| MD ↓ | 29.24 | **28.98** | 25.84 |
| IF ↑ | 0.847 | **0.8465** | 0.8421 |
| DAI_r1 ↓ | 0.128 | **0.1380** | 0.1295 |
| DAI_r10 ↓ | 0.120 | **0.1228** | 0.1150 |
| DAI_r20 ↓ | 0.111 | **0.1128** | 0.1082 |

官方环境下 MD 仅差 -0.26，IF 差 -0.0005，DAI_r10/r20 差 +0.003/+0.002，均在合理复现误差内。DAI_r1 偏高 0.010。

重要发现：**torch 版本会显著影响 MD**。torch 2.3.1 下 MD=25.84，torch 2.0.0 下 MD=28.98，而论文为 29.24。两版生成的图像平均逐像素差异 MAE≈3.5/255。MD 依赖 DIFT 特征匹配，对 UNet 数值实现更敏感；DAI/IF 是像素级指标，受影响较小。建议复现时严格使用 py3.8 + torch 2.0.0。

## 运行环境（已配好两个）

### 1. 官方环境（推荐，结果对齐论文）

conda env `geodrag`，Python 3.8.5：

- torch 2.0.0+cu117 / torchvision 0.15.1（CUDA 可用，cuDNN 8.5）
- diffusers 0.24.0 / transformers 4.27.0 / accelerate 0.17.0 / safetensors 0.3.1
- numpy 1.24.1 / Pillow 9.4.0 / opencv-python 4.7.0.68 / scipy 1.10.1 / scikit-image 0.19.3
- pytorch-lightning 1.5.0 / torchmetrics 0.6.0 / lpips 0.1.4 / openai-clip 1.0.1
- gradio 3.41.1 / pydantic 2.0.2 / httpx 0.27.0 / huggingface_hub 0.23.2

### 2. 快捷环境（备用）

`/root/venvs/geodrag_py311`（基于系统 Python 3.11，复用系统 torch 2.3.1+cu121），仅覆盖 diffusers 0.24.0 / transformers 4.27.0 / accelerate 0.17.0 / peft 0.3.0。适合快速冒烟测试；指标与论文有偏差，不建议用于最终数字。

## 模型与数据

- `local_pretrained_models/stable-diffusion-v1-5`
- `local_pretrained_models/LCM_Dreamshaper_v7`
- `checkpoints/depth_anything_v2_vitl.pth`
- `datasets/DragBench`
- 评测用 DIFT 模型：`local_pretrained_models/stable-diffusion-2-1`
  - 官方 `stabilityai/stable-diffusion-2-1` 在 HF 为 gated；从 ModelScope `AI-ModelScope/stable-diffusion-2-1` 下载
  - 配置与官方一致：`sample_size=96`、`cross_attention_dim=1024`、`use_linear_projection=true`
- LPIPS alex 权重：ModelScope `AI-ModelScope/alexnet`，SHA256 与官方 `alexnet-owt-7be5be79.pth` 一致
- CLIP ViT-B/32：官方 openaipublic 下载

## 复现命令（官方环境）

```bash
cd /mnt/workspace/Project-GeoDrag
conda activate geodrag

# 1) 推理（205 例）
python inference_dragbench.py \
  -c configs/base_configs.yaml \
  -b datasets/DragBench \
  -o outputs_py38

# 2) 评测
DIFT_MODEL=local_pretrained_models/stable-diffusion-2-1 \
python -m evaluation benchmark --benchmark_result_path=outputs_py38
```

> torch 2.0.0 不支持 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`，不要设置该变量。

## 为复现做的代码改动

1. `configs/base_configs.yaml` / `app.py`：模型路径改为本地 `local_pretrained_models/*`（此前已完成）。
2. `evaluation/eval.py`：
   - `SDFeaturizer` 支持 `DIFT_MODEL` 环境变量，便于使用本地 SD2.1。
   - MD 的余弦相似度改为按行分块计算。原实现一次性分配 `[1, 1024, 512, 512]` 的中间张量，在 16GB V100 上 OOM；分块在数学上等价（实测最大误差 `1.8e-7`）。

## 产物

- 官方环境推理结果：`outputs_py38/<category>/<case>/dragged_image.png`
- 快捷环境推理结果：`outputs_venv/`
- 单例冒烟：`output_smoke/`、`output_smoke_py38/`
- 评测日志：`/tmp/eval_py38b.log`、`/tmp/eval_venv3.log`
