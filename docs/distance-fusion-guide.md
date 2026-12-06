# GeoDrag 距离融合 / 深度指数 · 实现与可视化说明

本文档说明这次改动的三部分：

1. **如何启动**：完整生成界面 + 4 个快速位移场可视化实验室；
2. **代码修改**：新增的分区模式、深度门控、参数、UI、实验脚本；
3. **生成内容**：实验配置、报告、图表、指标和关键结论。

更细的实验数据见 `reports/distance_fusion_experiment.md`；实验室使用说明见
`apps/README.md`。

---

## 1. 这次做了什么

论文 GeoDrag 对多个 handle 采用 **conflict-free 硬分割**：mask 内每个像素按
最近 handle 硬分配给唯一一个 handle，再对每个子 mask 单独算位移场。

本次新增两种多 handle 聚合模式，并加入可选的深度相似性门控：

| `partition_mode` | 行为 |
|---|---|
| `absolute` | 论文硬分割。`depth_weight=0` 时严格退回欧氏最近 handle；`depth_weight>0` 时使用现有的深度感知 Dijkstra 分区。 |
| `full_mask_hard` | 每个 handle 在整块 mask 上算场，再用最近 handle 的 one-hot 权重聚合（消融用）。 |
| `fusion` | 每个 handle 在整块 mask 上算场，按逆距离 softmax 融合最终位移向量。 |

`fusion` 权重：

```text
logit_i(x) = -p·log(d_i(x)+eps) - λ·|D_norm(x) - D_norm(h_i)|
w_i(x)     = softmax_i(logit_i(x))
flow(x)    = Σ_i w_i(x)·field_i(x)
```

- `p = fusion_power`：逆距离指数，默认 2.0；
- `λ = fusion_depth_lambda`：深度相似性强度，0 = 纯空间融合；
- `D_norm`：mask 内 min-max 归一化深度；handle 深度用 latent 坐标双线性采样；
- `fusion_anchor_radius`：handle 附近强制 one-hot 的半径，默认 0（关闭）。

---

## 2. 如何启动

### 2.1 环境

```bash
conda activate geodrag
cd /mnt/workspace/Project-GeoDrag
```

最终指标必须使用官方环境 `geodrag`（Python 3.8.5 + torch 2.0.0）。
不要设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`（torch 2.0.0 会启动报错）。

### 2.2 只启动 Gallery（7866）

如果只想用一个页面看全部渲染，推荐只启动 7866：

```bash
bash apps/run_gallery.sh     # 启动
bash apps/stop_gallery.sh    # 停止
```

### 2.3 一键启动全部可视化

```bash
bash apps/run_all.sh
```

启动内容：

| 端口 | 界面 | 说明 |
|---:|---|---|
| 7861 | Field Lab · Heatmap | 热力图+箭头 / HSV / 仅箭头 / 仅幅值 / dx,dy / 深度图 |
| 7862 | Field Lab · HSV | 光学流风格：色相=方向，亮度=幅度 |
| 7863 | Field Lab · Ownership | 每 handle 权重热力图 + argmax 归属图 + 深度图 |
| 7864 | Field Lab · Compare | absolute / fusion / fusion+depth 三栏并排 |
| 7866 | Field Lab · Gallery | 一次计算展示全部 7 种渲染 |
| 7865 | 完整生成（`app.py`） | 真正跑扩散，输出编辑图 + motion field |

停止：

```bash
bash apps/stop_all.sh
```

日志 / PID：

```text
apps/logs/<name>.log
apps/logs/<name>.pid
```

只启动快速字段界面、不启动完整扩散：

```bash
START_GENERATION=0 bash apps/run_all.sh
```

### 2.4 单独启动某个实验室

```bash
GRADIO_SERVER_PORT=7861 python apps/field_heatmap_app.py
GRADIO_SERVER_PORT=7862 python apps/field_hsv_app.py
GRADIO_SERVER_PORT=7863 python apps/field_ownership_app.py
GRADIO_SERVER_PORT=7864 python apps/field_compare_app.py
GRADIO_SERVER_PORT=7866 python apps/field_gallery_app.py
```

完整生成界面：

```bash
GRADIO_SERVER_PORT=7865 python app.py
```

### 2.5 浏览器访问

本机：

```text
http://127.0.0.1:7861/  7862/  7863/  7864/  7866/  7865/
```

PAI DSW gateway（已登录阿里云控制台）：

```text
https://dsw-gateway-cn-shanghai.data.aliyuncs.com/dsw-957274/ide/proxy/<port>/
```

例如：

- `.../dsw-957274/ide/proxy/7864/`（模式对比，最推荐）
- `.../dsw-957274/ide/proxy/7863/`（权重/归属）
- `.../dsw-957274/ide/proxy/7865/`（完整生成）

所有界面都复用 `app.py` 同款的 `_RootPathMiddleware`，支持 DSW 的路径前缀反代。

### 2.6 使用步骤

1. **上传图片并涂 mask**：左侧画布用画笔涂出允许移动的区域。
2. **点击点对**：右侧图先点 handle（红点），再点 target（蓝点）；重复添加。
3. **选参数并渲染**：
   - `partition_mode`：`absolute` / `full_mask_hard` / `fusion`
   - `fusion power p`：推荐 2
   - `depth lambda λ`：0 = 纯空间；>0 开启深度门控
   - `anchor radius`：0 = 关闭
   - `absolute depth_weight`：只对 absolute 生效；论文基线为 0
4. 7863/7864 看归属色块；7861/7862 看方向场；7865 看最终生成图。

> 7861–7864、7866 只加载 Depth Anything V2，不跑扩散，响应很快；
> 7865 首次打开会加载扩散模型（约 60 秒）。

---

## 3. 代码修改

### 3.1 核心算法：`utils/drag_utils.py`

新增 / 修改：

- `displacement_field_computation()` 增加参数：
  `partition_mode`、`fusion_power`、`fusion_eps`、`fusion_anchor_radius`、
  `fusion_depth_mode`、`fusion_depth_lambda`、`fusion_depth_norm`、
  `return_diagnostics`。
- `partition_mode="absolute"` 保留原论文逻辑；`depth_weight=0` 时跳过 Dijkstra，
  严格退化为欧氏 argmin。
- `partition_mode="full_mask_hard"` / `"fusion"` 共享同一组逐 handle 全场
  `_compute_full_mask_fields()`，只替换权重。
- 新增深度相似性门控 `_prepare_depth_logits()`：mask 内归一化 + handle 深度
  双线性采样；常深度 / 非有限值自动关闭并 `warnings.warn`。
- 新增 `_validate_partition_options()`、`_validate_handle_points()`、
  `_sample_depth_bilinear()`、`_handle_displacement_residuals()`。
- `return_diagnostics=True` 时返回：每 handle 权重 `[N,H,W]`、每 handle 场
  `[N,H,W,2]`、handle 位移残差、零场像素数、向量抵消像素数、深度项关闭原因、
  anchor 重叠/冲突目标、重合 handle 冲突。
- `latent_relocation()` 增加同名参数并转发（同时补上 `depth_weight` 转发）。
- `run_drag()` 从 `configs.get(...)` 读取新参数，旧配置缺键时保持
  `depth_weight=4.0` 的现有行为。

### 3.2 UI / 配置

- `utils/ui_utils.py`：`run_drag_interface()` 增加 `partition_mode`、
  `fusion_power`、`fusion_depth_mode`、`fusion_depth_lambda`、`depth_weight`；
  `cfg` 写入这些键。
- `app.py`：Drag Config 页新增
  `Partition mode`、`Fusion power`、`Fusion depth mode`、
  `Fusion depth lambda`、`Depth weight (absolute)` 控件。
- `configs/base_configs.yaml`：新增上述参数，默认
  `partition_mode='absolute'`、`depth_weight=4.0`（保持 UI 旧行为）。
- `docs/parameters.md`：补充参数说明、默认值、论文基线建议。

### 3.3 实验与可视化脚本

| 文件 | 作用 |
|---|---|
| `scripts/sanity_partition.py` | 14 项合成 sanity（单 handle 一致性、权重和、λ=0、等距/抵消/anchor、inactive handle、越界报错等）。 |
| `experiments/run_subset.py` | 按固定 case 列表跑 DragBench 子集。 |
| `experiments/run_tuning_matrix.sh` | 30 例调参矩阵：9 个配置推理 + 评测。 |
| `experiments/run_confirm_matrix.sh` | 67 例确认集：absolute / fusion_p2 / fusion_depth_l2。 |
| `experiments/run_full_fusion.sh` | 可选：全量 205 例（`CFG=` 可切换配置）。 |
| `experiments/eval_per_case.py` | 逐 case 配对评测 + 分类别配对差值。 |
| `experiments/summarize_results.py` | 从日志汇总聚合指标表。 |
| `experiments/select_best_config.py` | 按预设规则选最佳配置。 |
| `experiments/rank_depth_separation.py` | 按 handle 深度差排序，找跨深度层 case。 |
| `experiments/visualize_fusion.py` | 输出权重热力图 / argmax / diagnostics JSON。 |
| `experiments/make_comparison_grid.py` | 生成 original / 各模式 dragged image 对比图。 |
| `apps/_common.py` | 实验室共享：深度模型、输入准备、场计算、7 种渲染、UI block、launch。 |
| `apps/field_*_app.py` | 5 个快速字段实验室。 |
| `apps/run_all.sh` / `stop_all.sh` | 一键启动 / 停止。 |

### 3.4 其它

- `inference_dragbench.py`：新增可选 `case_list`，并在 `evaluate()` 入口固定
  `seed_everything(42)`，保证 `run_subset.py` 等非 `__main__` 调用也能配对比较。
- `.gitignore`：忽略 `output_smoke_exp/`、`outputs_exp/`、`apps/logs/`。

---

## 4. 生成内容

### 4.1 实验配置

`configs/` 下新增：

- `exp_absolute.yaml`：论文基线，`depth_weight=0`
- `exp_absolute_depth.yaml`：`depth_weight=4`
- `exp_full_mask_hard.yaml`
- `exp_fusion_p1.yaml` / `exp_fusion_p2.yaml` / `exp_fusion_p3.yaml`
- `exp_fusion_depth_l2.yaml` / `l5.yaml` / `l10.yaml`

### 4.2 报告与图表

| 路径 | 内容 |
|---|---|
| `reports/distance_fusion_experiment.md` | 完整实验报告：实现、sanity、调参、确认、逐 case、定性、结论。 |
| `reports/tuning_metrics.md` | 30 例调参集 9 配置聚合指标。 |
| `reports/tuning_selection.md` | 按预设规则的选择表 + 分类别配对差值。 |
| `reports/figures/avocado_compare.png` | 牛油果：absolute vs fusion+depth λ=2 的 argmax 归属。 |
| `reports/figures/human_compare.png` | 两个小孩：absolute vs fusion+depth λ=5 的 argmax 归属（失败案例）。 |
| `reports/figures/grid_human.png` | 两个小孩：original / absolute / fusion_p2 / depth_l2 / depth_l5 编辑结果。 |

### 4.3 实验数据

| 路径 | 内容 |
|---|---|
| `experiments/subset_cases.txt` | 30 例分层调参集（每类 3 例多 handle）。 |
| `experiments/confirm_cases.txt` | 67 例确认集（与调参集不重叠）。 |
| `experiments/qual_cases.txt` | 5 个定性 case（跨深度层 + 同物体控制）。 |
| `experiments/depth_separation.csv` / `.txt` | 97 个多 handle case 的 handle 深度差排序。 |

### 4.4 运行产物（不提交）

- `outputs_exp/tune/`：30 例 × 9 配置的推理 + 评测。
- `outputs_exp/confirm/`：67 例 × 3 配置的推理 + 评测 + 逐 case 配对 JSON。
- `output_smoke_exp/`：单例冒烟、UI 后端测试、渲染器测试图。
- `apps/logs/`：实验室日志和 PID。

### 4.5 关键结果摘要

**30 例调参集**（官方 evaluator）：

| Config | MD↓ | IF↑ | DAI_r1↓ | DAI_r10↓ | DAI_r20↓ |
|---|---:|---:|---:|---:|---:|
| absolute | 31.4894 | 0.8725 | 0.0960 | 0.0765 | 0.0664 |
| fusion_p2 | 28.3983 | 0.8762 | 0.0930 | 0.0664 | 0.0652 |
| fusion_depth_l2 | 31.4642 | 0.8745 | 0.0936 | 0.0742 | 0.0663 |
| full_mask_hard | 37.5572 | 0.8651 | 0.0728 | 0.0595 | 0.0604 |

**67 例确认集**：

| Config | MD↓ | IF↑ | DAI_r1↓ | DAI_r10↓ | DAI_r20↓ |
|---|---:|---:|---:|---:|---:|
| absolute | 29.8073 | 0.8665 | 0.0770 | 0.0767 | 0.0661 |
| fusion_p2 | 32.0377 | 0.8692 | 0.0743 | 0.0719 | 0.0637 |
| fusion_depth_l2 | 28.3159 | 0.8712 | 0.0740 | 0.0748 | 0.0675 |

结论：

- 预注册选出的 `fusion_p2` 在调参集 MD -3.09，但确认集 MD +2.23，**未通过确认**；
  IF/DAI 小幅改善。
- `fusion_depth_l2` 是确认集上的事后参考：聚合 MD -1.49、IF +0.0047，
  但逐 case 中位数仅 -0.26，聚合收益主要来自一个 -135 的 animal case。
- 两种 fusion 的 MD 都不稳健；相对稳定的是 IF（40/27 胜）和 p2 的 DAI_r20
  （43/24 胜）。
- 深度门控定性上有效：牛油果整体归属正确；但会拆开两个小孩的同深度渐变脸。
- inactive handle（target == handle）是明确 failure：2/205 例；
  `interior_design/SY_2023-09-15-1656-05` 单 case 让 p2 MD +49.85。
- **默认值不改**；保留 `fusion` 为可选实验模式（p=2，深度门控默认关闭）；
  下一步优先修复 inactive handle，再用新 held-out / 全量 205 复核。

---

## 5. 复现命令

```bash
conda activate geodrag
cd /mnt/workspace/Project-GeoDrag

# sanity
python scripts/sanity_partition.py

# 调参矩阵（30 例 × 9 配置）
bash experiments/run_tuning_matrix.sh
python experiments/summarize_results.py \
  --log_root outputs_exp/tune/logs \
  --output reports/tuning_metrics.md

# 逐 case 配对（调参集）
DIFT_MODEL=local_pretrained_models/stable-diffusion-2-1 \
python experiments/eval_per_case.py \
  --result_dirs outputs_exp/tune/exp_absolute,outputs_exp/tune/exp_absolute_depth,outputs_exp/tune/exp_full_mask_hard,outputs_exp/tune/exp_fusion_p1,outputs_exp/tune/exp_fusion_p2,outputs_exp/tune/exp_fusion_p3,outputs_exp/tune/exp_fusion_depth_l2,outputs_exp/tune/exp_fusion_depth_l5,outputs_exp/tune/exp_fusion_depth_l10 \
  --output outputs_exp/tune/per_case.json

# 确认集
bash experiments/run_confirm_matrix.sh
DIFT_MODEL=local_pretrained_models/stable-diffusion-2-1 \
python experiments/eval_per_case.py \
  --result_dirs outputs_exp/confirm/exp_absolute,outputs_exp/confirm/exp_fusion_p2,outputs_exp/confirm/exp_fusion_depth_l2 \
  --output outputs_exp/confirm/per_case.json

# 深度分层排序
python experiments/rank_depth_separation.py \
  --cfg_file_name configs/base_configs.yaml \
  --benchmark_path datasets/DragBench \
  --output experiments/depth_separation.csv --top 30

# 可选：全量 205
bash experiments/run_full_fusion.sh
CFG=configs/exp_fusion_depth_l2.yaml OUT=outputs_exp/full_fusion_depth_l2 \
  bash experiments/run_full_fusion.sh
```

---

## 6. 注意事项

- 最终指标必须用 `geodrag` 环境（py3.8 + torch 2.0.0）；py3.11 venv 只适合冒烟。
- `app.py` / 实验室默认 `depth_weight=4.0` 保持现有 UI 行为；论文基线是 0，
  实验配置 `configs/exp_absolute.yaml` 已显式设为 0。
- 全量 205 例本次未跑：其中 108 例是单 handle，三种模式逐元素一致，会稀释
  多 handle 差异；67 例确认集已经是更有针对性的检验。
- 实验室 7861–7864、7866 只加载 Depth Anything V2；7865 加载完整扩散模型。
- 如果显存紧张，先只开需要的页面，或 `START_GENERATION=0 bash apps/run_all.sh`。
- 字段实验室启动时会预加载深度模型，并**默认不使用 Gradio 队列**
  （避免断开的浏览器标签页卡住 worker，导致 UI 在 `queue` / `processing`
  之间反复跳）；推理用进程内锁串行化。若页面仍显示旧状态，强制刷新或执行
  `bash apps/stop_gallery.sh && bash apps/run_gallery.sh` 重启。
- 完整生成界面 `app.py` 也改为**无队列 + 进程内锁**；`load_model` 按
  (模型路径, device, dtype) 缓存，浏览器刷新不会重复加载/OOM。
