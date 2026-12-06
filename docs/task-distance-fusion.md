# 任务：为 GeoDrag 实现并评估「距离融合插值 + 深度指数」的多 handle 位移场聚合模式

## 0. 背景

仓库：`/mnt/workspace/Project-GeoDrag`（GeoDrag，arXiv 2509.25740）。

论文处理多点拖拽时采用 conflict-free partitioning（下称“绝对分割/硬分配”）：
mask 内每个像素按最近 handle 硬分配给唯一一个 handle，再对每个子 mask 独立计算
plane-aware + geometry-aware 位移场。对应代码在 `utils/drag_utils.py` 的
`displacement_field_computation()` 中：`assignments = distances.argmin(dim=-1)`，
然后 `for i in range(N)` 用 `sub_mask` 逐 handle 计算。

现在要做两组递进的对照实验：

1. **距离融合插值**（distance-fusion / soft aggregation）：不对 mask 做硬分割，
   而是对每个 handle 在整块 mask 上计算位移场，再用基于像素到各 handle 距离的
   归一化权重，把各 handle 的位移向量平滑融合起来。
2. **深度指数加权**：在距离权重上再乘一个深度项，使“深度相近的像素”更倾向于
   跟随同一个 handle，从而让**不同物体/不同深度层各自正确地移动**，而不是被
   最近邻硬边界切开。

目标不是立刻替换论文方法，而是：
- 提供可切换、可复现的实现；
- 在 DragBench 上做公平 A/B，判断融合插值（以及深度指数）是否在
  MD / IF / DAI 上更优；
- 重点验证：当多个 handle 落在不同物体/不同深度层上时，深度指数能否让每个
  物体跟随正确的 handle；
- 给出定量结论、定性样例和是否值得保留的建议。

## 1. 现有代码事实（先读代码确认，行号可能漂移）

- `utils/drag_utils.py::displacement_field_computation()`：核心位移场。
  - 深度图由 Depth Anything V2 预测，缩放到 latent 分辨率并 min-max 归一化。
  - `masked_coords` 是 (y,x)；`coords_xy` 是 (x,y)；`handle_points` /
    `target_points` 为 `[N,2]`。
  - 当前有多 handle 的 Dijkstra 深度感知分区，参数 `depth_weight` 默认 4.0。
  - 逐 handle 计算 `DF_weight_plane + DF_weight_depth`，融合成 `move_vector`，
    再写回 `flow[sub_mask]`。
  - `geometry_aware_influence_fun()` 本身已经用 `(depth / d_h) ** alpha` 调制
    位移场**幅度**；本次的深度指数是调制**归属权重**，两者不要混淆。
- `utils/drag_utils.py::latent_relocation()`：调用位移场并做 latent relocation。
  注意：它目前没有把 `depth_weight` 传给 `displacement_field_computation()`，
  因此实际总是用默认 4.0；做论文基线时必须显式改为 0。
- `utils/drag_utils.py::run_drag()`：从 `configs` 字典读取参数。
- `utils/ui_utils.py::run_drag_interface()`：手工构造 cfg 字典。
- `configs/base_configs.yaml`：推理/评测配置。
- `app.py`：Gradio UI，Drag Config 页有参数控件；run 按钮按位置参数调用。
- `docs/parameters.md`：参数文档。
- 工作区当前有未提交修改（`app.py`、`utils/drag_utils.py`、`utils/ui_utils.py`）
  和未跟踪的 patch/log 文件。先 `git status` / `git diff` 记录基线，不要回退或
  覆盖这些改动；建议新建分支 `exp/distance-fusion` 再继续。

环境：
- 最终指标必须用官方环境：conda env `geodrag`（py3.8、torch 2.0.0+cu117）。
  快捷 py3.11 venv 只用于冒烟，不能用于最终数字。
- 本地模型：`local_pretrained_models/stable-diffusion-v1-5`、
  `local_pretrained_models/LCM_Dreamshaper_v7`、
  `checkpoints/depth_anything_v2_vitl.pth`、
  评测 DIFT：`local_pretrained_models/stable-diffusion-2-1`。
- 不要设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`（torch 2.0.0 会启动报错）。
- 参考已复现基线（`outputs_py38`）：MD 28.98 / IF 0.8465 /
  DAI_r1 0.1380 / DAI_r10 0.1228 / DAI_r20 0.1128；
  论文值：MD 29.24 / IF 0.847 / DAI 0.128, 0.120, 0.111。

## 2. 方案设计

### 2.1 参数

新增参数：

- `partition_mode`: `"absolute" | "full_mask_hard" | "fusion"`，默认 `"absolute"`（保持现有行为）。
- `fusion_power`: float，默认 `2.0`，逆距离权重指数 p。
- `fusion_eps`: float，默认 `1e-3`，避免 d=0 除零。
- `fusion_anchor_radius`: float，默认 `0.0`（关闭）；>0 时在 handle 附近半径内
  强制 one-hot 权重，用于改善目标点贴合。
- `fusion_depth_mode`: `"none" | "similarity"`，默认 `"none"`。
- `fusion_depth_lambda`: float，默认 `0.0`；`similarity` 模式的 λ，λ=0 时
  与纯距离融合完全等价。
- `fusion_depth_norm`: `"mask" | "image"`，默认 `"mask"`，用于深度归一化范围。
- 保留 `depth_weight`，absolute 模式下语义不变；论文基线显式传 0。

### 2.2 距离融合（fusion）的严格定义

务必融合**最终位移向量**，而不是先融合子 mask 权重。

对 mask 内每个像素 x、每个 handle i：

```
d_i(x)  = ||x - h_i||_2                        # latent cell 为单位
logit_i(x) = -p * log(d_i(x) + fusion_eps)
w_i(x) = softmax(logit(x), dim=handle)[i]
```

对每个 handle i，在“整块 mask”上计算其位移场：

```
O, R      = get_circle(full_mask)              # 不要用硬分割后的 sub_mask
gamma     = gamma_ratio * 2 * R
DF_plane_i = plane_aware_influence_fun(h_i, full_mask, ..., beta)
DF_depth_i = geometry_aware_influence_fun(depth, full_mask, h_i, ...)
lambda_i(x) = d_i(x) / (d_i(x) + gamma + 1e-6)
DF_i(x)     = (1 - lambda_i) * DF_plane_i + lambda_i * DF_depth_i
field_i(x)  = DF_i(x) * (t_i - h_i) * scale
```

新增 full_mask_hard 对照：与 fusion 共享完全相同的逐 handle 场，只把权重替换为按欧氏距离 argmin 的 one-hot。N=1 时三种模式复用现有单 handle 路径。

最终：

```
flow(x) = sum_i w_i(x) * field_i(x)            # mask 外强制为 0
```

### 2.3 深度指数加权（本次重点验证）

以 float32 计算 logits，并沿 handle 维归一化：

```
D_norm(x) = clamp((D(x) - D_min) / (D_max - D_min), 0, 1)
logit_i(x) = -p * log(d_i(x) + fusion_eps) - lambda * abs(D_norm(x) - D_norm(h_i))
w_i(x) = softmax(logit(x), dim=handle)[i]
```

深度项调节归属，原有 geometry-aware 项调节单 handle 位移幅度。λ=0 时复用纯空间 logits，并用 allclose 验证。要求 p、λ 有限且非负，eps 有限且大于 0。

深度归一化注意：
- 默认在 mask 内做 min-max（`fusion_depth_norm="mask"`），避免背景深度范围
  把物体间差异压扁；若所选范围内深度极差小于 1e-6，或参与计算的深度样本有非有限值，将该 case 的深度项置零并记录。使用 latent 坐标双线性采样 handle 深度。同一坐标约定用于距离与采样。沿用现有入口的 handle 合法性规则，越界时给出明确错误，并覆盖合法的 mask 外 handle 情况。
- 不要直接使用未归一化的原始深度差，否则 λ 无法跨图复用。

### 2.4 实现要点

- `N == 1` 时 fusion 与 absolute 必须逐元素一致；可直接复用单 handle 分支。
- 用 torch 向量化计算 `d_i` / `w_i`，避免逐像素 Python 循环。
- `flow` 用 float32 累积；最终乘 mask 清零。
- 主实验保持原始向量融合，分别记录所有候选场均为零的像素和非零向量相互抵消的像素。若后续测试 fallback，作为单独配置报告。
- 主实验关闭 anchor，记录 handle 处的位移残差。若测试 anchor，分别比较仅精确命中时 one-hot 与有限半径 one-hot。亚像素位置保留浮点坐标，重叠时选择最近 handle，等距取输入顺序最早者，记录重合但目标不同的输入。
- 用布尔掩码显式清零 mask 外的 flow，并验证有效区域内权重和为 1。
- absolute 分支保持现有 Dijkstra 逻辑不变；`depth_weight=0` 时应退化为
  纯欧氏 argmin。

## 3. 改动清单

1. `utils/drag_utils.py`
   - `displacement_field_computation` 增加 `partition_mode` / `fusion_power` /
     `fusion_eps` / `fusion_anchor_radius` / `fusion_depth_mode` /
     `fusion_depth_lambda` / `fusion_depth_norm` 参数与文档字符串。
   - 实现共享逐 handle 场的 full_mask_hard 和 fusion 分支；absolute 分支保持现有语义。
   - `latent_relocation` 增加同名参数并转发（同时补上 `depth_weight` 转发）。
   - `run_drag` 从 `configs.get(...)` 读取，保证旧 config 不带新键也能运行。
2. `configs/base_configs.yaml`
   - 增加 `partition_mode: 'absolute'`、`fusion_power: 2.0`、
     `fusion_eps: 1e-3`、`fusion_anchor_radius: 0.0`、
     `fusion_depth_mode: 'none'`、`fusion_depth_lambda: 0.0`、
     `fusion_depth_norm: "mask"`、`depth_weight: 4.0`。
   - 旧配置缺键时继续使用 4.0，UI 默认也保持现有路径。论文基线实验配置显式设为 0.0，并验证与原欧氏 argmin 一致。
   - 新建实验配置：`configs/exp_absolute.yaml`（depth_weight=0）、`configs/exp_absolute_depth.yaml`（depth_weight=4）、`configs/exp_full_mask_hard.yaml`、`configs/exp_fusion_p1.yaml`、
     `exp_fusion_p2.yaml`、`exp_fusion_p3.yaml`、
     `exp_fusion_depth_l2.yaml`、`exp_fusion_depth_l5.yaml`、
     `exp_fusion_depth_l10.yaml`（其余字段与 base 相同）。
3. `utils/ui_utils.py`
   - cfg 字典加入新键；`run_drag_interface` 签名如有新增参数，注意 `app.py`
     的位置参数调用要同步。
4. `app.py`
   - Drag Config 页加 `partition_mode` 单选（absolute / full_mask_hard / fusion）、
     `fusion_power` 数字框、`fusion_depth_mode` 单选和
     `fusion_depth_lambda` 数字框；默认值保持 absolute / none，不影响现有 UI。
5. `docs/parameters.md`
   - 补充新参数说明、默认值、论文基线建议值。
6. 测试/实验脚本
   - 新增 `tests/test_partition_modes.py` 或 `scripts/sanity_partition.py`，覆盖：
     a) 单 handle：两模式输出 allclose；
     b) 多 handle：mask 外 flow 全 0、无 NaN/Inf；
     c) fusion 权重每个像素和为 1（可暴露内部权重或添加测试钩子）；
     d) `fusion_depth_lambda=0` 与纯空间融合 allclose；
     e) absolute + `depth_weight=0` 与改动前的 argmin 结果一致。
   - 新增 `experiments/run_subset.py`（或给 `inference_dragbench.py` 加可选
     `--case_list`），支持固定 case 列表，不改变官方默认全量行为。
   - 新增 `experiments/rank_depth_separation.py`：遍历 DragBench 多 handle case，
     计算同一 case 内任意两个 handle 的归一化深度差（在 mask 内归一化），
     按最大深度差排序，输出“不同物体/不同深度层”候选 case 列表，供定性实验使用。

## 4. 实验协议

### 阶段 0：分支与基线

- `git status` 确认现有改动；新建 `exp/distance-fusion` 分支；不要 revert 任何
  现有未提交修改。记录当前 absolute 行为（`depth_weight` 取 0 和 4 各一份）
  作为对照。

### 阶段 1：实现与 sanity

- 跑上述单元/冒烟测试；在 1 个单 handle case 和 1 个多 handle case 上跑通
  `inference_drag.py`；保存两种模式的 `flow_field.png`。
- 确认 N=1 时两模式完全一致；多 handle 时融合场的边界应平滑、无明显硬接缝。
- 额外保存每个 handle 的融合权重热力图（`w_i(x)`），检查深度门控是否符合预期。

### 阶段 2：定性对比（重点看“不同物体是否正确移动”）

- 从 DragBench 选 3–5 个 `len(points) >= 4` 的 case，覆盖不同类别、不同 handle 数。
- 再专门从 `rank_depth_separation.py` 的输出中选 3–5 个“handle 落在不同深度层/
  不同物体”的 case。
- 每个 case 分别生成：absolute (depth_weight=0 和 4)、full_mask_hard、fusion(p=1,2,3)、
  fusion+depth(λ=2,5,10) 的结果。
- 候选按深度差排序后人工确认物体区域，同时纳入不同物体但深度接近、同一物体但深度差大的例子。对标注区域统计对应 handle 的平均权重及其占最大权重像素的比例，并结合控制点误差和结果图判断编辑效果。
- 保存内容：原图、深度图、handle/target 叠加图、各模式结果、各模式
  `flow_field.png`、每个 handle 的权重热力图，拼成对比图。
- 重点观察：
  - 硬分割接缝是否消失；
  - 目标点是否到位；
  - 物体是否断裂/重影；
  - 反向 handle 之间是否出现死区；
  - **两个不同物体是否各自跟随正确的 handle**；
  - 深度指数是否把同一物体错误拆开（同物体但深度渐变时可能出现）。

### 阶段 3：子集定量

- 统计：DragBench 共 205 例，`len(points) >= 4` 的多 handle case 有 97 例；
  其余 108 例两种模式应完全相同，会稀释全量指标。
- 固定一个确定性分层调参子集。每类最多取 3 例，按固定种子选样，实际数量按数据核验，
  写入 `experiments/subset_cases.txt`。
- 配置：
  - A. absolute, `depth_weight=0`（论文基线）
  - B1. fusion, p=1 / 2 / 3（`fusion_depth_mode='none'`）
  - B2. fusion, p=2, `fusion_depth_mode='similarity'`,
        λ=2 / 5 / 10（`fusion_depth_norm='mask'`）
  - C. absolute, `depth_weight=4`（现有深度感知硬分区）
  - D. full_mask_hard（全 mask 单 handle 场 + 欧氏 one-hot）
- 用官方 `geodrag` 环境分别推理到独立目录，例如：
  `outputs_exp/absolute_subset`、`outputs_exp/fusion_p2_subset`、
  `outputs_exp/fusion_depth_l5_subset` 等。
- 评测：
  ```bash
  DIFT_MODEL=local_pretrained_models/stable-diffusion-2-1 \
  python -m evaluation benchmark --benchmark_result_path=<输出目录>
  ```
- 固定输入、随机种子和推理设置。用调参子集选定 p 和 λ，之后锁定配置，在剩余多 handle 样例上确认。预先确定选择规则和指标容差。
- 分别报告调参与确认结果，列出 MD↓ / IF↑ / DAI_r1↓ / DAI_r10↓ / DAI_r20↓、分类结果、每项有效样本数及同一 case 上的配对差值。无论收益正负都报告确认集。若运行全量 205 例，单列论文口径的汇总。

### 阶段 4：结论

- 汇总最佳 p / λ、是否启用 anchor、运行耗时与显存。
- 明确回答：
  - 距离融合插值是否优于论文绝对分割？
  - 深度指数是否能让不同物体各自正确移动？在哪些类别/场景更明显？
  - 深度指数是否带来副作用（同一物体被拆开、深度估计不稳导致抖动）？
  - 失败案例是什么？
- 给出建议：是否保留该模式、是否改默认值（默认值改动必须先征求用户同意）。

## 5. 验收标准

- 验证 full_mask_hard 与 fusion 使用相同的逐 handle 场；验证旧配置缺键复现 depth_weight=4 的现有行为；补充常深度、等距、反向抵消和 anchor 重叠的合成用例。
- 代码可通过 import / `py_compile`；absolute 模式在 `depth_weight=0` 时与改动前
  行为一致（用固定输入比较 flow 张量，`allclose`）。
- fusion 模式可经 CLI、DragBench 推理、Gradio UI 三条路径端到端运行。
- 单 handle case 两模式输出一致；多 handle case 融合场无 NaN、mask 外为 0。
- `fusion_depth_lambda=0` 与纯空间融合一致；λ>0 时权重热力图能体现深度分层。
- 产出可复现实验配置、子集 case 列表、指标表、定性对比图、权重热力图。
- 不覆盖 `outputs_py38` 等已有基线产物；不提交模型/大输出（确认 `.gitignore`）。
- 文档更新完成，参数含义和默认值清晰。

## 6. 约束与注意事项

- 最终指标必须用 conda env `geodrag`（py3.8 + torch 2.0.0）；py3.11 仅冒烟。
- 运行前检查 `nvidia-smi`。若与已启动的 Gradio app 抢显存，先询问用户能否停止
  app，不要擅自 kill 进程。
- 不要回退 `utils/drag_utils.py`、`app.py`、`utils/ui_utils.py` 中已有的未提交
  改动（深度感知分区、flow 可视化、root_path 中间件等）。
- 不要擅自 `git commit` / `push`；如需提交，先和用户确认。
- 保持代码风格与现有文件一致；新增函数写类型/形状注释和 docstring。
- 每次只改一个变量做对照；不要同时改分区方式、p、λ、anchor。
- 深度指数实验必须与纯空间融合分开跑，否则无法判断收益来自距离还是深度。
- 长任务中按阶段汇报进展：实现完成、sanity 通过、定性对比完成、子集指标完成、
  全量指标完成各汇报一次，附上关键数字和产物路径。

## 7. 交付物

1. 切换式实现（`partition_mode` + `fusion_depth_mode`）与实验配置。
2. `tests/` / `scripts/` 下的 sanity 测试或脚本。
3. 定性对比图（absolute vs fusion p1/p2/p3 vs fusion+depth λ2/5/10）。
4. 每个 handle 的融合权重热力图（至少 2 个代表性 case）。
5. 指标表与实验报告，建议路径 `reports/distance_fusion_experiment.md`，
   包含：配置、子集指标、全量指标（如有）、耗时、失败案例分析、结论与建议。
6. 最终答复中给出：改了什么、指标对比、最佳配置、深度指数是否有效、
   是否建议保留。
