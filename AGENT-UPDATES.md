# GeoDrag agent 交接记录

## 2026-12-06 · 新分支基线

- 工作目录为 `/mnt/workspace/GeoDrag-restart`，分支为 `codex/restart`。
- 基线为 `7983ba0c350cfcfc6f27a4fc63bc81b9607ae7af`（initial release）。已核对该提交为原分支 HEAD 可达的唯一根提交。
- 仓库包含 `app.py`、`inference_drag.py`、`configs/base_configs.yaml` 和 `evaluation/`。本轮仅确认文件存在。环境、权重和推理结果尚待实际验证。
- 当前没有已分配的功能改动。收到目标后，先明确验收条件，再定位基线代码。
- 交接时记录具体问题、检查过的文件或提交、实际改动、验证命令与结果、未解决项。同时在 TASKS.md 更新面向用户的进展。

## 2026-12-06 · Compare 三模式实现与验证

分支 `codex/restart-fusion-compare`；基线 `7983ba0`。未 commit，未修改任何模型文件。

### 改动文件

- `utils/drag_utils.py`
  - `plane_aware_influence_fun`：仅去掉行尾空白并补注释；**公式与基线逐位一致**。
  - `geometry_aware_influence_fun`：只把 handle 的整数索引 clamp 到 depth 范围内，
    合法输入结果不变。
  - 新增 `PARTITION_MODES = ("absolute", "full_mask_hard", "fusion")`。
  - 新增 `_predict_depth_map`：基线 BGR→depth→latent resize→min-max；常数深度
    额外映射为 0，避免除零。
  - `displacement_field_computation`：
    - 默认参数仍为 `absolute`，Run/CLI 调用路径不变。
    - 新增 kwargs：`partition_mode`、`fusion_eps=1e-6`、`depth_map=None`、
      `return_diagnostics=False`。
    - `absolute` 分支保留原 loop；空 Voronoi cell 改为跳过（重复 handle 时原版
      会在 `get_circle` 的空 mask 上崩溃）。
    - `full_mask_hard` / `fusion` 共用逐 handle full-mask 场：
      `plane_aware_influence_fun(handle, full_mask, O_i, R_i)` +
      `geometry_aware_influence_fun(depth, full_mask, handle)` +
      原 `lambda` 融合；然后分别用最近邻 one-hot 或逆平方权重聚合。
    - 逆平方权重：`w_i ∝ 1/(d_i² + eps)`，mask 内归一化；精确 anchor
      (`d <= 1e-6`) 强制 one-hot，平票取输入顺序最早者。
    - 单 handle 或 `partition_mode="absolute"` 时三种模式共用绝对路径。
  - 新增 `run_drag_compare`：一次 inversion、一次 depth、三种 flow、
    三份 relocated latent、三次生成；每次生成前 `manual_seed(seed)` +
    `cuda.manual_seed_all(seed)`，默认 `seed=0`。
  - `latent_relocation` 新增可选 `flow` 参数；传参时跳过 field 计算。
  - 新增 `render_flow_preview` / `render_image_panel` /
    `render_horizontal_mosaic` / `flow_magnitudes`；flow 预览 hue=方向、
    value=`|flow|/common_max`，三模式共用同一个 `common_max`。
- `utils/ui_utils.py`
  - 新增 `run_compare_interface`：校验图像/mask/points，复用
    `save_everything` + `prepare_input`，调用 `run_drag_compare`，生成
    并排最终图、并排 flow 图、Markdown 状态，写入 `app_results/compare/`。
  - 保存 `flow_<mode>.npy`、`weights_<mode>.npy`、单图、预览图和
    `compare_diagnostics.json`（含 seed、common scale、hard vs absolute
    最大差、anchor 残差、权重和、R/gamma、抵消计数等）。
  - 空 mask、奇数点、点数不足、非有限点均给出明确 `ValueError`。
- `app.py`
  - 导入 `run_compare_interface`；新增模块级 `compare_guard`（便于测试）。
  - `Run` 旁新增 `Compare` 按钮；下方新增默认折叠、点击后自动展开的
    Compare Accordion，含最终图、flow 图和状态。
  - `Run` 的按钮、输入顺序、输出完全未改。
- `utils/__init__.py`
  - 导出 `run_compare_interface`。
- `scripts/sanity_compare.py`
  - 合成测试、原版源码逐元素对比、UI pipeline 测试、app callback 测试、
    可选 `--gpu-smoke`。

### 保留语义（必须在后续改动中继续满足）

- 原始分割与 `7983ba0` 的 `displacement_field_computation` 逐元素一致；
  测试从 git 读取初始版本源码作为 reference，`atol=1e-7`。
- 深度公式仍为 `(depth / depth_at_handle) ** alpha`。
- 深度 clamp 仍为 `lower_scale..upper_scale`；没有新增 depth gate。
- `gamma = gamma_ratio * 2 * R`；`O,R` 仍来自 per-handle 最近邻 Voronoi
  子 mask，空 cell 才回退 full-mask 圆。
- 未改动 `inference_drag.py`、`inference_dragbench.py`、
  `configs/base_configs.yaml`。

### 验证命令与结果

```bash
cd /mnt/workspace/GeoDrag-restart
/root/miniconda3/envs/geodrag/bin/python -m py_compile \
  app.py utils/drag_utils.py utils/ui_utils.py utils/__init__.py
# COMPILE_OK

/root/miniconda3/envs/geodrag/bin/python scripts/sanity_compare.py
# PASS baseline equivalence / single handle / opposing handles /
#      fusion weights & anchors / duplicate points / degenerate mask /
#      empty mask / preview common scale / UI pipeline / app callback
# ALL TESTS PASSED

/root/miniconda3/envs/geodrag/bin/python scripts/sanity_compare.py --gpu-smoke
# GPU smoke OK; outputs in app_results/compare_gpu_smoke
```

另外用真实 `run_compare_interface` + SD1.5 + LCM + Depth Anything V2
（512×512 合成图，4 步）跑通完整 Compare UI callback：

- 最终图 `app_results/compare/compare_final.png`（1552×542）
- flow 图 `app_results/compare/compare_flow.png`（1552×542）
- `full_mask_hard` vs `absolute` 的 `max |Δflow| = 0.0`
- 最大 in-mask anchor 残差 `4.77e-7` latent cell
- mask 内权重和约 `1.0`
- 三个 flow 均有限

### 已知限制 / 注意点

- `full_mask_hard` 是原分割的等价控制：最终图与 flow 会与原分割一致。
  这是刻意设计，用来证明 field 公式与 per-handle R/gamma 被保留。
- `fusion` 在方向相反的 handle 之间会产生位移抵消；这是连续逆平方权重
  的固有行为，diagnostics 有 `cancellation_pixels` 计数。
- inactive handle：`full_mask_hard` 保留其零场/Voronoi 归属以匹配原分割；
  `fusion` 将其权重置 0。
- full-mask 场沿用 Voronoi `R`/`gamma`；在 Voronoi 区域外 plane 公式可能
  超出有效范围。为保持基线公式未加额外 clamp，只靠距离权重降权。
- GPU smoke 使用合成图、4 步和固定 seed 0，只验证前向路径/显存/输出，
  不是 DragBench 指标复现。
- 尚未 commit；后续若继续，应先在真实 DragBench case 上做定性/定量对比，
  再决定融合权重是否需要额外的数值保护或是否值得替换默认方法。
