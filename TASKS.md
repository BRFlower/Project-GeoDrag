# GeoDrag 任务记录

## 2026-12-06 · 从初始版本重新开始

已从 `initial release` 创建分支 `codex/restart`。服务器工作目录为 `/mnt/workspace/GeoDrag-restart`。

当前处于起点，首个实现目标待确定。后续每次更新记录目标、实际结果和下一步。

## 2026-12-06 · Compare：原分割 / full-mask 最近邻 / full-mask 逆平方距离融合

分支：`codex/restart-fusion-compare`，工作目录 `/mnt/workspace/GeoDrag-restart`。

### 目标

在完全不改动默认 `Run` 和命令行推理的前提下，于 Gradio 界面增加一个 `Compare`
按钮，对同一组输入并排展示三种多 handle 聚合方式：

1. `Original partition`：原始 GeoDrag conflict-free 最近邻硬分割。
2. `Full-mask nearest control`：每个 handle 在整块 mask 上计算位移场，再按最近
   handle 做 one-hot 硬选择。
3. `Full-mask inverse-square`：同样使用整块 mask 的逐 handle 位移场，但用
   `1 / (d² + eps)` 归一化距离权重连续融合，不做额外深度门控。

同时输出三张最终编辑图（并排）和三张 common-scale 位移场预览（并排），
并在状态栏报告 anchor 残差、权重和、是否有限、hard 与原分割的最大差异。

### 实际实现

- `utils/drag_utils.py`
  - 新增 `PARTITION_MODES`、`full_mask_hard` 与 `fusion` 两种聚合分支；默认
    `partition_mode="absolute"`，`Run`/CLI 仍走原路径。
  - `displacement_field_computation` 新增可选 `partition_mode`、`fusion_eps`、
    `depth_map`、`return_diagnostics`；不传新参数时行为与原实现一致。
  - 新增 `run_drag_compare`：只做一次 DDIM inversion、只预测一次 depth map，
    三种模式共享同一 mask/handle/target，并在每次生成前重置同一采样 seed。
  - `latent_relocation` 新增可选预计算 `flow`，供 Compare 复用真实位移场。
  - 新增 flow 预览与并排拼图函数；hue 表示方向、亮度表示 `|flow|`，三图使用
    同一个 `common max`。
  - duplicate points、空 Voronoi cell、空 mask、非有限 mask/point 均做显式处理。
- `utils/ui_utils.py`
  - 新增 `run_compare_interface`，复用现有输入准备/保存流程，输出最终图拼图、
    flow 拼图和 Markdown 状态。
  - Compare 结果写入 `app_results/compare/`，不覆盖 `Run` 的
    `app_results/dragged_image.png` 等文件。
  - 保存真实的 `flow_*.npy`、`weights_*.npy` 和 `compare_diagnostics.json`。
- `app.py`
  - 在 `Run` 旁新增 `Compare` 按钮，下方新增可自动展开的 Compare 面板；
    原 `Run` 按钮、输入顺序和回调完全未改。
- `utils/__init__.py`
  - 导出 `run_compare_interface`。
- `scripts/sanity_compare.py`
  - 新增合成测试、与原版函数逐元素对比、UI callback 测试和可选 GPU smoke。

### 明确保留的内容

- **原始分割分支**：与 `7983ba0` 的 `displacement_field_computation` 在标准
  输入上逐元素一致；测试通过加载初始版本源码直接对比，最大差异 ≤ 1e-7。
- **深度公式**：`(normalized_depth / depth_at_handle) ** alpha` 不变。
- **深度 clamp**：仍为 UI 传入的 `lower_scale..upper_scale`，没有新增门控。
- **per-handle 几何量**：`O, R` 仍来自该 handle 的最近邻 Voronoi 子 mask，
  `gamma = gamma_ratio * 2 * R` 保持不变；只有空 Voronoi cell（例如重复
  handle）才回退到 full-mask 圆。
- **plane/depth 融合公式**：`(1-lambda)*plane + lambda*depth` 不变；没有新增
  深度相似度权重或 depth gate。
- **Run / CLI**：`inference_drag.py`、`inference_dragbench.py`、
  `configs/base_configs.yaml` 未修改。

### 测试结果

- 编译：`python -m py_compile app.py utils/drag_utils.py utils/ui_utils.py utils/__init__.py`，通过。
- 合成与 UI 测试：
  `/root/miniconda3/envs/geodrag/bin/python scripts/sanity_compare.py`
  - 单 handle：三种模式完全一致，anchor 位移正确。
  - 反向双 handle：`full_mask_hard` 与原分割逐元素一致，flow 有限。
  - 逆平方融合：mask 内权重和为 1；精确落在 handle 像素时 one-hot；
    中点权重为 0.5/0.5；反向拖动可产生抵消（diagnostics 有计数）。
  - 重复点：不崩溃，空 Voronoi cell 被跳过；融合在重合 anchor 处保留
    输入顺序最早的 handle。
  - 单像素 mask / 常数深度：输出有限。
  - 空 mask：返回零 flow。
  - 原版函数逐元素对比：通过。
  - UI callback：真实保存、拼图、JSON、状态、参数校验均通过。
  - 全部 PASS。
- GPU smoke（现有权重，`--gpu-smoke`）：PASS，三模式 completion + 并排输出
  保存到 `app_results/compare_gpu_smoke/`。
- 真实 Compare UI callback（SD1.5 + LCM + Depth Anything V2，4 步合成图）：
  PASS。`full_mask_hard` 与原分割 `max |Δflow| = 0`；anchor 残差最大
  `4.77e-7` latent cell；mask 内权重和约 1；输出保存在 `app_results/compare/`。

### 已知限制

- `Full-mask nearest control` 按定义就是原分割的等价控制，因此最终图和
  flow 预览会与原分割相同；它的作用是验证 field 公式/per-handle R、gamma
  完全保留，并隔离出融合权重带来的差异。
- `fusion` 对方向相反的 handle 会产生位移抵消；这是连续逆平方融合的固有
  行为，diagnostics 会统计抵消像素。
- 对 inactive handle（handle 与 target 几乎相同）：hard 模式保留其零场和
  Voronoi 归属以匹配原分割；fusion 模式将其权重置 0。
- full-mask 场使用各 handle 的 Voronoi `R`/`gamma`，在原 Voronoi 区域外可能
  落出 plane 公式的有效范围；为保留公式没有额外 clamp，只依赖距离权重
  降权。正式指标评估前应关注这一行为。
- GPU smoke 使用合成图和小步数，只证明前向路径/显存/输出形状可用，不代表
  DragBench 指标。
- 未 commit；未修改任何模型文件。
