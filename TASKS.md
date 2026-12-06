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

## 2026-12-06 · Compare 位移场叠加热图

分支：`codex/displacement-overlay`，基线 `2ba8f2b`。本轮只改变 Compare 的
位移可视化，不改变 `Run`、命令行推理或位移场计算。

### 目标

- Compare 的三张位移图不再使用 HSV 方向/亮度预览，改为叠加在原始 RGB 上：
  - mask 外保留原图像素；
  - mask 内叠加半透明 turbo 幅度热图；
  - 稀疏白色、黑色描边的 quiver 箭头显示实际 `dx, dy`；
  - 图像坐标 y 轴向下，箭头不翻转；
  - 右侧增加竖向色标，刻度单位为图像像素。
- 三种实际位移场使用同一个共享色标，便于直接比较幅度。
- 分量换算必须分别使用源图宽/ latent 宽、源图高/ latent 高。
- 即使位移全为零，也使用实际 mask 绘制热图区域和色标。
- 保留原有最终编辑图并排对比和全部位移场计算行为。

### 实际实现

- `utils/drag_utils.py`
  - 新增 `flow_pixel_components`：`dx * source_W / latent_W`、
    `dy * source_H / latent_H` 分别换算后，将两个分量图重采样到源图尺寸。
  - 新增 `flow_pixel_magnitudes`：用换算后的像素分量计算幅度，供三种模式
    共享色标使用。
  - 新增 `render_flow_colorbar`：右侧竖向 turbo 色标，顶部为共享最大值，
    底部为 0，刻度文本单位为图像像素（`|d| px`）；零幅度时显示 0.00。
  - 新增 `render_flow_overlay`：
    - mask 外逐像素保留原 RGB；mask 内按 `alpha=0.45` 混合 turbo 热图。
    - 按 latent 网格稀疏采样，箭头直接使用图像像素 `dx/dy`，正 `dy` 向下。
    - 白色箭头叠加黑色粗描边，箭头起点必须在实际 mask 内。
    - 热图区域始终来自实际 mask，零位移不会跳过 mask 或色标。
  - 旧 `render_flow_preview` 保留但 Compare 不再调用。
  - `displacement_field_computation`、`run_drag_compare`、最终图生成逻辑未改。
- `utils/ui_utils.py`
  - Compare 的共享色标改为三种场的像素幅度最大值
    （`flow_pixel_magnitudes(..., source_hw)`），并传给三个叠加面板。
  - 重新保存为 `compare_overlay.png` 与 `overlay_<mode>.png`；不再写
    `compare_flow.png` / `flow_preview_<mode>.png`。
  - `flow_<mode>.npy`、`weights_<mode>.npy`、`final_<mode>.png`、
    `compare_final.png` 和 `compare_diagnostics.json` 继续保存。
  - `compare_diagnostics.json` 新增 `overlay` 段，记录共享像素色标、分量换算、
    y-down 约定和实际 mask；每个模式新增 `flow_max_pixels`。
  - 状态栏改为中文，说明叠加规则、像素换算、共享色标，并给出每模式 latent
    与像素最大位移。
- `app.py`
  - Compare 面板说明、最终图标签、叠加图标签和初始状态改为中文。
  - 叠加图变量更名为 `compare_overlay_image`；按钮输入/输出顺序不变。
- `scripts/sanity_compare.py`
  - 新增分量分别换算、mask 外不变、零位移仍绘制实际 mask、y-down 箭头、
    共享色标、UI 产物与 JSON 字段测试。
  - 新增 `--render-example`：读取 `app_results/compare/` 中真实原图、mask
    和三个 `flow_*.npy`，生成 `app_results/compare/compare_overlay.png`。
  - `--gpu-smoke` 的 flow 预览同步改为叠加热图，输出 `compare_overlay.png`。

### 明确保留

- 三种聚合模式的位移场公式、深度公式/clamp、per-handle `R/gamma`、融合权重
  和 `run_drag_compare` 的共享反演/深度/seed 行为均未改。
- `Run` 按钮、命令行 `inference_drag.py` / `inference_dragbench.py` 未改。
- 最终编辑图并排对比仍为 `compare_final.png` 与 `final_<mode>.png`。
- 原始分割与初始版本逐元素一致性测试继续通过。

### 验证结果

- 编译通过：
  `/root/miniconda3/envs/geodrag/bin/python -m py_compile app.py utils/drag_utils.py utils/ui_utils.py utils/__init__.py scripts/sanity_compare.py`
- 合成/UI/app callback 测试：
  `/root/miniconda3/envs/geodrag/bin/python scripts/sanity_compare.py --render-example`
  - 原有基线等价、单/多 handle、融合权重、重复点、退化 mask、空 mask 全部 PASS。
  - 新增分量换算、mask 外原图保持、零位移实际 mask、y-down 箭头、共享色标
    全部 PASS。
  - UI pipeline 与 app callback PASS。
  - 真实示例 `app_results/compare/compare_overlay.png` 生成成功：
    `1828x542`，共享色标 `119.2694 px`。
- 融合比较版已保存到 `codex/restart-fusion-compare`（`2ba8f2b`）。移动场叠加版已提交到 `codex/displacement-overlay`（`1a33802`），并于 2026-12-06 在 DSW 端口 **7864** 上线。
- 打开 7864，画掩码、选拖点并点击 **Compare**，即可查看三种策略的编辑图和移动场。21:40 已确认运行中的页面提供叠加图。

## 2026-12-06 23:15 · 编辑器重新上线

移动场叠加版已启动，已从本机确认图片编辑页面提供 Compare 按钮。
