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

## 2026-12-06 · Compare 位移场叠加可视化

分支 `codex/displacement-overlay`；基线 `2ba8f2b`。未 commit、未部署，未修改
模型文件或位移场计算。

### 改动文件

- `utils/drag_utils.py`
  - 新增 `_target_size`、`flow_pixel_components`、`flow_pixel_magnitudes`、
    `_mask_to_target`、`_normalise_image`、`render_flow_colorbar`、
    `render_flow_overlay`。
  - `flow_pixel_components` 严格执行分量分别换算：
    `dx_px = dx * source_W / latent_W`、
    `dy_px = dy * source_H / latent_H`，再分别重采样到源图网格。
  - `render_flow_overlay`：
    - `mask` 外逐像素复制原 RGB；`mask` 内用 `alpha=0.45` 混合 turbo 幅度。
    - 在 latent 网格上稀疏采样（默认约每边 6 个点），箭头长度直接使用换算后
      的图像像素 `dx/dy`，不翻转 y，正 `dy` 向下。
    - 白色箭头 + 3px 黑色描边；起点必须在实际 mask 内。
    - 右侧拼接 `render_flow_colorbar`，顶部为共享最大值、底部为 0，刻度单位
      为图像像素（标题 `|d| px`）。
    - 零幅度时仍按实际 mask 绘制 turbo(0) 热图；色标显示 0.00。
  - `render_flow_preview` 保留为旧接口，Compare 已不再调用。
  - `displacement_field_computation` / `run_drag_compare` / `latent_relocation`
    未改。
- `utils/ui_utils.py`
  - 导入改为 `flow_pixel_magnitudes`、`render_flow_overlay`。
  - `_COMPARE_PANEL_LABELS_ZH` 新增中文模式名。
  - `_diagnostics_summary` 新增可选 `flow_max_pixels`。
  - `run_compare_interface`：
    - 共享色标改为三种场在源图上的像素幅度最大值。
    - 三个叠加面板使用同一 `common_vmax`、原 `source_image` 和实际 `mask`。
    - 输出 `compare_overlay.png`、`overlay_<mode>.png`；不再写
      `compare_flow.png`、`flow_preview_<mode>.png`。
    - `compare_diagnostics.json` 新增 `overlay` 段（共享像素色标、分量换算、
      y-down、实际 mask）；每模式新增 `flow_max_pixels`。
    - 状态栏改为中文，说明叠加规则、像素色标和每模式 latent/像素最大位移。
    - 最终图、flow npy、weights npy 和 diagnostics 计算均保持。
- `app.py`
  - Compare Accordion、最终图标签、叠加图标签和初始状态改为中文。
  - 叠加图变量名改为 `compare_overlay_image`；`compare_guard` 输入与输出顺序
    不变，仍返回最终图、叠加图、状态和 Accordion 更新。
- `scripts/sanity_compare.py`
  - 新增：
    - `test_flow_pixel_component_conversion`：非方形源图/latent 下分别换算。
    - `test_overlay_mask_and_zero_movement`：mask 外原图逐像素不变；零位移仍
      使用实际 mask；零位移不画白箭头；色标存在。
    - `test_overlay_y_down_actual_pixels`：`dy>0` 箭头只向下，长度约等于换算
      后的像素位移。
    - `test_overlay_common_scale`：相同共享色标对应相同色标栏。
  - UI pipeline 断言改为中文状态、`compare_overlay.png`、`overlay_<mode>.png`
    和新增 JSON 字段。
  - app callback 增加中文叠加图标签检查。
  - 新增 `render_real_example` 与 `--render-example`；`--gpu-smoke` 的预览也
    改为叠加热图并输出 `compare_overlay.png`。

### 保留语义（后续继续满足）

- 原始分割与 `7983ba0` 逐元素一致，`atol=1e-7` 测试仍通过。
- 深度公式仍为 `(depth / depth_at_handle) ** alpha`；clamp 仍为
  `lower_scale..upper_scale`；没有新增深度门控。
- `gamma = gamma_ratio * 2 * R`；`O,R` 仍来自 per-handle Voronoi 子 mask。
- 三种模式的位移场计算、共享 inversion/depth/seed、最终图像生成未改。
- `inference_drag.py`、`inference_dragbench.py`、`configs/base_configs.yaml`
  未改。

### 验证命令与结果

```bash
cd /mnt/workspace/GeoDrag-restart
/root/miniconda3/envs/geodrag/bin/python -m py_compile \
  app.py utils/drag_utils.py utils/ui_utils.py utils/__init__.py \
  scripts/sanity_compare.py
# COMPILE_OK

/root/miniconda3/envs/geodrag/bin/python scripts/sanity_compare.py --render-example
# PASS baseline equivalence / single handle / opposing handles /
#      fusion weights & anchors / duplicate points / degenerate mask /
#      empty mask / pixel component conversion / mask & zero movement /
#      y-down arrows / shared colorbar / UI pipeline / app callback
# Real overlay example saved: app_results/compare/compare_overlay.png
#   (1828x542), shared scale 119.2694 px
# ALL TESTS PASSED
```

本轮没有运行真实模型推理；示例直接读取已有的
`app_results/compare/original_image.png`、`meta_data.pkl` 和三个 `flow_*.npy`。
`--gpu-smoke` 未在本轮重新执行。

### 已知限制 / 注意点

- 旧文件名 `compare_flow.png`、`flow_preview_<mode>.png` 不再由 Compare 写出；
  新的文件名为 `compare_overlay.png`、`overlay_<mode>.png`。旧的
  `app_results/compare/compare_flow.png` 可能仍留在磁盘上，属于历史产物。
- 图像内标题和色标文字使用 OpenCV Hershey 字体（ASCII），因此保留
  `Original partition` 等英文；Gradio 标签和状态栏已改为中文。
- 箭头从 latent 网格采样，起点限制在 mask 内，但较长的真实位移可能使箭头
  末端伸出 mask 边界；这是为了显示实际 `dx/dy` 而不截断向量。
- 热图和色标使用三种模式共享的像素最大值；最大值来自源图像素换算后的幅度。
- 交付基线为 `codex/restart-fusion-compare@2ba8f2b`，叠加图实现为 `codex/displacement-overlay@1a33802`。远端工作目录为 `/mnt/workspace/GeoDrag-restart`。
- 新版服务使用 geodrag 环境的 `python -u app.py`，监听 `0.0.0.0:7864`，启动日志在 `/tmp/geodrag-overlay-7864.log`。7863 是上一版启动时使用的端口。
- 2026-12-06 21:40（北京时间）复核：`GET http://127.0.0.1:7864/config` 成功，响应包含“叠加”。该检查验证在运行的页面版本；本轮回调与渲染验证范围见上文。

## 2026-12-06 23:15 · 启动验证

从提交 177311c 启动 app.py。通过 SSH 转发请求 Gradio 的 /config，组件列表包含 Compare。本次检查覆盖启动与页面配置，未复测图片生成。
