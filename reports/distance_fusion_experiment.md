# GeoDrag 距离融合 / 深度指数实验报告

日期：2026-12-04
分支：`exp/distance-fusion`
状态：实现、sanity、单例冒烟、UI 路径、30 例调参集、67 例确认集及逐 case
配对分析全部完成。全量 205 例未运行（脚本已提供）。

## 0. TL;DR

- **按预注册规则选出的 `fusion_p2` 没有通过确认**：30 例调参集 MD
  31.49 → 28.40（-9.8%），但 67 例确认集 MD 反向 29.81 → 32.04（+2.23，
  变差）。IF（+0.0027）和三个 DAI（约 -0.003 ~ -0.005）小幅正收益。
- **事后参考里 `fusion_depth_l2` 的聚合 MD -1.49**（29.81 → 28.32），
  IF +0.0047，DAI_r1/r10 略好、DAI_r20 略差；但逐 case 中位数仅 -0.26，
  聚合收益主要来自一个 -135 的 animal case。它在调参集上只是持平，没被预设
  规则选中，所以这是**确认集上的事后观察**，不能当作已确认的选型。
- **两种 fusion 的 MD 都不稳健**：p2 的确认集回归主要来自一个 +84 的 building
  case 和一个 +49.85 的 inactive-handle case；去掉 2 个 inactive case 后 p2
  的 MD 配对均值回到 -0.25。相对稳定的是 IF（两者都是 40/27 胜）和 p2 的
  DAI_r20（43/24 胜）。
- **深度指数的定性效果是场景相关的**：它能把“牛油果”整体归给同一 handle
  （成功），但会把两个小孩中左男孩的下半张脸错误切给右女孩（失败），因为
  同物体内部也有深度渐变。
- **`full_mask_hard` 大幅变差**（MD 37.56）：把每个 handle 的场扩到整块 mask
  本身有害，收益来自软权重融合，不是单纯换场支撑域。
- 结论倾向：`fusion_p2` 在确认集上没有 MD 收益，**不建议改默认值**；
  保留为可选实验模式（p=2），深度门控默认关闭。若看重 DAI/IF，可作为
  场景相关的备选，但不能声称 MD 更优。

## 1. 实现内容

在 `utils/drag_utils.py::displacement_field_computation` 中新增三种多 handle 聚合模式：

| `partition_mode` | 行为 |
|---|---|
| `absolute` | 论文的 conflict-free 硬分区；`depth_weight=0` 时严格退回欧氏最近 handle（已加测试），`depth_weight>0` 时保留现有深度感知 Dijkstra 分区。 |
| `full_mask_hard` | 每个 handle 在整块 mask 上计算位移场，再用欧氏最近 handle 的 one-hot 权重聚合。用于区分“全场计算”和“软权重”各自的贡献。 |
| `fusion` | 每个 handle 在整块 mask 上计算位移场，再按逆距离权重（可选深度相似性门控）融合最终位移向量。 |

`fusion` 权重：

```text
logit_i(x) = -p * log(d_i(x) + eps) - lambda * |D_norm(x) - D_norm(h_i)|
w_i(x)     = softmax_i(logit_i(x))
flow(x)    = sum_i w_i(x) * field_i(x)
```

实现细节：

- `p=fusion_power`、`eps=fusion_eps`、`lambda=fusion_depth_lambda` 均做有限/非负校验。
- `fusion_depth_mode=similarity` 时，深度在 `fusion_depth_norm=mask`（默认）或 `image` 范围内 min-max 归一化；handle 深度用 latent 坐标双线性采样；深度极差过小、非有限值时自动关闭深度项并 `warnings.warn`。
- `fusion_anchor_radius>0` 时，半径内权重替换为最近 handle 的 one-hot；等距时 `argmin` 取输入顺序最早者。
- `N=1` 时三种模式共用 absolute 的单 handle 路径，逐元素一致。
- 诊断信息（`return_diagnostics=True`）：每 handle 权重 `[N,H,W]`、每 handle 场 `[N,H,W,2]`、handle 位移残差、零场像素数、向量抵消像素数、深度项关闭原因、anchor 重叠/冲突目标像素数、重合 handle 冲突。
- 新增参数已贯通 `latent_relocation`、`run_drag`、`utils/ui_utils.py`、`app.py`、`configs/*.yaml`、`docs/parameters.md`。

新增文件：

- `configs/exp_absolute.yaml`（paper baseline，`depth_weight=0`）
- `configs/exp_absolute_depth.yaml`（`depth_weight=4`）
- `configs/exp_full_mask_hard.yaml`
- `configs/exp_fusion_p1.yaml` / `p2` / `p3`
- `configs/exp_fusion_depth_l2.yaml` / `l5` / `l10`
- `scripts/sanity_partition.py`
- `experiments/run_subset.py`
- `experiments/rank_depth_separation.py`
- `experiments/visualize_fusion.py`
- `experiments/run_tuning_matrix.sh`
- `experiments/summarize_results.py`
- `experiments/subset_cases.txt`（30 例调参子集）
- `experiments/confirm_cases.txt`（67 例多 handle 确认集）

## 2. Sanity 结果

`python scripts/sanity_partition.py`：14 项全部通过。

覆盖：

- 单 handle 三模式一致；
- mask 外 flow / 权重为 0，无 NaN/Inf；
- fusion 权重在 mask 内逐像素和为 1；
- `fusion_depth_lambda=0` 与纯空间融合一致；
- `absolute depth_weight=0` 与欧氏 argmin 权重一致；
- 常深度自动关闭深度项并告警；
- 等距像素权重相等；
- 反向位移在对称点精确抵消并计入 `cancellation_pixels`；
- anchor 重叠时 one-hot 取最早 handle，并记录冲突目标；
- `full_mask_hard` 与 `fusion` 使用完全相同的逐 handle 场；
- 深度门控能抑制另一深度层 handle 的权重；
- 重合但目标不同的 handle 被记录并告警；
- 缺省 `depth_weight` 仍为 4.0（旧配置行为不变）；
- 非法参数/越界 handle 抛出明确 `ValueError`。

另：`inference_dragbench.evaluate()` 已在入口固定 `seed_everything(42)`，确保
`experiments/run_subset.py` 等非 `__main__` 调用路径也能做同 case 配对比较。

## 3. 单例端到端冒烟

Case：`animals/JH_2023-09-14-1827-06`（2 对 handle）。

官方环境（py3.8 / torch 2.0.0）运行：

```bash
python inference_drag.py -c configs/exp_absolute.yaml ... -o output_smoke_exp/absolute
python inference_drag.py -c configs/exp_fusion_p2.yaml ... -o output_smoke_exp/fusion_p2
python inference_drag.py -c configs/exp_fusion_depth_l5.yaml ... -o output_smoke_exp/fusion_depth_l5
```

结果：

- 三种模式均端到端完成，无异常。
- fusion_p2 vs absolute 的全图 MAE ≈ 0.95/255，约 2.0% 像素通道差 >10。
- fusion_depth_l5 vs absolute 的全图 MAE ≈ 0.69/255，约 1.5% 像素通道差 >10。
- handle 位移残差均 < 5e-7 latent cell。
- `experiments/visualize_fusion.py` 成功输出每 handle 权重热力图、argmax 归属图、flow 可视化和 diagnostics JSON。

定性观察：该 case 的 mask 很小且两个 handle 都在猫脸上，深度层几乎相同，因此融合/深度门控与 absolute 的差异有限；需要 `rank_depth_separation.py` 选出的跨深度层 case 才能明显区分。

UI 路径也已验证：

- `python app.py` 在 `GRADIO_SERVER_PORT=7861` 下启动成功，`GET /` 返回 HTTP 200；
- 直接调用 Gradio 后端的 `run_drag_interface(..., partition_mode='fusion', fusion_power=2.0, fusion_depth_mode='similarity', fusion_depth_lambda=2.0)`，成功返回 `edited_image (512,512,3)` 和 `flow_vis (900,900,3)`，产物写入 `output_smoke_exp/ui_fusion/`。

## 4. 调参子集指标

调参集：每类最多 3 个多 handle case，共 30 例（`experiments/subset_cases.txt`）。
子集性质：handle 对数分布 2 对 21 例、3 对 6 例、4 对 2 例、6 对 1 例；
mask 面积占比均值 19.9%，中位数 20.0%，范围 4.3%–41.9%。
评分：DragBench evaluator，`DIFT_MODEL=local_pretrained_models/stable-diffusion-2-1`。

> 口径说明：上表的 MD/IF/DAI 来自官方 `evaluation benchmark`，其中 MD 是
> point-weighted（把所有 handle 点的距离拼在一起求均值）；配对分析
> （`experiments/eval_per_case.py`）使用每个 case 的 `Mean MD` 再求均值
> （case-weighted），因此 baseline 的 case-weighted MD 会略低（约 30.49 vs
> 31.49）。配置选择在同一口径内比较，不影响相对结论。

**预先确定的选择规则**（在看到结果前固定）：

1. IF 不得比 `exp_absolute`（paper baseline, `depth_weight=0`）低超过 0.005；
2. 在满足 (1) 的配置中选 MD 最低者；
3. MD 接近（差值 < 0.05）时，依次比较 DAI_r1、DAI_r10、DAI_r20，选更低者；
4. 仍接近时选更简单的配置（更小的 p / 更小的 λ / 纯空间融合优先于深度门控）；
5. 若所有 fusion 配置都不满足 (1)，则结论为“在本子集上没有收益”，不做确认集调参。

| Config | MD ↓ | IF ↑ | DAI_r1 ↓ | DAI_r10 ↓ | DAI_r20 ↓ |
|---|---:|---:|---:|---:|---:|
| `exp_absolute` (dw=0, baseline) | 31.4894 | 0.8725 | 0.0960 | 0.0765 | 0.0664 |
| `exp_absolute_depth` (dw=4) | 31.7457 | 0.8718 | 0.0998 | 0.0776 | 0.0696 |
| `exp_full_mask_hard` | 37.5572 | 0.8651 | 0.0728 | 0.0595 | 0.0604 |
| `exp_fusion_p1` | 33.4857 | 0.8816 | 0.1052 | 0.0778 | 0.0734 |
| **`exp_fusion_p2`** | **28.3983** | **0.8762** | **0.0930** | **0.0664** | **0.0652** |
| `exp_fusion_p3` | 29.2225 | 0.8716 | 0.1010 | 0.0714 | 0.0681 |
| `exp_fusion_depth_l2` | 31.4642 | 0.8745 | 0.0936 | 0.0742 | 0.0663 |
| `exp_fusion_depth_l5` | 31.7949 | 0.8747 | 0.0903 | 0.0746 | 0.0680 |
| `exp_fusion_depth_l10` | 31.2281 | 0.8752 | 0.0978 | 0.0801 | 0.0716 |

初步按预设规则：`exp_fusion_p2` 满足 IF 容差，且 MD 比 baseline 低 3.09
（-9.8%），DAI_r1/r10/r20 也全部更低；`exp_fusion_p3` MD 也下降但 IF 略低。
仅看聚合值时的候选是 `exp_fusion_p2`。**确认集没有复现该收益：p2 的 MD
反而 +2.23；详见第 6 节。**

值得注意：

- `full_mask_hard`（全 mask 场 + 硬 one-hot）MD 显著变差，说明“把每个 handle
  的场扩展到整块 mask”本身会带来伤害；`fusion_p2` 的收益来自软权重，而不是
  单纯换场支撑域。
- 深度门控（λ=2/5/10）相对纯空间 `fusion_p2` 没有进一步提升 MD；λ=5/10 的
  DAI 也没有优势。深度指数在该子集上不是收益来源。
- `fusion_p1` IF 最高但 MD/DAI 变差；`p=2` 是明显更均衡的点。

### 消融逻辑

| 对比 | 隔离的变量 |
|---|---|
| `absolute` vs `full_mask_hard` | 逐 handle 场是在自己的子 mask 上算，还是在整块 mask 上算（O/R 也用整块 mask）。 |
| `full_mask_hard` vs `fusion` | 在共享同一组全场的前提下，硬 one-hot 归属 vs 距离（+深度）软融合。 |
| `fusion` vs `fusion_depth_*` | 纯空间距离融合 vs 加入深度相似性门控。 |

### 局限

- 位移场在 latent 分辨率（通常 64x64）上计算，归属边界天然是块状的，融合只能让过渡更平滑，不能突破 latent 网格精度。
- Depth Anything 输出相对深度，门控依赖 mask 内 min-max 归一化；跨图 λ 可比，但绝对深度差不可比。
- 同一物体内部若有明显深度渐变（斜面、肢体），过大的 λ 可能把同一物体拆给不同 handle。
- 30 例调参子集仍有采样噪声；结论以确认集和配对差分为准。
- MD 对 torch 版本敏感（已知 2.0.0 vs 2.3.1 差异明显），所有对比必须在同一官方环境内完成。

## 5. 跨深度层 case 排序与定性选择

`experiments/rank_depth_separation.py` 在 latent 分辨率上按 mask 内归一化深度采样
每个 handle 的深度，并按最大两两深度差排序（`experiments/depth_separation.csv`）。
97 个多 handle case 中，最大 handle 深度差的中位数为 0.173，均值 0.269；
只有 21 例 >0.5、10 例 >0.7——深度门控理论上只可能影响这一小部分 case。
前 5 个候选：

| Case | handle 对数 | 最大深度差 | handle 深度 |
|---|---:|---:|---|
| `human_full_body/SY_2023-09-15-1935-03` | 2 | 0.906 | 0.919 / 0.013 |
| `other_objects/JH_2023-09-15-1012-49` | 2 | 0.874 | 0.938 / 0.064 |
| `other_objects/JH_2023-09-15-0951-47` | 3 | 0.869 | 0.014 / 0.746 / 0.883 |
| `interior_design/SY_2023-09-15-1656-05` | 6 | 0.861 | 0.110 / 0.231 / 0.970 / 0.508 / 0.348 / 0.505 |
| `building_countryside_view/YAN_2023-09-16-1553-04` | 3 | 0.857 | 0.105 / 0.786 / 0.962 |

人工确认后的定性集合（`experiments/qual_cases.txt`）：

- 两个不同深度层/不同物体：两个小孩（前后景）、牛油果果肉与果核/边缘、
  室内灯/沙发/桌子/地毯、草垛与雪地；
- 同一物体但深度渐变控制：枫叶（3 个 handle 同在叶片上，但深度差很大），
  用于检查深度门控是否把同一物体错误拆开。

定量权重指标由 `experiments/visualize_fusion.py` 输出：每个 handle 的
`mean_weight_mask`、`mean_weight_nearest_region`、`argmax_fraction`，以及
`weight_*_handle_i.png` / `weight_*_argmax.png` 热力图。

### 5.1 深度指数“有效”的例子：牛油果

`other_objects/JH_2023-09-15-1012-49` 的两个 handle 分别位于牛油果左缘和右侧
背景上，mask 覆盖牛油果及周围背景。

- absolute：归属边界是一条竖直中线，把牛油果果肉和果核从中间劈开。
- fusion + depth λ=2：整个牛油果（果肉+果核）跟随 handle 0，右侧背景跟随
  handle 1。

![avocado compare](figures/avocado_compare.png)

权重统计也支持这一点：

| 配置 | handle 0 argmax 占比 | handle 1 argmax 占比 | handle 0 最近邻区平均权重 | handle 1 最近邻区平均权重 |
|---|---:|---:|---:|---:|
| absolute | 50.8% | 49.2% | 1.000 | 1.000 |
| fusion_p2 | 50.8% | 49.2% | 0.752 | 0.746 |
| fusion_depth_l2 | 42.0% | 58.0% | 0.638 | 0.805 |

这说明深度指数确实可以按深度层把“同一个物体”归给同一个 handle，而不是被
欧氏最近邻边界切开，符合“不同物体各自正确移动”的预期。

### 5.2 深度指数“有害”的例子：两个小孩

`human_full_body/SY_2023-09-15-1935-03` 的两个 handle 分别位于左男孩和右女孩
脸上。两个孩子的深度差很大（0.919 vs 0.013），但两张脸内部都有深度渐变。

- absolute / fusion_p2：左脸整体归 handle 0，右脸整体归 handle 1，边界干净。
- fusion + depth λ=5：左男孩下半张脸被深度门控判给右女孩的 handle，右女孩
  上半张脸也有部分被切给左 handle，出现红/蓝交错的错误区域。

![human compare](figures/human_compare.png)

该 case 的指标随 λ 单调变差：

| 配置 | MD ↓ | IF ↑ | DAI_r1 ↓ |
|---|---:|---:|---:|
| absolute | 6.890 | 0.9111 | 0.0250 |
| fusion_p2 | 9.659 | 0.9253 | 0.0212 |
| fusion_depth_l2 | 11.182 | 0.9330 | 0.0985 |
| fusion_depth_l5 | 15.821 | 0.9374 | 0.1749 |

原因：深度相似性只比较“像素深度 vs handle 深度”，不区分“同一物体的深度
渐变”和“不同物体的深度差”。同一张脸的下半部分可能与另一个 handle 深度更接近，
于是被错误切走。这解释了为什么深度门控在聚合指标上不如纯空间 fusion。

### 5.3 无效 handle（target == handle）的边角情况

全部 205 个 case 中只有 2 对 handle 满足 `target == handle`（0.6%），且都在
确认集里（tuning 子集为 0）。absolute 会让这些像素保持不动；fusion 把
inactive handle 从权重中排除，附近 handle 的运动可能“渗入”该点。例如
`interior_design/SY_2023-09-15-1656-05` 的 handle 0 是 no-op，fusion_p2 在该点
的位移残差约为 `[0.84, -3.56]` latent cell（absolute 为 0）。这是已知边角情况，
主实验按文档要求不启用 anchor；若要修，可在最近 inactive handle 处强制零位移或
使用 anchor。

## 6. 确认集指标

确认集：`experiments/confirm_cases.txt` 的 67 个多 handle case（与调参集不重叠）。
handle 对数分布：2 对 40 例、3 对 23 例、4 对 3 例、6 对 1 例；mask 面积占比
均值 17.8%，中位数 14.4%，范围 1.7%–56.2%。
运行 `exp_absolute`、`exp_fusion_p2`（锁定配置）和 `exp_fusion_depth_l2`
（深度门控参考）。

| Config | MD ↓ | IF ↑ | DAI_r1 ↓ | DAI_r10 ↓ | DAI_r20 ↓ |
|---|---:|---:|---:|---:|---:|
| `exp_absolute` | 29.8073 | 0.8665 | 0.0770 | 0.0767 | 0.0661 |
| **`exp_fusion_p2`**（锁定配置） | **32.0377** | **0.8692** | **0.0743** | **0.0719** | **0.0637** |
| `exp_fusion_depth_l2`（事后参考） | **28.3159** | **0.8712** | **0.0740** | **0.0748** | **0.0675** |

解读：

- **锁定配置 `fusion_p2` 的 MD 反向恶化**：+2.23（约 +7.5%），调参集上的
  -3.09 没有泛化；IF +0.0027，DAI_r1/r10/r20 分别 -0.0027/-0.0048/-0.0024，
  均为小幅改善。按预设规则（IF 容差通过后选 MD 最低），**`fusion_p2`
  未通过确认**。
- **事后参考 `fusion_depth_l2` 反而在确认集上 MD 改善 -1.49**（29.81 →
  28.32），IF +0.0047，DAI_r1 -0.0030、DAI_r10 -0.0018，DAI_r20 略差
  +0.0014（越低越好）。它在调参集上只是持平（MD 31.46 vs 31.49），因此
  没有被预设规则选中；这是**确认集上的事后观察**，不能当作预注册选型。
- 两个结论合起来：30 例调参集太小/噪声大，MD 排序不稳定；确认集的聚合值
  提示深度门控 λ=2 可能更有希望，但下面的逐 case 分析显示它同样由离群 case
  主导，不能视为稳定方向，需要新的 held-out 集或全量 205 例复核。

逐 case 配对分析（`outputs_exp/confirm/per_case.json`）：

| Config | MD 配对均值±std | MD 中位数 | MD 胜/负 | IF 胜/负 | DAI_r10 胜/负 | DAI_r20 胜/负 |
|---|---:|---:|---:|---:|---:|---:|
| `exp_fusion_p2` | +0.294 ± 14.93 | **-0.48** | 37/29 | 40/27 | 37/30 | 43/24 |
| `exp_fusion_depth_l2` | -2.006 ± 23.39 | **-0.26** | 35/31 | 40/27 | 30/37 | 34/33 |

**MD 的聚合差异由少数离群 case 主导**：

- `fusion_p2` 的大误差：`building_city_view/YAN_2023-09-15-2234-25` +84.25、
  `interior_design/SY_2023-09-15-1656-05` +49.85（后者是 inactive handle
  边角 case）；大赢：`building_countryside_view/YAN_2023-09-16-1608-28` -53.09。
- `fusion_depth_l2` 的大误差：`animals/JH_2023-09-14-1835-53` -135.24、
  `building_city_view/YAN_2023-09-15-2234-25` +86.00。
- 去掉 2 个 inactive-handle case 后，`fusion_p2` 的 MD 配对均值从 +0.29 变为
  **-0.25**，中位数 -0.48；`fusion_depth_l2` 从 -2.01 变为 -2.69。
- 这说明：**两种 fusion 变体都没有稳定的 MD 优势**；官方 point-weighted
  aggregate 的符号（p2 +2.23、depth_l2 -1.49）都可以被 1–2 个 case 翻转。
  相对更稳定的是 IF（两者都是 40/27 胜）和 `fusion_p2` 的 DAI_r20（43/24 胜）。

## 7. 复现命令

```bash
conda activate geodrag
cd /mnt/workspace/Project-GeoDrag

# 1) 30 例调参子集：9 个配置的推理 + DragBench 评测
bash experiments/run_tuning_matrix.sh

# 2) 汇总聚合指标
python experiments/summarize_results.py \
  --log_root outputs_exp/tune/logs \
  --output reports/tuning_metrics.md

# 3) 同 case 配对差分（第一个目录作为 baseline）
DIFT_MODEL=local_pretrained_models/stable-diffusion-2-1 \
python experiments/eval_per_case.py \
  --result_dirs outputs_exp/tune/exp_absolute,outputs_exp/tune/exp_absolute_depth,outputs_exp/tune/exp_full_mask_hard,outputs_exp/tune/exp_fusion_p1,outputs_exp/tune/exp_fusion_p2,outputs_exp/tune/exp_fusion_p3,outputs_exp/tune/exp_fusion_depth_l2,outputs_exp/tune/exp_fusion_depth_l5,outputs_exp/tune/exp_fusion_depth_l10 \
  --output outputs_exp/tune/per_case.json

# 4) 深度分层 case 排序与可视化
python experiments/rank_depth_separation.py \
  --cfg_file_name configs/base_configs.yaml \
  --benchmark_path datasets/DragBench \
  --output experiments/depth_separation.csv --top 30

python experiments/visualize_fusion.py \
  --cfg_file_name configs/base_configs.yaml \
  --image_path <case>/original_image.png \
  --meta_data_path <case>/meta_data.pkl \
  --output outputs_exp/visualize/<case>
```

## 8. 结论与建议

### 8.1 距离融合：调参集看好，确认集反转

- 30 例调参集：`fusion_p2` 官方口径 MD 31.49 → 28.40（-3.09），IF +0.0036，
  三个 DAI 全部下降；按预设规则被选中。
- 67 例确认集：MD 29.81 → 32.04（**+2.23，变差**），IF +0.0027，
  DAI_r1/r10/r20 分别 -0.0027/-0.0048/-0.0024（小幅改善）。
- 逐 case 配对：MD 中位数 **-0.48**（典型 case 略好），但均值 +0.29 ± 14.93，
  胜/负 37/29；聚合变差主要由 `building_city_view/YAN_2023-09-15-2234-25`
  （+84.25）和 inactive-handle case `interior_design/SY_2023-09-15-1656-05`
  （+49.85）驱动。去掉 2 个 inactive-handle case 后 MD 配对均值变为 -0.25。
- 因此 **`fusion_p2` 在 MD 上既不是稳定收益，也不是广泛变差**，而是对少数
  case 极度敏感；IF/DAI_r20 的改善相对稳定（40/27、43/24 胜）。

### 8.2 深度指数：调参集不占优，确认集聚合略好但同样不稳健

- 30 例调参集：λ=2/5/10 的 MD 都没超过纯空间 `fusion_p2`（31.46/31.79/31.23
  vs 28.40），所以预设规则没有选它。
- 67 例确认集（事后参考）：`fusion_depth_l2` 官方口径 MD **29.81 → 28.32
  （-1.49）**，IF +0.0047，DAI_r1 -0.0030、DAI_r10 -0.0018、DAI_r20 +0.0014。
  但逐 case 配对 MD 中位数仅 **-0.26**，均值 -2.01 ± 23.39，胜/负 35/31；
  聚合收益主要由 `animals/JH_2023-09-14-1835-53` **-135.24** 一个 case 驱动。
  这是确认集上的事后观察，且同样对离群 case 敏感，需要新 held-out 或全量复核。
- 定性上深度门控确实能让“不同物体按深度层正确归属”：牛油果 case 中，
  absolute 把牛油果劈成两半，depth λ=2 把整个牛油果归给 handle 0。
- 但同一门控会把两个小孩 case 中左男孩的下半张脸错误切给右女孩的 handle，
  因为同一物体内部也有深度渐变。该 case 的 MD/DAI 随 λ 单调变差。
- 结论：深度门控**不能默认开启**；但 λ=2 是值得在更大 held-out 集上继续验证
  的方向，或改用深度边缘/分割等更对象感知的门控，避免绝对深度差造成的
  同物体拆分。

### 8.3 `full_mask_hard` 说明收益来自软权重

- 全 mask 逐 handle 场 + 硬 one-hot：MD 37.56，显著差于 baseline（31.49）。
- 共享同一组场的 `fusion_p2`：MD 28.40。说明“把场扩到整块 mask”本身有害，
  收益必须来自软权重融合，而不是单纯换场支撑域。

### 8.4 建议

1. **默认值不改**：继续使用论文的 `absolute`（`depth_weight=0`）。
2. 保留 `partition_mode='fusion'` 作为可选实验模式；预注册选出的 `p=2`
   未通过确认集 MD 的聚合条件，且逐 case 分析显示 MD 对离群 case 高度敏感。
3. `fusion + depth λ=2` 是事后观察里最有希望的方向（IF 更稳，MD 中位数略好），
   但 **不能声称已确认**：它的 MD 聚合 -1.49 主要来自一个 -135 的 animal case。
   需要新的 held-out 集或全量 205 例 + 稳健统计复核。
4. 若继续研究，优先做：
   - **修复 inactive handle**：对 target == handle 的点做零位移保护。确认集里
     `interior_design/SY_2023-09-15-1656-05` 单 case 就让 p2 的 MD +49.85，
     是当前最明确的实现级 failure；
   - 用深度边缘/分割而不是绝对深度差，避免同物体内部被拆开；
   - 报告 MD 中位数/trimmed mean 和逐 case 胜/负，而不是只看 point-weighted
     aggregate；当前两种 fusion 的 MD 符号都能被 1–2 个 case 翻转。

### 8.5 全量 205 例

本次未运行全量 205 例：其中 108 例是单 handle，三种模式逐元素一致，会稀释
多 handle 差异；67 例确认集已经是更有针对性的多 handle 检验。若需要论文口径
汇总，可直接运行：

```bash
# fusion_p2 全量
bash experiments/run_full_fusion.sh

# 深度门控 λ=2 全量（事后观察，建议优先复核）
CFG=configs/exp_fusion_depth_l2.yaml \
OUT=outputs_exp/full_fusion_depth_l2 \
bash experiments/run_full_fusion.sh
```

约 15–20 分钟/配置（205 例推理 + DragBench 评测）。


## 9. 交互式可视化实验室

除了报告里的静态图，还提供了 4 个只算位移场的快速 Gradio 界面 + 1 个完整
扩散生成界面，支持浏览器上传图片、涂 mask、点击 handle/target：

| 端口 | 界面 | 渲染 |
|---:|---|---|
| 7861 | `apps/field_heatmap_app.py` | 热力图+箭头 / HSV / 仅箭头 / 仅幅值 / dx,dy / 深度图 |
| 7862 | `apps/field_hsv_app.py` | HSV 光流（色相=方向，亮度=幅度） |
| 7863 | `apps/field_ownership_app.py` | 每 handle 权重 + argmax 归属图 + 深度图 |
| 7864 | `apps/field_compare_app.py` | absolute / fusion / fusion+depth 三栏并排 |
| 7866 | `apps/field_gallery_app.py` | 一次计算展示全部 7 种渲染 |
| 7865 | `app.py` | 完整扩散编辑 + motion field |

启动/停止与访问方式见 `apps/README.md`。
