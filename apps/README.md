# GeoDrag 可视化实验室

四个**只算位移场**的快速界面 + 一个**完整扩散生成**界面。都支持在浏览器里
上传图片、涂 mask、点击 handle/target 点对。

## 启动

```bash
conda activate geodrag
cd /mnt/workspace/Project-GeoDrag

# 只启动 7866 Gallery（推荐，资源占用最低）
bash apps/run_gallery.sh
bash apps/stop_gallery.sh

# 或启动全部界面
bash apps/run_all.sh          # 启动 7861–7866
bash apps/stop_all.sh         # 停止
```

日志在 `apps/logs/`，PID 在 `apps/logs/*.pid`。

## 五个界面

| 端口 | 文件 | 渲染方式 | 是否跑扩散 |
|---:|---|---|---|
| 7861 | `field_heatmap_app.py` | 热力图+箭头 / HSV / 仅箭头 / 仅幅值 / dx,dy 分量 / 深度图 | 否 |
| 7862 | `field_hsv_app.py` | HSV 光流：色相=方向，亮度=幅度 | 否 |
| 7863 | `field_ownership_app.py` | 每 handle 权重热力图 + argmax 归属图 + 深度图 | 否 |
| 7864 | `field_compare_app.py` | absolute / fusion / fusion+depth 三栏并排 | 否 |
| 7866 | `field_gallery_app.py` | 一次计算展示全部 7 种渲染 | 否 |
| 7865 | `app.py` | 真正的扩散编辑结果 + motion field | 是 |

快速界面只加载 Depth Anything V2（约 1.3 GB 权重）。**启动时会预加载深度
模型**，所以第一次点 Render 不需要再等模型加载；生成界面首次打开会加载扩散
模型，约 60 秒。

### 关于 "The application is too busy" / Queue processing

Gradio 3.41 的队列在浏览器标签页中途断开时可能卡住单个 worker，UI 会在
`queue` / `processing` 之间反复跳、但不返回结果。字段实验室每次渲染只要
约 0.3 秒，因此现在**默认不使用 `demo.queue()`**：

- 启动时预加载深度模型，第一次渲染不再等模型加载；
- 推理用 `apps/_common.py` 里的 `_COMPUTE_LOCK` 在进程内串行化；
- 不再出现 Gradio 的 `Queue processing` 状态，也不会因队列满而 busy。

如果浏览器还显示旧状态，强制刷新页面（Ctrl+Shift+R）；或重启 7866：

```bash
bash apps/stop_gallery.sh
bash apps/run_gallery.sh
```

完整生成界面 `app.py` 也改为无队列 + `_RUN_LOCK` 串行化；`load_model` 按
(模型路径, device, dtype) 缓存，刷新浏览器不会重复加载模型。

> 默认只保留 7866 Gallery；需要完整生成时用 `GRADIO_SERVER_PORT=7865 python app.py`。

## 使用步骤

1. **上传图片并涂 mask**：在左侧画布上用画笔涂出允许移动的区域。
2. **点击点对**：在右侧图上先点 handle（红点），再点 target（蓝点）；
   重复可添加多对。`Undo point` 撤销最后一对，`Clear` 清空。
3. **选参数并渲染**：
   - `partition_mode`：`absolute`（论文硬分割）/ `full_mask_hard` / `fusion`
   - `fusion power p`：逆距离指数，推荐 2
   - `depth lambda λ`：0 = 纯空间；>0 开启 `exp(-λ|Δdepth|)` 深度门控
   - `anchor radius`：handle 附近强制 one-hot 的半径，0 = 关闭
   - `absolute depth_weight`：只对 absolute 生效；论文基线设 0
4. 7863/7864 页面直接看归属色块；7861/7862 看方向场；7865 看最终生成图。

## 访问地址（PAI DSW gateway）

如果 `JUPYTER_NAME=dsw-957274`，浏览器已登录阿里云时：

- 7861: `https://dsw-gateway-cn-shanghai.data.aliyuncs.com/dsw-957274/ide/proxy/7861/`
- 7862: `https://dsw-gateway-cn-shanghai.data.aliyuncs.com/dsw-957274/ide/proxy/7862/`
- 7863: `https://dsw-gateway-cn-shanghai.data.aliyuncs.com/dsw-957274/ide/proxy/7863/`
- 7864: `https://dsw-gateway-cn-shanghai.data.aliyuncs.com/dsw-957274/ide/proxy/7864/`
- 7866: `https://dsw-gateway-cn-shanghai.data.aliyuncs.com/dsw-957274/ide/proxy/7866/`
- 7865: `https://dsw-gateway-cn-shanghai.data.aliyuncs.com/dsw-957274/ide/proxy/7865/`

本机自测：`curl http://127.0.0.1:7861/` 应返回 200。

## 建议的对比方式

- 同一张图、同一组点，在 7864 里把 `渲染方式` 切到 **argmax 归属**：
  左栏是论文硬分割，右栏是深度门控；能直接看到“牛油果被劈开 vs 整体归一个
  handle”这类差异。
- 在 7863 里把 λ 从 0 慢慢调到 5/10，观察同一物体内部是否被拆开。
- 在 7865（完整生成）里把 `Partition mode` 切到 `fusion`、`Fusion power=2`、
  `Fusion depth lambda=2`，看最终编辑结果和 motion field。

## 注意

- 这些 app 与 `app.py` 共用同一套 `utils/drag_utils.py` 参数语义。
- 7861–7864 每个进程只加载深度模型；同时开四个约 5–6 GB 显存。
- 7865 加载完整扩散模型；如果显存紧张，先只开需要的那个。
