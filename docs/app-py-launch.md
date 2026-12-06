# 原始 `app.py` 启动命令整理

本文只整理 **完整生成界面 `app.py`** 的启动 / 停止 / 访问 / 排查命令。
快速位移场实验室见 `apps/README.md` 和 `docs/distance-fusion-guide.md`。

---

## 1. 环境

```bash
conda activate geodrag
cd /mnt/workspace/Project-GeoDrag
```

- 最终指标 / 正式使用必须用 `geodrag` 环境（py3.8 + torch 2.0.0）。
- 不要设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`（torch 2.0.0 会启动报错）。

---

## 2. 最简启动（前台）

```bash
python app.py
```

默认行为：

- 监听 `0.0.0.0:7860`
- `JUPYTER_NAME` 存在时自动设置 DSW 前缀：
  `/dsw-957274/ide/proxy/7860`
- 浏览器打开后触发 `demo.load`，加载：
  - `local_pretrained_models/stable-diffusion-v1-5`
  - `local_pretrained_models/LCM_Dreamshaper_v7`
  - `checkpoints/depth_anything_v2_vitl.pth`
- 加载完成后页面显示 `✅ The model has finished loading!`

---

## 3. 指定端口 / 监听地址

```bash
# 指定端口
GRADIO_SERVER_PORT=7865 python app.py

# 只监听本机（适合本地 curl / 本地浏览器）
GRADIO_SERVER_PORT=7865 GRADIO_SERVER_NAME=127.0.0.1 python app.py

# 监听所有网卡（默认，适合 DSW 网关）
GRADIO_SERVER_PORT=7865 GRADIO_SERVER_NAME=0.0.0.0 python app.py
```

可用环境变量：

| 变量 | 默认 | 作用 |
|---|---|---|
| `GRADIO_SERVER_PORT` | `7860` | 端口 |
| `GRADIO_SERVER_NAME` | `0.0.0.0` | 绑定地址 |
| `GRADIO_ROOT_PATH` | 自动 | 反向代理路径前缀 |
| `JUPYTER_NAME` | 环境自带 | DSW 实例名，用于自动拼前缀 |

---

## 4. DSW 网关反代

通常不需要手动设置，`app.py` 会根据 `JUPYTER_NAME` 自动拼：

```text
/dsw-957274/ide/proxy/<port>
```

手动覆盖示例：

```bash
GRADIO_SERVER_PORT=7865 \
GRADIO_ROOT_PATH=/dsw-957274/ide/proxy/7865 \
python app.py
```

访问地址：

```text
https://dsw-gateway-cn-shanghai.data.aliyuncs.com/dsw-957274/ide/proxy/7865/
```

本机检查：

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:7865/
curl -s -o /dev/null -w "%{http_code}\n" \
  http://127.0.0.1:7865/dsw-957274/ide/proxy/7865/
```

两个都应返回 `200`。

---

## 5. 后台运行 / 停止 / 日志

### 启动

```bash
cd /mnt/workspace/Project-GeoDrag

env -u PYTORCH_CUDA_ALLOC_CONF \
GRADIO_SERVER_PORT=7865 \
nohup python app.py > apps/logs/generate_app.log 2>&1 &

echo $! > apps/logs/generate_app.pid
```

### 查看状态

```bash
ps -p "$(cat apps/logs/generate_app.pid)" -o pid,stat,pcpu,pmem,etime,cmd
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:7865/
nvidia-smi
```

### 查看日志

```bash
tail -f apps/logs/generate_app.log
```

### 停止

```bash
kill "$(cat apps/logs/generate_app.pid)"
rm -f apps/logs/generate_app.pid
```

### 重启

```bash
kill "$(cat apps/logs/generate_app.pid)" 2>/dev/null || true
rm -f apps/logs/generate_app.pid

env -u PYTORCH_CUDA_ALLOC_CONF \
GRADIO_SERVER_PORT=7865 \
nohup python app.py > apps/logs/generate_app.log 2>&1 &

echo $! > apps/logs/generate_app.pid
```

---

## 6. 可选：预先加载模型

`app.py` 的 `demo.load` 会在浏览器打开时加载模型，第一次大约 30–60 秒。
如果希望进程启动后先把模型加载好，可以用它自己的 Gradio API 触发加载：

```bash
python - <<'PY'
from gradio_client import Client
c = Client('http://127.0.0.1:7865/', verbose=False)
print(c.predict(fn_index=8))
PY
```

返回：

```text
{'value': '✅ The model has finished loading!', '__type__': 'update'}
```

模型会按 `(模型路径, device, dtype)` 缓存在进程内；之后浏览器刷新
`demo.load` 会直接复用缓存，不会重复加载/OOM。

---

## 7. 当前版本的队列行为

`app.py` 已改为：

- **不调用 `demo.queue()`**：不会再出现 `Queue processing` /
  `The application is too busy`；
- 用进程内 `_RUN_LOCK` 串行化生成请求；
- 模型加载有缓存。

检查：

```bash
curl -s http://127.0.0.1:7865/config | python -c \
  "import sys,json; d=json.load(sys.stdin); print('enable_queue =', d.get('enable_queue'))"
```

应输出：

```text
enable_queue = False
```

> `/queue/status` 在无队列模式下会返回 500，这是预期的；不要用它判断服务状态，
> 用 `curl /` 和日志即可。

---

## 8. UI 里的常用参数

启动后不需要改命令，直接在上方 `Settings → Drag Config` 选择：

| 参数 | 建议 |
|---|---|
| `Partition mode` | `fusion` 看距离融合；`absolute` 是论文硬分割 |
| `Fusion power` | `2.0` |
| `Fusion depth mode` | `none` 或 `similarity` |
| `Fusion depth lambda` | `0` = 纯空间；`2` 左右较温和 |
| `Depth weight (absolute)` | 只对 `absolute` 生效；论文基线 `0` |
| `Inversion strength` | `0.7` |
| `Inference step` | `10` |
| `Latent fill model` | `interpolation` |
| `Interpolation model` | `static` 或 `dynamic` |
| `Relocation model` | `first-win` |

---

## 9. 故障排查

### 9.1 上传图片 / 涂 mask 后卡住

这是 Gradio 3.41 + Pillow 9.4 的 PNG 编码死循环。当前版本已在
`utils/ui_utils.py` 里把数组编码改成“写临时 PNG 文件再读回 base64”，绕开
`BytesIO` 的 `_encode_tile` fallback 循环。

确认代码是最新的：

```bash
grep -n "_encode_png_file_base64" utils/ui_utils.py
```

应能看到函数定义和 patch 行。

如果进程还是旧代码，重启：

```bash
kill "$(cat apps/logs/generate_app.pid)" 2>/dev/null || true
rm -f apps/logs/generate_app.pid
env -u PYTORCH_CUDA_ALLOC_CONF GRADIO_SERVER_PORT=7865 \
  nohup python app.py > apps/logs/generate_app.log 2>&1 &
echo $! > apps/logs/generate_app.pid
```

然后浏览器 **强制刷新** `Ctrl+Shift+R`。

### 9.2 页面停在 Loading / 静态 JS 不加载

检查是否有线程把事件循环堵死：

```bash
top -H -p "$(cat apps/logs/generate_app.pid)"
```

如果某个线程长时间接近 100% CPU，重启进程：

```bash
kill "$(cat apps/logs/generate_app.pid)"
# 重新按第 5 节启动
```

### 9.3 模型加载失败

查看日志：

```bash
tail -80 apps/logs/generate_app.log
```

常见原因：

- 本地模型路径不对；
- 显存被其他进程占用（`nvidia-smi`）；
- 使用了 torch 2.0.0 不支持的 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`。

### 9.4 页面显示旧的队列状态

强制刷新 `Ctrl+Shift+R`；旧标签页可能缓存了 `enable_queue=true` 的前端配置。

---

## 10. 一页速查

```bash
# 进入环境
conda activate geodrag && cd /mnt/workspace/Project-GeoDrag

# 前台启动（默认 7860）
python app.py

# 前台启动到 7865
GRADIO_SERVER_PORT=7865 python app.py

# 后台启动到 7865
env -u PYTORCH_CUDA_ALLOC_CONF GRADIO_SERVER_PORT=7865 \
  nohup python app.py > apps/logs/generate_app.log 2>&1 &
echo $! > apps/logs/generate_app.pid

# 检查
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:7865/
tail -f apps/logs/generate_app.log

# 停止
kill "$(cat apps/logs/generate_app.pid)" && rm -f apps/logs/generate_app.pid
```

访问：

```text
https://dsw-gateway-cn-shanghai.data.aliyuncs.com/dsw-957274/ide/proxy/7865/
```
