# SAM3 / SAM 服务端部署指南与接口说明

> 配套：`docs/plan-sam-yolo-seg.md`、上位机 **fast-label**（代理调用，浏览器不直连 SAM）  
> **生产 GPU 服务**：`/root/autodl-tmp/server_sam3`（交付同步见 [`sam3-gpu-sync.md`](./sam3-gpu-sync.md)）  
> 本机旁路 mock/骨架：[`../../sam-service`](../../sam-service)（仅联调，非生产）  
> **给部署 agent 的对接契约：** [`agent-sam3-frontend-contract.md`](./agent-sam3-frontend-contract.md)

---

## 1. 角色

| 机器 | 组件 | 端口（默认） |
|------|------|----------------|
| 上位机 CPU | fast-label Web | **6010** |
| GPU 服务器 | **sam-service** | **8100** |

fast-label 通过配置 `sam.base_url`（或环境变量 `FAST_LABEL_SAM_URL`）代理：

- `POST /api/sam/prelabel` → 远程 `POST /v1/prelabel`
- `POST /api/sam/interact` → 远程 `POST /v1/interact`
- `GET  /api/sam/health` → 远程 `GET /health`

坐标约定：**归一化 0–1**（相对原图宽高），与 YOLO-seg 多边形一致。

---

## 2. 快速联调（无 GPU / Mock）

在 GPU 机或本机均可：

```bash
cd /path/to/sam-service
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -e .
# 可选：opencv 提升轮廓质量
pip install opencv-python-headless

export SAM_BACKEND=mock
export SAM_PORT=8100
./scripts/serve.sh
```

健康检查：

```bash
curl -s http://127.0.0.1:8100/health | python -m json.tool
```

上位机 `config/default.yaml`（推荐 `assist.backends` 列表，UI 下拉）：

```yaml
label_mode: segment
assist:
  default: sam3_gpu
  backends:
  - id: sam3_gpu
    name: SAM3 · GPU
    enabled: true
    base_url: http://<gpu-host>:8100
    token: ""
    timeout_s: 60
    prelabel_max_side: 1024
    prompts:
      text: true    # SAM3 必填文本提示词
      box: false    # true → 需画提示框
      points: true  # true → 正负点精修
    capabilities:
      prelabel: true
      interact: true
```

或：

```bash
export FAST_LABEL_SAM_URL=http://<gpu-host>:8100
export FAST_LABEL_LABEL_MODE=segment
export FAST_LABEL_ASSIST_ID=sam3_gpu
```
---

## 3. GPU 生产部署（SAM2 现可用 / SAM3 适配口）

### 3.1 硬件与系统

| 项 | 建议 |
|----|------|
| GPU | CUDA 11.8+ / 12.x，显存 ≥ 8 GB（大图 + 长边 1024） |
| 驱动 | 与所装 PyTorch CUDA 匹配 |
| OS | Ubuntu 20.04 / 22.04 |
| Python | 3.10+ |

### 3.2 安装基础依赖

```bash
cd /path/to/sam-service
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip wheel
pip install -e .
pip install opencv-python-headless
# 按官网选择对应 CUDA 的 torch，示例（CUDA 12.1）：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 3.3 后端 A：SAM2（推荐先上）

1. 安装 [facebookresearch/sam2](https://github.com/facebookresearch/sam2)（按其 README：`pip install -e .`）。  
2. 下载权重，例如 `sam2_hiera_large.pt` 与对应 yaml。  
3. 启动：

```bash
export SAM_BACKEND=sam2
export SAM_DEVICE=cuda
export SAM_CHECKPOINT=/models/sam2_hiera_large.pt
export SAM_CONFIG=/path/to/sam2/configs/sam2/sam2_hiera_l.yaml
export SAM_MAX_SIDE=1024
export SAM_API_TOKEN='change-me'   # 可选
export SAM_PORT=8100
./scripts/serve.sh
```

`sam_service/backend.py` 中的 `Sam2Backend` 已对接 `SAM2ImagePredictor`。

### 3.4 后端 B：SAM3

Meta **SAM3** 权重 / Python API 以你环境实际包名为准。本仓库预留：

- 环境变量：`SAM_BACKEND=sam3` + `SAM_CHECKPOINT=...`
- 代码入口：`sam_service.backend.Sam3Backend`

**接入步骤：**

1. 在 GPU 机安装官方/内部分发的 SAM3 Python 包与权重。  
2. 编辑 `Sam3Backend.__init__`：加载模型到 `self.predictor`（或等价对象）。  
3. 实现 `prelabel` / `interact`：输入 PIL RGB + **归一化**点/框 → 输出 `polygon`（归一化顶点列表）与可选 `score`。  
4. 可用 `geometry.mask_to_polygon_norm(mask)` 把二值 mask 转多边形。  
5. 设 `SAM_BACKEND=sam3` 重启服务；`GET /health` 的 `model` 字段应显示 sam3。

在 SAM3 未接线前，设 `SAM_BACKEND=sam3` 会 **回退到 mock** 并打日志，避免服务起不来。

### 3.5 进程守护（示例 systemd）

```ini
[Unit]
Description=sam-service
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/path/to/sam-service
Environment=SAM_BACKEND=sam2
Environment=SAM_DEVICE=cuda
Environment=SAM_CHECKPOINT=/models/sam2_hiera_large.pt
Environment=SAM_CONFIG=/path/to/sam2_hiera_l.yaml
Environment=SAM_PORT=8100
Environment=SAM_API_TOKEN=change-me
ExecStart=/path/to/sam-service/.venv/bin/python -m sam_service.app
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

防火墙仅放行上位机 → `:8100`；或走 SSH 隧道：

```bash
ssh -N -L 8100:127.0.0.1:8100 user@gpu-host
# fast-label: sam.base_url=http://127.0.0.1:8100
```

---

## 4. 接口说明（sam-service）

鉴权：若设置了 `SAM_API_TOKEN`，请求头需带：

```http
Authorization: Bearer <token>
```

fast-label 会把配置里的 `sam.token` / `FAST_LABEL_SAM_TOKEN` 自动加上。

### 4.1 `GET /health`

**响应示例：**

```json
{
  "ok": true,
  "service": "sam-service",
  "version": "0.1.0",
  "model": "mock",
  "device": "cpu",
  "auth_required": false
}
```

### 4.2 `POST /v1/prelabel`

整图（或带可选 box prompt）自动出实例。

**请求：**

```json
{
  "image_b64": "<base64 JPEG/PNG>",
  "image_name": "frame_001.jpg",
  "coord_space": "normalized",
  "max_side": 1024,
  "text": "cardboard",
  "prompts": {
    "text": "cardboard",
    "box": [0.1, 0.2, 0.8, 0.9]
  }
}
```

| 字段 | 说明 |
|------|------|
| `image_b64` | 必填，整图 base64（不含 data-url 前缀亦可） |
| `text` / `prompts.text` | **SAM3 文本提示词**（服务端合并；HTTP 经 TCP 送达） |
| `prompts.box` | 可选，归一化 xyxy |
| `max_side` | 可选，服务端长边缩放上限 |

**响应：**

```json
{
  "instances": [ { "polygon": [[0.31,0.28],[0.72,0.29],[0.70,0.71],[0.30,0.70]], "score": 0.91 } ],
  "model": "sam2:sam2_hiera_large.pt",
  "device": "cuda",
  "elapsed_ms": 120.5,
  "coord_space": "normalized",
  "accepted_prompts": { "text": "cardboard" }
}
```

> `cls` 可省略；fast-label 用 active class / `default_cls` 赋类。  
> UI：`assist.backends[].prompts.text: true` 时显示提示词；点「辅助标注」或按 **P** 经 HTTP 把 `prompts.text` 发到 GPU sam-service。

### 4.3 `POST /v1/interact`

正负点（+ 可选框）精修单个 mask。

**请求：**

```json
{
  "image_b64": "<base64>",
  "image_name": "frame_001.jpg",
  "coord_space": "normalized",
  "points": [[0.42, 0.55], [0.60, 0.50]],
  "labels": [1, 0],
  "box": null,
  "max_side": 1024
}
```

| 字段 | 说明 |
|------|------|
| `points` | 归一化 `[x,y]` |
| `labels` | `1`=正点，`0`=负点；与 points 等长 |
| `box` | 可选归一化 xyxy |

**响应：**

```json
{
  "polygon": [[0.40, 0.48], [0.58, 0.47], [0.57, 0.66], [0.39, 0.65]],
  "score": 0.88,
  "model": "sam2:...",
  "device": "cuda",
  "elapsed_ms": 85.2,
  "coord_space": "normalized"
}
```

### 4.4 错误码

| HTTP | 含义 |
|------|------|
| 400 | 参数/图像非法 |
| 401/403 | token 缺失或错误 |
| 500 | 推理异常 |

fast-label 代理侧：远程不可达 → **504**；远程 4xx 尽量透传。

---

## 5. fast-label 侧对应 API（浏览器用）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/sam/health` | 探测远程 |
| POST | `/api/sam/prelabel` | `{ name, apply?, default_cls?, prompts? }` |
| POST | `/api/sam/interact` | `{ name, points, labels, box?, cls?, apply_index? }` |
| GET/PUT | `/api/labels_seg/{name}` | 多边形读写 |
| POST | `/api/hard_cases` | 困难样本归档 |
| GET | `/api/export/validate_seg` | seg 校验 |
| POST | `/api/export/rs-detect-seg` | 导出 YOLO-seg |

`apply_index`：`null` 只返回不写盘；`-1` 追加；`≥0` 替换该实例。

---

## 6. 验收清单

- [ ] `curl GPU:8100/health` → `ok: true`  
- [ ] fast-label 设置 `sam.enabled=true`，`/api/sam/health` → `reachable: true`  
- [ ] UI「远程预标注」写入多边形并可改类/删除  
- [ ] 正/负点「SAM 精修」更新选中实例  
- [ ] 断掉 GPU 服务后仍可手动画多边形并保存  
- [ ] 导出 `data/yolo_seg` 后 `yolo segment train model=yolo11n-seg.pt data=.../dataset.yaml` 能读入  

---

## 7. 与 YOLO11n-seg 的关系

- **SAM 只服务标注**；产线推理用 **YOLO11n-seg** 权重。  
- 困难样本在 `data/hard_cases/`，**不要**与 `data/yolo_seg` 混用。  
- 定稿标签经「导出 YOLO-seg」进入训练集后再训 YOLO。
