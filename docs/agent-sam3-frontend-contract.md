# Agent Brief：在 GPU 上部署 SAM3，对接 fast-label 前端

> **给谁用：** 在 GPU 服务器上部署 / 接线 SAM3 的 Cursor（或其它）agent  
> **目标：** 让上位机 **fast-label**（浏览器 UI）的「辅助标注 / 精修」能调通真实 SAM3  
> **不要做：** 改浏览器前端业务逻辑；浏览器**不直连** GPU，只打上位机 FastAPI

配套代码：

| 路径 | 角色 |
|------|------|
| GPU: `/root/autodl-tmp/server_sam3/` | **生产** HTTP 服务（已交付，见 `docs/sam3-gpu-sync.md`） |
| 上位机: `../sam-service/` | mock / sam2 骨架，仅本地联调 |
| `../fast-label/` | 上位机标注 UI + `/api/sam/*` 代理 |
| `docs/sam3-deploy.md` | 安装/环境/验收总览（本文件偏**对接契约**） |
| `docs/sam3-gpu-sync.md` | GPU 交付后的可达信息与上位机配置 |

---

## 0. 一句话架构

```text
Browser (fast-label :6010)
    │  POST /api/sam/prelabel | interact
    ▼
fast-label (CPU)  ——HTTP JSON——►  sam-service (:8100)  ——►  SAM3 (CUDA)
    │  赋 cls / 多轮 merge / 写 labels_seg
    ▼
YOLO11n-seg 训练集（导出后，与本任务无关）
```

你只负责 **sam-service 的 SAM3 后端**：稳定实现下面三个 HTTP 接口，并让 `prompts.text` 真正参与推理。

---

## 1. 必须实现的 HTTP 契约（硬约束）

监听默认 **`0.0.0.0:8100`**。鉴权：若设 `SAM_API_TOKEN`，请求头需 `Authorization: Bearer <token>`。

坐标一律 **归一化 0–1**（相对**原图**宽高；若内部缩放推理，返回前必须映回原图归一化）。

### 1.1 `GET /health`

响应至少包含：

```json
{
  "ok": true,
  "service": "sam-service",
  "version": "0.1.0",
  "model": "sam3",
  "device": "cuda",
  "auth_required": false,
  "supports_text_prompt": true
}
```

`model` 必须能看出是 sam3（勿再回 mock）。

### 1.2 `POST /v1/prelabel`  ← 前端「辅助标注」(P)

fast-label 实际发出的 JSON（由 `fast_label/sam_client.py` 组装）：

```json
{
  "image_b64": "<整图 base64，无 data-url 前缀>",
  "image_name": "xxx_color.png",
  "coord_space": "normalized",
  "max_side": 1024,
  "text": "cardboard box",
  "prompts": {
    "text": "cardboard box",
    "box": null
  }
}
```

| 字段 | 必填 | 说明 |
|------|------|------|
| `image_b64` | 是 | JPEG/PNG 原图 |
| `text` / `prompts.text` | **SAM3 是** | 自然语言；两处等价，服务端已 merge |
| `prompts.box` | 否 | 归一化 xyxy `[x1,y1,x2,y2]`，有则作框提示 |
| `max_side` | 否 | 长边缩放上限，默认 1024 |

**成功响应（形状必须兼容）：**

```json
{
  "instances": [
    {
      "polygon": [[0.31, 0.28], [0.72, 0.29], [0.70, 0.71], [0.30, 0.70]],
      "score": 0.91
    }
  ],
  "model": "sam3",
  "device": "cuda",
  "elapsed_ms": 120.5,
  "coord_space": "normalized",
  "accepted_prompts": { "text": "cardboard box" }
}
```

| 规则 | 说明 |
|------|------|
| `instances[].polygon` | ≥3 个 `[x,y]`，归一化；闭合与否均可 |
| `instances[].score` | 可选 float |
| `instances[].cls` | **可省略**；类别由 fast-label 用当前 UI 类别 `default_cls` 写入 |
| `accepted_prompts` | **建议回显**实际用到的 text（前端会 toast 提示） |
| 未检出 | 返回 `instances: []`（HTTP 200）；上位机**不会清空**已有其它类标注 |

**不要**在响应里写磁盘路径；**不要**假设类别名是 `cardboard`/`wuliao`——提示词是自然语言，类别 ID 在上位机。

### 1.3 `POST /v1/interact`  ← 前端「精修」(R)

```json
{
  "image_b64": "<...>",
  "image_name": "xxx_color.png",
  "coord_space": "normalized",
  "max_side": 1024,
  "points": [[0.42, 0.55], [0.60, 0.50]],
  "labels": [1, 0],
  "box": null,
  "text": "cardboard box",
  "prompts": { "text": "cardboard box" }
}
```

| 字段 | 说明 |
|------|------|
| `points` | 归一化 `[x,y]` |
| `labels` | 与 points 等长；`1`=正点，`0`=负点 |
| `box` | 可选归一化 xyxy |
| `text` | 可选；有则一并传入（部分 SAM3 交互仍吃文本） |

**响应：**

```json
{
  "polygon": [[0.40, 0.48], [0.58, 0.47], [0.57, 0.66], [0.39, 0.65]],
  "score": 0.88,
  "model": "sam3",
  "device": "cuda",
  "elapsed_ms": 85.2,
  "coord_space": "normalized",
  "accepted_prompts": { "text": "cardboard box" }
}
```

只返回**一个**精修后的 polygon；上位机按 `apply_index` 替换或追加。

### 1.4 错误码

| HTTP | 何时 |
|------|------|
| 400 | 缺图 / 缺 text（SAM3 prelabel）/ 非法坐标 |
| 401/403 | Bearer 不对 |
| 500 | 推理异常（body 用 `{"detail":"..."}`） |

上位机代理：不可达 → 504；4xx 尽量透传。

---

## 2. 代码改哪里（sam-service）

仓库已有骨架，**优先接线，不要另起一套 URL**：

1. 安装真实 SAM3 Python 包 + 权重到 GPU 机。  
2. 实现 `sam_service/backend.py` → **`Sam3Backend`**：
   - `__init__`：加载 checkpoint（`SAM_CHECKPOINT` / `SAM_DEVICE`）
   - `prelabel(img, prompts)`：必须读 `prompts["text"]`；空 text → `ValueError`
   - `interact(...)`：点/框 → 单 mask → polygon
3. 用已有 `geometry.mask_to_polygon_norm(mask_uint8)` 把 mask 转归一化多边形。  
4. 启动：

```bash
cd /path/to/sam-service
source .venv/bin/activate
export SAM_BACKEND=sam3
export SAM_DEVICE=cuda
export SAM_CHECKPOINT=/path/to/sam3.pt   # 以实际为准
export SAM_MAX_SIDE=1024
export SAM_PORT=8100
# export SAM_API_TOKEN='change-me'       # 建议生产开启
./scripts/serve.sh
# 或: python -m sam_service.app
```

未接线前 `SAM_BACKEND=sam3` 可能回退 mock——**验收时 `GET /health` 的 `model` 不得仍是 mock**。

---

## 3. 上位机如何指向你（部署后告诉运维 / 改 yaml）

`fast-label/config/default.yaml`：

```yaml
label_mode: segment
assist:
  default: sam3_gpu
  backends:
  - id: sam3_gpu
    name: SAM3 · GPU
    enabled: true
    base_url: http://<GPU主机IP>:8100   # 或 SSH 隧道后的 127.0.0.1:8100
    token: ""                            # 与 SAM_API_TOKEN 一致
    timeout_s: 60
    prelabel_max_side: 1024
    prompts:
      text: true    # 前端显示提示词框，必填后才发 prelabel
      box: false
      points: true
    capabilities:
      prelabel: true
      interact: true
```

局域网打不通时用隧道：

```bash
ssh -N -L 8100:127.0.0.1:8100 user@gpu-host
# base_url: http://127.0.0.1:8100
```

---

## 4. 与前端标注流程的分工（避免做错）

| 职责 | 谁做 |
|------|------|
| 文本提示词 → 找 mask | **你（SAM3）** |
| 类别 ID：`cardboard=0` / `wuliao=1` | **fast-label**（UI 当前类 → `default_cls`） |
| 两轮标注：先纸板再物料 | **fast-label** `merge=replace_class`：只替换同 cls，保留其它类 |
| 手动画多边形 / 快捷键 | fast-label |
| 导出 YOLO-seg | fast-label → `rs-detect/data/yolo_seg` |

因此：

- 用户会**跑两轮** prelabel：不同 `prompts.text` + 不同 `default_cls`。  
- 你每次只根据**本轮 text** 检出实例即可，**不必**在一次请求里返回两类。  
- **不要**根据 text 字符串猜 cls；若返回 `cls` 且越界，上位机会回落到 `default_cls`。

推荐提示词（给联调/文档，不是 API 字段）：

| 本地类 | UI 选中 | 提示词示例 |
|--------|---------|------------|
| cardboard (0) | 第 1 个类 | `cardboard box` / `brown corrugated carton` |
| wuliao (1) | 第 2 个类 | 按实物：`metal workpiece` / `plastic industrial part` |

---

## 5. 联调验收（agent 做完必须自测）

在 GPU 机：

```bash
curl -s http://127.0.0.1:8100/health | python -m json.tool
# model 含 sam3，supports_text_prompt=true
```

用一张小图测 prelabel（把 `IMG` 换成真实路径）：

```bash
python - <<'PY'
import base64, json, urllib.request
img = open("IMG", "rb").read()
body = {
  "image_b64": base64.b64encode(img).decode(),
  "image_name": "test.png",
  "coord_space": "normalized",
  "max_side": 1024,
  "text": "cardboard box",
  "prompts": {"text": "cardboard box"},
}
req = urllib.request.Request(
  "http://127.0.0.1:8100/v1/prelabel",
  data=json.dumps(body).encode(),
  headers={"Content-Type": "application/json"},
  method="POST",
)
print(urllib.request.urlopen(req, timeout=120).read().decode()[:800])
PY
```

上位机：

```bash
curl -s http://127.0.0.1:6010/api/sam/health
# reachable: true
```

UI：Segment 模式 → 填提示词 → **辅助标注** → 出多边形；正点/负点 → **精修**；断掉 8100 后仍可手动画。

---

## 6. 明确非目标

- 不在 GPU 服务里写 YOLO 标签或 `labels_seg`。  
- 不实现多类自动分类（那是上位机 / 后续增强）。  
- 不改 fast-label 端口契约（`/v1/prelabel`、`/v1/interact`、`/health` 路径保持不变）。  
- 不把未精修的 SAM 输出直接当最终训练集（用户会审阅后再导出）。

---

## 7. 交付清单（打勾再收工）

- [ ] `Sam3Backend` 真实加载权重，`SAM_BACKEND=sam3` 可启动  
- [ ] `GET /health` → `model` 为 sam3，`supports_text_prompt: true`  
- [ ] `POST /v1/prelabel` 消费 `prompts.text`，返回归一化 `instances[].polygon`  
- [ ] `POST /v1/interact` 消费正负点，返回单个 `polygon`  
- [ ] 回显 `accepted_prompts.text`  
- [ ] 告知上位机可用的 `base_url` / `token`  
- [ ] 用 curl 或脚本完成第 5 节自测  

完成后把 **GPU 可达 URL、token、权重路径、`/health` 样例 JSON** 回写到对话或 `docs/sam3-deploy.md` 部署记录即可。
