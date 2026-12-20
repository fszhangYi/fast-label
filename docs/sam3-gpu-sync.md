# SAM3 GPU 服务 → 客户端（fast-label）同步说明

> **日期**：2026-11-15（GPU 侧交付）  
> **GPU 服务目录**：`/root/autodl-tmp/server_sam3`  
> **契约原文**：GPU 机上的 `agent-sam3-frontend-contract.md`；上位机副本见 [`agent-sam3-frontend-contract.md`](./agent-sam3-frontend-contract.md)  
> **本机配置**：`config/default.yaml` → `assist.backends[sam3_gpu]`

---

## 1. 是否改动 sam3 源码？

**本次搭建未修改** `/root/autodl-tmp/sam3` 下任何文件。

| 项 | 说明 |
|----|------|
| 新建内容 | 仅在 `server_sam3/` 新增独立 HTTP 服务 |
| sam3 使用方式 | `PYTHONPATH` 引用已有包；`pip install -e` 的环境不变 |
| 权重 | 只读加载 `/root/autodl-tmp/weights/sam3_ms/sam3.pt` |
| 模型加载参数 | `build_sam3_image_model(enable_inst_interactivity=True)`，用于 `/v1/interact` 点提示精修 |

> 注：`sam3` 仓库内可能存在**历史遗留**的本地修改（如 LoRA、测试脚本等），与本次 `server_sam3` 无关。  
> 上位机旁路的 `../sam-service`（mock/sam2 骨架）**不是**生产路径；生产以 GPU 上 `server_sam3` 为准。

---

## 2. 服务端可达信息（填写给上位机）

| 配置项 | 当前值 |
|--------|--------|
| **base_url** | 上位机隧道：`http://127.0.0.1:6006`（GPU 本机监听 **6006**） |
| **token** | 空（未设 `SAM_API_TOKEN`） |
| **权重路径** | `/root/autodl-tmp/weights/sam3_ms/sam3.pt` |
| **设备** | `cuda`（RTX 3090 24GB 实测） |
| **默认 max_side** | `1024` |

### SSH 隧道（当前上位机用法）

```bash
ssh -CNg -L 6006:127.0.0.1:6006 root@connect.nmb2.seetacloud.com -p 34759
# fast-label: base_url=http://127.0.0.1:6006
```

也可用环境变量覆盖：

```bash
export FAST_LABEL_SAM_URL=http://127.0.0.1:6006
```

---

## 3. GET /health 样例（实测）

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

验收要点：`model` 为 **`sam3`**（非 `mock`），`supports_text_prompt` 为 **`true`**。

---

## 4. fast-label 配置片段（已写入 `config/default.yaml`）

```yaml
label_mode: segment
assist:
  default: sam3_gpu
  backends:
  - id: sam3_gpu
    name: SAM3 · GPU
    enabled: true
    base_url: http://127.0.0.1:6006
    token: ""
    timeout_s: 60
    prelabel_max_side: 1024
    prompts:
      text: true
      box: false
      points: true
    capabilities:
      prelabel: true
      interact: true
```

上位机代理健康检查：

```bash
curl -s http://127.0.0.1:6006/health          # 隧道直达 GPU
curl -s http://127.0.0.1:6010/api/sam/health  # 经 fast-label 代理
# 期望：reachable: true，且远端 model 为 sam3
```

---

## 5. API 行为说明（客户端必读）

### 5.1 POST /v1/prelabel（辅助标注）

- **必填**：`image_b64`、`text` 或 `prompts.text`（SAM3 文本提示）
- **可选**：`prompts.box` 归一化 xyxy `[x1,y1,x2,y2]`
- **响应**：`instances[].polygon` 为 ≥3 点的归一化 `[x,y]`；`cls` 可省略，由 fast-label 写入 `default_cls`
- **空检出**：HTTP 200 + `instances: []`（上位机不会清空已有其它类标注）
- **回显**：`accepted_prompts.text`（已实现，前端 toast）
- **多轮**：fast-label 默认 `merge=replace_class`（只替换当前类，保留其它类）

### 5.2 POST /v1/interact（精修）

- **必填**：`image_b64`、`points`、`labels`（1=正点，0=负点，等长）
- **可选**：`box`（xyxy 归一化）、`text` / `prompts.text`
- **响应**：单个 `polygon` + `score`

### 5.3 坐标系

- 一律 **相对原图** 的 **0–1 归一化**（`coord_space: "normalized"`）
- 服务端内部可按 `max_side` 缩小推理，polygon 已映回原图归一化坐标

### 5.4 错误码

| HTTP | 场景 |
|------|------|
| 400 | 缺图 / 缺 text（prelabel）/ 无 mask（interact）/ 非法坐标 |
| 401/403 | Bearer 与 `SAM_API_TOKEN` 不一致 |
| 500 | 推理异常，`{"detail":"..."}` |
| 504 | 由 fast-label 代理在 GPU 不可达时返回 |

---

## 6. 推荐联调提示词（非 API 字段）

| UI 类别 | 提示词示例 |
|---------|------------|
| cardboard (0) | `cardboard box` / `brown corrugated carton` |
| wuliao (1) | `metal workpiece` / `plastic industrial part` |

用户会**分两轮** prelabel：每轮不同 `prompts.text` + 不同 `default_cls`；GPU 侧**不要**根据 text 猜类别 ID。

---

## 7. GPU 端启动命令

```bash
cd /root/autodl-tmp/server_sam3
./scripts/serve.sh
```

可选鉴权：

```bash
export SAM_API_TOKEN='change-me'
# fast-label backends[].token 填相同值
```

---

## 8. 冒烟自测（GPU 机）

```bash
curl -s http://127.0.0.1:8100/health | python -m json.tool

python - <<'PY'
import base64, json, urllib.request
img = open("/root/autodl-tmp/sam3/assets/images/test_image.jpg", "rb").read()
body = {
  "image_b64": base64.b64encode(img).decode(),
  "image_name": "test.jpg",
  "text": "shoe",
  "prompts": {"text": "shoe"},
}
req = urllib.request.Request(
  "http://127.0.0.1:8100/v1/prelabel",
  data=json.dumps(body).encode(),
  headers={"Content-Type": "application/json"},
  method="POST",
)
print(urllib.request.urlopen(req, timeout=120).read().decode()[:500])
PY
```

---

## 9. 交付清单

- [x] `Sam3Backend` 真实加载权重，`SAM_BACKEND=sam3` 可启动
- [x] `GET /health` → `model: sam3`，`supports_text_prompt: true`
- [x] `POST /v1/prelabel` 消费 `prompts.text`，返回归一化 `instances[].polygon`
- [x] `POST /v1/interact` 消费正负点，返回单个 `polygon`
- [x] 回显 `accepted_prompts.text`
- [x] 上位机写入 `assist.backends` 配置与本文档
- [ ] 确认隧道 `6006` 存活后 UI 联调（`/api/sam/health` → `reachable: true` 且 `model: sam3`）

---

## 10. 相关文件

| 路径 | 用途 |
|------|------|
| GPU: `server_sam3/README.md` | GPU 运维快速上手 |
| GPU: `server_sam3/sam_service/` | 服务源码 |
| GPU: `server_sam3/scripts/serve.sh` | 启动脚本 |
| 上位机: `docs/agent-sam3-frontend-contract.md` | 完整 API 契约 |
| 上位机: `config/default.yaml` | `assist.backends` |
| 上位机: `../sam-service` | 仅 mock/联调骨架，非生产 |
