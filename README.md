# fast-label

快速 YOLO 标注工具，配套 **[rs-detect](../rs-detect)**。

- **Detect**：矩形框 → `data/yolo`
- **Segment**：多边形 / 远程 SAM → `data/yolo_seg`（YOLO11n-seg）

开发计划：

- **[plan.md](./plan.md)** — 检测框版
- **[docs/plan-sam-yolo-seg.md](./docs/plan-sam-yolo-seg.md)** — 多边形 + 远程 SAM + YOLO11n-seg
- **[docs/sam3-deploy.md](./docs/sam3-deploy.md)** — SAM 服务端部署与接口说明
- **[docs/agent-sam3-frontend-contract.md](./docs/agent-sam3-frontend-contract.md)** — 给 GPU 部署 agent：对接契约
- **[docs/sam3-gpu-sync.md](./docs/sam3-gpu-sync.md)** — **GPU `server_sam3` 已交付 → 上位机同步说明**

## 启动

```bash
cd /home/ubuntu/autodl-tmp/fast-label
./start_web.sh
# http://127.0.0.1:6010
```

| 变量 | 默认 | 说明 |
|------|------|------|
| `FAST_LABEL_WEB_HOST` | `0.0.0.0` | 绑定 |
| `FAST_LABEL_WEB_PORT` | `6010` | 端口 |
| `FAST_LABEL_LABEL_MODE` | 配置文件 | `detect` / `segment` |
| `FAST_LABEL_SAM_URL` | 配置文件 | 覆盖 `sam.base_url` |
| `FAST_LABEL_SAM_TOKEN` | — | SAM Bearer token |

可复用 `../rs-detect/.venv312`（`start_web.sh` 自动探测）。

## 使用

### Detect（框）

1. 导入收件箱 / 拍照 / 上传
2. 拖拽画框；`A/D` 翻页，`S` 保存，`Delete` 删框
3. 导出 → `rs-detect/data/yolo`

### Segment（多边形 + SAM）

1. 设置里将 **标注模式** 设为 `Segment`（或配置 `label_mode: segment`）
2. 点击加点，`Enter` / 双击闭合；无辅助服务也可完整标注
3. 右侧 **辅助标注**：下拉选择后端（`config/default.yaml` → `assist.backends`），按需填提示词/画提示框，点独立按钮 **辅助标注**
4. 若后端 `prompts.points: true`，可用正点/负点 + **精修**
5. **标为困难** → `data/hard_cases/`；**导出 YOLO-seg** → `rs-detect/data/yolo_seg`，再：

```bash
yolo segment train model=yolo11n-seg.pt data=../rs-detect/data/yolo_seg/dataset.yaml imgsz=640
```

GPU 上跑 SAM：见 **[docs/sam3-deploy.md](./docs/sam3-deploy.md)**；代码在旁路 [`../sam-service`](../sam-service)。

## 目录

```text
fast-label/
├── start_web.sh
├── config/default.yaml
├── data/workspace/{images,labels,labels_seg,meta}
├── data/hard_cases/
├── docs/plan-sam-yolo-seg.md
├── docs/sam3-deploy.md
├── src/fast_label/
│   ├── api/server.py
│   ├── service.py · sam_client.py · seg_io.py
│   └── export.py · validate.py
└── web/public/index.html
```
