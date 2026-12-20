# fast-label × 远程 SAM × YOLO11n-seg 计划

> 状态：已认可方向（2026-11-15）· **M1–M5 骨架已落地**（见 DEVLOG / `docs/sam3-deploy.md`）  
> 上位机：**仅 CPU**（标注 UI + 轻量推理）  
> GPU 服务器：**SAM 预标注 / 交互修正 /（可选）微调**  
> 训练目标：**YOLO11n-seg**（多边形 mask，非矩形框）

关联：

| 文档 / 仓库 | 关系 |
|-------------|------|
| [`../plan.md`](../plan.md) | 现有检测框版 fast-label（v1） |
| `../rs-detect` | YOLO 训练与产线消费方；captures 来源 |
| 本文件 | **分割标注 + 远程 SAM 辅助** 演进计划 |

---

## 0. 背景与决策

### 0.1 问题

- 多数目标 **不是轴对齐矩形**，检测框（detect）不够。
- 需要 **多边形 / mask** → 使用 **YOLO11-seg**（如 `yolo11n-seg`）。
- 上位机 **无 GPU**，不适合跑 SAM；SAM 放在 **远程 GPU 服务**。
- 人工可精修；困难样本回流用于 **提升 SAM 预标注**，定稿标签用于 **训 YOLO-seg**。

### 0.2 已认可结论

| 决策 | 说明 |
|------|------|
| 部署模型 | 上位机推理用 **YOLO11n-seg（或 s）**，不用 SAM |
| 标注辅助 | GPU 上 **SAM 族模型**（SAM2 / SAM3 / 兼容 fork，下文统称 SAM） |
| 不用上位机 SAM | CPU 上 SAM 过重；预标注与点选修正走远程 |
| 两条数据闭环 | ① 定稿 → YOLO-seg 训练集 ② 困难样本 → SAM 微调池（分离存储） |
| 落地顺序 | 远程预标注 → 本地多边形精修 + YOLO-seg 导出 → 困难样本记录 → SAM 微调回流 |

### 0.3 非目标（本阶段）

- 不在上位机部署 SAM。
- 不把未精修的 SAM 输出直接当 YOLO 真值。
- 不一期做成完整 AutoML / 自动调参平台。
- 不替换 rs-detect 的训练入口职责（仍由 rs-detect 或独立 train 脚本消费导出数据）。

---

## 1. 目标架构

```text
┌─────────────────────────────┐         ┌──────────────────────────────┐
│ 上位机 (CPU)                │         │ GPU 服务器                   │
│  fast-label Web UI          │  HTTP   │  sam-service                 │
│   · 多边形编辑              │◄───────►│   · prelabel (整图/框 prompt) │
│   · 点/框 prompt 精修       │         │   · interact (正负点/框)      │
│   · 审阅 / 定稿             │         │   · (后期) finetune job       │
│   · 导出 YOLO-seg           │         └──────────────────────────────┘
│   · 困难样本标记与上传      │
└──────────────┬──────────────┘
               │ 定稿 labels
               ▼
     YOLO11n-seg 训练集
     (rs-detect 或独立 train)
```

### 1.1 职责边界

| 组件 | 职责 |
|------|------|
| **fast-label** | UI、会话状态、本地 polygon 存储、调用 SAM、导出 YOLO-seg、困难样本归档 |
| **sam-service** | 无状态或轻状态推理 API；可选训练任务队列 |
| **rs-detect / train** | 消费 `dataset.yaml` + `images` + **seg labels**；产线加载 `*-seg.pt` |

### 1.2 延迟预算（交互精修）

| 场景 | 目标 |
|------|------|
| 整图预标注（异步） | 可数秒～数十秒；UI 显示进度，可取消 |
| 单次点/框修正 | 局域网 **&lt; 300–500 ms** 理想；&gt;1 s 需 loading + 可改本地多边形兜底 |
| 服务不可用 | UI 降级为 **纯手动画多边形**，不阻塞标注 |

---

## 2. 数据与标签契约

### 2.1 Workspace（fast-label 内）

在现有 `data/workspace/` 上扩展（建议 **seg 模式** 与 detect 并存或迁移）：

```text
data/workspace/
  images/                 # 同现网
  labels/                 # detect: cls cx cy w h（遗留）
  labels_seg/             # seg: cls x1 y1 x2 y2 ... xn yn（归一化）
  meta/                   # 可选：每图 JSON（来源、SAM 轮次、困难标记）
data/hard_cases/          # 困难样本池（回流 SAM，不直接当 YOLO 集）
  <id>/
    image.*
    prompts.json          # 点/框/初始 mask 等
    final_mask.png|rle    # 或 polygon
    note.txt
```

> v1 detect 的 `labels/` 可保留；新功能默认写 `labels_seg/`。导出 YOLO-seg 只读 seg 标签。

### 2.2 YOLO-seg 导出（Ultralytics）

目标目录（可配置，默认仍挂 rs-detect）：

```text
{rs_detect_root}/data/yolo_seg/   # 或沿用 data/yolo 但 task=segment
  images/train|val/
  labels/train|val/               # 每行: cls x1 y1 x2 y2 ...
  dataset.yaml
```

`dataset.yaml` 需标明分割任务（与 detect 集隔离，避免混用）。

### 2.3 SAM 服务 I/O（建议最小接口）

| 方法 | 路径（示例） | 说明 |
|------|----------------|------|
| GET | `/health` | GPU / 模型名 / 版本 |
| POST | `/v1/prelabel` | `{ image, prompts? }` → `{ instances: [{ polygon\|rle, score }] }` |
| POST | `/v1/interact` | `{ image_id\|image, points, labels, box? }` → `{ mask/polygon }` |
| POST | `/v1/hard_case`（可选） | 上传困难包；或由 fast-label 写本地再 rsync |

- 图像：multipart 或 base64；大图建议先缩略预标注再映射坐标。  
- 坐标：**归一化 0–1** 或约定原图像素，前后端统一一种。  
- 鉴权：局域网 token / 内网防火墙（计划中预留 `SAM_API_TOKEN`）。

### 2.4 语义规则（必须产品化）

SAM 给出的是 **区域**，YOLO 需要 **类别实例**：

1. 预标注后每条 instance **必须赋类**（默认当前 active class，可改）。  
2. 支持合并 / 删除 / 拆分多余 mask。  
3. 定稿前校验：点数≥3、无自交（尽量）、面积阈值、类 id 合法。

---

## 3. fast-label 产品改动

### 3.1 模式

| 模式 | 标签 | 说明 |
|------|------|------|
| Detect（现有） | `labels/` | 矩形框，兼容旧流程 |
| **Segment（新）** | `labels_seg/` | 多边形；可调用远程 SAM |

设置或顶栏切换；导出时按模式走不同 exporter。

### 3.2 UI（Segment）

```text
┌──────────┬────────────────────────────┬────────────┐
│ 图片列表 │ 画布：多边形 / SAM 预览     │ 实例列表   │
│          │ 工具：画点、闭合并、选实例  │ 类别 / 分  │
│          │ [远程预标注] [正点][负点]   │ 数 / 导出  │
└──────────┴────────────────────────────┴────────────┘
```

- **远程预标注**：当前图或批量队列。  
- **交互精修**：正/负点 → `/v1/interact` → 更新选中实例。  
- **本地兜底**：不连 SAM 也可手动画多边形。  
- 快捷键：保留翻页/保存；新增「闭合并」「删实例」；点选工具与画笔模式区分。

### 3.3 后端 API（fast-label 侧新增，草图）

| 方法 | 路径 | 行为 |
|------|------|------|
| GET/PUT | `/api/settings` | 增加 `sam_base_url`、`sam_enabled`、`label_mode` |
| POST | `/api/sam/prelabel` | 代理到远程 `/v1/prelabel`（避免浏览器跨域、可藏 token） |
| POST | `/api/sam/interact` | 代理 `/v1/interact` |
| GET/PUT | `/api/labels_seg/{name}` | 读写多边形列表 |
| POST | `/api/hard_cases` | 把当前图+prompts+最终 mask 归档 |
| GET | `/api/export/validate_seg` | seg 专用校验 |
| POST | `/api/export/rs-detect-seg` | 导出 YOLO-seg 集 |

原则：**浏览器不直连 SAM**（默认）；一律经 fast-label 代理，便于鉴权、日志、超时与降级。

---

## 4. GPU sam-service（独立小服务）

建议独立仓库或 `rs-detect`/`fast-label` 旁新目录 `sam-service/`（实现时可再定）。

### 4.1 运行时

- CUDA GPU；固定加载一个 SAM 权重（SAM2/SAM3）。  
- FastAPI / Triton 等均可；与 fast-label 同构用 FastAPI 便于联调。  
- 环境变量：`SAM_MODEL`、`SAM_DEVICE=cuda`、`SAM_MAX_SIDE`（限制边长）。

### 4.2 能力分期

| 阶段 | 能力 |
|------|------|
| S0 | `health` + `prelabel`（整图自动 / 可选 box） |
| S1 | `interact`（多点正负） |
| S2 | 接收 hard_cases、离线微调脚本、热加载或换权重 |

### 4.3 微调回流（后期）

- 输入：`data/hard_cases/**`（或服务器上的镜像目录）。  
- 周期：人工触发或周批；产出新 checkpoint → 配置切换。  
- 成功标准：预标注与定稿 mask 的平均 IoU↑、人均修正点击数↓（在 meta 里埋点）。

---

## 5. 与 YOLO11n-seg 的衔接

1. 导出 `dataset.yaml` + polygon labels。  
2. 训练示例（文档级，脚本可放 rs-detect）：

   ```bash
   yolo segment train model=yolo11n-seg.pt data=path/to/dataset.yaml imgsz=640 epochs=...
   ```

3. 上位机推理只加载 **n/s-seg** 权重；不依赖 SAM。  
4. 产线若仍用 detect 权重，与 seg 数据集 **目录隔离**，避免误训。

---

## 6. 里程碑与验收

### M1 — 契约与代理骨架

| 任务 | 验收 |
|------|------|
| settings：`sam_base_url` / `label_mode` | 可持久化到 `config/default.yaml` |
| `/api/sam/prelabel` 代理 + 超时/错误码 | Mock SAM 可联调 |
| `labels_seg` 读写 API | 多边形 CRUD 单测/手工测通过 |

### M2 — 多边形 UI + 本地精修

| 任务 | 验收 |
|------|------|
| 画布多边形绘制/编辑/删除/赋类 | 无 SAM 可完成全流程标注 |
| 保存 `labels_seg/` | 与 YOLO-seg 格式一致 |
| 导出 `rs-detect-seg` + validate | 可被 `yolo segment train` 读入 |

### M3 — 远程预标注

| 任务 | 验收 |
|------|------|
| GPU 上 sam-service S0 | health + prelabel |
| UI「远程预标注」写入实例列表 | 可一键改类、删多余 |
| 断网/超时降级 | 提示明确，可改手动画 |

### M4 — 交互式精修

| 任务 | 验收 |
|------|------|
| 正/负点 → interact | 更新当前实例 |
| 延迟与取消 | 慢网可取消；可撤销到上一 polygon |

### M5 — 困难样本回流

| 任务 | 验收 |
|------|------|
| 一键「标为困难」归档 | `hard_cases` 目录结构完整 |
| 埋点：修正次数、IoU（若有预标注） | 可统计 |
| （可选）微调脚本 + 换权重文档 | 跑通一次离线微调 |

---

## 7. 配置草案

`config/default.yaml` 增补（示例）：

```yaml
label_mode: segment   # detect | segment
sam:
  enabled: true
  base_url: http://gpu-host:8100
  token: ""           # 可选
  timeout_s: 60
  prelabel_max_side: 1024
export_seg_subdir: data/yolo_seg
hard_cases_dir: data/hard_cases
```

环境变量（对齐现有风格）：

| 变量 | 说明 |
|------|------|
| `FAST_LABEL_SAM_URL` | 覆盖 `sam.base_url` |
| `FAST_LABEL_SAM_TOKEN` | 鉴权 |
| `FAST_LABEL_LABEL_MODE` | `detect` / `segment` |

---

## 8. 风险与缓解

| 风险 | 缓解 |
|------|------|
| SAM 版本/API 不稳 | fast-label 只依赖自有 DTO；sam-service 内适配具体模型 |
| 交互延迟差 | 预标注异步；精修可关；本地多边形始终可用 |
| 类别混乱 | 强制赋类；导出校验类 id |
| 数据污染 YOLO | 困难样本与 YOLO 集分离；仅「定稿」进入 export |
| 与旧 detect 并存 | `label_mode` 分流；导出目录分离 |

---

## 9. 实施顺序（执行清单）

1. **写清 DTO + Mock sam-service**（本机可无 GPU 联调）。  
2. **labels_seg + 多边形 UI**（无 SAM 可标）。  
3. **YOLO-seg 导出 / 校验 / 训练冒烟**。  
4. **接真实 GPU SAM prelabel**。  
5. **interact 点选精修**。  
6. **hard_cases + 微调文档/脚本**。

---

## 10. 文档与仓库

- 本计划：`docs/plan-sam-yolo-seg.md`  
- 实现过程记入 `docs/DEVLOG.md`  
- README 增加「Segment / 远程 SAM」小节（实现 M2/M3 后写）  
- sam-service 若独立建库，在双方 README 互链
