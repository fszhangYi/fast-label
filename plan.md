# fast-label 开发计划

> 配套 **rs-detect**：快速产出 YOLO 检测训练物料（`images/` + `labels/` + `dataset.yaml`）。  
> 原则：**软件架构、辅助能力、视觉样式与 rs-detect 保持一致**；业务只做「标框 → 导出」，不重复感知/臂控。

关联：

| 文档 / 仓库 | 关系 |
|-------------|------|
| `../rs-detect` | 训练消费方；导出目标 `data/yolo/` |
| `../rs-detect/scripts/train_yolo_cardboard.sh` | 导出后的训练入口 |
| `../rs-detect/web/public/index.html` | Web 样式与顶栏交互的参照实现 |
| 本仓库当前骨架 | 已有 inbox/workspace、YOLO I/O、导出 API（需按本计划对齐架构与 UI） |

---

## 0. 目标与非目标

### 0.1 目标

1. 浏览器内快速画 YOLO 框（默认类别 `cardboard`）。
2. 一键导出到 `rs-detect/data/yolo`，可直接训练。
3. **架构同构**：`FastAPI` + `service` + `web/public`（Ant Design）+ `config/` + `start_web.sh`。
4. **辅助能力同构**：设置、重启、安全关闭、约 3s 开浏览器、`message` 反馈、路径可配。
5. **样式同构**：浅底、顶栏 `#001529`、Card/Button/Tag 与 rs-detect 同一套 Ant Design 5 用法。

### 0.2 非目标（v1）

- 不做 RealSense 出流 / 臂控 / M2 管道（由 rs-detect 负责）。
- 不做分割多边形、自动预标（可列为后续增强）。
- 不内嵌 ultralytics 训练（训练仍在 rs-detect）。

---

## 1. 与 rs-detect 对齐的软件架构

### 1.1 对照表

| 层 | rs-detect | fast-label（对齐后） |
|----|-----------|----------------------|
| 启动 | `./start_web.sh`（venv、开浏览器、restart 循环） | 同名模式：`./start_web.sh` |
| API | `src/rs_detect/api/server.py` | `src/fast_label/api/server.py` |
| 业务 | `src/rs_detect/service.py` | `src/fast_label/service.py`（标注会话、导出） |
| 路径 | `paths.py` + `ROOT` / restart flag | 同构 `paths.py` + `.fast_label_restart` |
| 配置 | `config/*.yaml` | `config/default.yaml`（由现 `configs/` 迁入） |
| 前端 | `web/public/index.html`（React+Ant CDN） | 同目录同栈，去掉暗色自制 CSS |
| 包入口 | `python -m uvicorn rs_detect.api.server:app` | `uvicorn fast_label.api.server:app` |
| 脚本 | `scripts/*` | 保留 `export_to_rs_detect.sh`；`serve.sh` 可薄封装或弃用 |

### 1.2 目标目录树

```text
fast-label/
├── plan.md                 # 本计划
├── README.md
├── start_web.sh            # 对齐 rs-detect：venv / 开浏览器 / restart 循环
├── pyproject.toml
├── config/
│   └── default.yaml        # host/port、classes、rs_detect_root、路径、val_ratio
├── data/
│   ├── inbox/              # 待摄入
│   └── workspace/
│       ├── images/
│       └── labels/         # YOLO txt，与图片同 stem
├── docs/                   # 可选：DEVLOG
├── scripts/
│   ├── export_to_rs_detect.sh
│   └── env.sh              # 可选，对齐 rs-detect
├── src/fast_label/
│   ├── __init__.py
│   ├── paths.py            # ROOT、WEB_STATIC、RESTART_FLAG、ensure_dirs
│   ├── service.py          # LabelService：列表/读写框/ingest/upload/export
│   ├── yolo_io.py          # YOLO txt 解析与写出
│   ├── export.py           # → rs-detect/data/yolo train/val 划分
│   └── api/
│       ├── __init__.py
│       └── server.py       # FastAPI：/api/* + 静态挂载 + restart/shutdown
└── web/public/
    ├── index.html          # Ant Design 布局（对齐 rs-detect）
    └── favicon.svg         # 可复用/仿制
```

### 1.3 后端分层（与 rs-detect 相同职责切分）

```text
Browser (Ant UI)
    │  fetch /api/*
    ▼
api/server.py          # 路由、Pydantic、HTTPException、静态资源、系统控制
    │
    ▼
service.py             # 无 HTTP：workspace 状态、保存、导出编排
    │
    ├── yolo_io.py
    └── export.py  ──►  ../rs-detect/data/yolo/
```

- **禁止**在 `index.html` 里直接写磁盘路径逻辑；导出目标只来自服务端配置。
- **禁止**在 API 层堆业务；与 rs-detect 一样，路由薄、Service 厚。

### 1.4 系统级 API（辅助功能对齐）

从 rs-detect 复用同一交互语义：

| 方法 | 路径 | 行为 |
|------|------|------|
| GET | `/api/health` | `{ ok, service: "fast-label", version }` |
| POST | `/api/system/restart` | 写 restart flag → 退出进程；`start_web.sh` 拉起 |
| POST | `/api/system/shutdown` | 清理后安全退出（标注无相机，清理=刷盘/关文件） |
| GET/PUT | `/api/settings` | 可改：`rs_detect_root`、`export_subdir`、`val_ratio`、`classes`、inbox/workspace 展示路径 |

业务 API（已有，迁入 `api/server.py` 后保持稳定）：

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/config` | 前端初始化 |
| GET | `/api/images` | 列表 + labeled 标记 |
| GET | `/api/image/{name}` | 原图 |
| GET/PUT | `/api/labels/{name}` | YOLO boxes |
| POST | `/api/ingest` | inbox → workspace |
| POST | `/api/upload` | 多文件上传 |
| POST | `/api/export/rs-detect` | 划分 train/val 并写出 |

环境变量（对齐命名风格）：

| 变量 | 默认 | 说明 |
|------|------|------|
| `FAST_LABEL_WEB_HOST` | `0.0.0.0` | 绑定 |
| `FAST_LABEL_WEB_PORT` | `6010` | 端口（避开 rs-detect `8787`） |
| `FAST_LABEL_OPEN_BROWSER` | `1` | 启动约 3s 后开浏览器 |

---

## 2. UI / 样式对齐（必须）

当前 `web/public/index.html` 为暗色自制 CSS，**下一阶段整体改为与 rs-detect 同栈同貌**。

### 2.1 技术栈（与 rs-detect 相同）

- React 18 + Ant Design 5（CDN：`react` / `react-dom` / `antd` / `babel-standalone`）
- `antd` `Layout` / `Header` / `Content` / `Card` / `Button` / `Space` / `Tag` / `Modal` / `Upload` / `message` / `Typography`
- 页面背景 `#f5f5f5`；顶栏 `background: #001529`
- 顶栏按钮使用与 rs-detect 相同的 `.header-actions` 覆盖样式（白底 default / 蓝 primary / 红 danger）

### 2.2 顶栏（辅助按钮保持一致）

```text
[ fast-label · YOLO 标注 ]     ……     [设置] [重启] [安全关闭]
```

| 按钮 | 行为（对齐 rs-detect） |
|------|------------------------|
| **设置** | Modal：导出路径、`val_ratio`、类别列表、workspace/inbox 只读路径 |
| **重启** | `Modal.confirm` → `POST /api/system/restart` → loading → 轮询 health → 刷新 |
| **安全关闭** | `Modal.confirm` → `POST /api/system/shutdown` → 展示「后端已关闭」页 |

### 2.3 主区布局（业务，风格仍用 Ant）

对齐 rs-detect「左控右视」习惯（机械臂 Tab 同思路）：

```text
┌──────────────┬─────────────────────────┬─────────────┐
│ Card 图片列表 │ Card 画布 + 工具条       │ Card 类别/  │
│ Tag 已标/未标 │ Button 翻页/保存/删框    │ 框列表/导出 │
└──────────────┴─────────────────────────┴─────────────┘
```

- 工具条用 `Space` + `Button`（`type="primary"` 保存；`danger` 删框）。
- 反馈统一 `message.success` / `message.error`，不用自制 toast。
- 画布可保留 `<canvas>`，外层用 `Card` + 浅色边框圆角（与 rs-detect preview/Card 一致），**不要**整页暗色主题。

### 2.4 快捷键（功能保留，提示用 Ant `Typography.Text type="secondary"`）

| 键 | 动作 |
|----|------|
| A / ← | 上一张（脏数据先自动保存） |
| D / → | 下一张 |
| S | 保存 |
| Delete | 删除选中框 |
| 1–9 | 切换/赋类别 |

---

## 3. 数据与 rs-detect 契约

### 3.1 标注格式

- 图片：`data/workspace/images/*.{jpg,png,…}`
- 标签：`data/workspace/labels/{stem}.txt`
- 每行：`cls cx cy w h`（归一化 0–1），与 Ultralytics / rs-detect 一致
- 默认 `classes: [cardboard]` ↔ `rs-detect/config/yolo.yaml` 的 `class_filter`

### 3.2 导出契约

写出到 `{rs_detect_root}/data/yolo/`：

```text
images/train|val/
labels/train|val/
dataset.yaml          # names 与 classes 一致
```

导出后用户侧只跑：

```bash
cd ../rs-detect && ./scripts/train_yolo_cardboard.sh
```

### 3.3 与 rs-detect 的边界

| 归属 | 内容 |
|------|------|
| **fast-label** | 采集图入库、人工标框、划分、写出 dataset |
| **rs-detect** | YOLO 环境、训练脚本、推理、`models/cardboard_yolo.pt`、产线检测 |

两边 README 互链；**不**把标注 UI 塞进 rs-detect 主界面（保持仓库职责分离）。

---

## 4. 里程碑

### M0 — 架构对齐骨架（本计划落地的第一步）

| 任务 | 验收 |
|------|------|
| 迁目录：`configs/`→`config/`，`api/server.py` + `service.py` + `paths.py` | import / 启动路径清晰 |
| 新增 `start_web.sh`（开浏览器 + restart 循环） | 与 rs-detect 启动体验一致 |
| `/api/system/restart` · `shutdown` · `/api/settings` | 顶栏三键可联调 |
| 端口 / 环境变量文档写入 README | 可双开：8787 + 6010 |

### M1 — UI 样式与辅助对齐

| 任务 | 验收 |
|------|------|
| 重写 `web/public/index.html` 为 React+Ant | 顶栏/背景/按钮与 rs-detect 目测一致 |
| 设置 / 重启 / 安全关闭 | 交互文案与确认框对齐 |
| 列表 / 工具条 / 导出改为 Ant 组件 | 无暗色自制主题残留 |

### M2 — 标注体验巩固（功能）

| 任务 | 验收 |
|------|------|
| 画框、选框、删框、快捷键、自动保存翻页 | 标完 50 张无丢标 |
| Upload + Ingest inbox | 两种进图方式可用 |
| 导出 train/val + dataset.yaml | rs-detect `train_yolo_cardboard.sh` 能读入 |

### M3 — 配套加固

| 任务 | 验收 |
|------|------|
| 导出前校验（无框图警告、类别越界） | 明确 `message` 提示 |
| 可选：从 rs-detect `data/captures` 一键导入 | 设置项或按钮 |
| `docs/DEVLOG.md` 简记 | 与 rs-detect 文档习惯一致 |

```text
M0 架构同构 ──► M1 Ant 样式/顶栏 ──► M2 标注闭环 ──► M3 导入/校验加固
                      │
                      └─ 始终导出 → rs-detect/data/yolo → train_yolo_cardboard.sh
```

---

## 5. 实现约束（给后续改代码用）

1. **样式**：新增 UI 只使用 Ant Design 与 rs-detect 已有视觉变量；禁止再引入独立暗色 design system。
2. **按钮**：系统级仅「设置 / 重启 / 安全关闭」；业务按钮文案简洁（保存、导出到 rs-detect、Ingest、Upload）。
3. **架构**：新功能先落 `service.py`，再挂路由；前端只调 `/api/*`。
4. **兼容**：导出路径默认 `../rs-detect`，可用设置覆盖，不写死绝对路径进仓库。
5. **质量**：改 UI 后保留现有 YOLO 读写与导出单测/手测路径（至少：标 1 张 → 导出 → `dataset.yaml` 存在）。

---

## 6. 当前状态

| 里程碑 | 状态 |
|--------|------|
| **M0** 架构同构（`api/` + `service/` + `paths` + `start_web.sh` + system API） | **已完成** |
| **M1** Ant 顶栏 / 设置 / 重启 / 安全关闭 | **已完成** |
| **M2** 标注闭环（画框 / 导出） | **已完成** |
| **M3** 校验 / captures 导入 / DEVLOG | **已完成** |

---

## 7. 下一步（可选）

1. 从真实 D435/D405 captures 批量标框 → 导出 → `train_yolo_cardboard.sh`。  
2. 预标（用现有 YOLO 权重出草稿框）若需要再开新里程碑。
