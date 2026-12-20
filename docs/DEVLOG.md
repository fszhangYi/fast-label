# fast-label DEVLOG

配套 rs-detect 的 YOLO 快速标注工具。架构 / 顶栏 / Ant 样式对齐 rs-detect，详见 `../plan.md`。

## 2026-11-15

- GPU `server_sam3` 交付同步：`docs/sam3-gpu-sync.md`；`assist.backends` 对齐（隧道 `127.0.0.1:8100` / `FAST_LABEL_SAM_URL`）
- 多轮辅助标注：`merge=replace_class`（只替换当前类，保留其它类）
- Agent 对接文档：`docs/agent-sam3-frontend-contract.md`（GPU 部署 SAM3 ↔ fast-label 契约）
- 新增计划：`docs/plan-sam-yolo-seg.md`（远程 SAM 预标注 / 交互精修 / 困难样本回流 / YOLO11n-seg；上位机 CPU）
- **实现 M1–M5 骨架**：
  - `label_mode` / `sam.*` 配置与 settings API
  - `labels_seg` 读写、`seg_io`、YOLO-seg 校验/导出（`data/yolo_seg`）
  - `/api/sam/{health,prelabel,interact}` 代理；`/api/hard_cases` 归档
  - Web：Segment 多边形绘制、远程预标注、正负点精修、困难样本
- 旁路服务：`../sam-service`（默认 mock；SAM2 可接；SAM3 适配口）
- 部署与接口：`docs/sam3-deploy.md`
- **辅助标注 UX**：`assist.backends` YAML 列表 → UI 下拉选择；按 `prompts.text/box/points` 切换前端输入；独立按钮「辅助标注」触发（不再混在画布工具栏）
- SAM3 默认 `prompts.text: true`；提示词经 HTTP `prompts.text`/`text` 发给 sam-service，响应回显 `accepted_prompts`
- 快捷键：P 辅助标注、R 精修、V/X/N/B 工具、A/D 翻页、S 保存、? 帮助等

## 2026-11-13

### M0 / M1 / M2

- 目录对齐：`config/`、`src/fast_label/{api,service,paths}`、`start_web.sh`（开浏览器 + `.fast_label_restart`）
- 顶栏：设置 / 重启 / 安全关闭
- Web：React + Ant Design 5，画框 / Upload / Ingest / 导出到 `rs-detect/data/yolo`

### M3

- **导出校验**：`GET /api/export/validate`；类别越界 / 非法几何为错误；未标注跳过、样本过少为警告（UI 确认后 `force=true`）
- **captures 导入**：`GET|POST /api/import/captures`，默认 `{rs_detect_root}/data/captures`，只拷 `*_color.*`，跳过 depth/meta 与已存在同名
- 设置可覆盖 `captures_dir`；CLI：`./scripts/export_to_rs_detect.sh [--force]`
