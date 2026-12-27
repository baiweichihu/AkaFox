# `docs/handoffs/` — 异步交接单信箱

这里是各个独立对话 / Worker Agent 与总控 **`AkaFox-Assistant`** 之间的异步交接区。

## 使用规则

1. **命名规范**：`YYYY-MM-DD-<track>-<slug>.md`（例如 `2026-12-28-maplenet-v2-gpu-run.md`）。
2. **模板**：
   - 普通跨对话交接：复制 [`../templates/HANDOFF_TEMPLATE.md`](../templates/HANDOFF_TEMPLATE.md)
   - AutoDL 4090D 上卡申请：复制 [`../templates/GPU_REQUEST_TEMPLATE.md`](../templates/GPU_REQUEST_TEMPLATE.md)
3. **安全提醒**：交接单里**严禁保存任何长期密钥 / Token**（如 `.env.riichilab`）或 AutoDL 永久密码；临时 SSH 凭证用完即删，绝不提交进 Git。
4. **收尾闭环**：`AkaFox-Assistant` 验收并更新 [`../STATUS.md`](../STATUS.md) 后，将已完成的交接单顶部状态改为 `已完成` 留档即可。
