---
title: AkaFox RiichiLab Bot
emoji: 🦊
colorFrom: red
colorTo: orange
sdk: docker
app_port: 7860
pinned: false
---

# AkaFox · RiichiLab 24/7 云端托管指南（Hugging Face Spaces）

> 将本文件（含顶部 YAML frontmatter）复制到 Hugging Face Space 根目录作为 `README.md`，即可在免费 CPU Space（2 vCPU / 16 GB RAM）上 **24/7 同时挂机运行两条 RiichiLab Bot**：
> - **主 Bot (`MapleNet-v0.1.0-lite`)**：`8.90 MB` 6L-256 INT8 ONNX 模型（约 `2.1 ms/step`）
> - **规则树 Bot (`MapleNet-v0.1.0-tree`)**：`~21 KB` 纯规则树引擎（`R3a_clean_betaori`，47 叶节点 + 47 线性权重，零神经参数，`0.379 ms/step`）

---

## 5 分钟上线步骤

### 第 1 步：创建 Hugging Face Space
1. 登录 [Hugging Face Spaces](https://huggingface.co/spaces) → 点击 **New Space**。
2. 填写 Space 名称（例如 `akafox-riichilab-bot`），建议选择 **Private**（或 Public + 配置 `DASHBOARD_TOKEN`）。
3. **Select the Space SDK**：选择 **Docker** → 模板选 **Blank**。
4. **Space hardware**：选择 **CPU basic (Free, 2 vCPU · 16 GB RAM)**，免费且绰绰有余。

### 第 2 步：准备并推送部署文件
由于主仓库 `.gitignore` 忽略了 `third_party/` 与 `assets/`，向 HF Space 推送时请注意：

- **`libriichi` 无需手动拷贝**：`Dockerfile` Stage 1 会自动从固定版本 `Equim-chan/Mortal@0cff2b52` 编译 `libriichi` wheel，Runtime Stage 不装 PyTorch（镜像精简、零多余依赖）。
- **必须包含以下目录/文件**（将 `deploy/hf_spaces/Dockerfile` 与本 `README.md` 放到 Space 根目录）：
  ```text
  <HF Space Root>/
  ├── README.md                                              # 本文件（含顶部 YAML frontmatter）
  ├── Dockerfile                                             # 复制自 deploy/hf_spaces/Dockerfile
  ├── pyproject.toml
  ├── src/akafox/                                            # AkaFox Python 包（含 rule_tree.py）
  ├── scripts/riichilab_bot.py
  ├── deploy/hf_spaces/app.py
  ├── assets/akafox_rule_tree_r3a/
  │   ├── rule_tree_optimal.json                             # ~21 KB，可直接 Git 提交
  │   └── model_meta.json
  └── assets/akafox_maplenet_6L_256_int8/
      ├── akafox_maplenet_6L_256_int8.onnx                   # 8.90 MB，需用 Git LFS 或 HF 网页上传
      └── model_meta.json
  ```
- **推送示例（命令行）**：
  ```bash
  git clone https://huggingface.co/spaces/<你的用户名>/<Space名> hf-space
  cd hf-space
  git lfs install
  git lfs track "*.onnx"

  # 从本地 AkaFox 仓库拷贝所需文件
  cp ../akafox/deploy/hf_spaces/README.md ./README.md
  cp ../akafox/deploy/hf_spaces/Dockerfile ./Dockerfile
  cp ../akafox/pyproject.toml ./
  mkdir -p scripts deploy/hf_spaces src assets
  cp ../akafox/scripts/riichilab_bot.py scripts/
  cp ../akafox/deploy/hf_spaces/app.py deploy/hf_spaces/
  cp -r ../akafox/src/akafox src/
  cp -r ../akafox/assets/akafox_maplenet_6L_256_int8 assets/
  cp -r ../akafox/assets/akafox_rule_tree_r3a assets/

  git add .gitattributes README.md Dockerfile pyproject.toml scripts deploy src assets
  git commit -m "Deploy AkaFox RiichiLab 24/7 bots"
  git push
  ```
  > 首次 Docker 构建需编译 Rust `libriichi`，约耗时 **4~6 分钟**；后续代码修改会命中 Docker 缓存，仅需数十秒。

### 第 3 步：配置 Space Secrets（严禁写入代码或 Git）
进入 Space 页面 → **Settings** → **Variables and secrets** → **New secret**：

| Secret / Variable 名称 | 必填 | 说明 |
|---|---|---|
| `RIICHILAB_BOT_TOKEN` | **必填**（主 Bot） | RiichiLab 主 Bot Token；非空即自动启动 `MapleNet-v0.1.0-lite` |
| `RULE_BOT_TOKEN` | 可选（第二条 Bot） | 填上第二个 RiichiLab Bot Token 后，同一容器将**并行挂起**纯规则树 Bot `MapleNet-v0.1.0-tree` |
| `DASHBOARD_TOKEN` | **强烈建议** | 保护 `/` 状态页、`/api/status` 与 `POST /api/restart`；不设则远程重启接口默认关闭（返回 403） |

可选覆盖变量（在 **Variables** 中按需配置，不填均走最优默认值）：

| Variable 名称 | 默认值 | 说明 |
|---|---|---|
| `MAPLENET_ENABLED` | `true` | 设为 `false` 时主 Bot 优雅待机（不连 RiichiLab，便于本地/云端无缝切换防互踢） |
| `MAPLENET_MODE` | `ranked` | `ranked` 或 `validate`（新 Bot 首次验证可先设 `validate`，通过后改回 `ranked`） |
| `MAPLENET_MODEL_PATH` | `/app/assets/akafox_maplenet_6L_256_int8/akafox_maplenet_6L_256_int8.onnx` | 覆盖主 Bot 模型路径 |
| `MAPLENET_BOT_NAME` | `MapleNet-v0.1.0-lite` | 主 Bot 显示名 |
| `MAPLENET_THREADS` | `2` | ONNX Runtime 线程数（匹配 HF 免费 2 vCPU） |
| `RULE_BOT_ENABLED` | `true` | 设为 `false` 时规则树 Bot 优雅待机 |
| `RULE_BOT_MODE` | `ranked` | 规则树 Bot 模式（`ranked` 或 `validate`） |
| `RULE_BOT_MODEL_PATH` | `/app/assets/akafox_rule_tree_r3a/rule_tree_optimal.json` | 覆盖规则树 JSON 路径 |
| `RULE_BOT_NAME` | `MapleNet-v0.1.0-tree` | 规则树 Bot 显示名 |

### 第 4 步：配置免费保活（防止 HF 48 小时无访问休眠）
Hugging Face 免费 Space 在连续 48 小时无外部 HTTP 请求时会自动休眠。使用免费监控定时 ping `/health` 即可保持 24/7 在线：

1. 注册免费 [UptimeRobot](https://uptimerobot.com/) 或 [Cron-job.org](https://cron-job.org/)。
2. 新建一个 HTTP(s) GET 监控：
   - **URL**：`https://<你的用户名>-<Space名>.hf.space/health`
   - **间隔**：每 **30 分钟** 一次
3. `/health` 保持**免鉴权**，仅返回极简状态 `{"ok": true, "uptime_s": ..., "bots": {...}}`，绝不泄露任何 Token、对局日志或牌谱细节。

### 第 5 步：本机随时查看状态 & 远程一键重启
- **浏览器实时状态页**：
  打开 `https://<你的用户名>-<Space名>.hf.space/`（如设置了 `DASHBOARD_TOKEN`，输入密码即可进入，或直接访问 `?token=<你的DASHBOARD_TOKEN>`）。
- **命令行查看 JSON 状态**：
  ```bash
  curl -s -H "Authorization: Bearer <DASHBOARD_TOKEN>" \
    "https://<你的用户名>-<Space名>.hf.space/api/status"
  ```
- **远程一键重启 Bot**（支持 `maplenet` / `rule` / `all`）：
  ```bash
  curl -X POST -H "Authorization: Bearer <DASHBOARD_TOKEN>" \
    "https://<你的用户名>-<Space名>.hf.space/api/restart?bot=maplenet"

  curl -X POST -H "Authorization: Bearer <DASHBOARD_TOKEN>" \
    "https://<你的用户名>-<Space名>.hf.space/api/restart?bot=rule"

  curl -X POST -H "Authorization: Bearer <DASHBOARD_TOKEN>" \
    "https://<你的用户名>-<Space名>.hf.space/api/restart?bot=all"
  ```

---

## 安全与运维提醒

1. **上线前务必轮换旧 Token**：如果你此前在本机或测试环境使用过旧的 RiichiLab Bot Token，建议上线 HF Spaces 前在 RiichiLab 后台**重新生成/轮换（Rotate）Bot Token**，然后只将新 Token 填入 HF Spaces Secrets，避免本地旧会话与云端容器同时连接导致互踢。
2. **日志脱敏与磁盘保护**：所有 Bot 运行日志写入内存 200 行 Ring Buffer（自动对 `RIICHILAB_BOT_TOKEN`、`RULE_BOT_TOKEN`、`DASHBOARD_TOKEN` 及 `Bearer` 字段做 `[REDACTED]` 脱敏），对局日志落盘于容器 `/tmp/akafox_riichilab/`（兼容 HF Spaces 非 root UID 1000 权限）。
3. **自动容错重连**：子进程意外退出时自动按 `5s → 10s → 30s → 60s` 指数退避重启；未配置某个 Bot 的 Token 时自动进入优雅待机态，不影响另一条 Bot 与 `/health` 探活。
