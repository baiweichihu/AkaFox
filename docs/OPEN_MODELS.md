# 开源非 LLM 立直麻将 ONNX 模型

AkaFox Playground 的座位与 AI 参谋面板可以直接加载 **libriichi 观测格式兼容** 的
ONNX 策略模型（输入 `obs [batch, C, 34]` 与合法动作 `mask [batch, 46]`，输出
46 维 Q 值/动作分数）。本文记录经过筛选的公开可下载模型、许可证注意事项，以及
获取和注册方式。

> 目录原则：只收录**公开、可验证、许可证开放**的非 LLM 立直麻将 ONNX 权重。
> 闭源模型（如 NAGA）、未公开权重（如 Suphx）或来源不明的转存/盗版权重不会被
> 收录，也不会被下载脚本接受。

## 观测版本（obs_version）

libriichi 的观测通道数随版本变化，注册表会通过 ONNX 输入形状自动推断：

| obs_version | 输入通道数（× 34 种牌） | 典型模型 |
|---:|---:|---|
| 1 | 938 | Mortal v1 |
| 2 | 942 | Mortal v2 |
| 3 | 934 | Mortal v3（`mortal3-b40c192`） |
| 4 | 1012 | Mortal v4（`Mortal-S42`）、AkaFox / MapleNet |

若 ONNX 图无法打开或输入形状为动态维，注册表会根据目录/文件名中的版本标记
（`mortal3` / `mortal4` / `s42` / `maplenet` 等）做保守回退推断。

## 当前收录的模型

| 目录 ID | 模型 | obs_version | 体积（约） | 许可证 | 来源 |
|---|---|---:|---:|---|---|
| `mortal3` | Mortal v3 (b40c192) | 3 | 43.0 MB | AGPL-3.0-or-later（Mortal 代码；以模型卡为准） | [hhim8826/mortal3-b40c192](https://huggingface.co/hhim8826/mortal3-b40c192) |
| `mortal4` | Mortal v4 S42 (ONNX) | 4 | 41.6 MB | Apache-2.0（权重）+ AGPL-3.0-or-later（Mortal 图代码） | [xzhe121/Mortal-S42-onnx](https://huggingface.co/xzhe121/Mortal-S42-onnx) |

### `mortal3`

- 文件：`assets/mortal3/mortal.onnx`
- 下载地址：<https://huggingface.co/hhim8826/mortal3-b40c192/resolve/main/mortal.onnx>
- 说明：AkaFox 仓库既有的 1v3 评测基线，ResNet 40×192、约 11.3M 参数，
  libriichi obs v3（934×34）。
- SHA-256：上游模型卡未固定发布该文件的摘要；下载脚本会在下载后计算并打印实际
  SHA-256，便于后续固定到目录元数据中。
- 许可证：Mortal 代码为 AGPL-3.0-or-later；使用或再分发权重前请核对上游模型卡。

### `mortal4`

- 文件：`assets/mortal4/model.onnx`
- 下载地址：<https://huggingface.co/xzhe121/Mortal-S42-onnx/resolve/main/model.onnx>
- SHA-256：`30381bf21389e2d25d3edf48fed11bf772336ef3daeee67d1bdae7fb9dd30cb4`
- 说明：`haor/Mortal-S42` 的 ONNX 导出，Mortal v4 权重（40×192 ResNet，
  约 41.6 MiB），obs v4（1012×34），输出 46 维 Q 值。导出未修改、未量化权重。
- 许可证：上游权重为 Apache-2.0；导出图结构来自 AGPL-3.0-or-later 的 Mortal
  源码。若将模型作为网络服务提供，请同时遵守 AGPL-3.0-or-later 的相关义务。

### 未收录的模型类型

- **NAGA**：闭源商业模型，不收录、不下载。
- **Suphx**：论文公开，但未公开发布可下载权重，不收录。
- **Akochan**：开源但使用独立引擎/权重格式，并非 libriichi ONNX 接口。
- **Akagi / Hakugin 等**：运行时或权重格式不同，未验证为 libriichi 兼容 ONNX；
  不在本目录中，避免误下载不兼容或来源不明的权重。

## 获取模型

```bash
# 查看目录与元数据（ID、obs_version、大小、许可证、来源、SHA-256）
python scripts/fetch_open_models.py --list

# 机器可读 JSON
python scripts/fetch_open_models.py --list --json

# 下载到 assets/mortal3/mortal.onnx 与 assets/mortal4/model.onnx
python scripts/fetch_open_models.py --download mortal3
python scripts/fetch_open_models.py --download mortal4

# 可选：指定目标根目录 / 覆盖已有文件
python scripts/fetch_open_models.py --download mortal4 --dest assets --force
```

下载脚本只接受目录内的 ID（及少量别名，如 `mortal3-b40c192`、`mortal-s42-onnx`），
会校验 HTTPS 来源域名、开放许可证、obs_version 以及（若已固定）SHA-256；校验失败
时不会保留半成品文件。

## 注册到 Playground

1. 下载模型到 `assets/`（或手动放入 `assets/` / `runs/` 下任意子目录）。
2. 启动或重启 Playground：

   ```bash
   python scripts/run_playground.py --port 8000
   ```

3. 注册表会递归扫描 `assets/**/*.onnx` 与 `runs/**/*.onnx`，跳过辅助产物
   （`grp`、`tenpai`、`belief`、`value`、`aux` 及其 `_` 后缀变体），并按以下规则
   分类：

   | 条件 | `kind` | 标签示例 |
   |---|---|---|
   | `.pt` AkaFox 检查点（默认仅旗舰白名单可见） | `akafox` | `bc_maplenet_full_4090/bc_best` |
   | 路径/文件名含 `akafox`、`maplenet`、`maple_net` 的 `.onnx` | `akafox` | `akafox/model` |
   | 路径/文件名含 `mortal` 的 `.onnx` | `mortal` | `Mortal v3`、`Mortal v4 S42` |
   | 其他任意 `.onnx` | `other` | 文件名或父目录名 |
   | 内置牌效模型 | `heuristic` | `牌效启发式` |

4. 若模型目录下有 `model_meta.json`，可用 `label` / `name` 覆盖显示名、用
   `kind` 覆盖分类、用 `obs_version` 指定观测版本。
5. 自定义 AkaFox 检查点白名单仍可通过 `assets/playground_models.json` 或
   `runs/playground_models.json`（`{"akafox": ["..."]}`）配置；默认旗舰
   `DEFAULT_AKAFOX_ALLOWLIST` 行为保持不变。

### 分类与加载说明

- `mortal` 与 `other` 的 ONNX 模型统一由 `MortalOnnxEngine` 加载（输入 obs/mask，
  输出 Q 值），因此只要 I/O 形状兼容 libriichi，即使不属于 Mortal 家族也可以作为
  `other` 参与对局与参谋推理。
- `akafox` 的 `.pt` 检查点仍走 `MapleNetEngine` 并支持 Belief 读牌头；`.onnx`
  导出若命名为 `akafox`/`maplenet` 则分类为 `akafox`，但按通用 ONNX 推理路径加载，
  不提供 MapleNet 的 Belief 输出。
- `heuristic` 为内置牌效模型，不需要任何权重文件。

## 许可证与合规提示

- 使用第三方权重前请阅读对应模型卡与上游仓库许可证；本仓库不重新分发权重文件。
- Mortal 源码为 AGPL-3.0-or-later；如果修改 Mortal 代码或通过网络提供基于它的
  服务，请遵守 AGPL 的源码提供等义务。
- `mortal4` 的 ONNX 权重上游声明为 Apache-2.0，但导出图源自 AGPL-3.0-or-later
  的 Mortal 代码；商用或再分发前请自行确认两项许可的适用方式。
- 若你发现某个公开模型存在许可证不明、来源不明或疑似盗版，请不要加入目录或下载；
  可以改用本地自行训练/导出的权重，并按 `other` 或 `akafox` 分类放入 `assets/`。

## 验证

```bash
python scripts/fetch_open_models.py --list
python tests/test_playground.py
```

测试覆盖 `mortal` / `other` / `akafox` / `heuristic` 分类、obs 版本推断以及
`fetch_open_models.py --list` 的目录元数据输出。
