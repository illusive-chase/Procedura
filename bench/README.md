# bench — coding-plan 3D 评测基准

基于 [3DHarnessBench](https://github.com/llada60/3DHarnessBench)（commit `6d60f4a6`，Apache-2.0）的数据、渲染 rig、prompt 与指标体系，接入 **Procedura** 及基线 / 后续改版 method 的公平评测框架。

## 核心设计原则

- **数据复用与零泄露**：使用 3DHarnessBench 的 `object_benchmark/`（支持 `w_texture` 与 `wo_texture`）。通用 brief 不泄露数据集内部类名（如 `BowlFactory`）。
- **仅驱动 Procedura 支持的 coding-plan CLI**：支持 `codex` 与 `claude`（无需单独 API key），完整透传 `--model` 与 `--effort`。
- **严格隔离与可靠计费**：
  - 所有 CLI 子进程均归属独立进程组（`start_new_session=True` + `os.killpg`），超时或中断时连同子进程一并回收，杜绝孤儿进程；
  - 非 Procedura method 在仓库外临时目录执行，启用记忆/父目录配置/Hook/MCP 严格隔离（Claude 使用 `--settings` + `--setting-sources user` + `--strict-mcp-config` + `--tools Read`；Codex 使用任务级 `CODEX_HOME`、`features.memories=false`、`project_doc_max_bytes=0`、`features.hooks=false`、`--sandbox read-only` + `-i` 原生传图）；
  - Claude 采用 `--output-format stream-json --verbose --session-id <uuid>` 并结合 transcript 按 `requestId` 聚合用量；Codex 累加所有 `turn.completed` 并结合任务级 rollout `token_count` 恢复用量——即使超时也能保留完整 token 与 `api_calls`，且跨 CLI token 口径严格对齐 3DHarnessBench（`input` 均含缓存读取，`total` 不重复计入缓存 token）。
- **公平渲染与共同实例对比**：
  - Procedura Z-up `.obj` 收集时以 `forward_axis='Y', up_axis='Z'` 导入 Blender 并转为标准 glTF 2.0 Y-up `output/model.glb`（同时 `blender_render_glb.py` 也支持 `--obj-forward-axis`/`--obj-up-axis` 与 `deliverable_meta.json`）；
  - `bench/grade.py` 使用 `--metrics-python` 执行指标脚本，带交付物 SHA256 指纹失效检查，支持 `--grey-shaded` 与 `wo_texture`；
  - `bench/compare.py` 严格按共同实例交集从 `per_instance` 记录重算所有指标（Chamfer、Betti 及 β₀/β₁/β₂、SigLIP2/DINOv2/DINOv3、usage）。

## 目录结构

```
bench/
├── common.py                # 路径、工具链解析、交付物指纹、JSON 工具
├── cli.py                   # coding-plan CLI 驱动（codex/claude）、隔离、进程组清理与用量归一化
├── dataset.py               # 数据下载（hf，支持 --instances / --all）与 case 输入准备
├── run.py                   # 批量/并发调度、限流快失败、隔离 case 目录
├── grade.py                 # 统一评分：指纹校验 → Blender 渲染/GLB 导出 → 指标 → evaluation_run.json
├── compare.py               # 共同实例重聚合对比表（支持 evaluated / ok 子集与 DINOv3）
├── blender_render_glb.py    # 统一 Blender rig 渲染（含 Z-up OBJ 轴向、GN 实体化、灰模渲染）
├── methods/
│   ├── base.py              # Method 基类与状态诚实记录（不将失败残留 mesh 覆写为 ok）
│   ├── procedura.py         # Procedura method（Single-view）：独立 .procedura + mcp/setup.py + 多会话续接 + worker 回收 + finish 校验 + Z-up 转 GLB
│   ├── blender_python.py    # 3DHarnessBench 迭代视觉反馈基线（默认 --iterations 3，禁用 shell，复用 vendored image_only / image_iterations）
│   └── plain_codex.py       # 裸 Codex agentic 基线（自由 Blender Python + 多视角渲染自检 + Linux mount namespace 防 GT/兄弟输出泄题隔离）
├── tests/test_bench.py      # 单元测试（不联网、不调真实 CLI）
└── third_party/harnessbench # vendor 自上游的 metrics/、渲染核心与 prompts/（Apache-2.0）
```

## 快速开始

```bash
# 1) 下载指定实例（或用 --all 下载全套 100 实例）到 bench/data/benchmark/
python3 -m bench.dataset fetch --instances BowlFactory

# 2) 用同一 CLI + 模型运行 Procedura（仅支持 Single-view）
python3 -m bench.run --method procedura --setting Single-view \
  --instances BowlFactory --cli codex --model ttsw-codex-gpt-6.2-astra --effort high

# 3) 用同一 CLI + 模型运行 Blender-Python 迭代基线（默认 --iterations 3，非 agentic）
python3 -m bench.run --method blender-python --setting Single-view \
  --instances BowlFactory --cli codex --model ttsw-codex-gpt-6.2-astra --effort high

# 3b) 用同一 CLI + 模型运行 Plain-Codex 自由 agentic 基线（带 mount-namespace 防泄题隔离）
python3 -m bench.run --method plain-codex --setting Single-view \
  --instances BowlFactory --cli codex --model ttsw-codex-gpt-6.3-astra --effort high

# 4) 统一评分（无论当前激活哪个 conda 环境，均严格使用 --metrics-python）
python3 -m bench.grade --method procedura --setting Single-view \
  --instances BowlFactory --metrics-python /home/kkaiye/miniforge3/envs/mvs/bin/python \
  --encoders siglip2 dinov2

python3 -m bench.grade --method blender-python --setting Single-view \
  --instances BowlFactory --metrics-python /home/kkaiye/miniforge3/envs/mvs/bin/python \
  --encoders siglip2 dinov2

# 5) 共同实例公平对比
python3 -m bench.compare --setting Single-view --methods procedura blender-python
```
