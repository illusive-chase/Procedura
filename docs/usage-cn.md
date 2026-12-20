# Procedura 本地 conda 环境使用说明

**结论**：TC1 上的 `/home/kkaiye/Procedura` 已配好 Procedura MCP 所需的全部依赖。
conda 环境 `procedura` + 仓库内 `.procedura/` 工具链 + **仅项目级** MCP 配置。
单测、类型检查与原生 MCP 冒烟（真实 OpenSCAD 编译 + Blender 渲染 + 收据校验，不调用模型）均已通过。
**真实建模用例（`painted_iso`）未跑**，留给下游节点执行（见第 4 节）。

## 1. 组件与位置

| 组件 | 版本 | 位置 |
| --- | --- | --- |
| conda 环境 | Python 3.12.16、Pillow 12.3.0 | `/home/kkaiye/miniforge3/envs/procedura` |
| glibc sysroot（给 OpenSCAD 用） | glibc 2.39（conda-forge `sysroot_linux-64`）+ GL/X11/字体库 | 同上 conda 环境 |
| Bun | 1.4.5 | `.procedura/bun/bin/bun` |
| Node 依赖 | `bun install --frozen-lockfile` | 仓库根 `node_modules/`（Studio 的 `web/` 未装，MCP 不需要） |
| OpenSCAD | 快照 2026.12.17，含 Manifold 后端 | `.procedura/prefix/openscad`（包装脚本）→ `openscad.extracted/` |
| Blender | 5.3.1 | `.procedura/prefix/blender/blender` |
| Isaac Sim | **未安装** | 运动物理校验会记为“不可用” |
| MCP 配置 | `procedura` stdio server + hooks | `.mcp.json`、`.claude/settings.local.json`、`.claude/skills/procedura/`、`.codex/config.toml`、`.codex/hooks.json` |
| 工具链指纹 | 路径 + sha256 | `.procedura/toolchain.local.json` |
| 测试参考图 | 1100×1100 | `testcases/painted_iso.jpg`（原图）、`testcases/painted_iso.png`（转 PNG，供 MCP 使用） |

上述 `.procedura/`、`.mcp.json`、`.claude/settings.local.json`、`.codex/*` 都已被仓库 `.gitignore` 忽略，属于机器本地文件。

## 2. 能否不污染全局？——可以，现状如下

| 担心点 | 处理 | 核验 |
| --- | --- | --- |
| MCP server 注册 | `mcp/setup.py` 只写**项目内** `.mcp.json` / `.codex/config.toml`；不用 `claude mcp add --scope user`，不改 `~/.claude.json`、`~/.codex/` | setup 前后 `~/.claude.json` 的 sha256 一致 |
| hooks | 写在项目 `.claude/settings.local.json` / `.codex/hooks.json`，只在本目录启动的会话生效；hook 只在存在 active run 时才限制工具 | — |
| Bun | 安装到 `.procedura/bun`；官方 `bun.sh/install` 会往 `~/.zshrc` 追加补全行，本轮已移除；一键脚本改为直接下载 release zip，不碰 rc 文件 | `grep -c bun ~/.zshrc` = 0；`~/.bun` 不存在 |
| OpenSCAD / Blender | 放在 `.procedura/prefix`，不进 `~/opt`、`/usr/local` 或 PATH | — |
| Python 包 | 只装进 conda 环境 `procedura`，不动 base / `mvs` | — |
| 不可避免的痕迹 | conda 包缓存与 `~/.conda/environments.txt` 登记；首次在此目录启动 Claude Code / Codex 时，客户端会记录项目 trust 与 MCP 批准（这是客户端行为，属于正常授权） | — |

**作用范围**：只有在 `/home/kkaiye/Procedura` 下启动的 `claude` / `codex` 才能看到 `procedura` MCP；在其他目录启动不受影响。
**卸载**：删除 `.procedura/`、`.mcp.json`、`.claude/settings.local.json`、`.claude/skills/procedura/`、`.codex/config.toml`、`.codex/hooks.json`，再执行 `conda env remove -n procedura`。

## 3. 一个关键坑：宿主 glibc 2.28 太旧

本机是 TencentOS 3.2，glibc 版本为 2.28。OpenSCAD 的 Manifold 快照 AppImage 需要 glibc ≥ 2.34，并依赖宿主机提供的 libGLX/libEGL/libX11。本机没有 FUSE，也没有 conda-forge 版的 OpenSCAD。

处理方式如下：
- 将 AppImage 解压到 `openscad.extracted/`。
- 在 conda 环境里安装 `sysroot_linux-64=2.39`，以及 `libglx`、`libegl`、`mesalib`、`xorg-libx11`、`harfbuzz` 等库。
- 包装脚本 `.procedura/prefix/openscad` 用 conda 中 glibc 2.39 的 `ld-linux-x86-64.so.2` 直接加载 OpenSCAD 引擎，库搜索顺序为 `sysroot → AppImage 自带 → conda lib`，并设置 `QT_QPA_PLATFORM=offscreen`。

结果：
- `openscad --backend Manifold -o x.stl` 编译正常。
- `openscad -o x.png` 仍然无法使用，因为无头环境拿不到 GL 上下文。Procedura 的预览图由 Blender 渲染，不依赖 OpenSCAD 出图，原生冒烟测试已证实 AO 预览可以正常生成。

**注意**：包装脚本写死了 conda 环境路径。如果环境路径不同，可设置 `PROCEDURA_CONDA_PREFIX`，或者重新运行一键脚本。

## 4. 下游：怎么跑用例

### 4.1 激活与自检

```bash
cd /home/kkaiye/Procedura
source scripts/activate-procedura.sh       # 只改当前 shell：PATH / OPENSCAD_PATH / PROCEDURA_BLENDER_PATH / BUN_INSTALL
python mcp/setup.py --check                # 校验 MCP 配置、工具链 hash，不写入
python mcp/workflow.py status
```

`activate-procedura.sh` 会尝试执行 `conda activate procedura`。如果当前 shell 的 `conda` 不是 miniforge（本机非交互 shell 默认用的是 `/opt/conda`），就直接使用 `/home/kkaiye/miniforge3/envs/procedura/bin/python`。MCP 配置里写的是这个 Python 的绝对路径，因此不受影响。

### 4.2 启动 agent 并发起建模

```bash
cd /home/kkaiye/Procedura
claude      # 或 codex；首次需确认项目 trust、procedura MCP server 与 hooks
```

在 Claude Code 中用 `/mcp` 确认 `procedura` 已连接，然后输入：

> 用 Procedura 重建 `/home/kkaiye/Procedura/testcases/painted_iso.png` 中的物体，运行完整 pipeline，最后给出预览、产物路径、已生成/计划部件数、refine 结论、paint 与仿真结果以及全部限制。

也可以使用 `/procedura`（Claude Code）或 `$procedura`（Codex）。agent 按照 `.agents/skills/procedura/SKILL.md` 执行以下流程：

```bash
python3 mcp/workflow.py new painted_iso --brief-file brief.txt --ref testcases/painted_iso.png
python3 mcp/workflow.py run      # Claude Code: Bash run_in_background=true
# 循环调用 procedura.next_request / procedura.submit_artifact，直到 worker 完成
python3 mcp/workflow.py finish
```

### 4.3 下游必须知道的约束

- **会话必须一直保持**：模型生成由当前 agent 会话提供，不需要 API key。大型物体可能要跑数小时，期间不能结束会话。官方测试的两个案例分别用了约 4.5 和 5 小时。
- **限制 hook**：在 active run 期间，项目 hook 会把工具限制为固定的 launcher 和 MCP 调用，Stop hook 会阻止中途结束。这一点对 MiniClaw2 节点尤其重要：执行建模的节点要么从头跑到结束，要么明确执行 abandon。
- **每个 checkout 只能有一个 active run**：并行用例需要各自独立 clone，并在每个 clone 里重新跑一键脚本。
- **run 期间冻结配置**：run 未结束时不要改代码、profile、二进制或 MCP 配置。所有这些都记录了 hash，改动后会导致无法 resume。
- **Isaac Sim 缺失**：默认 profile 包含 motion 和 Isaac 校验。由于缺少 Isaac Sim，收据里会记为不可用或附带限制，不能当作通过汇报。只有用户明确要求时，才可以加 `--no-motion` 之类的参数缩减阶段。
- 出现故障时，用 `python3 mcp/workflow.py status --log` 查看。基础设施类的偶发故障可以原样再执行一次 `run`；同一问题重复出现则如实上报。

### 4.4 产物

所有产物都在 `outputs/mcp/<run_name>/` 下：`final.scad`、`final.obj`、`final_materials.json`、`final_painted.*`、`preview_final/`、`preview_painted/`、`motion/`（USD/URDF）、`.cx/completion.json`（封存收据与限制）。

## 5. 复现 / 在另一台机器（如 TC2）安装

```bash
git clone <本仓库> Procedura && cd Procedura          # 或直接使用共享盘上的源码包，见第 7 节
CONDA_EXE=/path/to/miniforge3/bin/conda bash scripts/setup-conda-env.sh --env procedura --agent both
python mcp/tests/native_smoke.py --openscad "$PWD/.procedura/prefix/openscad" --blender "$PWD/.procedura/prefix/blender/blender"   # 可选，约几分钟
```

`scripts/setup-conda-env.sh` 依次完成：创建 conda 环境（只走 conda-forge）→ 安装项目内 Bun → OpenSCAD（解压 + glibc 包装）→ Blender → `mcp/setup.py` → 单测。脚本可以重复执行，已完成的步骤会跳过。它不修改 shell rc 文件，也不修改用户级 agent 配置。

注意：`mcp/setup.py` 会把仓库绝对路径写进 MCP 配置，所以**每台机器、每个 clone 都要在本机跑一遍**，不能直接拷贝 `.mcp.json`。

## 6. 本轮验证记录（TC1，2026-12-18）

| 检查 | 结果 |
| --- | --- |
| `python -m unittest discover -s mcp/tests -p 'test_*.py'` | 44 tests OK |
| `bun test mcp/tests` | 7 pass / 0 fail |
| `bun run typecheck` | 通过 |
| `python mcp/setup.py --agent both …` 及 `--check` | 通过；engine 134 个文件与锁一致；`isaac_available: false` |
| `mcp/tests/native_smoke.py`（真实 OpenSCAD + Blender，隔离临时 checkout，无模型） | exit 0；`verified: true`；50 个产物；0 条限制；AO 预览正常 |
| `scripts/setup-conda-env.sh` 重跑（幂等） | exit 0 |
| 真实建模用例 `painted_iso` | **未运行**（留给下游） |

## 7. 双机共享（experiment-sharing）

- 共享项目目录：`/apdcephfs_cq12/share_360969/kkaiye/shared/projects/procedura/`，约定文件为 `CONVENTIONS.md`。
- TC1 交付物位于 `TC1/files/env/`：源码包（`git archive` 加本轮新增文件，不含 `.procedura/` 二进制和 `node_modules`）、`conda-explicit.txt`（环境锁定清单）、`toolchain.local.json`（TC1 工具链指纹，仅供对照）以及 `SHA256SUMS`。
- TC2 接入流程：先读 `CONVENTIONS.md`，再执行 `ss whoami` → `ss feed`；按第 5 节在本机安装，最后发 `start` 帖。
