# VF 几何复核（实验接口）

在仓库根目录、已安装 NumPy、SciPy、trimesh 4/5、Pillow 的 Python 环境运行。精确理想场还需要 Open3D；V739_X 使用本机 MultiViewStudio 的 mvs 环境和 CUDA。既有 Direct Refine 诊断接口不变。

## 一个进程、一个原稿

由评测端启动 `python -m vf.worker --root 目录 --draft base.stl --up Z --provider oracle_mesh --target 目标.glb`；V739_X 改用 `--provider v739_x --target 短编号`。首行 stdout 返回匿名 `frame`。由控制端保留进程和 stderr，只向调用者传递标准输出的逐行 JSON。把下例的 F 换成该句柄，关闭 stdin 即退出。进程本身不提供系统级数据隔离。

```jsonl
{"op":"inspect","frame":"F","markers":true,"sections":[{"axis":"Z","through":[4,5,0]}]}
{"op":"compare","frame":"F","candidates":{"open":"single.stl","door":"joint.stl"},"focus":[[-40,-40,-1],[40,40,4]],"protected":[[-30,-30,55],[30,30,70]]}
```

- 仅传工作目录内的 GLB/STL 相对路径。GLB 读取节点变换，选 Z 向上时将 (x,y,z) 转成 (x,−z,y)；STL 直接使用程序坐标。所有候选需沿用原稿导出坐标与尺度。每组累计至多 8 条轴向截线和 8 个候选。换整体骨架应重开组。
- `inspect` 返回最多三个原稿区域。蓝绿色 gap 为未覆盖线索在原稿附近的投影，橙色 excess 为原稿远离场的区域；序号对应 regions 顺序。可选 marker_map 是 PNG 数据 URI。截线 field_ranges 为可信姿态间的近表面坐标范围，层数不一致、偏差超过跨度 2% 或无支持时为 null。距离无符号，近层可能合并。
- `compare` 返回每个姿态的正向截断距离（含越界罚项）、反向覆盖距离、等权均值及相对原稿的差值。local_forward 为固定框内的正向均值；protected_drift_pct 为原稿保护框样本到候选样本的最近距离均值占原稿最大跨度的百分比，受重采样影响。局部少于 32 点时为 null。姿态冲突、配准不可靠或改动未在所有姿态胜过原稿 2% 时弃权。只提供建议。

## 四件固定候选复现

激活 mvs 环境（包括 ffmpeg），在仓库根目录依次运行：

```sh
python -m bench.vf_candidates
python -m bench.vf_fixed --provider oracle_mesh
python -m bench.vf_fixed --provider v739_x
python -m bench.vf_grade
python -m pytest -q vf/tests
```

需要本地归档 `bench/outputs/codex-custom-astra-high-curve739-cad8` 和 `bench/data/curve739_cad8`。各命令可用 `--work` 指定同一实验目录，默认 `bench/outputs/vf-fixed-four`。候选仅由独立构建脚本编译；评分从 STL 和目标 GLB 重新采样，不参与选择。两种场都依赖目标几何，仅用于离线实验。
