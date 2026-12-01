[English](setup.md) | 简体中文

按本指南可在独立环境中运行 CPU 遮罩与 LeRobot 流程。参考主机使用 Ubuntu 22.04.5 LTS
和 Python 3.10。
实机设备和示教录制的依赖见[真机环境配置](real-robot.zh-CN.md#1-准备环境)。

## 1. 创建项目环境

在仓库根目录检查 Python 3.10 是否可用，并激活独立环境。

```bash
python3.10 --version
python3.10 -m venv .venv
source .venv/bin/activate
python -c 'import sys; print(sys.executable)'
```

解释器路径应在 `.venv/bin/` 下。如果已有版本匹配的项目环境，激活它并使用其
`python -m pip`。使用纯 CPU 版 PyTorch 时，先安装对应的 wheel，再安装项目扩展依赖。
CI 使用 Torch 2.10.0 和 TorchVision 0.25.0。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.10.0 torchvision==0.25.0
```

在已激活的环境中安装项目和测试依赖。版本检查会输出 `0.4.4`。

```bash
python -m pip install -e '.[test,lerobot]'
python -c 'from importlib.metadata import version; print(version("lerobot"))'
```

## 2. 按使用场景选择依赖

| 流程 | 依赖或运行时 |
| --- | --- |
| 对内存中的 RGB 应用固定区域遮罩 | `python -m pip install -e .` |
| 对内存中的 RGB 执行经标定的 FK 投影 | `python -m pip install -e '.[sim]'`，并准备匹配的 MJCF 和相机标定 |
| LeRobot v3 视频和数据集验证 | `python -m pip install -e '.[lerobot]'` |
| MuJoCo 无界面采集和评测 | `python -m pip install -e '.[sim,lerobot]'`、机器人资产及 EGL 渲染环境 |
| 本地 ACT 或 SmolVLA 训练 | `python -m pip install -e '.[lerobot]'`，并准备配方需要的计算设备和模型缓存 |
| 配对渲染指标和图表 | `python -m pip install -e '.[sim,analysis]'` |
| 合成策略诊断 | `python -m pip install -e '.[bench]'` |
| Isaac Sim 采集和配对渲染 | Isaac Sim 6.1 启动脚本和 NVIDIA RTX 设备 |

如果 CPU 主机上的 TorchCodec 无法加载兼容的 FFmpeg 库，Flash 预览和导出可指定
`--video-backend pyav`。仿真数据集校验使用 TorchCodec 做原生随机回读，使用 PyAV
解码全部视频帧。Isaac Sim 录制还需要支持 FFV1 的 `ffmpeg` 可执行文件。主机工具使用
Python 3.10 环境，采集使用 Isaac 自带的 Python。 [仿真输入](simulation.zh-CN.md)

MuJoCo 闭环视频编码需要支持 `libx264` 的 FFmpeg。Isaac 启动器在已激活的主机环境中
启动策略服务，并使用 Isaac 的 Python 评测场景。准备一个空闲的环回端口。启动器默认
使用 `127.0.0.1:8775`，可通过 `--port` 更换。[策略执行](architecture.zh-CN.md#策略执行)

### 检查 Bus Table 部署依赖

在已激活的环境中安装 MuJoCo 和 LeRobot 扩展，并从仓库根目录运行下面的检查。
Python 命令打印软件包版本和 CUDA 可用状态。FFmpeg 帮助应显示 `libx264` 编码器。
用 `ffprobe` 核验录制的视频帧数。

```bash
python -m pip install -e '.[sim,lerobot]'
python -c 'from importlib.metadata import version; import torch; print(version("mujoco"), version("lerobot"), torch.cuda.is_available())'
ffmpeg -hide_banner -h encoder=libx264
ffprobe -version
python scripts/deploy_bus_table.py --help
```

使用 CUDA 时，在此环境中选择对应的 PyTorch 构建，确认 Python 命令输出 `True`。
离线回放前准备好场景资产和 checkpoint 所需的模型缓存。
[部署输入与命令](deployment-trace-viewer.zh-CN.md#3-录制-bus-table-回合并实时观看)

## 3. 运行回归测试

在仓库根目录使用已激活的环境。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  python -m pytest -q -p no:cacheprovider
python scripts/prepare_lerobot.py --help
node --test tests/test_deployment_timeline.mjs
```

安装 `lerobot` 扩展后，Python 测试会写入并回读一个临时的原生 Dataset v3.0。
Node.js 命令检查看板的时间轴投影。将数据和生成物放在 `data/` 或仓库外的运行目录中。
[测试覆盖](validation.zh-CN.md)
