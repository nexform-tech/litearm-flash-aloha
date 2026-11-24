[English](setup.md) | 简体中文

按本指南可在独立环境中运行 CPU 遮罩与 LeRobot 流程。参考主机使用 Ubuntu 22.04.5 LTS
和 Python 3.10。

## 1. 创建项目环境

在仓库根目录检查 Python 3.10 是否可用，再安装项目和 CPU 测试依赖。

```bash
python3.10 --version
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,lerobot]'
python -c 'from importlib.metadata import version; print(version("lerobot"))'
```

最后一条命令输出 `0.4.4`。安装纯 CPU 版 PyTorch 时，先在该环境中安装对应的
CPU wheel，再安装项目扩展依赖。CI 使用 Torch 2.10.0 和 TorchVision 0.25.0。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.10.0 torchvision==0.25.0
```

## 2. 选择仿真或分析依赖

| 流程 | 依赖或运行时 |
| --- | --- |
| 对内存中的 RGB 应用固定区域遮罩 | `python -m pip install -e .` |
| LeRobot v3 视频和数据集验证 | `python -m pip install -e '.[lerobot]'` |
| MuJoCo FK 与无界面采集 | `python -m pip install -e '.[sim,lerobot]'` |
| 配对渲染指标和图表 | `python -m pip install -e '.[sim,analysis]'` |
| 合成策略诊断 | `python -m pip install -e '.[bench]'` |
| Isaac Sim 采集和配对渲染 | Isaac Sim 6.1 启动脚本和 NVIDIA RTX 设备 |

如果 CPU 主机上的 TorchCodec 无法加载兼容的 FFmpeg 库，Flash 预览和导出可指定
`--video-backend pyav`。仿真数据集校验使用 TorchCodec 做原生随机回读，使用 PyAV
解码全部视频帧。Isaac Sim 录制还需要支持 FFV1 的 `ffmpeg` 可执行文件。主机工具使用
Python 3.10 环境，采集使用 Isaac 自带的 Python。 [仿真输入](simulation.zh-CN.md)

## 3. 运行回归测试

在仓库根目录使用已激活的环境。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  python -m pytest -q -p no:cacheprovider
python scripts/prepare_lerobot.py --help
```

安装 `lerobot` 扩展后，测试会写入并回读一个临时的原生 Dataset v3.0。将数据和生成物
放在 `data/` 或仓库外的运行目录中。 [测试覆盖](validation.zh-CN.md)
