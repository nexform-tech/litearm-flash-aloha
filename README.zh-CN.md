[English](README.md) | 简体中文

LiteArm Flash ALOHA 为机器人开发者提供单臂拖拽示教和策略推理共用的 RGB
遮罩变换。它可预览或导出本地 LeRobot v3 数据集，也可使用 LiteArm 和 LiteGrip
模型采集仿真数据。

## 快速开始

在仓库根目录创建独立的 Python 3.10 环境，然后对一张合成 RGB 图像应用固定区域遮罩。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python - <<'PY'
import numpy as np
from occlusion_masking import FlashAlohaMasker

camera = 'observation.images.front'
masker = FlashAlohaMasker('overhead_left_edge', 'configs/flash_region_example.yaml')
rgb = np.full((48, 64, 3), 255, dtype=np.uint8)
masked, _ = masker.mask({camera: rgb}, np.empty(0))
print(int(np.count_nonzero(masked[camera][:, :, 0] == 0)))
PY
```

命令输出被置黑的像素数。读取或导出视频数据集时使用 `lerobot` 扩展依赖。 [环境配置](docs/setup.zh-CN.md)

## 使用入口

- 检查、预览和导出已有数据集。 [遮罩指南](docs/masking.zh-CN.md)
- 使用 MuJoCo 或 Isaac Sim 生成小红方块抓放数据。 [仿真指南](docs/simulation.zh-CN.md)
- 本地训练 LeRobot 策略并在 MuJoCo 验证 ACT 权重。 [ACT 工作流](docs/act-workflow.zh-CN.md)
- 查看 RGB 与控制数据合同。 [架构](docs/architecture.zh-CN.md)
- 查阅回归命令与归档结果。 [验证](docs/validation.zh-CN.md)
- 查阅项目来源与上游许可。 [来源](docs/provenance.zh-CN.md)
