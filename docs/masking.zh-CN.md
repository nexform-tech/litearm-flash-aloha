[English](masking.md) | 简体中文

使用 Flash ALOHA 在示教帧和策略输入中遮挡可重复确定的图像区域。先查看预览，确认
遮罩仍保留目标、夹爪和接触区。

## 1. 检查本地数据集

在仓库根目录激活已安装 `lerobot` 扩展的 Python 环境。将 `SOURCE` 指向原生 LeRobot
Dataset v3.0 目录。示例使用 `data/` 下的外部输入目录，目录包含 `meta/info.json`、
`meta/episodes/`、`data/` 和 `videos/`。

```bash
SOURCE="$PWD/data/lerobot_v3"
python scripts/prepare_lerobot.py inspect --root "$SOURCE"
```

检查 RGB 视频特征的名称和尺寸、帧率及 `observation.state`。示例使用
`observation.images.front`。如果相机命名不同，在自己的区域遮罩 YAML 中调整相机键。

## 2. 预览并导出

```bash
python scripts/prepare_lerobot.py flash --root "$SOURCE" --video-backend pyav \
  --config configs/flash_region_example.yaml --strategy overhead_left_edge \
  --preview-episode 0 --output data/flash_preview
python scripts/prepare_lerobot.py flash --root "$SOURCE" --video-backend pyav \
  --config configs/flash_region_example.yaml --strategy overhead_left_edge \
  --output data/flash_export
```

预览将受影响相机的原始 RGB 与遮罩后的 RGB 并排存放。使用全新输出路径。导出保留源
数据集，并向新 Dataset v3.0 写入训练视频和审计记录。验证变换时，以视频编码前的
像素为准。重新编码可能改变解码后的像素值。`meta/occlusion_workflow.json` 记录
帧数、遮罩合同以及编码前实际被修改的 RGB 帧数。

## 3. 使用标定相机做 FK 投影

安装 `sim` 扩展。在遮罩 YAML 中填写设备的标定宽高、RGB 键、内参、`T_cam_base`
和 `T_ee_camera`、MJCF 及连杆名。路径默认相对 YAML，也可使用绝对路径。使用可信
来源的标定文件，因为旧的 NumPy 标定格式可能包含 pickle 字典。

随仓库提供的 `configs/flash_aloha_litearm/` 下的 `masking.yaml` 和 `masking.tuned.yaml`
对应 480×360 的仿真相机 `flash_overhead` 与 `flash_wrist`。迁移到其他装置时，调整或
替换标定。使用 `end_effector_tuned` 时，依据数据集传入 `--joint-unit rad` 或
`--joint-unit deg`，并先检查预览。

推理时，在缩放和归一化前将 `FlashTransform` 应用于相同格式的 RGB 和对齐状态。
将其合同与训练导出记录对比，发现差异时先复核再使用模型输入。使用留出的机位和操作
员站位检查遮罩质量。 [架构](architecture.zh-CN.md)
