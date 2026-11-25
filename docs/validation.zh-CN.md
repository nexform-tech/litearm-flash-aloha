[English](validation.md) | 简体中文

这些检查覆盖确定性遮罩、原生 LeRobot v3 写入与回读，以及仿真物理和渲染。安装
`test` 和 `lerobot` 扩展后，从仓库根目录运行 CPU 测试。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  OMP_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider
```

## 仓库拆分验证

- 在 Ubuntu 22.04、Python 3.10 和 LeRobot 0.4.4 上通过 40 项 CPU 测试。原生
  回读跨两个回合检查源文件哈希，以及导出的时间戳、帧索引、任务、状态和动作值。
  同时检查夹爪字段及编码前的 RGB 审计。
- 无界面 MuJoCo 试采通过两个回合，每个空间分组各一个。每路相机成功解码 612 帧，
  报告的视频 PTS 误差为零。校验器将状态和动作逐行与保存的轨迹比较。 [MuJoCo 试采校验](evidence/mujoco_pilot_validation.json)
- Isaac Sim PhysX 试采记录了 10 次尝试，并恢复出两个通过验收的回合。第二个回合
  使用了新的一组抓取高度偏移。两路相机各解码 426 帧，报告的 PTS 误差为零。 [Isaac 试采校验](evidence/isaac_pilot_validation.json)
- Isaac Sim 配对渲染试采用 `cal_rear` 的一个已录制状态和四个视角，每个视角各一帧
  有人和无人画面。投影一致性检查通过，分辨率对齐后的 IoU 为 0.99733。 [配对试采一致性](evidence/paired_pilot_parity.json)

## 归档复现记录

| 证据 | 记录结果 |
| --- | --- |
| [投影一致性](evidence/archived_mask_parity.json) | 三个归档仿真状态。有人和无人输入使用相同遮罩，不同分辨率对齐后的 IoU 最低为 0.99435 |
| [Isaac v3 回读](evidence/isaac_archive_validation.json) | 24 个 PhysX 回合，18 个训练、6 个按位置留出，每路相机 5,112 帧 |
| [MuJoCo v3 回读](evidence/mujoco_archive_validation.json) | 240 个 MuJoCo 回合，192 个训练、48 个按位置留出，每路相机 73,440 帧 |
| [合成诊断](evidence/synthetic_policy.png) | 平面策略比较原图、手臂带遮罩、完整遮罩和背景参考四组条件 |

本机当前的仿真数据和共用证据位于
`data/datasets/bulk_smoothed_20261125/`。两套原生数据集根目录是
`isaac_v3/lerobot_v3/` 和 `mujoco/lerobot_v3/`。
从该数据集目录运行 `sha256sum --check evidence/lerobot_datasets.sha256` 可校验两套数据。
2026-11-23 的早期批次已清理，仅保留证据和少量元数据于
`data/archive/bulk_original_20261123/`。

三份中文原报告中的证据链接指向本机归档和原工作目录。
[方法指南](evidence/zh-CN/FLASH_ALOHA_GUIDE.md) ·
[遮罩复现报告](evidence/zh-CN/FLASH_ALOHA_REPRO_REPORT.md) ·
[仿真采集报告](evidence/zh-CN/FLASH_ALOHA_SIM_COLLECTION.md)

Isaac 全量校验会读取 `occlusion-masking` 中的原始轨迹。早期预处理证据在该工作目录的
`isaac/outputs/flash_aloha_repro_20261119/`。指标对应记录中的仿真或合成场景。
物理装置需要使用自己的标定并验证可见性。

## 重跑合成诊断

安装 `bench` 扩展后，从仓库根目录启动一次简短的 CPU 试跑。四组条件分别写入权重，
并输出指标 JSON。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python scripts/run_flash_aloha_policy.py \
  --train 64 --val 4 --test 4 --epochs 1 --out data/flash_diagnostic_smoke
```
