[English](provenance.md) | 简体中文

这些记录说明遮罩方法、从本地项目摘取的内容，以及复现仿真试验所需的依赖。

## 遮罩方法

`src/occlusion_masking/flash_aloha.py` 和 `configs/flash_aloha_litearm/` 将
Flash ALOHA 的策略格式与投影约定改编到单臂 LiteArm。上游快照是
`aec35bb7d29bf16fe360fd5abe71f976356b5a24`。上游 MIT 声明适用于上游
材料。 [项目与论文](https://johnyao93.github.io/flash-aloha/) · [上游源码](https://github.com/JohnYao93/flash-aloha/tree/aec35bb7d29bf16fe360fd5abe71f976356b5a24) · [MIT 声明](../licenses/flash-aloha-MIT.txt)

## 获取官方源码

`upstream/flash-aloha/` 子模块固定到本仓库已用作遮罩参考的官方提交。在仓库根目录
获取对应版本并检查提交号。

```bash
git submodule update --init -- upstream/flash-aloha
git -C upstream/flash-aloha rev-parse --short HEAD
```

命令输出 `aec35bb`。在该目录查看官方 README。运行上游工具时使用独立的 Python
环境。上游随附组件遵循各自的许可条款。 [官方 README](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/README.md)

## 工作流对照

| 方面 | 官方 Flash ALOHA | LiteArm 工作流 |
| --- | --- | --- |
| 机器人与采集 | 用 ARX L5 或 Trossen_L5 拖拽采集，提供单臂与双臂配置 | 用 MuJoCo 和 Isaac Sim 仿真 LiteArm 与 LiteGrip。遮罩命令处理本地 LeRobot v3 录制 |
| 回合格式 | `control.zarr` 中的控制记录精确引用各相机独立录制的 MP4 帧 | 原生 LeRobot v3 使用 Parquet、相机视频及命名状态与动作。独立的遮罩导出采用 H.264 |
| 遮罩几何 | URDF 与 PyKDL 求连杆位姿。YAML 定义投影多边形和固定区域 | MuJoCo 与 MJCF 求七个命名关节对应的位姿。录制的状态与动作保留 `gripper.pos`。`full_pose=True` 可让投影多边形随连杆旋转 |
| 图像处理顺序 | 缩放到策略输入尺寸，再遮罩、转换通道和数值范围 | 按保存的相机尺寸遮罩 RGB，再交给策略缩放和归一化 |
| 策略与执行 | 提供 ACT 和 Flow 配置、本地推理的遮罩合同检查，以及动作块混合 | `FlashTransform` 为导出和推理提供共用预处理。策略对照使用合成平面场景，仿真采集使用脚本轨迹 |

两套流程都用与图像对齐的关节状态计算遮罩。默认投影让多边形随连杆平移，坐标轴
与基座对齐。腕部相机变换用末端位姿计算。跨流程迁移数据集或 checkpoint 时，需要
对齐回合格式、相机几何、命名状态与动作
及预处理顺序。 [官方录制格式](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/episode_storage.md) · [官方预处理](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/image_preprocessing.md#masking) · [LiteArm 遮罩](masking.zh-CN.md)

## 本地摘取

LiteArm 流程来自 `occlusion-masking` 工作目录。本仓库包含其代码、Flash 仿真标定
和精简验证记录。中文实验原报告在 `docs/evidence/zh-CN/`，正式仿真数据集位于本机
数据归档。原始录制和仿真资产可从原工作目录或上游工作目录获取。团队通过私有仓库的
GitHub Issue 提供支持。 [归档位置](validation.zh-CN.md#归档复现记录)

## 外部输入

| 输入 | 用途 |
| --- | --- |
| `litearm-vla-sim` 工作目录或快照 | 场景构建、IK、抓放 USD、投影 MJCF 和轨迹归档 |
| `mujoco_sim_system` 工作目录 | LiteArm 机械臂 MJCF 与网格。参考提交 `0f13d71` |
| `litegrip-mujoco` 工作目录 | LiteGrip MJCF、网格及夹爪开度常量 |
| `lerobot_robot_litearm` 工作目录 | 相机与命名特征合同。参考提交 `279ce6b` |
| `lerobot==0.4.4` 与 MuJoCo 3.15.0 | 原生数据集写入器与主机仿真器 |

从有权提供资产的来源获取文件，并遵守随附条款。运行采集器时传入这些路径。随仓库
提供的标定由配对仿真渲染计算得到。 [仿真环境](simulation.zh-CN.md)
