[English](provenance.md) | 简体中文

这些记录说明遮罩方法、从本地项目摘取的内容，以及复现仿真试验所需的依赖。

## 遮罩方法

`src/occlusion_masking/flash_aloha.py` 和 `configs/flash_aloha_litearm/` 将
Flash ALOHA 的策略格式与投影约定改编到单臂 LiteArm。上游快照是
`aec35bb7d29bf16fe360fd5abe71f976356b5a24`。上游 MIT 声明适用于上游
材料。 [项目与论文](https://johnyao93.github.io/flash-aloha/) · [上游源码](https://github.com/JohnYao93/flash-aloha/tree/aec35bb7d29bf16fe360fd5abe71f976356b5a24) · [MIT 声明](../licenses/flash-aloha-MIT.txt)

## 本地摘取

LiteArm 流程来自 `occlusion-masking` 工作目录。本仓库包含其代码、Flash 仿真标定
和精简验证记录。原始录制、完整实验输出及仿真资产保存在原归档或上游工作目录中。
团队通过私有仓库的 GitHub Issue 提供支持。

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
