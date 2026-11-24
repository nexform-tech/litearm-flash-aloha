[English](architecture.md) | 简体中文

Flash ALOHA 流程将时间对齐的相机图像与机械臂状态转换为带遮罩的 RGB，用于离线训练
数据导出与在线策略预处理。

| 层次 | 职责 |
| --- | --- |
| `occlusion_masking.flash_aloha` | 校验 YAML、投影 FK 连杆角点、填充多边形并生成遮罩合同 |
| `occlusion_masking.lerobot_workflow` | 绑定命名状态和相机特征、预览 RGB 对照并写入原生 LeRobot v3 |
| `isaac/` 和 `flash_aloha_eval.py` | 配对渲染场景、生成标定、测量人体覆盖与保留的任务像素 |
| `collect_flash_aloha_sim.py` 和 `collect_flash_aloha.py` | 规划及执行仿真抓放轨迹并采集证据 |
| `experiments.py` 和 `run_flash_aloha_policy.py` | 在合成平面诊断中比较四种遮罩条件 |

遮罩输入是同一观测的 H×W×3 `uint8` RGB 和关节状态。`region` 使用归一化图像坐标。
`project` 使用以米为单位的三维角点、连杆 FK 以及标定后的相机内外参。按 `joint1.pos`
至 `joint7.pos` 字段名读取投影输入。声明单位为度时转换为弧度。数据集保留七个关节及
`gripper.pos`。

在推理端，将同一个 `FlashTransform` 和输入相机键接到策略自带的缩放和归一化之前。
保留导出审计中的 `flash_contract`，并与 `transform.contract()` 比较。合同包含所选策略、
标定文件摘要、输入尺寸、关节单位以及命名状态顺序。合同不一致时，先复核再使用模型
输入。 [遮罩指南](masking.zh-CN.md)
