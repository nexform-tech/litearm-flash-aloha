[English](index.md) | 简体中文

从此处查找 LiteArm Flash ALOHA 各环节所需的环境、命令和接口，覆盖仿真采集到策略推理。

| 任务 | 指南 |
| --- | --- |
| 部署 Bus Table 权重，自动保存录像和运行目录并打开看板 | [开始 Bus Table 部署](deployment-trace-viewer.zh-CN.md#3-录制-bus-table-回合并实时观看) |
| 安装和验证 Python 依赖 | [环境配置](setup.zh-CN.md) |
| 预览或导出应用遮罩的 LeRobot v3 数据集 | [遮罩](masking.zh-CN.md) |
| 生成或检查仿真数据 | [仿真](simulation.zh-CN.md) |
| 录制实机示教、验收真机控制及部署 | [真机指南](real-robot.zh-CN.md) |
| 调整 BUS TABLE 抓取顺序、篮内落点或运动曲线 | [BUS TABLE 控制](bus-table-control.zh-CN.md) |
| 查询 BUS TABLE 回合特征并规划方向覆盖 | [Bus Table 数据集管理](bus-table-dataset-management.zh-CN.md) |
| 查看或回放部署延迟和动作块 | [部署追踪观看指南](deployment-trace-viewer.zh-CN.md) |
| 接入新的策略或执行器 | [部署追踪扩展开发指南](deployment-trace-development.zh-CN.md) |
| 本地训练策略并在 MuJoCo 验证 ACT | [ACT 工作流](act-workflow.zh-CN.md) |
| 用 SmolVLA 2 x 2 消融比较操作者遮罩 | [遮罩消融报告](mask-ablation.zh-CN.md) |
| 查询工作流模块、数据字段与单位、推理进程边界 | [架构](architecture.zh-CN.md) |
| 复跑两个回合的 MuJoCo 和 ACT 冒烟，或查阅归档结果 | [验证](validation.zh-CN.md) |
| 确认外部来源与许可 | [来源](provenance.zh-CN.md) |
| 查阅 BUS TABLE 规划器失败模式与已丢弃的改进尝试 | [BUS TABLE 规划器失败经验](bus-table-planner-lessons.zh-CN.md) |

## 核验各环节产物

| 环节 | 进入下一步前检查 |
| --- | --- |
| 仿真与数采 | 在 `collection.json` 和 `attempts.jsonl` 查通过和拒绝情况。在数据校验报告中确认导出回合、训练与留出划分及视频时间戳。 [仿真](simulation.zh-CN.md) |
| 遮罩 | 在预览中对照原始和变换后的 RGB。用 `meta/occlusion_workflow.json` 核对派生数据的来源、策略及配置。 [遮罩](masking.zh-CN.md) |
| 训练 | 从 `artifacts.json` 查 checkpoint 路径，从 `train_config.json` 查实际数据和配方。评测时携带完整的 `pretrained_model/` 目录。 [ACT 工作流](act-workflow.zh-CN.md) · [SmolVLA 配方](mask-ablation.zh-CN.md) |
| 评测与部署 | 在 `result.json` 核对停止原因、成功标志和实际执行步数。Bus Table 用 MP4 回看画面，用 `timeline/` 中的指令消费时间戳核对时序。 [部署与回放](deployment-trace-viewer.zh-CN.md) |
