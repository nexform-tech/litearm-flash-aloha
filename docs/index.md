English | [简体中文](index.zh-CN.md)

Start here to find the environment, commands, and interfaces for a LiteArm
Flash ALOHA workflow, from simulation collection to policy inference.

| Task | Guide |
| --- | --- |
| Deploy a Bus Table checkpoint with automatic video, recording directory, and viewer address | [Start a Bus Table deployment](deployment-trace-viewer.md#3-record-a-bus-table-episode-and-watch-it-live) |
| Install and verify Python dependencies | [Setup](setup.md) |
| Preview or export a masked LeRobot v3 dataset | [Masking](masking.md) |
| Generate or inspect simulated data | [Simulation](simulation.md) |
| Record from a demonstration source or qualify a physical deployment | [Real-robot guide](real-robot.md) |
| Tune BUS TABLE grasp order, basket placement, or motion curves | [BUS TABLE control](bus-table-control.md) |
| Inspect BUS TABLE episode features and plan orientation coverage | [Bus Table dataset management](bus-table-dataset-management.md) |
| Inspect or replay deployment latency and action chunks | [Deployment trace viewer](deployment-trace-viewer.md) |
| Instrument a new policy or executor | [Extend deployment tracing](deployment-trace-development.md) |
| Train a local policy and run ACT in MuJoCo | [ACT workflow](act-workflow.md) |
| Compare operator masking with a SmolVLA 2 x 2 ablation | [Mask ablation report](mask-ablation.md) |
| Find the workflow modules, the data fields and units, and the inference process boundaries | [Architecture](architecture.md) |
| Repeat the two-episode MuJoCo and ACT smoke checks or review archived results | [Validation](validation.md) |
| Identify external sources and licenses | [Provenance](provenance.md) |
| Review bus-table planner failure modes and discarded improvement attempts | [Bus-table planner lessons](bus-table-planner-lessons.md) |

## Check the output of each stage

| Stage | Check before the next step |
| --- | --- |
| Simulation and collection | Inspect the accepted and rejected episodes in `collection.json` and `attempts.jsonl`. Check the exported episodes, splits, and video timing in the dataset validation report. [Simulation](simulation.md) |
| Masking | Compare the original and transformed RGB in the preview. Use `meta/occlusion_workflow.json` to identify the source, strategy, and configuration of a derived dataset. [Masking](masking.md) |
| Training | Read `artifacts.json` for the checkpoint path and `train_config.json` for the resolved data and recipe. Bring the full `pretrained_model/` directory to evaluation. [ACT workflow](act-workflow.md) · [SmolVLA recipe](mask-ablation.md) |
| Evaluation and deployment | Read `result.json` for the stop reason, success flag, and actual executed steps. For Bus Table, use the MP4 for visual review and the consumed-command timestamps in `timeline/` for timing. [Deployment and replay](deployment-trace-viewer.md) |
