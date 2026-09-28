# Pi_05 官方 checkpoint 的 ManiMux 异步仿真评测

**日期：** 2026-09-28

**边界：** 模型代码和 WebSocket 服务来自 `manimux/XPolicyLab`；
`RoboDojo/XPolicyLab/policy/Pi_05/checkpoints` 只读提供官方
`RoboDojo-sim-arx_x5-joint-0/59999` 权重和 `arx_x5_sim` norm_stats。
RoboDojo 第三方源码未修改。模型环境的 `XPolicyLab.__file__` 指向 ManiMux，
JAX 0.5.3 在 RTX 5090 上执行 CUDA 运算；HELLO 报告的模型路径和实验期望一致。

| 任务 | 延迟条件 | seed | 成功率 | score | 实际动作 | 命令提交/应用 | 推理与旧动作重叠次数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `insert_key` | zero-delay | 0 | 0.0 | 0.0 | 300 | 300/300 | 59 |
| `insert_key` | fixed-delay | 0 | 0.0 | 0.0 | 300 | 379/300 | 63 |
| `match_and_pick_from_conveyor` | zero-delay | 0 | 0.0 | 0.0 | 700 | 700/700 | 155 |
| `match_and_pick_from_conveyor` | fixed-delay | 0 | 1.0 | 0.0 | 351 | 351/351 | 85 |

四组 episode 均自然终止，命令过期数均为 0；`verify_async_overlap.py` 均通过，
`replay_async_run.py` 均报告 packet/选帧一致。重叠计数表示审计中有旧计划命令
位于新推理提交和响应之间，随后出现新计划命令；不等于任务成功率。
输送带 fixed-delay 的任务回调报告 `success=true`、`reward=1.0`，但
`score=0.0`；此处按原始字段如实记录，不把 score 改写成成功率。

原始 `_result.json`、`_audit.json`、`_async_metrics.json` 和 packet 索引位于本机
`async_eval_result/pi05_simtime_overlap/`（插钥匙 zero-delay）和
`async_eval_result/pi05_validated/`（其余三组）。这些是未提交的运行产物。
目前只有一个 seed，且未导入匹配的官方同步基线，无法得出总体成功率或异步惩罚。
