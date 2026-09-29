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

## 录像接入验证（2026-09-29）

新的 `match_and_pick_from_conveyor` fixed-delay seed 0 评测通过 AsyncSim 服务
复用 RoboDojo `VideoStreamWriter`，从同一次渲染快照录制 `cam_head`、
`cam_left_wrist`、`cam_right_wrist`。产物保留在本机
`async_eval_result/pi05_video_fixed_delay/match_and_pick_from_conveyor--Pi_05--async_fixed_delay--seed-0--1bf5650dc5/`，
分别为 `episode_0000000_cam_{head,left_wrist,right_wrist}_fail.mp4`。
三个文件经 `ffprobe` 检查均为 H.264、640x480、25 FPS、711 帧，OpenCV
可解码首末帧且画面有变化。`verify_async_overlap.py` 和
`replay_async_run.py` 均通过。

本次 episode 自然结束但失败（700 动作，`success_rate=0.0`）；它与上表同 seed
成功运行的结果不同。两次的仿真/墙钟比率分别为约 0.220 和 0.214，单次对比
不足以判断录制是否影响任务成功率，不能把本次视频标为成功案例。录像文件不提交仓库。

## 零观测延迟与动作前端裁剪复评（2026-09-29）

`match_and_pick_from_conveyor` seed 0 使用 Pi_05 专用 fixed-delay profile：所有
观测流的模拟传输延迟为 0，保留 20 ms 命令应用延迟；ManiMux 默认异步策略改为
`skip_elapsed_steps`，其余仍为 `single_inflight`、`direct`、`blend_policy_steps: 0`。
独立运行结果保留在
`async_eval_result/pi05_zero_obs_trimmed_fixed_delay/match_and_pick_from_conveyor--Pi_05--async_fixed_delay--seed-0--93eb273b9f/`。

本次 episode 自然结束但失败：700 个实际动作、`success_rate=0.0`、
`score=0.0`，仿真时长约 28.132 秒。192 次推理响应中，191 个计划被接受且
均裁剪了前端动作（平均约 9.4 步、最大 10 步）；最初的一个计划因
`no_future_horizon` 被拒绝。700 条 canonical 命令全部应用，无过期；
相邻提交命令的仿真时间间隔中位数仍约为 36 ms，远大于动作轨迹的 4 ms
步长，不能把前端裁剪等同于控制频率问题已解决。

`verify_async_overlap.py` 和 `replay_async_run.py` 均通过。三路录像分别为
`episode_0000000_cam_{head,left_wrist,right_wrist}_fail.mp4`，`ffprobe`
核验均为 H.264、640x480、25 FPS、704 帧；头部录像首、中、末帧可解码且
非空。单 seed 复评不能证明动作裁剪或观测延迟变化对任务成功率的因果影响。

## 模型动作和目标控制均为 25 Hz 的复评（2026-09-29）

将两份 RoboDojo Pi_05 ManiMux 异步实验配置的 `policy.action_dt_s` 改为
`0.04` 秒、`robot.control_hz` 改为 `25` Hz；RoboDojo/Isaac 的物理步长仍为
`0.004` 秒，第三方源码未修改。本次只重新运行
`match_and_pick_from_conveyor`、seed 0，沿用零观测注入延迟、20 ms 命令
应用延迟和 `skip_elapsed_steps` 的 fixed-delay profile。独立产物位于
`async_eval_result/pi05_25hz_fixed_delay/match_and_pick_from_conveyor--Pi_05--async_fixed_delay--seed-0--93eb273b9f/`。

任务在 700 个动作后自然结束但失败：`success_rate=0.0`、`score=0.0`，
仿真时长约 29.208 秒。700 条命令全部应用、无过期；相邻命令的
`issued_sim_ts` 间隔中位数与 P95 都为 40 ms，最小为 20 ms。
15 次推理响应中 14 个计划被接受，每个计划裁掉 1 个前端动作点；
最初的一个计划因 `no_future_horizon` 被拒绝。
`verify_async_overlap.py` 证明了旧动作在新推理期间继续下发并在响应后被
新计划替换，`replay_async_run.py` 的 packet/选帧检查也通过。

三路 RoboDojo `VideoStreamWriter` 录像分别为
`episode_0000000_cam_{head,left_wrist,right_wrist}_fail.mp4`；`ffprobe`
核验均为 H.264、640x480、25 FPS、731 帧（约 29.24 秒），OpenCV
可解码首末帧且画面有变化。录像未提交。与上轮 4 ms 配置的单 seed
结果对比不能单独证明轨迹平滑度或任务成功率有改善。

## Pi_05 RTC 异步复评（2026-09-29）

使用 `manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_match_and_pick_from_conveyor_rtc.yaml`
重新运行输送带任务 seed 0；官方 checkpoint、40 ms 模型动作间隔、25 Hz 控制、
zero-obs/20 ms command fixed-delay profile、`direct` 执行器和录像方式与上轮一致。
RTC 设为最小执行 12 步、初始延迟估计 4 步、`beta=9.1`，继续按仿真时间
推进 timeline，并对过时 chunk 使用 `skip_elapsed_steps`。RoboDojo 第三方源码未修改。

独立产物位于
`async_eval_result/pi05_rtc_25hz_fixed_delay/match_and_pick_from_conveyor--Pi_05--async_fixed_delay--seed-0--93eb273b9f/`。
任务在 700 个实际动作后失败：`success_rate=0.0`、`score=0.0`，仿真时长
约 29.608 秒。审计记录 52 次推理，其中 49 次提交了 RTC 条件轨迹；
50 个计划被接受，均裁去 1 个前端动作点；2 个计划因 `no_future_horizon`
被拒绝。701 条命令被接受、700 条实际应用、无过期；相邻发送命令的
`issued_sim_ts` 间隔中位数为 36 ms、P95 为 40 ms，但第 53 到 54 条之间
有约 832 ms 的空档，第 54 条为 hold，该段附近一个计划被拒绝。
`verify_async_overlap.py` 与 `replay_async_run.py` 均通过。

三路 `episode_0000000_cam_{head,left_wrist,right_wrist}_fail.mp4` 均为 H.264、
640x480、25 FPS、741 帧；OpenCV 可解码首末帧且画面有变化。视频不提交仓库。
与上轮默认异步策略的同 seed 单次失败结果相比，RTC 并未在这次实验中使任务成功；
不能据此推断 RTC 对总体成功率或画面平滑度的影响。

## 插钥匙 default 与 RTC 对照（2026-09-29）

`insert_key` seed 0 分别使用 default ManiMux 策略和 RTC 运行一次。两轮共用
RoboDojo 官方 Pi_05 checkpoint、40 ms 模型动作间隔、25 Hz 控制、
零观测注入延迟与 20 ms 命令应用延迟的 fixed-delay profile，以及 `direct`
执行器。RTC 采用 12 步最小执行、4 步初始延迟估计和 `beta=9.1`；
各轮独立 reset、独立录像，RoboDojo 第三方源码未修改。

| 推理策略 | 任务成功率 | 原始 score | 实际动作 | 命令提交/应用 | 推理请求/接受计划 | 有条件 RTC 请求 | 仿真时长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default | 0.0 | 15.0 | 300 | 300/300 | 8/7 | 0 | 15.268 s |
| RTC | 0.0 | 0.0 | 300 | 300/300 | 22/21 | 20 | 12.092 s |

两轮均自然结束但失败，无命令过期；各有一个计划因 `no_future_horizon`
被拒绝。接受的计划均裁去 1 个前端动作点。相邻命令的 `issued_sim_ts`
间隔中位数及 P95 均为 40 ms；default 最大为 44 ms，RTC 最大为
584 ms（第 53 到 54 条之间，第 54 条为 hold）。两轮的
`verify_async_overlap.py` 与 `replay_async_run.py` 均通过。`score` 是任务
原始分数字段，不能将 default 的 15.0 解释为任务成功。

default 原始产物：
`async_eval_result/pi05_insert_key_default_25hz_fixed_delay/insert_key--Pi_05--async_fixed_delay--seed-0--6a006fefe1/`；
RTC 原始产物：
`async_eval_result/pi05_insert_key_rtc_25hz_fixed_delay/insert_key--Pi_05--async_fixed_delay--seed-0--6a006fefe1/`。
两组均有 `episode_0000000_cam_{head,left_wrist,right_wrist}_fail.mp4`。
`ffprobe` 检查六路文件均为 H.264、640x480、25 FPS；default 每路
382 帧，RTC 每路 303 帧。OpenCV 可解码全部首末帧且画面有变化。
视频不提交仓库。仅各一个 seed、一次运行，不能据此推断两策略总体优劣。
