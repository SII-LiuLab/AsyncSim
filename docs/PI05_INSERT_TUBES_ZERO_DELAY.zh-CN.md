# Pi_05 RTC insert_tubes：零注入延迟启动

## 100 次完整仿真

复用已有批量脚本，累计运行 100 个完整 episode，支持相同输出目录下断点续跑：

```bash
cd /home/jw/Documents/AsyncSim
EXPERIMENT="$PWD/manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_tubes_rtc_zero_delay.yaml" \
PROFILE="$PWD/async_config/profiles/manimux_pi05_zero_delay.yml" \
RUNNER_PYTHON="$PWD/manimux/envs/arx_x5/.venv/bin/python" \
OUTPUT_ROOT="$PWD/async_eval_result/pi05_insert_tubes_rtc_zero_delay_100" \
bash scripts/run_pi05_insert_tubes_rtc_100.sh
```

脚本先使用 eval-seed 0 的布局，再使用 eval-seed 1；每组布局编号为 0–54，
必要时用 eval-seed 2 补足。任务成功或失败的完整 episode 都计入 100 次；
不稳定布局按既有脚本重试两次后替换。模型使用自己的 uv 环境，仿真使用 RoboDojo
环境，控制端也使用独立 uv 环境。结果、录像及日志保存在上述输出目录。
命令末尾添加 `--plan` 可仅检查环境和运行计划，不启动仿真。

## 单次复现

在 AsyncSim 根目录执行以下命令，运行 seed 0 的单个完整 episode：

```bash
cd /home/jw/Documents/AsyncSim
bash scripts/run_pi05_insert_tubes_zero_delay.sh
```

脚本会核对有效延迟值，依次启动 Pi_05 模型与 RoboDojo 仿真服务，运行一次
benchmark，保存三路录像和审计结果，最后关闭本次启动的两个服务。默认输出目录为
`async_eval_result/pi05_insert_tubes_zero_delay_<时间戳>/`，日志在其 `logs/` 中。
如果 18765/18766 端口已占用，脚本会报错退出，不会停止已有服务。

可显式设置 layout seed 和输出目录：

```bash
SEED=0 OUTPUT_ROOT=async_eval_result/pi05_insert_tubes_zero_delay_new \
  bash scripts/run_pi05_insert_tubes_zero_delay.sh
```

`SEED` 是 `eval-seed=0` 数据集中的 layout 编号。已有运行目录不要覆盖。

## 实际配置

- 模型实验：`manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_tubes_rtc_zero_delay.yaml`。
- 仿真 profile：`async_config/profiles/manimux_pi05_zero_delay.yml`，server 与 runner 使用同一个文件。
- 相机、关节状态、语言流：`latency_ms=0`、`jitter_ms=0`、`drop_prob=0`。
- 命令应用注入延迟：`apply_delay_ms=0`。
- 策略人工延迟：`inference_delay_s=0`。
- RTC 初始推理延迟估计：`initial_delay_policy_steps=0`；之后仍根据实际推理耗时更新。
- 控制和相机为 25 Hz，模型动作间隔 40 ms，物理步长 4 ms。
- RTC 沿用最少执行 12 步、`beta=9.1` 和过时动作裁剪。

零注入延迟不会消除实际模型计算、网络传输、相机采样周期或物理调度等待。
RTC 更新延迟估计是对实际耗时的补偿，不会额外暂停执行。

## 环境

模型使用 `manimux/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python`（模型自己的 uv
环境），仿真使用 `/home/jw/miniconda3/envs/RoboDojo/bin/python`，控制端使用独立的
`manimux/envs/arx_x5/.venv/bin/python`。不使用系统 Python。

脚本设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false`，避免 JAX 抢占 Isaac 所需显存。
`ROBODOJO_PYTHON` 和 `RUNNER_PYTHON` 可分别覆盖仿真与控制端的环境路径。

## 分终端启动的等价命令

终端一，Pi_05 模型：

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=manimux \
  manimux/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python -m manimux.servers.asyncsim_pi05 \
  --experiment manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_tubes_rtc_zero_delay.yaml \
  --local manimux/manimux/configs/local/asyncsim_pi05.example.yaml
```

终端二，RoboDojo 仿真：

```bash
/home/jw/miniconda3/envs/RoboDojo/bin/python scripts/run_robodojo_async_server.py \
  --task-name insert_tubes --env-cfg arx_x5 \
  --profile async_config/profiles/manimux_pi05_zero_delay.yml \
  --eval-seed 0 --num-envs 1 --device-id 0 --host 127.0.0.1 --port 18765 \
  --tick-interval 0.004 --headless --enable_cameras
```

终端三，单次评测：

```bash
PYTHONPATH=manimux manimux/envs/arx_x5/.venv/bin/python scripts/run_async_benchmark.py \
  --experiment manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_tubes_rtc_zero_delay.yaml \
  --local manimux/manimux/configs/local/asyncsim_pi05.example.yaml \
  --task insert_tubes --policy Pi_05 --checkpoint RoboDojo-sim-arx_x5-joint-0/59999 \
  --profile async_config/profiles/manimux_pi05_zero_delay.yml \
  --seeds 0 --output async_eval_result/pi05_insert_tubes_zero_delay_new --timeout 900
```

## 2026-10-09 实测结果

已用上述脚本完成 seed 0 的一次 Pi_05 RTC 异步 rollout，模型使用已有的
ModelScope checkpoint `RoboDojo-sim-arx_x5-joint-0/59999`。
执行链路正常结束，但任务未成功：`success_rate=0`、`score=20`，达到 500 个动作上限。
保存的 `_profile.yml` 与 `_manimux_config.json` 确认所有注入延迟为 0，RTC 初始估计为 0。

| 指标 | 实测值 |
| --- | --- |
| episode 仿真时长 | 23.368 s |
| 动作提交 / 应用 / 过期 / 拒绝 | 500 / 500 / 0 / 0 |
| 动作发出至应用，均值 / P95 | 8 / 8 ms（仿真时间） |
| 接收 / 拒绝的动作计划 | 38 / 2；拒绝原因为 `no_future_horizon` |
| 已验证的推理与旧动作执行重叠 | 36 次 |
| 三路相机帧龄，均值 / P95 / 最大 | 约 12 / 36 / 40 ms（仿真时间） |
| 关节状态帧龄 | 0 ms |
| 各流注入丢帧 / cache miss / fallback | 均为 0 |
| 录像 | 三路均为 585 帧、25 FPS、640×480，已解码验证 |

帧龄来自采样周期，动作的 8 ms 来自实际调度；它们仍会存在于零注入延迟运行中。
RTC 随运行更新的延迟预测也可能大于 0。环形缓存仍按容量淘汰旧帧，指标中的
`overflow_dropped` 会增长，不表示启用了随机丢帧。

本次产物目录：

```text
async_eval_result/pi05_insert_tubes_zero_delay_20261009_retry/
  insert_tubes--Pi_05--async_zero_delay--seed-0--698b3a5440/
```

目录包含 `_result.json`、`_async_metrics.json`、`_audit.json`、`_overlap_check.json`、
有效配置和三路 `episode_0000000_cam_*_fail.mp4`；服务日志位于上级 `logs/`。
脚本已退出，两个服务均已清理，18765/18766 端口已释放。

首次启动在 Isaac 初始化时遇到 `LLVM ERROR: out of memory`，尚未进入 episode；
使用相同配置重试后得到以上结果。首次启动日志保留于
`async_eval_result/pi05_insert_tubes_zero_delay_20261009/logs/`。
