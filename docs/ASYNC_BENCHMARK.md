# RoboDojo 异步基准运行指南

本项目把 RoboDojo/Isaac 仿真、AsyncSim WebSocket 服务、ManiMux 观测适配器和
XPolicyLab 策略服务拆成独立边界。Isaac 环境的创建、reset、physics step 和 close
都在仿真进程主线程执行；WebSocket 网络循环运行在独立线程；策略服务运行在另一进程。

## 环境与 assets

先确认宿主机能够访问 NVIDIA 驱动，再激活已经安装 Isaac Lab 与 RoboDojo 的环境：

```bash
nvidia-smi
source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate RoboDojo
python -c "import isaaclab; print(isaaclab.__file__)"
```

启动仿真只需要 assets，不需要下载训练或演示 data。RoboDojo 自带脚本会对
Hugging Face 仓库做 sparse checkout，并且只拉取 `Assets/**` 的 LFS 对象：

```bash
cd /home/ubuntu/AsyncSim
bash RoboDojo/scripts/init_assets.sh
du -shL RoboDojo/Assets
```

脚本验证 `Robots`、`Object`、`Material` 和 `Eval_Layout` 四个目录，并把
`RoboDojo/Assets` 链接到本地缓存。首次拉取需要为数十 GB 的 assets 预留空间。

AsyncSim 的 Python 依赖与测试环境由 `uv` 管理：

```bash
uv sync --group dev
```

## ManiMux canonical 路径

唯一的异步评测入口使用 ManiMux 独立 `AsyncSimRuntime`。
先在 ManiMux 环境准备已核验的实验 YAML：以
`manimux/manimux/configs/experiments/asyncsim/xpolicylab_joint_template.yaml`
为结构参考，填写实际 `run.task`、模型 endpoint、checkpoint 对应的
`policy.expected_backend` 和 joint action 合同。模板中的 task 是占位符，
不能直接用作真实评测；X5 双臂 canonical 组各为 6 个关节加 1 个归一化夹爪。

先启动与实验 YAML 匹配的 XPolicyLab joint checkpoint 服务，再启动 AsyncSim server：

```bash
python scripts/run_robodojo_async_server.py \
  --task-name insert_key --profile async_config/profiles/manimux_fixed_delay.yml \
  --eval-seed 0 --num-envs 1 --device-id 0 \
  --host 127.0.0.1 --port 18765 --headless --enable_cameras
```

最后运行评测：

```bash
python scripts/run_async_benchmark.py \
  --experiment /path/to/verified-x5-experiment.yaml \
  --asyncsim-url ws://127.0.0.1:18765 \
  --task insert_key --policy <model-name> --checkpoint <checkpoint-id> \
  --profile async_config/profiles/manimux_fixed_delay.yml \
  --seeds 0 --output async_eval_result
```

入口检查任务与所需 stream，但服务端还没有 profile hash 握手；必须由操作者确认
server 与 benchmark 使用同一 profile。每个 run 的 `_audit.json`、
`_async_metrics.json`、`_manimux_config.json` 和 `_manifest.json` 可关联
ManiMux request/plan、AsyncSim command ack 与 RoboDojo action count。
未终止的 episode 不会写成成功结果。当前只完成 fake policy 和真实 Isaac
短程保位验证，尚无匹配 checkpoint 的任务成功率对比。

## Profile 与时间语义

可直接使用三组配置：

- `async_config/profiles/manimux_zero_delay.yml`：canonical joint state 与 RGB 零注入延迟。
- `async_config/profiles/manimux_fixed_delay.yml`：canonical joint state 3 ms、头部 RGB
  80 ms、腕部 RGB 100 ms、command 应用附加 20 ms。
- `async_config/profiles/jitter_drop.yml`：canonical joint state 3 ms 与 1 ms 抖动，
  RGB 流在固定延迟上增加逐帧抖动和 2% 丢帧。

带延迟的数据包先进入在途队列，只有 `available_ts <= sim_ts` 时才进入可见环形缓冲区。
因此未来帧不会挤掉消费者当前可读的最后一帧。不同采样率、buffer 大小、overflow
策略及 action timeline 的 hold/拼接由 ManiMux 决定。AsyncSim profile 的
`commands.apply_delay_ms` 只控制应用延迟；每条 command 的过期时间由 ManiMux 提供。

## 同步基线、汇总与回放

原始 RoboDojo 同步评测路径保持不变。评测完成后，把它的 `_result.json` 导入同一结果
根目录，并使用与异步运行相同的 task、seed、policy 和 checkpoint：

```bash
.venv/bin/python scripts/import_robodojo_result.py \
  --input /path/to/robodojo/run/_result.json \
  --task insert_key --seed 0 --policy demo_policy --checkpoint demo \
  --output async_eval_result
```

导入不会重新运行仿真器。若已测得同步 episode time、action count、policy inference
time 或 real-time factor，可通过对应的可选参数一并保存。

汇总一个或多个结果根目录：

```bash
.venv/bin/python scripts/summarize_async_benchmark.py \
  async_eval_result --output async_eval_result/comparison.json
```

汇总按 task、policy、checkpoint、condition 和 seed 配对。`async_penalty` 使用
`(score_sync - score_async) / max(score_sync, epsilon)`；缺少相同 seed 的同步基线时该值
为 `null`。

校验 packet 索引与 ManiMux 选帧审计是否一致：

```bash
.venv/bin/python scripts/replay_async_run.py async_eval_result/<run-id>
```

每次运行保存 `_result.json`、`_async_metrics.json`、`_profile.yml`、`_manifest.json`、
`_audit.json` 和可选的 `packets/index.jsonl`。`drop_rate` 只表示 profile 注入丢包；
`overflow_dropped` 表示有限历史缓冲区淘汰；`total_discard_rate` 同时包含两者。选帧 age、
fallback 来源和 command latency 都按仿真时间记录。ManiMux command ack 未携带
仿真时间戳时，回放只生成 packet 事件，不推测命令实际应用时间。
