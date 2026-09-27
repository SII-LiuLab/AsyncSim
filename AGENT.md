# AsynSim — RoboDojo 异步评测方案

## 1. 项目目标

本项目以 RoboDojo 为仿真基础，构建能够模拟真实机器人系统中多模态传感器、动作执行和策略推理延迟的异步流评测框架。

项目的核心目标是：

> 同一个策略在同步观测和异步多模态流下的性能差异有多大？这种差异是否能够稳定、可复现地测量？

需要实现：

1. 在 RoboDojo 任务上运行异步评测。
2. 所有策略评测均经过 ManiMux/异步流接口。
3. 每个模态拥有独立频率、时延、抖动、丢帧和缓存策略。
4. 仿真器作为独立进程持续运行，通过接口收发 reset、action、stream 和 metric 消息。
5. 在相同任务、种子和 checkpoint 下，比较同步 baseline、零延迟异步和真实延迟异步结果。

## 2. 现有系统边界

RoboDojo 当前已经提供以下可复用能力：

- `env/environment/task_env.py`：任务环境、机器人、场景和相机初始化。
- `env/environment/isaac/direct_rl_env.py`：Isaac Sim 物理推进。
- `env/observation_manager/obs_manager.py`：相机、深度和机器人状态观测。
- `env/robot_manager/control_manager.py`：动作控制队列和控制插值。
- `src/eval_client/eval_env.py`：任务 reset、动作执行、reward、结束判断和结果保存。
- `src/eval_client/main.py`：Isaac Sim 启动、策略连接和评测入口。
- `XPolicyLab/client_server/ws/model_client.py`：现有策略 WebSocket 客户端。

现有链路大致是：

```text
policy request observation
        -> get_obs()
        -> policy inference
        -> take_action()
        -> wait until control queue is consumed
        -> physics step / render
        -> next observation
```

这个闭环是同步的。异步改造应尽量复用任务、reward、场景和结果汇总，不应重写 RoboDojo 的任务逻辑。

## 3. 目标架构

```text
Policy
  |
  v
ManiMux Adapter
  |
  |  subscribe / poll / get_latest / submit_action
  v
AsyncSim Client API
  |
  v
独立 AsyncSim Server 进程
  ├── SimClock
  ├── RoboDojo Task Runtime
  ├── Physics Scheduler
  ├── Sensor Scheduler
  ├── Action Scheduler
  ├── Per-Modality Stream Buffer
  ├── Delay / Jitter / Drop Injector
  └── Metrics Recorder
```

### 3.1 独立仿真进程

仿真器必须是独立、长期运行的进程，而不是由策略调用一次 step 就创建或销毁一次环境。

进程职责：

- 启动并持有 Isaac Sim。
- 加载一个 RoboDojo task 和评测配置。
- 接收 `reset`、`submit_action`、`subscribe`、`query` 等请求。
- 按仿真时钟推进 PhysX。
- 按各模态配置生产传感器数据。
- 将数据放入对应异步缓存。
- 记录可复现的 episode、stream 和 action 指标。
- 在 episode 结束后返回结果，并支持下一次 reset。

第一版优先复用 RoboDojo/XPolicyLab 现有 WebSocket + msgpack 传输。通信层不应依赖策略内部实现；后续再考虑共享内存和零拷贝图像传输。

### 3.2 单写入仿真线程

Isaac Sim、USD、PhysX 和相机渲染对象通常不适合被多个 Python 线程并发修改。实现上的“异步”应体现在：

- 数据生产和数据可用时间解耦。
- 策略读取和仿真推进解耦。
- 各模态拥有独立调度周期。
- action 提交不阻塞物理推进。

仿真场景的修改、PhysX step、相机 capture 应由仿真主线程或明确的 simulator loop 执行。网络 IO、缓存管理和指标写入可以通过异步任务或独立线程处理，但不得直接并发修改 Isaac Sim 状态。

## 4. 时间模型

每个观测、动作和评测事件必须带时间戳。至少区分：

- `sim_ts`：仿真内部时间，单位秒。
- `capture_ts`：传感器采样发生的仿真时间。
- `available_ts`：数据经过模拟传输和处理后对策略可见的仿真时间。
- `wall_ts_ns`：机器单调时钟时间，用于记录真实运行耗时。

建议的通用数据头：

```json
{
  "episode_id": "episode-0001",
  "stream": "camera.front.rgb",
  "seq": 1024,
  "capture_ts": 12.480,
  "available_ts": 12.563,
  "wall_ts_ns": 1720000000000000000,
  "payload": "..."
}
```

第一版支持两种模式：

```yaml
clock:
  mode: realtime       # realtime / deterministic
  speed_factor: 1.0
```

- `realtime`：由机器单调时钟驱动，模拟真实运行时的等待和吞吐。
- `deterministic`：由固定仿真时钟推进，延迟和随机数由 seed 决定，适合回归测试。

默认评测使用 `deterministic`，性能测量和真机近似实验使用 `realtime`。同一次评测中不得混用两个时钟作为排序依据。

## 5. 多模态异步流

每个模态独立配置，不允许由一个全局 `collect_freq` 隐式决定所有观测频率。

示例：

```yaml
streams:
  proprio:
    rate_hz: 250
    latency_ms: 3
    jitter_ms: 1
    drop_prob: 0.0
    buffer_size: 32
    overflow: latest

  camera.front.rgb:
    rate_hz: 30
    latency_ms: 80
    jitter_ms: 20
    drop_prob: 0.02
    buffer_size: 4
    overflow: drop_old

  camera.wrist.rgb:
    rate_hz: 30
    latency_ms: 100
    jitter_ms: 30
    drop_prob: 0.02
    buffer_size: 4
    overflow: drop_old

  depth:
    rate_hz: 15
    latency_ms: 120
    jitter_ms: 30
    drop_prob: 0.05
    buffer_size: 4
    overflow: drop_old
```

每条 stream 至少需要支持：

- 独立采样频率。
- 固定时延。
- 随机抖动。
- 可配置丢帧概率。
- 有限 ring buffer。
- `latest`：读取最新可用数据。
- `latest_before(t)`：读取时间不晚于 `t` 的最新数据。
- `window(t0, t1)`：读取时间窗口内的数据。
- sequence number、数据 age、队列长度和丢帧计数。

建议 stream 名称稳定、可枚举，例如：

```text
proprio.joint_state
proprio.ee_pose
camera.front.rgb
camera.wrist_left.rgb
camera.wrist_right.rgb
camera.front.depth
language.instruction
```

### 5.1 观测一致性

异步评测不应偷偷把不同模态重新采样成同一时刻。ManiMux 可以根据模型需求做融合，但必须保留每个输入的原始 timestamp 和 age。

评测记录中至少保存：

- 每个输入 stream 的 `capture_ts`。
- 每个输入 stream 的 `available_ts`。
- 策略读取时刻。
- 策略使用的数据 age。
- 是否发生 fallback 或缓存为空。

## 6. Action 流

当前 `EvalEnv.take_action_batch()` 会等待控制队列消费完毕。异步版本必须改成非阻塞提交：

```text
policy submit action
        -> action buffer
        -> simulator reaches apply_ts
        -> apply action
        -> hold / interpolate until next valid action
```

动作消息建议包含：

```json
{
  "episode_id": "episode-0001",
  "seq": 88,
  "issued_ts": 12.500,
  "apply_after": 12.550,
  "expires_at": 12.700,
  "action": {},
  "hold": true
}
```

必须明确以下语义：

- `issued_ts` 是策略发出动作的时间，不是仿真应用时间。
- `apply_after` 控制动作最早何时生效。
- `expires_at` 之后的动作不得回溯执行。
- 没有新动作时，默认保持最后一个有效控制目标。
- 低层连续控制默认 `latest_wins`。
- 离散任务指令默认 FIFO。
- 过期或非法动作进入安全处理，不得阻塞仿真主循环。

现有 `ControlManager` 的控制插值可以复用，但需要从“调用 step 时同步消费”改成“由 simulator loop 按时间消费”。动作频率和观测频率必须分开配置。

## 7. ManiMux 接入原则

所有异步 benchmark 评测必须经过 ManiMux 或等价的 ManiMux adapter。策略不能直接访问 AsyncSim 内部对象或 RoboDojo 的真实状态。

建议第一版提供以下稳定接口：

```python
reset() -> EpisodeInfo
subscribe(stream_names) -> SubscriptionInfo
poll(stream_name, after_seq=None) -> list[StreamPacket]
get_latest(stream_name) -> StreamPacket | None
get_latest_before(stream_name, sim_ts) -> StreamPacket | None
submit_action(action, issued_ts=None, apply_after=None, expires_at=None) -> ActionAck
get_stream_metrics() -> dict
```

为了兼容现有 XPolicyLab 策略，可以增加同步兼容层：

```text
AsyncSim streams
  -> ManiMux assembles an observation snapshot
  -> existing policy observation API
```

兼容层必须记录它选用了哪些帧、每帧 age 是多少、是否使用了 fallback。这样才能区分“模型不支持异步接口”和“模型确实受到异步数据影响”。

## 8. 第一批任务

第一阶段只选少量已有 RoboDojo 任务，优先覆盖高动态和低容错场景：

### 8.1 首批必做

1. `match_and_pick_from_conveyor`
   - 已有 conveyor 场景。
   - 适合验证动态目标、图像频率、视觉延迟和丢帧。

2. `insert_key`
   - 对末端位姿和接触时机敏感。
   - 适合验证 proprioception、动作延迟和精密控制。

### 8.2 第二批候选

- `pick_from_conveyor_by_image`
- `plug_in_charger`
- `fasten_screws`
- `sweep_blocks`
- `pour_liquid_into_cup`

第一版不新增复杂任务，也不修改任务成功条件。所有任务的 reward 和 success 判断继续使用仿真真实状态，不能使用策略看到的过期观测计算成功率。

## 9. 评测条件和指标

每个 checkpoint 至少运行以下条件：

| 条件 | 目的 |
| --- | --- |
| Sync baseline | RoboDojo 原始同步路径，建立基线 |
| Async zero-delay | 验证异步接口本身不会改变结果 |
| Async fixed-delay | 测量固定传感器/传输延迟影响 |
| Async jitter/drop | 测量抖动和丢帧影响 |
| Async profile sweep | 获得性能随延迟变化的曲线 |

核心结果：

- `success_rate`
- `score`
- `episode_time`
- `action_count`
- `policy_inference_time`
- `sim_real_time_factor`

异步流指标：

- 每个 stream 的实际产出频率。
- frame drop rate。
- buffer overflow count。
- 平均、P50、P95、最大数据 age。
- action issue-to-apply latency。
- action expiry count。
- cache miss/fallback count。
- policy 读取时间和 simulator 时间差。

建议定义：

```text
Async Penalty =
  (Score_sync - Score_async) / max(Score_sync, epsilon)
```

报告不能只给 success rate；必须同时给出延迟配置和 stream 指标，否则不同实现之间不可比较。

## 10. 代码改造顺序

### M0：协议和配置

新增异步协议、stream 配置和时钟抽象，但不改变原始同步路径。

验收：

- 能加载 async YAML。
- 能构造带 timestamp 的 stream packet 和 action packet。
- 能在无 Isaac Sim 环境下测试 buffer、时延、丢帧和排序语义。

### M1：独立 AsyncSim server

新增长期运行的仿真进程和最小 API：

- `health`
- `reset`
- `subscribe`
- `get_latest`
- `submit_action`
- `close`

验收：

- server 可以启动一次并连续运行多个 episode。
- reset 不会泄漏上一 episode 的 action、stream 或 metrics。
- 网络断开不会让 Isaac Sim 主循环永久阻塞。

### M2：RoboDojo 异步运行时

接入物理时钟、sensor scheduler、action scheduler 和 per-stream buffer。

验收：

- `Async zero-delay` 与现有同步评测在固定 seed 下结果一致或差异可解释。
- 相机和 proprioception 可以使用不同频率。
- 策略不提交新动作时，仿真仍继续推进。

### M3：ManiMux adapter

将异步 stream 接入 ManiMux，提供现有策略兼容层，并记录观测选择与数据 age。

验收：

- 同一个 checkpoint 可在 sync 和 async 两条路径运行。
- policy 不需要读取 RoboDojo 内部对象。
- 观测帧选择可回放、可审计。

### M4：基准实验

在两项首批任务上评测多个开源模型，固定 task seed、stream profile 和评测次数。

验收：

- 能生成统一 JSON 结果。
- 能生成 sync/async 对照表和 penalty 曲线。
- 能按 stream 指标定位性能下降原因。

## 11. 目录建议

第一版建议新增以下模块，名称可根据现有代码风格调整：

```text
AsynSim/
  async_runtime/
    clock.py
    packet.py
    stream_buffer.py
    scheduler.py
    action_buffer.py
    latency.py
    metrics.py
    episode.py
  async_server/
    server.py
    protocol.py
    session.py
  async_config/
    default.yml
    profiles/
  adapters/
    robodojo/
  RoboDojo/              # 第三方源码引用
```

建议将异步运行时和协议与 Isaac Sim 解耦，使 buffer、时钟、延迟注入和协议测试可以在 CPU 环境中完成。Isaac 相关代码只负责把真实仿真状态接入 scheduler。

AsynSim 自有模块、测试和配置均放在项目根目录。除非适配所需能力无法通过公开接口实现，否则不修改 `RoboDojo/` 源文件。

Python 环境和命令统一由 `uv` 管理。P0 运行时只依赖 Python 标准库；开发工具通过 `uv sync --group dev` 安装。

## 12. 工程约束

- AsynSim 自有代码中的行内注释、块注释和 docstring 统一使用中文；标识符、协议字段和外部 API 名称保持原定义。
- 保持现有同步评测路径可用；异步改造必须可开关。
- 不在 task 文件中实现通用异步逻辑。
- 不让 policy 直接调用 `env.sim_step()`、`ObsManager.get_obs()` 或读取真实状态。
- 不用 wall-clock 代替 episode 的仿真时间排序。
- 不丢弃 timestamp、sequence number 和 stream name。
- 结果保存必须包含完整 async profile，而不是只保存一个“delay”数字。
- 不用固定 render 次数假设相机帧已经和物理状态对齐；相机生产和数据可用时间必须分开建模。
- 不以 Python 线程并发调用 Isaac Sim API 作为异步实现方式。
- 所有随机抖动和丢帧实验必须由显式 seed 控制。
- 性能优化在协议和结果语义稳定后进行。

## 13. 验证要求

### 无 Isaac Sim 的单元测试

必须覆盖：

- deterministic clock。
- packet schema 校验。
- buffer FIFO/latest/latest-before/window 语义。
- 固定延迟和随机抖动。
- 丢帧和 buffer overflow。
- action apply/hold/expire 语义。
- episode reset 后状态清理。
- 网络请求超时和重复 sequence。

### RoboDojo 级验证

在能够运行 Isaac Sim 和策略环境后，至少执行：

```bash
uv run --no-sync python -m unittest discover -s tests -v
cd RoboDojo
bash scripts/robodojo.sh doctor --skip-isaac --skip-conda --skip-policy
uv run --project .. python scripts/internal/task_inventory.py --format json --check
bash scripts/robodojo.sh eval ... --dry-run
```

异步新增的验证至少包括：

1. 单 episode zero-delay rollout。
2. 固定延迟 rollout。
3. 策略暂时不发 action 时仿真继续推进。
4. 相机低频、proprioception 高频时 stream 独立运行。
5. reset 后 action 和 buffer 不残留。
6. 断开策略连接后 server 能够退出或按配置进入安全状态。

完整 Isaac Sim smoke 仍需遵循 RoboDojo 原有的串行验证方式。退出码为 0 不足以证明评测成功，还必须检查 `_result.json` 和异步指标文件。

## 14. 当前阶段完成定义

只有满足以下条件，第一阶段异步评测才算完成：

- RoboDojo 原始同步评测仍然可运行。
- AsyncSim 是独立进程，具有稳定的 reset/action/stream 接口。
- 至少支持 RGB 和 proprioception 两种不同频率的异步流。
- 支持固定延迟、抖动、丢帧和有限缓存。
- action 提交不阻塞仿真推进，且有明确的 hold/expire 语义。
- ManiMux 可以读取异步流并驱动现有策略。
- 至少完成 `match_and_pick_from_conveyor` 和 `insert_key` 两项任务。
- 能输出 sync、zero-delay async 和 delayed async 的可比较结果。
- 结果中包含 success、score、episode time、stream age、drop rate 和 action latency。
- 所有关键时间和随机行为可通过配置和 seed 复现。
