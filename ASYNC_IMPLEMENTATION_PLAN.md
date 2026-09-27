# AsynSim 异步评测代码落地计划

本文档描述异步评测的代码实现路径、模块边界、接口设计和 UML。`AsynSim/` 是项目根目录，`RoboDojo/` 是第三方仿真基座，只在需要接入 Isaac Sim 时通过适配层引用。项目原则与评测完成定义见 [AGENT.md](AGENT.md)。

实现顺序遵循“先验证异步语义，再接入 Isaac Sim，最后接入策略”的原则。异步核心必须能够在没有 Isaac Sim 的 CPU 环境中运行和测试，避免每次修改缓存、时钟或延迟模型都依赖完整仿真启动。

## 1. 分阶段实现计划

### P0：异步核心和协议

目标：实现不依赖 Isaac Sim 的时间、数据包、缓存、调度和指标模块。

新增模块：

```text
async_runtime/
  clock.py             # SimClock、DeterministicClock、RealtimeClock
  packet.py            # StreamPacket、ActionPacket、Ack、EpisodeInfo
  stream_buffer.py     # FIFO/latest/latest_before/window
  scheduler.py         # 定时事件调度
  latency.py           # fixed latency、jitter、drop
  action_buffer.py     # action apply/hold/expire
  metrics.py           # stream/action/runtime 指标
  episode.py           # episode 生命周期和 reset 清理

async_server/
  protocol.py          # 请求/响应类型和 schema 校验
```

实现要求：

- 所有 packet 都有 `episode_id`、`stream`、`seq`、`capture_ts` 和 `available_ts`。
- `DeterministicClock` 在相同初始时间和事件输入下产生相同结果。
- `RealtimeClock` 使用 `time.monotonic_ns()`，不使用系统 wall clock 作为排序依据。
- stream buffer 的读写语义不依赖网络传输实现。
- action buffer 能独立测试 apply、hold、expire、latest-wins 和 FIFO。
- episode reset 能清理所有 stream、action、scheduler 和 metrics 状态。

交付标准：不启动 Isaac Sim 即可完成全部 async core 单元测试。

### P1：RoboDojo 适配层

目标：将 RoboDojo 的真实观测生产和动作执行接入异步核心，但保持原始同步路径不变。

新增模块：

```text
async_runtime/adapters/
  sensor_adapter.py    # 从 ObsManager/CameraManager/RobotManager 读取状态
  action_adapter.py    # 将 ActionPacket 转成 ControlManager 控制目标
  task_adapter.py      # reset、reward、done、episode result
  render_adapter.py    # 对接相机 capture 和 render fence
```

改造点：

1. `ObsManager` 继续负责生成原始 RGB、depth 和 proprioception 数据。
2. `SensorAdapter` 不直接把数据返回给 policy，而是将数据包装成 `StreamPacket` 交给对应 buffer。
3. `ActionAdapter` 将异步动作转换为现有 `ControlManager` 可消费的控制序列。
4. `TaskAdapter` 调用现有 reward 和 done 判断，评测状态仍以仿真真实状态为准。
5. `TaskEnv` 只增加 adapter 初始化和生命周期钩子，不在任务文件中实现异步调度逻辑。

交付标准：

- RGB 和 proprioception 可以独立设置频率。
- 没有新 action 时仿真仍然推进，并执行 hold 策略。
- async zero-delay 下，固定 seed 的结果和原始同步路径一致或差异有明确解释。

### P2：AsyncSim server

目标：将异步运行时封装为独立进程，提供稳定的 reset、stream 和 action 接口。

新增模块：

```text
async_server/
  server.py             # AsyncSimServer 进程入口
  session.py            # 单个客户端 session 和 episode 绑定
  runtime.py            # SimulatorLoop 与 AsyncEpisodeRuntime
  transport.py          # WebSocket/msgpack transport
  health.py             # health、ready、shutdown

async_client/
  client.py             # AsyncSimClient
```

推荐请求：

```text
health
reset
subscribe
poll
get_latest
submit_action
get_metrics
close
```

服务端约束：

- simulator loop 是唯一可以调用 Isaac Sim API 的执行单元。
- 网络断开不会阻塞 simulator loop。
- 每个 session 明确绑定一个 `episode_id`。
- 重复的 `seq` 必须幂等或返回明确错误。
- 非法 action、过期 action 和未知 stream 不得导致进程崩溃。
- episode 结束后仍保留最终 metrics，直到客户端显式 reset 或 close。

交付标准：server 启动一次后可以连续运行多个 episode，支持客户端重连和 reset。

### P3：ManiMux adapter 和策略兼容层

目标：将所有策略输入输出统一放到 ManiMux 接口下，兼容已有 XPolicyLab 策略。

新增模块：

```text
async_mux/
  interface.py           # ManiMux-facing interface
  observation_mux.py     # 多 stream 读取与 snapshot 组装
  action_mux.py          # action 时间戳和提交策略
  legacy_adapter.py      # 现有同步 policy API 兼容层
  audit.py               # 记录帧选择、age、fallback
```

策略侧只允许依赖 `AsyncMuxInterface`：

```python
reset()
subscribe(stream_names)
poll(stream_name, after_seq=None)
get_latest(stream_name)
get_latest_before(stream_name, sim_ts)
submit_action(action, issued_ts=None, apply_after=None, expires_at=None)
get_stream_metrics()
```

兼容层的 snapshot 必须保留：

- 每个模态实际选择的 `seq`。
- 每个模态的 `capture_ts`、`available_ts` 和 age。
- 是否使用上一帧、默认值或其他 fallback。
- snapshot 生成时间和 action 提交时间。

交付标准：同一个 checkpoint 可以分别经过 RoboDojo 原始同步客户端和 ManiMux 异步客户端运行。

### P4：Benchmark runner 和结果产物

目标：固定任务、seed、checkpoint 和 stream profile，生成可比较的异步评测结果。

新增模块：

```text
async_benchmark/
  runner.py              # 多条件、多 seed 运行器
  profile_loader.py      # async profile 加载和校验
  result_schema.py       # 统一结果 schema
  summarize.py           # sync/async 对照和 penalty
  replay.py              # 依据 packet/action log 回放

async_config/
  default.yml
  profiles/
    zero_delay.yml
    fixed_delay.yml
    jitter_drop.yml
```

每次评测至少保存：

```text
_result.json             # 任务成功率、score、episode time
_async_metrics.json      # stream age、drop、buffer、action latency
_profile.yml             # 完整时钟和流配置
_manifest.json           # task、seed、policy、checkpoint、版本信息
packets/                 # 可选，保存用于回放的 packet 索引
```

## 2. UML：系统组件设计

```mermaid
flowchart LR
    Policy[Policy / XPolicyLab]
    ManiMux[ManiMux Adapter]
    Client[AsyncSimClient]
    Server[AsyncSimServer]
    Runtime[AsyncEpisodeRuntime]
    Clock[SimClock]
    Physics[Physics Scheduler]
    Sensors[Sensor Scheduler]
    Actions[Action Scheduler]
    Buffers[Per-Stream Buffers]
    Metrics[Metrics Recorder]
    RoboDojo[RoboDojo TaskEnv]
    Obs[ObsManager / CameraManager / RobotManager]
    Ctrl[ControlManager]
    Reward[Reward / Done]

    Policy --> ManiMux
    ManiMux --> Client
    Client <-->|WebSocket + msgpack| Server
    Server --> Runtime
    Runtime --> Clock
    Runtime --> Physics
    Runtime --> Sensors
    Runtime --> Actions
    Sensors --> Obs
    Obs --> Buffers
    ManiMux --> Buffers
    Actions --> Ctrl
    Ctrl --> RoboDojo
    Physics --> RoboDojo
    RoboDojo --> Reward
    Reward --> Runtime
    Runtime --> Metrics
    Buffers --> Metrics
    Actions --> Metrics
```

边界说明：

- `RoboDojo TaskEnv` 负责场景、机器人、物理和任务状态。
- `AsyncEpisodeRuntime` 负责将 RoboDojo 状态组织成异步 episode。
- `Sensor Scheduler` 决定何时采样，`LatencyModel` 决定何时可用。
- `Action Scheduler` 决定何时应用动作，不等待 policy 返回。
- `ManiMux Adapter` 是策略访问数据的唯一入口。
- `Metrics Recorder` 同时记录真实仿真状态指标和策略可见流指标。

## 3. UML：核心类设计

```mermaid
classDiagram
    class SimClock {
        <<interface>>
        +now() float
        +wall_now_ns() int
        +advance(dt: float)
        +sleep_until(ts: float)
    }

    class DeterministicClock {
        -sim_ts: float
        +now() float
        +advance(dt: float)
        +sleep_until(ts: float)
    }

    class RealtimeClock {
        -start_wall_ns: int
        -start_sim_ts: float
        -speed_factor: float
        +now() float
        +advance(dt: float)
        +sleep_until(ts: float)
    }

    class StreamPacket {
        +episode_id: str
        +stream: str
        +seq: int
        +capture_ts: float
        +available_ts: float
        +wall_ts_ns: int
        +payload: bytes
        +metadata: dict
    }

    class ActionPacket {
        +episode_id: str
        +seq: int
        +issued_ts: float
        +apply_after: float
        +expires_at: float
        +action: dict
        +hold: bool
    }

    class StreamBuffer {
        -packets: deque
        -buffer_size: int
        -overflow: str
        +push(packet: StreamPacket)
        +latest() StreamPacket
        +latest_before(ts: float) StreamPacket
        +window(start: float, end: float) list
        +reset()
    }

    class ActionBuffer {
        -pending: deque
        -last_valid: ActionPacket
        +submit(packet: ActionPacket)
        +ready(now: float) ActionPacket
        +current_or_hold(now: float) ActionPacket
        +expire(now: float)
        +reset()
    }

    class LatencyModel {
        +sample_available_ts(capture_ts: float) float
        +should_drop() bool
        +reset(seed: int)
    }

    class StreamScheduler {
        +register(stream_name: str, rate_hz: float)
        +tick(sim_ts: float)
        +reset()
    }

    class ActionScheduler {
        +submit(packet: ActionPacket)
        +tick(sim_ts: float)
        +reset()
    }

    class SensorAdapter {
        +capture(stream_name: str, sim_ts: float) StreamPacket
    }

    class ActionAdapter {
        +apply(packet: ActionPacket)
        +hold(packet: ActionPacket)
    }

    class AsyncEpisodeRuntime {
        -clock: SimClock
        -stream_buffers: dict
        -action_buffer: ActionBuffer
        +reset(seed: int) EpisodeInfo
        +tick()
        +submit_action(packet: ActionPacket) ActionAck
        +get_latest(stream: str) StreamPacket
        +metrics() dict
    }

    class AsyncSimServer {
        -runtime: AsyncEpisodeRuntime
        +handle(request: Request) Response
        +serve()
        +shutdown()
    }

    SimClock <|.. DeterministicClock
    SimClock <|.. RealtimeClock
    StreamScheduler --> SensorAdapter
    StreamScheduler --> LatencyModel
    StreamScheduler --> StreamBuffer
    ActionScheduler --> ActionBuffer
    ActionScheduler --> ActionAdapter
    AsyncEpisodeRuntime --> SimClock
    AsyncEpisodeRuntime --> StreamScheduler
    AsyncEpisodeRuntime --> ActionScheduler
    AsyncEpisodeRuntime --> StreamBuffer
    AsyncEpisodeRuntime --> ActionBuffer
    AsyncSimServer --> AsyncEpisodeRuntime
```

## 4. UML：一次异步评测时序

```mermaid
sequenceDiagram
    participant P as Policy
    participant M as ManiMux
    participant C as AsyncSimClient
    participant S as AsyncSimServer
    participant R as AsyncEpisodeRuntime
    participant B as StreamBuffers
    participant T as TaskEnv

    P->>M: subscribe([proprio, camera.front.rgb])
    M->>C: subscribe(streams)
    C->>S: subscribe(request)
    S->>R: register streams
    R-->>S: subscription info
    S-->>C: subscription ack
    C-->>M: subscription ack

    loop simulator ticks
        R->>R: clock.tick()
        R->>T: physics step
        R->>R: sensor scheduler due?
        R->>T: capture raw modality
        R->>B: push(packet with available_ts)
    end

    P->>M: get_latest(proprio)
    M->>C: get_latest(proprio)
    C->>S: poll request
    S->>B: latest available packet
    B-->>S: StreamPacket(seq, timestamps)
    S-->>C: packet
    C-->>M: packet
    M-->>P: packet + age metadata

    P->>M: submit_action(action)
    M->>C: submit_action(ActionPacket)
    C->>S: action request
    S->>R: enqueue action
    R-->>S: ActionAck
    S-->>C: ActionAck
    C-->>M: ActionAck

    loop next simulator ticks
        R->>R: action scheduler checks apply_after
        R->>T: apply action or hold previous action
        R->>T: reward/done check
        R->>B: record stream metrics
    end
```

## 5. UML：episode 状态机

```mermaid
stateDiagram-v2
    [*] --> Created
    Created --> Resetting: reset(seed)
    Resetting --> Ready: scene and buffers ready
    Ready --> Running: start / first tick
    Running --> Running: physics tick
    Running --> Running: sensor packet produced
    Running --> Running: action submitted
    Running --> SafeHold: client disconnected
    SafeHold --> Running: client reconnected
    Running --> Succeeded: task success
    Running --> Failed: task failure or timeout
    Running --> Resetting: reset()
    Succeeded --> Finished: flush metrics
    Failed --> Finished: flush metrics
    SafeHold --> Finished: shutdown
    Finished --> Resetting: next episode
    Finished --> [*]: close
```

状态约束：

- `Resetting` 阶段不能接收旧 episode 的 action。
- `Ready` 阶段可以订阅 stream，但不能读取未产生的数据。
- `Running` 阶段 simulator loop 不得因为客户端请求阻塞。
- `SafeHold` 阶段只允许执行预先配置的安全保持动作。
- `Succeeded` 和 `Failed` 阶段不再接受新的有效 action，但必须完成最终 stream 和 metrics flush。

## 6. 推荐实现顺序和提交拆分

建议按以下顺序提交，每一步都保持可运行：

1. `[AsyncRuntime] feat: add packet schema and clocks`
   - `clock.py`、`packet.py`、schema 校验和 CPU 单元测试。

2. `[AsyncRuntime] feat: add stream and action buffers`
   - buffer 查询语义、overflow、action hold/expire 和 reset 测试。

3. `[AsyncRuntime] feat: add latency and scheduler`
   - fixed delay、jitter、drop、rate scheduler 和 metrics。

4. `[Adapter] feat: add RoboDojo async adapters`
   - sensor、action、task、render adapters；不改同步入口行为。

5. `[Runtime] feat: add async episode runtime`
   - simulator loop、zero-delay profile 和单 episode rollout。

6. `[scripts] feat: add AsyncSim server and client`
   - WebSocket/msgpack API、health、reset、reconnect 和安全退出。

7. `[ManiMux] feat: add async observation and action adapter`
   - ManiMux interface、legacy policy compatibility 和 audit log。

8. `[Benchmark] feat: add async evaluation runner`
   - profile sweep、统一结果 schema、summary 和 replay。

每个提交都应包含对应的最小测试；不要把异步核心、Isaac Sim 适配和策略兼容层合并成一个不可回滚的大提交。
