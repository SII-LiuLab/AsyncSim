# AsynSim — RoboDojo 异步评测方案

## Git 发布边界

- 按用户 2026-10-25 的最新授权，本仓库仅向 `SII-LiuLab/AsyncSim` 的 `yiyang` 分支发布更新。
- 禁止推送 `main`、`master`、其他分支或标签；禁止强推、改写远程历史及删除远程分支。
- `yiyang` 的后续更新使用普通快进推送。提交前检查工作区、子模块和测试，推送后核对远程提交。
- ManiMux 子模块仅允许向 `Melatonin-Amos/manimux` fork 的 `asyncsim-yiyang` 分支普通快进推送；`SII-LiuLab/manimux` 保持只读远程。先验证 fork 分支可获取，再更新父仓库的子模块 URL 和提交引用。其他子模块保持只读远程。

## 周报归档约定

- 所有汇报周报统一写入 `weekly_report/`，不得写入 `docs/` 或项目根目录。
- 每周使用日期目录归档，格式为 `weekly_report/M.D/`，例如 `weekly_report/9.29/`。
- HTML 周报文件名使用 `weekly_report_YYYY-MM-DD.html`，例如 `weekly_report_2026-09-29.html`。
- 周报内容以“本周完成了什么”和“本周发现了什么”为主；实验数据、证据路径和后续计划作为支撑。

## 模型适配代码边界契约

本契约适用于将已有 policy 接入 `RoboDojo → AsyncSim → ManiMux → Policy Backend` 的工作，适用于所有模型，不以某个模型的历史参数、调用方式或动作表示作为通用默认值。以下路径均相对 AsyncSim 仓库根目录。

**普通模型适配默认只在 ManiMux 的适配组件中增加模型专属逻辑，配套修改配置、轻量启动入口、测试和文档。`RoboDojo/` 与 `manimux/XPolicyLab/` 源码保持冻结。公共平台代码仅允许有明确依据的最小通用接口扩展。** 本文其他章节的早期架构示例和目录建议不构成扩大模型适配范围的授权。

### 各层职责

| 部分 | 负责的能力 | 模型适配边界 |
| --- | --- | --- |
| RoboDojo | 任务、场景、机器人、物理仿真、原始观测采集、reward 和 success 判定 | 复用已有能力，不为接入模型修改任务或成功条件 |
| AsyncSim | 仿真持续推进、异步传感器流、延迟/抖动/丢帧、观测可见性、命令应用/保持/过期及指标 | 提供模型无关的环境接口，不加载模型或维护模型内部历史 |
| ManiMux runtime | episode 生命周期、观测读取时机、推理调度、chunk 交接和动作时间线 | 承接原部署循环的通用编排，通过通用接口调用适配组件 |
| 模型适配组件 | 观测映射、必要的历史传递与暂存、请求准备、模型调用契约、动作表示和机器人语义转换 | 模型专属逻辑集中管理，不重写已有模型算法 |
| Policy worker / 客户端 | 进程隔离、服务通信、请求响应、能力和身份校验、连接生命周期 | 网络调用在 worker/client 侧执行，复用既有协议和资源管理 |
| Executor / 机器人接口 | 控制命令生成、执行限制、平滑和实际下发 | 不承担模型预处理、推理或历史管理 |
| Policy Backend | 模型加载、模型预处理、归一化、内部记忆、采样与推理 | 保持已选模型的算法及输入输出契约 |
| 记录与评测 | 配置、观测选择、推理、命令、实际执行及任务结果证据 | 区分预测动作、已提交命令和实际执行 |

原 policy 的 `deploy.py` 或同等客户端循环是行为契约的来源。接入前必须检查其观测更新、推理、动作执行及 reset/结束顺序；新链路绕过该循环时，明确由 ManiMux runtime、适配组件和客户端分别承接哪些职责，不得遗漏模型特有的历史更新或生命周期处理。

### 默认允许新增和修改的目录

| 分类 | 路径 | 允许的内容 |
| --- | --- | --- |
| 主要扩展区 | `manimux/manimux/policy_adapter/<模型或动作契约>/` | 观测映射、历史传递与暂存、请求准备、动作解码、坐标转换、调用已有 FK/IK；简单适配也可沿用该目录现有的单文件组织方式 |
| 客户端扩展区 | `manimux/manimux/policies/<已有backend>/` | 必要的客户端薄包装，复用已有通信与协议，实现模型调用顺序和会话管理 |
| 模型配置 | `manimux/manimux/configs/policy/` | checkpoint、模型部署参数和身份信息 |
| 实验配置 | `manimux/manimux/configs/experiments/` | 模型、adapter、观测流、推理策略和执行器的组合 |
| 本地配置示例 | `manimux/manimux/configs/local/` | 路径和服务地址模板；不覆盖用户已有私有配置 |
| 异步实验配置 | `async_config/profiles/` | 传感器频率、延迟、抖动、丢帧和缓存参数 |
| 轻量启动入口 | `manimux/manimux/servers/` | 读取配置、检查资产、启动已有 backend 服务 |
| 验证和说明 | 对应仓库的 `tests/`、`docs/` | 接口测试、回归测试、运行说明和验证报告；仍遵守冻结目录及周报归档约定 |

客户端扩展区不是每个模型都必须新增文件。先复用已有客户端；确有调用契约差异时才增加薄包装。不得因此增加一套模型专属传输协议、worker 或推理服务。优先顺序为：配置已有组件 → 复用或扩展已有 adapter → 新增适配组件 → 扩展必要的通用接口。

### 冻结范围

普通模型适配任务中，不得修改下列范围，也不得在其中新增本项目的适配代码：

| 范围 | 限制 |
| --- | --- |
| `RoboDojo/**` | 不改任务、reward/success、场景、机器人控制、观测采集或原评测循环来迁就模型 |
| `manimux/XPolicyLab/**` | 不改模型 `model.py`、`deploy.py`、历史实现、网络、归一化、采样器及共享服务端来迁就 ManiMux |
| 其他上游模型或框架源码目录 | 不打隐式兼容补丁，不移动实现，不另复制一份模型源码 |
| checkpoint、数据集和已有实验产物 | 不修改或覆盖其内容，不将生成资产混入适配提交 |

若任务本身是开发新模型、修复上游模型、增加新机器人或修改仿真能力，应作为独立变更明确列出，不能混入普通模型适配。复用原始采集和模型实现不意味着可以修改冻结目录或绕过已有接口。

### 公共平台代码的修改条件

公共平台代码不是模型专属逻辑的存放位置。以下部分默认复用，仅在已有扩展点确实不足时允许做最小通用修改：

| 公共部分 | 可以接受的修改 | 不允许的修改 |
| --- | --- | --- |
| `manimux/manimux/policy_adapter/base.py` | 增加通用、默认无操作的通知或能力接口 | 增加特定模型的专属字段或分支 |
| `manimux/manimux/runtime/asyncsim.py` | 调用通用 adapter hook，交付观测、执行事件和生命周期通知 | 内嵌模型专属历史规则、预处理、RPC 顺序或动作解码 |
| `manimux/manimux/policies/worker.py`、公共类型和协议 | 补齐实际调用链证明缺失的通用传递能力 | 为模型方便而重做队列、绕过进程边界或塞入模型特有状态 |
| 公共客户端、codec | 修复或补齐既有协议的通用能力 | 加入模型专属归一化、相机名称、关节顺序或采样逻辑 |
| inference、timeline、executor | 独立定义并验证的通用调度或控制能力 | 为某模型静默改变其他模型的 chunk、时间或执行语义 |

修改公共代码必须同时满足：

1. 已检查现有配置、插件、adapter 和公开方法，确认无法完成。
2. 明确说明缺失的通用能力及其调用者。
3. 保持其他模型的默认行为。
4. 给出实际接口测试和相关回归验证。
5. 将具体文件和行为变更写入实施计划。

不预先承诺“只加一个 adapter 就一定足够”，也不默认修改客户端、worker、类型系统和服务端整条链路。

### AsyncSim 核心的扩展边界

AsyncSim 核心默认不因新增模型而修改。如果模型需要现有 AsyncSim 尚未暴露的环境能力，例如相机标定、额外状态流或命令应用事件，可以单独增加通用能力；相关改动应局限于 `async_runtime/`、`async_server/`、`async_client/` 的对应接口。

这类修改不得包含模型名称判断、模型历史缓存、推理逻辑、chunk 拼接或模型动作解码。能够通过现有 stream extractor、profile 或客户端包装完成时，不扩展核心协议。按当前控制契约，模型动作在 ManiMux 中转换为 canonical joint 命令；新增命令空间应作为独立协议扩展处理。

### 新增逻辑和文件的限制

- 模型专属逻辑集中在对应适配组件，不能散落到主循环、公共工具和多个配置加载器中。
- 接入前核对观测格式、状态来源、夹爪含义、动作单位/坐标系/增量锚点、历史采样基准、动作周期、预测与执行长度、会话和采样能力；维度相同不代表语义相同。
- 适配器可以缓存待发送观测，但模型内部历史、记忆和推理算法继续由 backend 负责。只有确认状态更新的副作用和读取方式后，才能采用缓存、补发或批量传递。
- 策略观测只能来自 AsyncSim 已可见的流。保留源帧身份、采集/可用/读取时间；不得用后到达的帧回填过去不可见的观测，也不得把多环境 batch 当作时间历史。
- RPC 在 worker/client 侧执行，长时间模型调用不能阻塞控制主循环；跨进程数据必须显式传递，不能假设共享 adapter 实例。
- 模型预处理、输出还原和机器人动作转换各自只有一个明确执行位置；不得重复归一化恢复、增量累加或套用其他模型的坐标变换。
- 启动脚本只能配置和启动已有服务，不能承载模型加载算法、网络实现或第二套推理服务。
- 不为接入模型创建新的注册系统、配置系统或平行评测主循环。
- 模型需要新机器人能力时，先单独完成 embodiment/运动学扩展，再由 adapter 使用。
- 不通过复制上游源码或改写导入路径去借用另一份模型实现来绕过目录边界；正常配置所选 backend 的安装和启动环境应保持明确。
- 不修改与本任务无关的配置、已有部署、私有文件或子模块指针。
- 有状态调用超时后不得默认无副作用重试；明确 reset、正常结束、异常退出和断线行为，避免旧会话的观测、历史、动作或响应进入新会话。
- 不得通过关闭身份校验、能力检查、静默降级或返回假动作让接入“跑通”。静态检查、假模型联调、真实模型 forward 和任务成功分别报告。

### 实施清单和交付要求

实施前，将拟修改文件逐项标为“适配组件”“配套配置”“通用接口扩展”或“超出适配范围”，并说明理由。任何落在冻结目录或公共平台中的修改，都不能仅以“让模型跑起来”为依据；超出普通适配范围的工作必须独立界定。

验证应从实际配置加载和公开接口开始，逐级覆盖数据映射、调用顺序、历史与生命周期、真实通信、模型 forward 和仿真闭环。交付时说明复用了什么、修改了什么、接口语义是否保持、验证了哪些层，以及仍需 checkpoint、技能资产或仿真环境确认的部分。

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

AsynSim 自有异步环境模块、测试和配置均放在项目根目录。模型适配的新增文件位置和修改范围遵循前文“模型适配代码边界契约”；普通模型接入不修改 `RoboDojo/` 源文件，确需修改上游实现时必须作为独立变更界定。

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
