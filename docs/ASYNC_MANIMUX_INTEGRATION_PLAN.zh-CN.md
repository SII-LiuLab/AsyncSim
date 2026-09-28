# AsyncSim 与 ManiMux 对接计划

**文档日期：** 2026-09-28  
**适用仓库：** AsyncSim、`manimux/` submodule  
**状态：** 实施中（阶段 0–4 与阶段 5 部分能力已提交；阶段 6 离线路径已验证，真实 rollout 待验收）

## 1. 背景与当前状态

当前 AsyncSim 已经能够把 RoboDojo/Isaac Sim 包装成独立的异步仿真服务，但策略侧仍然主要使用根目录自实现的 `async_mux/`：

```text
RoboDojo / Isaac Sim
        │
        ▼
AsyncSim WebSocket Server
        │
        ▼
async_mux/ + AsyncSimClient
        │
        ▼
RoboDojo/XPolicyLab WsModelClient
```

根目录的 `async_mux/` 是一个 ManiMux-facing 兼容层，不是对 `manimux/` Python runtime 的直接调用。当前仓库中没有根目录代码直接导入 `manimux` 包。

ManiMux 已经具备以下能力：

- `PolicyWorkerClient` 和 XPolicyLab WebSocket backend：模型加载、推理和 capability handshake；
- `PolicyAdapter`：观测编码、动作解码、IK 或坐标转换；
- `InferenceStrategy`：普通 chunk、RTC、ACT temporal ensemble、AAC、PAINT、DVAC 等推理调度；
- `ActionTimeline`：chunk 的时间对齐、裁剪、blend、替换和 hold；
- `DirectExecutor`、`SmoothExecutor`、`MPCExecutor`：动作执行、平滑和约束处理。

因此，对接目标不是把 ManiMux 的逻辑复制到 `async_mux/`，而是让 AsyncSim 成为 ManiMux 的一种仿真本体和异步传感器后端。

## 2. 对接目标

目标架构如下：

```text
┌──────────────────────── RoboDojo / AsyncSim 进程 ────────────────────────┐
│ Isaac Sim                                                               │
│ RoboDojo TaskEnv / reward / done                                        │
│ AsyncEpisodeRuntime                                                     │
│ Sensor scheduler / latency / jitter / drop / buffer                     │
│ AsyncSim WebSocket Server                                               │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │ WebSocket + msgpack
                                   ▼
┌──────────────────────────── ManiMux 进程 ───────────────────────────────┐
│ AsyncSimSensor / AsyncSimRobot adapter                                 │
│ ManiMux observation builder                                             │
│ PolicyAdapter                                                           │
│ PolicyWorkerClient + XPolicyLab backend                                │
│ InferenceStrategy                                                       │
│ ActionTimeline                                                          │
│ Executor / SafetyGuard                                                  │
│ AsyncSim command sink                                                   │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │ WebSocket
                                   ▼
                         XPolicyLab policy server
```

职责必须按以下边界划分：

| 能力 | 负责方 |
| --- | --- |
| Isaac Sim physics、RoboDojo task、reward、done | RoboDojo + AsyncSim |
| 每条观测流的采样率、延迟、抖动、丢帧、buffer | AsyncSim |
| 策略模型加载、推理、XPolicyLab 协议 | ManiMux + XPolicyLab |
| 策略观测编码和动作语义转换 | ManiMux `PolicyAdapter` |
| action chunk 拼接、trim、blend、替换、hold | ManiMux `InferenceStrategy` + `ActionTimeline` |
| 平滑、限速、加速度和安全检查 | ManiMux `Executor` + `SafetyGuard` |
| canonical joint command 的执行和 RoboDojo 低层映射 | AsyncSim |
| 任务最终结果 | RoboDojo task/reward 状态 |

**唯一原则：** action timeline 只能由 ManiMux 持有。AsyncSim 不再对 ManiMux 输出的 canonical trajectory 做第二次 chunk 拼接。

## 3. 关键设计决策

### 3.1 新建独立 `AsyncSimRuntime`

可以，而且本计划采用这一方案：在 ManiMux 中新增独立的 `AsyncSimRuntime`，不修改 `EdgeRuntime` 的运行逻辑，也不把 `EdgeRuntime` 作为 AsyncSim 的父类或入口。

`EdgeRuntime` 当前同时拥有真实机器人、真实传感器、policy worker、Viewer、录制器和本地控制循环。直接复用其完整运行循环会带来以下问题：

- Isaac Sim 主线程和 ManiMux 控制线程的所有权冲突；
- ManiMux 的真实机器人初始化逻辑与 RoboDojo 环境重复；
- 真实硬件时钟和 AsyncSim 仿真时钟混用；
- AsyncSim 与 ManiMux 同时执行动作拼接或插值。

`AsyncSimRuntime` 直接组合现有 ManiMux 组件，而不是继承或修改 `EdgeRuntime`：

```text
AsyncSimRuntime
  ├── AsyncSimRobot / AsyncSimSensor
  ├── PolicyWorkerClient
  ├── PolicyAdapter
  ├── InferenceStrategy
  ├── ActionTimeline
  ├── Executor / SafetyGuard
  └── AsyncSim command sink
```

只有当两个 runtime 确实存在重复且稳定的无硬件逻辑时，才抽取小型公共模块，例如 policy response 校验、plan metadata 或通用 recorder helper。不得为了复用而改造 `EdgeRuntime` 的生命周期和真实硬件路径。

### 3.2 ManiMux 输出 canonical joint command

主路径统一使用：

```text
model raw action
  -> ManiMux PolicyAdapter
  -> joint_position ActionChunk
  -> ManiMux ActionTimeline
  -> ManiMux Executor / SafetyGuard
  -> one RobotCommand
  -> AsyncSim
```

如果策略输出 EE pose，IK 和坐标转换应由 ManiMux 的 policy adapter 完成。AsyncSim 不应再次执行 `solve_ik()`。

如果某个 RoboDojo 策略只能使用 RoboDojo 特定的动作格式，则新增 ManiMux 专用 adapter，而不是把该逻辑重新放回 AsyncSim 的动作接收路径。

### 3.3 AsyncSim 保留仿真时间，ManiMux 使用控制器时间

两套时间不能隐式混用：

- AsyncSim：`sim_ts`、`capture_ts`、`available_ts`；
- ManiMux：`monotonic_ns`、`observation_time_ns`、`deadline_ns`、`ActionTimeline` 时间戳。

第一阶段支持 realtime 模式，通过明确的 `TimeBridge` 把二者映射。第二阶段再支持 deterministic replay，并允许 ManiMux 控制核心注入可复现时钟。

## 4. AsyncSim 需要修改的内容

### 4.1 增加 ManiMux-facing canonical 类型适配

新增建议模块：

```text
async_server/manimux_protocol.py       # canonical command / observation schema
async_server/manimux_snapshot.py       # 原子观测快照读取
async_runtime/canonical_command.py     # joint_position command 定义
async_runtime/time_bridge.py            # sim_ts 与 monotonic_ns 映射
```

其中 command 至少包含：

```python
{
    "episode_id": "...",
    "command_seq": 12,
    "issued_sim_ts": 3.240,
    "apply_after_sim_ts": 3.244,
    "expires_at_sim_ts": 3.500,
    "plan_id": "...",
    "action_space": "joint_position",
    "groups": {
        "left_arm": [...],
        "right_arm": [...]
    }
}
```

这里的组名和长度由实验的 `robot.group_dims` 与 AsyncSim 的本体布局共同约定，
不是固定四组。ManiMux 的双臂示例采用每臂一个 group，臂关节后接该臂夹爪；
具体 RoboDojo `dual_x5` 的维度、顺序、夹爪单位和控制字段须在阶段 4
通过实际 `ControlManager` 映射核对，在核对前不得声称该示例可以驱动仿真。

需要校验：episode、sequence、group 集合、维度、有限数值、时间戳和 action space。

### 4.2 增加原子 observation snapshot 接口

当前 `async_mux.ObservationMux` 会对每个 stream 分别调用 `get_latest()`。对接 ManiMux 后，AsyncSim 应提供一次请求返回同一个读取时刻的多流快照，避免多个 RPC 之间仿真时间继续推进。

建议新增协议操作：

```text
read_snapshot
```

请求包含：

```python
{
    "streams": [...],
    "sim_ts": optional,
    "fallback": {...}
}
```

响应保留每个 packet 的：

- `stream`；
- `seq`；
- `capture_ts`；
- `available_ts`；
- `payload`；
- `age_s`；
- fallback 或 missing 状态。

`poll()` 和 `get_latest()` 继续保留，供调试、回放和兼容旧客户端使用。

### 4.3 增加 canonical command 接口

当前 `submit_action` 主要接收 RoboDojo/XPolicyLab 风格的 `env_actions`，例如：

```python
{"env_actions": {0: [{"target": ...}]}}
```

该格式应保留为 legacy path，但新增：

```text
submit_command
```

AsyncSim 收到 canonical command 后只负责：

1. 按 `apply_after_sim_ts` 放入 command buffer；
2. 在 physics tick 应用到 RoboDojo；
3. 对没有新 command 的 tick 执行 hold；
4. 对过期 command 丢弃并进入明确的 safe-hold 或失败状态；
5. 把 joint command 映射到 RoboDojo `ControlManager`。

需要增加 command ack，包括：

```text
accepted
duplicate
stale
expired
episode_mismatch
group_mismatch
invalid_action_space
```

### 4.4 修改 RoboDojo 动作适配层

当前路径是：

```text
async_mux action
  -> ActionPacket
  -> RoboDojoActionConverter
  -> convert_policy_action()
  -> IK / gripper mapping / interpolation
  -> ActionAdapter
```

新主路径应改为：

```text
ManiMux RobotCommand
  -> AsyncSim canonical command receiver
  -> joint position validation
  -> RoboDojo low-level control / physics tick
```

具体修改：

- `async_runtime/adapters/action_adapter.py` 增加 canonical joint command 入口；
- 保留 `RoboDojoActionConverter` 作为 legacy policy-action 兼容路径；
- canonical 路径禁止再次调用 `env.convert_policy_action()`；
- RoboDojo 的底层 `MetaControl`、缺省控制字段补全和 physics tick 仍由 AsyncSim 负责；
- 如果需要插值，必须明确它是低层控制插值，不能改变 ManiMux 已确定的 plan 边界。

### 4.5 增加 AsyncSim 侧时间桥和 metrics

增加以下 metrics：

- AsyncSim packet 的 capture-to-available latency；
- ManiMux command 的 issued-to-applied latency；
- command 被 trim、stale、expired、duplicate 的数量；
- `plan_id`、`command_seq` 与实际 RoboDojo action step 的对应关系；
- sim time 与 wall/monotonic time 的映射误差。

最终 `_async_metrics.json` 应能够同时关联：

```text
ManiMux request_seq / plan_id
AsyncSim command_seq
RoboDojo action_count
```

### 4.6 修改协议客户端和服务端

涉及文件：

- `async_server/protocol.py`：增加 `read_snapshot`、`submit_command`；
- `async_server/server.py`：增加 session、episode 和 command 校验；
- `async_client/client.py`：增加对应客户端方法；
- `async_server/transport.py`：继续使用现有 WebSocket + msgpack，不引入第二种传输；
- `async_server/session.py`：增加 command sequence 和 request 幂等处理。

## 5. ManiMux 需要修改的内容

### 5.1 增加 AsyncSim embodiment adapter

新增建议目录：

```text
manimux/manimux/embodiments/asyncsim/
  __init__.py
  client.py       # AsyncSim WebSocket/msgpack client
  robot.py        # AsyncSimRobot，实现 RobotBase
  sensor.py       # AsyncSimSensor，实现 SensorBase
  clock.py        # sim time / monotonic time bridge
  config.py       # AsyncSim 配置解析与契约校验
```

`RobotBase` 当前负责真实 arm/controller/kinematics 装配，不适合让仿真代理直接继承。
`AsyncSimRobot` 在独立 runtime 中提供兼容的结构接口，至少实现：

```python
connect()
get_state() -> RobotState
send_command(command: RobotCommand)
home()
stop()
close()
```

`AsyncSimSensor` 至少实现：

```python
start()
read() -> SensorFrame | dict[str, SensorFrame]
close()
```

这些 adapter 只能通过 AsyncSim 协议工作，不能导入 RoboDojo 的 `env`、`ObsManager` 或 `ControlManager`。

### 5.2 新建独立 `AsyncSimRuntime`

新增：

```text
manimux/manimux/runtime/asyncsim.py
```

该 runtime 负责 AsyncSim 模式的完整控制循环：

```text
AsyncSimRuntime
  ├── PolicyWorkerClient
  ├── PolicyAdapter
  ├── InferenceStrategy
  ├── ActionTimeline
  ├── Executor
  └── SafetyGuard
```

它可以参考并复用 `EdgeRuntime` 中已经验证过的控制语义，但通过依赖注入使用 AsyncSim adapter。`EdgeRuntime` 保持原有真实机器人路径，不增加 `asyncsim` 分支。

`AsyncSimRuntime` 必须保留现有 ManiMux 的：

- stale response 检查；
- deadline 检查；
- plan age 检查；
- chunk trim；
- blend；
- action start mode；
- hold 和 pause 行为；
- policy capability 校验；
- decode process 和独立 group decoding。

`AsyncSimRuntime` 不应依赖真实机器人、真实相机、Viewer 或硬件专用 recovery API。它的 episode 生命周期由 AsyncSim server 的 `reset`、`health`、`submit_command`、`safe_hold` 和 `get_result` 驱动。

### 5.3 复用现有 ManiMux 策略链路

AsyncSim 模式必须直接使用：

- `manimux.policies.worker.PolicyWorkerClient`；
- `manimux.policies.xpolicylab.client.XPolicyLabWsPolicyModel`；
- `manimux.policy_adapter.build_policy_adapter()`；
- `manimux.runtime.inference.build_inference_strategy()`；
- `manimux.runtime.timeline.ActionTimeline`；
- `manimux.runtime.executors`；
- `manimux.runtime.safety.SafetyGuard`。

不得在 `async_mux/` 中重新实现：

- `get_action()` 循环；
- action chunk 拼接；
- temporal ensemble；
- RTC/AAC/PAINT/DVAC 调度；
- joint/EE action 解码；
- smooth、MPC 或安全限幅。

### 5.4 增加 AsyncSim 配置

在 ManiMux 中新增 AsyncSim experiment 配置，例如：

```yaml
run:
  task: insert_key
  mode: asyncsim
  max_control_steps: 2000

robot:
  type: asyncsim
  group_dims:
    left_arm: 8  # 示例：7 轴 + 1 夹爪，实际配置须与本体核对
    right_arm: 8
  control_hz: 50
  options:
    endpoint: ws://127.0.0.1:18765

sensors:
  - name: asyncsim_streams
    type: asyncsim
    options:
      endpoint: ws://127.0.0.1:18765
      streams:
        - proprio
        - camera.cam_head.rgb
        - camera.cam_left_wrist.rgb
        - camera.cam_right_wrist.rgb

policy:
  worker: xpolicylab_ws
  adapter:
    type: manimux.policy_adapter.joint:JointAdapter
  action_dt_s: 0.02
  horizon_policy_steps: 50
  options:
    server: ws://127.0.0.1:18766

inference:
  algorithm: manimux

executor:
  type: direct
```

实际字段应与 ManiMux 当前严格配置解析器保持一致，不应绕过现有配置校验。
上述 YAML 是目标契约草案，不是当前配置加载器已经支持的可执行实验。

### 5.5 记录统一运行产物

ManiMux 运行目录需要保存：

- resolved ManiMux config；
- AsyncSim endpoint、profile hash 和 episode id；
- ManiMux policy backend metadata；
- inference request/response 时间；
- canonical action chunk；
- timeline commit、trim、blend 结果；
- AsyncSim command ack；
- AsyncSim metrics 和 RoboDojo result。

AsyncSim 原有 `_result.json`、`_async_metrics.json`、`_audit.json` 和 packet index 继续保留，统一 manifest 负责关联两边产物。

## 6. `async_mux/` 的迁移策略

### 6.1 保留的部分

`async_mux/` 中以下内容仍有价值，但角色应变成协议兼容和测试工具：

- `backend.py`：可以演化为 AsyncSim backend protocol；
- `audit.py`：保留 AsyncSim stream 选帧和 command ack 审计；
- `observation_mux.py`：可提取为 AsyncSim snapshot/fallback helper；
- `action_mux.py`：改为 legacy client，不再拥有 action timeline。

### 6.2 逐步废弃的部分

以下代码不再作为主评测路径：

- `async_mux/legacy_adapter.py` 中的 `LegacyPolicyAdapter`；
- `async_benchmark/executor.py` 中直接调用 `update_obs()` / `get_action()` 的循环；
- `RoboDojoActionConverter` 在 canonical joint command 路径中的使用。

建议增加显式入口：

```text
--controller manimux       # 新主路径
--controller legacy        # 过渡兼容路径
```

在 ManiMux 主路径完成 zero-delay、fixed-delay 和结果对比后，再删除 legacy benchmark executor 的默认使用方式。

## 7. 分阶段实施顺序

### 阶段 0：契约冻结

交付内容：

- canonical `RobotState`、`SensorFrame`、`RobotCommand` 定义；
- group name、维度、action space 和时间语义；
- AsyncSim 与 ManiMux/XPolicyLab 版本记录方式；
- legacy path 和新 path 的边界。

具体 wire 契约（阶段 1 的实现依据）：

- 保持现有 WebSocket/msgpack `v1` 请求信封，新增 `read_snapshot` 和
  `submit_command` 两个操作；未知协议版本仍拒绝。`submit_action` 与
  `async_mux` 仍为独立的 legacy 入口，新入口不能暗中走策略动作转换。
- `read_snapshot` 在 simulator owner loop 的一次命令中锁定 `sim_ts`，
  返回 `{episode_id, sim_ts, clock_anchor, packets}`；`clock_anchor` 始终
  记录当前 `(sim_ts, monotonic_ns)`，历史读取不能把过去的 `sim_ts` 与
  当前 monotonic 时间误配。其中 `packets` 按请求流名映射
  到 `{packet, age_s, status}`。`status` 为 `available` 或 `missing`；
  packet 保留原有 `seq/capture_ts/available_ts/payload`。未来 fallback
  选择由 controller 明确指定，不能伪造新的 capture 时间。
- `submit_command` 接收单个绝对 `joint_position` 目标，`groups` 严格等于
  预配置的组集合且各维度、有限数值匹配。每个 physics tick 至多应用一个
  已到期命令；未收到新命令时保持最近有效目标，不在 AsyncSim 做轨迹拼接。
  `command_seq` 在 episode 内递增，同 seq 同内容重复返回 `duplicate`，
  同 seq 异内容和更旧 seq 拒绝；过期命令拒绝，已保持命令过期则释放并
  进入 safe-hold。重置清理序列与保持状态。
- `issued_sim_ts/apply_after_sim_ts/expires_at_sim_ts` 只属于仿真时间域；
  `monotonic_ns` 只属于 ManiMux。桥接记录同次 snapshot 的 `(sim_ts,
  monotonic_ns)` 锚点，拒绝跨 episode 映射；不能把 wall clock 当作
  monotonic clock。控制命令必须有有限的过期时间，且
  `issued <= apply_after < expires`。
- `RobotState.groups` 和 `RobotCommand.groups` 为同一组布局的绝对关节
  位置（臂为弧度，夹爪单位按本体契约）；`SensorFrame` 为 RGB uint8
  `H×W×3`，保留 capture 时间和 seq。它们是 ManiMux 内存类型，不把
  numpy 对象或 ManiMux Python 类型直接跨 wire 传输。
- 运行产物记录父仓库、`manimux` gitlink 和 XPolicyLab 版本/提交号及
  wire `v1`；子模块本地提交先保留在本地，未经确认不推送或发布不可达 gitlink。

### 阶段 1：AsyncSim 协议扩展

交付内容：

- `read_snapshot`；
- `submit_command`；
- command ack 和幂等；
- canonical command schema 校验；
- time bridge；
- 单元测试和协议测试。

此阶段不修改 ManiMux runtime，不接真实模型。

### 阶段 2：ManiMux AsyncSim adapter 与独立 runtime

交付内容：

- `AsyncSimRobot`；
- `AsyncSimSensor`；
- 独立 `AsyncSimRuntime`；
- AsyncSim controller 配置；
- fake AsyncSim backend 测试；
- 使用 fake policy 验证 command timeline。

阶段 2 的 `fake_joint.yaml` 是离线合同示例，`state_keys` 与 `group_dims`
均为合成值；独立 runtime 此时只接受注入的 `ActionChunk` 序列，不代表
已有真实策略服务接入。真实 policy worker 与主入口选择属于阶段 3 和阶段 6。

阶段 3 增加独立的 `run_policy()` 路径，并提供 XPolicyLab joint 配置模板；
模板仍为合成布局，模型 checkpoint、相机 key、真实 RoboDojo state/control
映射尚需阶段 4 核实，不能以模板通过 loader 推断真实模型推理已验证。

阶段 4 从 RoboDojo 的 `dual_x5` 实现确认每臂 6 个 arm joints、2 个 mimic
gripper joints；canonical 每臂为 6 个弧度关节位置加 1 个归一化 `[0,1]`
夹爪值，按已命名的 `left_arm/right_arm` target arm 映射。实际夹爪物理量程
取自本体的 `gripper_scale`（X5 配置为 `[-0.01, 0.044]`），不由 ManiMux
猜测。新 `proprio.canonical_joint_state` 读取实测 joint 和 gripper，
原有 `proprio.joint_state` 与 legacy 控制保持原样。真实 Isaac rollout
及匹配 checkpoint 仍需具备仿真运行环境时验证。

2026-09-28 本机首次尝试 `insert_key` 无头 Isaac/AsyncSim 启动时，环境构造在
`RoboDojo/Assets/Robots/x5/curobo.yml` 抛出 `FileNotFoundError`。
随后该文件作为本地未跟踪资产出现；重试发现 mapper 在 RoboDojo 初始化
joint indices 之前读取它们，已改用 X5 配置中的关节名建立布局。
再次启动后，真实 `insert_key` 服务达到 WebSocket ready；reset 后两臂
canonical state 均为 7 维，三个相机流有帧。实测姿态保位命令的 ack 为
`accepted`，`applied_seq=1`，zero-delay 下的 issued-to-applied 为约 8 ms。
注入的保位 fake worker 通过独立 ManiMux runtime 跑了 10 个控制步，
1 个 plan 被接受、0 个被拒、10 条 canonical command 应用；任务仍处于
`running`。这验证了实际仿真的短程控制链路，不是任务完成的 rollout。
该本地资产不在 RoboDojo gitlink 中，换环境仍需确认资源可用。

阶段 5 已实现并离线验证：fixed-delay profile 的 canonical command 延迟、
ManiMux 原有 smooth executor、ACT temporal ensemble，以及 RTC、PAINT、DVAC
的策略请求和 canonical timeline 路径。RTC/PAINT/DVAC 只用声明相应 sampling
capability 的 fake worker 验证，尚未接真实模型采样钩子。AAC 依赖实体机器人
配置；process/independent decoding 需要额外解码进程生命周期，均明确拒绝，
不能仅通过修改实验算法字段启用。真实 `insert_key` 使用 fixed-delay profile
启动后，实测姿态保位命令被接受并应用，issued-to-applied 为约 20 ms，
`expired=0`。尚无固定延迟下匹配 checkpoint 的完整模型 rollout，
阶段 5 尚未全部完成。

### 阶段 3：接入 ManiMux policy pipeline

交付内容：

- `PolicyWorkerClient` 接入；
- XPolicyLab backend 接入；
- `PolicyAdapter` 接入；
- 普通 chunk 策略接入；
- ManiMux `ActionTimeline` 产生 canonical command。

第一阶段只要求 joint action 和 direct executor。

### 阶段 4：接入 RoboDojo 实际执行

交付内容：

- canonical joint command 到 RoboDojo 的映射；
- RoboDojo physics tick 和 hold；
- reward/done/result 关联；
- zero-delay rollout；
- reset、safe-hold、断线恢复。

### 阶段 5：扩展推理策略和执行器

依次接入：

1. fixed-delay profile；
2. smooth executor；
3. RTC；
4. ACT temporal ensemble；
5. AAC、PAINT、DVAC；
6. process action decoding 和独立 group decoding。

每加入一种策略，都必须确认 action 拼接只发生在 ManiMux 一侧。

### 阶段 6：替换 benchmark 主入口

将 `scripts/run_async_benchmark.py` 改为启动或连接 ManiMux `AsyncSimRuntime`，并把 ManiMux run manifest 与 AsyncSim result manifest 合并。

原 `async_mux` 路径保留为回归基线，直到新路径完成相同 seed、相同 checkpoint 的结果对比。

已实现的主入口默认选择 `--controller manimux`，要求 `--experiment` 指向已加载校验的
ManiMux AsyncSim 实验；`--controller legacy` 保留旧路径。新路径逐 seed 启动独立
runtime，连接预先启动的 AsyncSim server，由 ManiMux worker 推理、adapter 解码、
timeline 拼接、executor 发送单条 canonical command。CLI 的 `--profile` 必须
与服务端实际启动时使用的 profile 相同；当前协议只验证实验所需 stream 存在于
本地 profile，服务端未提供 profile hash 握手，因此尚不能自动证明两端配置一致。

每个 run 的 `_manifest.json` 记录父仓库提交、ManiMux/XPolicyLab 提交、实验
配置路径与 SHA-256、wire 版本和 controller；`_manimux_config.json` 保存解析
后的配置。`_audit.json` 关联 request_seq、plan_id、command_seq、command ack
与 snapshot 选择；`_async_metrics.json` 保存 AsyncSim command 的 applied_seq、
last_applied 等指标，并继续生成不含图像 payload 的 packet index。episode 在
控制步数上限前未终止时明确报错，不将未完成 rollout 写成成功结果。

阶段 6 已用 fake policy + fake AsyncSim 的真实 WebSocket/msgpack 通路验证，
也用真实 `insert_key` Isaac 环境做了短程保位控制探针；但没有匹配 checkpoint、
服务端 profile 身份握手或真实 RoboDojo 结果对比。
在这些约束解除前，不满足第 10 节的完成定义。`websockets` 同步客户端已
改用上下文管理连接，离线传输回归不再发出 connect() 弃用警告。

## 8. 测试计划

### AsyncSim 测试

- canonical command schema 校验；
- command sequence、重复 request 和 episode mismatch；
- `read_snapshot` 的多 stream 同时刻语义；
- command apply/hold/expire；
- RoboDojo joint command 映射；
- 不重复执行 IK；
- physics 无 action 时继续推进；
- disconnect 后 safe-hold；
- sim time 与 controller time 映射；
- packet、command、RoboDojo action_count 的关联。

### ManiMux 测试

- AsyncSim sensor 到 `SensorFrame` 的转换；
- AsyncSim robot 到 `RobotState` 的转换；
- `RobotCommand` 到 `submit_command` 的转换；
- group dimension 和 action space 校验；
- timeline trim/blend/replace/hold；
- policy worker deadline 和 stale response；
- XPolicyLab capability mismatch；
- 普通 chunk、RTC、ACT 等策略的 canonical output；
- AsyncSim 断线、reset 和 safe-hold。

### 端到端测试

至少完成：

1. fake policy + fake AsyncSim；
2. zero-delay RoboDojo rollout；
3. fixed-delay RoboDojo rollout；
4. `insert_key`；
5. `match_and_pick_from_conveyor`；
6. sync、zero-delay async、delayed async 的同 seed 对比；
7. packet index、ManiMux timeline audit 和 AsyncSim command log 回放一致性检查。

## 9. 风险和处理方式

### 时间域不一致

风险：ManiMux 以 wall/monotonic time 判断 deadline，AsyncSim 以 sim time 判断 action apply。  
处理：所有 command 同时携带两套时间或通过明确的 `TimeBridge` 转换；禁止用字符串或隐式当前时间替代。

### 双重动作拼接

风险：ManiMux `ActionTimeline`、AsyncSim `ActionBuffer` 和 RoboDojo `ControlManager` 同时修改 action chunk。  
处理：ManiMux 只负责 plan/chunk/timeline；AsyncSim 只负责 command 的接收、保持和低层控制执行。

### 重复 IK 或动作语义转换

风险：ManiMux 已将 EE pose 转成 joint，AsyncSim 再次把它当 EE pose 处理。  
处理：canonical `action_space=joint_position` 强制校验；canonical 路径禁止调用 `convert_policy_action()`。

### 模型进程依赖污染 Isaac 环境

风险：把模型依赖或完整 ManiMux runtime 装进 RoboDojo/Isaac 环境。  
处理：ManiMux controller 独立进程；XPolicyLab 继续使用自己的环境；AsyncSim 只依赖 wire protocol。

### 版本漂移

风险：AsyncSim、ManiMux 和 XPolicyLab 的 protocol 或 action contract 不一致。  
处理：manifest 保存三者 commit、protocol version、profile hash、policy backend metadata，并在连接时做 capability/contract handshake。

## 10. 完成定义

只有满足以下条件，才认为对接完成：

- 模型推理通过 ManiMux `PolicyWorkerClient` 和 XPolicyLab backend 完成；
- action decode 通过 ManiMux `PolicyAdapter` 完成；
- action chunk 拼接、trim、blend、hold 通过 ManiMux `ActionTimeline` 完成；
- AsyncSim 不再对 canonical command 做二次 chunk 拼接或 IK；
- AsyncSim 仍然独立持有 Isaac Sim 和 RoboDojo task；
- AsyncSim 支持原子多流观测读取和 canonical command 接收；
- zero-delay 和 delayed profile 均能运行；
- reset、过期动作、策略超时和断线都能进入明确状态；
- 结果中能关联 ManiMux `request_seq/plan_id`、AsyncSim `command_seq` 和 RoboDojo `action_count`；
- 原始 RoboDojo 同步评测和旧 AsyncSim 兼容路径仍可回归验证；
- 至少完成 `insert_key` 和 `match_and_pick_from_conveyor` 的端到端评测。

## 11. 首批实施文件清单

### AsyncSim

```text
async_server/protocol.py
async_server/server.py
async_server/session.py
async_client/client.py
async_server/manimux_protocol.py          # 新增
async_server/manimux_snapshot.py          # 新增
async_runtime/canonical_command.py        # 新增
async_runtime/time_bridge.py              # 新增
async_runtime/action_buffer.py
async_runtime/adapters/action_adapter.py
async_benchmark/executor.py
scripts/run_async_benchmark.py
tests/test_async_server.py
tests/test_async_mux.py
tests/test_robodojo_adapters.py
```

### ManiMux

```text
manimux/manimux/embodiments/asyncsim/__init__.py       # 新增
manimux/manimux/embodiments/asyncsim/client.py         # 新增
manimux/manimux/embodiments/asyncsim/robot.py          # 新增
manimux/manimux/embodiments/asyncsim/sensor.py         # 新增
manimux/manimux/embodiments/asyncsim/clock.py          # 新增
manimux/manimux/embodiments/asyncsim/config.py         # 新增
manimux/manimux/runtime/asyncsim.py                    # 新增独立 runtime
manimux/manimux/runtime/timeline.py                    # 必要时增加 command sink hook
manimux/manimux/types.py                               # 必要时扩展时间/command metadata
manimux/manimux/configs/experiments/asyncsim/*.yaml    # 新增
manimux/tests/                                         # 新增 adapter/runtime tests
```

上述文件名是实施建议。实施顺序应为：先实现协议和 adapter，再实现独立 `AsyncSimRuntime`，最后接入 XPolicyLab 和 RoboDojo。`EdgeRuntime` 不属于本次 AsyncSim 对接的修改目标；只有发现明确的通用代码重复时，才新增独立公共 helper，并通过两套 runtime 的回归测试验证。
