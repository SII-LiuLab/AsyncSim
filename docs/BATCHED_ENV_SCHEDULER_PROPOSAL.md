# AsyncSim 多 Env 调度与控制链：文件级修改计划

状态：最终待实施计划，仅整理文档，尚未修改运行时代码。日期：2026-10-28。

本计划整合前面的职责、独立观测流、批请求和完整控制链讨论。
旧 N env + N policy 服务实现已删除并提交，不恢复该设计。

## 1. 固定边界

- 一个 Isaac 实例、N 个 env、一个共享模型后端。
- 新的环境请求调度层在 AsyncSim，不放到 ManiMux。
- 每个 env 独立维护相机/state 等观测流、控制会话、timeline、IK、插值、安全与评测状态。
- 请求交接期间暂停，转发完成后恢复；不等待模型开始计算或结果返回。
- 模型 batch 输出先按请求身份拆回各 env，再进入各自控制链，不把控制链本身锁成整批同步执行。
- 推荐 ManiMux 生产代码改动只在 `manimux/runtime/`，测试放其既有测试目录。
- 不改 Pi05 的 `get_action_batch()`、OpenPI、IK 求解算法，不自动扩展已有算法兼容范围。
- 默认单环境入口与原生同步评测不变；新能力经显式 scheduled 模式启用。
- 首版同任务、同算法配置、固定环境组；组级 reset，不增加动态补位。

仅修改 AsyncSim 也能通过现有 client/worker 注入接入，但需要包装各个阻塞控制循环。
下面只列推荐的 runtime session 接入路线，不同时实现两套路径。

## 2. 运行结构与控制顺序

```text
AsyncSim simulator process
  one owner: SceneStepper
  EnvContext[0..N-1]: independent streams, commands, task state, pause gate
                 ^ observations / commands / handoff events
                 |
AsyncSim orchestration process
  per-env ManiMux runtime sessions and bound clients
  EnvRequestScheduler -> BackendConnector -> runtime batch adapter
                                                   |
                                                   v
                                          one model backend
```

组批和后端 I/O 在 AsyncSim orchestration 侧运行，不能阻塞 simulator owner。
真实暂停、控制应用、任务更新和 Isaac 调用只在 owner 线程执行；两侧通过显式 RPC/事件交接。

完整 EE-to-motor 控制顺序：
```text
batch output -> env/episode/request routing -> response validation
-> per-env decode/strategy -> per-env timeline commit
-> select current EE source row -> per-env IK from visible measured state
-> motor interpolation/sample -> gripper limits/safety
-> env-bound command admission -> per-env command buffer
-> collect active controls -> one shared physics step
-> physical feedback / task evaluation / independent observation streams
```

joint 输出跳过 IK，仍使用独立 timeline/executor/safety。
另一种“整段 IK 后再进 timeline”以及 native chunk 路径不与本路径混接。

## 3. 前置验证，不当作现成能力

1. **逐 env 物理暂停**：确认机器人、物体、任务动力学与控制序列能正确冻结/恢复，
   而其他 env 继续推进。不能用停发动作、清命令、冻结计数器或每步回写 pose 冒充。
   不支持时明确阻断原暂停语义，不擅自换成全局 barrier。
2. **后端批请求契约**：确认批观测输入、批动作输出、成员顺序、采样条件与发送完成边界。
   已有通用 CALL 可调用公开 batch 方法，但不意味着当前 runtime 已接通整个链路。
   RTC 的逐请求条件不能丢失，也不能将多个单请求发送宣称为 batch 对接。
3. **任务检查范围**：RewardManager.step 支持 env_idx_list，但部分 final reward/score 操作覆盖全部 env。
   必须确认适配可隔离其内部状态，不能只过滤输出。
4. **现有模式限制**：RoboDojoMotorController 目前限定 serial、250Hz/25Hz 和无 blend。
   多 env 适配保留这些限制；RTC motor 控制的额外算法适配不通过放宽校验实现。

优先尝试通过 AsyncSim 侧 adapter/子类和上游已有 API 完成。
若暂停或任务检查确实缺少接口，再单独提出最小 RoboDojo 改动；当前不无条件承诺所有任务零上游修改。

## 4. AsyncSim：核心状态、流与物理步进

以下每行是具体拟新增/修改文件；新文件尚不存在。

| 文件 | 修改 | 要保持的不变量 |
|---|---|---|
| 新 `async_runtime/env_context.py` | 定义 EnvContext、请求信封及身份，组合 episode/generation、流 runtime、动作和任务状态 | env 身份在外层信封，优先不修改通用 StreamPacket/CanonicalCommand 结构 |
| 新 `async_runtime/scene_stepper.py` | 准备各活动 env 控制、执行一次物理步、完成动作/任务/观测更新；管理场景节拍 | 每轮不是 N 次 sim.step，不等待所有 env 的新 IK/命令 |
| `async_runtime/episode.py` | 拆出物理步前命令处理和物理步后完成/流采样方法，原 tick 继续按原顺序包装 | N=1 的状态迁移、chunk 完成反馈和采样顺序不变 |
| 新 `async_runtime/env_execution_gate.py` | 暂停 adapter 的能力检查、handoff token、暂停/恢复及失败处理 | 不调用 safe_hold 清队列；停止 env 时钟必须有真实物理暂停作依据 |
| 新 `async_runtime/env_request_scheduler.py` | 就绪请求收集、有限组批、队列容量、公平性、超时、去重、在途表和结果路由 | 不等待全 N 到齐，不用跨 env latest-wins，不改后端模型 |
| `async_benchmark/profile_loader.py` | 每 env 构造独立流调度/buffer/pending delivery/latency；允许新模式注入步进时钟 | 相同 profile 不共享可变状态；普通单环境 factory 默认不变 |
| `async_runtime/adapters/sensor_adapter.py` | 每实例限定 env；隔离读取缓存；保留所有原相机、state 和其他配置流 | 请求只消费流，不触发统一采样、不对时、不绕过延迟 |
| `async_runtime/adapters/render_adapter.py` | 新模式使用共享 physics step 的 render fence，区别 env 局部采样时间 | 共享渲染不等于统一发布，未到期的流不生成新 packet |
| `async_runtime/adapters/action_adapter.py` | 分离控制构造/应用、sim_step 和完成通知；原 advance 保持兼容包装 | 交接暂停不清命令或插值，物理 step 由 SceneStepper 独占 |
| `async_runtime/adapters/task_adapter.py` | 活动 env 才计步，按 env 做完成/超时处理并锁存结果；审查 final-check 范围 | 一个 env 超时、完成或暂停不更新其他 env 的任务状态 |
| `async_runtime/adapters/motor_joint_mapper.py` | 按 env 读取物理 measured state、校验/导出坐标配置、应用 motor 目标 | 不再次 IK、插值或重复做夹爪物理映射 |
| `async_server/recording.py` | recorder 绑定 env 和独立试次目录，去掉固定 observations[0] 假设 | 相机名称、录像规则与完成条件保持原单环境语义 |
| 新 `async_benchmark/scheduled_robodojo_runtime.py` | 组合以上组件、创建 N 组流/控制上下文、集中布局与 reset | 整组 scene 只 reset 一次，不由每个控制会话重复 reset |

`async_runtime/scheduler.py`、`stream_buffer.py`、`latency.py` 和现有流算法优先不改，独立实例复用。
各 env 的相机/state 流分别维护采样时刻、seq、capture/available 时间、buffer、交付和读取状态。
频率相同可以恰好同 tick 采样，但不强制对齐，也不人为错开；组批不改变任何流的频率或相位。

新模式由 SceneStepper 集中处理 realtime pacing，不能让 N 个 env 的时钟各自 sleep 一遍。
env clock 反映该 env 实际发生的物理推进；网络/进程超时仍用单调墙钟。
若要支持现有 realtime profile，必须验证这一接线的 N=1 时钟与采样语义，不能悄悄替换 profile 模式。

`async_runtime/adapters/native_eef.py` 是条件修改：
只有新模式明确纳入 native EE/joint chunk 执行时才同步拆分其物理步阶段。
否则保留其单环境行为，入口明确拒绝未支持的新模式组合，不把继承基类方法当成已完成适配。

## 5. AsyncSim：协议、组级生命周期与启动入口

| 文件 | 修改 |
|---|---|
| `async_server/protocol.py` | 在显式 capability 下增加 group prepare/start、env bind、handoff begin/forward/fail 等操作与校验；旧操作/版本默认行为保留 |
| `async_server/session.py` | session 绑定 env、episode/generation；订阅、幂等缓存和关闭按绑定隔离 |
| `async_server/server.py` | 新操作分发、身份/所有权校验；断连只影响绑定 env，不对整组误发 safe_hold |
| `async_server/runtime.py` | 对接 SceneStepper 的 owner 命令和路由；暂停/恢复在 owner 边界执行，禁止等待后端计算 |
| `async_server/robodojo.py` | 专用 scheduled 配置允许 N env；集中布局/reset、接线暂停和任务 adapter；默认路径仍只允许一个 env |
| `async_client/client.py` | 新模式 group/env/handoff 调用与身份字段；旧单环境请求形状默认不变 |
| `scripts/run_robodojo_async_server.py` | 新增显式 scheduled 模式分支及配置接线，默认 single 模式继续拒绝 num_envs != 1 |
| 新 `scripts/run_scheduled_async_eval.py` | 启动/连接一个后端、启动 simulator、准备固定试次组、创建控制会话、收集结果和恢复 |
| 新 `async_config/scheduled_eval.yml` | env 数、batch 上限、最大收集时间、handoff 超时/容量、IK 设备、profile/算法引用 |
| 新 `scripts/probe_env_pause.py` | 单独验证两个 env 的实际冻结/恢复范围与状态连续性；不是正式 eval，不自动提交 QZ |

组级生命周期为 prepare/reset once -> bind individual sessions -> start -> run -> finish -> next group。
固定 trial/layout 身份与文件 hash 不因分组改变；部分完成结果分别保存，不以其他成员失败覆盖已完成产物。

## 6. AsyncSim：ManiMux 接入、转发与结果落盘

| 文件 | 修改 |
|---|---|
| 新 `async_benchmark/scheduled_manimux_executor.py` | 由 AsyncSim 驱动 N 个单环境 runtime session；实现 EnvBoundClient，管理 per-env controller/IK、目录和结果路由 |
| 新 `async_benchmark/backend_connector.py` | 唯一后端连接所有者，调用 runtime batch adapter；独立发送/接收任务，将事件返回 AsyncSim 调度器 |
| `async_benchmark/manimux_runtime_executor.py` | 仅抽取必要的配置校验、构造和结果转换辅助，避免复制原审计逻辑；默认 executor 不改行为 |
| `async_benchmark/runner.py` | 必要时将 artifact 写入提取为单 episode 可复用方法，供 scheduled 路径逐 env 落盘；不恢复旧 run_parallel |

EnvBoundClient 的真实 env 路由与单环境 payload 视图分开：
外层保持 env/episode/generation，送给既有 ManiMux robot/sensor 的数据使用逻辑 slot 0。
不改 ManiMux embodiment client、robot、sensor，也不放开其全局 env_index 限制。

BackendConnector 对一个 batch 保存不可变的请求成员表；update/action 事务不能被其他批次 update/reset 插入。
它分别产生发送完成、发送失败和最终结果事件，不能将本地入队或创建后台任务当成已转达。
现有 submit_infer 固定 latest_only=True，不可原样混发不同 env。

后端加载、warmup、全局 reset/close 由组级生命周期管理，不让每个逻辑 session 重复操作共享服务。
未知的会话状态或 RTC batch 条件兼容性必须验证，不假定共享模型天然隔离全部状态。

## 7. ManiMux：生产代码只修改 Runtime

| 文件 | 修改 |
|---|---|
| `manimux/manimux/runtime/asyncsim.py` | 将 run_policy 中的局部循环状态提取为可驱动单 env session；原 run_policy 继续作为使用默认 worker 的兼容包装 |
| 新 `manimux/manimux/runtime/asyncsim_session.py` | 单 env 观测/历史、请求准备、queued/forwarded/failed/response、timeline commit、控制推进与结束接口；不持有 env 集合或 batch 队列 |
| 新 `manimux/manimux/runtime/batch_action_adapter.py` | 复用现有 codec/公开调用，完成批观测输入、批动作输出、逐成员参数/格式校验及传输事件；不决定哪些 env 组批，不实现模型 batch 内核 |
| `manimux/manimux/runtime/motor_control.py` | 绑定 env/episode/generation；完整标识 IK job 和返回；每 env 独立 pending/current/held/插值游标及 reset |
| `manimux/manimux/runtime/motor_ik.py` | 每 env 独立 worker 的启动/停止、身份透传、错误归属、GPU 可见性接线；保持求解和插值算法不变 |

session 的逻辑接口：
```text
start_session -> observe/update history -> prepare_request
on_request_queued -> on_request_forwarded / on_request_failed
on_response -> prepare/commit plan
advance_control -> command
finish_session
```

queued、forwarded、result 分开建模。仅在交接期间阻止重复请求，
不能让正在等待模型的 env 停止原有控制/观测历史更新。
各算法的 observe/prepare/commit/on_tick 次序必须与现有 run_policy 一致。

以下优先不修改算法，按 env 建独立实例：
`runtime/timeline.py`、`runtime/inference.py`、`runtime/scheduling.py`、
`runtime/executors/*`、`runtime/safety.py`。
不改 `policies/worker.py`、`policies/xpolicylab/*`、`types.py`、
`embodiments/asyncsim/*`、policy adapter、XPolicyLab server、Pi05 和 OpenPI。
必要的 ManiMux 单元测试自然仍放在 `tests/unit/`，不受生产代码目录限制。

## 8. 完整控制链的约束

1. batch 返回先按 env/episode/request 拆分；每 env 独立验证、解码与策略处理。
2. timeline 管理本 env 的 active/outgoing plan、起始时间、裁剪和切换；
   commit 使用该 env 当前时间，批次同时返回不等于统一执行游标。
3. EE source、模型归一化 state、物理 measured/motor command 分开保存，不能因都是八维而混用。
4. 单步 IK 用该 env 当前按流规则可见的物理 state 作 seed，不用别的 env、历史请求 state 或上一命令代替。
5. 每 env controller/IK worker 独立；job 标记 env/episode/generation/plan/source_index/ik_seq。
   N 个 IK worker 不加载 N 份 policy 权重，但 cuRobo 消耗 CUDA 显存/算力，必须实测分配。
6. 当前 motor 源动作间隔 40ms、电机 tick 4ms、每行动作十个插值点；
   保持已有插值规则，晚到时按当前时间取点，不补播过期 tick，不再在 AsyncSim 做第二次 IK/插值。
7. 限幅、安全、上一命令、command_seq、有效期和命令缓冲均按 env 隔离。
   命令接纳不等于已物理执行，分别记录 issued/accepted/applied/measured。
8. owner 汇集活动 env 控制后只做一次共享物理步；不等待所有 env 的新 IK/新命令。
   物理步后分别更新任务和独立相机/state 流。
9. reset 必须一致处理 generation、模型在途结果、IK pending/current、timeline、
   last command、safety、命令与流缓存；旧回包不能跨 episode 生效。
10. env-relative 坐标、夹爪 scale/sign/mimic 与现有单环境保持一致，
    使用非零 scene 间距验证，不盲目叠加或消除 env_origins。

## 9. 测试文件

| 文件 | 覆盖 |
|---|---|
| `tests/test_async_runtime.py`、`tests/test_robodojo_adapters.py` | 单环境 phase 拆分行为等价、采样与动作完成次序不变 |
| 新 `tests/test_scene_stepper.py` | N env 每轮一次物理步、暂停 mask、恢复与任务更新范围 |
| 新 `tests/test_scheduled_streams.py` | 每 env 每流独立频率/序号/缓存/延迟/溢出；组批不触发采样；render fence 不串帧 |
| 新 `tests/test_env_request_scheduler.py`、`tests/test_backend_connector.py` | 部分 ready、不满批、背压、发送/结果分离、去重、乱序、超时、事务和成员路由 |
| `tests/test_async_server.py`、`tests/test_canonical_protocol.py` | group/env/handoff 协议、绑定与跨 env 拒绝、断连隔离、旧模式兼容 |
| `tests/test_async_recording.py` | 每 env 的相机数据与试次目录独立 |
| `tests/test_runtime_motor_control.py` | 不同 measured seed、同名 plan/row、IK 晚到/reset、单 env 失败、插值及夹爪不重复处理 |
| 新 `tests/test_scheduled_manimux_executor.py`、`tests/test_scheduled_eval.py` | 逻辑 slot 0 适配、固定试次、完整回包/命令路由、结果恢复和新入口参数 |
| 新 ManiMux `tests/unit/test_asyncsim_session.py`、`tests/unit/test_batch_action_adapter.py` | 单 env 会话驱动、批接口参数/成员映射及发送完成边界 |
| ManiMux `tests/unit/test_asyncsim_runtime.py` 及现有 timing/strategy 测试 | 旧 run_policy 与算法请求/commit/控制顺序不变 |

N=1 对照原链路，比较观测选择、请求、IK seed、插值点、命令计数、动作完成及评分。
多 env 刻意使用相同 plan_id/source_index 但不同目标和 seed，验证身份隔离。
实测再覆盖逐 env 物理冻结、坐标、共享 GPU 竞争和实际时效，不用 CPU mock 替代物理能力验收。

## 10. 实施与提交顺序

1. **能力与契约验证**：暂停 probe、后端 batch/发送契约、任务最终检查范围；
   不满足的能力先报告，不直接铺开全任务改造。
2. **独立流与共享步进**：EnvContext、phase 拆分、SceneStepper、profile/sensor/render/控制接线；
   N=1 等价和 mock N env 单次物理步测试通过。
3. **完整单 Env 控制会话可驱动化**：runtime session、每 env timeline/controller/IK 隔离，
   原 run_policy 回归与多 env IK mock 通过。
4. **请求调度与交接**：AsyncSim scheduler、RPC/session、connector、runtime batch adapter；
   慢后端期间转发 ACK、恢复、控制连续性及异常路径通过。
5. **评测入口与端到端验收**：固定试次、逐 env 产物、resume、录像；先 2 env 再决定 4/8 env。

按以上功能边界提交，涉及子模块先提交 ManiMux，再更新主仓库 gitlink。
不修改正在运行的部署、不自动提交 QZ、不删除历史结果；正式真实 pilot 另行启动。
QZ campaign、旧单环境 launcher 和 skill 的新模式说明等到入口验收后再按需更新，不先改默认路径。
