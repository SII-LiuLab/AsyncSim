# AsyncSim 多 PhysicsScene 调度与控制链：文件级修改计划

状态：2026-10-28 制定，2026-10-29 已在独立分支实施核心链路；剩余验收和限制见第 10 节及 [实施说明](PHYSICS_SCENE_PARALLEL.md)。

本计划整合前面的职责、独立观测流、批请求和完整控制链讨论。
旧 N env + N policy 服务实现已删除并提交，不恢复该设计。
上一轮未提交的共享物理步/逐 env 冻结实现也已撤销，不作为本方案的实现基础。
本版以一个 env 对应一个独立 PhysicsScene，取代同一 PhysicsScene 内逐对象冻结。

## 1. 固定边界

- 一个 Isaac 实例、一个 SimulationContext、一个 USD Stage、N 个 PhysicsScene、N 个 env、一个共享模型后端。
- env 与 PhysicsScene 一一对应；Python `World` 仍是单例，不创建 N 个独立 World/SimulationContext。
- 新的环境请求调度层在 AsyncSim，不放到 ManiMux。
- 每个 env 独立维护相机/state 等观测流、控制会话、timeline、IK、插值、安全与评测状态。
- 请求交接期间暂停，转发完成后恢复；不等待模型开始计算或结果返回。
- 模型 batch 输出先按请求身份拆回各 env，再进入各自控制链，不把控制链本身锁成整批同步执行。
- 推荐 ManiMux 生产代码改动只在 `manimux/runtime/`，测试放其既有测试目录。
- 不改 Pi05 的 `get_action_batch()`、OpenPI、IK 求解算法，不自动扩展已有算法兼容范围。
- 默认单环境入口与原生同步评测不变；新能力经显式 scheduled 模式启用。
- 首版同任务、同算法配置、固定环境组；组级 reset，不增加动态补位。
- 暂停通过不调用该 scene 的物理 step 实现；不禁用 articulation、不清速度/力、不回写 pose，也不 detach/reattach stage。
- 原子动作点、原子动作完成边界、完整 native chunk、最新 pending 替换及实际执行反馈都必须适配，不能通过禁用这些 feature 接入。

仅就 ManiMux 接入而言，也可通过 AsyncSim 侧 client/worker 注入包装现有阻塞控制循环；
这不代表 RoboDojo 多 scene 初始化和状态更新已经支持零上游改动。
下面只列推荐的 runtime session 接入路线，不同时实现两套路径。

## 2. 运行结构与控制顺序

```text
AsyncSim simulator process
  one Kit / SimulationContext / USD Stage
  one owner: MultiSceneStepper
    EnvContext[0] <-> PhysicsScene[0]: independent clock, streams, commands, task
    EnvContext[1] <-> PhysicsScene[1]: independent clock, streams, commands, task
    ...
    EnvContext[N-1] <-> PhysicsScene[N-1]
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
step 许可切换、控制应用、任务更新和 Isaac 调用只在 owner 线程执行；两侧通过显式 RPC/事件交接。
每个 scene 设置 `PhysxSceneAPI.updateType=Disabled`，排除自动物理推进，
owner 显式调用 `simulate_scene(scene_id, dt, scene_local_time)` 和 `fetch_results_scene(scene_id)`。
正常运行、渲染、reset 稳定化和预热均不能绕回全局 `SimulationContext.step()`。
复用现有 context 创建的默认物理场景作为 scene 0，再创建其余 scene；
所有 PhysicsScene 都必须登记并关闭自动步进，发现无人管理的额外物理场景时拒绝启动。

scene 的对象归属在对应 actor 被 PhysX 首次解析前确定，包含机器人各刚体 link、可动物体、静态碰撞体和地面。
通过 `simulationOwner` 显式绑定；关节两端必须属于同一 scene，不能遗漏对象后落入默认 scene。
共享视觉背景可以不带物理；参与碰撞的地面/桌面必须有各自明确归属的实例。
保留 env 间距和 env-relative 坐标，物理 scene 隔离不意味着相机在视觉上自动隔离其他 env。
复制默认 scene 的碰撞过滤语义，尤其是 cloner 设置的 `invertCollisionGroupFilter`；
若只绑定 owner 而不复制该设置，非默认 scene 可能没有 env 内部碰撞。
新模式首次初始化由 owner 对每 scene 显式预热，再初始化资产缓存；不依赖 Disabled scene 的默认全局 warm-up。
fetch 后执行本 scene 的 `update_transformations_scene`，同步 USD、挂载相机和对象查询。

请求交接流程为：
```text
env i 发出请求 -> owner 在本 scene 步边界禁止后续 step
-> 调度层读取/接收各自已可见的流包并组批 -> 后端完整请求发送完成
-> owner 校验 env/episode/generation/request，恢复 scene i 的 step 许可
-> scene i 继续原有控制；模型动作稍后单独路由返回
```
停步不触发相机或 state 重新采样；选中的各流包仍保留自己的时间戳。
其他 scene 始终按自己的节拍运行。排队不等于转发成功，模型结果也不是恢复许可的必要条件。
发送失败或 handoff 墙钟超时只停止/标记对应 env，不让旧 ACK 恢复它，也不暂停整个 stage。

完整 EE-to-motor 控制顺序：
```text
batch output -> env/episode/request routing -> response validation
-> per-env decode/strategy -> per-env timeline commit
-> select current EE source row -> per-env IK from visible measured state
-> motor interpolation/sample -> gripper limits/safety
-> env-bound command admission -> per-env command buffer
-> select this env's scene when due and permitted
-> apply one control tick -> simulate_scene -> fetch_results_scene
-> physical feedback / task evaluation / independent observation streams
```

joint 输出跳过 IK，仍使用独立 timeline/executor/safety。
另一种“整段 IK 后再进 timeline”以及 native chunk 路径不与本路径混接。

## 3. 验证证据与接入门槛

2026-10-28 本地 RTX 5090 / Isaac Sim 5.1 / Omni PhysX 107.3 探针已验证：

- 一个进程、一个 stage、两个 PhysicsScene，各自含地面、自由刚体和固定基座单关节 articulation。
- CPU/GPU dynamics 两种配置均可分别步进；scene 0 推进 190 步，scene 1 推进 170 步，dt 为 4ms。
- 未步进 scene 的位姿/速度漂移为 0；停步后恢复的轨迹与连续步进参考误差为 0，包含刚体落地接触。
- articulation 实际发生运动，tensor API 能读取两个 articulation 的关节状态。
- 两次 `World()` 构造得到同一个实例，验证的是多个 PhysicsScene，不是多个 Python World。

原始证据位于 gitignored 的 `async_eval_result/multiscene_probe_20261028/`，
详见其中 `README.md`、`local/summary.json`、CPU/GPU report、日志和轨迹数组。
原始探针的 RGB 超时/失败记录保留，不改写其结果。

后续 `async_eval_result/multiscene_validation_20261028/` 真实集成已验证：

- 两个 env、四台原始 X5、六路原始 640x480 相机；复用 RobotManager 控制和 RoboDojo 观测链。
- RGB 原因是 timeline 停止后未执行有效采集图，返回空数组而不是黑帧；显式零 dt 采集后正常，渲染物理漂移为 0。
- CPU dynamics 和 GPU dynamics 搭配 CPU tensor/readback 都通过；机器人连续/停步恢复 80 步参考误差为 0。
- 逐 scene cache/差分历史、独立 state/相机 seq 与延迟、interval 计时、过程/最终评分及控制队列的隔离适配通过。
- 发现并处理初始化预热、反向碰撞组过滤、接触报告默认关闭、评分参数共享写入等接入问题。
- **当前 PhysX 107.3 多 scene GPU tensor 管线有跨 scene 读数别名，不能采用。**
  必须使用 CPU tensor/readback；GPU dynamics、渲染和模型推理仍可使用 GPU，不是退回无 GPU 系统。

详细证据、失败反例和范围见 [本地验证报告](MULTI_PHYSICS_SCENE_VALIDATION_2026-10-28.md)。
上述证据来自诊断探针；2026-10-29 已落地的正式实现与剩余验收门槛见第 10 节及实施说明。

继续接入前仍需完成：

1. **任务与动力学范围**：已经验证真实机器人、刚体/桌面/机器人接触与 RGB，不等于验证完整抓取任务成功率；
   deformable、粒子/流体、全部任务资产和额外动力学逐项检查，不自动认定支持。
2. **后端批请求契约**：确认批观测输入、批动作输出、成员顺序、采样条件与发送完成边界。
   已有通用 CALL 可调用公开 batch 方法，但不意味着当前 runtime 已接通整个链路。
   RTC 的逐请求条件不能丢失，也不能将多个单请求发送宣称为 batch 对接。
3. **隔离适配落地**：RewardManager.step 支持 env_idx_list，但 final reward/score 会覆盖全部 env，
   调用参数也有共享写入。将探针已验证的隔离语义实现为通用 mask/state-provider/adapter，不能只过滤输出。
4. **现有模式限制**：RoboDojoMotorController 目前限定 serial、250Hz/25Hz 和无 blend。
   多 env 适配保留这些限制；RTC motor 控制的额外算法适配不通过放宽校验实现。

优先通过 AsyncSim 侧 adapter/子类和上游已有 API 完成，不再依赖 RoboDojo 提供逐对象冻结接口。
但低层分别步进不自动更新 Isaac Lab 的缓存、传感器时间、事件和 episode 计数。
若场景创建生命周期、局部 cache/event 更新或 final-check 确实缺少接口，单独提出最小上游扩展；
不通过复制任务、改评分、关闭事件或放宽控制约束消除接入问题。

首版 owner 顺序提交各 scene 的物理工作，不增加多个 Isaac 写入线程。
独立步进不等于已经验证 GPU kernel 并发或吞吐提升；批推理由模型后端契约提供，
多 PhysicsScene 的显存缓冲区和调度开销另做 1/2/4/8 env 对照测量。

## 4. AsyncSim：核心状态、流与物理步进

以下每行保留实施前的具体文件计划；实际落地范围及限制见第 10 节。

| 文件 | 修改 | 要保持的不变量 |
|---|---|---|
| 新 `async_runtime/env_context.py` | 定义 EnvContext、请求身份、scene path/id、local sim_ts/physics_step_id、episode/generation、流/动作/任务状态 | env 身份在外层信封，scene id 不当作 GPU id，优先不修改通用 packet/command 结构 |
| 新 `async_runtime/adapters/physics_scene_adapter.py` | 初始解析前创建 N scene、配置 Disabled/solver/device、登记和检查对象 simulationOwner、封装 scene 专属 simulate/fetch | 不重新实现 PhysX；不能让未归属物体落入默认 scene，不能用全局 step 代替 |
| 新 `async_runtime/multi_scene_stepper.py` | 按每 scene 的到期时间与 gate 选取活动 env；分别准备控制、simulate/fetch、完成反馈和流采样；公平调度与集中 pacing | 每轮可有多个 scene step，但每个 scene 每个到期 tick 至多一次；不等待所有 env 新请求/IK |
| `async_runtime/episode.py` | 拆出物理步前命令处理和物理步后完成/流采样方法，原 tick 继续按原顺序包装 | N=1 的状态迁移、chunk 完成反馈和采样顺序不变 |
| 新 `async_runtime/env_execution_gate.py` | handoff token、scene step 许可、ACK/失败/墙钟超时；完成/断连的 env 移出可步进集合 | 在 owner 边界停步；不调用 safe_hold 清队列，不改变对象物理属性；迟到 ACK 不能解锁新 generation |
| 新 `async_runtime/env_request_scheduler.py` | 就绪请求收集、有限组批、队列容量、公平性、超时、去重、在途表和结果路由 | 不等待全 N 到齐，不用跨 env latest-wins，不改后端模型 |
| `async_benchmark/profile_loader.py` | 每 env 构造独立流调度/buffer/pending delivery/latency；允许新模式注入步进时钟 | 相同 profile 不共享可变状态；普通单环境 factory 默认不变 |
| `async_runtime/adapters/sensor_adapter.py` | 每实例限定 env；缓存包含本 scene generation/物理版本及本流采样身份；保留所有既有流 | 请求只消费已可见流，不统一采样、不对时、不绕过延迟；其他 env 渲染不能替换本 env 的流包 |
| `async_runtime/adapters/render_adapter.py` | 使用全局 render epoch 和被渲染的 scene 状态版本做 fence，按各 env 相机的到期事件独立读取/发布 | 不再使用单个共享 physics step id 或局部 capture_ts 作为全局缓存键；render 不得推进物理 |
| 新 `async_runtime/adapters/scene_state_adapter.py` | CPU tensor/readback、逐 scene 数据容器/差分历史、状态读取接口、局部控制写入与 event/计数/RNG 更新 | 拒绝当前不正确的 GPU tensor 路径；不对全局 scene.update(dt)/event_manager.apply 调 N 次；只读状态聚合视图不能承担资产 reset 写入；随机事件不随 peer 触发顺序变化 |
| `async_runtime/adapters/action_adapter.py` | 分离控制构造/应用、sim_step 和完成通知；原 advance 保持兼容包装 | 交接暂停不清命令或插值，物理 step 由 MultiSceneStepper 独占 |
| `async_runtime/adapters/task_adapter.py` | 活动 env 才计步，按 env 做完成/超时处理并锁存结果；审查 final-check 范围 | 一个 env 超时、完成或暂停不更新其他 env 的任务状态 |
| `async_runtime/adapters/motor_joint_mapper.py` | 按 env 读取物理 measured state、校验/导出坐标配置、应用 motor 目标 | 不再次 IK、插值或重复做夹爪物理映射 |
| `async_server/recording.py` | recorder 绑定 env 和独立试次目录，去掉固定 observations[0] 假设 | 相机名称、录像规则与完成条件保持原单环境语义 |
| 新 `async_benchmark/scheduled_robodojo_runtime.py` | 构造一份批量 RoboDojo task 和一个共享 context，绑定 N scene/N env；接管场景初始化、固定布局、组 reset 与稳定化 | 不构造 N 个会争用单例的 RoboDojo/DirectRLEnv；组级 reset 一次，稳定化按各 scene 显式步进 |

`async_runtime/scheduler.py`、`stream_buffer.py`、`latency.py` 和现有流算法优先不改，独立实例复用。
各 env 的相机/state 流分别维护采样时刻、seq、capture/available 时间、buffer、交付和读取状态。
频率相同可以恰好同 tick 采样，但不强制对齐，也不人为错开；组批不改变任何流的频率或相位。

新模式由 MultiSceneStepper 集中处理 realtime pacing，不能让 N 个 env 的时钟各自 sleep 一遍。
env clock 反映该 env 实际发生的物理推进；网络/进程超时仍用单调墙钟。
每个 env 维护自己的 next_wall_tick，停步期间不累积待补播的物理 tick；恢复后从新墙钟期限继续。
该 env 的 timeline、插值游标、任务计步、采样调度和基于 sim_ts 的 pending delivery 随其局部时间停住。
其他 env 继续更新自己的流。推理/网络/IK 的墙钟超时不随 scene 停步而冻结。
调度器的物理 tick 以真实 PhysX substep 为单位，明确区别 `physics_dt`、`decimation` 和控制周期。
旧 `env.sim_step()` 一次可能包含多个 substep，不能替换为一个 raw scene step 后声称行为等价；
按实际入口配置保留控制/任务/观测周期，不为简化接线静默修改 decimation。
若要支持现有 realtime profile，必须验证这一接线的 N=1 时钟与采样语义，不能悄悄替换 profile 模式。

`async_runtime/adapters/native_eef.py` 为必改文件，覆盖 NativeEEF 和 NativeJoint：

- 拆分准备控制/实际物理步后的完成通知，保留已有 IK、插值与完整 chunk 执行算法。
- 多 env 规划显式使用 `take_action_batch(..., env_idx_list=[env_index])`；`take_action()` 固定 env 0，不能直接复用。
- 单 env 消费控制队列时不能使用会经 `get_empty()` 清除其他 env 队列的现有 `ControlManager.pop([i])` 路径；
  使用等价的本 env queue pop、补齐控制信息和 prev_control 更新，不改其他 env。
- feedback 的 physics_step_id、开始/结束物理步和插值完成计数来自本 scene，不使用全局 `_sim_step_counter`。
- 当前原子动作不被新请求/新 chunk 截断；最新 pending 只在实际完成的动作边界接替，最后一个 chunk 必须等待执行完。
- 完成只能在本 scene 的 fetch 成功后确认；其他 scene 的步进、渲染或命令接纳都不能使其提前完成。

当前版本的 scheduled 模式固定 CPU tensor/readback，`suppressReadback=False`，显式检查实际 tensor device。
scene dynamics 可选已验证的 CPU 或 GPU；原 `sim.device=cuda` 会启用 GPU tensor，不能直接照搬到多 scene。
N scene 不自动对应 N GPU。
模型后端 GPU 和每 env IK worker GPU 显式配置，独立于 scene/env 编号。
cuRobo 与多个 PhysX scene 各自有 CUDA 内存开销，1/2/4/8 env 测量后再决定同卡或分卡布局。

## 5. AsyncSim：协议、组级生命周期与启动入口

| 文件 | 修改 |
|---|---|
| `async_server/protocol.py` | 在显式 capability 下增加 group prepare/start、env bind、handoff begin/forward/fail 等操作与校验；旧操作/版本默认行为保留 |
| `async_server/session.py` | session 绑定 env、episode/generation；订阅、幂等缓存和关闭按绑定隔离 |
| `async_server/server.py` | 新操作分发、身份/所有权校验；断连只影响绑定 env，不对整组误发 safe_hold |
| `async_server/runtime.py` | 对接 MultiSceneStepper 的 owner 命令、局部时间/步数与 env 路由；暂停/恢复在 owner 边界执行，禁止等待后端计算 |
| `async_server/robodojo.py` | 专用 scheduled 配置允许 N env；在初次物理解析前绑定 N PhysicsScene，接管组 reset/稳定化和任务 adapter；默认路径仍只允许一个 env |
| `async_client/client.py` | 新模式 group/env/handoff 调用与身份字段；旧单环境请求形状默认不变 |
| `scripts/run_robodojo_async_server.py` | 新增显式 scheduled 模式分支及配置接线，默认 single 模式继续拒绝 num_envs != 1 |
| 新 `scripts/run_scheduled_async_eval.py` | 启动/连接一个后端、启动 simulator、准备固定试次组、创建控制会话、收集结果和恢复 |
| 新 `async_config/scheduled_eval.yml` | topology=multi_physics_scene、env/scene 数、sim device、batch 上限、最大收集时间、handoff 超时/容量、IK 设备、profile/算法引用 |
| 新 `scripts/probe_multi_physics_scene.py` | 将独立实验整理成可复用本地探针，扩展真实机器人/抓持、GPU、tensor、RGB/深度和局部时钟检查；物理与渲染分别报告 |

组级生命周期为 prepare/reset once -> bind individual sessions -> start -> run -> finish -> next group。
prepare 负责一次性创建/注册 scene；reset 不 detach stage、不重复创建 context。
首版虽有独立 scene，也不自动增加动态补位/局部 reset；完成 env 只停其 scene，等组结束再 reset。
固定 trial/layout 身份与文件 hash 不因分组改变；部分完成结果分别保存，不以其他成员失败覆盖已完成产物。

### 上游接线范围

优先不修改 `RoboDojo/`，通过 AsyncSim 的 scheduled 环境子类、创建 hook 和上述 adapter 接管。
必须核对下列现有耦合点；若既有 hook 不足，在实施前列出独立的最小通用扩展：

- `RoboDojo/env/environment/base_env.py`：一个 context 的创建、reset、稳定化过程中全局 sim_step 的调用。
- `RoboDojo/env/environment/isaac/isaac_rl_env.py`：clone 后、首次 PhysX 解析前的 scene/object 归属安装时机。
- `RoboDojo/env/environment/isaac/direct_rl_env.py`：全局 write/step/update、episode_length_buf、common_step_counter 和 interval events；不能在新模式照搬。
- `RoboDojo/env/camera_manager/camera_manager.py`、`env/scene_manager/scene_manager.py`：reset/reload/稳定化内隐的 sim_step 统一经过 owner；动态生成 actor 在解析前绑定 owner。
- `RoboDojo/env/robot_manager/robot_manager.py`：必要时提供通用 state-provider，读取逐 scene 数据，不依赖 batched scalar cache 时间。
- `RoboDojo/env/reward_manager/reward_manager.py`：final-check/final-score/get_reward 副作用的 env mask 或等价隔离接口；先复制调用参数再注入 env_idx，避免修改共享条件。
- IsaacLab `EventManager`：interval env mask 由 AsyncSim adapter 承担；全局事件须显式定义作用域，不能静默套用局部时间。

这些是物理调度接线问题，不通过修改任务定义、IK 数学、模型或成功条件解决。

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
ManiMux 既有 `tests/unit/` 回归保留。实施时发现其 `.gitignore` 明确禁止强制纳入新增测试，
因此新增 session/batch 回归纳入 AsyncSim 主仓库的 `tests/`，生产代码仍只修改 ManiMux `runtime/`。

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
8. owner 只步进已到期且 gate 允许的 PhysicsScene；每个 scene 单独 simulate/fetch，并使用自己的时间和步数。
   不等待所有 env 的新 IK/新命令；fetch 后更新本 env 的控制完成、任务和独立相机/state 流。
9. reset 必须一致处理 generation、模型在途结果、IK pending/current、timeline、
   last command、safety、命令与流缓存；旧回包不能跨 episode 生效。
10. env-relative 坐标、夹爪 scale/sign/mimic 与现有单环境保持一致，
    使用非零 scene 间距验证，不盲目叠加或消除 env_origins。
11. 多个 scene 在同一 stage 中不碰撞，但相机仍可看见其他 env；保持布局、背景和光照语义，避免混入邻居图像。
    相机 fence 使用真实 render epoch 和 scene 状态版本，不把全局 Kit 时间当成所有 env 的 sim_ts。
12. 禁止从旧 env.sim_step、render helper、reset 稳定化或事件回调间接触发全局 physics step。
    启用 scheduled 模式时应能审计每个 scene 的 step 来源，并检测意外自动步进。

## 9. 测试文件

| 文件 | 覆盖 |
|---|---|
| `tests/test_async_runtime.py`、`tests/test_robodojo_adapters.py` | 单环境 phase 拆分行为等价、采样与动作完成次序不变 |
| 新 `tests/test_multi_scene_stepper.py` | 每 scene 独立 step/fetch 次数、时钟、到期/暂停/恢复、无补播、公平性；一 scene 停止不影响其他 scene |
| 新 `tests/test_physics_scene_adapter.py` | scene 数与所有权完整性、默认 scene 漏绑、关节跨 scene 拒绝、Disabled 自动推进检查；不调用全局 step |
| 新 `tests/test_scene_state_adapter.py` | 本 env 的 tensor/cache/event/计数更新，暂停 env 不被全局 update(dt) 间接推进 |
| 新 `tests/test_scheduled_streams.py` | 每 env 每流独立频率/序号/缓存/延迟/溢出；组批不触发采样；不同局部时间下 render fence 不串帧 |
| `tests/test_native_atomic_action.py`、`tests/test_native_action_chunk.py` | 同名 plan/seq 在多 scene 隔离；停步保留原子动作/完整 chunk，peer step 不推进完成反馈，最新 pending 边界替换不变 |
| 新 `tests/test_env_request_scheduler.py`、`tests/test_backend_connector.py` | 部分 ready、不满批、背压、发送/结果分离、去重、乱序、超时、事务和成员路由 |
| `tests/test_async_server.py`、`tests/test_canonical_protocol.py` | group/env/handoff 协议、绑定与跨 env 拒绝、断连隔离、旧模式兼容 |
| `tests/test_async_recording.py` | 每 env 的相机数据与试次目录独立 |
| `tests/test_runtime_motor_control.py` | 不同 measured seed、同名 plan/row、IK 晚到/reset、单 env 失败、插值及夹爪不重复处理 |
| 新 `tests/test_scheduled_manimux_executor.py`、`tests/test_scheduled_eval.py` | 逻辑 slot 0 适配、固定试次、完整回包/命令路由、结果恢复和新入口参数 |
| 新 ManiMux `tests/unit/test_asyncsim_session.py`、`tests/unit/test_batch_action_adapter.py` | 单 env 会话驱动、批接口参数/成员映射及发送完成边界 |
| ManiMux `tests/unit/test_asyncsim_runtime.py` 及现有 timing/strategy 测试 | 旧 run_policy 与算法请求/commit/控制顺序不变 |

N=1 对照原链路，比较观测选择、请求、IK seed、插值点、命令计数、动作完成及评分。
多 env 刻意使用相同 plan_id/source_index 但不同目标和 seed，验证身份隔离。
实测覆盖真实 scene 停步/恢复、抓持与接触连续性、相机可见性、坐标、共享 GPU 竞争和实际时效，
不用 CPU mock 或最初的单关节探针替代真实 RoboDojo 资产验收；本次真实 X5 集成也不代替全部任务/模型验收。

## 10. 实施与提交顺序

2026-10-29 实施进度：已在 `feature/physics-scene-parallel` 接通独立 scene/流、原子动作与完整 chunk、
group/env/handoff 协议、可驱动 ManiMux session、IK 身份隔离、普通 batch CALL、固定试次及独立产物恢复。
真实 `align_blocks` 两 env 的 CPU dynamics/native chunk/二次 reset 验证通过；WebSocket 假后端联调通过。
**RTC batch 仍被公开后端 RPC 参数契约阻塞，显式拒绝；GPU dynamics 的第二组布局稳定性检查失败，尚不认定等价。**
没有修改 RoboDojo 或模型/solver 算法，也没有启动真实模型评测或 QZ。
运行方式、证据与限制见 [实施说明](PHYSICS_SCENE_PARALLEL.md)。下面的计划保留为后续验收清单，不表示所有门槛均已完成。

1. **能力与契约验证**：保留本次 RGB、真实 X5、CPU readback、接触和隔离证据；将已验证的通用适配整理到正式模块，
   补充任务范围/抓取和后端 batch/发送契约验收；当前 GPU tensor 路径明确禁用。不直接铺开全任务改造，优先本地验证，不自动启动 QZ。
2. **独立流与多 scene 步进**：scene 创建与归属、EnvContext、phase 拆分、MultiSceneStepper、状态/事件 adapter、
   profile/sensor/render/native 原子动作接线；N=1 等价和 N scene 独立步进/流测试通过。
3. **完整单 Env 控制会话可驱动化**：runtime session、每 env timeline/controller/IK 隔离，
   原 run_policy 回归与多 env IK mock 通过。
4. **请求调度与交接**：AsyncSim scheduler、RPC/session、connector、runtime batch adapter；
   慢后端期间转发 ACK、恢复、控制连续性及异常路径通过。
5. **评测入口与端到端验收**：固定试次、逐 env 产物、resume、录像；先 2 env 再决定 4/8 env。

按以上功能边界提交，涉及子模块先提交 ManiMux，再更新主仓库 gitlink。
不修改正在运行的部署、不自动提交 QZ、不删除历史结果；正式真实 pilot 另行启动。
QZ campaign、旧单环境 launcher 和 skill 的新模式说明等到入口验收后再按需更新，不先改默认路径。
