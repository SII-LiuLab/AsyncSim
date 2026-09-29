# AsyncSim 与 ManiMux 对接计划

**更新日期：** 2026-09-28

**适用仓库：** AsyncSim 与 `manimux/` 子模块

**状态：** 单一路径代码、离线联调和官方 Pi_05 checkpoint 的两任务/两延迟条件 seed 0 真实仿真评测已完成；跨 seed 成功率和同步基线仍未验证。

## 1. 最终架构与实施决定

```text
RoboDojo/XPolicyLab/policy/Pi_05/checkpoints（只读权重和 norm_stats）
       | 只读加载；不导入 RoboDojo 的 XPolicyLab 源码
       v
manimux/XPolicyLab 的 Pi_05 policy server（模型加载、预处理、归一化与推理）
       ^ 推理请求/响应
       |
ManiMux AsyncSimRuntime（独立于 EdgeRuntime）
  PolicyWorkerClient -> PolicyAdapter -> InferenceStrategy
  -> ActionTimeline -> Executor / SafetyGuard
       | read_snapshot / submit_command（WebSocket + msgpack v1）
       v
AsyncSim server -> AsyncEpisodeRuntime -> RoboDojo / Isaac Sim（冻结第三方仿真）
                  传感器采样/延迟       关节目标/physics/reward
```

ManiMux 持有模型推理、策略动作解码、chunk 拼接/裁剪/blend/替换、timeline、平滑和安全检查。AsyncSim 只持有仿真器、异步观测、canonical joint command 的校验/延迟/保持/过期、RoboDojo 低层映射及任务结果。两侧不得同时进行策略动作拼接或 IK。

**第三方边界：** `RoboDojo/` 是冻结引用。其 `XPolicyLab` 不承担本项目的模型服务，也不接受集成补丁；只读使用官方 Pi_05 checkpoint、norm_stats、仿真任务和 assets。模型服务由 `manimux/XPolicyLab` 中的 `Pi_05` adapter 和 WebSocket server 实现，ManiMux 的 `xpolicylab_ws` worker 消费其结果。启动入口为 `manimux/manimux/servers/asyncsim_pi05.py`，其导入路径必须指向 ManiMux 自有 XPolicyLab；checkpoint 路径指向 RoboDojo 并不意味着导入其 Python 实现。

**唯一异步控制路径是 ManiMux `AsyncSimRuntime`。** 根目录旧 `async_mux/`、旧 benchmark executor、`submit_action`、`ActionPacket`/`ActionAck`、`ActionBuffer`/`ActionScheduler`、旧 RoboDojo 策略动作转换器和适配器中的 chunk 队列均已删除。`--controller legacy` 不再支持。`poll`/`get_latest` 是只读诊断接口；同步结果导入仅用于结果比较，不是第二套异步控制器。

## 2. ManiMux 侧修改

### 已实现

- 新建独立 `manimux.runtime.asyncsim.AsyncSimRuntime`，组合现有 policy worker、policy adapter、inference strategy、action timeline、executor 和 safety guard；不继承或改造 `EdgeRuntime` 的真实硬件生命周期。
- 新建 AsyncSim client、robot、sensor、clock 等 embodiment 组件，通过 `read_snapshot` 建立传感器帧和机器人状态，通过 `submit_command` 发送单条绝对 `joint_position` 目标。
- 连接时核对 AsyncSim 报告的 `canonical_group_dims`；约定的组名/维度由实验 YAML 决定，RoboDojo X5 示例左右臂各为 6 个臂关节加 1 个归一化夹爪。
- 用独立 `AsyncSimRuntime.run_policy()` 驱动 XPolicyLab worker、capability/expected backend 校验、推理调度和执行；输出 plan、命令 ack、选帧 audit、packet index 与结果。
- ManiMux runtime 单元测试和 fake policy + fake AsyncSim 的 WebSocket/msgpack 通路已验证；真实 Isaac `insert_key` 完成短程 zero-delay/fixed-delay 保位探针。
- 官方 checkpoint 已由 `manimux/XPolicyLab` 在 CUDA 上真实加载并 forward；HELLO 中的模型模块、checkpoint、norm_stats 与实验的 expected backend 一致。RoboDojo 的 XPolicyLab 源码未作修改。
- Pi_05 实验用仿真时间推进动作 timeline；当前模型动作间隔为 40 ms、目标控制周期为 40 ms（25 Hz），与 RoboDojo 的 4 ms 物理步长分别配置。推理超时继续用 monotonic 墙钟；`single_inflight` 在旧计划执行期间补充推理，新计划提交后替换后续动作。启动时等待所需传感器首帧，处理任务恰在命令发送前终止的竞态。
- RoboDojo joint 适配器仅将模型预测的夹爪标量裁剪到 `[0, 1]`，与官方同步评测一致；不会修改模型原始数组或臂关节。官方任务动作上限仍为 300/700，延迟条件下的 ManiMux 命令提交保护上限为 600/1400。

### 后续工作

- 扩展相同 checkpoint 和配置下的多 seed 评测，导入可比的官方同步基线；单 seed 的成功/失败不能代表成功率分布。
- RTC 已接入仿真时间 timeline，并在 Pi_05 输送带和插钥匙任务的 seed 0 评测中验证条件推理、动作替换与录像；仍观察到计划被拒绝附近的命令空档。对其他尚未验证的策略（ACT、AAC、PAINT、DVAC 等）逐项检查 canonical joint 输出、chunk 边界、deadline 与 stale response；不把策略逻辑搬入 AsyncSim。
- 如需命令级回放，给 ManiMux audit 中的 command ack 补上发送时使用的 `issued_sim_ts`、`apply_after_sim_ts` 和 `expires_at_sim_ts`；不要由无时间戳的 ack 推断应用时间。
- 核实政策服务器能力握手和 profile 身份，必要时增加两端 profile hash/contract 校验。除可复用的无硬件小工具外，不修改 `EdgeRuntime`。

## 3. AsyncSim 侧修改

### 已实现

- `AsyncEpisodeRuntime` 只消费 `CanonicalCommand`，每个 physics tick 最多应用一个已到期命令；没有新命令时保持最后有效目标，持有目标过期后释放并进入 safe-hold。reset 清空命令序列、待应用项及保持状态。
- `CanonicalCommand` 校验 episode、递增 `command_seq`、`plan_id`、`joint_position`、组集合/维度、有限数值和仿真时间戳。相同 seq/相同内容可幂等提交，冲突/陈旧/过期命令拒绝。
- `read_snapshot` 在 simulator owner loop 的一次调用里返回多流 packet、age、missing 状态和 `(sim_ts, monotonic_ns)` 时钟锚点。传感器采样率、延迟、抖动、丢帧、在途队列和可见 buffer 保持独立。
- RoboDojo `CanonicalJointMapper` 将 group target 映射到 `ControlManager`/`MetaControl`；`ActionAdapter` 只保存一个当前目标并推进 physics，首次应用该 command 时触发任务 reward/done 更新，不再调用 `env.convert_policy_action()`。
- WebSocket/msgpack `v1` 服务端和客户端只提供 `submit_command`；健康信息报告 group 布局。profile 的动作侧仅保留 `commands.apply_delay_ms`，每条命令的 TTL 由 ManiMux 指定。
- benchmark 入口要求 ManiMux experiment YAML，合并 AsyncSim metrics、ManiMux audit、manifest 和任务结果。旧版 packet/action 审计类已移除；回放保留 packet 与选帧一致性检查，有明确命令时间戳时才生成 command 事件。

### 后续工作

- 服务端显式公布 profile hash，并在 benchmark 开始前验证与本地配置一致；目前需要操作者保证两端使用同一 profile。
- 用真实任务核对控制字段、夹爪单位、任务完成回调与命令过期后的物理行为，尤其确认安全保持符合场景约束。
- 检查全量真实运行的 command latency、expired/stale/rejected 计数及 `plan_id -> command_seq -> RoboDojo action_count` 关联；当前离线测试不能代替任务成功率验证。

## 4. 时间、配置与协议约束

- `issued_sim_ts <= apply_after_sim_ts < expires_at_sim_ts` 属于 AsyncSim 仿真时间域；ManiMux deadline/timeline 使用 monotonic 纳秒。二者通过同次 snapshot 的时钟锚点映射，不把 wall clock 直接当作控制时间。
- `commands.apply_delay_ms` 只在 AsyncSim 接收后附加应用延迟，不能在 AsyncSim 重新采样或拼接 ManiMux 的轨迹；command 仍须在有效期内。观测流分别拥有 rate、latency、jitter、drop、容量和 overflow 策略。
- 对照 benchmark 时，服务进程和 runner 必须使用同一份 canonical profile；实验 YAML 的 task、所需 streams、组名/维度与真实模型 checkpoint 必须匹配。当前无服务端 profile hash 握手。
- `read_snapshot`/`submit_command` 使用已有 WebSocket/msgpack `v1` 信封；不传输 ManiMux 内存对象。未知操作或协议版本拒绝。

## 5. 验证与提交阶段

1. **契约与独立 runtime：已完成。** 新增 canonical command、snapshot、时间桥和 ManiMux 独立 runtime；真实机器人 `EdgeRuntime` 路径不改。
2. **canonical RoboDojo 与 benchmark：已完成离线验证。** 使用 fake policy + fake AsyncSim 的真实网络通路验证完整调用链，并在真实 Isaac `insert_key` 做短程保位探针；不等同于真实模型评测。
3. **删除旧异步控制链：已完成。** AsyncSim 仅保留 ManiMux 所需的 canonical runtime、协议、benchmark 入口和结果路径。AsyncSim 63 项、ManiMux 12 项测试通过。代码阶段提交：`9227d0d`。
4. **真实模型单 seed 验收：已完成，跨 seed 对照未完成。** 两任务均在 zero-delay/fixed-delay 下使用官方 `59999` checkpoint、seed 0 完整终止；四份审计均证实执行中的推理和动作替换，packet 回放一致且无命令过期。`insert_key` 两条件均失败（300 个任务动作）；输送带任务 zero-delay 失败（700 动作）、fixed-delay 成功（351 动作）。后者 `success_rate=1.0` 且 `reward=1.0`，但 `score=0.0`，这两个字段不能混同。同步基线和多 seed 成功率尚未测得，不能声称整体策略成功率达标。详情见 `docs/PI05_EVAL_REPORT.zh-CN.md`。

测试命令：

```bash
PYTHONPATH=/tmp/asynsim-test-deps:/home/jw/Documents/AsyncSim/manimux \
  /home/jw/miniconda3/envs/RoboDojo/bin/python -m unittest discover -s tests
PYTHONPATH=/tmp/asynsim-test-deps:/home/jw/Documents/AsyncSim/manimux \
  /home/jw/miniconda3/envs/RoboDojo/bin/python -m unittest discover \
    -s manimux/tests/unit -p test_asyncsim_runtime.py
```

真实环境的启动参数、实验 YAML 和结果产物说明见 `docs/ASYNC_BENCHMARK.md`。以上离线测试依赖当前机器的测试依赖目录；实际部署需安装对应环境依赖、Isaac/RoboDojo assets 和匹配 checkpoint。
