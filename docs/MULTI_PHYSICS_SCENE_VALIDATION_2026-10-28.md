# 多 PhysicsScene 本地可行性验证

日期：2026-10-28。范围：验证仿真和隔离能力，不实现正式调度器，不启动模型或正式 eval。

本文保留当日探针结论；后续正式实现及其 GPU dynamics 二次 reset 反例见 [2026-10-29 实施说明](PHYSICS_SCENE_PARALLEL.md)。

## 结论

**一个 Kit/SimulationContext/Stage + 每 env 一个 PhysicsScene 可以实现独立停步和恢复。**
真实 RoboDojo 双 X5 资产、相机、缓存、区间事件、任务评分和控制队列已有本地集成证据。
但不能把当前单环境循环直接放进多 scene：初始化、碰撞过滤、状态缓存、事件和 final-score 都有必须适配的耦合点。

**当前安装版本的多 scene GPU tensor 管线不能采用。** 它会把 scene 0 的状态重复读给其他 scene；
单独创建 articulation view 也没有解决。CPU tensor/readback 是已找到的替代路径，不能静默继续使用错误读数。
这不等于禁止 GPU 渲染、GPU 模型推理，或禁止 GPU dynamics；这些是不同的开关。

| 路径 | 当前验证结果 |
| --- | --- |
| CPU dynamics + CPU tensor/readback + GPU RGB | 完整集成探针通过 |
| GPU dynamics + GPU tensor，`suppressReadback=True` | 明确失败：跨 scene 读数别名、USD/readback 陈旧 |
| GPU dynamics + CPU tensor/readback + GPU RGB | 完整真实资产集成探针通过；两个 scene 均启用 GPU dynamics |

环境：本机 RTX 5090 32GB，驱动 580.178.04，Isaac Sim 5.1.0，Omni PhysX 107.3.26，
Python 3.11，Torch 2.7.0+cu128。此处“真实机器人”指 RoboDojo 原始 X5 USD/控制配置，不是真机硬件。

## RGB 失败原因

旧探针停止 timeline 后，仅调用 `app.update()` 和非阻塞的 `annotator.get_data()`，
没有启动有效的 Replicator 采集调度，也没有记录失败缓冲区。旧探针的失败记录保留，不改写为通过。

新 A/B 测试记录到：

- timeline 停止、只调用 `app.update()`：RGB 为 `shape=[0]`，冷启动时 dispatcher 为 `None`，不是全黑的有效图像。
- 暖启动复查中全局 dispatcher 已有时间值，但目标相机仍返回空数组；全局 fence 还须配合目标 render product 的缓冲区就绪检查。
- 显式 `rep.orchestrator.step(delta_time=0, pause_timeline=True, wait_for_render=True)`：产出真正的 RGBA。
- USD 直接创建的相机和 `rep.create.camera()` 都可输出；128x128 和 400x400 都可输出。
- 启动采集后，再调用 `app.update()` 可以继续产出。小分辨率 DLSS 警告不是该空缓冲区问题的充分解释。
- 真实集成复用 RoboDojo `CameraManager`、`TiledCaptureManager`、`ObsManager`，
  两个 env 各 head/left-wrist/right-wrist，均为原始 640x480 分辨率。
- 启用三项 zero-delay 设置；每次渲染都比较前后真实 tensor 状态，两个 scene 的物理漂移均为 0。

dispatcher 时间只是渲染 fence，不能作为任一 env 的 sim_ts。
所有 scene 必须保持 `updateType=Disabled`，渲染调用不能负责推进物理。

## 实际验证

集成探针使用原始 `dual_x5.yml`、`ARX.usd` 和 `RobotManager.control_robot()`，两个 env 共四台机械臂；
没有加载 policy，也没有调用 IK/planner。`need_planner=False` 只为这个关节控制能力实验关闭无关的规划初始化。

| 项目 | 实测 |
| --- | --- |
| 所有者绑定 | 每 env 23 个 rigid body、24 个 collider；明确绑定各自 scene |
| 交替停步 | env0 单独 40 步、env1 单独 30 步、两者各 60 步；inactive 的关节/速度/连杆/物体漂移为 0 |
| 真实机器人连续性 | 相同初始状态和命令，连续 80 步与延后/分段恢复 80 步对照，CPU/GPU dynamics 两条 readback 路径最大误差均为 0 |
| 缓存 | 原 batched cache 可滞后约 0.018388 rad；逐 scene `ArticulationData` 刷新后关节误差为 0 |
| 速度历史 | inactive 的缓存时钟与 previous_joint_vel 不变；active joint_acc 与原始速度差分误差为 0 |
| 坐标 | 保留 env 间距；RobotManager 的 env-relative base pose 一致 |
| 相机与 state 流 | 两个局部时间分别 0.048s/0.020s，state seq 数为 13/6，camera 为 2/1 |
| 发布隔离 | 另一个 env 渲染和采样不会修改旧帧；暂停 env 的采样计数和缓存时间不变；验证相机 8ms 可见性延迟 |
| interval 事件 | 12/9 个局部 step 各触发 4/3 次，无 inactive 计时推进 |
| 随机事件 | 独立 timer generator 与 Torch callback RNG；两种不同交错调度下各 env 的触发步和随机值完全相同 |
| 物理接触事件 | CPU/GPU dynamics 路径分别 318/327 条，其中机器人-物体 220/229 条，两组均有接触，跨 env/非活动 scene 分发为 0 |
| 过程评分 | 原始 `is_moved`/`is_not_moved` 读取实际物理对象；query、trigger 和 parser 历史只更新 active env |
| 最终评分 | 原接口证实会消耗两个 env 的 final 条件；隔离 facade 只更新当前 env，score/success 分别保存 |
| 终止与计步 | 复用 TaskAdapter，env0 完成不会结束 env1；env1 失败不会改写 env0 结果；动作计数分别为 1/0 |
| 控制队列 | 原 `pop([0])` 会清空 env1；逐队列 pop 并复用补齐/prev_control 方法可保留 env1 |

独立数据容器必须先按原资产初始化语义调用 `update(0)`，之后仅在所属 scene fetch 完成后调用 `update(dt)`。
若不初始化差分历史，首个 joint_acc 的时间分母会错误；这不是物理停步失败。

## 找到的接入问题

1. **GPU tensor 多 scene 别名**：最小 probe 两个刚体实际位于 x=0、x=5，
   GPU tensor 却都返回 x=0；只推进 scene0 后，两个 articulation 都读为约 0.424495 rad。
   CPU tensor 在相同 GPU dynamics 下分别读到 0.424495 和 -0.024995 rad；推进 scene1 后后者变为 -0.632491 rad。
   scheduled 模式必须验证实际 tensor device 和 readback 配置，当前版本禁止 GPU tensor 路径。
2. **首次初始化必须分别预热**：Disabled scene 不会被默认全局 warm-up 推进。
   GPU tensor 在 scene 首次 step 前拒绝读 DOF velocity；owner 在资产缓存初始化前对每 scene 显式预热，预热不计入评测。
3. **碰撞过滤必须复制**：IsaacLab cloner 只在默认 scene 设置 `invertCollisionGroupFilter=True`。
   其他 scene 若保留默认 False，会屏蔽本 env 内部碰撞。复制该模式后两组机器人/桌面/物体接触均得到验证。
4. **变换同步不可省略**：fetch 后显式 `update_transformations_scene(scene_id, True, True)`，
   使 USD、挂载相机和基于 USD 的对象查询得到本 scene 的新状态。GPU suppressReadback 路径不能依赖它自动恢复正确观测。
5. **全局 reset 内隐步进**：`CameraManager.reset()`、`SceneManager.reload_envs()`/稳定化都会调用全局 sim_step；
   必须统一接到 scene owner。运行期不能绕回默认 `SimulationContext.step()`。
6. **资产 cache 是 batch 标量时间**：不能对原始 `scene.update(dt)` 调 N 次，也不能只改输出 env_idx。
   探针用逐 scene 数据容器和只读聚合状态视图验证；正式实现应提供明确的状态读取接口。
   不可把临时只读 `_data` facade 用于原资产的状态写入/reset，因为原写入方法依赖可变 cache。
7. **interval 原接口不支持 mask**：`EventManager.apply('interval', env_ids=...)` 明确抛错。
   需要 adapter 或最小接口扩展，只扣 active timers，只向 active env 分发。
   timer 和 callback RNG 也须逐 env 管理，不能让其他 env 消费共享随机数；探针验证了 Torch 路径，
   若实际 callback 使用 NumPy/Python/CUDA RNG 或自带状态，还须纳入同一作用域或明确拒绝该 callback。
   `is_global_time=True` 需要明确全局/scene-local 语义，不可静默变更；当前探针拒绝未定义的全局事件。
8. **接触报告默认关闭**：IsaacLab 设置 `/physics/disableContactProcessing=True`。
   验证或业务需要接触报告时须启用报告处理，不能把无回调误判为无物理碰撞。
9. **评分不是只过滤返回值**：final-check/final-score 和 get_reward 的副作用须按 env 隔离；
   `call_func_parser()` 还会在复制前修改共享条件字典，须先复制参数再注入 env_idx。
10. **队列 API 有额外清理语义**：避开 `ControlManager.get_empty([i])`/`pop([i])` 的其他 env 清队列路径。

这些问题不要求改模型或 IK 算法，但需要 AsyncSim 的 owner/state/event/task adapter 与初始化接线。
若使用上游扩展，应限于通用 hook/mask/state-provider，不改任务成功条件和评分算法。

## 证据与复现

原始证据保存在 gitignored 的 `async_eval_result/multiscene_validation_20261028/`：

- `common.py`：隔离启动环境、超时 supervisor、日志、通过标记校验。
- `rgb.py` 和 `rgb-confirm/`：RGB A/B，帧尺寸/数值/dispatcher 遥测和 PNG。
- `tensor.py`、`tensor-{gpu,cpu}/report.json`：独立于 IsaacLab cache 的 tensor 管线反例/对照。
- `integration.py`、`integration-{cpu,hybrid}/report.json`：真实资产集成、图片、机器人参考轨迹及事件明细。
- `gpu-tensor-failure.json`/`.log`：真实机器人 GPU tensor 管线失败证据。

在仓库根目录顺序执行，不并发启动 Kit：

```bash
PY=/home/jw/miniconda3/envs/RoboDojo/bin/python
$PY -u async_eval_result/multiscene_validation_20261028/common.py rgb
$PY -u async_eval_result/multiscene_validation_20261028/common.py tensor --pipeline gpu
$PY -u async_eval_result/multiscene_validation_20261028/common.py tensor --pipeline cpu
$PY -u async_eval_result/multiscene_validation_20261028/common.py integration --mode cpu
$PY -u async_eval_result/multiscene_validation_20261028/common.py integration --mode hybrid
```

tensor probe 的 `passed` 指诊断运行完成，不代表 GPU tensor 隔离通过；须阅读两组数值。
supervisor 不仅检查退出码，还检查子进程末尾的真实通过标记，避免 Kit fast-exit 的 0 返回码掩盖断言失败。
最早 RGB A/B 因探针 numpy bool 序列化错误异常退出，其图像证据保留；最终确认以 `rgb-confirm/` 为准。

既有单环境原子动作、完整 chunk、motor control 回归：45 tests 通过。
没有修改 RoboDojo/ManiMux 生产源码，也没有提交或推送代码。

## 结论边界

这里确定的是 rigid/articulation 任务的多 scene 调度基础可实现，不是正式并行 eval 已经实现。
未验证 deformable/布料、粒子/流体、全部任务资产、真实抓取成功率、深度流、
Pi05/RTC 批推理、完整 IK 插值链路、8-env 显存和吞吐收益。
这些能力不因本探针通过而默认支持，正式接入须分别验收，旧原子动作等功能继续保留。
