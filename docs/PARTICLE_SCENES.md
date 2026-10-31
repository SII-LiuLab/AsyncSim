# 粒子场景归属绑定

2026-10-31，本机 RTX 5090，Isaac Sim 5.1 / PhysX 107.3。
本实现已从消融工作区同步到主工作区，仅扩展 AsyncSim 自有仿真适配器；
粒子绑定不修改上游 RoboDojo、策略模型或控制链。下列真实仿真验收记录来自消融工作区，
不代表本次合并后重新运行了完整模型评测。

## 绑定契约

原生衣物 mesh 或流体 PointInstancer 的 `physxParticle:particleSystem` 关系保持原样。
`PhysicsSceneAdapter.bind_particle_object(env_id, system_path, particle_paths)` 将系统的
`simulationOwner` 指向 `scene_paths[env_id]`。环境身份来自创建参数，粒子集路径必须在该环境根目录内；
系统可以位于 `/Particle_Attribute` 下，不靠其目录名推断身份。

系统和粒子集记录属于当前 adapter/stage。允许同环境多个对象共享系统，禁止跨环境共享。
粒子集必须恰好指向一个存在的系统，系统必须已登记并拥有正确 owner。
修改后的关系、未登记的粒子、缺失系统和未支持的 deformable schema 均报错。
重复绑定正确关系不写 USD，不增加物理步。

`ScheduledRoboDojoMixin` 仅在 group 初始化时创建粒子对象，调用原生构造后立即绑定并校验。
后续现有拓扑刷新负责 flush 和句柄更新。粒子绑定没有进入控制周期，也没有额外调用 simulate。
原生删除粒子对象后解除该粒子集登记，保留同环境仍存的共享系统。
整组关闭 stage 后清空全部登记；下一组创建新的 adapter、stage、相机和对象。

## 运行条件

- 多场景入口及 adapter 默认使用 GPU dynamics；仍可显式选择 CPU，但粒子任务在构造前会拒绝 CPU dynamics。
- 状态仍用 CPU tensors/readback，`use_fabric=False`、`suppressReadback=False`。
- 开启 `updateToUsd`、`updateParticlesToUsd`、`updateVelocitiesToUsd`。
- PhysicsScene 的 `updateType=Disabled`，仍由已有逐场景 simulate/fetch/update 接口推进。
- 原生衣物 `sample_mesh_vertices` 和流体 `get_particle_positions` 读取当前 USD 状态。
- 刚体任务也默认使用 GPU dynamics；不以此宣称 CPU/GPU 的逐点轨迹或成功率完全相同。
- 本次不部署或重启 QZ 实验，不改变模型控制配置。

## 验收记录

产物目录：`deployment/cloth_multiscene_local_20261030/`。

| 检查 | 证据与结果 |
| --- | --- |
| 生命周期、reset、调度、状态、stage 重建回归 | RoboDojo Python 下 55 项全部通过，无跳过 |
| 真实 USD 的绑定及错误归属检查 | `tests/test_particle_ownership_usd.py`，14 项在 Isaac 进程内全部通过，见 `gpu-origin0-v1` |
| 正式 install/bind_owners 路径 | `gpu-production-bind-v1`，四环境各 10410 衣物顶点及 64 流体粒子，两个 stage generation 通过 |
| 完整 fold_clothes 场景 | `fold-task-v3`，保存布局 0/1/2/3，四环境、两次完整创建/关闭通过 |
| 完整 pour_liquid_into_cup 场景 | `fluid-task-v1`，保存布局 0/1/2/3，四环境、两次完整创建/关闭通过 |
| 四场景同坐标对照 | `gpu-origin0-v1`，两组在第 20 步的衣物顶点差异均为 0；暂停和渲染隔离均通过 |
| 单场景同坐标对照 | `gpu-single-origin0-v2`，与上述四场景的第 20 步顶点逐值一致，两轮最大坐标差均为 0 |

完整衣物与倒液体场景每组：纯生产渲染前后粒子位置/可用速度变化为 0；暂停 env3 12 tick 时状态变化为 0；
最终实际步数 `[23,23,23,11]`，仿真时间 `[0.092,0.092,0.092,0.044]` 秒。
原生奖励读取及三路相机有效帧通过。关闭后的粒子登记为空，下一组使用不同 stage 标识。
此检查不运行模型，没有新增任务成功率结果，也不等同于完整机器人抓取/折叠策略验收。

本机探针前两次完整场景启动在相机解包处崩溃。崩溃栈位于 CameraView 的 Warp reshape 内核；
诊断启动器没有设置 IsaacLab 的 `/isaaclab/render/offscreen`，使 headless 的 render 不产图。
探针补齐正式 `--enable_cameras` 入口对应设置后通过。没有为此修改上游相机源码。
原生运行中的布料参数警告保留在日志中，不能仅凭通过状态推断所有布料重置细节与单环境逐点一致。
倒液体资产的嵌套刚体层级警告也保留，未修改其资产或原生物理构造；本次没有验收倒液体策略成功率。

## 坐标与验证边界

前期不同世界坐标（间距 2 m）的四场景真实衣物在第 20 步有约 0.64 mm 最大坐标差。
保持四个独立 PhysicsScene、物理参数和相同步数，仅把世界坐标设为相同后，该差异变为 0。
再与一个 PhysicsScene 的同坐标测试比较，两个 generation 的所有 10410 顶点均逐值一致。
这将本诊断中的差异定位到坐标平移相关的数值行为，而非场景数量本身或调度多走物理步；
没有据此证明完整机器人 rollout 的逐点等价或策略成功率等价。
相同坐标只用于物理诊断，共享 stage 中的渲染几何会重叠，正式环境间距保持不变。

`gpu-origin0-v1` 的父进程被 SIGTERM 终止（原因未确定），worker 独立完成并写出 `passed=true`；
随后确认 worker 已退出。该轮缺少父进程生成的 process.json，结论依据实际结果文件及粒子数组。
单场景 v1 在 Kit 启动时出现 `std::system_error: Invalid argument`，尚未执行测试；新缓存目录的 v2 完成。
所有本地仿真进程在验收结束后均已退出。

完整测试集另执行了 `unittest discover -s tests -q`：511 项，46 项 error、33 项 skipped。
它没有全绿，错误包括模拟环境缺少 mujoco、WebSocket 版本不接受 ping_timeout、工作区缺失迁移/训练脚本，
以及未修改的 compat_eef 控制链测试缺少 `executed_interpolation_ticks` 字段。
本次没有修改这些模块或安装额外依赖；不能用相关 55 项通过代表全仓通过。
RoboDojo doctor 在指定 RoboDojo Python 的 PATH 后通过（12 pass，4 项按参数跳过），54 项任务清单校验通过；
官方 eval 入口 dry-run 通过，仅验证命令生成，使用占位 checkpoint 路径且未启动策略。

## 复现

```bash
PYTHONPATH="$PWD/manimux:$PWD" /home/jw/miniconda3/envs/RoboDojo/bin/python -m unittest -q \
  tests.test_particle_lifecycle tests.test_scheduled_reset_recovery \
  tests.test_multi_scene_stepper tests.test_scene_state_adapter \
  tests.test_group_stage_rebuild tests.test_scheduled_eval tests.test_scheduled_server

.venv/bin/python deployment/cloth_multiscene_local_20261030/task_probe.py \
  --task fold_clothes --num-envs 4 --output /tmp/new-fold-particle-test
```

真实 USD 测试由 task_probe 在 Isaac 初始化后运行；普通 Python 测试发现时明确跳过。
输出目录必须全新。每次保存有效源码 SHA256、结果、过程日志及相机截图。
`task_probe` 使用 motor 状态/命令适配接口但不加载 policy/IK，不以此宣称多模型控制链验收。
