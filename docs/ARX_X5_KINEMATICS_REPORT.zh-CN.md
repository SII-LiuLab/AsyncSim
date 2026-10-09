# ARX X5 离线 FK/IK 与 RoboDojo 对齐验证

日期：2026-10-08。第一阶段已完成：ManiMux 可通过现有 `RobotModel` 加载 X5
双臂离线运动学，FK 与 RoboDojo 原始 URDF、USD 及实际 PhysX 反馈一致。
本阶段没有接入 XR1 模型推理或执行策略任务。

## 实现与边界

- 组件：`manimux/manimux/embodiments/arm/arx_x5/`。
- 装配：`manimux/manimux/configs/embodiment/robot/arx_x5_dual.yaml`。
- 每臂 6 个弧度关节与 1 个归一化夹爪；末端为 `link6`，基准为各臂 `base_link`。
- 复用 `ManipulatorKinematicsBase`、`ArmModel`、`RobotModel`，通过组件配置加载；
  不需要运行时添加 X5 分支。组件仅提供离线模型。
- 使用 MuJoCo FK 和 Mink/Quadprog 局部 IK，保留原始 URDF 关节位置限位。
  默认验收阈值为位置 10 微米、姿态 100 微弧度，最多 200 次迭代。
- IK 成功时返回完整 7 维目标；不可达、停滞、迭代耗尽或初值越限时返回失败且不泄漏候选解。

RoboDojo 的 `get_real_endpose()` 返回场景坐标中的 `link6`；比较时用实测
`base_link` 位姿将离线 FK 转换到世界坐标。配置中的 0.145 m `gripper_bias`
不属于这一末端定义，未加入模型。XR1/MiBot 的轴重定义留给下一阶段策略适配器。

夹爪命令采用 `-0.01 + 0.054 * opening` 米，0 表示闭合命令，1 表示张开命令。
USD/URDF 的物理手指限位为 `[0, 0.044]` 米，命令闭合过行程与实际反馈不能混同；
两者都不影响 `link6` 几何。第一阶段验证不评估夹持力或闭合控制效果。

## 验证结果

随机种子为 23。误差均为最大值，姿态误差使用相对旋转角。

| 验证 | 样本 | 最大位置误差 | 最大姿态误差 | 结果 |
|---|---:|---:|---:|---|
| 原始 URDF 独立变换链 vs MuJoCo FK | 256 | 2.50e-16 m | 6.57e-16 rad | 通过 |
| 原始 USD 关节局部帧链 vs MuJoCo FK | 256 | 3.68e-8 m | 2.12e-7 rad | 通过 |
| Isaac/PhysX 实测反馈 vs 离线 FK | 64（两臂各 32） | 3.08e-7 m | 1.72e-6 rad | 通过 |
| 邻近初值 IK→FK | 256 | 9.89e-6 m | 8.00e-5 rad | 256/256 收敛 |

USD 与 URDF 限位的最大差异为 5.49e-7 rad，来自存储精度。
IK 目标关节采样范围为 `[-2.4, 2.4]` rad，初值相对目标各关节扰动不超过
0.025 rad。该组局部求解的中位耗时约 0.15 ms、P95 约 0.20 ms；这不是模型推理、
完整 chunk 解码或全局搜索性能。

另有 10 项针对性单元测试全部通过，覆盖真实装配配置、零姿态、夹爪语义、
邻近初值求解、65 步连续轨迹、限位附近目标、不可达目标及失败恢复、迭代耗尽、
固定坐标约束和非法输入。CPU 核验环境缺少可选 Mink/Quadprog 时这些测试显式跳过。
原有 canonical RoboDojo 动作映射的 7 项测试及新增代码静态检查也全部通过。

PhysX 检查使用 RoboDojo 原始 `get_robot_config()` 和 `dual_x5.yml` 的双臂安装位姿，
通过 IsaacLab `Articulation` 创建两个 X5，推进物理后读取实际关节和刚体位姿，
没有用下发目标冒充反馈。该检查未加载完整任务、相机或策略。
首次采集在完成数据写入后遇到 Kit 的默认退出等待，已终止该次等待。禁用
Replicator 等待仍未解决，独立采集脚本因此使用官方 `close(skip_cleanup=True)`
快速退出 API；它只在 JSON 同步写完或采集抛出异常后关闭本进程。
修改后用两臂各 1 组采样复核，数据正常写出、进程退出码为 0，无残留采集进程。
本地 wheel 构建也已通过，确认包含 X5 运动学描述、代码、双臂配置和来源许可证。

## 来源与证据

资产仓库为 Hugging Face `RoboDojo-Benchmark/RoboDojo`，本地 revision：
`43dacb13d3051a9ccd421f4e7e08e4e3eb29dfab`。精简描述保留关节/惯性参数，移除了
相机分支和视觉/碰撞网格；来源与 Apache-2.0 许可已记录在 ManiMux 第三方声明中。

原始 `X5A.urdf` SHA256：
`7aaa308a1a5b6a213d914db86ba09ddd6252f25cb498ac9a148bfa6c7166a423`。

本次输出位于 `async_eval_result/arx_x5_kinematics/2026-10-08/`：

- `validation.json`：完整比对、IK 数值与原始资产哈希。
- `isaac_samples.json`：逐样本实测关节和 base/link6 位姿。
- `isaac.log`：Isaac 启动、采集与退出日志。
- `offline.json`：不含 PhysX 反馈的独立离线比对。

## 复现

以下命令在 AsyncSim 根目录执行。`uv` 应在 PATH，验证环境与 RoboDojo 环境分开。

```bash
uv venv --python 3.12 manimux/envs/arx_x5/.venv
uv pip install --python manimux/envs/arx_x5/.venv/bin/python \
  -e './manimux[arx-x5-ik]' pytest usd-core

manimux/envs/arx_x5/.venv/bin/python -m unittest discover \
  -s tests -p test_arx_x5_kinematics.py -v

# 使用已安装 IsaacLab/RoboDojo 的 Python；以下为本机路径。
/home/jw/miniconda3/envs/RoboDojo/bin/python scripts/capture_arx_x5_isaac.py \
  --headless --device cuda:0 --samples 32 --seed 23 \
  --output async_eval_result/arx_x5_kinematics/isaac_samples.json

manimux/envs/arx_x5/.venv/bin/python scripts/validate_arx_x5_kinematics.py \
  --isaac-samples async_eval_result/arx_x5_kinematics/isaac_samples.json \
  --output async_eval_result/arx_x5_kinematics/validation.json
```

实际验证使用 Python 3.12、MuJoCo 3.15.0、Mink 1.3.0、Quadprog 0.1.13；
PhysX 采集使用本机原有 RoboDojo Python 3.11/Isaac 环境。

## 下一阶段

运动学层已具备进入 XR1 适配阶段的证据。下一步需要接入 XR1 的观测锚点、
MiBot 末端轴变换、夹爪增量和 chunk 解码，再准备官方 X5 checkpoint 与模型环境。
尚未验证全局 IK 收敛、碰撞规划、动态可行性、真机控制或 XR1 任务成功率；本求解器
提供局部位姿 IK，不等价于 RoboDojo/cuRobo 的碰撞感知规划器。
