# Xiaomi XR1：Hugging Face 新版 checkpoint

当前 AsyncSim 配方使用 Hugging Face 的 30 步 XR1 权重，以及 XPolicyLab fork
现有的 `xr1/mibot/` 模型和 RTC 采样实现。旧版兼容目录、入口和专用测试已删除。

## 权重与配置

- 数据集：`https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo`。
- 固定 revision：`35efbc7dedfdbeeb6e95fb749bd885d73d483e41`。
- 远端目录：`ckpt/RoboDojo/Xiaomi_Robotics_1/RoboDojo-sim-arx_x5-ee-0/`。
- 本地目录：`manimux/checkpoints/finetuned/robodojo_xr1/`。
- 模型配置：`type='xr1'`，状态 `(1, 60)`，动作 `(30, 60)`。
- 权重 SHA256：`0d32a4d31fc1c7f2a12d012fdc2713778b812dadda39123371a70e12b57448d3`。
- `config.py` SHA256：`92902045bd905b381f659e13e251e7159b186ea87044bdf3f97aa0a6ed8fef23`。

本机通过 HF 镜像传输官方固定 revision 的文件，依据 HF LFS SHA256 校验；
来源、文件列表和下载时的校验结果保存在权重目录中的 `source_manifest.json`。
运行时采用 fork 原版加载流程。权重、下载缓存和评测产物均不进入代码提交。

新版图像预处理、提示词、状态分位数归一化和动作均值/方差均来自现有新版实现及
checkpoint 配套 `config.py`。夹爪动作位于 6/14，属于相对观测的增量；所有 30 步
末端动作均相对于同一个观测锚点。X5 适配器按 `R_mibot = R_link6 @ P` 还原目标，
经过现有 FK/IK 转成绝对关节目标，夹爪在输出边界裁剪。整段计划任一步 IK 失败即拒绝。

## 模型与运行时

继续使用 XPolicyLab 的 `Model`、共享 WebSocket server 和 ManiMux
`xpolicylab_ws` client。没有另一套模型实现。现有 `get_action_rtc()` 与
`rtc_condition()` 提供 RTC 条件引导；X5 适配器将未执行的关节轨迹转换到新观测
锚点下的 60 维末端增量，再由模型归一化。

`robodojo_xr1_insert_key.yaml` 当前选择 RTC、30 步预测、12 步执行窗口、
`initial_delay_policy_steps=0`、`beta=9.1` 和过时动作裁剪。模型动作间隔及控制周期
为 40 ms，三路相机 25 Hz，物理步长 4 ms。零延迟 profile 的观测和控制注入延迟
均为 0；实际计算和调度耗时仍存在。

`model.py`、模型核心 `xr1.py`、原生加载器 `deploy.py` 和模型 README 已恢复到
fork HEAD。当前使用原版 Flash Attention 2 和 `strict=True` 权重加载；
reset 按原版清空观测缓存。服务身份检查仅使用共享服务器原本提供的字段，
包括模型名、任务、checkpoint 来源和名称、动作长度与动作类型。

## 环境

| 进程 | Python |
| --- | --- |
| XR1 模型 | `manimux/envs/xr1/.venv/bin/python`，模型自己的 uv 环境 |
| ManiMux 控制端 | `manimux/envs/arx_x5/.venv/bin/python`，独立 uv 环境 |
| RoboDojo 仿真 | `/home/jw/miniconda3/envs/RoboDojo/bin/python` |

模型项目、锁文件和环境安装脚本位于 `manimux/XPolicyLab/policy/Xiaomi_Robotics_1/`。
模型使用 uv 管理的 Python 3.12，包含 Triton/Liger 编译所需 `Python.h`。
Flash Attention 2 使用官方 2.8.3 预编译包，匹配 Linux x86_64、Python 3.12、
PyTorch 2.8、CUDA 12 和 C++11 ABI；依赖保存在 uv 项目中。
本地 Qwen3-VL 处理器仍在 `manimux/checkpoints/pretrained/qwen3_vl_4b_processor/`。

需要重建模型环境时，在 AsyncSim 根目录执行：

```bash
export XR1_VENV="$PWD/manimux/envs/xr1/.venv"
export UV_PYTHON_INSTALL_DIR="$PWD/manimux/envs/xr1/python"
bash manimux/XPolicyLab/policy/Xiaomi_Robotics_1/setup_uv_inference.sh
```

## insert_tubes：default 串行 100 次评测

从 AsyncSim 根目录执行：

```bash
bash scripts/run_xr1_insert_tubes_default_serial_100.sh
```

末尾加 `--plan` 可只检查环境、配置、布局与续跑进度。脚本自动启动并清理自己的
模型和仿真进程，使用上表的三个独立环境。默认使用 HF 新权重、default 采样、
serial 调度、30 步 chunk、25 Hz 控制和零注入延迟，每轮最多 500 个评测步。
串行推理期间不下发新命令，仿真继续保持上一目标；真实推理耗时仍然存在。

配置：`manimux/manimux/configs/experiments/asyncsim/robodojo_xr1_insert_tubes_default_serial.yaml`。
输出：`async_eval_result/xr1_insert_tubes_default_serial_aligned_zero_delay_100/`；模型、仿真和
控制端日志在 `logs/`，各轮结果与三路相机视频按 `eval_seed*/` 分目录保存。
完成后生成 `combined-summary.json`。可通过 `OUTPUT_ROOT=/新目录` 单独开始另一批。

复用已有批量脚本：先用 eval-seed 0 的 55 个布局，再用 1、2 补足 100 个完整
episode；任务失败计入次数。相同输出目录再次启动会校验配置与模型身份并续跑，
中断产物会归档。布局连续两次不稳定后保留证据并换布局，其他错误不会静默跳过。
已有批次运行时不要同时启动第二份。

## 仿真时钟、计步和夹爪语义

评测步按 RoboDojo 原控制周期计数，与收到多少命令无关：物理步为 4 ms，
每完成 10 个物理步计一个 40 ms 评测步，再更新 reward 和 success。
因此 `insert_tubes` 的 500 步上限是 reset/初始化完成后的 20 秒仿真时间；
推理等待、重复目标和 `safe_hold` 也消耗该时间。`action_count` 为兼容既有结果格式
保留，含义是评测步；`extra.evaluation_steps` 和 `extra.evaluation_dt_s` 显式记录该语义。
实际命令提交/应用数量和物理 tick 数分别在 `_async_metrics.json` 的
`commands` 与 `ticks` 中记录。

ManiMux 的时间线及控制提交都使用仿真时钟，同一 40 ms 时隙最多提交一次。
墙钟只用于轮询和实际超时；漏掉的时隙跳过并记录 `control_periods_skipped`，
不会补发一串历史命令。policy worker 在 episode reset 前完成连接和准备。
`max_command_submissions=1000` 是单独的命令保护上限，不是任务计步依据。

XR1 的模型输入和夹爪增量锚点采用原始 `proprio.joint_state` 中有效的夹爪
控制目标，手臂 FK 仍采用实测关节。该原始流与 canonical 流均为 250 Hz，
从同一次原子快照读取。canonical 流继续保留真实夹爪反馈，供执行器和安全检查使用；
不以最后发送、但可能尚未生效的 ManiMux 命令替代观测。模型输入与实测关节、
原始流帧号和采集时间在 `_audit.json` 的 `inference_submitted` 事件中记录。

旧目录 `xr1_insert_tubes_default_serial_zero_delay_100` 完成了 49/100，布局 49
因 `safe_hold` 中止。旧计步依赖新命令，仿真时长不足以作为当前固定周期评测的对照，
新脚本默认使用新目录；profile/experiment 的哈希变化也会拒绝向旧结果续写。
本次修复不改变 IK 或 RoboDojo 的成功条件。异步时间线与原同步评测的控制插值
仍有差异，因此正确计时及夹爪语义不等同于插管任务成功。

## insert_key RTC 手动启动命令

以下三个终端均从 `/home/jw/Documents/AsyncSim` 执行。18765/18766 端口及 GPU
需要可用；已有 Pi_05 批量评测运行时，先让其结束。

终端一，模型服务；末尾加 `--check` 可仅检查配置与文件路径：

```bash
PYTHONPATH=manimux HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  manimux/envs/xr1/.venv/bin/python -m manimux.servers.asyncsim_xr1 \
  --experiment manimux/manimux/configs/experiments/asyncsim/robodojo_xr1_insert_key.yaml \
  --local manimux/manimux/configs/local/asyncsim_xr1.example.yaml
```

终端二，RoboDojo：

```bash
/home/jw/miniconda3/envs/RoboDojo/bin/python scripts/run_robodojo_async_server.py \
  --task-name insert_key --env-cfg arx_x5 \
  --profile async_config/profiles/manimux_xr1_zero_delay.yml \
  --eval-seed 0 --num-envs 1 --device-id 0 --host 127.0.0.1 --port 18765 \
  --tick-interval 0.004 --headless --enable_cameras
```

终端三，单次评测：

```bash
PYTHONPATH=manimux manimux/envs/arx_x5/.venv/bin/python scripts/run_async_benchmark.py \
  --experiment manimux/manimux/configs/experiments/asyncsim/robodojo_xr1_insert_key.yaml \
  --local manimux/manimux/configs/local/asyncsim_xr1.example.yaml \
  --task insert_key --policy Xiaomi_Robotics_1 \
  --checkpoint HF-RoboDojo-sim-arx_x5-ee-0-35efbc7 \
  --profile async_config/profiles/manimux_xr1_zero_delay.yml \
  --seeds 0 --output async_eval_result/xr1_hf_rtc --timeout 900
```

## 验证记录

2026-10-09 HF 下载与迁移时完成以下检查：

- 11,004,717,357 字节完整权重及配套配置的 SHA256 与 HF 发布值一致。
- 使用模型自己的 uv 环境，通过原生加载器在 CPU 上严格加载全部 1,135 个
  权重张量，合计 5,502,178,816 个参数，BF16，无缺失或多余参数。
- 实际处理器完成三路 RGB 和 `(1, 1, 60)` 状态的批处理构建；reset 清空缓存。
- 实际模型通过共享服务器 HELLO 声明 `default`、`rtc`；完整后端身份匹配当前
  ManiMux 配置，动作形状 `(30, 60)`，五步采样，SDPA，推理 seed 0。
- 新版原生输出、RTC 梯度引导、重置和哈希校验 4 项测试，以及 X5 FK/IK、
  30 步 RTC 条件往返等 6 项测试通过；项目异步单元测试通过。

证据：`async_eval_result/xr1_hf_validation/checkpoint_validation.json` 及同目录日志。
该记录生成于此次四文件回退之前，使用当时的 SDPA、meta 初始化和扩展元数据；
它证明下载权重与模型参数匹配，不代表回退后的 Flash Attention 2 推理已验证。
回退后运行原生动作、RTC 引导、缓存 reset 和 X5 条件转换测试。
这 9 项测试均通过；Flash Attention 2.8.3 已在模型自己的 uv 环境安装，并在
RTX 5090 上通过小张量前向、反向及与 PyTorch 数学实现的输出对比。
随后已使用原版 Flash Attention 2 完成新版 HF 模型的 GPU 推理及 `insert_tubes`
真实闭环。2026-10-09 的 default 串行复跑共应用 500 条命令，16 次推理，
没有推理期间下发命令或 chunk 重叠，命令拒绝/过期均为 0；任务得分 0，未成功插管。
三路视频均可解码。证据：
`async_eval_result/xr1_insert_tubes_default_serial_zero_delay_20261009_run2/RESULT.zh-CN.md`。

计步与夹爪修复后的独立单次验证：
`async_eval_result/xr1_insert_tubes_aligned_single_final_20261009/RESULT.zh-CN.md`。
eval-seed 0 / 布局 0，default + serial，零注入延迟。500 个评测步对应 5000 个
物理步及 20 秒仿真时间；实际提交/应用 456 条命令，16 个计划全部接受，
没有重复控制时隙、推理期间下发、命令拒绝或过期。命令间隔中位数 40 ms，
范围 20–124 ms，反映真实 RPC/调度及串行推理等待，不代表无计算耗时或严格无抖动。
得分 20，未成功插管。三路视频各 501 帧、640×480、25 fps，完整解码通过。
运行时图像与策略采样仍存在实际时间差；不能把本轮结论扩展成插值已完全对齐或抓持问题已消失。

回归：控制端 uv 环境 136 项通过、2 项条件跳过；需要 matplotlib 的绘图测试
另用 RoboDojo 环境验证，4 项通过。旧 49 轮批次没有续跑，新单次结果单独保留。

历史目录 `async_eval_result/xr1_zero_delay_uv/` 是之前使用 ModelScope 旧版的
rollout，不能作为当前 HF 新版的任务成功率或 RTC 推理证据。
