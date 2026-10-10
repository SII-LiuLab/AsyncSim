#!/usr/bin/env bash
# 新版 HF XR1：default 采样、串行调度、零注入延迟；复用已有的 100 次评测与续跑流程。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TASK=insert_tubes
export POLICY_NAME=Xiaomi_Robotics_1
export CHECKPOINT=HF-RoboDojo-sim-arx_x5-ee-0-35efbc7
export MODEL_SERVER_MODULE=manimux.servers.asyncsim_xr1
export MODEL_LOG_NAME=xr1_model.log
export INFERENCE_MODE=default
export INFERENCE_SCHEDULE=serial
export LAUNCHER_NAME=scripts/run_xr1_insert_tubes_default_serial_100.sh
export EXPERIMENT="${EXPERIMENT:-$ROOT/manimux/manimux/configs/experiments/asyncsim/robodojo_xr1_insert_tubes_default_serial.yaml}"
export LOCAL="${LOCAL:-$ROOT/manimux/manimux/configs/local/asyncsim_xr1.example.yaml}"
export PROFILE="${PROFILE:-$ROOT/async_config/profiles/manimux_xr1_zero_delay.yml}"
export MODEL_PYTHON="${MODEL_PYTHON:-$ROOT/manimux/envs/xr1/.venv/bin/python}"
export RUNNER_PYTHON="${RUNNER_PYTHON:-$ROOT/manimux/envs/arx_x5/.venv/bin/python}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/async_eval_result/xr1_insert_tubes_default_serial_aligned_zero_delay_100}"
export EPISODE_TIMEOUT_S="${EPISODE_TIMEOUT_S:-900}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

exec bash "$ROOT/scripts/run_pi05_fold_clothes_rtc_100.sh" "$@"
