#!/usr/bin/env bash
# 复用同一评测循环运行 100 个完整布局；默认 Pi05 RTC，其他入口通过环境变量配置。
# Try eval-seed 0 first, then 1 and 2 for replacement layouts. Keep output
# separate: benchmark run IDs do not encode the RoboDojo eval-seed directory.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TASK="${TASK:-fold_clothes}"
case "$TASK" in
    fold_clothes|insert_tubes|build_tower) ;;
    *) printf 'ERROR: unsupported RoboDojo task: %s\n' "$TASK" >&2; exit 1 ;;
esac
EXPERIMENT="${EXPERIMENT:-$ROOT/manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_${TASK}_rtc.yaml}"
LOCAL="${LOCAL:-$ROOT/manimux/manimux/configs/local/asyncsim_pi05.example.yaml}"
PROFILE="${PROFILE:-$ROOT/async_config/profiles/manimux_pi05_fixed_delay.yml}"
MODEL_PYTHON="${MODEL_PYTHON:-$ROOT/manimux/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python}"
POLICY_NAME="${POLICY_NAME:-Pi_05}"
CHECKPOINT="${CHECKPOINT:-RoboDojo-sim-arx_x5-joint-0/59999}"
MODEL_SERVER_MODULE="${MODEL_SERVER_MODULE:-manimux.servers.asyncsim_pi05}"
MODEL_LOG_NAME="${MODEL_LOG_NAME:-pi05_model.log}"
INFERENCE_MODE="${INFERENCE_MODE:-rtc}"
INFERENCE_SCHEDULE="${INFERENCE_SCHEDULE:-deadline}"
EPISODE_TIMEOUT_S="${EPISODE_TIMEOUT_S:-3600}"
ROBODOJO_PYTHON="${ROBODOJO_PYTHON:-/home/jw/miniconda3/envs/RoboDojo/bin/python}"
RUNNER_PYTHON="${RUNNER_PYTHON:-$ROOT/.venv/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/async_eval_result/pi05_${TASK}_rtc_100}"
RUNNER_EXTRA_PYTHONPATH="${RUNNER_EXTRA_PYTHONPATH:-}"
RUNNER_PYTHONPATH="$ROOT/manimux:$ROOT"
if [[ -n "$RUNNER_EXTRA_PYTHONPATH" ]]; then
    RUNNER_PYTHONPATH="$RUNNER_EXTRA_PYTHONPATH:$RUNNER_PYTHONPATH"
fi

if [[ "$OUTPUT_ROOT" != /* ]]; then
    OUTPUT_ROOT="$ROOT/$OUTPUT_ROOT"
fi

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

preflight() {
    [[ -x "$MODEL_PYTHON" ]] || die "missing model Python: $MODEL_PYTHON"
    [[ -x "$ROBODOJO_PYTHON" ]] || die "missing RoboDojo Python: $ROBODOJO_PYTHON"
    [[ -x "$RUNNER_PYTHON" ]] || die "missing runner Python: $RUNNER_PYTHON; run ./scripts/setup_pi05_eval_env.sh once"
    [[ -f "$EXPERIMENT" && -f "$LOCAL" && -f "$PROFILE" ]] || die "experiment, station, or profile is missing"
    PYTHONPATH="$RUNNER_PYTHONPATH" "$RUNNER_PYTHON" -c '
import sys
import zarr
import async_benchmark
import manimux.runtime.asyncsim
from manimux.cli import load_config
load_config(sys.argv[1], local=sys.argv[2])
' "$EXPERIMENT" "$LOCAL" || die "runner dependencies or ManiMux experiment are invalid for $RUNNER_PYTHON; run ./scripts/setup_pi05_eval_env.sh"
    PYTHONPATH="$ROOT/manimux" "$MODEL_PYTHON" -m "$MODEL_SERVER_MODULE" \
        --experiment "$EXPERIMENT" --local "$LOCAL" --check
    printf 'Preflight OK: %s %s (%s, %s).\n' "$POLICY_NAME" "$TASK" "$INFERENCE_MODE" "$INFERENCE_SCHEDULE"
}

state_tool() {
    PYTHONPATH="$RUNNER_PYTHONPATH" "$RUNNER_PYTHON" "$ROOT/scripts/pi05_insert_key_eval_state.py" \
        --root "$OUTPUT_ROOT" --profile "$PROFILE" --experiment "$EXPERIMENT" \
        --layouts-root "$ROOT/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5" \
        --task "$TASK" --policy "$POLICY_NAME" --checkpoint "$CHECKPOINT" \
        --inference "$INFERENCE_MODE" --inference-schedule "$INFERENCE_SCHEDULE" \
        --layout-count 55 --target 100 "$@"
}

port_is_open() {
    "$ROBODOJO_PYTHON" -c '
import socket, sys
with socket.socket() as sock:
    sock.settimeout(0.5)
    sys.exit(sock.connect_ex(("127.0.0.1", int(sys.argv[1]))) != 0)
' "$1"
}

stop_service() {
    local pid="${1:-}" attempt
    [[ -n "$pid" ]] || return 0
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        for ((attempt = 0; attempt < 60; attempt++)); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$pid" 2>/dev/null; then
            printf 'Service PID %s did not exit after 60s; stopping it.\n' "$pid" >&2
            kill -KILL "$pid" 2>/dev/null || true
        fi
    fi
    wait "$pid" 2>/dev/null || true
}

policy_pid=""
sim_pid=""
cleanup() {
    local status=$?
    trap - EXIT
    stop_service "$sim_pid"
    stop_service "$policy_pid"
    if ((status != 0)); then
        printf 'Run stopped (status %s). Logs: %s/logs\n' "$status" "$OUTPUT_ROOT" >&2
    fi
}

wait_for_port() {
    local pid="$1" port="$2" label="$3" timeout="$4" log="$5"
    local deadline=$((SECONDS + timeout))
    while ((SECONDS < deadline)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            tail -n 40 "$log" >&2 || true
            die "$label exited before listening on port $port"
        fi
        if port_is_open "$port"; then
            sleep 1
            kill -0 "$pid" 2>/dev/null || die "$label exited after binding port $port; see $log"
            return 0
        fi
        sleep 2
    done
    tail -n 40 "$log" >&2 || true
    die "$label did not start within ${timeout}s; see $log"
}

start_sim() {
    local eval_seed="$1" log="$OUTPUT_ROOT/logs/sim_eval_seed$1.log"
    sim_log_start_offset=0
    if [[ -f "$log" ]]; then
        sim_log_start_offset="$(wc -c <"$log")"
    fi
    printf '\nStarting eval-seed %s simulator at %s\n' "$eval_seed" "$(date -Is)" >>"$log"
    "$ROBODOJO_PYTHON" "$ROOT/scripts/run_robodojo_async_server.py" \
        --task-name "$TASK" --env-cfg arx_x5 --profile "$PROFILE" \
        --eval-seed "$eval_seed" --num-envs 1 --device-id 0 \
        --host 127.0.0.1 --port 18765 --tick-interval 0.004 \
        --recording-root "$OUTPUT_ROOT" --headless --enable_cameras >>"$log" 2>&1 &
    sim_pid=$!
    printf 'Starting RoboDojo eval-seed %s (PID %s, log %s)\n' "$eval_seed" "$sim_pid" "$log"
    wait_for_port "$sim_pid" 18765 "AsyncSim" 900 "$log"
}

run_layout() {
    local eval_seed="$1" layout_id="$2"
    printf '\nRunning eval-seed %s layout %s\n' "$eval_seed" "$layout_id" | tee -a \
        "$OUTPUT_ROOT/logs/runner_eval_seed$eval_seed.log"
    PYTHONPATH="$RUNNER_PYTHONPATH" "$RUNNER_PYTHON" "$ROOT/scripts/detect_gpu_render_failure.py" \
        --sim-log "$OUTPUT_ROOT/logs/sim_eval_seed$eval_seed.log" \
        --start-offset "$sim_log_start_offset" \
        --runner-log "$OUTPUT_ROOT/logs/runner_eval_seed$eval_seed.log" -- \
        "$RUNNER_PYTHON" -u "$ROOT/scripts/run_async_benchmark.py" \
        --experiment "$EXPERIMENT" --local "$LOCAL" \
        --task "$TASK" --policy "$POLICY_NAME" --checkpoint "$CHECKPOINT" \
        --profile "$PROFILE" --seeds "$layout_id" \
        --timeout "$EPISODE_TIMEOUT_S" \
        --output "$OUTPUT_ROOT/eval_seed$eval_seed"
}

current_sim_has_gpu_failure() {
    "$RUNNER_PYTHON" "$ROOT/scripts/detect_gpu_render_failure.py" \
        --sim-log "$OUTPUT_ROOT/logs/sim_eval_seed$active_seed.log" \
        --start-offset "$sim_log_start_offset" --check-only
}

case "${1:-}" in
    --help|-h)
        printf 'Usage: bash %s [--check|--plan]\n' "${LAUNCHER_NAME:-scripts/run_pi05_${TASK}_rtc_100.sh}"
        printf 'No arguments: run/resume 100 complete %s episodes.\n' "$TASK"
        if [[ "$POLICY_NAME" == Pi_05 ]]; then
            printf 'Setup once: ./scripts/setup_pi05_eval_env.sh\n'
        fi
        printf 'Optional: OUTPUT_ROOT=/path RUNNER_PYTHON=/path EXPERIMENT=/path PROFILE=/path\n'
        exit 0
        ;;
    --check|--plan|"") ;;
    *) die "unknown argument: $1" ;;
esac

preflight
state_tool plan
if [[ "${1:-}" == --check || "${1:-}" == --plan ]]; then
    exit 0
fi

completed="$(state_tool count)"
if ((completed == 100)); then
    state_tool verify
    exit 0
fi
pending="$(state_tool pending)"

if port_is_open 18766 || port_is_open 18765; then
    die "port 18766 or 18765 is already in use; stop existing services yourself before running"
fi

mkdir -p "$OUTPUT_ROOT/logs"
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

model_log="$OUTPUT_ROOT/logs/$MODEL_LOG_NAME"
printf '\nStarting model at %s\n' "$(date -Is)" >>"$model_log"
XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT/manimux" "$MODEL_PYTHON" \
    -m "$MODEL_SERVER_MODULE" --experiment "$EXPERIMENT" --local "$LOCAL" \
    >>"$model_log" 2>&1 &
policy_pid=$!
printf 'Starting ManiMux XPolicy %s (PID %s, log %s)\n' "$POLICY_NAME" "$policy_pid" "$model_log"
wait_for_port "$policy_pid" 18766 "$POLICY_NAME model" 1200 "$model_log"

active_seed=""
sim_log_start_offset=0
while read -r eval_seed layout_id; do
    [[ -n "$eval_seed" ]] || continue
    ((completed < 100)) || break
    if [[ "$active_seed" != "$eval_seed" ]]; then
        stop_service "$sim_pid"
        sim_pid=""
        start_sim "$eval_seed"
        active_seed="$eval_seed"
    fi
    state_tool prepare "$eval_seed" "$layout_id"
    if run_layout "$eval_seed" "$layout_id"; then
        ((completed += 1))
        if current_sim_has_gpu_failure; then
            printf 'GPU allocation failed after completed layout %s; restarting simulator before next layout.\n' "$layout_id"
            stop_service "$sim_pid"
            sim_pid=""
            active_seed=""
        fi
        continue
    else
        status=$?
    fi
    if ((status == 44)) && (( $(state_tool count) > completed )); then
        ((completed += 1))
        printf 'Layout %s completed before GPU failure; preserving result and restarting simulator.\n' "$layout_id"
        stop_service "$sim_pid"
        sim_pid=""
        active_seed=""
        continue
    fi
    if ((status != 44)) && current_sim_has_gpu_failure; then
        status=44
    fi
    if ((status == 42)); then
        failure_reason=unstable_layout
    elif ((status == 44)); then
        failure_reason=gpu_allocation_failure
    else
        die "eval-seed $eval_seed layout $layout_id failed (status $status); no layout was skipped"
    fi
    state_tool archive "$eval_seed" "$layout_id" "$failure_reason"
    printf '%s on eval-seed %s layout %s; retrying in a fresh simulator.\n' \
        "$failure_reason" "$eval_seed" "$layout_id"
    stop_service "$sim_pid"
    sim_pid=""
    start_sim "$eval_seed"
    if run_layout "$eval_seed" "$layout_id"; then
        ((completed += 1))
        if current_sim_has_gpu_failure; then
            printf 'GPU allocation failed after completed layout %s; restarting simulator before next layout.\n' "$layout_id"
            stop_service "$sim_pid"
            sim_pid=""
            active_seed=""
        fi
        continue
    else
        status=$?
    fi
    if ((status == 44)) && (( $(state_tool count) > completed )); then
        ((completed += 1))
        printf 'Layout %s completed before GPU failure on retry; preserving result and restarting simulator.\n' "$layout_id"
        stop_service "$sim_pid"
        sim_pid=""
        active_seed=""
        continue
    fi
    if ((status != 44)) && current_sim_has_gpu_failure; then
        status=44
    fi
    if ((status == 44)); then
        state_tool archive "$eval_seed" "$layout_id" gpu_allocation_failure
        die "eval-seed $eval_seed layout $layout_id hit GPU allocation failure twice; attempts preserved, layout NOT skipped"
    fi
    ((status == 42)) || die "retry for eval-seed $eval_seed layout $layout_id failed (status $status)"
    if [[ "$failure_reason" != unstable_layout ]]; then
        state_tool archive "$eval_seed" "$layout_id" unstable_layout
        die "eval-seed $eval_seed layout $layout_id had a GPU failure first; only one unstable attempt, layout NOT skipped"
    fi
    state_tool archive "$eval_seed" "$layout_id" unstable_layout
    state_tool skip "$eval_seed" "$layout_id"
    printf 'Skipped unstable eval-seed %s layout %s; continuing with replacement layouts.\n' \
        "$eval_seed" "$layout_id"
done <<<"$pending"
((completed == 100)) || die "only $completed complete episodes; no more unused layouts"
stop_service "$sim_pid"
sim_pid=""
state_tool verify
printf 'Results and three-camera videos: %s\n' "$OUTPUT_ROOT"
