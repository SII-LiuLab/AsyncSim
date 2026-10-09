#!/usr/bin/env bash
# 单次 Pi_05 RTC 插管评测：所有观测、策略和命令的注入延迟为零。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
EXPERIMENT="$ROOT/manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_tubes_rtc_zero_delay.yaml"
LOCAL="$ROOT/manimux/manimux/configs/local/asyncsim_pi05.example.yaml"
PROFILE="$ROOT/async_config/profiles/manimux_pi05_zero_delay.yml"
MODEL_PYTHON="$ROOT/manimux/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python"
SIM_PYTHON="${ROBODOJO_PYTHON:-/home/jw/miniconda3/envs/RoboDojo/bin/python}"
RUNNER_PYTHON="${RUNNER_PYTHON:-$ROOT/manimux/envs/arx_x5/.venv/bin/python}"
OUTPUT="${OUTPUT_ROOT:-$ROOT/async_eval_result/pi05_insert_tubes_zero_delay_$(date +%Y%m%d_%H%M%S)}"
[[ "$OUTPUT" == /* ]] || OUTPUT="$ROOT/$OUTPUT"
SEED="${SEED:-0}"

for python in "$MODEL_PYTHON" "$SIM_PYTHON" "$RUNNER_PYTHON"; do
    [[ -x "$python" ]] || { printf 'Missing environment: %s\n' "$python" >&2; exit 1; }
done
PYTHONPATH="$ROOT/manimux:$ROOT" "$RUNNER_PYTHON" - "$EXPERIMENT" "$LOCAL" "$PROFILE" <<'PY'
import sys
from async_benchmark.profile_loader import load_profile
from manimux.cli import load_config

config = load_config(sys.argv[1], local=sys.argv[2])
profile = load_profile(sys.argv[3])
assert profile.commands.apply_delay_ms == 0
assert all(s.latency_ms == s.jitter_ms == s.drop_prob == 0 for s in profile.streams.values())
assert config["policy"]["inference_delay_s"] == 0
assert config["inference"]["rtc"]["initial_delay_policy_steps"] == 0
print("Zero injected delays verified; RTC initial forecast = 0.")
PY
PYTHONPATH="$ROOT/manimux" "$MODEL_PYTHON" -m manimux.servers.asyncsim_pi05 \
    --experiment "$EXPERIMENT" --local "$LOCAL" --check

port_open() {
    "$RUNNER_PYTHON" -c 'import socket,sys; s=socket.socket(); s.settimeout(.5); sys.exit(s.connect_ex(("127.0.0.1",int(sys.argv[1]))) != 0)' "$1"
}
if port_open 18765 || port_open 18766; then
    printf 'Ports 18765/18766 are occupied; use free ports or stop their owners first.\n' >&2
    exit 1
fi
mkdir -p "$OUTPUT/logs"
model_pid=""
sim_pid=""
stop_child() {
    local child="$1"
    [[ -n "$child" ]] || return 0
    kill -TERM "$child" 2>/dev/null || true
    for ((i=0; i<20; i++)); do
        kill -0 "$child" 2>/dev/null || break
        sleep 1
    done
    kill -KILL "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
}
cleanup() {
    local status=$?
    trap - EXIT
    stop_child "$sim_pid"
    stop_child "$model_pid"
    printf 'Run output: %s\n' "$OUTPUT"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
wait_ready() {
    local child="$1" port="$2" log="$3" deadline=$((SECONDS+1200))
    while ((SECONDS < deadline)); do
        if ! kill -0 "$child" 2>/dev/null; then tail -n 40 "$log" >&2; return 1; fi
        if port_open "$port"; then return 0; fi
        sleep 2
    done
    tail -n 40 "$log" >&2
    return 1
}

XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT/manimux" "$MODEL_PYTHON" \
    -u -m manimux.servers.asyncsim_pi05 --experiment "$EXPERIMENT" --local "$LOCAL" \
    >"$OUTPUT/logs/model.log" 2>&1 &
model_pid=$!
wait_ready "$model_pid" 18766 "$OUTPUT/logs/model.log"
"$SIM_PYTHON" -u scripts/run_robodojo_async_server.py \
    --task-name insert_tubes --env-cfg arx_x5 --profile "$PROFILE" \
    --eval-seed 0 --num-envs 1 --device-id 0 --host 127.0.0.1 --port 18765 \
    --tick-interval 0.004 --recording-root "$OUTPUT" --headless --enable_cameras \
    >"$OUTPUT/logs/simulator.log" 2>&1 &
sim_pid=$!
wait_ready "$sim_pid" 18765 "$OUTPUT/logs/simulator.log"
PYTHONPATH="$ROOT/manimux:$ROOT" "$RUNNER_PYTHON" -u scripts/run_async_benchmark.py \
    --experiment "$EXPERIMENT" --local "$LOCAL" --task insert_tubes --policy Pi_05 \
    --checkpoint RoboDojo-sim-arx_x5-joint-0/59999 --profile "$PROFILE" \
    --seeds "$SEED" --output "$OUTPUT" --timeout 900 \
    >"$OUTPUT/logs/benchmark.log" 2>&1
cat "$OUTPUT/logs/benchmark.log"
