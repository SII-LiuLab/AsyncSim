#!/usr/bin/env bash
# Run 100 distinct RoboDojo insert_key layouts through ManiMux Pi05 + RTC.
# The two official eval-seed directories contain 55 layouts each. Keep them
# separate: benchmark run IDs do not encode the RoboDojo eval-seed directory.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

EXPERIMENT="$ROOT/manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_key_rtc.yaml"
LOCAL="$ROOT/manimux/manimux/configs/local/asyncsim_pi05.example.yaml"
PROFILE="$ROOT/async_config/profiles/manimux_pi05_fixed_delay.yml"
MODEL_PYTHON="$ROOT/manimux/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python"
ROBODOJO_PYTHON="/home/jw/miniconda3/envs/RoboDojo/bin/python"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/async_eval_result/pi05_insert_key_rtc_100}"
RUNNER_EXTRA_PYTHONPATH="${RUNNER_EXTRA_PYTHONPATH:-/tmp/asynsim-test-deps}"
RUNNER_PYTHONPATH="$RUNNER_EXTRA_PYTHONPATH:$ROOT/manimux:$ROOT"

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
    [[ -f "$EXPERIMENT" && -f "$LOCAL" && -f "$PROFILE" ]] || die "experiment, station, or profile is missing"
    for spec in '0:55' '1:45'; do
        local eval_seed="${spec%%:*}" required="${spec##*:}"
        local layout_dir="$ROOT/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/$eval_seed"
        "$ROBODOJO_PYTHON" -c '
import pathlib, re, sys
directory, required = pathlib.Path(sys.argv[1]), int(sys.argv[2])
files = [p for p in directory.iterdir() if re.fullmatch(r"insert_key_\d+\.json", p.name)]
if len(files) < required:
    raise SystemExit(f"{directory}: need {required} insert_key layouts, found {len(files)}")
' "$layout_dir" "$required"
    done
    PYTHONPATH="$RUNNER_PYTHONPATH" "$ROBODOJO_PYTHON" -c \
        'import zarr, async_benchmark, manimux.runtime.asyncsim' || \
        die "runner dependencies missing; set RUNNER_EXTRA_PYTHONPATH to a directory containing zarr"
    PYTHONPATH="$ROOT/manimux" "$MODEL_PYTHON" -m manimux.servers.asyncsim_pi05 \
        --experiment "$EXPERIMENT" --local "$LOCAL" --check
    printf 'Preflight OK: 55 layouts from eval-seed 0 and 45 from eval-seed 1.\n'
}

# Print layout IDs that have no complete result. Stop on partial or mismatched
# artifacts instead of silently overwriting them on a resumed run.
pending_seeds() {
    local eval_seed="$1" count="$2" directory="$OUTPUT_ROOT/eval_seed$1"
    PYTHONPATH="$RUNNER_PYTHONPATH" "$ROBODOJO_PYTHON" - "$directory" "$count" "$PROFILE" "$EXPERIMENT" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from async_benchmark import load_profile, profile_sha256

root, count, profile_path, experiment_path = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
expected_profile = profile_sha256(load_profile(profile_path))
expected_experiment = hashlib.sha256(experiment_path.read_bytes()).hexdigest()
completed = set()
if root.exists():
    for directory in root.iterdir():
        if not directory.is_dir():
            continue
        manifest_file, result_file = directory / "_manifest.json", directory / "_result.json"
        if not manifest_file.is_file() or not result_file.is_file():
            raise SystemExit(f"incomplete run directory (inspect it before resuming): {directory}")
        manifest = json.loads(manifest_file.read_text())
        seed = manifest.get("seed")
        if (manifest.get("task"), manifest.get("policy"), manifest.get("checkpoint"),
            manifest.get("condition")) != (
            "insert_key", "Pi_05", "RoboDojo-sim-arx_x5-joint-0/59999", "async_fixed_delay"
        ) or manifest.get("profile_sha256") != expected_profile or (
            manifest.get("metadata") or {}
        ).get("experiment_sha256") != expected_experiment:
            raise SystemExit(f"run does not match the current experiment/profile: {directory}")
        if type(seed) is not int or not 0 <= seed < count or seed in completed:
            raise SystemExit(f"unexpected or duplicate layout ID in {directory}")
        result = json.loads(result_file.read_text())
        if result.get("episode_count") != 1:
            raise SystemExit(f"expected one complete episode in {result_file}")
        completed.add(seed)
print(" ".join(str(seed) for seed in range(count) if seed not in completed))
PY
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
    "$ROBODOJO_PYTHON" "$ROOT/scripts/run_robodojo_async_server.py" \
        --task-name insert_key --env-cfg arx_x5 --profile "$PROFILE" \
        --eval-seed "$eval_seed" --num-envs 1 --device-id 0 \
        --host 127.0.0.1 --port 18765 --tick-interval 0.004 \
        --recording-root "$OUTPUT_ROOT" --headless --enable_cameras >"$log" 2>&1 &
    sim_pid=$!
    printf 'Starting RoboDojo eval-seed %s (PID %s, log %s)\n' "$eval_seed" "$sim_pid" "$log"
    wait_for_port "$sim_pid" 18765 "AsyncSim" 900 "$log"
}

run_batch() {
    local eval_seed="$1"
    shift
    local seeds=("$@")
    if ((${#seeds[@]} == 0)); then
        printf 'eval-seed %s already complete; skipping.\n' "$eval_seed"
        return 0
    fi
    start_sim "$eval_seed"
    printf 'Running %s remaining layouts for eval-seed %s.\n' "${#seeds[@]}" "$eval_seed"
    PYTHONPATH="$RUNNER_PYTHONPATH" "$ROBODOJO_PYTHON" "$ROOT/scripts/run_async_benchmark.py" \
        --experiment "$EXPERIMENT" --local "$LOCAL" \
        --task insert_key --policy Pi_05 --checkpoint RoboDojo-sim-arx_x5-joint-0/59999 \
        --profile "$PROFILE" --seeds "${seeds[@]}" \
        --output "$OUTPUT_ROOT/eval_seed$eval_seed" \
        2>&1 | tee "$OUTPUT_ROOT/logs/runner_eval_seed$eval_seed.log"
    stop_service "$sim_pid"
    sim_pid=""
}

verify_results() {
    "$ROBODOJO_PYTHON" - "$OUTPUT_ROOT" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
rates = []
for eval_seed, expected in ((0, 55), (1, 45)):
    paths = sorted((root / f"eval_seed{eval_seed}").glob("*/_result.json"))
    if len(paths) != expected:
        raise SystemExit(f"eval-seed {eval_seed}: expected {expected} complete results, found {len(paths)}")
    for path in paths:
        result = json.loads(path.read_text())
        if result.get("episode_count") != 1:
            raise SystemExit(f"expected one episode in {path}")
        rates.append(float(result["success_rate"]))
summary = {
    "task": "insert_key", "policy": "Pi_05", "inference": "rtc",
    "eval_seed_layout_counts": {"0": 55, "1": 45},
    "episode_count": len(rates), "mean_success_rate": sum(rates) / len(rates),
}
target = root / "combined-summary.json"
target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
print(f"Results and three-camera videos: {root}")
PY
}

case "${1:-}" in
    --help|-h)
        printf 'Usage: bash %s [--check|--plan]\n' "${BASH_SOURCE[0]}"
        printf 'No arguments: run/resume 55 + 45 complete insert_key episodes.\n'
        printf 'Optional: OUTPUT_ROOT=/path RUNNER_EXTRA_PYTHONPATH=/path\n'
        exit 0
        ;;
    --check|--plan|"") ;;
    *) die "unknown argument: $1" ;;
esac

preflight
if [[ "${1:-}" == --check ]]; then
    exit 0
fi
pending0="$(pending_seeds 0 55)"
pending1="$(pending_seeds 1 45)"
seeds0=()
seeds1=()
[[ -z "$pending0" ]] || read -r -a seeds0 <<<"$pending0"
[[ -z "$pending1" ]] || read -r -a seeds1 <<<"$pending1"
printf 'Remaining episodes: eval-seed 0: %s/55; eval-seed 1: %s/45.\n' \
    "${#seeds0[@]}" "${#seeds1[@]}"

if [[ "${1:-}" == --plan ]]; then
    exit 0
fi

if ((${#seeds0[@]} + ${#seeds1[@]} == 0)); then
    verify_results
    exit 0
fi

if port_is_open 18766 || port_is_open 18765; then
    die "port 18766 or 18765 is already in use; stop existing services yourself before running"
fi

mkdir -p "$OUTPUT_ROOT/logs"
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

model_log="$OUTPUT_ROOT/logs/pi05_model.log"
XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT/manimux" "$MODEL_PYTHON" \
    -m manimux.servers.asyncsim_pi05 --experiment "$EXPERIMENT" --local "$LOCAL" \
    >"$model_log" 2>&1 &
policy_pid=$!
printf 'Starting ManiMux XPolicy Pi05 (PID %s, log %s)\n' "$policy_pid" "$model_log"
wait_for_port "$policy_pid" 18766 "Pi05 model" 1200 "$model_log"

run_batch 0 "${seeds0[@]}"
run_batch 1 "${seeds1[@]}"
verify_results
