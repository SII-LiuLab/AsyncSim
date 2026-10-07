#!/usr/bin/env bash
set -euo pipefail

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TASK=insert_tubes
exec "$SCRIPTS/run_pi05_fold_clothes_rtc_100.sh" "$@"
