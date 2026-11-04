"""Bound service startup and expose its phase independently of job status."""

import json
from pathlib import Path
import time


def wait_for_service(process, port, log, *, marker, output, port_open, timeout_s):
    log = Path(log)
    status = Path(output) / 'service-startup.json'
    started = time.time()
    deadline = time.monotonic() + timeout_s
    last_progress = started
    signature = None

    def publish(phase, **extra):
        record = {'phase': phase, 'service': 'simulator' if marker else 'policy',
                  'started_epoch': started, 'deadline_epoch': started + timeout_s,
                  'heartbeat_epoch': time.time(), 'last_progress_epoch': last_progress,
                  'pid': process.pid, 'log': str(log), **extra}
        status.parent.mkdir(parents=True, exist_ok=True)
        temporary = status.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2) + '\n')
        temporary.replace(status)

    publish('starting')
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'Service exited ({process.returncode}): {log}')
            stat = log.stat() if log.exists() else None
            current = (stat.st_size, stat.st_mtime_ns) if stat else None
            if current != signature:
                signature = current
                last_progress = time.time()
            if port_open(port) and (not marker or marker in log.read_text(errors='replace')):
                publish('ready')
                return
            publish('starting')
            time.sleep(2)
        raise TimeoutError(f'Service startup exceeded {timeout_s}s: {log}')
    except Exception as error:
        publish('failed', error=f'{type(error).__name__}: {error}')
        raise


def startup_status(root, *, now=None, grace_s=120):
    """A startup deadline applies only before readiness, never to paused inference."""
    root = Path(root)
    now = time.time() if now is None else now
    path = root / 'results/service-startup.json'
    if path.is_file():
        data = json.loads(path.read_text())
        stalled = data.get('phase') == 'starting' and now > data['deadline_epoch'] + grace_s
        return {**data, 'stalled': stalled, 'evidence': str(path)}
    logs = list((root / 'results').glob('*/logs/sim-*.log'))
    if not logs:
        return {'phase': 'no_simulator_attempt', 'stalled': False}
    latest = max(logs, key=lambda p: p.stat().st_mtime_ns)
    body = latest.read_text(errors='replace')
    if '[AsyncSim] ready' in body:
        return {'phase': 'ready', 'stalled': False, 'log': str(latest)}
    # Legacy jobs have no structured deadline; their launcher allowed 1800s.
    try:
        started = int(latest.stem.rsplit('-', 1)[-1]) / 1e9
    except ValueError:
        return {'phase': 'unknown', 'stalled': False, 'log': str(latest)}
    return {'phase': 'starting', 'stalled': now > started + 1920,
            'started_epoch': started, 'deadline_epoch': started + 1800,
            'log': str(latest), 'last_progress_epoch': latest.stat().st_mtime}
