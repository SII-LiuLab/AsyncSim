import os
from pathlib import Path
import shutil
import subprocess

import pytest


ENTRYPOINT = Path(__file__).parents[1] / 'RoboDojo/XPolicyLab/policy/Pi_05/train.sh'


def launch(tmp_path, **overrides):
    policy = tmp_path / 'Pi_05'
    (policy / 'openpi').mkdir(parents=True)
    shutil.copy2(ENTRYPOINT, policy / 'train.sh')
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    stub = bin_dir / 'uv'
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAPTURE"\n')
    stub.chmod(0o755)
    env = os.environ.copy()
    for name in ('OPENPI_NUM_WORKERS', 'OPENPI_RESUME'):
        env.pop(name, None)
    env.update(PATH=str(bin_dir) + ':' + env['PATH'], CAPTURE=str(tmp_path / 'args'),
               OPENPI_LOCAL_CACHE_ROOT=str(tmp_path / 'cache'), **overrides)
    result = subprocess.run(['bash', str(policy / 'train.sh'), 'RoboDojo', 'sim', 'arx_x5',
                             'joint', '0', '0,1,2,3,4,5,6,7'], env=env,
                            capture_output=True, text=True)
    args = Path(env['CAPTURE'])
    return result, args.read_text().splitlines() if args.exists() else []


def test_default_entrypoint_still_starts_fresh(tmp_path):
    result, args = launch(tmp_path)
    assert result.returncode == 0, result.stderr
    assert args[-1] == '--overwrite'
    assert '--resume' not in args
    assert not any(arg.startswith('--num-workers') for arg in args)


def test_entrypoint_forwards_256_workers_and_native_resume(tmp_path):
    result, args = launch(tmp_path, OPENPI_NUM_WORKERS='256', OPENPI_RESUME='1')
    assert result.returncode == 0, result.stderr
    assert args[:3] == ['run', 'scripts/train.py', 'pi05_base_aloha_full_sim_arx-x5_seed_0']
    assert '--num-workers=256' in args
    assert args[-1] == '--resume'
    assert '--overwrite' not in args
    assert '--fsdp-devices=2' in args


@pytest.mark.parametrize('overrides', [
    {'OPENPI_NUM_WORKERS': '-1'}, {'OPENPI_NUM_WORKERS': '32;exit'}, {'OPENPI_RESUME': 'yes'},
])
def test_entrypoint_rejects_invalid_overrides_before_launch(tmp_path, overrides):
    result, args = launch(tmp_path, **overrides)
    assert result.returncode != 0
    assert not args
