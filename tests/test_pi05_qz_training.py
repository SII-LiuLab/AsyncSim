import json
import importlib.metadata
from pathlib import Path
import runpy
import subprocess
import sys
import sysconfig
from types import SimpleNamespace

import pytest


MODULE = runpy.run_path(str(Path(__file__).parents[1] / 'scripts/pi05_qz_training.py'))


def recipe(**updates):
    values = dict(batch_size=256, num_train_steps=60000, seed=0, fsdp_devices=2,
                  model=SimpleNamespace(pi05=True), pytorch_weight_path=None,
                  weight_loader=SimpleNamespace(params_path=str(MODULE['BASE'] / 'params')))
    values.update(updates)
    return SimpleNamespace(**values)


def test_official_recipe_is_preserved():
    MODULE['validate_recipe'](recipe())


@pytest.mark.parametrize('updates', [
    {'batch_size': 64}, {'num_train_steps': 100}, {'seed': 42}, {'fsdp_devices': 4},
    {'pytorch_weight_path': '/tmp/fine-tuned.pt'},
    {'weight_loader': SimpleNamespace(params_path='/tmp/robodojo/params')},
])
def test_recipe_rejects_unrequested_training_changes(updates):
    with pytest.raises(ValueError):
        MODULE['validate_recipe'](recipe(**updates))


@pytest.mark.parametrize('loss,valid', [('1.234', True), ('nan', False), ('inf', False)])
def test_smoke_requires_three_finite_optimizer_steps(tmp_path, loss, valid):
    deployment = tmp_path / 'deployment'
    deployment.mkdir()
    (deployment / 'smoke-ready.json').write_text(json.dumps({'steps': 3}))
    (deployment / 'smoke.log').write_text(''.join(
        f'Step {step}: loss={loss}, grad_norm=2.0000, param_norm=3.0000\n' for step in range(3)
    ))
    if valid:
        MODULE['validate_smoke'](tmp_path)
        assert json.loads((deployment / 'smoke-ready.json').read_text())['finite_metrics'] is True
    else:
        with pytest.raises(ValueError):
            MODULE['validate_smoke'](tmp_path)


def test_smoke_rejects_missing_steps(tmp_path):
    deployment = tmp_path / 'deployment'
    deployment.mkdir()
    (deployment / 'smoke-ready.json').write_text('{}')
    (deployment / 'smoke.log').write_text('Step 0: loss=1.0, grad_norm=1.0, param_norm=1.0\n')
    with pytest.raises(ValueError):
        MODULE['validate_smoke'](tmp_path)


@pytest.mark.parametrize('loss,valid', [('1.234', True), ('nan', False), ('inf', False)])
def test_smoke_accepts_jax_sorted_metric_names(tmp_path, loss, valid):
    deployment = tmp_path / 'deployment'
    deployment.mkdir()
    (deployment / 'smoke-ready.json').write_text('{}')
    (deployment / 'smoke.log').write_text(''.join(
        f'Step {step}: grad_norm=2.0000, loss={loss}, param_norm=3.0000\n' for step in range(3)
    ))
    if valid:
        MODULE['validate_smoke'](tmp_path)
        assert json.loads((deployment / 'smoke-ready.json').read_text())['finite_metrics']
    else:
        with pytest.raises(ValueError):
            MODULE['validate_smoke'](tmp_path)


def test_import_path_accepts_standard_library():
    MODULE['validate_import_paths']([sysconfig.get_path('stdlib')])


def test_import_path_rejects_opencv_typing_shadow(tmp_path):
    cv2 = tmp_path / 'cv2'
    (cv2 / 'typing').mkdir(parents=True)
    (cv2 / 'typing/__init__.py').write_text('')
    with pytest.raises(RuntimeError, match='typing is shadowed'):
        MODULE['validate_import_paths']([str(cv2), sysconfig.get_path('stdlib')])


def test_import_path_rejects_leaked_cv2_even_after_stdlib(tmp_path):
    with pytest.raises(RuntimeError, match='bootstrap leaked'):
        MODULE['validate_import_paths']([sysconfig.get_path('stdlib'), str(tmp_path / 'cv2')])


@pytest.fixture
def headless_environment(monkeypatch):
    cv2 = SimpleNamespace(__file__=str(Path(sys.prefix) / 'lib/cv2/__init__.py'),
                          __version__='4.11.0', getBuildInformation=lambda: '  GUI: NONE\n')
    versions = {'opencv-python-headless': '4.11.0.86'}

    def version(name):
        if name not in versions:
            raise importlib.metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setitem(sys.modules, 'cv2', cv2)
    monkeypatch.setattr(importlib.metadata, 'version', version)
    return cv2, versions


def test_environment_accepts_isolated_headless_opencv(headless_environment):
    assert MODULE['verify_environment']()['headless'] is True


def test_environment_rejects_gui_opencv_distribution(headless_environment):
    headless_environment[1]['opencv-python'] = '4.11.0.86'
    with pytest.raises(RuntimeError, match='Conflicting GUI'):
        MODULE['verify_environment']()


def test_environment_rejects_gui_binary_even_with_headless_metadata(headless_environment):
    headless_environment[0].getBuildInformation = lambda: '  GUI: QT5\n'
    with pytest.raises(RuntimeError, match='without GUI dependencies'):
        MODULE['verify_environment']()


def test_environment_rejects_shared_opencv_fallback(headless_environment):
    headless_environment[0].__file__ = '/tmp/shared/cv2/__init__.py'
    with pytest.raises(RuntimeError, match='isolated training environment'):
        MODULE['verify_environment']()


def test_supervisor_forwards_progress_and_success(tmp_path):
    path = tmp_path / 'train.log'
    MODULE['supervise_process']([sys.executable, '-c', 'print("Step 0: loss=1.0",flush=True)'],
                                path, startup_timeout=2, poll_seconds=.01)
    assert 'Step 0:' in path.read_text()


def test_supervisor_preserves_child_failure(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as error:
        MODULE['supervise_process']([sys.executable, '-c', 'raise SystemExit(7)'],
                                    tmp_path / 'train.log', startup_timeout=2, poll_seconds=.01)
    assert error.value.returncode == 7


def test_supervisor_times_out_blocked_worker_startup(tmp_path):
    with pytest.raises(TimeoutError, match='first optimizer step'):
        MODULE['supervise_process']([sys.executable, '-c', 'import time;time.sleep(30)'],
                                    tmp_path / 'train.log', startup_timeout=.15, poll_seconds=.01)


def test_supervisor_times_out_stalled_optimizer(tmp_path):
    with pytest.raises(TimeoutError, match='stopped advancing'):
        MODULE['supervise_process']([sys.executable, '-u', '-c',
                                    'import time;print("Step 0: loss=1.0",flush=True);time.sleep(30)'],
                                    tmp_path / 'train.log', startup_timeout=2,
                                    stall_timeout=.15, poll_seconds=.01)


def test_supervisor_duplicate_steps_do_not_reset_progress_deadline(tmp_path):
    with pytest.raises(TimeoutError, match='stopped advancing'):
        MODULE['supervise_process']([sys.executable, '-u', '-c',
                                    'import time\nwhile True:\n print("Step 0: loss=1.0",flush=True);time.sleep(.02)'],
                                    tmp_path / 'train.log', startup_timeout=2,
                                    stall_timeout=.15, poll_seconds=.01)
