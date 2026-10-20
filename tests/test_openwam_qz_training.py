import importlib.util
import ast
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

SPEC = importlib.util.spec_from_file_location('openwam_qz_training', Path(__file__).resolve().parents[1] / 'scripts/openwam_qz_training.py')
training = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(training)


def reference():
    return {'training': {'max_steps': 60000, 'num_epochs': None, 'batch_size': 4,
                         'gradient_accumulation_steps': 1, 'learning_rate': 0.0001,
                         'save_steps': 2000},
            'project': {'seed': 42}, 'dataloader': {'num_frames': 33, 'normalize_mode': 'min-max'}}


def test_original_pretraining_and_official_recipe_are_preserved():
    config = training.effective_config(reference(), Path('/run'))
    assert config['training']['finetune_ckpt_path'] == str(training.BASE)
    assert config['training']['resume_ckpt_path'] is None
    assert config['training']['max_steps'] == 480000
    assert config['training']['gradient_accumulation_steps'] == 8
    assert config['training']['save_steps'] == 16000
    assert config['training']['sync_with_dataloader'] is False
    assert config['training']['save_full_states_for_resume'] is True
    assert config['dataloader']['dataset_dir'] == str(training.DATASET)
    assert config['dataloader']['normalization_stats_path'].startswith('/run/assets/')
    assert config['dataloader']['num_frames'] == 33


def test_reference_is_not_mutated():
    original = reference()
    training.effective_config(original, Path('/run'))
    assert 'finetune_ckpt_path' not in original['training']


def test_replaces_hydra_runtime_output_interpolation_before_resolution():
    original = reference()
    original['project']['output_dir'] = 'outputs/${now:%Y-%m-%d_%H-%M-%S}'
    actual = training.effective_config(original, Path('/run'))
    assert actual['project']['output_dir'] == '/run/runs'
    assert '${now:' in original['project']['output_dir']


@pytest.mark.parametrize('key,value', [('max_steps', 5), ('batch_size', 16), ('num_epochs', 5), ('save_steps', 500)])
def test_rejects_generic_defaults_instead_of_official_sft(key, value):
    config = reference()
    config['training'][key] = value
    with pytest.raises(ValueError, match='official'):
        training.effective_config(config, Path('/run'))


@pytest.mark.parametrize('gpus,accumulation', [(4, 16), (8, 8), (16, 4), (64, 1)])
def test_batch_and_step_units(gpus, accumulation):
    plan = training.batch_plan(gpus)
    actual = training.effective_config(reference(), Path('/run'), gpus)['training']
    assert actual['batch_size'] * gpus * actual['gradient_accumulation_steps'] == 256
    assert plan['gradient_accumulation'] == accumulation
    assert actual['max_steps'] // accumulation == plan['optimizer_steps'] == 60000
    assert actual['save_steps'] // accumulation == plan['save_optimizer_steps'] == 2000
    assert actual['max_steps'] * actual['batch_size'] * gpus == 60000 * 256


@pytest.mark.parametrize('gpus', [0, -1, 3, 128, True, 8.0])
def test_invalid_topology_is_rejected(gpus):
    with pytest.raises(ValueError, match='GPU count'):
        training.batch_plan(gpus)


@pytest.mark.parametrize('microbatch,accumulation,micro_steps,save_steps',
                         [(4, 8, 480000, 16000), (8, 4, 240000, 8000), (16, 2, 120000, 4000)])
def test_microbatch_experiments_preserve_optimizer_and_sample_budgets(microbatch, accumulation, micro_steps, save_steps):
    original = reference()
    config = training.effective_config(original, Path('/experiment'), 8, microbatch)
    actual = config['training']
    plan = training.batch_plan(8, microbatch)
    assert actual['batch_size'] == plan['per_gpu_batch'] == microbatch
    assert actual['gradient_accumulation_steps'] == accumulation
    assert microbatch * 8 * accumulation == plan['global_batch'] == 256
    assert actual['max_steps'] == plan['micro_steps'] == micro_steps
    assert actual['save_steps'] == plan['save_micro_steps'] == save_steps
    assert micro_steps // accumulation == plan['optimizer_steps'] == 60000
    assert micro_steps * microbatch * 8 == 60000 * 256
    assert actual['learning_rate'] == 1e-4
    assert actual['resume_ckpt_path'] is None
    assert actual['finetune_ckpt_path'] == str(training.BASE)
    assert original['training']['batch_size'] == 4


@pytest.mark.parametrize('microbatch', [0, -1, 3, 64, True, 8.0])
def test_invalid_microbatch_is_rejected(microbatch):
    with pytest.raises(ValueError, match='batch'):
        training.batch_plan(8, microbatch)


@pytest.mark.parametrize('sync', [False, True, None])
def test_accelerator_accumulation_policy(monkeypatch, sync):
    path = Path(__file__).resolve().parents[1] / 'RoboDojo/XPolicyLab/policy/OpenWAM/OpenWAM/scripts/train.py'
    function = next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == '_build_accelerator')
    module = ast.Module(body=[function], type_ignores=[])
    fake = SimpleNamespace(DeepSpeedPlugin=lambda **kwargs: kwargs,
                           Accelerator=lambda **kwargs: kwargs,
                           utils=SimpleNamespace(GradientAccumulationPlugin=lambda **kwargs: kwargs))
    monkeypatch.setitem(sys.modules, 'accelerate', fake)
    namespace = {'DictConfig': object, 'os': SimpleNamespace(environ={'LOCAL_RANK': '1'})}
    exec(compile(module, str(path), 'exec'), namespace)
    values = dict(gradient_accumulation_steps=8, mixed_precision='bf16', zero_stage=2,
                  offload_optimizer_device='none')
    if sync is not None:
        values['sync_with_dataloader'] = sync

    class Config(SimpleNamespace):
        def get(self, key, default=None):
            return getattr(self, key, default)

    result = namespace['_build_accelerator'](SimpleNamespace(training=Config(**values)))
    assert result['gradient_accumulation_plugin'] == {'num_steps': 8, 'sync_with_dataloader': sync is not False}
    assert result['deepspeed_plugin']['gradient_accumulation_steps'] == 8
