"""Fixed trial groups, independent artifacts and resumable scheduled evaluation."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import yaml

from async_benchmark.manimux_runtime_executor import outcome_from_manimux_run, validate_manimux_profile
from async_benchmark.profile_loader import load_profile
from async_benchmark.result_schema import BenchmarkArtifacts, BenchmarkManifest, build_async_metrics, profile_sha256
from async_benchmark.scheduled_manimux_executor import ScheduledManiMuxExecutor, xpolicylab_connector_factory


def load_scheduled_config(path):
    source = Path(path).expanduser().resolve()
    data = yaml.safe_load(source.read_text())
    keys = {
        "schema_version",
        "experiment",
        "local",
        "profile",
        "endpoint",
        "policy_url",
        "output_directory",
        "num_envs",
        "seeds",
        "policy",
        "checkpoint",
        "expected_backend",
        "batch",
        "timeouts",
        "ik_devices",
    }
    if not isinstance(data, dict) or set(data) - keys or data.get("schema_version") != 1:
        raise ValueError("invalid scheduled eval configuration schema")
    for key in ("experiment", "profile", "output_directory"):
        value = data.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"scheduled config requires {key}")
        target = Path(value).expanduser()
        data[key] = (source.parent / target).resolve() if not target.is_absolute() else target.resolve()
    if data.get("local"):
        target = Path(data["local"]).expanduser()
        data["local"] = (source.parent / target).resolve() if not target.is_absolute() else target.resolve()
    n = data.get("num_envs")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("num_envs must be a positive integer")
    seeds = data.get("seeds")
    if isinstance(seeds, dict) and set(seeds) == {"start", "count"}:
        start, count = seeds["start"], seeds["count"]
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (start, count)):
            raise ValueError("invalid seed range")
        seeds = list(range(start, start + count))
    if (
        not isinstance(seeds, list)
        or not seeds
        or len(set(seeds)) != len(seeds)
        or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in seeds)
    ):
        raise ValueError("seeds must select distinct non-negative layout IDs")
    data["seeds"] = seeds
    batch = {"max_size": n, "max_wait_ms": 2.0, "handoff_timeout_s": 10.0, "capacity": n}
    timeouts = {"episode_s": 3600.0, "request_s": 900.0}
    for key, defaults in (("batch", batch), ("timeouts", timeouts)):
        value = data.get(key, {})
        if not isinstance(value, dict) or set(value) - set(defaults):
            raise ValueError(f"unknown {key} configuration fields")
        defaults.update(value)
        for name, number in defaults.items():
            if (
                isinstance(number, bool)
                or not isinstance(number, (int, float))
                or not math.isfinite(number)
                or (number < 0 if name == "max_wait_ms" else number <= 0)
            ):
                raise ValueError(f"invalid {key}.{name}")
        data[key] = defaults
    for key in ("max_size", "capacity"):
        if not isinstance(batch[key], int):
            raise ValueError(f"batch.{key} must be an integer")
    for key in ("endpoint", "policy_url", "policy", "checkpoint"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"scheduled config requires {key}")
    expected = data.get("expected_backend")
    if expected is not None and (not isinstance(expected, dict) or not expected):
        raise ValueError("expected_backend must be a non-empty identity mapping")
    devices = data.get("ik_devices")
    if devices is not None and (
        not isinstance(devices, list)
        or len(devices) != n
        or any(not isinstance(d, str) or not d.strip() for d in devices)
    ):
        raise ValueError("ik_devices must specify one explicit CUDA device-list string per env")
    return data


def completed_attempt(seed_directory, *, config_digest, seed):
    for attempt in sorted(seed_directory.glob("attempt-*")):
        manifest_path = attempt / "_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text())
        if manifest["seed"] != seed or manifest["metadata"].get("scheduled_config_sha256") != config_digest:
            raise ValueError(f"resume identity mismatch: {attempt}")
        if all(
            (attempt / name).is_file()
            for name in ("_result.json", "_async_metrics.json", "_audit.json", "_profile.yml")
        ):
            result = json.loads((attempt / "_result.json").read_text())
            if result.get("termination_reason") in {"succeeded", "failed", "finished"}:
                return attempt
    return None


def new_attempt(seed_directory):
    seed_directory.mkdir(parents=True, exist_ok=True)
    for i in range(1, 1_000_000):
        path = seed_directory / f"attempt-{i:04d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError("too many trial attempts")


def prepare_scheduled_config(settings):
    from manimux.cli import load_config

    profile = load_profile(settings["profile"])
    config = load_config(settings["experiment"], local=settings.get("local"))
    config["robot"]["options"]["endpoint"] = settings["endpoint"]
    config["policy"]["options"]["server"] = settings["policy_url"]
    if settings.get("expected_backend") is not None:
        config["policy"]["expected_backend"] = deepcopy(settings["expected_backend"])
    if config["robot"]["type"] != "asyncsim" or not config["policy"]["expected_backend"]:
        raise ValueError("scheduled evaluation requires asyncsim and a pinned expected_backend identity")
    validate_manimux_profile(config, config["run"]["task"], profile.streams)
    # Public batch CALL cannot carry RTC/PAINT/AAC conditions. Reject before
    # opening a backend connection or starting group preparation.
    if config["inference"]["algorithm"] not in {"async", "serial"}:
        raise ValueError("scheduled timing/batch contract supports Async and Serial only; RTC batch is not supported")
    if not config["run"].get("simulation_time_timeline"):
        raise ValueError("scheduled evaluation requires simulation_time_timeline=true")
    return config, profile


def run_scheduled_eval(settings, *, executor_factory=ScheduledManiMuxExecutor):
    config, profile = prepare_scheduled_config(settings)
    digest = hashlib.sha256(
        json.dumps(
            {"settings": settings, "manimux": config, "profile": profile.to_dict()}, sort_keys=True, default=str
        ).encode()
    ).hexdigest()
    root = Path(settings["output_directory"])
    root.mkdir(parents=True, exist_ok=True)
    complete, errors = {}, {}
    n = settings["num_envs"]
    batch, timeouts = settings["batch"], settings["timeouts"]
    for group_index, offset in enumerate(range(0, len(settings["seeds"]), n)):
        real_seeds = settings["seeds"][offset : offset + n]
        seeds = real_seeds + [real_seeds[-1]] * (n - len(real_seeds))
        directories = [None] * n
        active = []
        for i, seed in enumerate(real_seeds):
            seed_directory = root / f"seed-{seed:06d}"
            saved = completed_attempt(seed_directory, config_digest=digest, seed=seed)
            if saved is not None:
                complete[seed] = str(saved)
            else:
                active.append(i)
                directories[i] = str(new_attempt(seed_directory))
        if not active:
            continue
        group_id = f"{digest[:12]}-group-{group_index}"
        connector_factory = xpolicylab_connector_factory(config["policy"], group_id, capacity=batch["capacity"])
        executor = executor_factory(
            config,
            endpoint=settings["endpoint"],
            connector_factory=connector_factory,
            max_batch_size=batch["max_size"],
            max_wait_s=batch["max_wait_ms"] / 1000.0,
            handoff_timeout_s=batch["handoff_timeout_s"],
            request_timeout_s=timeouts["request_s"],
            ik_devices=settings.get("ik_devices"),
            expected_profile_sha256=profile_sha256(profile),
        )

        def save(i, run):
            seed = seeds[i]
            path = Path(directories[i])
            outcome = outcome_from_manimux_run(run, config, path)
            manifest = BenchmarkManifest(
                run_id=f"{group_id}-seed-{seed}",
                task=config["run"]["task"],
                seed=seed,
                condition=profile.condition,
                policy=settings["policy"],
                checkpoint=settings["checkpoint"],
                profile_name=profile.name,
                profile_sha256=profile_sha256(profile),
                metadata={
                    "topology": "multi_physics_scene",
                    "env_index": i,
                    "scheduled_config_sha256": digest,
                    "group_id": group_id,
                    "layout_sha256": run["asyncsim_result"]["result"].get("layout_sha256"),
                },
            )
            BenchmarkArtifacts(
                manifest,
                outcome.result(),
                build_async_metrics(outcome.runtime_metrics, outcome.audit),
                profile,
                outcome.audit,
                outcome.packets,
            ).write(path)
            complete[seed] = str(path)

        try:
            runs = executor.run_group(
                seeds, directories=directories, timeout_s=timeouts["episode_s"], on_complete=save, active_envs=active
            )
        except Exception as exc:
            runs = {i: {"error": f"{type(exc).__name__}: {exc}"} for i in active if seeds[i] not in complete}
        for i, run in runs.items():
            if "error" in run:
                errors[seeds[i]] = run["error"]
                Path(directories[i], "_error.json").write_text(json.dumps(run, indent=2) + "\n")
        for i in active:
            if seeds[i] not in complete and seeds[i] not in errors:
                errors[seeds[i]] = "trial finished without durable artifacts"
        # An incomplete stateful backend transaction must not be retried by
        # advancing automatically into a new group against the same service.
        if errors:
            break
    return {"completed": complete, "errors": errors, "config_sha256": digest}
