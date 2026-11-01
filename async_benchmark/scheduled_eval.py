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


def skipped_attempt(seed_directory, *, config_digest, seed):
    """跳过记录独立于评分产物，并按原配置和布局身份续跑。"""
    for attempt in sorted(seed_directory.glob("attempt-*")):
        marker = attempt / "_skipped.json"
        if not marker.is_file():
            continue
        data = json.loads(marker.read_text())
        if data.get("seed") != seed or data.get("scheduled_config_sha256") != config_digest:
            raise ValueError(f"skip resume identity mismatch: {attempt}")
        if data.get("reason") not in {"unstable_layout", "invalid_saved_layout"} or not data.get("layout_sha256"):
            raise ValueError(f"invalid layout skip record: {attempt}")
        return attempt
    return None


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


def scheduled_config_digest(settings, config, profile):
    return hashlib.sha256(json.dumps(
        {"settings": settings, "manimux": config, "profile": profile.to_dict()}, sort_keys=True, default=str,
    ).encode()).hexdigest()


def _relocate_config(value, old, new):
    if isinstance(value, (str, Path)):
        return str(value).replace(str(old), str(new))
    if isinstance(value, list):
        return [_relocate_config(v, old, new) for v in value]
    if isinstance(value, dict):
        return {k: _relocate_config(v, old, new) for k, v in value.items()}
    return value


def _resume_translation(source, source_config, source_profile, settings, document):
    translated = {"settings": deepcopy(source), "manimux": deepcopy(source_config),
                  "profile": source_profile.to_dict()}
    if document["schema_version"] == 1:
        mappings = [{"source": document["source_root"], "target": document["target_root"]}]
    else:
        mappings = document["relocations"]
        allowed = {str(Path(document["source_root"]).resolve()),
                   str(Path(source["experiment"]).parent.resolve()),
                   str(Path(source["output_directory"]).resolve())}
        if not isinstance(mappings, list) or len({m["source"] for m in mappings}) != len(mappings):
            raise ValueError("invalid resume path mappings")
        for mapping in mappings:
            if set(mapping) != {"source", "target"} or mapping["source"] not in allowed:
                raise ValueError("resume mapping is outside the source configuration")
            if not Path(mapping["target"]).resolve().is_relative_to(Path(document["target_root"]).resolve()):
                raise ValueError("resume mapping is outside the target root")
    for mapping in sorted(mappings, key=lambda m: len(m["source"]), reverse=True):
        translated = _relocate_config(translated, mapping["source"], mapping["target"])
    change = document.get("concurrency_change")
    if change is not None:
        if (document["schema_version"] != 2 or set(change) != {"from", "to", "reason"}
                or not isinstance(change["reason"], str) or not change["reason"].strip()):
            raise ValueError("concurrency migration requires an explicit reason")
        old, new = change["from"], change["to"]
        if (type(old) is not int or type(new) is not int or not 2 <= new < old
                or source["num_envs"] != old or settings["num_envs"] != new):
            raise ValueError("invalid concurrency reduction")
        translated["settings"]["num_envs"] = new
        for key in ("max_size", "capacity"):
            if translated["settings"]["batch"][key] != old:
                raise ValueError("concurrency migration cannot change an independent batch policy")
            translated["settings"]["batch"][key] = new
        devices = translated["settings"].get("ik_devices")
        if devices is not None:
            if len(devices) != old or len(set(devices)) != 1:
                raise ValueError("concurrency migration cannot remap IK devices")
            translated["settings"]["ik_devices"] = devices[:new]
        server = translated["manimux"].get("policy_server")
        if isinstance(server, dict):
            if "num_envs" in server:
                if server["num_envs"] != old:
                    raise ValueError("policy server concurrency does not match")
                server["num_envs"] = new
            if "warmup_batch_sizes" in server:
                if server["warmup_batch_sizes"] != list(range(1, old + 1)):
                    raise ValueError("unexpected warmup batch sizes")
                server["warmup_batch_sizes"] = list(range(1, new + 1))
    return translated


def _imported_attempts(settings, config, profile, *, document=None, ancestry=()):
    """核验不可变的旧产物，不改写其原始身份信息。"""
    marker = Path(settings["output_directory"]) / "_resume.json"
    marker_key = str(marker.resolve())
    if marker_key in ancestry:
        raise ValueError("cyclic resume imports")
    if document is None:
        if not marker.exists():
            return {}, {}
        document = json.loads(marker.read_text())
    digest = scheduled_config_digest(settings, config, profile)
    if document.get("schema_version") not in {1, 2} or document.get("target_config_sha256") != digest:
        raise ValueError("import target configuration mismatch")
    source = load_scheduled_config(document["source_config"])
    source_config, source_profile = prepare_scheduled_config(source)
    source_digest = scheduled_config_digest(source, source_config, source_profile)
    if source_digest != document["source_config_sha256"]:
        raise ValueError("import source configuration changed")
    if document["schema_version"] == 2 and (
        document["source_num_envs"] != source["num_envs"] or document["target_num_envs"] != settings["num_envs"]
    ):
        raise ValueError("import concurrency metadata mismatch")
    translated = _resume_translation(source, source_config, source_profile, settings, document)
    if hashlib.sha256(json.dumps(translated, sort_keys=True, default=str).encode()).hexdigest() != digest:
        raise ValueError("import changes evaluation semantics beyond path relocation")
    source_status = None
    if document["schema_version"] == 2:
        # Validate the complete provenance chain before accepting a relocated
        # reference. Its original manifest/config identity is never rewritten.
        source_status = scheduled_resume_status(source, _resume_ancestry=(*ancestry, marker_key))
    completed, skipped = {}, {}
    for record in document["artifacts"]:
        seed, kind = record["seed"], record["kind"]
        if seed not in settings["seeds"] or seed in completed or seed in skipped:
            raise ValueError("invalid or duplicate imported seed")
        attempt = Path(record["attempt"]).resolve()
        if source_status is None:
            if attempt.parent != (Path(source["output_directory"]) / f"seed-{seed:06d}").resolve():
                raise ValueError("imported attempt is outside its source seed directory")
        elif (kind not in {"completed", "skipped"}
              or source_status[kind].get(seed) != str(attempt)):
            raise ValueError("imported attempt is not a validated source completion")
        required = ("_result.json", "_manifest.json", "_audit.json", "_async_metrics.json", "_profile.yml")
        if kind == "skipped":
            required = ("_skipped.json",)
        elif kind != "completed":
            raise ValueError("invalid imported artifact kind")
        if set(record["hashes"]) != set(required):
            raise ValueError("incomplete import artifact hashes")
        for name, expected in record["hashes"].items():
            if hashlib.sha256((attempt / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"import artifact hash mismatch: {attempt / name}")
        if kind == "completed":
            metadata = json.loads((attempt / "_manifest.json").read_text())
            if (metadata["seed"] != seed or metadata["task"] != config["run"]["task"]
                    or metadata["policy"] != settings["policy"] or metadata["checkpoint"] != settings["checkpoint"]
                    or metadata["profile_sha256"] != profile_sha256(profile)
                    or (source_status is None and metadata["metadata"]["scheduled_config_sha256"] != source_digest)):
                raise ValueError("imported result identity mismatch")
            layout = metadata["metadata"].get("layout_sha256")
            if json.loads((attempt / "_result.json").read_text()).get("termination_reason") not in {
                "succeeded", "failed", "finished",
            }:
                raise ValueError("imported result is not terminal")
            completed[seed] = str(attempt)
        else:
            metadata = json.loads((attempt / "_skipped.json").read_text())
            if (metadata.get("seed") != seed
                    or (source_status is None and metadata.get("scheduled_config_sha256") != source_digest)
                    or metadata.get("scored") is not False
                    or metadata.get("reason") not in {"unstable_layout", "invalid_saved_layout"}):
                raise ValueError("imported skip identity mismatch")
            layout = metadata.get("layout_sha256")
            skipped[seed] = str(attempt)
        if not layout or layout != record["layout_sha256"]:
            raise ValueError("imported layout identity mismatch")
    return completed, skipped


def create_scheduled_resume_import(settings, *, source_config, source_root, target_root, layouts,
                                   concurrency_change=None):
    """停止旧写入进程后，创建绑定原始产物哈希的续跑引用。"""
    config, profile = prepare_scheduled_config(settings)
    source = load_scheduled_config(source_config)
    status = scheduled_resume_status(source)
    document = {
        "schema_version": 2, "target_config_sha256": scheduled_config_digest(settings, config, profile),
        "source_config": str(source_config), "source_config_sha256": status["config_sha256"],
        "source_root": str(source_root), "target_root": str(target_root), "artifacts": [],
        "concurrency_change": deepcopy(concurrency_change),
        "source_num_envs": source["num_envs"], "target_num_envs": settings["num_envs"],
    }
    mappings = {}
    for old, new in ((source_root, target_root),
                     (Path(source["experiment"]).parent, Path(settings["experiment"]).parent),
                     (source["output_directory"], settings["output_directory"])):
        old, new = str(Path(old).resolve()), str(Path(new).resolve())
        if old != new:
            if old in mappings and mappings[old] != new:
                raise ValueError("conflicting resume path mappings")
            mappings[old] = new
    document["relocations"] = [{"source": old, "target": new} for old, new in mappings.items()]
    for kind in ("completed", "skipped"):
        names = (("_result.json", "_manifest.json", "_audit.json", "_async_metrics.json", "_profile.yml")
                 if kind == "completed" else ("_skipped.json",))
        for seed, path in status[kind].items():
            attempt = Path(path)
            document["artifacts"].append({
                "seed": seed, "kind": kind, "attempt": str(attempt), "layout_sha256": layouts[seed],
                "hashes": {name: hashlib.sha256((attempt / name).read_bytes()).hexdigest() for name in names},
            })
    _imported_attempts(settings, config, profile, document=document)
    return document


def scheduled_resume_status(settings, *, _resume_ancestry=()):
    """在启动 GPU 服务前确认整段固定计划是否已有完整有效产物。"""
    config, profile = prepare_scheduled_config(settings)
    digest = scheduled_config_digest(settings, config, profile)
    root = Path(settings["output_directory"])
    completed, skipped = _imported_attempts(settings, config, profile, ancestry=_resume_ancestry)
    for seed in settings["seeds"]:
        if seed in completed or seed in skipped:
            continue
        directory = root / f"seed-{seed:06d}"
        saved = completed_attempt(directory, config_digest=digest, seed=seed)
        if saved is not None:
            completed[seed] = str(saved)
        elif (saved := skipped_attempt(directory, config_digest=digest, seed=seed)) is not None:
            skipped[seed] = str(saved)
    return {"completed": completed, "skipped": skipped, "config_sha256": digest,
            "finished": len(completed) + len(skipped) == len(settings["seeds"])}


def run_scheduled_eval(settings, *, executor_factory=ScheduledManiMuxExecutor):
    config, profile = prepare_scheduled_config(settings)
    digest = scheduled_config_digest(settings, config, profile)
    root = Path(settings["output_directory"])
    root.mkdir(parents=True, exist_ok=True)
    complete, skipped = _imported_attempts(settings, config, profile)
    errors = {}
    n = settings["num_envs"]
    batch, timeouts = settings["batch"], settings["timeouts"]
    for group_index, offset in enumerate(range(0, len(settings["seeds"]), n)):
        real_seeds = settings["seeds"][offset : offset + n]
        seeds = real_seeds + [real_seeds[-1]] * (n - len(real_seeds))
        directories = [None] * n
        active = []
        for i, seed in enumerate(real_seeds):
            seed_directory = root / f"seed-{seed:06d}"
            saved = complete.get(seed) or completed_attempt(seed_directory, config_digest=digest, seed=seed)
            if saved is not None:
                complete[seed] = str(saved)
            elif (saved_skip := skipped.get(seed) or skipped_attempt(seed_directory, config_digest=digest, seed=seed)) is not None:
                skipped[seed] = str(saved_skip)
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
            if "skipped_layout" in run:
                marker = {
                    **run["skipped_layout"], "seed": seeds[i], "env_index": i,
                    "scheduled_config_sha256": digest, "group_id": group_id,
                    "layout_sha256": run["layout_sha256"], "scored": False,
                }
                if marker["reason"] not in {"unstable_layout", "invalid_saved_layout"}:
                    raise ValueError("unknown layout skip reason")
                Path(directories[i], "_skipped.json").write_text(json.dumps(marker, indent=2) + "\n")
                skipped[seeds[i]] = directories[i]
            elif "error" in run:
                errors[seeds[i]] = run["error"]
                Path(directories[i], "_error.json").write_text(json.dumps(run, indent=2) + "\n")
        for i in active:
            if seeds[i] not in complete and seeds[i] not in errors and seeds[i] not in skipped:
                errors[seeds[i]] = "trial finished without durable artifacts"
        # An incomplete stateful backend transaction must not be retried by
        # advancing automatically into a new group against the same service.
        if errors:
            break
    return {"completed": complete, "skipped": skipped, "errors": errors, "config_sha256": digest}
