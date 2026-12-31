#!/usr/bin/env python3
"""Six-hour GitHub Actions pipeline for DAI-0.1B.

Prepared datasets, tokenizer files and full optimizer checkpoints are
restored from GitHub Actions cache. A versioned GitHub Release is the durable
fallback for the complete optimizer checkpoint. Each invocation trains the
first unfinished stage for the safe time remaining in the six-hour job.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dai.utils import checkpoint_root, data_root, load_yaml, setup_logging, write_json  # noqa: E402

LOG = logging.getLogger("dai.github_pipeline")
STAGES = ("stage1", "stage2", "stage3")
TRAINING_STATE_RELEASE_TAG = "dai-0.1b-training-state"
OUTPUT_ROOT = ROOT / "github_output"
JOB_LIMIT_SECONDS = 6 * 60 * 60
# Leave room for checkpoint packaging, cache upload and GitHub Release uploads.
FINALIZATION_RESERVE_SECONDS = 30 * 60


def _run_command(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}\n{detail}")
    return result


def _github_context() -> tuple[str, str]:
    repo = os.getenv("GITHUB_REPOSITORY", "").strip()
    ref = os.getenv("GITHUB_REF_NAME", "").strip()
    if not repo or not ref:
        raise RuntimeError("This entry point must run inside GitHub Actions (GITHUB_REPOSITORY/GITHUB_REF_NAME missing).")
    if not (os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")):
        raise RuntimeError("GH_TOKEN is missing. The workflow must grant contents: write permission for Release assets.")
    if shutil.which("gh") is None:
        raise RuntimeError("GitHub CLI (gh) is not installed on this runner.")
    return repo, ref


def _config_hashes() -> dict[str, str]:
    """Hash the training contract and code paths that affect checkpoint compatibility."""
    result: dict[str, str] = {}
    paths = [
        ROOT / "configs" / "model.yaml",
        ROOT / "configs" / "stages.yaml",
        ROOT / "configs" / "datasets.yaml",
        ROOT / "requirements.txt",
        ROOT / "main.py",
        ROOT / "train.py",
        ROOT / "scripts" / "run_pipeline.py",
        *sorted((ROOT / "dai").glob("*.py")),
    ]
    for path in paths:
        if path.is_file():
            key = path.relative_to(ROOT).as_posix()
            result[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _has_checkpoint() -> bool:
    return any((checkpoint_root() / stage / "latest.pt").is_file() for stage in STAGES)


def _restore_previous_state_release(repo: str) -> bool:
    """Restore a full optimizer checkpoint from the rolling GitHub Release.

    Actions cache is the fast path. The Release is the durable fallback when
    the cache expires or is evicted; it preserves AdamW moments and the exact
    training step. Every state asset is versioned, and state.json is uploaded
    last, so a failed publication leaves the previous pointer usable.
    """
    if os.getenv("DAI_RESET_TRAINING", "false").lower() in {"1", "true", "yes", "on"}:
        LOG.warning("start_fresh=true: previous training-state Release will not be restored.")
        return False
    if _has_checkpoint():
        LOG.info("A checkpoint was restored from Actions cache; retaining its full optimizer state.")
        return True

    with tempfile.TemporaryDirectory(prefix="dai-release-restore-") as temporary:
        destination = Path(temporary)
        release_probe = _run_command(
            ["gh", "release", "view", TRAINING_STATE_RELEASE_TAG, "--repo", repo],
            check=False,
        )
        if release_probe.returncode != 0:
            probe_error = (release_probe.stderr or release_probe.stdout or "").lower()
            if "404" in probe_error or "not found" in probe_error:
                LOG.info("No previous training-state Release found; this run will prepare data and start at Stage 1 step 0.")
                return False
            raise RuntimeError(f"Could not inspect training-state Release: {release_probe.stderr.strip()}")

        release_info = _run_command(
            [
                "gh", "api", f"repos/{repo}/releases/tags/{TRAINING_STATE_RELEASE_TAG}",
                "--jq",
                '([.assets[] | select(.name | startswith("dai-state-"))] | sort_by(.created_at) | last | .name) // "state.json"',
            ],
            check=False,
        )
        if release_info.returncode != 0:
            raise RuntimeError(f"Could not list training-state Release assets: {release_info.stderr.strip()}")
        state_asset = (release_info.stdout or "").strip() or "state.json"
        if Path(state_asset).name != state_asset or state_asset not in {"state.json"} and not state_asset.startswith("dai-state-"):
            raise RuntimeError(f"Invalid state asset name returned by GitHub: {state_asset!r}")
        state_download = _run_command(
            [
                "gh", "release", "download", TRAINING_STATE_RELEASE_TAG,
                "--repo", repo, "--pattern", state_asset, "--dir", str(destination),
            ],
            check=False,
        )
        state_path = destination / state_asset
        if state_download.returncode != 0 or not state_path.is_file():
            LOG.info("No previous training-state Release found; this run will prepare data and start at Stage 1 step 0.")
            return False

        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("state_asset") and state.get("state_asset") != state_asset:
                raise ValueError("Downloaded state pointer does not match its declared asset name")
            stage = str(state.get("stage", ""))
            if stage not in STAGES:
                raise ValueError(f"Unknown saved stage: {stage!r}")
            if state.get("config_sha256") != _config_hashes():
                raise RuntimeError("Saved checkpoint was created with different model/dataset/training configuration.")

            asset_fields = {
                "checkpoint_asset": "dai-checkpoint-",
                "latest_asset": "dai-latest-",
                "tokenizer_asset": "dai-tokenizer-",
                "tokenizer_meta_asset": "dai-tokenizer-meta-",
            }
            asset_names: list[str] = []
            for field, prefix in asset_fields.items():
                name = str(state.get(field, ""))
                if Path(name).name != name or not name.startswith(prefix):
                    raise ValueError(f"Invalid or missing {field} in state.json")
                asset_names.append(name)
            revisions_asset = state.get("dataset_revisions_asset")
            if revisions_asset:
                name = str(revisions_asset)
                if Path(name).name != name or not name.startswith("dai-dataset-revisions-"):
                    raise ValueError("Invalid dataset_revisions_asset in state.json")
                asset_names.append(name)

            command = [
                "gh", "release", "download", TRAINING_STATE_RELEASE_TAG,
                "--repo", repo, "--dir", str(destination),
            ]
            for name in asset_names:
                command.extend(["--pattern", name])
            download = _run_command(command, check=False)
            if download.returncode != 0:
                raise RuntimeError(f"Could not download all versioned checkpoint assets: {download.stderr.strip()}")
            for name in asset_names:
                if not (destination / name).is_file():
                    raise FileNotFoundError(f"Training-state Release is missing asset: {name}")

            target_dir = checkpoint_root() / stage
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(destination / state["checkpoint_asset"], target_dir / "latest.pt")
            shutil.copy2(destination / state["latest_asset"], target_dir / "latest.json")

            tokenizer_target = data_root() / "tokenizer"
            tokenizer_target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(destination / state["tokenizer_asset"], tokenizer_target / "tokenizer.json")
            shutil.copy2(destination / state["tokenizer_meta_asset"], tokenizer_target / "tokenizer_meta.json")
            if revisions_asset:
                shutil.copy2(destination / revisions_asset, data_root() / "dataset_revisions.json")

            LOG.warning(
                "Restored FULL checkpoint from GitHub Release: %s step %s/%s (including AdamW optimizer state).",
                stage, state.get("step", "?"), state.get("total_steps", "?"),
            )
            return True
        except Exception as exc:
            # Never silently start from step zero when a previous Release exists
            # but its checkpoint cannot be restored.
            raise RuntimeError(f"Existing training-state Release is not safely restorable: {exc}") from exc


def _prepare_data_and_tokenized_caches() -> None:
    """Download only missing/stale sources, then build/reuse tokenizer + binary caches."""
    from main import download_all
    from dai.tokenizer import (
        prepared_stage_fingerprint,
        tokenize_all_stages,
        train_tokenizer,
    )
    from dai.trainer import _validate_prepared_stage

    model_config = ROOT / "configs" / "model.yaml"
    stage_config = ROOT / "configs" / "stages.yaml"
    stage_cfg = load_yaml(stage_config)["stages"]

    # main.download_all pins HF commit revisions and reuses verified completed
    # source shards. It is imported as a function; its local idle loop is not run.
    download_all()

    for stage in STAGES:
        _validate_prepared_stage(stage, stage_cfg[stage], data_root())

    has_checkpoint = _has_checkpoint()
    tokenizer_file = data_root() / "tokenizer" / "tokenizer.json"
    tokenizer_meta_file = data_root() / "tokenizer" / "tokenizer_meta.json"
    if has_checkpoint:
        if not tokenizer_file.is_file() or not tokenizer_meta_file.is_file():
            raise RuntimeError(
                "A model checkpoint exists but its shared tokenizer metadata is missing. "
                "Refusing to create a new tokenizer because that would change token IDs."
            )
        try:
            tokenizer_meta = json.loads(tokenizer_meta_file.read_text(encoding="utf-8"))
            current_fingerprints = {stage: prepared_stage_fingerprint(stage) for stage in STAGES}
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not validate the saved tokenizer against the prepared corpora: {exc}") from exc
        if tokenizer_meta.get("prepared_fingerprints") != current_fingerprints:
            raise RuntimeError(
                "Prepared corpora differ from those used by the saved model. "
                "The tokenizer cannot be rebuilt while resuming a checkpoint. "
                "Restore the matching Actions cache or deliberately run start_fresh=true."
            )

    train_tokenizer(STAGES, str(model_config), force=False)
    counts = tokenize_all_stages(STAGES, str(model_config), force=False)
    for stage in STAGES:
        LOG.info("Tokenized data ready: %s=%s samples", stage, f"{counts[stage]:,}")

    # Keep the project size guard explicit in the logs before the job enters training.
    from dai.utils import directory_size_bytes
    LOG.info(
        "Prepared project data size: %.2f GiB (configured limit %.2f GiB)",
        directory_size_bytes(data_root()) / (1024 ** 3),
        float(os.getenv("DAI_DATA_MAX_GB", "9.0")),
    )


def _checkpoint_info(*, include_payload: bool = False) -> tuple[str, dict[str, Any]] | None:
    """Read checkpoint progress cheaply; load the large tensor payload only for export."""
    import torch

    for stage in reversed(STAGES):
        path = checkpoint_root() / stage / "latest.pt"
        if not path.is_file():
            continue
        sidecar_path = path.with_name("latest.json")
        payload = None
        sidecar: dict[str, Any] = {}
        if sidecar_path.is_file():
            try:
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                sidecar = {}

        if not sidecar or "step" not in sidecar or "total_steps" not in sidecar:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            plan = payload.get("training_plan", {})
            sidecar = {
                "stage": stage,
                "step": int(payload.get("step", 0)),
                "total_steps": int(plan.get("schedule_total_steps", 0)),
                "completed": bool(
                    int(plan.get("schedule_total_steps", 0)) > 0
                    and int(payload.get("step", 0)) >= int(plan.get("schedule_total_steps", 0))
                ),
                "data_samples_seen": int(payload.get("data_samples_seen", 0)),
            }
        elif include_payload:
            payload = torch.load(path, map_location="cpu", weights_only=False)

        metadata: dict[str, Any] = {
            "step": int(sidecar.get("step", 0)),
            "total_steps": int(sidecar.get("total_steps", 0)),
            "completed": bool(sidecar.get("completed", False)),
        }
        if payload is not None:
            metadata["payload"] = payload
        return stage, metadata
    return None


def _next_stage() -> str | None:
    info = _checkpoint_info()
    if info is None:
        return "stage1"
    current_stage, metadata = info
    if not metadata["completed"]:
        return current_stage
    index = STAGES.index(current_stage)
    return STAGES[index + 1] if index + 1 < len(STAGES) else None


def _remaining_training_hours() -> float:
    started = float(os.getenv("DAI_JOB_STARTED_AT", "0") or 0)
    if started <= 0:
        started = float(os.getenv("DAI_PIPELINE_STARTED_AT", "0") or 0)
    elapsed = max(0.0, time.time() - started) if started > 0 else 0.0
    remaining = JOB_LIMIT_SECONDS - elapsed - FINALIZATION_RESERVE_SECONDS
    LOG.info(
        "Six-hour job budget: elapsed=%.1f min | finalization reserve=%.1f min | training available=%.1f min",
        elapsed / 60,
        FINALIZATION_RESERVE_SECONDS / 60,
        max(0.0, remaining) / 60,
    )
    return max(0.0, remaining / 3600.0)


def run_pipeline() -> None:
    repo, ref = _github_context()
    root = data_root()
    checkpoint_root()
    LOG.info("DAI 0.1B GitHub Actions pipeline | job limit=6h | Stage 1 target=10,000 steps")
    LOG.info("Repository=%s | ref=%s | runner=%s", repo, ref, os.getenv("RUNNER_NAME", "unknown"))
    LOG.info("Data root=%s | checkpoint root=%s", root, checkpoint_root())

    if not _has_checkpoint():
        _restore_previous_state_release(repo)

    _prepare_data_and_tokenized_caches()

    from dai.trainer import train_stage

    # Continue in stage order. If a stage completes with time remaining, advance
    # immediately to the next stage in this same six-hour job.
    while True:
        stage = _next_stage()
        if stage is None:
            LOG.info("All three training stages are complete.")
            break

        hours = _remaining_training_hours()
        if hours < 0.05:
            LOG.warning("Not enough safe time remains to begin a training segment; checkpoint/cache will be preserved.")
            break

        info = _checkpoint_info()
        if info and info[0] == stage:
            LOG.info(
                "========== RESUME %s | step %d/%d | %.2f hours =========",
                stage.upper(), info[1]["step"], info[1]["total_steps"], hours,
            )
        else:
            stage_cfg = load_yaml(ROOT / "configs" / "stages.yaml")["stages"][stage]
            LOG.info(
                "========== START %s | target %d steps | %.2f hours =========",
                stage.upper(), int(stage_cfg["total_steps"]), hours,
            )

        train_stage(
            stage,
            model_config_path=str(ROOT / "configs" / "model.yaml"),
            stage_config_path=str(ROOT / "configs" / "stages.yaml"),
            max_hours=hours,
        )

        latest = _checkpoint_info()
        if latest is None:
            raise RuntimeError("Training returned without writing a checkpoint.")
        latest_stage, latest_meta = latest
        LOG.info(
            "Training segment saved: stage=%s step=%d/%d completed=%s",
            latest_stage,
            latest_meta["step"],
            latest_meta["total_steps"],
            latest_meta["completed"],
        )
        if latest_stage != stage or not latest_meta["completed"]:
            # The current six-hour time slice ended before this stage was complete.
            break


def _create_output_package() -> None:
    """Prepare versioned full-state Release assets and the final model export."""
    from safetensors.torch import save_file
    from dai.model import model_from_yaml

    info = _checkpoint_info(include_payload=True)
    if info is None:
        LOG.warning("No training checkpoint exists yet; dataset/tokenizer cache will still be saved.")
        return

    stage, metadata = info
    payload = metadata["payload"]
    tokenizer_source = data_root() / "tokenizer"
    if not (tokenizer_source / "tokenizer.json").is_file() or not (tokenizer_source / "tokenizer_meta.json").is_file():
        LOG.warning("Tokenizer files are missing; a resumable training-state Release cannot be created.")
        return

    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    training_state_dir = OUTPUT_ROOT / "training_state"
    training_state_dir.mkdir(parents=True, exist_ok=True)

    run_id = os.getenv("GITHUB_RUN_ID", "local")
    run_attempt = os.getenv("GITHUB_RUN_ATTEMPT", "1")
    suffix = f"{run_id}-{run_attempt}"
    checkpoint_asset = f"dai-checkpoint-{suffix}.pt"
    latest_asset = f"dai-latest-{suffix}.json"
    tokenizer_asset = f"dai-tokenizer-{suffix}.json"
    tokenizer_meta_asset = f"dai-tokenizer-meta-{suffix}.json"
    revisions_asset = f"dai-dataset-revisions-{suffix}.json"
    state_asset = f"dai-state-{suffix}.json"

    source_checkpoint = checkpoint_root() / stage / "latest.pt"
    checkpoint_target = training_state_dir / checkpoint_asset
    try:
        os.link(source_checkpoint, checkpoint_target)
    except OSError:
        shutil.copy2(source_checkpoint, checkpoint_target)

    checkpoint_size = checkpoint_target.stat().st_size
    # Each GitHub Release asset must be smaller than 2 GiB.
    if checkpoint_size >= 2 * (1024 ** 3):
        raise RuntimeError(
            f"Full checkpoint is {checkpoint_size / (1024 ** 3):.2f} GiB; "
            "GitHub Release assets must be smaller than 2 GiB."
        )

    sidecar_path = checkpoint_root() / stage / "latest.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.is_file() else {
        "stage": stage,
        "step": int(metadata["step"]),
        "total_steps": int(metadata["total_steps"]),
        "completed": bool(metadata["completed"]),
        "data_samples_seen": int(payload.get("data_samples_seen", 0)),
    }
    write_json(training_state_dir / latest_asset, sidecar)
    shutil.copy2(tokenizer_source / "tokenizer.json", training_state_dir / tokenizer_asset)
    shutil.copy2(tokenizer_source / "tokenizer_meta.json", training_state_dir / tokenizer_meta_asset)

    revisions = data_root() / "dataset_revisions.json"
    if revisions.is_file():
        shutil.copy2(revisions, training_state_dir / revisions_asset)
    else:
        revisions_asset = ""

    all_complete = bool(stage == "stage3" and metadata["completed"])
    state = {
        **sidecar,
        "all_stages_complete": all_complete,
        "checkpoint_asset": checkpoint_asset,
        "latest_asset": latest_asset,
        "tokenizer_asset": tokenizer_asset,
        "tokenizer_meta_asset": tokenizer_meta_asset,
        "dataset_revisions_asset": revisions_asset or None,
        "state_asset": state_asset,
        "checkpoint_size_bytes": checkpoint_size,
        "optimizer_state_saved": bool(payload.get("optimizer_state") is not None),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_sha256": _config_hashes(),
    }
    write_json(training_state_dir / "state.json", state)
    write_json(training_state_dir / state_asset, state)

    if all_complete:
        final_dir = OUTPUT_ROOT / "final_model"
        final_dir.mkdir(parents=True, exist_ok=True)
        cfg = load_yaml(ROOT / "configs" / "model.yaml")
        model = model_from_yaml(cfg["model"])
        model.load_state_dict(payload["model_state"])
        model.eval()
        final_state = {
            name: tensor.detach().to(device="cpu", dtype=torch.float16 if tensor.is_floating_point() else tensor.dtype).contiguous()
            for name, tensor in model.state_dict().items()
        }
        save_file(final_state, str(final_dir / "model.safetensors"))
        write_json(final_dir / "config.json", cfg["model"])
        shutil.copy2(tokenizer_source / "tokenizer.json", final_dir / "tokenizer.json")
        shutil.copy2(tokenizer_source / "tokenizer_meta.json", final_dir / "tokenizer_meta.json")
        if revisions.is_file():
            shutil.copy2(revisions, final_dir / "dataset_revisions.json")
        (final_dir / "README.md").write_text(
            "# DAI 0.1B final weights\n\n"
            "Final Stage 3 checkpoint for the DAI 0.1B research model.\n\n"
            f"Parameters: {sum(value.numel() for value in model.parameters()):,}.\n"
            "Weights are stored in FP16 safetensors format. The tokenizer and model config are included.\n",
            encoding="utf-8",
        )
        LOG.info("Final model export prepared: %s", final_dir)

    output_bytes = sum(path.stat().st_size for path in OUTPUT_ROOT.rglob("*") if path.is_file())
    LOG.info(
        "GitHub Release package ready: stage=%s step=%d/%d complete=%s checkpoint=%.2f GiB package=%.2f GiB",
        stage, sidecar["step"], sidecar["total_steps"], all_complete,
        checkpoint_size / (1024 ** 3), output_bytes / (1024 ** 3),
    )


def main() -> int:
    setup_logging()
    os.environ.setdefault("DAI_PIPELINE_STARTED_AT", str(time.time()))
    previous_sigterm_handler = signal.getsignal(signal.SIGTERM)

    def _graceful_pipeline_sigterm(signum, frame) -> None:
        LOG.warning("SIGTERM received during data preparation/pipeline; stopping so workflow finalization can save current state.")
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _graceful_pipeline_sigterm)
    failed = False
    try:
        run_pipeline()
    except KeyboardInterrupt:
        LOG.warning("Training interrupted. The last safe checkpoint is being packaged for the next workflow run.")
        failed = True
    except Exception:
        failed = True
        LOG.exception("DAI GitHub Actions pipeline failed")
    finally:
        try:
            _create_output_package()
        except Exception:
            failed = True
            LOG.exception("Could not create the full training-state/final model package")
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm_handler)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
