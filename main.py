#!/usr/bin/env python3
"""Download and prepare all approved DAI datasets, then stay alive until stopped."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Set cache locations before importing Hugging Face libraries.
DATA_DIR = Path(os.getenv("DAI_DATA_ROOT", str(ROOT / "data"))).expanduser().resolve()
os.environ.setdefault("HF_HOME", str(DATA_DIR / ".hf"))
os.environ.setdefault("HF_HUB_CACHE", str(DATA_DIR / ".hf" / "hub"))
os.environ.setdefault("HF_DATASETS_CACHE", str(DATA_DIR / ".hf" / "datasets"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from huggingface_hub import HfApi  # noqa: E402
from dai.data import prepare_stage, source_identity  # noqa: E402
from dai.utils import data_root, load_yaml, setup_logging, write_json  # noqa: E402

LOG = logging.getLogger("dai.download")
STAGES = ("stage1", "stage2", "stage3")


def stage_is_ready(stage: str, dataset_stage_cfg: dict, stage_training_cfg: dict) -> bool:
    """Reuse a stage only when its source configs, byte minima and language minima match."""
    stage_dir = data_root() / "processed" / stage
    report_path = stage_dir / "prepare_report.json"
    if not report_path.is_file():
        return False
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        sources = report.get("sources", [])
        configured_sources = {
            str(item.get("name", "")): item
            for item in dataset_stage_cfg.get("sources", [])
            if item.get("enabled", True) and item.get("license_confirmed", False)
        }
        prepared_by_name = {str(item.get("name", "")): item for item in sources}
        if not sources or set(configured_sources) != set(prepared_by_name):
            return False

        total_bytes = sum(int(item.get("accepted_text_bytes", 0)) for item in sources)
        if total_bytes < int(stage_training_cfg.get("min_prepared_text_bytes", 0)):
            LOG.warning(
                "Prepared %s is below its minimum: %.1f / %.1f MiB; refreshing sources",
                stage, total_bytes / (1024**2), int(stage_training_cfg.get("min_prepared_text_bytes", 0)) / (1024**2),
            )
            return False

        available_languages = {
            str(item.get("language"))
            for item in sources
            if item.get("language") and int(item.get("accepted_text_bytes", 0)) > 0
        }
        if not set(stage_training_cfg.get("required_languages", [] )).issubset(available_languages):
            return False

        source_bytes = {str(item.get("name")): int(item.get("accepted_text_bytes", 0)) for item in sources}
        for group in stage_training_cfg.get("required_source_groups", []):
            group_size = sum(source_bytes.get(str(name), 0) for name in group.get("names", []))
            if group_size < int(group.get("min_accepted_bytes", 0)):
                LOG.warning(
                    "Prepared %s source group '%s' is below minimum (%.1f MiB); refreshing sources",
                    stage, group.get("description", "required"), group_size / (1024**2),
                )
                return False

        for name, configured in configured_sources.items():
            source_report = prepared_by_name[name]
            marker_path = stage_dir / f".{name}.complete.json"
            if not marker_path.is_file():
                return False
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                return False
            if marker.get("identity") != source_identity(configured):
                LOG.info("Prepared source %s has an outdated config; it will be refreshed", name)
                return False
            for field in ("train_file", "valid_file"):
                file_name = source_report.get(field)
                if not file_name:
                    return False
                path = stage_dir / str(file_name)
                if not path.is_file() or path.stat().st_size <= 0:
                    return False
        return True
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def pin_dataset_revisions(config: dict) -> None:
    """Pin Hugging Face dataset commits once so a resumed run sees identical source data."""
    manifest_path = data_root() / "dataset_revisions.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        manifest = {}
    entries = manifest.get("sources", {}) if isinstance(manifest, dict) else {}
    if not isinstance(entries, dict):
        entries = {}

    token = os.getenv("HF_TOKEN") or None
    api = HfApi(token=token)
    changed = False
    for stage in STAGES:
        for source in config.get(stage, {}).get("sources", []):
            if not source.get("enabled", True) or not source.get("license_confirmed", False):
                continue
            repo_id = str(source.get("repo_id", "")).strip()
            name = str(source.get("name", "")).strip()
            if not repo_id or not name:
                continue
            previous = entries.get(name, {})
            if previous.get("repo_id") == repo_id and previous.get("revision"):
                continue
            info = api.dataset_info(repo_id=repo_id, revision="main")
            revision = str(info.sha)
            entries[name] = {"repo_id": repo_id, "revision": revision}
            changed = True
            LOG.info("Pinned dataset %s (%s) to revision %s", name, repo_id, revision[:12])

    if changed or not manifest_path.is_file():
        write_json(manifest_path, {"sources": entries})


def download_all() -> None:
    cfg = load_yaml(ROOT / "configs" / "datasets.yaml")
    training_stages = load_yaml(ROOT / "configs" / "stages.yaml")["stages"]
    pin_dataset_revisions(cfg)
    configured_budget = sum(int(cfg.get(stage, {}).get("max_text_bytes", 0)) for stage in STAGES)
    LOG.info("DAI dataset preparation starting | target=%s | configured text budget=%.2f GiB", data_root(), configured_budget / (1024 ** 3))

    for stage in STAGES:
        if stage_is_ready(stage, cfg.get(stage, {}), training_stages.get(stage, {})):
            LOG.info("Already prepared; reusing local data: %s", stage)
            continue
        LOG.info("========== DOWNLOAD + PREPARE %s =========", stage.upper())
        report = prepare_stage(stage, str(ROOT / "configs" / "datasets.yaml"))
        LOG.info(
            "%s completed | records=%s | accepted text=%.2f GiB",
            stage,
            report.get("total_documents", 0),
            int(report.get("total_accepted_text_bytes", 0)) / (1024 ** 3),
        )

    LOG.info("All enabled and license-confirmed datasets are prepared in %s", data_root())


def main() -> int:
    setup_logging()
    try:
        download_all()
    except KeyboardInterrupt:
        LOG.warning("Dataset preparation interrupted. Re-run `python main.py`; completed stages will be reused.")
        return 130
    except Exception:
        LOG.exception("Dataset preparation failed")
        return 1

    # Required one-time ready signal, followed by a low-CPU infinite wait.
    print("سلام", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        LOG.info("Downloader process stopped by Ctrl+C. Prepared data remains on disk.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
