#!/usr/bin/env python3
"""Build the shared tokenizer, tokenize every stage and train/resume DAI on CPU."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = Path(os.getenv("DAI_DATA_ROOT", str(ROOT / "data"))).expanduser().resolve()
os.environ.setdefault("HF_HOME", str(DATA_DIR / ".hf"))
os.environ.setdefault("HF_HUB_CACHE", str(DATA_DIR / ".hf" / "hub"))
os.environ.setdefault("HF_DATASETS_CACHE", str(DATA_DIR / ".hf" / "datasets"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

from dai.utils import checkpoint_root, data_root, load_yaml, setup_logging  # noqa: E402

LOG = logging.getLogger("dai.train")
STAGES = ("stage1", "stage2", "stage3")


def verify_prepared_data() -> None:
    cfg = load_yaml(ROOT / "configs" / "datasets.yaml")
    training_cfg = load_yaml(ROOT / "configs" / "stages.yaml")["stages"]
    from dai.trainer import _validate_prepared_stage

    for stage in STAGES:
        folder = data_root() / "processed" / stage
        report = folder / "prepare_report.json"
        if not report.is_file():
            raise FileNotFoundError(
                f"Missing {report}. Start `python main.py` in the first terminal and wait until it prints سلام."
            )
        info = json.loads(report.read_text(encoding="utf-8"))
        sources = info.get("sources", [])
        expected = {
            str(item.get("name", ""))
            for item in cfg.get(stage, {}).get("sources", [])
            if item.get("enabled", True) and item.get("license_confirmed", False)
        }
        prepared = {str(item.get("name", "")) for item in sources}
        if not sources or expected != prepared:
            raise RuntimeError(
                f"Prepared dataset source list for {stage} does not match the current configuration. "
                "Run `python main.py` again to refresh it."
            )
        for source in sources:
            for name_key in ("train_file", "valid_file"):
                name = source.get(name_key)
                if not name or not (folder / str(name)).is_file():
                    raise FileNotFoundError(f"Prepared shard for {stage} is missing: {name}")
        # Fail before several hours of tokenization if prepared data is too small.
        _validate_prepared_stage(stage, training_cfg[stage], data_root())


def checkpoint_progress(stage: str) -> tuple[int, int, bool]:
    folder = checkpoint_root() / stage
    path = folder / "latest.pt"
    sidecar = folder / "latest.json"
    if not path.is_file():
        return 0, 0, False
    if sidecar.is_file():
        try:
            info = json.loads(sidecar.read_text(encoding="utf-8"))
            total = int(info.get("total_steps", 0))
            step = int(info.get("step", 0))
            return step, total, bool(total > 0 and step >= total)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            LOG.warning("Checkpoint sidecar is unreadable; loading checkpoint metadata: %s", sidecar)
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    plan = payload.get("training_plan", {})
    total = int(plan.get("schedule_total_steps", 0))
    step = int(payload.get("step", 0))
    return step, total, bool(total > 0 and step >= total)


def run_training(*, rebuild_tokenizer: bool = False, retokenize: bool = False) -> None:
    from dai.tokenizer import tokenize_all_stages, train_tokenizer
    from dai.trainer import train_stage

    verify_prepared_data()
    model_cfg_path = str(ROOT / "configs" / "model.yaml")
    stages_cfg_path = str(ROOT / "configs" / "stages.yaml")
    model_cfg = load_yaml(model_cfg_path)

    # Rebuilding a tokenizer changes token IDs and invalidates every model checkpoint.
    existing_checkpoints = [checkpoint_root() / stage / "latest.pt" for stage in STAGES]
    has_checkpoint = any(path.is_file() for path in existing_checkpoints)
    if rebuild_tokenizer and has_checkpoint:
        raise RuntimeError(
            "A checkpoint already exists. Rebuilding the tokenizer would invalidate its token IDs. "
            "Keep the current tokenizer, or move the whole checkpoint/ folder aside before a deliberate fresh run."
        )

    tokenizer_meta_path = data_root() / "tokenizer" / "tokenizer_meta.json"
    tokenizer_file = data_root() / "tokenizer" / "tokenizer.json"
    if tokenizer_file.is_file() and tokenizer_meta_path.is_file() and not rebuild_tokenizer:
        try:
            meta = json.loads(tokenizer_meta_path.read_text(encoding="utf-8"))
            from dai.tokenizer import prepared_stage_fingerprint
            current = {stage: prepared_stage_fingerprint(stage) for stage in STAGES}
            if meta.get("prepared_fingerprints") != current:
                if has_checkpoint:
                    raise RuntimeError(
                        "Prepared datasets changed but model checkpoints already exist. Rebuilding the tokenizer would "
                        "change token IDs and invalidate resume. Restore the exact previous data/tokenizer or begin a new run."
                    )
                rebuild_tokenizer = True
                retokenize = True
                LOG.warning("Dataset fingerprints changed: automatically rebuilding tokenizer and all tokenized caches")
        except (OSError, ValueError, json.JSONDecodeError):
            if has_checkpoint:
                raise RuntimeError("Tokenizer metadata is unreadable while checkpoints exist; refusing to risk token-ID mismatch.")
            rebuild_tokenizer = True
            retokenize = True

    LOG.info("DAI 0.1B local training | CPU threads=%d | data=%s | checkpoints=%s", model_cfg["training"].get("num_threads", 8), data_root(), checkpoint_root())
    train_tokenizer(STAGES, model_cfg_path, force=rebuild_tokenizer)
    counts = tokenize_all_stages(STAGES, model_cfg_path, force=retokenize)
    for stage in STAGES:
        LOG.info("Prepared tokenized samples: %s=%s", stage, f"{counts[stage]:,}")

    for stage in STAGES:
        step, total, completed = checkpoint_progress(stage)
        if completed:
            LOG.info("Stage already complete; skipping: %s (%d/%d)", stage, step, total)
            continue
        LOG.info("========== TRAIN %s | starting from %d/%d =========", stage.upper(), step, total or int(load_yaml(stages_cfg_path)["stages"][stage]["total_steps"]))
        train_stage(
            stage,
            model_config_path=model_cfg_path,
            stage_config_path=stages_cfg_path,
            max_hours=None,
        )
        step, total, completed = checkpoint_progress(stage)
        if not completed:
            raise RuntimeError(
                f"{stage} returned before completion at step {step}/{total}. "
                "The checkpoint is saved; rerun `python train.py` to continue."
            )
        LOG.info("========== COMPLETE %s (%d/%d) =========", stage.upper(), step, total)

    LOG.info("All three DAI training stages are complete. Checkpoints are in %s", checkpoint_root())


def main() -> int:
    parser = argparse.ArgumentParser(description="DAI 0.1B local CPU training/resume")
    parser.add_argument("--rebuild-tokenizer", action="store_true", help="Relearn the shared tokenizer (only before any model checkpoint exists).")
    parser.add_argument("--retokenize", action="store_true", help="Rebuild tokenized binary caches using the existing tokenizer.")
    args = parser.parse_args()

    setup_logging()
    try:
        run_training(rebuild_tokenizer=args.rebuild_tokenizer, retokenize=args.retokenize)
    except KeyboardInterrupt:
        LOG.warning("Training process stopped. If Ctrl+C was received during an active training stage, its safe checkpoint was saved; run `python train.py` to continue.")
        return 130
    except Exception:
        LOG.exception("Training failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
