from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .data import iter_jsonl_records, jsonl_text_files
from .utils import data_root, enforce_data_limit, load_yaml, write_json

LOG = logging.getLogger("dai.tokenizer")
STAGES = ("stage1", "stage2", "stage3")


def _iter_text(stages: Sequence[str], sample_lines_per_stage: int) -> Iterator[str]:
    """Yield a bounded, deterministic sample from every prepared training stage."""
    for stage in stages:
        count = 0
        for record in iter_jsonl_records(jsonl_text_files(stage, "train")):
            text = record.get("text", "")
            if isinstance(text, str) and text.strip():
                yield text
                count += 1
                if count >= sample_lines_per_stage:
                    break
        LOG.info("Tokenizer sample collected: stage=%s lines=%d", stage, count)


def tokenizer_sha256(path: Path | None = None) -> str:
    file_path = path or (data_root() / "tokenizer" / "tokenizer.json")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def prepared_stage_fingerprint(stage: str) -> str:
    """Build a stable fingerprint for a prepared stage across fresh runners.

    Preparation reports contain operational counters (for example whether a
    shard was reused, how many duplicate rows were encountered, or how many
    bytes were scanned). Those values can differ when the same pinned corpus
    is reconstructed after an Actions cache expires. Only canonical source
    identity/count fields, pinned revisions, config bytes and shard sizes are
    included so the saved tokenizer remains reusable for the same corpus.
    """
    folder = data_root() / "processed" / stage
    digest = hashlib.sha256()
    report = folder / "prepare_report.json"
    if not report.is_file():
        raise FileNotFoundError(f"Missing prepared-stage report: {report}")

    try:
        report_data = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid prepared-stage report: {report}") from exc

    config_path = Path(__file__).resolve().parents[1] / "configs" / "datasets.yaml"
    if config_path.is_file():
        digest.update(config_path.read_bytes())
    revisions_path = data_root() / "dataset_revisions.json"
    if revisions_path.is_file():
        digest.update(revisions_path.read_bytes())

    canonical_sources = []
    for source in sorted(report_data.get("sources", []), key=lambda item: str(item.get("name", ""))):
        canonical_sources.append({
            key: source.get(key)
            for key in (
                "name", "language", "repo_id", "revision", "accepted_text_bytes",
                "accepted_documents", "train_file", "valid_file",
            )
        })
    canonical_report = {
        "stage": report_data.get("stage", stage),
        "sources": canonical_sources,
    }
    digest.update(json.dumps(canonical_report, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    shard_paths = sorted(folder.glob("*.train.jsonl.gz"))
    if not shard_paths:
        raise FileNotFoundError(f"No prepared training shards found for {stage} in {folder}")
    for path in shard_paths:
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"Prepared shard is missing or empty: {path}")
        digest.update(path.name.encode("utf-8"))
        digest.update(str(path.stat().st_size).encode("ascii"))
    return digest.hexdigest()


def train_tokenizer(
    stages: Sequence[str] = STAGES,
    model_config_path: str = "configs/model.yaml",
    *,
    force: bool = False,
) -> Path:
    cfg = load_yaml(model_config_path)
    tcfg = cfg["tokenizer"]
    vocab_size = int(tcfg["vocab_size"])
    specials = list(tcfg["special_tokens"])
    output = data_root() / "tokenizer"
    output.mkdir(parents=True, exist_ok=True)
    tokenizer_file = output / "tokenizer.json"
    meta_file = output / "tokenizer_meta.json"

    current_fingerprints = {stage: prepared_stage_fingerprint(stage) for stage in stages}
    if tokenizer_file.is_file() and meta_file.is_file() and not force:
        try:
            old_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if (
                int(old_meta.get("vocab_size", -1)) == vocab_size
                and list(old_meta.get("special_tokens", [])) == specials
                and old_meta.get("prepared_fingerprints") == current_fingerprints
            ):
                LOG.info("Existing shared tokenizer and corpus fingerprints are valid; reusing %s", tokenizer_file)
                return output
            LOG.info("Prepared corpus changed or tokenizer metadata is legacy; rebuilding the shared tokenizer")
        except (OSError, ValueError, json.JSONDecodeError):
            LOG.warning("Tokenizer metadata is missing or invalid; rebuilding the shared tokenizer")

    sample_lines = int(tcfg.get("sample_lines_per_stage", tcfg.get("sample_lines", 500000)))
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=int(tcfg.get("min_frequency", 2)),
        special_tokens=specials,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    LOG.info(
        "Training shared %d-token byte-level BPE from stages=%s (up to %s lines/stage)",
        vocab_size, ",".join(stages), sample_lines,
    )
    tokenizer.train_from_iterator(
        _iter_text(stages, sample_lines),
        trainer=trainer,
        length=sample_lines * len(stages),
    )
    actual_vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    if actual_vocab != vocab_size:
        raise RuntimeError(
            f"Tokenizer built {actual_vocab} tokens, but model config expects {vocab_size}. "
            "Increase tokenizer.sample_lines_per_stage or verify prepared data coverage."
        )
    tmp_tokenizer = tokenizer_file.with_suffix(".json.tmp")
    tokenizer.save(str(tmp_tokenizer))
    os.replace(tmp_tokenizer, tokenizer_file)
    meta = {
        "vocab_size": actual_vocab,
        "special_tokens": specials,
        "training_stages": list(stages),
        "sample_lines_per_stage": sample_lines,
        "prepared_fingerprints": current_fingerprints,
    }
    write_json(meta_file, meta)
    LOG.info("Shared tokenizer saved: %s (vocab=%d)", output, actual_vocab)
    return output


def load_tokenizer() -> Tokenizer:
    path = data_root() / "tokenizer" / "tokenizer.json"
    if not path.exists():
        raise FileNotFoundError("Tokenizer is missing. Run `python train.py` after downloading datasets.")
    return Tokenizer.from_file(str(path))


def _encode_sft_messages(messages: list[dict], tokenizer: Tokenizer, sequence_length: int) -> tuple[list[int], list[int]] | None:
    special = {
        name: tokenizer.token_to_id(name)
        for name in ("<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|pad|>")
    }
    missing = [name for name, token_id in special.items() if token_id is None]
    if missing:
        raise ValueError(f"Tokenizer is missing required chat tokens: {missing}")

    ids: list[int] = [int(special["<|bos|>"])]
    labels: list[int] = [-100]
    role_tokens = {
        "system": int(special["<|system|>"]),
        "user": int(special["<|user|>"]),
        "assistant": int(special["<|assistant|>"]),
    }
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).lower()
        if role not in role_tokens:
            continue
        content = msg.get("content", msg.get("text", ""))
        if not isinstance(content, str) or not content.strip():
            continue
        ids.append(role_tokens[role])
        labels.append(-100)
        content_ids = tokenizer.encode(content.strip(), add_special_tokens=False).ids
        ids.extend(content_ids)
        labels.extend(content_ids if role == "assistant" else [-100] * len(content_ids))
        ids.append(int(special["<|end|>"]))
        labels.append(int(special["<|end|>"]) if role == "assistant" else -100)
    ids.append(int(special["<|eos|>"]))
    labels.append(int(special["<|eos|>"]) if len(ids) > 1 else -100)

    if len(ids) > sequence_length + 1:
        ids = ids[-(sequence_length + 1):]
        labels = labels[-(sequence_length + 1):]
    if len(ids) < 3 or not any(value != -100 for value in labels):
        return None

    x = ids[:-1]
    y = labels[1:]
    pad_id = int(special["<|pad|>"])
    if len(x) < sequence_length:
        amount = sequence_length - len(x)
        x.extend([pad_id] * amount)
        y.extend([-100] * amount)
    return x, y


def tokenize_all_stages(
    stages: Sequence[str] = STAGES,
    model_config_path: str = "configs/model.yaml",
    *,
    force: bool = False,
) -> dict[str, int]:
    """Pre-tokenize all prepared corpora into low-overhead memory-mappable binary files."""
    cfg = load_yaml(model_config_path)
    sequence_length = min(
        int(cfg["training"].get("sequence_length", 512)),
        int(cfg["model"]["max_seq_len"]),
    )
    tokenizer = load_tokenizer()
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("Tokenizer is missing <|eos|>")
    tokenizer_hash = tokenizer_sha256()
    counts: dict[str, int] = {}
    base = data_root() / "tokenized"
    base.mkdir(parents=True, exist_ok=True)

    for stage in stages:
        output = base / stage
        meta_path = output / "metadata.json"
        data_fingerprint = prepared_stage_fingerprint(stage)
        if meta_path.is_file() and not force:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("tokenizer_sha256") == tokenizer_hash
                    and meta.get("prepared_fingerprint") == data_fingerprint
                    and int(meta.get("sequence_length", -1)) == sequence_length
                ):
                    n = int(meta.get("samples", 0))
                    if n > 0 and (output / "input_ids.bin").is_file() and (output / "labels.bin").is_file():
                        counts[stage] = n
                        LOG.info("Tokenized cache already valid: stage=%s samples=%d", stage, n)
                        continue
            except (OSError, ValueError, json.JSONDecodeError):
                pass

        files = jsonl_text_files(stage, "train")
        temporary = base / f".{stage}.building"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True, exist_ok=True)
        input_path = temporary / "input_ids.bin"
        label_path = temporary / "labels.bin"
        objective = "sft" if stage == "stage3" else "causal_lm"
        label_dtype = np.int32 if objective == "sft" else np.uint16
        samples = 0
        last_size_check = 0
        buffer: list[int] = []
        block_size = sequence_length + 1

        LOG.info("Tokenizing stage=%s objective=%s sequence_length=%d", stage, objective, sequence_length)
        with input_path.open("wb") as input_file, label_path.open("wb") as labels_file:
            for record in iter_jsonl_records(files):
                if objective == "sft":
                    messages = record.get("messages")
                    if not isinstance(messages, list):
                        continue
                    encoded = _encode_sft_messages(messages, tokenizer, sequence_length)
                    if encoded is None:
                        continue
                    x, y = encoded
                    np.asarray(x, dtype=np.uint16).tofile(input_file)
                    np.asarray(y, dtype=np.int32).tofile(labels_file)
                    samples += 1
                else:
                    text = record.get("text", "")
                    if not isinstance(text, str) or not text:
                        continue
                    token_ids = tokenizer.encode(text, add_special_tokens=False).ids
                    if not token_ids:
                        continue
                    buffer.extend(token_ids)
                    buffer.append(int(eos_id))
                    while len(buffer) >= block_size:
                        chunk = buffer[:block_size]
                        del buffer[:sequence_length]
                        np.asarray(chunk[:-1], dtype=np.uint16).tofile(input_file)
                        np.asarray(chunk[1:], dtype=np.uint16).tofile(labels_file)
                        samples += 1
                if samples and samples // 100_000 > last_size_check // 100_000:
                    enforce_data_limit()
                    last_size_check = samples
                    LOG.info("Tokenization progress: stage=%s samples=%d", stage, samples)

        if samples <= 0:
            shutil.rmtree(temporary, ignore_errors=True)
            raise RuntimeError(f"No training samples were tokenized for {stage}; inspect the prepared dataset files.")
        meta = {
            "stage": stage,
            "objective": objective,
            "samples": samples,
            "sequence_length": sequence_length,
            "input_dtype": "uint16",
            "label_dtype": "int32" if objective == "sft" else "uint16",
            "tokenizer_sha256": tokenizer_hash,
            "prepared_fingerprint": data_fingerprint,
        }
        write_json(temporary / "metadata.json", meta)
        if output.exists():
            shutil.rmtree(output)
        os.replace(temporary, output)
        enforce_data_limit()
        counts[stage] = samples
        LOG.info("Tokenized cache ready: stage=%s samples=%d folder=%s", stage, samples, output)

    return counts
