#!/usr/bin/env python3
"""Generate raw local HuatuoGPT-Vision-34B outputs for MDTBench summarization.

This script reuses Hulu-Med-30A3_summarization.py for all dataset discovery,
prompts, resume logic, image-availability filtering, validation, and JSONL
output structure. Only the local model loader and generation call are replaced
for HuatuoGPT-Vision-34B.
"""

from __future__ import annotations

import gc
import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
CLASSIFICATION_DIR = PROJECT_ROOT / "downstream" / "Classification"
COMMON_SCRIPT = SCRIPT_DIR / "Hulu-Med-30A3_summarization.py"
HUATUO_CODE_DIR = CLASSIFICATION_DIR / "third_party" / "HuatuoGPT-Vision"

MODEL_NAME = "FreedomIntelligence/HuatuoGPT-Vision-34B"
DEFAULT_MODEL_PATH = Path(
    os.environ.get("HUATUO_MODEL_PATH", PROJECT_ROOT / "checkpoints" / "HuatuoGPT-Vision-34B")
).expanduser()
DEFAULT_OUTPUT = SCRIPT_DIR / "outputs/huatuogpt_vision_34b/mdt_summarization_raw_outputs.jsonl"
DEFAULT_ERRORS = SCRIPT_DIR / "outputs/huatuogpt_vision_34b/mdt_summarization_errors.jsonl"
DEVICE = os.environ.get("HUATUO_DEVICE", "cuda:0")


def load_common_module() -> Any:
    spec = importlib.util.spec_from_file_location("hulu_med_30a3_summarization_common", COMMON_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import common summarization script: {COMMON_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_local_model(model_path: Path) -> tuple[Any, Any]:
    model_path = model_path.expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"HuatuoGPT-Vision checkpoint not found: {model_path}")
    if not HUATUO_CODE_DIR.is_dir():
        raise FileNotFoundError(f"HuatuoGPT-Vision code not found: {HUATUO_CODE_DIR}")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    code_dir = str(HUATUO_CODE_DIR)
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)

    try:
        from cli import HuatuoChatbot
    except ImportError as exc:
        raise RuntimeError(
            "Could not import the official HuatuoGPT-Vision inference code. "
            "Use its compatible environment, including torch, transformers, "
            "accelerate, Pillow, sentencepiece, and flash-attn if the local "
            "Huatuo code is configured for FlashAttention2."
        ) from exc

    logging.info("Loading HuatuoGPT-Vision-34B from %s on %s", model_path, DEVICE)
    chatbot = HuatuoChatbot(str(model_path), device=DEVICE)

    # The official cli.py defaults to sampling with temperature=.2. Greedy
    # decoding is the stable Transformers equivalent of temperature=0.
    chatbot.gen_kwargs.update(
        {
            "do_sample": False,
            "max_new_tokens": 1200,
            "min_new_tokens": 1,
            "repetition_penalty": 1.2,
        }
    )
    chatbot.gen_kwargs.pop("temperature", None)
    chatbot.clear_history()
    return chatbot, None


def call_huatuo_once(
    processor: Any,
    model: Any,
    prompt: str,
    max_output_tokens: int,
) -> str:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("HuatuoGPT-Vision inference requires torch") from exc

    try:
        chatbot = processor
        _ = model
        chatbot.clear_history()
        chatbot.gen_kwargs["max_new_tokens"] = max_output_tokens
        answers = chatbot.inference(prompt, images=[])
        if isinstance(answers, list):
            return (answers[0] if answers else "").strip()
        return str(answers).strip()
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


common = load_common_module()

# Keep prompt, input payload, output rows, resume behavior, and image-availability
# filtering identical to the existing local summarization script.
common.MODEL_NAME = MODEL_NAME
common.DEFAULT_MODEL_PATH = DEFAULT_MODEL_PATH
common.DEFAULT_OUTPUT = DEFAULT_OUTPUT
common.DEFAULT_ERRORS = DEFAULT_ERRORS
common.load_local_model = load_local_model
common.call_hulu_med_once = call_huatuo_once

# The reused parser still has generic/local Hulu variable names. Force their
# defaults so this wrapper always uses Huatuo metadata and checkpoint unless the
# explicit CLI arguments override them.
os.environ["HULU_MED_MODEL_PATH"] = str(DEFAULT_MODEL_PATH)
os.environ["HULU_MED_MODEL_NAME"] = MODEL_NAME


if __name__ == "__main__":
    raise SystemExit(common.main())
