#!/usr/bin/env python3
"""Generate raw local Lingshu-32B outputs for MDTBench summarization fields.

This script intentionally reuses Hulu-Med-30A3_summarization.py for all dataset
discovery, prompts, resume logic, image-availability filtering, validation, and
JSONL output structure. Only the local model loader and generation call are
replaced for Lingshu-32B.
"""

from __future__ import annotations

import gc
import importlib.util
import logging
import os
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
COMMON_SCRIPT = SCRIPT_DIR / "Hulu-Med-30A3_summarization.py"

MODEL_NAME = "lingshu-medical-mllm/Lingshu-32B"
DEFAULT_MODEL_PATH = Path(
    os.environ.get("LINGSHU_MODEL_PATH", PROJECT_ROOT / "checkpoints" / "Lingshu-32B")
).expanduser()
DEFAULT_OUTPUT = SCRIPT_DIR / "outputs/lingshu_32b/mdt_summarization_raw_outputs.jsonl"
DEFAULT_ERRORS = SCRIPT_DIR / "outputs/lingshu_32b/mdt_summarization_errors.jsonl"
DEVICE = os.environ.get("LINGSHU_DEVICE", "cuda:0")


def load_common_module() -> Any:
    spec = importlib.util.spec_from_file_location("hulu_med_30a3_summarization_common", COMMON_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import common summarization script: {COMMON_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_local_model(model_path: Path) -> tuple[Any, Any]:
    try:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError(
            "Lingshu-32B requires torch, transformers>=4.51.3, Pillow, "
            "accelerate, and sentencepiece."
        ) from exc

    model_path = model_path.expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local model directory not found: {model_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run Lingshu-32B on this server")

    logging.info("Loading processor from %s", model_path)
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    logging.info("Loading Lingshu-32B on %s (this may take several minutes)", DEVICE)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": DEVICE},
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return processor, model


def call_lingshu_once(
    processor: Any,
    model: Any,
    prompt: str,
    max_output_tokens: int,
) -> str:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Lingshu-32B inference requires torch") from exc

    messages = [
        {"role": "system", "content": common.SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]
    inputs = None
    generated_ids = None
    try:
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = processor(
            text=[text],
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(DEVICE)

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_output_tokens,
                do_sample=False,
                use_cache=True,
            )

        # Greedy decoding is Transformers' deterministic equivalent of
        # temperature=0. A literal temperature=0 is invalid when do_sample=False.
        prompt_length = inputs["input_ids"].shape[1]
        generated_only = generated_ids[:, prompt_length:]
        return processor.batch_decode(
            generated_only,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
    finally:
        del inputs, generated_ids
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
common.call_hulu_med_once = call_lingshu_once

# The reused parser still knows the old environment variable names. Force their
# defaults here so an unrelated Hulu-Med environment variable cannot accidentally
# send this script to the wrong checkpoint or metadata name.
os.environ["HULU_MED_MODEL_PATH"] = str(DEFAULT_MODEL_PATH)
os.environ["HULU_MED_MODEL_NAME"] = MODEL_NAME


if __name__ == "__main__":
    raise SystemExit(common.main())
