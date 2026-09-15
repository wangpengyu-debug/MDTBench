#!/usr/bin/env python3
"""Run MDTBench R4 role-specific generation with local HuatuoGPT-Vision-34B.

The task construction, prompts, conversation grouping, resume behavior, and
output files are reused from run_hulu_med_30a3_r4_role_specific.py and its
GPT-5.5 reference module. Only the local model backend is replaced.

Important invariants:
- one ``(case_id, specialist)`` pair is one multi-turn conversation;
- the first target turn receives the full initial prompt and case images;
- later target turns receive the unchanged incremental prompt;
- output rows and filenames are identical to the Hulu-Med implementation.

HuatuoGPT-Vision-34B uses its official custom LLaVA/Yi Transformers code. It is
not loaded through vLLM because the checkpoint architecture is not a standard
vLLM-supported Hugging Face multimodal architecture.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
COMMON_SCRIPT = SCRIPT_DIR / "run_hulu_med_30a3_r4_role_specific.py"

MODEL_NAME = "FreedomIntelligence/HuatuoGPT-Vision-34B"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "checkpoints" / "HuatuoGPT-Vision-34B"
DEFAULT_HUATUO_CODE_ROOT = (
    PROJECT_ROOT / "downstream" / "Classification" / "third_party" / "HuatuoGPT-Vision"
)
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "MDTBench_dataset"
DEFAULT_INDEX_JSONL = DEFAULT_DATASET_ROOT / "runs/2025/mdt_index.jsonl"
DEFAULT_IMAGE_ROOT = DEFAULT_DATASET_ROOT / "extracted_images"
DEFAULT_IMAGE_INDEX_JSONL = (
    DEFAULT_DATASET_ROOT / "runs/2025/pdf_image_extraction_index.jsonl"
)
DEFAULT_EVIDENCE_ROOT = (
    DEFAULT_DATASET_ROOT / "evidence_packet_outputs" / "evidence_packets"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs/huatuogpt_vision_34b_r4_top20"
DEFAULT_TOP_N_SPECIALISTS = 20


def load_common_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "hulu_med_r4_role_specific_common",
        COMMON_SCRIPT,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import common role-specific script: {COMMON_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


common = load_common_module()
ref = common.ref

# Reuse these helpers directly so image selection, message state, prompt
# selection, and recovery behavior stay identical to the Hulu-Med script.
selected_image_paths = common.selected_image_paths
user_message = common.user_message
assistant_message = common.assistant_message
prompt_for_task = common.prompt_for_task
append_to_conversation = common.append_to_conversation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run local HuatuoGPT-Vision-34B on MDTBench R4 role-specific "
            "generation with the Hulu-Med prompt and output format."
        )
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Only process one publication year, e.g. 2025.",
    )
    parser.add_argument("--index-jsonl", type=Path, default=DEFAULT_INDEX_JSONL)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument(
        "--image-index-jsonl",
        type=Path,
        default=DEFAULT_IMAGE_INDEX_JSONL,
    )
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(os.getenv("HUATUO_MODEL_PATH", DEFAULT_MODEL_PATH)),
    )
    parser.add_argument(
        "--code-root",
        type=Path,
        default=Path(os.getenv("HUATUO_CODE_ROOT", DEFAULT_HUATUO_CODE_ROOT)),
        help="Local checkout of the official HuatuoGPT-Vision inference code.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "transformers"],
        default=os.getenv("HUATUO_BACKEND", "transformers"),
        help="'auto' and 'transformers' both use the official Transformers backend.",
    )
    parser.add_argument(
        "--device",
        default=os.getenv("HUATUO_DEVICE", "cuda:0"),
    )
    parser.add_argument(
        "--dtype",
        default=os.getenv("HUATUO_DTYPE", "bfloat16"),
        choices=["bfloat16", "bf16"],
        help="The official HuatuoGPT-Vision-34B implementation uses bfloat16.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=1200)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep-sec", type=float, default=3.0)

    # Keep the reference/Hulu CLI surface for experiment control.
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high", "xhigh"],
        default="none",
        help="Accepted for CLI compatibility; ignored locally.",
    )
    parser.add_argument(
        "--send-images",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--max-images-per-case",
        type=int,
        default=0,
        help="0 means no explicit limit, matching the Hulu-Med script.",
    )
    parser.add_argument("--include-chair", action="store_true")
    parser.add_argument(
        "--only-specialist",
        action="append",
        default=None,
        help="Canonical specialist name to include. Can repeat.",
    )
    parser.add_argument(
        "--top-n-specialists",
        type=int,
        default=DEFAULT_TOP_N_SPECIALISTS,
        help=(
            "Keep only the top N canonical specialist roles from dataset "
            "transcripts. Use 0 to disable."
        ),
    )
    parser.add_argument("--limit-cases", type=int, default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.year is not None:
        year_root = args.dataset_root / "runs" / str(args.year)
        default_index_for_dataset = args.dataset_root / "runs/2025/mdt_index.jsonl"
        default_image_index_for_dataset = (
            args.dataset_root / "runs/2025/pdf_image_extraction_index.jsonl"
        )
        if (
            args.index_jsonl == DEFAULT_INDEX_JSONL
            or args.index_jsonl == default_index_for_dataset
        ):
            args.index_jsonl = year_root / "mdt_index.jsonl"
        if (
            args.image_index_jsonl == DEFAULT_IMAGE_INDEX_JSONL
            or args.image_index_jsonl == default_image_index_for_dataset
        ):
            args.image_index_jsonl = year_root / "pdf_image_extraction_index.jsonl"
        if args.output_dir == DEFAULT_OUTPUT_DIR:
            args.output_dir = (
                SCRIPT_DIR / f"outputs/huatuogpt_vision_34b_r4_top20_{args.year}"
            )

    return args


def message_text_and_image_count(message: dict[str, Any]) -> tuple[str, int]:
    """Extract unchanged text plus the number of image content blocks."""
    content = message.get("content", "")
    if isinstance(content, str):
        return content, 0
    if not isinstance(content, list):
        return str(content), 0

    text_parts: list[str] = []
    image_count = 0
    for part in content:
        if not isinstance(part, dict):
            text_parts.append(str(part))
            continue
        part_type = part.get("type")
        if part_type in {"text", "input_text"}:
            text_parts.append(str(part.get("text", "")))
        elif part_type in {"image", "input_image"}:
            image_count += 1
    return "\n".join(text_parts), image_count


def to_huatuo_conversation(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Convert the shared message state to Huatuo's official conversation form.

    Huatuo has no separate system-message channel. The exact system text is
    therefore placed immediately before the exact first user prompt. No task
    prompt text is rewritten.
    """
    system_parts = [
        str(message.get("content", ""))
        for message in messages
        if message.get("role") == "system"
    ]
    system_text = "\n\n".join(system_parts)
    conversation: list[dict[str, Any]] = []
    total_image_count = 0
    first_user = True

    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        if role == "user":
            text, image_count = message_text_and_image_count(message)
            if first_user:
                if system_text:
                    text = f"{system_text}\n\n{text}"
                first_user = False
            if image_count:
                # Huatuo's tokenizer replaces each <image> token with one
                # IMAGE_TOKEN_INDEX entry. Keep their order aligned with the
                # shared image_paths list.
                text = "\n".join(["<image>"] * image_count + [text])
            conversation.append({"from": "human", "value": text})
            total_image_count += image_count
        elif role == "assistant":
            conversation.append(
                {
                    "from": "gpt",
                    "value": str(message.get("content", "")),
                }
            )

    if not conversation or conversation[-1].get("from") != "human":
        raise ValueError("Huatuo generation requires a final user message")
    return conversation, total_image_count


class HuatuoTransformersBackend:
    backend_name = "transformers"

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model_path = args.model_path.expanduser().resolve()
        self.code_root = args.code_root.expanduser().resolve()
        if not self.model_path.is_dir():
            raise FileNotFoundError(
                f"Local HuatuoGPT-Vision checkpoint not found: {self.model_path}"
            )
        if not self.code_root.is_dir():
            raise FileNotFoundError(
                f"Official HuatuoGPT-Vision code not found: {self.code_root}"
            )

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

        code_root_text = str(self.code_root)
        if code_root_text not in sys.path:
            sys.path.insert(0, code_root_text)
        try:
            from cli import HuatuoChatbot
        except ImportError as exc:
            raise RuntimeError(
                "Could not import the official HuatuoGPT-Vision inference code. "
                "Use its compatible environment with torch, transformers, "
                "accelerate, Pillow, sentencepiece, and flash-attn."
            ) from exc

        print(
            f"Loading local HuatuoGPT-Vision-34B from "
            f"{self.model_path} on {args.device}"
        )
        self.chatbot = HuatuoChatbot(str(self.model_path), device=args.device)
        self.chatbot.clear_history()
        self._update_generation_kwargs()

    def _update_generation_kwargs(self) -> None:
        eos_token_id = self.chatbot.tokenizer.eos_token_id
        pad_token_id = self.chatbot.tokenizer.pad_token_id or eos_token_id
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self.args.max_output_tokens,
            "use_cache": True,
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
        }
        if self.args.temperature > 0:
            generation_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": self.args.temperature,
                }
            )
        else:
            # Greedy decoding is the Transformers equivalent of temperature=0.
            generation_kwargs["do_sample"] = False
        self.chatbot.gen_kwargs = generation_kwargs

    def clear_cache(self) -> None:
        self.chatbot.clear_history()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate(
        self,
        messages: list[dict[str, Any]],
        image_paths: list[str],
    ) -> str:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("HuatuoGPT-Vision inference requires torch") from exc

        conversation, placeholder_count = to_huatuo_conversation(messages)
        if placeholder_count != len(image_paths):
            raise ValueError(
                "Huatuo image/message mismatch: "
                f"{placeholder_count} placeholders for {len(image_paths)} images"
            )

        input_ids = None
        image_tensors = None
        output_ids = None
        try:
            input_ids = (
                self.chatbot.preprocess(conversation, return_tensors="pt")
                .unsqueeze(0)
                .to(self.chatbot.device)
            )
            if image_paths:
                image_tensors = torch.stack(
                    self.chatbot.get_image_tensors(image_paths)
                ).to(dtype=torch.bfloat16, device=self.chatbot.device)

            with torch.inference_mode():
                output_ids = self.chatbot.model.generate(
                    input_ids,
                    images=image_tensors,
                    **self.chatbot.gen_kwargs,
                )

            decoded = self.chatbot.tokenizer.batch_decode(
                output_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            output = decoded[0].strip() if decoded else ""
            if not output:
                raise ValueError("HuatuoGPT-Vision returned an empty response")
            return output
        finally:
            del input_ids, image_tensors, output_ids
            self.clear_cache()


def create_backend(args: argparse.Namespace) -> HuatuoTransformersBackend:
    # Both accepted values resolve to the official Transformers implementation.
    return HuatuoTransformersBackend(args)


def call_local_with_retries(
    backend_state: dict[str, HuatuoTransformersBackend],
    *,
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    image_paths: list[str],
) -> str:
    last_error: Exception | None = None
    for attempt in range(1, args.max_retries + 1):
        try:
            raw = backend_state["backend"].generate(messages, image_paths)
            if not ref.normalize_text(raw):
                raise ValueError("empty model output")
            return raw
        except Exception as exc:
            last_error = exc
            if attempt < args.max_retries:
                time.sleep(args.retry_sleep_sec * attempt)
    raise RuntimeError(
        "Local HuatuoGPT-Vision-34B call failed after "
        f"{args.max_retries} attempts: {last_error}"
    )


def local_response_id(backend_name: str, task: dict[str, Any]) -> str:
    return f"local-{backend_name}-{task['task_id']}"


def run_generation(args: argparse.Namespace, tasks: list[dict[str, Any]]) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_full_jsonl = (
        args.output_dir / "role_specific_r4_generations_full.jsonl"
    )
    rows_by_task_id = ref.load_existing(output_full_jsonl, args.overwrite)
    grouped = ref.group_tasks(tasks)
    pending = sum(
        1 for task in tasks if task["task_id"] not in rows_by_task_id
    )
    print(
        f"Total tasks: {len(tasks)} | "
        f"completed: {len(tasks) - pending} | pending: {pending}"
    )
    if args.dry_run:
        for task in tasks[:10]:
            print(
                task["task_id"],
                "|",
                task["target_specialist"],
                "|",
                task["target_turn_id"],
                "| images",
                task["image_count"],
            )
        return

    backend_state = {"backend": create_backend(args)}
    iterator = grouped.items()
    if ref.tqdm is not None:
        iterator = ref.tqdm(
            list(grouped.items()),
            desc="R4 local HuatuoGPT-Vision-34B conversations",
        )

    for _, conversation_tasks in iterator:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": ref.ROLE_SYSTEM_PROMPT}
        ]
        image_paths: list[str] = []
        prior_rows: list[dict[str, Any]] = []

        for task in conversation_tasks:
            existing = rows_by_task_id.get(task["task_id"])
            if existing is not None:
                prompt, prompt_images, _ = prompt_for_task(
                    task,
                    messages=messages,
                    prior_rows=prior_rows,
                )
                existing_output = ref.normalize_text(
                    existing.get("generated_contribution")
                    or existing.get("raw_output")
                )
                if existing_output:
                    append_to_conversation(
                        messages,
                        image_paths,
                        prompt=prompt,
                        images=prompt_images,
                        output_text=existing_output,
                        args=args,
                    )
                    prior_rows.append(existing)
                continue

            prompt, prompt_images, previous_for_call = prompt_for_task(
                task,
                messages=messages,
                prior_rows=prior_rows,
            )
            current_image_paths = selected_image_paths(
                prompt_images or [],
                args,
            )
            call_messages = messages + [
                user_message(prompt, current_image_paths)
            ]
            call_image_paths = image_paths + current_image_paths

            raw_output = ""
            response_id = ""
            try:
                raw_output = call_local_with_retries(
                    backend_state,
                    args=args,
                    messages=call_messages,
                    image_paths=call_image_paths,
                )
                generated = ref.normalize_generation(raw_output, task)
                response_id = local_response_id(
                    backend_state["backend"].backend_name,
                    task,
                )
                row = ref.result_row(
                    task,
                    args=args,
                    status="ok",
                    raw_output=raw_output,
                    response_id=response_id,
                    previous_response_id=previous_for_call,
                    generated=generated,
                )
                messages = call_messages + [assistant_message(raw_output)]
                image_paths = call_image_paths
                prior_rows.append(row)
            except Exception as exc:
                row = ref.result_row(
                    task,
                    args=args,
                    status="error",
                    raw_output=raw_output,
                    response_id=response_id,
                    previous_response_id=previous_for_call,
                    error=str(exc),
                )
            rows_by_task_id[task["task_id"]] = row
            ref.save_outputs(args.output_dir, tasks, rows_by_task_id)

    ref.save_outputs(args.output_dir, tasks, rows_by_task_id)


def filter_tasks_by_year(
    tasks: list[dict[str, Any]],
    year: int | None,
) -> list[dict[str, Any]]:
    if year is None:
        return tasks
    year_text = str(year)
    return [
        task
        for task in tasks
        if ref.normalize_text(task.get("publication_year")) == year_text
    ]


def main() -> int:
    args = parse_args()
    tasks = filter_tasks_by_year(ref.build_tasks(args), args.year)
    print("Year:", args.year if args.year is not None else "ALL")
    print("Index:", args.index_jsonl)
    print("Evidence root:", args.evidence_root)
    print("Image root:", args.image_root)
    print("Output dir:", args.output_dir)
    print("Model:", args.model)
    print("Model path:", args.model_path)
    print("Huatuo code root:", args.code_root)
    print("Backend:", args.backend)
    print("Temperature:", args.temperature)
    if tasks:
        print("Top specialists:", ", ".join(tasks[0].get("top_specialists", [])))
    print("Tasks:", len(tasks))
    run_generation(args, tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
