#!/usr/bin/env python3
"""Run MDTBench R4 role-specific contribution generation with local Hulu-Med-30A3.

This script preserves the GPT-5.5 reference task construction, prompts, and
output format from run_gpt55_r4_role_specific.py, but replaces the OpenAI
Responses API with local inference from:

  /raid1/pwan0442/mdt-genai/checkpoints/Hulu-Med-30A3

Design note:
- Each `(case_id, specialist)` is still one multi-turn conversation.
- The first target turn receives the full initial prompt and case images.
- Later target turns continue the same local message history and receive only
  incremental MDT context, matching the GPT-5.5 script's conversation design.
- vLLM is tried first in `--backend auto`; if it is unavailable or incompatible
  with this Qwen3-VL-MoE checkpoint, the script falls back to Transformers.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import inspect
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
REFERENCE_SCRIPT = SCRIPT_DIR / "run_gpt55_r4_role_specific.py"

MODEL_NAME = "ZJU-AI4H/Hulu-Med-30A3"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "checkpoints" / "Hulu-Med-30A3"
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "MDTBench_dataset"
DEFAULT_INDEX_JSONL = DEFAULT_DATASET_ROOT / "runs/2025/mdt_index.jsonl"
DEFAULT_IMAGE_ROOT = DEFAULT_DATASET_ROOT / "extracted_images"
DEFAULT_IMAGE_INDEX_JSONL = DEFAULT_DATASET_ROOT / "runs/2025/pdf_image_extraction_index.jsonl"
DEFAULT_EVIDENCE_ROOT = DEFAULT_DATASET_ROOT / "evidence_packet_outputs/evidence_packets"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs/hulu_med_30a3_r4_top20"
DEFAULT_TOP_N_SPECIALISTS = 20

# vLLM starts an engine subprocess. On this server CUDA may be touched before
# that subprocess is created, so using fork can crash with:
#   Cannot re-initialize CUDA in forked subprocess
# Force spawn before vLLM is imported. Users can still override the env var if
# they deliberately need a different vLLM worker method.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass


def load_reference_module() -> Any:
    spec = importlib.util.spec_from_file_location("gpt55_r4_role_specific_reference", REFERENCE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import reference script: {REFERENCE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # The reference script came from another server. Patch path defaults before
    # any task construction so all helper functions resolve files under /raid1.
    module.ROOT = PROJECT_ROOT
    module.DEFAULT_DATASET_ROOT = DEFAULT_DATASET_ROOT
    module.DEFAULT_INDEX_JSONL = DEFAULT_INDEX_JSONL
    module.DEFAULT_IMAGE_ROOT = DEFAULT_IMAGE_ROOT
    module.DEFAULT_IMAGE_INDEX_JSONL = DEFAULT_IMAGE_INDEX_JSONL
    module.DEFAULT_EVIDENCE_ROOT = DEFAULT_EVIDENCE_ROOT
    module.DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUT_DIR
    module.DEFAULT_MODEL = MODEL_NAME
    module.DEFAULT_TOP_N_SPECIALISTS = DEFAULT_TOP_N_SPECIALISTS
    return module


ref = load_reference_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local Hulu-Med-30A3 on MDTBench R4 role-specific generation."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--year", type=int, default=None, help="Only process one publication year, e.g. 2025.")
    parser.add_argument("--index-jsonl", type=Path, default=DEFAULT_INDEX_JSONL)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--image-index-jsonl", type=Path, default=DEFAULT_IMAGE_INDEX_JSONL)
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--model-path", type=Path, default=Path(os.getenv("HULU_MED_MODEL_PATH", DEFAULT_MODEL_PATH)))
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers"], default=os.getenv("HULU_MED_BACKEND", "auto"))
    parser.add_argument("--device", default=os.getenv("HULU_MED_DEVICE", "cuda:0"))
    parser.add_argument("--dtype", default=os.getenv("HULU_MED_DTYPE", "bfloat16"))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=1200)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep-sec", type=float, default=3.0)

    # vLLM-specific knobs. They are ignored by the Transformers backend.
    parser.add_argument("--tensor-parallel-size", type=int, default=int(os.getenv("TENSOR_PARALLEL_SIZE", "1")))
    parser.add_argument("--gpu-memory-utilization", type=float, default=float(os.getenv("GPU_MEMORY_UTILIZATION", "0.99")))
    parser.add_argument("--max-model-len", type=int, default=int(os.getenv("MAX_MODEL_LEN", "0")), help="0 lets vLLM choose from the model config.")
    parser.add_argument("--vllm-limit-mm-images", type=int, default=int(os.getenv("VLLM_LIMIT_MM_IMAGES", "64")))
    parser.add_argument("--seed", type=int, default=0)

    # Transformers-specific knobs.
    parser.add_argument("--device-map", default=os.getenv("HULU_MED_DEVICE_MAP", "auto"), help="'auto' or a device such as cuda:0.")

    # Keep the reference script CLI surface for experiment control.
    parser.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high", "xhigh"], default="none", help="Accepted for CLI compatibility; ignored locally.")
    parser.add_argument("--send-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-images-per-case", type=int, default=0, help="0 means no explicit limit.")
    parser.add_argument("--include-chair", action="store_true")
    parser.add_argument("--only-specialist", action="append", default=None, help="Canonical specialist name to include. Can repeat.")
    parser.add_argument("--top-n-specialists", type=int, default=DEFAULT_TOP_N_SPECIALISTS, help="Keep only the top N canonical specialist roles from dataset transcripts. Use 0 to disable.")
    parser.add_argument("--limit-cases", type=int, default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.year is not None:
        year_root = args.dataset_root / "runs" / str(args.year)
        default_index_for_dataset = args.dataset_root / "runs/2025/mdt_index.jsonl"
        default_image_index_for_dataset = args.dataset_root / "runs/2025/pdf_image_extraction_index.jsonl"
        if args.index_jsonl == DEFAULT_INDEX_JSONL or args.index_jsonl == default_index_for_dataset:
            args.index_jsonl = year_root / "mdt_index.jsonl"
        if args.image_index_jsonl == DEFAULT_IMAGE_INDEX_JSONL or args.image_index_jsonl == default_image_index_for_dataset:
            args.image_index_jsonl = year_root / "pdf_image_extraction_index.jsonl"
        if args.output_dir == DEFAULT_OUTPUT_DIR:
            args.output_dir = SCRIPT_DIR / f"outputs/hulu_med_30a3_r4_top20_{args.year}"

    return args


def selected_image_paths(task_images: list[dict[str, Any]], args: argparse.Namespace) -> list[str]:
    if not args.send_images:
        return []
    selected = task_images if args.max_images_per_case == 0 else task_images[: args.max_images_per_case]
    paths: list[str] = []
    for image in selected:
        path = Path(ref.normalize_text(image.get("image_path")))
        if path.exists() and path.is_file():
            paths.append(str(path))
    return paths


def user_message(prompt: str, image_paths: list[str]) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend({"type": "image"} for _ in image_paths)
    return {"role": "user", "content": content}


def assistant_message(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": ref.normalize_text(text)}


def has_assistant_turn(messages: list[dict[str, Any]]) -> bool:
    return any(message.get("role") == "assistant" for message in messages)


def open_pil_images(image_paths: list[str]) -> list[Any]:
    from PIL import Image

    images = []
    for path in image_paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


class HuluBackendBase:
    backend_name = "base"

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model_path = args.model_path.expanduser().resolve()
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"Local Hulu-Med checkpoint not found: {self.model_path}")

    def render_prompt(self, messages: list[dict[str, Any]]) -> str:
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def generate(self, messages: list[dict[str, Any]], image_paths: list[str]) -> str:
        raise NotImplementedError

    def clear_cache(self) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class HuluVLLMBackend(HuluBackendBase):
    backend_name = "vllm"

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        llm_kwargs: dict[str, Any] = {
            "model": str(self.model_path),
            "trust_remote_code": True,
            "dtype": args.dtype,
            "tensor_parallel_size": args.tensor_parallel_size,
            "gpu_memory_utilization": args.gpu_memory_utilization,
        }
        if args.max_model_len > 0:
            llm_kwargs["max_model_len"] = args.max_model_len
        if args.vllm_limit_mm_images > 0:
            llm_kwargs["limit_mm_per_prompt"] = {"image": args.vllm_limit_mm_images}

        # Older vLLM versions may not accept every kwarg. Strip unsupported
        # constructor parameters only when the signature is explicit. If the
        # signature is generic (*args/**kwargs), keep the full kwargs.
        try:
            signature = inspect.signature(LLM)
            accepted = set(signature.parameters)
            has_var_kwargs = any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in signature.parameters.values()
            )
            if "model" in accepted and not has_var_kwargs:
                llm_kwargs = {key: value for key, value in llm_kwargs.items() if key in accepted}
        except Exception:
            pass

        self.llm = LLM(**llm_kwargs)
        try:
            self.sampling_params = SamplingParams(
                temperature=args.temperature,
                max_tokens=args.max_output_tokens,
                seed=args.seed,
            )
        except TypeError:
            self.sampling_params = SamplingParams(
                temperature=args.temperature,
                max_tokens=args.max_output_tokens,
            )

    def generate(self, messages: list[dict[str, Any]], image_paths: list[str]) -> str:
        prompt = self.render_prompt(messages)
        pil_images = open_pil_images(image_paths)
        request: dict[str, Any] = {"prompt": prompt}
        if pil_images:
            request["multi_modal_data"] = {"image": pil_images if len(pil_images) > 1 else pil_images[0]}
        try:
            outputs = self.llm.generate([request], self.sampling_params, use_tqdm=False)
            if not outputs or not outputs[0].outputs:
                raise ValueError("empty vLLM output")
            return outputs[0].outputs[0].text.strip()
        finally:
            self.clear_cache()


class HuluTransformersBackend(HuluBackendBase):
    backend_name = "transformers"

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        import torch
        from transformers import AutoProcessor, Qwen3VLMoeForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        if args.device_map == "auto":
            device_map: str | dict[str, str] = "auto"
        else:
            device_map = {"": args.device_map or args.device}
        self.model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16 if args.dtype in {"bfloat16", "bf16"} else "auto",
            device_map=device_map,
            trust_remote_code=True,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        self.model.eval()

    def generate(self, messages: list[dict[str, Any]], image_paths: list[str]) -> str:
        prompt = self.render_prompt(messages)
        pil_images = open_pil_images(image_paths)
        inputs = None
        generated_ids = None
        try:
            processor_kwargs: dict[str, Any] = {
                "text": [prompt],
                "padding": True,
                "return_tensors": "pt",
            }
            if pil_images:
                processor_kwargs["images"] = pil_images
            inputs = self.processor(**processor_kwargs)
            input_device = next(self.model.parameters()).device
            inputs = inputs.to(input_device)

            generation_kwargs: dict[str, Any] = {
                "max_new_tokens": self.args.max_output_tokens,
                "use_cache": True,
            }
            if self.args.temperature and self.args.temperature > 0:
                generation_kwargs.update({"do_sample": True, "temperature": self.args.temperature})
            else:
                generation_kwargs["do_sample"] = False

            with self.torch.inference_mode():
                generated_ids = self.model.generate(**inputs, **generation_kwargs)

            prompt_length = inputs["input_ids"].shape[1]
            generated_only = generated_ids[:, prompt_length:]
            return self.processor.batch_decode(
                generated_only,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
        finally:
            del inputs, generated_ids
            self.clear_cache()


def create_backend(args: argparse.Namespace) -> HuluBackendBase:
    errors: list[str] = []
    if args.backend in {"auto", "vllm"}:
        try:
            print("Loading local backend: vLLM")
            return HuluVLLMBackend(args)
        except Exception as exc:
            errors.append(f"vLLM unavailable/incompatible: {type(exc).__name__}: {exc}")
            print(errors[-1])
            gc.collect()
    if args.backend in {"auto", "vllm", "transformers"}:
        try:
            print("Loading local backend: Transformers")
            return HuluTransformersBackend(args)
        except Exception as exc:
            errors.append(f"Transformers backend failed: {type(exc).__name__}: {exc}")
            raise RuntimeError("\n".join(errors)) from exc
    raise RuntimeError(f"Unsupported backend: {args.backend}")


def call_local_with_retries(
    backend_state: dict[str, HuluBackendBase],
    *,
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    image_paths: list[str],
) -> str:
    last_error: Exception | None = None
    vllm_fallback_attempted = False
    for attempt in range(1, args.max_retries + 1):
        try:
            raw = backend_state["backend"].generate(messages, image_paths)
            if not ref.normalize_text(raw):
                raise ValueError("empty model output")
            return raw
        except Exception as exc:
            last_error = exc
            backend = backend_state["backend"]
            if (
                args.backend == "auto"
                and backend.backend_name == "vllm"
                and not vllm_fallback_attempted
            ):
                vllm_fallback_attempted = True
                print(f"vLLM generation failed; falling back to Transformers: {type(exc).__name__}: {exc}")
                backend_state["backend"] = HuluTransformersBackend(args)
                continue
            if attempt < args.max_retries:
                time.sleep(args.retry_sleep_sec * attempt)
    raise RuntimeError(f"Local Hulu-Med call failed after {args.max_retries} attempts: {last_error}")


def prompt_for_task(
    task: dict[str, Any],
    *,
    messages: list[dict[str, Any]],
    prior_rows: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]] | None, str]:
    if task["segment_index"] == 1:
        return ref.build_initial_prompt(task), task["images"], ""
    if has_assistant_turn(messages):
        return ref.build_incremental_prompt(task), None, prior_rows[-1].get("response_id", "") if prior_rows else ""
    return ref.build_recovery_prompt(task, prior_rows, task["all_prior_non_target_turns"]), task["images"], ""


def append_to_conversation(
    messages: list[dict[str, Any]],
    image_paths: list[str],
    *,
    prompt: str,
    images: list[dict[str, Any]] | None,
    output_text: str,
    args: argparse.Namespace,
) -> None:
    current_image_paths = selected_image_paths(images or [], args)
    messages.append(user_message(prompt, current_image_paths))
    image_paths.extend(current_image_paths)
    messages.append(assistant_message(output_text))


def local_response_id(backend_name: str, task: dict[str, Any]) -> str:
    return f"local-{backend_name}-{task['task_id']}"


def run_generation(args: argparse.Namespace, tasks: list[dict[str, Any]]) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_full_jsonl = args.output_dir / "role_specific_r4_generations_full.jsonl"
    rows_by_task_id = ref.load_existing(output_full_jsonl, args.overwrite)
    grouped = ref.group_tasks(tasks)
    pending = sum(1 for task in tasks if task["task_id"] not in rows_by_task_id)
    print(f"Total tasks: {len(tasks)} | completed: {len(tasks) - pending} | pending: {pending}")
    if args.dry_run:
        for task in tasks[:10]:
            print(task["task_id"], "|", task["target_specialist"], "|", task["target_turn_id"], "| images", task["image_count"])
        return

    backend_state = {"backend": create_backend(args)}
    iterator = grouped.items()
    if ref.tqdm is not None:
        iterator = ref.tqdm(list(grouped.items()), desc="R4 local Hulu-Med conversations")

    for _, conv_tasks in iterator:
        messages: list[dict[str, Any]] = [{"role": "system", "content": ref.ROLE_SYSTEM_PROMPT}]
        image_paths: list[str] = []
        prior_rows: list[dict[str, Any]] = []

        for task in conv_tasks:
            existing = rows_by_task_id.get(task["task_id"])
            if existing is not None:
                prompt, prompt_images, _ = prompt_for_task(task, messages=messages, prior_rows=prior_rows)
                existing_output = ref.normalize_text(
                    existing.get("generated_contribution") or existing.get("raw_output")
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
            current_image_paths = selected_image_paths(prompt_images or [], args)
            call_messages = messages + [user_message(prompt, current_image_paths)]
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
                response_id = local_response_id(backend_state["backend"].backend_name, task)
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


def filter_tasks_by_year(tasks: list[dict[str, Any]], year: int | None) -> list[dict[str, Any]]:
    if year is None:
        return tasks
    year_text = str(year)
    return [task for task in tasks if ref.normalize_text(task.get("publication_year")) == year_text]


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
    print("Backend:", args.backend)
    if tasks:
        print("Top specialists:", ", ".join(tasks[0].get("top_specialists", [])))
    print("Tasks:", len(tasks))
    run_generation(args, tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
