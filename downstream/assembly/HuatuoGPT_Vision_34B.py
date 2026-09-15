from __future__ import annotations

import csv
import gc
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

# This must be set before importing torch. CUDA logical devices 0, 1, and 2
# therefore correspond to physical GPUs 1, 2, and 3.
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1,2,3')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import torch
from PIL import Image

PROJECT_ROOT = Path('/srv2/pwan0442/mdt-genai')
CLASSIFICATION_DIR = PROJECT_ROOT / 'downstream' / 'Classification'
DATASET_ROOT = PROJECT_ROOT / 'MDTBench_dataset'
MODEL_PATH = PROJECT_ROOT / 'checkpoints' / 'HuatuoGPT-Vision-34B'
VENDOR_DIR = CLASSIFICATION_DIR / 'vendor' / 'HuatuoGPT-Vision'

MODEL_NAME = 'HuatuoGPT-Vision-34B'
TASK_NAME = 'mdt_assembly'

OUTPUT_DIR = CLASSIFICATION_DIR / 'outputs' / 'huatuogpt_vision_34b'
OUTPUT_JSONL = OUTPUT_DIR / 'mdt_assembly_raw_outputs.jsonl'
ERRORS_JSONL = OUTPUT_DIR / 'mdt_assembly_errors.jsonl'

# Set TARGET_YEAR to None to process all years.
TARGET_YEAR: Optional[int] = 2025
MAX_CASES: Optional[int] = None
# The official HuatuoGPT-Vision inference code uses at most six images. Raising
# this can exceed the model's 4096-token context because every image adds many
# visual tokens.
MAX_IMAGES_PER_CASE = 6
MAX_ATTEMPTS = 2
RETRY_BASE_SECONDS = 2.0
MAX_OUTPUT_TOKENS = 256
GPU_MAX_MEMORY = '46GiB'
OVERWRITE = False
DRY_RUN = False
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    force=True,
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print('Model:', MODEL_NAME)
print('Target year:', TARGET_YEAR if TARGET_YEAR is not None else 'all years')
print('Output:', OUTPUT_JSONL)
print('Dry run:', DRY_RUN)


SYSTEM_PROMPT = """You are a clinical multidisciplinary team triage assistant. Your task is to identify which specialist roles should attend an MDT discussion based only on the provided case summary and case-report images. Do not use unavailable information. Do not infer roles from the benchmark label. Only include clinically justified roles."""


@dataclass(frozen=True)
class ImageRecord:
    figure_id: str
    path: Path
    page: Optional[int]
    image_index_on_page: Optional[int]


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    case_summary: str
    images: list[ImageRecord]


def normalize_text(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, list):
        value = '\n'.join(str(item) for item in value if item is not None)
    elif not isinstance(value, str):
        value = str(value)
    value = value.replace('\u00ad', '')
    return re.sub(r'\s+', ' ', value).strip()


def safe_case_filename(value: Any) -> str:
    text = re.sub(r'[^A-Za-z0-9_.-]+', '_', normalize_text(value))
    return text.strip('_') or 'unknown'


def parse_optional_int(value: Any) -> Optional[int]:
    text = normalize_text(value)
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def resolve_project_path(
    path_value: Any,
    relative_value: Any,
    project_root: Path,
    dataset_root: Path,
) -> Optional[Path]:
    candidates: list[Path] = []
    path_text = normalize_text(path_value)
    relative_text = normalize_text(relative_value)

    if path_text and path_text.lower() != 'nan':
        candidates.append(Path(path_text).expanduser())
        marker = 'MDTBench_dataset/'
        if marker in path_text:
            candidates.append(dataset_root / path_text.split(marker, 1)[1])
    if relative_text and relative_text.lower() != 'nan':
        relative_path = Path(relative_text)
        candidates.extend([relative_path, project_root / relative_path])
        marker = 'MDTBench_dataset/'
        if marker in relative_text:
            candidates.append(dataset_root / relative_text.split(marker, 1)[1])

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0] if candidates else None


def read_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object in {path}')
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                logging.warning('Ignoring malformed JSONL line %s:%d: %s', path, line_number, exc)
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def upsert_jsonl(path: Path, row: dict[str, Any], key: str) -> None:
    rows = [existing for existing in read_jsonl(path) if existing.get(key) != row.get(key)]
    rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + '.tmp')
    with temporary_path.open('w', encoding='utf-8') as handle:
        for existing in rows:
            handle.write(json.dumps(existing, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary_path.replace(path)


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def image_sort_key(image: ImageRecord) -> tuple[int, int, str]:
    return (
        image.page if image.page is not None else sys.maxsize,
        image.image_index_on_page if image.image_index_on_page is not None else sys.maxsize,
        image.figure_id,
    )


def load_images_by_case(
    dataset_root: Path,
    publication_year: Optional[int] = None,
) -> dict[str, list[ImageRecord]]:
    images_by_case: dict[str, list[ImageRecord]] = {}
    project_root = dataset_root.parent
    if publication_year is None:
        index_paths = sorted((dataset_root / 'runs').glob('*/pdf_image_extraction_index.csv'))
    else:
        candidate = dataset_root / 'runs' / str(publication_year) / 'pdf_image_extraction_index.csv'
        index_paths = [candidate] if candidate.exists() else []

    for index_path in index_paths:
        with index_path.open('r', encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                case_id = normalize_text(row.get('doi'))
                if not case_id:
                    continue
                image_path = resolve_project_path(
                    row.get('image_path'),
                    row.get('image_path_relative'),
                    project_root,
                    dataset_root,
                )
                if image_path is None:
                    continue
                page = parse_optional_int(row.get('page'))
                image_index = parse_optional_int(row.get('image_index_on_page'))
                fallback_id = (
                    f'page{page}_image{image_index}'
                    if page is not None and image_index is not None
                    else f'image_{len(images_by_case.get(case_id, [])) + 1}'
                )
                figure_id = normalize_text(row.get('caption_label')) or fallback_id
                images_by_case.setdefault(case_id, []).append(ImageRecord(
                    figure_id=figure_id,
                    path=image_path,
                    page=page,
                    image_index_on_page=image_index,
                ))
    for images in images_by_case.values():
        images.sort(key=image_sort_key)
    return images_by_case


def resolve_transcript_path(row: dict[str, Any], dataset_root: Path) -> Path:
    resolved = resolve_project_path(
        row.get('transcript_path'),
        row.get('transcript_path_relative'),
        dataset_root.parent,
        dataset_root,
    )
    if resolved is not None and resolved.exists():
        return resolved
    return (
        dataset_root
        / 'transcripts'
        / normalize_text(row.get('publication_year'))
        / (normalize_text(row.get('journal')).lower() or 'unknown')
        / f"{safe_case_filename(row.get('doi'))}.mdt.json"
    )


def iter_cases(
    dataset_root: Path,
    publication_year: Optional[int] = None,
) -> Iterable[tuple[str, Optional[CaseRecord], Optional[Exception]]]:
    images_by_case = load_images_by_case(dataset_root, publication_year)
    if publication_year is None:
        index_paths = sorted((dataset_root / 'runs').glob('*/mdt_index.csv'))
    else:
        candidate = dataset_root / 'runs' / str(publication_year) / 'mdt_index.csv'
        index_paths = [candidate] if candidate.exists() else []
    if not index_paths:
        year_detail = f' for year {publication_year}' if publication_year is not None else ''
        raise FileNotFoundError(f"No mdt_index.csv found{year_detail} under {dataset_root / 'runs'}")

    seen_case_ids: set[str] = set()
    for index_path in index_paths:
        with index_path.open('r', encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                status = normalize_text(row.get('status')).lower()
                if status and status != 'ok':
                    continue
                case_id = normalize_text(row.get('doi'))
                if not case_id or case_id in seen_case_ids:
                    continue
                seen_case_ids.add(case_id)
                case_images = images_by_case.get(case_id, [])
                if not case_images:
                    yield case_id, CaseRecord(case_id=case_id, case_summary='', images=[]), None
                    continue
                try:
                    transcript_path = resolve_transcript_path(row, dataset_root)
                    if not transcript_path.exists():
                        raise FileNotFoundError(
                            f'Transcript not found for case {case_id}: {transcript_path}'
                        )
                    transcript = read_json(transcript_path)
                    case_summary = normalize_text(transcript.get('case_summary'))
                    if not case_summary:
                        raise ValueError(f'case_summary is empty for case {case_id}')
                    case = CaseRecord(
                        case_id=case_id,
                        case_summary=case_summary,
                        images=case_images,
                    )
                except Exception as exc:
                    yield case_id, None, exc
                    continue
                yield case_id, case, None


def build_case_prompt(case: CaseRecord) -> str:
    return f"""You are given a clinical case summary and all available case-report images.

Task:
Predict the specialist roles that should attend the MDT meeting for this case.

Input:

Case summary: {case.case_summary}

Images:
All available case-report images are attached below. Each image is preceded by its available figure ID.

Instructions:

Output only the predicted specialist roles.
Use concise role names, e.g. Radiology, Medical Oncology, Surgery, Pathology, Pulmonology, Neurology, Urology, Breast Surgery, Radiation Oncology.
Include a role only if it is clinically justified by the case evidence.
Do not include a specialist solely because an imaging modality is present unless that specialist is relevant for interpretation or management.
Do not include explanations unless the model naturally gives them; we will save the raw output exactly as returned.
Do not mention uncertainty policies or limitations unless needed.

Expected output format:
Return one valid JSON object only. Do not include markdown fences or text before or after the JSON.
The object must contain a predicted_specialists array, and every array item must be a specialist role string.

Required output format:
{{
  "predicted_specialists": [
    "Radiology",
    "Pulmonology",
    "Cardiology",
    "Nuclear Medicine"
  ]
}}"""


def build_local_input(
    case: CaseRecord,
    max_images_per_case: int,
) -> tuple[str, list[Path]]:
    selected_images = case.images if max_images_per_case == 0 else case.images[:max_images_per_case]
    if max_images_per_case and len(case.images) > max_images_per_case:
        logging.warning(
            'Case %s has %d images; sending the first %d',
            case.case_id,
            len(case.images),
            max_images_per_case,
        )

    image_paths: list[Path] = []
    image_metadata: list[str] = []
    for image_number, image in enumerate(selected_images, start=1):
        if not image.path.exists() or not image.path.is_file():
            logging.warning('Case %s image is missing: %s', case.case_id, image.path)
            continue
        try:
            with Image.open(image.path) as opened_image:
                opened_image.verify()
        except (OSError, ValueError) as exc:
            logging.warning('Case %s image could not be read: %s', case.case_id, exc)
            continue
        image_paths.append(image.path)
        image_metadata.append(
            f'Image {len(image_paths)} metadata: figure_id={image.figure_id}'
        )

    metadata_text = '\n'.join(image_metadata)
    query = (
        f'System:\n{SYSTEM_PROMPT}\n\n'
        f'User:\n{build_case_prompt(case)}\n\n'
        f'Image order and metadata:\n{metadata_text}'
    )
    return query, image_paths


class ModelOutputValidationError(RuntimeError):
    """Raised when the model response does not match the required JSON format."""


def validate_model_output(raw_output: str) -> None:
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ModelOutputValidationError(
            f'Model output is not valid JSON: {exc.msg} at line '
            f'{exc.lineno} column {exc.colno}'
        ) from exc
    if not isinstance(parsed, dict):
        raise ModelOutputValidationError('Model output must be a JSON object')
    if 'predicted_specialists' not in parsed:
        raise ModelOutputValidationError(
            'Model output is missing predicted_specialists'
        )
    predicted = parsed['predicted_specialists']
    if not isinstance(predicted, list):
        raise ModelOutputValidationError(
            'predicted_specialists must be a JSON array'
        )
    if not all(isinstance(role, str) and role.strip() for role in predicted):
        raise ModelOutputValidationError(
            'Every predicted_specialists item must be a non-empty string'
        )


def build_three_gpu_device_map(num_hidden_layers: int) -> dict[str, int]:
    if torch.cuda.device_count() < 3:
        raise RuntimeError(
            'HuatuoGPT-Vision-34B requires three visible CUDA devices. '
            f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}, '
            f'detected={torch.cuda.device_count()}'
        )

    device_map: dict[str, int] = {
        'model.embed_tokens': 0,
        'model.vision_tower': 0,
        'model.mm_projector': 0,
        'model.norm': 2,
        'lm_head': 2,
    }
    layers_per_device = (num_hidden_layers + 2) // 3
    for layer_index in range(num_hidden_layers):
        logical_device = min(layer_index // layers_per_device, 2)
        device_map[f'model.layers.{layer_index}'] = logical_device
    return device_map


class HuatuoGPTVisionRunner:
    def __init__(
        self,
        model_path: Path,
        vendor_dir: Path,
        gpu_max_memory: str,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f'Local model checkpoint not found: {model_path}')
        if not vendor_dir.exists():
            raise FileNotFoundError(
                f'HuatuoGPT-Vision source code not found: {vendor_dir}'
            )
        if str(vendor_dir) not in sys.path:
            sys.path.insert(0, str(vendor_dir))

        import transformers

        if transformers.__version__ != '4.37.2':
            raise RuntimeError(
                'HuatuoGPT-Vision-34B requires transformers==4.37.2. '
                'Run this script with: '
                '/home/pwan0442/anaconda3/envs/huatuogpt-vision/bin/python'
            )
        try:
            import flash_attn  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                'HuatuoGPT-Vision-34B requires a working FlashAttention 2 '
                'installation. Use the huatuogpt-vision conda environment.'
            ) from exc

        from transformers.cache_utils import DynamicCache
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.model.language_model.llava_llama import (
            LlavaConfig,
            LlavaLlamaForCausalLM,
        )

        self.image_token_index = IMAGE_TOKEN_INDEX
        self.dynamic_cache_class = DynamicCache
        config = LlavaConfig.from_pretrained(
            str(model_path),
            local_files_only=True,
        )
        vision_tower_path = Path(config.mm_vision_tower)
        if not vision_tower_path.is_absolute():
            config.mm_vision_tower = str((model_path / vision_tower_path).resolve())

        device_map = build_three_gpu_device_map(config.num_hidden_layers)
        logging.info(
            'Loading %s on CPU before dispatching to physical GPUs %s',
            MODEL_NAME,
            os.environ.get('CUDA_VISIBLE_DEVICES'),
        )
        # This custom model creates non-persistent RoPE buffers during __init__.
        # Meta-device loading leaves those buffers invalid, so load normally on
        # CPU first and dispatch only after the checkpoint is complete.
        model, loading_info = LlavaLlamaForCausalLM.from_pretrained(
            str(model_path),
            config=config,
            init_vision_encoder_from_ckpt=True,
            output_loading_info=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
            local_files_only=True,
            use_safetensors=True,
        )
        for module_name, logical_device in device_map.items():
            model.get_submodule(module_name).to(torch.device(f'cuda:{logical_device}'))
        model.hf_device_map = device_map
        gc.collect()
        torch.cuda.empty_cache()
        missing_keys = loading_info.get('missing_keys', [])
        unexpected_keys = loading_info.get('unexpected_keys', [])
        if missing_keys:
            logging.warning('Model loading reported %d missing keys', len(missing_keys))
        if unexpected_keys:
            logging.warning(
                'Model loading reported %d unexpected keys', len(unexpected_keys)
            )

        model.eval()
        model.config.tokenizer_padding_side = 'left'
        self.model = model
        self.tokenizer = model.get_tokenizer()
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.processor = model.get_vision_tower().image_processor
        self.input_device = model.get_input_embeddings().weight.device
        self.vision_device = model.get_vision_tower().device
        logging.info('Model device map: %s', getattr(model, 'hf_device_map', device_map))
        logging.info(
            'Input embeddings: %s; vision tower: %s; deterministic decoding enabled',
            self.input_device,
            self.vision_device,
        )

    def _tokenizer_image_token(self, prompt: str) -> torch.Tensor:
        chunks = [
            self.tokenizer(chunk, add_special_tokens=False).input_ids
            for chunk in prompt.split('<image>')
        ]

        def insert_separator(values: list[list[int]], separator: list[int]) -> list[Any]:
            return [
                item
                for pair in zip(values, [separator] * len(values))
                for item in pair
            ][:-1]

        input_ids: list[int] = []
        offset = 0
        if chunks and chunks[0] and chunks[0][0] == self.tokenizer.bos_token_id:
            offset = 1
            input_ids.append(chunks[0][0])
        for chunk in insert_separator(
            chunks,
            [self.image_token_index] * (offset + 1),
        ):
            input_ids.extend(chunk[offset:])
        return torch.tensor(input_ids, dtype=torch.long)

    @staticmethod
    def _expand_to_square(image: Image.Image, background: tuple[int, int, int]) -> Image.Image:
        width, height = image.size
        if width == height:
            return image
        size = max(width, height)
        result = Image.new(image.mode, (size, size), background)
        result.paste(image, ((size - width) // 2, (size - height) // 2))
        return result

    def _prepare_image_tensors(self, image_paths: list[Path]) -> torch.Tensor:
        tensors: list[torch.Tensor] = []
        background = tuple(int(channel * 255) for channel in self.processor.image_mean)
        for image_path in image_paths:
            with Image.open(image_path) as opened_image:
                image = opened_image.convert('RGB')
                image = self._expand_to_square(image, background)
                tensor = self.processor.preprocess(
                    image,
                    return_tensors='pt',
                )['pixel_values'][0]
            tensors.append(tensor)
        return torch.stack(tensors).to(
            device=self.vision_device,
            dtype=torch.bfloat16,
        )

    def _run_decoder_layers(
        self,
        hidden_states: torch.Tensor,
        cache: Any,
    ) -> tuple[torch.Tensor, Any]:
        for decoder_layer in self.model.model.layers:
            layer_device = next(decoder_layer.parameters()).device
            hidden_states = hidden_states.to(layer_device)
            layer_index = decoder_layer.self_attn.layer_idx
            past_length = cache.get_seq_length(layer_index)
            layer_position_ids = torch.arange(
                past_length,
                past_length + hidden_states.shape[1],
                dtype=torch.long,
                device=layer_device,
            ).unsqueeze(0)
            with torch.cuda.device(layer_device):
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_ids=layer_position_ids,
                    past_key_value=cache,
                    output_attentions=False,
                    use_cache=True,
                )
            hidden_states = layer_outputs[0]
            if not torch.isfinite(hidden_states).all():
                raise RuntimeError(
                    f'Model produced non-finite hidden states after decoder layer {layer_index}'
                )
            cache = layer_outputs[1]
        norm_device = next(self.model.model.norm.parameters()).device
        with torch.cuda.device(norm_device):
            hidden_states = self.model.model.norm(hidden_states.to(norm_device))
        return hidden_states, cache

    def _prepare_multimodal_embeddings(
        self,
        input_ids: torch.Tensor,
        image_tensors: torch.Tensor,
    ) -> torch.Tensor:
        prepared = self.model.prepare_inputs_labels_for_multimodal_new(
            input_ids,
            None,
            None,
            None,
            None,
            image_tensors,
        )
        inputs_embeds = prepared[4]
        if inputs_embeds is None:
            raise RuntimeError('Multimodal preparation returned no input embeddings')
        if not torch.isfinite(inputs_embeds).all():
            raise RuntimeError('Multimodal preparation produced non-finite embeddings')
        return inputs_embeds

    def generate(
        self,
        query: str,
        image_paths: list[Path],
        max_output_tokens: int,
    ) -> str:
        sanitized_query = query
        for blocked_token in ('<image>', '<s>', '</s>'):
            sanitized_query = sanitized_query.replace(blocked_token, '')
        prompt = ('<image>\n' * len(image_paths)) + sanitized_query.strip()
        prompt = f'<|user|>\n{prompt}\n<|assistant|>\n'
        input_ids = self._tokenizer_image_token(prompt).unsqueeze(0)
        input_ids = input_ids.to(self.input_device)
        image_tensors = self._prepare_image_tensors(image_paths)

        # Greedy decoding is the deterministic equivalent of temperature=0.
        generated_ids: list[int] = []
        with torch.inference_mode():
            hidden_states = self._prepare_multimodal_embeddings(
                input_ids,
                image_tensors,
            )
            cache = self.dynamic_cache_class()
            for _ in range(max_output_tokens):
                hidden_states, cache = self._run_decoder_layers(
                    hidden_states,
                    cache,
                )
                lm_head_device = self.model.lm_head.weight.device
                with torch.cuda.device(lm_head_device):
                    logits = self.model.lm_head(
                        hidden_states[:, -1:, :].to(lm_head_device)
                    )
                if not torch.isfinite(logits).all():
                    raise RuntimeError('Model produced non-finite logits')
                next_token_id = int(torch.argmax(logits[0, -1]).item())
                if next_token_id == self.tokenizer.eos_token_id:
                    break
                generated_ids.append(next_token_id)

                token = torch.tensor(
                    [[next_token_id]],
                    dtype=torch.long,
                    device=self.input_device,
                )
                hidden_states = self.model.model.embed_tokens(token)

        raw_output = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()
        if not raw_output:
            raise ModelOutputValidationError('Local model returned empty output')
        return raw_output


def call_huatuogpt_vision(
    runner: HuatuoGPTVisionRunner,
    query: str,
    image_paths: list[Path],
    max_attempts: int,
    retry_base_seconds: float,
    max_output_tokens: int,
) -> str:
    for attempt in range(1, max_attempts + 1):
        try:
            raw_output = runner.generate(query, image_paths, max_output_tokens)
            validate_model_output(raw_output)
            return raw_output
        except Exception as exc:
            if attempt >= max_attempts:
                raise
            torch.cuda.empty_cache()
            delay = retry_base_seconds * (2 ** (attempt - 1))
            logging.warning(
                'Local inference or output-validation error on attempt '
                '%d/%d: %s; retrying in %.1fs',
                attempt,
                max_attempts,
                exc,
                delay,
            )
            time.sleep(delay)
    raise RuntimeError('Local inference retry loop exited unexpectedly')


def error_record(case_id: str, exc: Exception) -> dict[str, Any]:
    return {
        'case_id': case_id,
        'error_type': type(exc).__name__,
        'error_message': str(exc),
        'timestamp': timestamp_utc(),
    }


def run_huatuogpt_evaluation(
    dataset_root: Path = DATASET_ROOT,
    output_path: Path = OUTPUT_JSONL,
    errors_path: Path = ERRORS_JSONL,
    publication_year: Optional[int] = TARGET_YEAR,
    max_cases: Optional[int] = MAX_CASES,
    max_images_per_case: int = MAX_IMAGES_PER_CASE,
    max_attempts: int = MAX_ATTEMPTS,
    retry_base_seconds: float = RETRY_BASE_SECONDS,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    overwrite: bool = OVERWRITE,
    dry_run: bool = DRY_RUN,
    model_path: Path = MODEL_PATH,
    vendor_dir: Path = VENDOR_DIR,
    gpu_max_memory: str = GPU_MAX_MEMORY,
) -> dict[str, int]:
    dataset_root = dataset_root.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    errors_path = errors_path.expanduser().resolve()
    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.touch(exist_ok=True)
        errors_path.touch(exist_ok=True)

    completed_case_ids = {
        normalize_text(row.get('case_id'))
        for row in read_jsonl(output_path)
        if normalize_text(row.get('case_id')) and normalize_text(row.get('raw_output'))
    }
    logging.info('Dataset root: %s', dataset_root)
    logging.info('Model: %s', MODEL_NAME)
    logging.info('Publication year filter: %s', publication_year or 'all years')
    logging.info('Output: %s', output_path)
    logging.info('Errors: %s', errors_path)
    logging.info('Resume state: %d completed cases; overwrite=%s', len(completed_case_ids), overwrite)

    runner = None
    if not dry_run:
        runner = HuatuoGPTVisionRunner(
            model_path=model_path.expanduser().resolve(),
            vendor_dir=vendor_dir.expanduser().resolve(),
            gpu_max_memory=gpu_max_memory,
        )

    processed = skipped_existing = skipped_no_images = successful = failed = 0
    try:
        for case_id, case, load_error in iter_cases(dataset_root, publication_year):
            if case_id in completed_case_ids and not overwrite:
                skipped_existing += 1
                continue
            if load_error is not None or case is None:
                if max_cases is not None and processed >= max_cases:
                    break
                processed += 1
                failed += 1
                error = load_error or RuntimeError('Unknown case-loading error')
                logging.error('Case %s could not be loaded: %s', case_id, error)
                if not dry_run:
                    append_jsonl(errors_path, error_record(case_id, error))
                continue
            if not case.images:
                skipped_no_images += 1
                logging.info('Skipping case %s: no corresponding images', case.case_id)
                continue
            if max_cases is not None and processed >= max_cases:
                break

            processed += 1
            logging.info('[%d] Case %s: %d indexed images', processed, case.case_id, len(case.images))
            try:
                query, image_paths = build_local_input(case, max_images_per_case)
                images_sent = len(image_paths)
                if images_sent == 0:
                    processed -= 1
                    skipped_no_images += 1
                    logging.info('Skipping case %s: no readable images', case.case_id)
                    continue
                if dry_run:
                    logging.info('DRY RUN case=%s images_sent=%d', case.case_id, images_sent)
                    successful += 1
                    continue
                if runner is None:
                    raise RuntimeError('Local model runner was not initialized')
                raw_output = call_huatuogpt_vision(
                    runner,
                    query,
                    image_paths,
                    max_attempts,
                    retry_base_seconds,
                    max_output_tokens,
                )
                result = {
                    'case_id': case.case_id,
                    'model': MODEL_NAME,
                    'task': TASK_NAME,
                    'timestamp': timestamp_utc(),
                    'raw_output': raw_output,
                }
                upsert_jsonl(output_path, result, key='case_id')
                completed_case_ids.add(case.case_id)
                successful += 1
                logging.info('Saved case %s (%d images sent)', case.case_id, images_sent)
            except Exception as exc:
                failed += 1
                logging.exception('Case %s failed', case.case_id)
                if not dry_run:
                    append_jsonl(errors_path, error_record(case.case_id, exc))
    except Exception as exc:
        failed += 1
        logging.exception('Dataset iteration failed')
        if not dry_run:
            append_jsonl(errors_path, error_record('__dataset__', exc))

    summary = {
        'processed': processed,
        'successful': successful,
        'failed': failed,
        'skipped_existing': skipped_existing,
        'skipped_no_images': skipped_no_images,
    }
    logging.info(
        'Finished: processed=%d successful=%d failed=%d skipped_existing=%d skipped_no_images=%d dry_run=%s',
        processed,
        successful,
        failed,
        skipped_existing,
        skipped_no_images,
        dry_run,
    )
    return summary


if __name__ == '__main__':
    run_summary = run_huatuogpt_evaluation()
    print(json.dumps(run_summary, ensure_ascii=False, indent=2))

