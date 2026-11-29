from __future__ import annotations
import argparse
import os
import json
import re
import time
from pathlib import Path
from typing import Any
from common import iter_jsonl
PROMPT_VERSION = 'point_grounding'
DEFAULT_MODEL_REVISION = os.environ['GROUNDING_MODEL_REVISION']
SYSTEM_PROMPT = 'You are a GUI agent. Based on the UI screenshot provided, please locate the exact position of the element that matches the instruction given by the user.\n\nRequirements for the output:\n- Return only the point (x, y) representing the center of the target element\n- Coordinates must be normalized to the range [0, 1]\n- Round each coordinate to three decimal places\n- Format the output as strictly (x, y) without any additional text\n'
POINT_PATTERN = re.compile('^\\s*\\(\\s*(-?(?:\\d+(?:\\.\\d*)?|\\.\\d+))\\s*,\\s*(-?(?:\\d+(?:\\.\\d*)?|\\.\\d+))\\s*\\)\\s*$')

def parse_point(text: str) -> list[float] | None:
    match = POINT_PATTERN.match(str(text or ''))
    if not match:
        return None
    point = [float(value) for value in match.groups()]
    return point if all((0.0 <= value <= 1.0 for value in point)) else None

def load_completed(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    completed: set[str] = set()
    for row, _, _ in iter_jsonl([path]):
        sample_id = str(row.get('sample_id') or '')
        if sample_id:
            completed.add(sample_id)
    return completed

def resolve_image(value: Any, image_root: Path | None) -> Path:
    path = Path(str(value or '')).expanduser()
    if not path.is_absolute() and image_root is not None:
        path = image_root / path
    return path.resolve()

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output-jsonl', type=Path)
    parser.add_argument('--image-root', type=Path)
    parser.add_argument('--query-field', default='grounding_query')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-pixels', type=int, default=786432)
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--model-revision', default=DEFAULT_MODEL_REVISION)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--print-system-prompt', action='store_true')
    return parser

def main() -> int:
    args = build_parser().parse_args()
    if args.print_system_prompt:
        print(SYSTEM_PROMPT)
        return 0
    required = {'--model': args.model, '--manifest': args.manifest, '--output-jsonl': args.output_jsonl}
    missing_args = [name for name, value in required.items() if value is None]
    if missing_args:
        raise SystemExit('missing required arguments: ' + ', '.join(missing_args))
    assert args.model is not None
    assert args.manifest is not None
    assert args.output_jsonl is not None
    if not args.model.exists():
        raise SystemExit(f'missing model: {args.model}')
    if not args.manifest.is_file():
        raise SystemExit(f'missing manifest: {args.manifest}')
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    config._attn_implementation = 'eager'
    config.llm_config._attn_implementation = 'eager'
    dtype = torch.bfloat16 if str(args.device).startswith('cuda') else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, config=config, trust_remote_code=True, dtype=dtype, device_map=args.device, attn_implementation='eager')
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    image_processor = getattr(transformers, os.environ['GROUNDING_IMAGE_PROCESSOR_CLASS']).from_pretrained(args.model, max_pixels=args.max_pixels)
    generation = {'max_new_tokens': args.max_new_tokens, 'do_sample': False}
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed_ids = load_completed(args.output_jsonl) if args.resume else set()
    mode = 'a' if args.resume and args.output_jsonl.is_file() else 'w'
    processed = 0
    errors = 0
    with args.output_jsonl.open(mode, encoding='utf-8') as output:
        for record, _, _ in iter_jsonl([args.manifest]):
            sample_id = str(record.get('sample_id') or '')
            if not sample_id:
                raise ValueError('manifest row missing sample_id')
            if sample_id in completed_ids:
                continue
            if args.limit is not None and processed >= args.limit:
                break
            query = str(record.get(args.query_field) or '').strip()
            image = resolve_image(record.get('image'), args.image_root)
            response = ''
            point = None
            error = None
            started = time.perf_counter()
            try:
                if not query:
                    raise ValueError(f'empty query field: {args.query_field}')
                if not image.is_file():
                    raise FileNotFoundError(image)
                messages = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_PROMPT}]}, {'role': 'user', 'content': [{'type': 'image', 'image': str(image)}, {'type': 'text', 'text': query}]}]
                with torch.inference_mode():
                    response = model.chat(messages, tokenizer, image_processor, generation)
                point = parse_point(str(response))
                if point is None:
                    error = 'invalid_point_output'
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
                if str(args.device).startswith('cuda'):
                    torch.cuda.empty_cache()
            if error:
                errors += 1
            result = {'sample_id': sample_id, 'query_field': args.query_field, 'query': query, 'raw_response': str(response), 'predicted_point_norm': point, 'latency_seconds': round(time.perf_counter() - started, 4), 'error': error, 'provenance': {'model': str(args.model.resolve()), 'model_revision': args.model_revision, 'prompt_version': PROMPT_VERSION, 'system_prompt': SYSTEM_PROMPT, 'max_pixels': args.max_pixels, 'coordinate_leakage': False}}
            output.write(json.dumps(result, ensure_ascii=False) + '\n')
            output.flush()
            completed_ids.add(sample_id)
            processed += 1
            print(json.dumps({'processed': processed, 'sample_id': sample_id, 'error': error}, ensure_ascii=False), flush=True)
    print(json.dumps({'processed': processed, 'errors': errors}, ensure_ascii=False))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
