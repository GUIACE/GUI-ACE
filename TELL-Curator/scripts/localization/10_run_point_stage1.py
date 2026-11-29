from __future__ import annotations
import argparse
import base64
import hashlib
import json
import os
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Any
import requests
from PIL import Image, ImageDraw
ENDPOINT = os.getenv('TEACHER_API_BASE_URL', '').rstrip('/') + '/chat/completions'
DEFAULT_MODEL = os.environ['ANNOTATION_MODEL']
IMPLEMENTATION_PROMPT_ID = 'TELL-Curator-localize'
PROMPT_VERSION = 'TELL-Curator-point-localize'
RECEIVER_LEVELS = {'independent_child', 'same_action_parent', 'ordinary_control', 'foreground_control', 'blocking_backdrop', 'underlying_page'}
POINT_LAYERS = {'single_layer', 'foreground', 'background_behind_foreground', 'background_beside_nonblocking_foreground'}
SYSTEM_PROMPT = 'You are a strict mobile GUI action-receiver annotator. Identify the direct receiver at the exact marked point, not a nearby salient element. Return only the requested JSON object. Do not infer action purpose or future result.'

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

def contains(bbox: list[int], point: list[int]) -> bool:
    return bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3]

def marked_image(path: Path, point: list[int]) -> str:
    image = Image.open(path).convert('RGB')
    draw = ImageDraw.Draw(image, 'RGBA')
    x = point[0] / 1000 * (image.width - 1)
    y = point[1] / 1000 * (image.height - 1)
    width = max(3, round(min(image.size) / 260))
    inner = max(15, round(min(image.size) / 58))
    outer = max(inner + 28, round(inner * 3.0))
    red = (245, 35, 35, 240)
    draw.line((x - outer, y, x - inner, y), fill=red, width=width)
    draw.line((x + inner, y, x + outer, y), fill=red, width=width)
    draw.line((x, y - outer, x, y - inner), fill=red, width=width)
    draw.line((x, y + inner, x, y + outer), fill=red, width=width)
    scale = min(1.0, 1600 / max(image.size))
    if scale < 1:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    output = BytesIO()
    image.save(output, format='JPEG', quality=90, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')

def prompt(point: list[int]) -> str:
    x, y = point
    return f'Generate the Stage-1 ActionScope proposal for normalized action point ({x}, {y}) in the 0-1000 coordinate system.\n\nThe screenshot contains four hollow red locator arms around the exact point. Their center is unobstructed. There is no candidate bbox and no semantic answer. Determine the direct interaction receiver independently from visible evidence.\n\nDefinition:\nThe desired ActionScope is the complete visible region belonging to ONE direct interaction receiver and ONE direct action at the exact locator center. It is not automatically the smallest visible glyph and not automatically the largest containing card.\n\nUse this decision procedure:\n1. Exact hit and visual layer\n- Inspect the pixels at the unobstructed center and use both x and y. Never borrow a label, icon, row, or card from a neighbor or another repeated item.\n- Resolve depth first. A concrete topmost control is foreground. A point on the bare dismiss area outside a blocking modal, popup, menu, sheet, folder, or system overlay belongs to the blocking backdrop. Bare page beside a small nonblocking floating control belongs to the underlying page.\n\n2. Independent child versus same-action parent\n- Choose independent_child only when the center itself lies inside a compact visible affordance whose direct action differs from its parent. Examples include overflow, close/clear X, heart, trash, edit, play/pause, toolbar icons, submit/search buttons, disclosure controls, and other dedicated child actions.\n- Search input, clear X, and submit/search icon are separate receivers. Keep a dedicated edge action local even when attached to a larger row or card.\n- A checkbox, radio, switch, or selection circle belongs to the complete labeled row or tile when the indicator and surrounding control-free surface perform the same selection or state-change action. Keep it local only when it visibly has a distinct action.\n- Otherwise choose same_action_parent when the point-local content is passive and its nearest bounded row, card, tile, field, media surface, or list item owns the click.\n\n3. Card and metadata ownership\n- CRITICAL: a title, subtitle, image, price, description, thumbnail, promotional copy, badge, category, specification, rating, status, date, author, genre, or other metadata inside a visibly bounded card/listing is passive unless it has an unambiguous independent affordance or state. Return the complete same-action card or row.\n- A pill/chip background, rounded tag, colored badge, bold text, or visual salience alone does not prove a separate action. Do not invent filter, price, tag, local-detail, or button actions for passive attributes.\n- A parent bbox may geometrically contain remote child buttons when the point is on passive parent content. Those remote controls are not the receiver. Stop at visible parent, sibling, and divider boundaries.\n- A bounded category tile, one field in a form row, or one grid cell remains its own control; never absorb unrelated siblings.\n\n4. Boundary audit\n- The bbox must contain ({x}, {y}) and cover the complete visible receiver with plausible hit padding.\n- Exclude independent siblings and any region with a different direct action.\n- Recheck all four edges and the exact center. A numerically containing rectangle is invalid when it belongs to a neighbor, wrong layer, parent of an independent child, or child fragment of a same-action parent.\n\nvisual_signature must be a short concrete visible identity that distinguishes the receiver from its parent and neighbors. It must not state action purpose or future result.\n\nReturn only:\n{{"receiver_level":"independent_child|same_action_parent|ordinary_control|foreground_control|blocking_backdrop|underlying_page","visual_signature":"short visible identity","bbox":[x1,y1,x2,y2],"point_layer":"single_layer|foreground|background_behind_foreground|background_beside_nonblocking_foreground"}}'

def parse(text: str, point: list[int]) -> dict[str, Any]:
    cleaned = re.sub('^```(?:json)?\\s*|\\s*```$', '', str(text or '').strip(), flags=re.I)
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError('response is not a JSON object')
    level = str(payload.get('receiver_level') or '')
    if level not in RECEIVER_LEVELS:
        raise ValueError(f'invalid receiver_level {level!r}')
    layer = str(payload.get('point_layer') or '')
    if layer not in POINT_LAYERS:
        raise ValueError(f'invalid point_layer {layer!r}')
    signature = ' '.join(str(payload.get('visual_signature') or '').split())
    if not 3 <= len(signature) <= 220:
        raise ValueError('visual_signature must be concise and nonempty')
    bbox_value = payload.get('bbox')
    if not isinstance(bbox_value, list) or len(bbox_value) != 4:
        raise ValueError('bbox must contain four coordinates')
    bbox = [int(round(float(value))) for value in bbox_value]
    if not (0 <= bbox[0] < bbox[2] <= 1000 and 0 <= bbox[1] < bbox[3] <= 1000):
        raise ValueError(f'invalid bbox {bbox}')
    return {'receiver_level': level, 'visual_signature': signature, 'bbox': bbox, 'point_layer': layer, 'candidate_contains_point': contains(bbox, point)}

def request_one(row: dict[str, Any], *, model: str, api_key: str, timeout: int, retries: int) -> dict[str, Any]:
    point = [int(value) for value in row['point_1000']]
    image = Path(str(row['image']))
    if not image.is_file():
        raise FileNotFoundError(image)
    content = [{'type': 'text', 'text': prompt(point)}, {'type': 'text', 'text': 'Original action-before screenshot; red arms mark the exact point.'}, {'type': 'image_url', 'image_url': {'url': marked_image(image, point)}}]
    context = (row.get('input') or {}).get('context') or row.get('context')
    if context:
        content.insert(1, {'type': 'text', 'text': 'Available previous-step context (secondary evidence): ' + json.dumps(context, ensure_ascii=False)})
    last_error = ''
    attempts: list[dict[str, Any]] = []
    last_structured: dict[str, Any] | None = None
    last_structured_usage: dict[str, Any] = {}
    started = time.perf_counter()

    def finish(result: dict[str, Any], *, stage1_status: str, structure_valid: bool, usage: dict[str, Any]) -> dict[str, Any]:
        return {'id': row['id'], 'image': str(image), 'point_1000': point, **result, 'stage1_status': stage1_status, 'stage1_structure_valid': structure_valid, 'route_to_stage2': True, 'model': model, 'prompt_version': PROMPT_VERSION, 'implementation_prompt_id': IMPLEMENTATION_PROMPT_ID, 'audit': {'attempts': attempts, 'usage': usage, 'last_error': last_error or None}, 'elapsed_seconds': round(time.perf_counter() - started, 3), 'request_fingerprint': hashlib.sha256(json.dumps({'id': row['id'], 'image': str(image), 'point': point, 'model': model, 'prompt': PROMPT_VERSION}, sort_keys=True).encode('utf-8')).hexdigest()}
    for attempt in range(1, retries + 1):
        correction = []
        if last_error:
            correction = [{'type': 'text', 'text': 'Previous output failed validation: ' + last_error + f'. Reinspect the exact unobstructed center and return valid JSON whose bbox satisfies x1 <= {point[0]} <= x2 and y1 <= {point[1]} <= y2. Do not stretch a neighboring bbox merely to include the point.'}]
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.post(ENDPOINT, headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}, json={'model': model, 'messages': [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': content + correction}], 'temperature': 0, 'max_tokens': 280, 'enable_thinking': False, 'response_format': {'type': 'json_object'}}, timeout=timeout)
            response.raise_for_status()
            envelope = response.json()
            raw = str(envelope['choices'][0]['message'].get('content') or '')
            result = parse(raw, point)
            last_structured = result
            last_structured_usage = envelope.get('usage') or {}
            if result['candidate_contains_point']:
                attempts.append({'attempt': attempt, 'raw': raw, 'validation_error': None})
                return finish(result, stage1_status='accepted_point_containing_candidate', structure_valid=True, usage=last_structured_usage)
            last_error = f"bbox {result['bbox']} does not contain point {point}"
            attempts.append({'attempt': attempt, 'raw': raw, 'validation_error': last_error, 'route_policy': 'retry_then_keep_for_stage2'})
            if attempt < retries:
                time.sleep(min(10.0, 1.5 ** attempt + random.random()))
                continue
            return finish(result, stage1_status='soft_failed_point_containment_routed', structure_valid=True, usage=last_structured_usage)
        except Exception as exc:
            last_error = f'{type(exc).__name__}: {exc}'
            attempts.append({'attempt': attempt, 'validation_error': last_error})
            if attempt < retries:
                time.sleep(min(10.0, 1.5 ** attempt + random.random()))
    if last_structured is not None:
        return finish(last_structured, stage1_status='soft_failed_point_containment_routed', structure_valid=True, usage=last_structured_usage)
    raise RuntimeError(json.dumps({'error': last_error, 'attempts': attempts, 'stage1_status': 'hard_failed_structure_manual_review', 'route_to': 'manual_review', 'automatic_pipeline_stops': True}, ensure_ascii=False))

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', type=Path, required=True)
    parser.add_argument('--output-jsonl', type=Path, required=True)
    parser.add_argument('--errors-jsonl', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--retries', type=int, default=4)
    parser.add_argument('--no-resume', action='store_true')
    parser.add_argument('--api-key-file', type=Path, default=None)
    args = parser.parse_args()
    rows = read_jsonl(args.input_jsonl)
    if not rows:
        raise SystemExit('no rows selected')
    for path in (args.output_jsonl, args.errors_jsonl, args.report_json):
        path.parent.mkdir(parents=True, exist_ok=True)
    if args.no_resume:
        args.output_jsonl.write_text('', encoding='utf-8')
        args.errors_jsonl.write_text('', encoding='utf-8')
    existing = {str(row['id']): row for row in read_jsonl(args.output_jsonl)}
    pending = [row for row in rows if str(row['id']) not in existing]
    if not os.getenv('TEACHER_API_BASE_URL'):
        raise ValueError('Set TEACHER_API_BASE_URL before running annotation.')
    api_key = os.getenv('TEACHER_API_KEY') or (args.api_key_file.read_text(encoding='utf-8').strip() if args.api_key_file else '')
    if not api_key:
        raise ValueError('Set TEACHER_API_KEY or provide --api-key-file.')
    errors: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()
    started = time.perf_counter()
    with args.output_jsonl.open('a', encoding='utf-8') as output, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(request_one, row, model=args.model, api_key=api_key, timeout=args.timeout, retries=args.retries): str(row['id']) for row in pending}
        for done, future in enumerate(as_completed(futures), 1):
            identifier = futures[future]
            try:
                result = future.result()
                existing[identifier] = result
                with lock:
                    output.write(json.dumps(result, ensure_ascii=False) + '\n')
                    output.flush()
            except Exception as exc:
                errors[identifier] = {'id': identifier, 'error': f'{type(exc).__name__}: {exc}'}
            print(json.dumps({'finished': done, 'total': len(futures), 'errors': len(errors)}), flush=True)
    ordered = [existing[str(row['id'])] for row in rows if str(row['id']) in existing]
    write_jsonl(args.output_jsonl, ordered)
    write_jsonl(args.errors_jsonl, [errors[key] for key in sorted(errors)])
    report = {'status': 'pass' if len(ordered) == len(rows) else 'incomplete', 'input_rows': len(rows), 'output_rows': len(ordered), 'error_rows': len(errors), 'model': args.model, 'prompt_version': PROMPT_VERSION, 'receiver_levels': dict(Counter((row['receiver_level'] for row in ordered))), 'point_layers': dict(Counter((row['point_layer'] for row in ordered))), 'stage1_statuses': dict(Counter((row['stage1_status'] for row in ordered))), 'candidate_not_containing_point': sum((not bool(row['candidate_contains_point']) for row in ordered)), 'all_output_rows_route_to_stage2': all((bool(row['route_to_stage2']) for row in ordered)), 'stage2_eligible_rows': len(ordered), 'hard_structure_failures_routed_to_manual_review': len(errors), 'elapsed_seconds': round(time.perf_counter() - started, 3), 'output_jsonl': str(args.output_jsonl)}
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
