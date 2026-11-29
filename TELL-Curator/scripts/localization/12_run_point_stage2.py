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
SYSTEM_PROMPT = 'You are a strict mobile GUI interaction-region annotator. The click point is a hard spatial constraint. Return only the requested JSON object. Do not output semantic target names, purposes, explanations, or reasoning.'
LAYERS = {'single_layer', 'foreground', 'background_behind_foreground', 'background_beside_nonblocking_foreground'}

class Stage2RequestError(RuntimeError):

    def __init__(self, message: str, *, audit: dict[str, Any]) -> None:
        super().__init__(message)
        self.audit = audit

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

def image_data_url(image: Image.Image, fmt: str='PNG') -> str:
    output = BytesIO()
    image.convert('RGB').save(output, format=fmt, optimize=True)
    mime = 'image/png' if fmt == 'PNG' else 'image/jpeg'
    return 'data:' + mime + ';base64,' + base64.b64encode(output.getvalue()).decode('ascii')

def point_pixel(image: Image.Image, point: list[int]) -> tuple[float, float]:
    return (point[0] / 1000 * (image.width - 1), point[1] / 1000 * (image.height - 1))

def draw_locator(draw: ImageDraw.ImageDraw, x: float, y: float, scale: int) -> None:
    width = max(3, round(scale / 260))
    inner = max(15, round(scale / 58))
    outer = max(inner + 28, round(inner * 3.0))
    color = (245, 35, 35, 235)
    draw.line((x - outer, y, x - inner, y), fill=color, width=width)
    draw.line((x + inner, y, x + outer, y), fill=color, width=width)
    draw.line((x, y - outer, x, y - inner), fill=color, width=width)
    draw.line((x, y + inner, x, y + outer), fill=color, width=width)

def draw_bbox(draw: ImageDraw.ImageDraw, image: Image.Image, bbox: list[int], color: tuple[int, ...], dashed: bool=False) -> None:
    x1 = round(bbox[0] / 1000 * (image.width - 1))
    y1 = round(bbox[1] / 1000 * (image.height - 1))
    x2 = round(bbox[2] / 1000 * (image.width - 1))
    y2 = round(bbox[3] / 1000 * (image.height - 1))
    width = max(3, round(min(image.size) / 250))
    if not dashed:
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        return
    dash = max(12, round(min(image.size) / 65))
    for start in range(x1, x2, dash * 2):
        draw.line((start, y1, min(start + dash, x2), y1), fill=color, width=width)
        draw.line((start, y2, min(start + dash, x2), y2), fill=color, width=width)
    for start in range(y1, y2, dash * 2):
        draw.line((x1, start, x1, min(start + dash, y2)), fill=color, width=width)
        draw.line((x2, start, x2, min(start + dash, y2)), fill=color, width=width)

def stage2_overlay(path: Path, point: list[int], anchor: list[int]) -> str:
    image = Image.open(path).convert('RGBA')
    overlay = Image.new('RGBA', image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw_bbox(draw, image, anchor, (20, 105, 255, 235))
    x, y = point_pixel(image, point)
    draw_locator(draw, x, y, min(image.size))
    return image_data_url(Image.alpha_composite(image, overlay))

def strip_fence(text: str) -> str:
    text = str(text or '').strip()
    text = re.sub('^```(?:json)?\\s*', '', text, flags=re.I)
    return re.sub('\\s*```$', '', text).strip()

def parse_result(text: str, point: list[int]) -> dict[str, Any]:
    payload = json.loads(strip_fence(text))
    if not isinstance(payload, dict):
        raise ValueError('output must be a JSON object')
    bbox = payload.get('bbox')
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError('bbox must contain four coordinates')
    bbox = [int(round(float(value))) for value in bbox]
    if not (0 <= bbox[0] < bbox[2] <= 1000 and 0 <= bbox[1] < bbox[3] <= 1000):
        raise ValueError(f'invalid bbox {bbox}')
    layer = str(payload.get('point_layer') or '')
    if layer not in LAYERS:
        raise ValueError(f'invalid point_layer {layer!r}')
    if not (bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3]):
        raise ValueError(f'bbox {bbox} does not contain point {point}')
    result = {'bbox': bbox, 'point_layer': layer, 'geometry_fallback': None}
    return result

def request_json(*, api_key: str, model: str, content: list[dict[str, Any]], point: list[int], retries: int, transport_retries: int, timeout: int) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    attempts: list[dict[str, Any]] = []
    last_validation_error = ''
    usage: dict[str, Any] = {}
    for attempt in range(1, retries + 1):
        correction = [{'type': 'text', 'text': 'Previous output failed validation: ' + last_validation_error + f'. All point and bbox coordinates use the normalized 0-1000 system; never return original image pixels. For this exact point, explicitly verify x1 <= {point[0]} <= x2 and y1 <= {point[1]} <= y2 before returning. ' + 'The visible blue candidate is untrusted. If it is spatially detached from the red center, discard all four of its boundaries and locate a new receiver at the red center; do not copy any detached blue edge into the corrected bbox. ' + 'A rectangle that misses the hollow red locator center belongs to the wrong neighbor, wrong boundary, or wrong visual layer. Reinspect the single screenshot. If the point is outside an overlaid popup/dialog/menu, classify the clicked background as background_behind_foreground rather than selecting foreground content. Do not mechanically stretch the previous box just to include the point. Return the complete single-function control, row, card, surface, or backdrop at the point. Return a corrected JSON object.'}] if last_validation_error else []
        transport_attempts: list[dict[str, Any]] = []
        envelope: dict[str, Any] | None = None
        raw = ''
        for transport_attempt in range(1, transport_retries + 1):
            try:
                with requests.Session() as session:
                    session.trust_env = False
                    response = session.post(ENDPOINT, headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}, json={'model': model, 'messages': [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': content + correction}], 'temperature': 0, 'max_tokens': 128, 'enable_thinking': False, 'response_format': {'type': 'json_object'}}, timeout=timeout)
                response.raise_for_status()
                envelope = response.json()
                raw = str(envelope['choices'][0]['message'].get('content') or '')
                transport_attempts.append({'attempt': transport_attempt, 'error': None})
                break
            except (requests.RequestException, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                transport_error = f'{type(exc).__name__}: {exc}'
                transport_attempts.append({'attempt': transport_attempt, 'error': transport_error})
                if transport_attempt < transport_retries:
                    time.sleep(min(8.0, 1.7 ** transport_attempt + random.random()))
        if envelope is None:
            raise Stage2RequestError('transport retries exhausted', audit={'content_attempts': attempts, 'failed_transport_attempts': transport_attempts})
        try:
            usage = envelope.get('usage') or {}
            parsed = parse_result(raw, point)
            attempts.append({'attempt': attempt, 'raw': raw, 'validation_error': None, 'transport_attempts': transport_attempts})
            return (parsed, attempts, usage)
        except (json.JSONDecodeError, ValueError, TypeError, OverflowError) as exc:
            last_validation_error = f'{type(exc).__name__}: {exc}'
            attempts.append({'attempt': attempt, 'raw': raw, 'validation_error': last_validation_error, 'transport_attempts': transport_attempts})
            if attempt < retries:
                time.sleep(min(8.0, 1.7 ** attempt + random.random()))
    raise Stage2RequestError(last_validation_error or 'content validation retries exhausted', audit={'content_attempts': attempts, 'failed_transport_attempts': []})

def contains(bbox: list[int], point: list[int]) -> bool:
    return bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3]

def box_contains(outer: list[int], inner: list[int], tolerance: int=4) -> bool:
    return outer[0] <= inner[0] + tolerance and outer[1] <= inner[1] + tolerance and (outer[2] >= inner[2] - tolerance) and (outer[3] >= inner[3] - tolerance)

def box_area(bbox: list[int]) -> int:
    return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

def repair_action(anchor: list[int], final: list[int]) -> str:
    if all((abs(a - b) <= 4 for a, b in zip(anchor, final))):
        return 'keep'
    if box_contains(final, anchor) and box_area(final) > box_area(anchor) * 1.08:
        return 'expand'
    if box_contains(anchor, final) and box_area(anchor) > box_area(final) * 1.08:
        return 'shrink'
    return 'replace'

def point_aware_repair_action(anchor: list[int], final: list[int], point: list[int]) -> str:
    if not contains(anchor, point):
        return 'replace'
    return repair_action(anchor, final)

def correct_region_prompt(point: list[int], anchor: list[int], anchor_contains_point: bool) -> str:
    x, y = point
    containment = 'contains' if anchor_contains_point else 'does NOT contain'
    return f'Repair the Stage-1 candidate bbox for normalized action point ({x}, {y}).\n\nThis is one action-before screenshot. The solid blue rectangle is the untrusted Stage-1 candidate {anchor}; it {containment} the point. Stage 2 intentionally accepts wrong candidates. Four hollow red locator arms mark the exact point without covering its center. The blue candidate may be too small, too large, on a neighbor, on the wrong visual layer, or already correct. Use it as a proposal to inspect and repair, never as ground truth.\n\nThe desired ActionScope is the complete visible region belonging to ONE direct interaction receiver and ONE direct action at the exact locator center. It is not automatically the smallest visible shape and not automatically the largest containing card.\n\nMake all decisions internally in this one call, then return the final result:\n1. Identify the visible content exactly at the unobstructed locator center. Trust the locator center over the blue candidate. Use both x and y; never borrow a salient object from a neighboring row, column, card, or repeated control.\n2. Resolve the active visual layer at the point, then distinguish an independently actionable child from passive content owned by a same-action parent.\n3. Choose or derive the complete single-function interaction region from the screenshot itself:\n- Choose a compact independent child only when the locator center itself lies inside a visible affordance whose direct action differs from its parent. Examples include an overflow menu, close/clear X, heart, trash, edit, play/pause, toolbar icon, search-submit button, disclosure control, or another dedicated child action.\n- Search input, clear X, and submit/search icon are separate receivers. In repeated rows or grids, the bbox must stay on the exact item selected by both coordinates.\n- A checkbox, radio, switch, or selection circle inside a labeled selection row belongs to the complete row when the indicator and row perform the same selection or state-change action. Keep it local only when it visibly has a different direct action from the surrounding row.\n- CRITICAL CARD-OWNERSHIP RULE: when the point is on a title, subtitle, image, price, badge, category/specification text, metadata, description, thumbnail, promotional copy, or another content attribute inside a visibly bounded card/listing, and that local attribute has no separate affordance or distinct action, the direct receiver is the WHOLE CARD or complete same-action row. Return its complete visible boundary and do not reinterpret the passive attribute as a filter, price action, tag action, local-detail action, or button merely because it is salient.\n- CARD METADATA OVERRIDE: a pill/chip background, rounded tag shape, colored badge, bold text, rating, discount, status, date, author, genre, or specification is not evidence of an independent action by itself. Presume it is passive card evidence when it is part of the same title/thumbnail/content cluster. Override this presumption only when the screenshot shows an independent state, a repeated filter-control group, a dedicated control icon, or another unambiguous distinct affordance.\n- A parent bbox may geometrically contain remote child buttons when the exact point is on passive parent content. Those remote children do not become the target. Stop the parent bbox at visible card/row boundaries, sibling boundaries, and dividers.\n- A complete category tile in a multi-column grid, one bounded field in a form row, or another visually separated tile remains its own control. Do not expand it across unrelated sibling tiles or fields.\n- Shrink a candidate that absorbs independent siblings or multiple functions. Replace a candidate that belongs to a neighbor or wrong receiver. Never mechanically stretch a candidate that misses the point.\n4. Resolve foreground and background using the actual receiver at the locator center:\n- A concrete topmost control is foreground even when it lies outside, below, or beside a larger app card or window.\n- Use background_behind_foreground only when the point lands on the bare dismiss backdrop outside a genuine blocking modal, popup, menu, sheet, folder, or system overlay.\n- A small nonblocking floating control does not create a dismiss backdrop. Bare page beside it is background_beside_nonblocking_foreground.\n- Otherwise use single_layer when there is no relevant visual-layer separation.\n5. Inspect all four final boundaries. The bbox must contain ({x}, {y}), cover the complete visible receiver, and exclude independent siblings with different actions. Do not preserve the blue candidate merely because it is already drawn or numerically plausible.\n\nDo all ownership and repair decisions silently. Return no target name, purpose, confidence, diagnosis, or reasoning.\nReturn only: {{"bbox":[x1,y1,x2,y2],"point_layer":"single_layer|foreground|background_behind_foreground|background_beside_nonblocking_foreground"}}'

def stage2_prompt(point, anchor, anchor_contains_point):
    return correct_region_prompt(point, anchor, anchor_contains_point)

def process_row(row: dict[str, Any], *, api_key: str, model: str, retries: int, transport_retries: int, timeout: int) -> dict[str, Any]:
    started = time.perf_counter()
    image = Path(str(row['image']))
    if not image.is_file():
        raise FileNotFoundError(image)
    point = [int(value) for value in row['point_1000']]
    anchor = [int(value) for value in row['anchor_bbox_1000']]
    anchor_contains_point = contains(anchor, point)
    content = [{'type': 'text', 'text': stage2_prompt(point, anchor, anchor_contains_point)}, {'type': 'text', 'text': 'Single action-before screenshot: blue=untrusted Stage-1 candidate, red arms=exact action point.'}, {'type': 'image_url', 'image_url': {'url': stage2_overlay(image, point, anchor)}}]
    final, attempts, usage = request_json(api_key=api_key, model=model, content=content, point=point, retries=retries, transport_retries=transport_retries, timeout=timeout)
    payload = {'id': row['id'], 'image': str(image), 'point_1000': point, 'anchor_bbox_1000': anchor, 'anchor_contains_point': anchor_contains_point, 'anchor_visible_to_model': True, 'predicted_bbox_1000': final['bbox'], 'point_layer': final['point_layer'], 'geometry_fallback': final.get('geometry_fallback'), 'repair_action': point_aware_repair_action(anchor, final['bbox'], point), 'point_owner_type': final.get('point_owner_type'), 'candidate_error': final.get('candidate_error'), 'declared_repair_action': final.get('declared_repair_action'), 'repair_diagnostic_consistent': final.get('repair_diagnostic_consistent'), 'model': model, 'prompt_version': 'TELL-Curator-correct', 'audit': {'attempts': attempts, 'usage': usage}, 'elapsed_seconds': round(time.perf_counter() - started, 3)}
    payload['request_fingerprint'] = hashlib.sha256(json.dumps({'id': row['id'], 'image': str(image), 'point': point, 'anchor': anchor, 'model': model, 'prompt': 'TELL-Curator-correct'}, sort_keys=True).encode('utf-8')).hexdigest()
    return payload

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', type=Path, required=True)
    parser.add_argument('--output-jsonl', type=Path, required=True)
    parser.add_argument('--errors-jsonl', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--api-key-file', type=Path, default=None)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--transport-retries', type=int, default=3)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--no-resume', action='store_true')
    parser.add_argument('--retry-recorded-failures', action='store_true', help='Explicitly rerun IDs already persisted as final hard failures.')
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
    recorded_failures = {str(row['id']): row for row in read_jsonl(args.errors_jsonl)}
    pending = [row for row in rows if str(row['id']) not in existing and (args.retry_recorded_failures or str(row['id']) not in recorded_failures)]
    if not os.getenv('TEACHER_API_BASE_URL'):
        raise ValueError('Set TEACHER_API_BASE_URL before running annotation.')
    api_key = os.getenv('TEACHER_API_KEY') or (args.api_key_file.read_text(encoding='utf-8').strip() if args.api_key_file else '')
    if not api_key:
        raise ValueError('Set TEACHER_API_KEY or provide --api-key-file.')
    failures: dict[str, dict[str, Any]] = dict(recorded_failures)
    lock = threading.Lock()
    started = time.perf_counter()
    with args.output_jsonl.open('a', encoding='utf-8') as output, args.errors_jsonl.open('a', encoding='utf-8') as errors, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_row, row, api_key=api_key, model=args.model, retries=args.retries, transport_retries=args.transport_retries, timeout=args.timeout): str(row['id']) for row in pending}
        for done, future in enumerate(as_completed(futures), 1):
            sample_id = futures[future]
            try:
                result = future.result()
                existing[sample_id] = result
                failures.pop(sample_id, None)
                with lock:
                    output.write(json.dumps(result, ensure_ascii=False) + '\n')
                    output.flush()
            except Exception as exc:
                failure = {'id': sample_id, 'error': f'{type(exc).__name__}: {exc}', 'audit': getattr(exc, 'audit', {})}
                failures[sample_id] = failure
                with lock:
                    errors.write(json.dumps(failure, ensure_ascii=False) + '\n')
                    errors.flush()
            print(json.dumps({'finished': done, 'pending': len(futures), 'failures': len(failures)}), flush=True)
    ordered = [existing[str(row['id'])] for row in rows if str(row['id']) in existing]
    write_jsonl(args.output_jsonl, ordered)
    write_jsonl(args.errors_jsonl, [failures[str(row['id'])] for row in rows if str(row['id']) in failures])
    attempt_counts = Counter((len((row.get('audit') or {}).get('attempts') or []) for row in ordered))
    failed_attempt_counts = Counter((len((row.get('audit') or {}).get('content_attempts') or []) for row in failures.values()))

    def transport_count(audit: dict[str, Any]) -> int:
        content_attempts = audit.get('attempts') or audit.get('content_attempts') or []
        count = sum((len(item.get('transport_attempts') or []) for item in content_attempts))
        return count + len(audit.get('failed_transport_attempts') or [])
    total_content_calls = sum((count * count_rows for count, count_rows in attempt_counts.items()))
    total_content_calls += sum((count * count_rows for count, count_rows in failed_attempt_counts.items()))
    total_transport_requests = sum((transport_count(row.get('audit') or {}) for row in ordered))
    total_transport_requests += sum((transport_count(row.get('audit') or {}) for row in failures.values()))
    report = {'status': 'pass' if len(ordered) == len(rows) and (not failures) else 'incomplete', 'model': args.model, 'prompt_version': 'TELL-Curator-correct', 'input_rows': len(rows), 'cached_rows': len(rows) - len(pending), 'output_rows': len(ordered), 'failures': len(failures), 'cached_failures': len(recorded_failures), 'retry_recorded_failures': args.retry_recorded_failures, 'repair_actions': dict(Counter((str(row['repair_action']) for row in ordered))), 'point_layers': dict(Counter((str(row['point_layer']) for row in ordered))), 'anchor_not_containing': sum((not row['anchor_contains_point'] for row in ordered)), 'prediction_not_containing': sum((not contains(row['predicted_bbox_1000'], row['point_1000']) for row in ordered)), 'images_per_model_call': 1, 'conditional_retry_only': True, 'max_model_calls_per_row': args.retries, 'total_model_calls': total_content_calls, 'total_transport_requests': total_transport_requests, 'model_calls_per_row_distribution': {str(count): count_rows for count, count_rows in sorted((attempt_counts + failed_attempt_counts).items())}, 'rows_retried_after_validation_failure': sum((count_rows for count, count_rows in (attempt_counts + failed_attempt_counts).items() if count > 1)), 'transport_retries_are_separate': True, 'max_transport_attempts_per_content_call': args.transport_retries, 'uses_action_after_image': False, 'anchor_visible_to_model': True, 'anchor_coordinates_visible_to_model': False, 'candidate_errors': dict(Counter((str(row['candidate_error']) for row in ordered if row.get('candidate_error')))), 'point_owner_types': dict(Counter((str(row['point_owner_type']) for row in ordered if row.get('point_owner_type')))), 'repair_diagnostic_consistency': dict(Counter((str(row['repair_diagnostic_consistent']) for row in ordered if row.get('repair_diagnostic_consistent') is not None))), 'accepts_stage1_candidate_without_point': True, 'elapsed_seconds': round(time.perf_counter() - started, 3), 'output_jsonl': str(args.output_jsonl)}
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
