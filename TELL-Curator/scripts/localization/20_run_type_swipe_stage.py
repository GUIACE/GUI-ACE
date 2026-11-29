from __future__ import annotations
import os
from types import SimpleNamespace

def load_teacher_api_profile():
    url = os.environ.get('TEACHER_API_BASE_URL')
    if not url:
        raise ValueError('Set TEACHER_API_BASE_URL.')
    return SimpleNamespace(base_url=url)

def resolve_profile_api_key():
    key = os.environ.get('TEACHER_API_KEY')
    if not key:
        raise ValueError('Set TEACHER_API_KEY.')
    return key
import argparse
import base64
import json
import math
import mimetypes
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
SYSTEM_PROMPT = 'You are a strict mobile GUI interaction-region bbox annotator.\nUse the screenshots and supplied action evidence exactly as instructed. Return only the requested\nJSON object. Do not produce action semantics, explanations, Markdown, or text outside JSON.'
FINAL_STAGE1_PROMPT_VERSION = 'TELL-Curator-localize'
FINAL_STAGE2_PROMPT_VERSION = 'TELL-Curator-correct'
TYPE_ROLES = {'typed_text_core', 'focused_field_inner', 'complete_editable_region', 'wrong_field', 'unknown'}
SWIPE_ROLES = {'gesture_seed', 'content_patch', 'complete_scroll_container', 'wrong_container', 'unknown'}
CONTAINER_TYPES = {'vertical_scroll_view', 'horizontal_scroll_view', 'picker_or_carousel', 'slider_or_scrubber', 'map_or_canvas', 'other_scroll_surface', 'unknown'}
RECEIVER_SCOPES = {'full_content_viewport', 'local_scroll_view', 'local_horizontal_strip', 'picker_column', 'continuous_control', 'unknown'}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', type=Path, required=True)
    parser.add_argument('--output-jsonl', type=Path, required=True)
    parser.add_argument('--errors-jsonl', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    parser.add_argument('--stage', choices=('locate', 'review'), required=True)
    parser.add_argument('--anchor-jsonl', action='append', type=Path, default=[], help='Stage-1 outputs in priority order. Required for --stage review.')
    parser.add_argument('--action', action='append', choices=('type', 'scroll'), default=[])
    parser.add_argument('--model', default=os.environ['ANNOTATION_MODEL'])
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--retries', type=int, default=4)
    parser.add_argument('--max-tokens', type=int, default=180)
    return parser.parse_args()

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: row is not an object')
            rows.append(row)
    return rows

def append_jsonl(handle: Any, row: dict[str, Any], lock: threading.Lock) -> None:
    with lock:
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        handle.flush()

def row_id(row: dict[str, Any]) -> str:
    meta = row.get('metadata') if isinstance(row.get('metadata'), dict) else {}
    value = row.get('id') or row.get('sample_id') or meta.get('source_key')
    if not value:
        raise ValueError('input row requires stable id/sample_id/metadata.source_key')
    return str(value)

def canonical_action(row: dict[str, Any]) -> dict[str, Any]:
    meta = row.get('metadata') if isinstance(row.get('metadata'), dict) else {}
    value = row.get('action') if isinstance(row.get('action'), dict) else meta.get('converted_action')
    action = dict(value) if isinstance(value, dict) else {}
    kind = str(action.get('kind') or '').lower()
    if kind in {'swipe', 'scroll'}:
        action['kind'] = 'scroll'
    elif kind in {'type', 'input_text'}:
        action['kind'] = 'type'
    return action

def coordinate_1000(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError('coordinate must be numeric')
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1000:
        raise ValueError('coordinate must be finite and within 0-1000')
    return int(round(number))

def normalized_point(value: Any) -> list[int] | None:
    if isinstance(value, dict):
        value = [value.get('x'), value.get('y')]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        return [coordinate_1000(value[0]), coordinate_1000(value[1])]
    except (TypeError, ValueError, OverflowError):
        return None

def normalized_bbox(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        bbox = [coordinate_1000(item) for item in value]
    except (TypeError, ValueError, OverflowError):
        return None
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        return None
    return bbox

def contains(bbox: list[int], point: list[int]) -> bool:
    return bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3]

def compact_context(row: dict[str, Any]) -> dict[str, Any]:
    input_payload = row.get('input') if isinstance(row.get('input'), dict) else {}
    context = input_payload.get('context') if isinstance(input_payload.get('context'), dict) else {}
    return {'current_app': context.get('current_app') or input_payload.get('current_app'), 'previous_screen': context.get('previous_screen'), 'previous_action': context.get('previous_action')}

def type_text(action: dict[str, Any], row: dict[str, Any]) -> str:
    meta = row.get('metadata') if isinstance(row.get('metadata'), dict) else {}
    value = action.get('text')
    if value is None:
        value = meta.get('type_text')
    return str(value or '')

def action_image(row: dict[str, Any], action: dict[str, Any]) -> Path:
    meta = row.get('metadata') if isinstance(row.get('metadata'), dict) else {}
    if str(action.get('kind') or '') == 'type':
        if meta.get('original_image_after_type'):
            return Path(str(meta['original_image_after_type']))
        if str(meta.get('type_image_mode') or '') == 'post_type_image_as_primary':
            return Path(str(row.get('image') or ''))
        if row.get('image_after'):
            return Path(str(row['image_after']))
        raise ValueError('TYPE requires a post-input screenshot')
    return Path(str(row.get('image') or ''))

def image_data_url(path: Path, anchor: list[int] | None=None) -> str:
    if anchor is None:
        mime = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
        encoded = base64.b64encode(path.read_bytes()).decode('ascii')
        return f'data:{mime};base64,{encoded}'
    image = Image.open(path).convert('RGB')
    draw = ImageDraw.Draw(image, 'RGBA')
    x1, y1, x2, y2 = anchor
    box = (round(x1 * image.width / 1000), round(y1 * image.height / 1000), round(x2 * image.width / 1000), round(y2 * image.height / 1000))
    width = max(3, round(min(image.size) * 0.004))
    draw.rectangle(box, outline=(0, 105, 255, 255), width=width)
    output = BytesIO()
    image.save(output, format='PNG')
    encoded = base64.b64encode(output.getvalue()).decode('ascii')
    return 'data:image/png;base64,' + encoded

def direction(action: dict[str, Any]) -> str:
    start = action.get('start')
    end = action.get('end')
    if normalized_point(start) is None or normalized_point(end) is None:
        return 'unknown'
    if isinstance(start, dict):
        start = [start['x'], start['y']]
    if isinstance(end, dict):
        end = [end['x'], end['y']]
    dx, dy = (float(end[0]) - float(start[0]), float(end[1]) - float(start[1]))
    if dx == 0 and dy == 0:
        return 'unknown'
    if abs(dx) > 1.4 * abs(dy):
        return 'rightward' if dx > 0 else 'leftward'
    return 'downward' if dy > 0 else 'upward'

def final_type_prompt(row: dict[str, Any], action: dict[str, Any], stage: str, anchor: list[int] | None) -> str:
    evidence = {'actual_input_text': type_text(action, row), 'context': compact_context(row)}
    if stage == 'locate':
        task = 'Stage 1: propose the complete editable UI region that directly received this TYPE action.'
        image_rule = 'Image 1 is the unmarked post-TYPE screenshot. There is no candidate bbox.'
    else:
        task = 'Stage 2: independently audit and repair the untrusted Stage-1 candidate for this TYPE action.'
        image_rule = f'Image 1 is unmarked. Image 2 shows the untrusted blue Stage-1 candidate {anchor}. The candidate may be correct, too small, too large, on a sibling field, or otherwise wrong.'
    return f'{task}\n\n{image_rule}\nStructured evidence:\n{json.dumps(evidence, ensure_ascii=False, indent=2)}\n\nRules:\n- Use actual_input_text, visible entered text, caret/focus, field-local label, placeholder, and strict previous context to identify the receiving field. Visible field-local evidence has priority.\n- Return the complete editable background/border, not only the entered text, caret, placeholder, or an inner seed.\n- For a multiline editor, message/email/note body, or borderless text canvas, include the full visible editable canvas up to fixed toolbars, adjacent fields, panel edges, or viewport boundaries.\n- Exclude clear/search/send/cancel buttons with independent actions, the keyboard, suggestions, results, external labels, shared-row padding, and sibling controls.\n- Stage 2 must trust the unmarked screenshot over the blue candidate. It may keep, expand, shrink, or completely replace the candidate.\n- candidate_role must be complete_editable_region for a clear result.\n- Use status=ambiguous, candidate_role=unknown, bbox=null only when the receiving field cannot be identified.\n\nReturn exactly JSON:\n{{"status":"clear|ambiguous","candidate_role":"complete_editable_region|unknown","bbox":[x1,y1,x2,y2]|null}}'

def final_swipe_prompt(row: dict[str, Any], action: dict[str, Any], stage: str, anchor: list[int] | None) -> str:
    start = normalized_point(action.get('start'))
    end = normalized_point(action.get('end'))
    if stage == 'locate':
        task = 'Stage 1: propose the complete visible UI viewport or continuous control that directly receives this gesture.'
        image_rule = 'Image 1 is the unmarked action-before screenshot. There is no candidate bbox.'
    else:
        task = 'Stage 2: independently audit and repair the untrusted Stage-1 candidate for this gesture.'
        image_rule = f'Image 1 is unmarked. Image 2 shows the untrusted blue Stage-1 candidate {anchor}. The candidate may be correct, too local, too broad, on the wrong container, or otherwise wrong.'
    return f'{task}\n\n{image_rule}\nPhysical finger gesture in normalized 0-1000 coordinates:\nstart={start}, end={end}, direction={direction(action)}.\n\nWeak context for page identity only; ignore it when it conflicts with the screenshot:\n{json.dumps(compact_context(row), ensure_ascii=False, indent=2)}\n\nRules:\n- A clear bbox must contain the finger start. When start and end remain on one continuous content surface with no fixed boundary between them, it must contain both.\n- Never relocate the gesture to a direction-matching control elsewhere. Infer the receiver from the start, path, direction, visible structure, and clipping boundaries.\n- Return the innermost complete receiving viewport/control, not a small content patch, individual card, text line, image scene edge, or unnecessarily broad parent page.\n- receiver_scope meanings: full_content_viewport=main page/feed/list/launcher pager between fixed chrome; local_scroll_view=nested list/grid/calendar/panel; local_horizontal_strip=one carousel/share/icon/option/chart strip; picker_column=one wheel/value column; continuous_control=slider/scrubber/map/canvas.\n- A home-screen page swipe is full_content_viewport. A picker uses only its affected column. A carousel/share row uses only that strip. Exclude fixed bars, headers, navigation, dialog actions, and nonmoving siblings.\n- Stage 2 must trust the unmarked screenshot over the blue candidate. It may keep, expand, shrink, or completely replace the candidate.\n- candidate_role must be complete_scroll_container for a clear result.\n- Use an all-unknown ambiguous result with bbox=null only when no receiver is visually supportable.\n- confidence must be a finite number from 0 to 1 assessing the receiver identity and boundaries. low_confidence must be a JSON boolean, true when evidence is explicitly uncertain. A clear result may still have low confidence.\n\nReturn exactly JSON:\n{{"status":"clear|ambiguous","container_type":"vertical_scroll_view|horizontal_scroll_view|picker_or_carousel|slider_or_scrubber|map_or_canvas|other_scroll_surface|unknown","receiver_scope":"full_content_viewport|local_scroll_view|local_horizontal_strip|picker_column|continuous_control|unknown","candidate_role":"complete_scroll_container|unknown","bbox":[x1,y1,x2,y2]|null,"confidence":0.0,"low_confidence":false}}'

def strip_json_fence(text: str) -> str:
    text = str(text or '').strip()
    text = re.sub('^```(?:json)?\\s*', '', text, flags=re.I)
    text = re.sub('\\s*```$', '', text)
    return text.strip()

def prompt_policy(stage: str) -> str:
    return FINAL_STAGE1_PROMPT_VERSION if stage == 'locate' else FINAL_STAGE2_PROMPT_VERSION

def parse_and_validate(raw: str, action: dict[str, Any]) -> tuple[list[int] | None, dict[str, Any]]:
    parsed = json.loads(strip_json_fence(raw))
    if not isinstance(parsed, dict):
        raise ValueError('response is not a JSON object')
    status = str(parsed.get('status') or '')
    role = str(parsed.get('candidate_role') or '')
    kind = str(action.get('kind') or '')
    allowed_roles = TYPE_ROLES if kind == 'type' else SWIPE_ROLES
    if status not in {'clear', 'ambiguous'}:
        raise ValueError('status is missing or invalid')
    if role not in allowed_roles:
        raise ValueError('candidate_role is missing or invalid')
    metadata: dict[str, Any] = {'annotation_status': status, 'candidate_role': role}
    if kind == 'scroll':
        container_type = str(parsed.get('container_type') or '')
        if container_type not in CONTAINER_TYPES:
            raise ValueError('container_type is missing or invalid')
        receiver_scope = str(parsed.get('receiver_scope') or '')
        if receiver_scope not in RECEIVER_SCOPES:
            raise ValueError('receiver_scope is missing or invalid')
        metadata['container_type'] = container_type
        metadata['receiver_scope'] = receiver_scope
        confidence = parsed.get('confidence')
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1 or not math.isfinite(confidence):
            raise ValueError('confidence must be a finite number between 0 and 1')
        low_confidence = parsed.get('low_confidence')
        if not isinstance(low_confidence, bool):
            raise ValueError('low_confidence must be a JSON boolean')
        metadata['confidence'] = float(confidence)
        metadata['low_confidence'] = low_confidence
    if status == 'ambiguous':
        if parsed.get('bbox') is not None or role != 'unknown':
            raise ValueError('ambiguous output must use unknown role and bbox=null')
        if kind == 'scroll' and metadata.get('container_type') != 'unknown':
            raise ValueError('ambiguous swipe output must use container_type=unknown')
        if kind == 'scroll' and metadata.get('receiver_scope') != 'unknown':
            raise ValueError('ambiguous swipe output must use receiver_scope=unknown')
        return (None, metadata)
    bbox = normalized_bbox(parsed.get('bbox'))
    if bbox is None or role == 'unknown':
        raise ValueError('clear output requires valid bbox and non-unknown role')
    expected_role = 'complete_editable_region' if kind == 'type' else 'complete_scroll_container'
    if role != expected_role:
        raise ValueError(f'final {kind} stage requires candidate_role={expected_role}')
    if kind == 'scroll':
        start = normalized_point(action.get('start'))
        if start is None:
            raise ValueError('scroll action has no normalized start')
        if not contains(bbox, start):
            raise ValueError(f'swipe bbox {bbox} does not contain gesture start {start}')
        if metadata.get('receiver_scope') == 'picker_column' and metadata.get('container_type') != 'picker_or_carousel':
            raise ValueError('picker_column must use picker_or_carousel container_type')
    return (bbox, metadata)

def load_anchor_index(paths: list[Path]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in load_jsonl(path):
            if str(row.get('annotation_status') or row.get('status') or '') != 'clear':
                continue
            bbox = normalized_bbox(row.get('predicted_bbox_1000') or row.get('candidate_bbox_1000'))
            if bbox is None:
                continue
            index.setdefault(row_id(row), row)
    return index

def request_one(row: dict[str, Any], *, args: argparse.Namespace, profile: Any, api_key: str, anchor_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    identifier = row_id(row)
    action = canonical_action(row)
    kind = str(action.get('kind') or '')
    if kind not in {'type', 'scroll'}:
        raise ValueError(f"unsupported action kind for this runner: {kind or 'missing'}")
    if kind == 'type':
        context = compact_context(row)
        if action.get('text') is None or not str(action.get('text')):
            raise ValueError('missing_real_type_text')
    image_path = action_image(row, action)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    anchor_record = anchor_index.get(identifier) if args.stage == 'review' else None
    if args.stage == 'review' and anchor_record is None:
        raise ValueError('missing_clear_stage1_anchor')
    anchor = normalized_bbox(anchor_record.get('predicted_bbox_1000') or anchor_record.get('candidate_bbox_1000')) if anchor_record else None
    anchor_role = str(anchor_record.get('candidate_role') or '') if anchor_record else None
    prompt = final_type_prompt(row, action, args.stage, anchor) if kind == 'type' else final_swipe_prompt(row, action, args.stage, anchor)
    content: list[dict[str, Any]] = [{'type': 'text', 'text': prompt}]
    if args.stage == 'review':
        content.extend([{'type': 'text', 'text': 'Image 1: unmarked screenshot used to determine the true UI boundaries.'}, {'type': 'image_url', 'image_url': {'url': image_data_url(image_path)}}, {'type': 'text', 'text': 'Image 2: same screenshot with the blue localization seed.'}, {'type': 'image_url', 'image_url': {'url': image_data_url(image_path, anchor)}}])
    else:
        content.extend([{'type': 'text', 'text': 'Image 1: unmarked post-TYPE screenshot.' if kind == 'type' else 'Image 1: unmarked action-before screenshot.'}, {'type': 'image_url', 'image_url': {'url': image_data_url(image_path)}}])
    last_error = ''
    last_raw = ''
    last_usage: dict[str, Any] = {}
    for attempt in range(1, args.retries + 1):
        retry_content = list(content)
        if last_error:
            retry_content.append({'type': 'text', 'text': 'Previous output failed validation: ' + last_error + '. Re-evaluate the unmarked image and return only corrected JSON.'})
        body = {'model': args.model, 'messages': [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': retry_content}], 'temperature': 0, 'max_tokens': args.max_tokens, 'enable_thinking': False, 'response_format': {'type': 'json_object'}}
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.post(profile.base_url.rstrip('/') + '/chat/completions', headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}, json=body, timeout=args.timeout)
            response.raise_for_status()
            payload = response.json()
            message = payload['choices'][0]['message']
            raw = str(message.get('content') or message.get('reasoning_content') or '')
            last_raw = raw
            last_usage = payload.get('usage') or {}
            bbox, review_metadata = parse_and_validate(raw, action)
            return {'id': identifier, 'image': str(image_path), 'action_kind': kind, 'action': action, 'stage': args.stage, 'predicted_bbox_1000': bbox, 'anchor_bbox_1000': anchor, 'anchor_source_model': anchor_record.get('model') if anchor_record else None, 'anchor_source_role': anchor_role, 'raw_prediction': raw, 'attempt': attempt, 'usage': payload.get('usage') or {}, 'model': args.model, 'prompt_policy': 'type_editable_receiver' if kind == 'type' else 'swipe_gesture_receiver', 'prompt_version': prompt_policy(args.stage), 'bbox_policy': 'complete_editable_region' if kind == 'type' else 'innermost_complete_scroll_receiver', **review_metadata}
        except Exception as exc:
            last_error = f'{type(exc).__name__}: {exc}'
            if attempt < args.retries:
                time.sleep(min(10, attempt * 2))
    raise RuntimeError(last_error)

def main() -> None:
    args = parse_args()
    if args.model != os.environ['ANNOTATION_MODEL']:
        raise SystemExit('--final-pipeline requires the configured ANNOTATION_MODEL')
    if args.stage == 'review' and (not args.anchor_jsonl):
        raise SystemExit('--stage review requires at least one --anchor-jsonl')
    rows = load_jsonl(args.input_jsonl)
    selected_actions = set(args.action or ('type', 'scroll'))
    rows = [row for row in rows if str(canonical_action(row).get('kind') or '') in selected_actions]
    identifiers = [row_id(row) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('duplicate input id')
    anchor_index = load_anchor_index(args.anchor_jsonl)
    existing = {row_id(row): row for row in load_jsonl(args.output_jsonl)}
    pending = [row for row in rows if row_id(row) not in existing]
    profile = load_teacher_api_profile()
    api_key = resolve_profile_api_key()
    for path in (args.output_jsonl, args.errors_jsonl, args.report_json):
        path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failures: list[dict[str, Any]] = []
    print(json.dumps({'scheduled': len(pending), 'already_completed': len(existing), 'total': len(rows)}, ensure_ascii=False), flush=True)
    with args.output_jsonl.open('a', encoding='utf-8') as output, args.errors_jsonl.open('a', encoding='utf-8') as errors, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(request_one, row, args=args, profile=profile, api_key=api_key, anchor_index=anchor_index): row for row in pending}
        for future in as_completed(futures):
            row = futures[future]
            try:
                result = future.result()
                existing[row_id(row)] = result
                append_jsonl(output, result, lock)
                print(json.dumps({'id': row_id(row), 'status': result.get('annotation_status'), 'action': result.get('action_kind')}), flush=True)
            except Exception as exc:
                failure = {'id': row_id(row), 'error': f'{type(exc).__name__}: {exc}'}
                failures.append(failure)
                append_jsonl(errors, failure, lock)
                print(json.dumps(failure, ensure_ascii=False), flush=True)
    records = list(existing.values())
    statuses = Counter((str(row.get('annotation_status') or 'unknown') for row in records))
    actions = Counter((str(row.get('action_kind') or 'unknown') for row in records))
    prompt_policies = Counter((str(row.get('prompt_policy') or 'unknown') for row in records))
    report = {'status': 'pass' if len(records) == len(rows) and (not failures) else 'incomplete', 'stage': args.stage, 'model': args.model, 'pipeline': 'TELL-Curator', 'prompt_version': FINAL_STAGE1_PROMPT_VERSION if args.stage == 'locate' else FINAL_STAGE2_PROMPT_VERSION, 'input_rows': len(rows), 'completed': len(records), 'failed_this_run': len(failures), 'anchor_rows': len(anchor_index), 'statuses': dict(statuses), 'actions': dict(actions), 'prompt_policies': dict(prompt_policies), 'failures': failures}
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
