from __future__ import annotations
import argparse
import base64
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Any, Callable
import requests
from PIL import Image, ImageDraw
from PIL import Image
VALID_DECISIONS = {'accept', 'review'}
VALID_CONFIDENCE = {'high', 'medium', 'low'}
VALID_RISKS = {'none', 'independent_child_vs_parent', 'passive_metadata_vs_card', 'state_control_vs_row', 'compound_control_conflict', 'foreground_background_conflict', 'blocking_vs_nonblocking_overlay', 'repeated_item_neighbor', 'edge_control_vs_row', 'media_surface_vs_overlay_control', 'mixed_function_region', 'target_region_scope_mismatch', 'purpose_target_mismatch', 'insufficient_visual_evidence'}

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def point_of(action: dict[str, Any]) -> tuple[float, float] | None:
    if 'x' in action and 'y' in action:
        return (float(action['x']), float(action['y']))
    start = action.get('start')
    if isinstance(start, dict) and 'x' in start and ('y' in start):
        return (float(start['x']), float(start['y']))
    return None

def draw_hollow_point(draw: ImageDraw.ImageDraw, x: float, y: float, scale: float) -> None:
    width = max(3, round(4 * scale))
    inner = max(10, round(13 * scale))
    outer = max(inner + 12, round(32 * scale))
    red = (245, 32, 32, 245)
    draw.line((x - outer, y, x - inner, y), fill=red, width=width)
    draw.line((x + inner, y, x + outer, y), fill=red, width=width)
    draw.line((x, y - outer, x, y - inner), fill=red, width=width)
    draw.line((x, y + inner, x, y + outer), fill=red, width=width)

def action_image(image: Image.Image, action: dict[str, Any]) -> Image.Image:
    result = image.convert('RGB')
    draw = ImageDraw.Draw(result, 'RGBA')
    point = point_of(action)
    scale = max(0.8, min(result.size) / 800)
    if point:
        px = point[0] / 1000 * (result.width - 1)
        py = point[1] / 1000 * (result.height - 1)
        draw_hollow_point(draw, px, py, scale)
        end = action.get('end')
        if isinstance(end, dict) and 'x' in end and ('y' in end):
            ex = float(end['x']) / 1000 * (result.width - 1)
            ey = float(end['y']) / 1000 * (result.height - 1)
            draw.line((px, py, ex, ey), fill=(245, 32, 32, 230), width=max(4, round(5 * scale)))
            angle = math.atan2(ey - py, ex - px)
            arrow = max(16, round(22 * scale))
            for offset in (2.55, -2.55):
                draw.line((ex, ey, ex + arrow * math.cos(angle + offset), ey + arrow * math.sin(angle + offset)), fill=(245, 32, 32, 230), width=max(4, round(5 * scale)))
    return result

def bbox_image(image: Image.Image, bbox: list[float]) -> Image.Image:
    result = image.convert('RGB')
    draw = ImageDraw.Draw(result, 'RGBA')
    box = (bbox[0] / 1000 * result.width, bbox[1] / 1000 * result.height, bbox[2] / 1000 * result.width, bbox[3] / 1000 * result.height)
    draw.rectangle(box, outline=(25, 105, 235, 245), width=max(4, round(min(result.size) / 180)))
    return result

def crop_image(image: Image.Image, bbox: list[float]) -> Image.Image:
    source_image = image.convert('RGB')
    x1 = bbox[0] / 1000 * source_image.width
    y1 = bbox[1] / 1000 * source_image.height
    x2 = bbox[2] / 1000 * source_image.width
    y2 = bbox[3] / 1000 * source_image.height
    margin_x = max((x2 - x1) * 0.1, source_image.width * 0.025)
    margin_y = max((y2 - y1) * 0.25, source_image.height * 0.025)
    left = max(0, math.floor(x1 - margin_x))
    top = max(0, math.floor(y1 - margin_y))
    right = min(source_image.width, math.ceil(x2 + margin_x))
    bottom = min(source_image.height, math.ceil(y2 + margin_y))
    crop = source_image.crop((left, top, right, bottom))
    draw = ImageDraw.Draw(crop, 'RGBA')
    draw.rectangle((x1 - left, y1 - top, x2 - left, y2 - top), outline=(25, 105, 235, 245), width=max(3, round(min(crop.size) / 150)))
    return crop

def image_url(image: Image.Image, max_side: int=1400) -> str:
    output = image
    scale = min(1.0, max_side / max(output.size))
    if scale < 1:
        output = output.resize((max(1, round(output.width * scale)), max(1, round(output.height * scale))), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    output.save(buffer, format='JPEG', quality=90, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')

def parse_response(text: str) -> dict[str, Any]:
    cleaned = re.sub('^```(?:json)?\\s*|\\s*```$', '', str(text or '').strip(), flags=re.I)
    payload = json.loads(cleaned)
    decision = str(payload.get('decision') or '').strip().lower()
    confidence = str(payload.get('confidence') or '').strip().lower()
    if decision not in VALID_DECISIONS:
        raise ValueError(f'invalid decision: {decision}')
    if confidence not in VALID_CONFIDENCE:
        raise ValueError(f'invalid confidence: {confidence}')
    tags = payload.get('risk_tags')
    if not isinstance(tags, list) or not tags:
        raise ValueError('risk_tags must be a non-empty list')
    tags = [str(tag).strip() for tag in tags]
    unknown = sorted(set(tags) - VALID_RISKS)
    if unknown:
        raise ValueError(f'unknown risk tags: {unknown}')
    receiver = ' '.join(str(payload.get('independent_receiver') or '').split())
    function = ' '.join(str(payload.get('independent_function') or '').split())
    reason = ' '.join(str(payload.get('reason') or '').split())
    if not receiver or not reason:
        raise ValueError('independent_receiver and reason are required')
    return {'independent_receiver': receiver, 'independent_function': function, 'receiver_matches_action': bool(payload.get('receiver_matches_action')), 'target_purpose_consistent': bool(payload.get('target_purpose_consistent')), 'decision': decision, 'confidence': confidence, 'risk_tags': tags, 'reason': reason}
ENDPOINT = os.getenv('TEACHER_API_BASE_URL', '').rstrip('/') + '/chat/completions'
MODEL = os.environ['VERIFIER_MODEL']

def parse_json(text: str) -> dict[str, Any]:
    cleaned = re.sub('^```(?:json)?\\s*|\\s*```$', '', str(text or '').strip(), flags=re.I)
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError('response must be a JSON object')
    return payload

def call_api(content: list[dict[str, Any]], system: str, api_key: str, timeout: int, validate: Callable[[dict[str, Any]], dict[str, Any]]) -> tuple[dict[str, Any], str, dict[str, Any], int]:
    last_error = ''
    for attempt in range(1, 5):
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.post(ENDPOINT, headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}, json={'model': MODEL, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}], 'temperature': 0, 'max_tokens': 420, 'enable_thinking': False, 'response_format': {'type': 'json_object'}}, timeout=timeout)
            response.raise_for_status()
            envelope = response.json()
            raw = str(envelope['choices'][0]['message'].get('content') or '')
            return (validate(parse_json(raw)), raw, envelope.get('usage') or {}, attempt)
        except Exception as exc:
            last_error = f'{type(exc).__name__}: {exc}'
            if attempt < 4:
                time.sleep(1.5 * attempt)
    raise RuntimeError(last_error)

def validate_extraction(payload: dict[str, Any]) -> dict[str, Any]:
    confidence = str(payload.get('confidence') or '').lower()
    if confidence not in VALID_CONFIDENCE:
        raise ValueError(f'invalid extraction confidence: {confidence}')
    receiver = ' '.join(str(payload.get('point_receiver') or '').split())
    function = ' '.join(str(payload.get('supported_function') or '').split())
    reason = ' '.join(str(payload.get('reason') or '').split())
    if not receiver or not reason:
        raise ValueError('point_receiver and reason are required')
    tags = payload.get('ambiguity_tags')
    if not isinstance(tags, list):
        tags = [str(tags or 'none')]
    return {'point_receiver': receiver, 'supported_function': function, 'visible_after_change': ' '.join(str(payload.get('visible_after_change') or '').split()), 'point_layer': str(payload.get('point_layer') or 'ambiguous'), 'confidence': confidence, 'ambiguity_tags': [str(tag) for tag in tags], 'reason': reason}

def request_one(row: dict[str, Any], api_key: str, timeout: int) -> dict[str, Any]:
    started = time.perf_counter()
    identifier = str(row['id'])
    image_path = Path(str(row['image']))
    bbox = row.get('bbox_1000')
    if not image_path.is_file() or not isinstance(bbox, list) or len(bbox) != 4:
        return {'id': identifier, 'error': 'missing_image_or_bbox', 'prompt_version': PROMPT_VERSION}
    primary = Image.open(image_path).convert('RGB')
    after_path = Path(str(row.get('image_after') or ''))
    has_after = after_path.is_file()
    extraction_content: list[dict[str, Any]] = [{'type': 'text', 'text': extraction_prompt(row, has_after)}, {'type': 'image_url', 'image_url': {'url': image_url(action_image(primary, row['action']))}}]
    if has_after:
        extraction_content.append({'type': 'image_url', 'image_url': {'url': image_url(Image.open(after_path).convert('RGB'))}})
    try:
        extraction, extracted_raw, usage1, attempt1 = call_api(extraction_content, 'You identify the exact GUI action receiver without seeing any candidate annotation. Return strict JSON only.', api_key, timeout, validate_extraction)
        verification_content: list[dict[str, Any]] = [{'type': 'text', 'text': verification_prompt(row, extraction, has_after)}, {'type': 'image_url', 'image_url': {'url': image_url(action_image(primary, row['action']))}}, {'type': 'image_url', 'image_url': {'url': image_url(bbox_image(primary, bbox))}}, {'type': 'image_url', 'image_url': {'url': image_url(crop_image(primary, bbox))}}]
        if has_after:
            verification_content.append({'type': 'image_url', 'image_url': {'url': image_url(Image.open(after_path).convert('RGB'))}})
        verified, verified_raw, usage2, attempt2 = call_api(verification_content, 'You conservatively compare a candidate against an independent candidate-blind GUI finding. Return strict JSON only.', api_key, timeout, lambda payload: parse_response(json.dumps(payload, ensure_ascii=False)))
        prompt_tokens = int(usage1.get('prompt_tokens') or 0) + int(usage2.get('prompt_tokens') or 0)
        completion_tokens = int(usage1.get('completion_tokens') or 0) + int(usage2.get('completion_tokens') or 0)
        return {'id': identifier, **verified, 'candidate_blind_extraction': extraction, 'candidate_blind_raw_response': extracted_raw, 'verification_raw_response': verified_raw, 'model': MODEL, 'prompt_version': PROMPT_VERSION, 'attempts': {'candidate_blind': attempt1, 'verification': attempt2}, 'usage': {'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens, 'total_tokens': int(usage1.get('total_tokens') or 0) + int(usage2.get('total_tokens') or 0), 'pass1': usage1, 'pass2': usage2}, 'elapsed_seconds': round(time.perf_counter() - started, 3)}
    except Exception as exc:
        return {'id': identifier, 'error': f'{type(exc).__name__}: {exc}', 'model': MODEL, 'prompt_version': PROMPT_VERSION}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', type=Path, required=True)
    parser.add_argument('--output-jsonl', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--api-key-file', type=Path, default=None)
    args = parser.parse_args()
    if not os.getenv('TEACHER_API_BASE_URL'):
        raise ValueError('Set TEACHER_API_BASE_URL before running annotation.')
    api_key = os.getenv('TEACHER_API_KEY') or (args.api_key_file.read_text(encoding='utf-8').strip() if args.api_key_file else '')
    if not api_key:
        raise ValueError('Set TEACHER_API_KEY or provide --api-key-file.')
    rows = read_jsonl(args.input_jsonl)
    completed = {str(row['id']): row for row in read_jsonl(args.output_jsonl)} if args.output_jsonl.is_file() else {}
    pending = [row for row in rows if str(row['id']) not in completed]
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    with args.output_jsonl.open('a', encoding='utf-8') as output:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(request_one, row, api_key, args.timeout): row for row in pending}
            for future in as_completed(futures):
                result = future.result()
                completed[str(result['id'])] = result
                with lock:
                    output.write(json.dumps(result, ensure_ascii=False) + '\n')
                    output.flush()
                print(json.dumps({'done': len(completed), 'id': result['id'], 'decision': result.get('decision'), 'error': result.get('error')}, ensure_ascii=False), flush=True)
    selected = [completed[str(row['id'])] for row in rows if str(row['id']) in completed]
    report = {'status': 'pass' if len(selected) == len(rows) and all((not row.get('error') for row in selected)) else 'incomplete', 'input_rows': len(rows), 'output_rows': len(selected), 'errors': sum((bool(row.get('error')) for row in selected)), 'decisions': {decision: sum((row.get('decision') == decision for row in selected)) for decision in sorted(VALID_DECISIONS)}, 'model': MODEL, 'prompt_version': PROMPT_VERSION, 'calls_per_row': 2, 'candidate_hidden_from_first_call': True, 'direct_endpoint_without_proxy': True}
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))

def extraction_prompt(row: dict[str, Any], has_after: bool) -> str:
    action = row['action']
    kind = str(action.get('kind') or '').lower()
    after_rule = 'The final image is the actual after-action screenshot. State its visible change and use it as causal evidence.' if has_after else 'No after-action screenshot is available. Do not invent a result.'
    if kind == 'type':
        action_specific = 'This is a TYPE action, not a later submit/click action. Identify the editable field that receives the exact supplied text. Do not reinterpret a changed after image as evidence that a submit icon was the TYPE receiver.'
    elif kind in {'scroll', 'swipe'}:
        action_specific = "This is a SWIPE. Report both physical finger direction and exactly what the after image reveals: earlier versus later, above versus below, or previous versus next. Do not collapse these into the ambiguous phrase 'scroll up/down'."
    else:
        action_specific = 'For a point action, use the hollow marker and numeric coordinates jointly. Coordinate origin is the top-left: x increases toward the right edge and y increases toward the bottom edge. Explicitly sanity-check left/right and top/bottom before naming the receiver.'
    return f"""Independently identify the exact receiver and visible function of one mobile-GUI action.\n\nNo candidate annotation and no proposed bbox are being shown. Your answer must come only from the screenshots, the visual action marker, the action data, and causal context.\n\nAction in normalized 0-1000 coordinates:\n{json.dumps(action, ensure_ascii=False)}\n\nCausal context:\n{json.dumps(row.get('context') or {}, ensure_ascii=False)}\n\nEvidence order:\n1. Full before-action screenshot. Hollow red arms mark the exact point; a red arrow marks a swipe.\n2. Actual after-action screenshot when available.\n\n{after_rule}\n{action_specific}\n\nGeneral receiver rules:\n- Name the smallest complete visible control or single-function container directly receiving the action.\n- A child icon, checkbox, heart, arrow, input field, or edge control with its own action outranks its parent card or row.\n- Use a whole card/row only when its children are passive metadata for one shared action.\n- For an open popup, sheet, menu, or overlay, a point outside the foreground panel normally hits the backdrop, not visually underlying content.\n- Distinguish repeated neighbors, foreground/background layers, state controls, compound controls, media surfaces, and overlay controls.\n- If evidence is genuinely ambiguous, say so instead of selecting a convenient target.\n\nReturn JSON only:\n{{"point_receiver":"exact visible receiver","supported_function":"supported function","visible_after_change":"visible change or unavailable","point_layer":"single|foreground|backdrop|underlying|ambiguous","confidence":"high|medium|low","ambiguity_tags":["short tags or none"],"reason":"brief visual evidence"}}"""

def verification_prompt(row: dict[str, Any], extraction: dict[str, Any], has_after: bool) -> str:
    action = row['action']
    kind = str(action.get('kind') or '').lower()
    if kind == 'type':
        action_rule = 'For TYPE, compare the candidate to the editable field receiving the supplied text. A submit button or later state change is not the TYPE receiver.'
    elif kind in {'scroll', 'swipe'}:
        action_rule = "For SWIPE, review any mismatch in physical direction or revealed content, especially earlier/later, above/below, previous/next. Matching only the vague verb 'scroll' is insufficient."
    else:
        action_rule = 'For point actions, recheck that the independent receiver is on the correct left/right and top/bottom side implied by the normalized coordinates and hollow marker.'
    candidate = {'bbox_1000': row['bbox_1000'], 'action_ui_target': row['action_ui_target'], 'action_purpose': row['action_purpose']}
    after_line = '4. Actual after-action screenshot.' if has_after else 'No after-action screenshot is available.'
    return f"""Decide whether a mobile-GUI action annotation is safe to accept automatically.\n\nA separate candidate-blind pass inspected the action before seeing the candidate:\n{json.dumps(extraction, ensure_ascii=False)}\n\nCandidate to verify:\n{json.dumps(candidate, ensure_ascii=False)}\n\nAction:\n{json.dumps(action, ensure_ascii=False)}\n\nEvidence order:\n1. Full before-action screenshot with the action marker.\n2. Full before-action screenshot with the proposed bbox in blue.\n3. Adaptive before-action crop with the same blue bbox.\n{after_line}\n\nCompare target and purpose jointly against the candidate-blind finding and images. Do not silently revise the independent finding merely to agree with the candidate.\n{action_rule}\n\nUse review when any of these holds:\n- Candidate names a parent, sibling, repeated neighbor, background element, or passive child different from the independently found receiver.\n- The bbox absorbs several functions and the candidate does not match the exact action receiver.\n- Candidate function conflicts with the actual after-state, including open/close, archive/move, select/deselect, earlier/later, or navigation/search.\n- The point is on an overlay backdrop but the candidate names underlying content.\n- Candidate-blind confidence is low, or a material conflict remains unresolved.\n\nParaphrases are acceptable only when they preserve the same receiver and compatible function. Return JSON only:\n{{"independent_receiver":"receiver retained from blind pass","independent_function":"function retained from blind pass","receiver_matches_action":true,"target_purpose_consistent":true,"decision":"accept|review","confidence":"high|medium|low","risk_tags":["one or more allowed tags"],"reason":"brief comparison"}}\n\nAllowed risk_tags: {', '.join(sorted(VALID_RISKS))}. Use ["none"] only when no risk applies."""
PROMPT_VERSION = 'TELL-Curator-verifier'
if __name__ == '__main__':
    main()
