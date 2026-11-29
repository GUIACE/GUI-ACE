from __future__ import annotations
import math
AMBIGUOUS_CONTAINER_TYPES = {'picker_or_carousel', 'slider_or_scrubber', 'map_or_canvas', 'other_scroll_surface'}
AMBIGUOUS_RECEIVER_SCOPES = {'local_horizontal_strip', 'picker_column', 'continuous_control'}

def attempt(row: dict[str, Any] | None) -> int:
    try:
        return int((row or {}).get('attempt') or 0)
    except (TypeError, ValueError, OverflowError):
        return 0

def bbox(row: dict[str, Any] | None) -> list[int] | None:
    value = (row or {}).get('predicted_bbox_1000')
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        return [int(round(float(item))) for item in value]
    except (TypeError, ValueError, OverflowError):
        return None

def low_confidence(row: dict[str, Any] | None) -> bool:
    if not row:
        return True
    if str(row.get('annotation_status') or '') != 'clear':
        return True
    if str(row.get('candidate_role') or '') == 'unknown':
        return True
    if str(row.get('container_type') or '') == 'unknown':
        return True
    if str(row.get('receiver_scope') or '') == 'unknown':
        return True
    value = row.get('confidence')
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1 or not math.isfinite(value):
        return True
    flag = row.get('low_confidence')
    if not isinstance(flag, bool):
        return True
    return value < 0.8 or flag

def swipe_risk_reasons(stage1: dict[str, Any] | None, stage2: dict[str, Any] | None) -> list[str]:
    reasons: list[str] = []
    if not stage1 or not stage2:
        reasons.append('swipe_missing_stage_audit')
        return reasons
    if attempt(stage1) >= 2:
        reasons.append('swipe_stage1_retried')
    if attempt(stage2) >= 2:
        reasons.append('swipe_stage2_retried')
    if low_confidence(stage1) or low_confidence(stage2):
        reasons.append('swipe_low_confidence')
    changed_fields = any((stage1.get(name) != stage2.get(name) for name in ('container_type', 'receiver_scope')))
    if bbox(stage1) != bbox(stage2) or changed_fields:
        reasons.append('swipe_stage2_replaced_localization')
    container_type = str(stage2.get('container_type') or '')
    receiver_scope = str(stage2.get('receiver_scope') or '')
    if container_type in AMBIGUOUS_CONTAINER_TYPES or receiver_scope in AMBIGUOUS_RECEIVER_SCOPES:
        reasons.append('swipe_ambiguous_local_control')
    return list(dict.fromkeys(reasons))
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any
POINT_KINDS = {'click', 'long_press', 'double_click'}

def read_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

def action_of(row: dict[str, Any]) -> dict[str, Any]:
    action = (row.get('metadata') or {}).get('converted_action') or row.get('action') or {}
    result = dict(action) if isinstance(action, dict) else {}
    kind = str(result.get('kind') or '').lower().replace('-', '_')
    result['kind'] = 'scroll' if kind == 'swipe' else kind
    return result

def valid_bbox(value: Any) -> list[int] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        box = [int(round(float(item))) for item in value]
    except (TypeError, ValueError, OverflowError):
        return None
    if not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
        return None
    return box

def point_of(action: dict[str, Any]) -> list[int] | None:
    kind = str(action.get('kind') or '')
    value: Any
    if kind in POINT_KINDS:
        value = [action.get('x'), action.get('y')]
    elif kind == 'scroll':
        start = action.get('start')
        value = [start.get('x'), start.get('y')] if isinstance(start, dict) else None
    else:
        return None
    if not isinstance(value, list) or len(value) != 2:
        return None
    try:
        point = [int(round(float(value[0]))), int(round(float(value[1])))]
    except (TypeError, ValueError, OverflowError):
        return None
    return point if all((0 <= item <= 1000 for item in point)) else None

def contains(box: list[int], point: list[int]) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]

def semantic_fields(row: dict[str, Any]) -> tuple[dict[str, str], list[int] | None, list[str]]:
    output = row.get('output') if isinstance(row.get('output'), dict) else {}
    screen = output.get('screen_description') if isinstance(output.get('screen_description'), dict) else {}
    action = output.get('action_description') if isinstance(output.get('action_description'), dict) else {}
    fields = {'current_page': str(screen.get('current_page') or '').strip(), 'action_relevant_screen_info': str(screen.get('action_relevant_screen_info') or '').strip(), 'action_ui_target': str(action.get('action_ui_target') or row.get('action_ui_target') or '').strip(), 'action_purpose': str(action.get('action_purpose') or row.get('action_purpose') or '').strip()}
    missing = [name for name, value in fields.items() if not value]
    return (fields, valid_bbox(row.get('action_bbox_1000') or row.get('bbox_1000')), missing)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-jsonl', type=Path, required=True)
    parser.add_argument('--semantic-jsonl', type=Path, required=True)
    parser.add_argument('--swipe-stage1-jsonl', type=Path, required=True)
    parser.add_argument('--swipe-stage2-jsonl', type=Path, required=True)
    parser.add_argument('--reverse-scored-jsonl', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    base_rows = read_jsonl(args.base_jsonl)
    semantic = {str(row['id']): row for row in read_jsonl(args.semantic_jsonl)}
    stage1 = {str(row['id']): row for row in read_jsonl(args.swipe_stage1_jsonl)}
    stage2 = {str(row['id']): row for row in read_jsonl(args.swipe_stage2_jsonl)}
    reverse = {str(row['id']): row for row in read_jsonl(args.reverse_scored_jsonl)}
    direct: list[dict[str, Any]] = []
    verifier: list[dict[str, Any]] = []
    manual: list[dict[str, Any]] = []
    for source in base_rows:
        identifier = str(source['id'])
        candidate = semantic.get(identifier)
        if candidate is None:
            manual.append({'id': identifier, 'route': 'manual_review', 'reason': 'missing_semantic_candidate'})
            continue
        fields, box, missing = semantic_fields(candidate)
        action = action_of(source)
        kind = str(action.get('kind') or '')
        hard_reasons: list[str] = []
        if missing:
            hard_reasons.append('missing_four_fields:' + ','.join(missing))
        if box is None:
            hard_reasons.append('missing_or_invalid_action_bbox')
        action_point = point_of(action)
        if kind in POINT_KINDS | {'scroll'}:
            if action_point is None:
                hard_reasons.append('missing_or_invalid_action_point')
            elif box is not None and (not contains(box, action_point)):
                hard_reasons.append('action_bbox_does_not_contain_point_or_swipe_start')
        if hard_reasons:
            manual.append({'id': identifier, 'route': 'manual_review', 'reason': 'deterministic_hard_failure', 'risk_reasons': hard_reasons})
            continue
        trigger_reasons: list[str] = []
        if kind in POINT_KINDS and (not bool((reverse.get(identifier) or {}).get('reverse_pass'))):
            trigger_reasons.append('reverse_grounding_conflict')
        if kind == 'scroll':
            trigger_reasons.extend(swipe_risk_reasons(stage1.get(identifier), stage2.get(identifier)))
        route_row = {'id': identifier, 'image': str(candidate.get('image') or source.get('image') or ''), 'image_after': candidate.get('image_after') or source.get('image_after'), 'action': action, 'action_group': 'SWIPE' if kind == 'scroll' else kind.upper(), 'context': (source.get('input') or {}).get('context') or {}, 'bbox_1000': box, 'action_ui_target': fields['action_ui_target'], 'action_purpose': fields['action_purpose'], 'trigger_reasons': trigger_reasons, 'policy': 'risk'}
        if trigger_reasons:
            verifier.append(route_row)
        else:
            direct.append({'id': identifier, 'route': 'auto_accept', 'reason': 'no_gate_trigger', 'policy': 'risk'})
    write_jsonl(args.output_dir / 'direct_accept.jsonl', direct)
    write_jsonl(args.output_dir / 'verifier_input.jsonl', verifier)
    write_jsonl(args.output_dir / 'manual_review_hard.jsonl', manual)
    trigger_counts = Counter((reason for row in verifier for reason in row['trigger_reasons']))
    report = {'status': 'pass', 'policy': 'risk', 'base_rows': len(base_rows), 'direct_accept_rows': len(direct), 'verifier_rows': len(verifier), 'manual_review_hard_rows': len(manual), 'trigger_counts': dict(trigger_counts)}
    (args.output_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
