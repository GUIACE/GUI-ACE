from __future__ import annotations
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
STRICT_MARKER = re.compile('action[ _-]?scope|当前动作区域|当前操作区域|操作区域|(?:highlighted|marked|outlined) (?:by|with|in) (?:a |the )?blue (?:bounding )?(?:box|boundary|border|rectangle)|被蓝色?(?:框|边界|矩形)(?:标出|框选|高亮)|蓝框(?:标出|框选|高亮)|(?:artificial|synthetic) (?:blue|red)|人工(?:蓝框|红点|轨迹)', re.I)
BROAD_MARKER = re.compile('action[ _-]?scope|蓝色?(?:框|边界)|红色?(?:点|轨迹|定位)|blue (?:bounding )?(?:box|boundary|border)|red (?:point|trajectory|locator)', re.I)
SCREEN_FIELDS = ('current_page', 'action_relevant_screen_info')
ACTION_FIELDS = ('action_ui_target', 'action_purpose')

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

def index_inputs(paths: list[Path], field_mode: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            identifier = str(row.get('id') or '')
            if not identifier:
                raise ValueError(f'missing id in {path}')
            if identifier in result:
                raise ValueError(f'duplicate {field_mode} id: {identifier}')
            if row.get('field_mode') != field_mode:
                raise ValueError(f"{identifier} from {path} has field_mode={row.get('field_mode')!r}, expected {field_mode!r}")
            result[identifier] = row
    return result

def extract_fields(row: dict[str, Any], required: tuple[str, ...]) -> dict[str, str]:
    payload = row.get('output')
    if not isinstance(payload, dict):
        raise ValueError('missing output object')
    fields = {key: str(payload.get(key) or '').strip() for key in required}
    missing = [key for key, value in fields.items() if not value]
    if missing:
        raise ValueError('empty fields: ' + ','.join(missing))
    return fields

def aggregate_usage(screen: dict[str, Any], action: dict[str, Any]) -> dict[str, int | float]:
    total: Counter[str] = Counter()
    for row in (screen, action):
        for key, value in (row.get('usage') or {}).items():
            if isinstance(value, (int, float)):
                total[key] += value
    return dict(total)

def merged_fingerprint(screen: dict[str, Any], action: dict[str, Any]) -> str:
    payload = {'pipeline': 'TELL-Curator', 'screen': screen.get('request_fingerprint'), 'action': action.get('request_fingerprint')}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-jsonl', type=Path, required=True)
    parser.add_argument('--expected-id-jsonl', action='append', type=Path, default=[])
    parser.add_argument('--screen-input', action='append', type=Path, default=[])
    parser.add_argument('--action-input', action='append', type=Path, default=[])
    parser.add_argument('--output-jsonl', type=Path, required=True)
    parser.add_argument('--manual-review-jsonl', type=Path, required=True)
    parser.add_argument('--marker-audit-jsonl', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    args = parser.parse_args()
    base = read_jsonl(args.base_jsonl)
    base_order = [str(row['id']) for row in base]
    if len(base_order) != len(set(base_order)):
        raise ValueError('base input contains duplicate IDs')
    base_ids = set(base_order)
    expected_ids = {str(row['id']) for path in args.expected_id_jsonl for row in read_jsonl(path)}
    if not expected_ids <= base_ids:
        raise ValueError(f'expected IDs missing from base: {sorted(expected_ids - base_ids)[:10]}')
    screen_index = index_inputs(args.screen_input, 'screen_only')
    action_index = index_inputs(args.action_input, 'action_only')
    unexpected = (set(screen_index) | set(action_index)) - expected_ids
    if unexpected:
        raise ValueError(f'stale or unexpected semantic IDs: {sorted(unexpected)[:10]}')
    merged_rows: list[dict[str, Any]] = []
    manual_rows: list[dict[str, Any]] = []
    marker_rows: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    for identifier in base_order:
        if identifier not in expected_ids:
            continue
        screen = screen_index.get(identifier)
        action = action_index.get(identifier)
        reasons: list[str] = []
        if screen is None:
            reasons.append('missing_screen_semantic_pass')
        if action is None:
            reasons.append('missing_action_semantic_pass')
        if screen is not None and action is not None:
            if screen.get('action_type') != action.get('action_type'):
                reasons.append('semantic_pass_action_type_mismatch')
            if screen.get('language') != action.get('language'):
                reasons.append('semantic_pass_language_mismatch')
            if screen.get('image') != action.get('image'):
                reasons.append('semantic_pass_primary_image_mismatch')
            if screen.get('action_bbox_1000') != action.get('action_bbox_1000'):
                reasons.append('semantic_pass_bbox_mismatch')
        screen_fields: dict[str, str] = {}
        action_fields: dict[str, str] = {}
        if screen is not None:
            try:
                screen_fields = extract_fields(screen, SCREEN_FIELDS)
            except ValueError as exc:
                reasons.append('invalid_screen_semantic_pass:' + str(exc))
        if action is not None:
            try:
                action_fields = extract_fields(action, ACTION_FIELDS)
            except ValueError as exc:
                reasons.append('invalid_action_semantic_pass:' + str(exc))
        fields = {**screen_fields, **action_fields}
        strict_hits = {key: value for key, value in fields.items() if STRICT_MARKER.search(value)}
        broad_hits = {key: value for key, value in fields.items() if BROAD_MARKER.search(value)}
        if strict_hits or broad_hits:
            reasons.append('synthetic_marker_pollution')
            marker_rows.append({'id': identifier, 'strict_hits': strict_hits, 'broad_hits': broad_hits, 'route': 'manual_review'})
        if reasons:
            for reason in reasons:
                reason_counts[reason.split(':', 1)[0]] += 1
            manual_rows.append({'id': identifier, 'route': 'manual_review', 'stage': 'split_semantic', 'risk_reasons': reasons, 'screen_pass_present': screen is not None, 'action_pass_present': action is not None})
            continue
        assert screen is not None and action is not None
        row = dict(action)
        row.update({'variant': 'TELL-Curator', 'pipeline_version': 'TELL-Curator', 'field_mode': 'merged_four_field', 'request_fingerprint': merged_fingerprint(screen, action), 'prompt_version': {'screen': screen.get('prompt_version'), 'action': action.get('prompt_version')}, 'screen_visual_cue': screen.get('visual_cue'), 'action_visual_cue': action.get('visual_cue'), 'screen_semantic_crop_bbox_1000': screen.get('semantic_crop_bbox_1000'), 'semantic_split': {'version': 'clean_screen_marked_action', 'screen_request_fingerprint': screen.get('request_fingerprint'), 'action_request_fingerprint': action.get('request_fingerprint'), 'screen_marker_free': True, 'marker_guard': 'strict_and_broad'}, 'output': {'screen_description': screen_fields, 'action_description': action_fields}, 'raw_response': {'screen': screen.get('raw_response'), 'action': action.get('raw_response')}, 'usage': aggregate_usage(screen, action), 'semantic_pass_elapsed_seconds': {'screen': screen.get('elapsed_seconds'), 'action': action.get('elapsed_seconds')}})
        merged_rows.append(row)
        action_counts[str(row.get('action_type') or 'unknown')] += 1
    write_jsonl(args.output_jsonl, merged_rows)
    write_jsonl(args.manual_review_jsonl, manual_rows)
    write_jsonl(args.marker_audit_jsonl, marker_rows)
    report = {'status': 'pass', 'pipeline_version': 'TELL-Curator', 'base_rows': len(base), 'expected_rows': len(expected_ids), 'screen_rows': len(screen_index), 'action_rows': len(action_index), 'merged_clean_rows': len(merged_rows), 'manual_review_rows': len(manual_rows), 'marker_pollution_rows': len(marker_rows), 'missing_screen_rows': sum((row['screen_pass_present'] is False for row in manual_rows)), 'missing_action_rows': sum((row['action_pass_present'] is False for row in manual_rows)), 'manual_reason_counts': dict(sorted(reason_counts.items())), 'actions': dict(sorted(action_counts.items())), 'screen_and_action_generated_in_separate_requests': True, 'unsafe_rows_excluded_from_downstream': True}
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
