from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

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

def valid_bbox(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        box = [int(round(float(item))) for item in value]
    except (TypeError, ValueError, OverflowError):
        return None
    if not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
        return None
    return box

def action_kind(row: dict[str, Any]) -> str:
    action = (row.get('metadata') or {}).get('converted_action') or row.get('action') or {}
    kind = str(action.get('kind') or '').lower()
    return 'scroll' if kind == 'swipe' else kind

def normalize(row: dict[str, Any], stage: str, kind: str) -> dict[str, Any] | None:
    value = row.get('bbox') if stage == 'stage1' and kind in {'click', 'long_press', 'double_click'} else row.get('predicted_bbox_1000')
    box = valid_bbox(value)
    if box is None:
        return None
    if kind in {'type', 'scroll'} and str(row.get('annotation_status') or '') != 'clear':
        return None
    return {'id': str(row['id']), 'predicted_bbox_1000': box, 'candidate_bbox_1000': box, 'action_bbox_1000': box, 'action_kind': kind, 'source_stage': stage, 'model': row.get('model'), 'prompt_version': row.get('prompt_version'), 'point_layer': row.get('point_layer'), 'receiver_level': row.get('receiver_level'), 'visual_signature': row.get('visual_signature'), 'candidate_role': row.get('candidate_role'), 'container_type': row.get('container_type'), 'receiver_scope': row.get('receiver_scope')}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-jsonl', type=Path, required=True)
    parser.add_argument('--point-stage1-jsonl', type=Path, required=True)
    parser.add_argument('--point-stage2-jsonl', type=Path, required=True)
    parser.add_argument('--type-swipe-stage1-jsonl', type=Path, required=True)
    parser.add_argument('--type-swipe-stage2-jsonl', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    base = read_jsonl(args.base_jsonl)
    order = [str(row['id']) for row in base]
    kinds = {str(row['id']): action_kind(row) for row in base}
    sources = {'stage1': [args.point_stage1_jsonl, args.type_swipe_stage1_jsonl], 'stage2': [args.point_stage2_jsonl, args.type_swipe_stage2_jsonl]}
    report: dict[str, Any] = {'status': 'pass', 'base_rows': len(base)}
    indexes: dict[str, dict[str, dict[str, Any]]] = {}
    for stage, paths in sources.items():
        index: dict[str, dict[str, Any]] = {}
        for path in paths:
            for row in read_jsonl(path):
                identifier = str(row.get('id') or '')
                item = normalize(row, stage, kinds.get(identifier, ''))
                if item is not None:
                    index[identifier] = item
        indexes[stage] = index
        rows = [index[identifier] for identifier in order if identifier in index]
        write_jsonl(args.output_dir / f'{stage}_bboxes.jsonl', rows)
        report[f'{stage}_bbox_rows'] = len(rows)
        report[f'{stage}_actions'] = dict(Counter((row['action_kind'] for row in rows)))
    manual: list[dict[str, Any]] = []
    for identifier in order:
        reasons: list[str] = []
        if identifier not in indexes['stage1']:
            reasons.append('missing_valid_stage1_scope')
        if identifier not in indexes['stage2']:
            reasons.append('missing_valid_stage2_scope')
        if reasons:
            manual.append({'id': identifier, 'route': 'manual_review', 'risk_reasons': reasons})
    write_jsonl(args.output_dir / 'manual_review.jsonl', manual)
    report['manual_review_rows'] = len(manual)
    (args.output_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
