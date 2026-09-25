from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def valid_bbox(value: Any) -> list[int] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        box = [int(value) for value in value]
    except (TypeError, ValueError, OverflowError):
        return None
    if not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
        return None
    return box

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-jsonl', type=Path, required=True)
    parser.add_argument('--stage1-jsonl', type=Path, required=True)
    parser.add_argument('--output-jsonl', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    parser.add_argument('--allow-noncontaining-anchor', action='store_true', help='Keep valid Stage-1 boxes even when they do not contain point_1000.')
    args = parser.parse_args()
    stage1: dict[str, dict[str, Any]] = {}
    noncontaining = 0
    for row in read_jsonl(args.stage1_jsonl):
        box = valid_bbox(row.get('predicted_bbox_1000') or row.get('bbox'))
        point = row.get('point_1000')
        if box is None or not isinstance(point, list) or len(point) != 2:
            continue
        contains_point = box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]
        if not contains_point:
            noncontaining += 1
            if not args.allow_noncontaining_anchor:
                continue
        stage1[str(row['id'])] = {'bbox': box, 'model': row.get('model')}
    output: list[dict[str, Any]] = []
    for row in read_jsonl(args.base_jsonl):
        identifier = str(row['id'])
        if identifier not in stage1:
            continue
        record = dict(row)
        record.pop('target_bbox_1000', None)
        record['anchor_bbox_1000'] = stage1[identifier]['bbox']
        record['anchor_source'] = 'stage1_smallest_complete_unfiltered'
        record['anchor_model'] = stage1[identifier]['model']
        output.append(record)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open('w', encoding='utf-8') as handle:
        for row in output:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = {'status': 'pass', 'base_rows': sum((1 for _ in read_jsonl(args.base_jsonl))), 'valid_stage1_rows': len(stage1), 'noncontaining_stage1_rows_seen': noncontaining, 'noncontaining_anchors_allowed': args.allow_noncontaining_anchor, 'stage2_input_rows': len(output), 'reference_bbox_metrics': 'disabled'}
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
