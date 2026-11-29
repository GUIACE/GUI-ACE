from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any
POINT_KINDS = {'click', 'long_press', 'double_click'}
TYPE_SWIPE_KINDS = {'type', 'scroll'}

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: row is not an object')
            rows.append(row)
    return rows

def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

def stable_id(row: dict[str, Any]) -> str:
    metadata = row.get('metadata') if isinstance(row.get('metadata'), dict) else {}
    value = row.get('id') or row.get('sample_id') or metadata.get('source_key')
    if not value:
        raise ValueError('missing id/sample_id/metadata.source_key')
    return str(value)

def canonical_action(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get('metadata') if isinstance(row.get('metadata'), dict) else {}
    source = row.get('action') if isinstance(row.get('action'), dict) else metadata.get('converted_action')
    action = dict(source) if isinstance(source, dict) else {}
    kind = str(action.get('kind') or '').strip().lower().replace('-', '_')
    aliases = {'tap': 'click', 'longpress': 'long_press', 'doubleclick': 'double_click', 'input_text': 'type', 'swipe': 'scroll'}
    action['kind'] = aliases.get(kind, kind)
    return action

def number_1000(value: Any) -> int:
    result = int(round(float(value)))
    if not 0 <= result <= 1000:
        raise ValueError(f'coordinate outside 0-1000: {value}')
    return result

def point_action(action: dict[str, Any]) -> list[int]:
    return [number_1000(action['x']), number_1000(action['y'])]

def swipe_points(action: dict[str, Any]) -> tuple[list[int], list[int]]:
    start = action.get('start')
    end = action.get('end')
    if not isinstance(start, dict) or not isinstance(end, dict):
        raise ValueError('scroll action requires start/end objects')
    return ([number_1000(start['x']), number_1000(start['y'])], [number_1000(end['x']), number_1000(end['y'])])

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    prepared: list[dict[str, Any]] = []
    point_rows: list[dict[str, Any]] = []
    type_swipe_rows: list[dict[str, Any]] = []
    manual: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in read_jsonl(args.input_jsonl):
        try:
            identifier = stable_id(source)
            if identifier in seen:
                raise ValueError('duplicate stable id')
            seen.add(identifier)
            image = Path(str(source.get('image') or ''))
            if not image.is_file():
                raise ValueError(f'missing image: {image}')
            action = canonical_action(source)
            kind = str(action.get('kind') or '')
            if kind not in POINT_KINDS | TYPE_SWIPE_KINDS:
                raise ValueError(f"unsupported action kind: {kind or '<empty>'}")
            row = dict(source)
            row['id'] = identifier
            metadata = dict(row.get('metadata') or {})
            metadata['converted_action'] = action
            metadata['coord_format'] = 'normalized_0_1000'
            row['metadata'] = metadata
            if kind in POINT_KINDS:
                point = point_action(action)
                point_row = dict(row)
                point_row['point_1000'] = point
                point_rows.append(point_row)
            else:
                if kind == 'scroll':
                    swipe_points(action)
                type_swipe_rows.append(row)
            prepared.append(row)
        except Exception as exc:
            manual.append({'id': str(source.get('id') or source.get('sample_id') or ''), 'route': 'manual_review', 'stage': 'input_precheck', 'reason': f'{type(exc).__name__}: {exc}'})
    write_jsonl(args.output_dir / 'prepared_steps.jsonl', prepared)
    write_jsonl(args.output_dir / 'point_bbox_input.jsonl', point_rows)
    write_jsonl(args.output_dir / 'type_swipe_bbox_input.jsonl', type_swipe_rows)
    write_jsonl(args.output_dir / 'manual_review.jsonl', manual)
    report = {'status': 'pass' if not manual else 'incomplete', 'input_rows': len(prepared) + len(manual), 'prepared_rows': len(prepared), 'point_rows': len(point_rows), 'type_swipe_rows': len(type_swipe_rows), 'manual_review_rows': len(manual), 'actions': dict(Counter((canonical_action(row).get('kind') for row in prepared))), 'coordinate_system': 'normalized_0_1000_xy_origin_top_left'}
    (args.output_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
