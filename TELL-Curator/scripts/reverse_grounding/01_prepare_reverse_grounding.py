from __future__ import annotations
import argparse
import os
import hashlib
import json
from pathlib import Path
from typing import Any
REVISION = os.environ['GROUNDING_MODEL_REVISION']
POINT_KINDS = {'click', 'long_press', 'double_click'}

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

def action_of(row: dict[str, Any]) -> dict[str, Any]:
    action = (row.get('metadata') or {}).get('converted_action') or row.get('action') or {}
    return dict(action) if isinstance(action, dict) else {}

def semantic_fields(row: dict[str, Any]) -> tuple[list[int] | None, str, str]:
    output = row.get('output') if isinstance(row.get('output'), dict) else {}
    description = output.get('action_description') if isinstance(output.get('action_description'), dict) else {}
    bbox = row.get('action_bbox_1000')
    target = str(description.get('action_ui_target') or row.get('action_ui_target') or '').strip()
    purpose = str(description.get('action_purpose') or row.get('action_purpose') or '').strip()
    if not isinstance(bbox, list) or len(bbox) != 4:
        bbox = None
    return (bbox, target, purpose)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-jsonl', type=Path, required=True)
    parser.add_argument('--semantic-jsonl', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if args.shards < 1:
        raise SystemExit('--shards must be >= 1')
    base = {str(row['id']): row for row in read_jsonl(args.base_jsonl)}
    runnable: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for semantic in read_jsonl(args.semantic_jsonl):
        identifier = str(semantic['id'])
        source = base.get(identifier)
        if source is None:
            rejected.append({'id': identifier, 'error': 'missing_base_row'})
            continue
        action = action_of(source)
        kind = str(action.get('kind') or '').lower().replace('-', '_')
        if kind not in POINT_KINDS:
            continue
        bbox, target, purpose = semantic_fields(semantic)
        image = str(semantic.get('image') or source.get('image') or '')
        if bbox is None or not target or (not purpose) or (not Path(image).is_file()):
            rejected.append({'id': identifier, 'error': 'missing_image_bbox_target_or_purpose'})
            continue
        query = f'Please complete the following task:\n{target} {purpose}'
        fingerprint = hashlib.sha256(json.dumps({'id': identifier, 'image': image, 'query': query, 'revision': REVISION}, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
        runnable.append({'sample_id': identifier, 'image': image, 'grounding_query': query, 'action_ui_target': target, 'action_purpose': purpose, 'action_bbox_1000': bbox, 'coordinate_leakage': False, 'bbox_leakage': False, 'required_grounder': os.environ['GROUNDING_MODEL_NAME'], 'required_grounder_revision': REVISION, 'request_fingerprint': fingerprint})
    runnable.sort(key=lambda row: str(row['sample_id']))
    write_jsonl(args.output_dir / 'manifest.jsonl', runnable)
    for shard in range(args.shards):
        write_jsonl(args.output_dir / f'manifest.shard{shard:03d}.jsonl', runnable[shard::args.shards])
    write_jsonl(args.output_dir / 'precheck_rejected.jsonl', rejected)
    report = {'status': 'pass' if not rejected else 'incomplete', 'manifest_rows': len(runnable), 'precheck_rejected_rows': len(rejected), 'shards': [len(runnable[shard::args.shards]) for shard in range(args.shards)], 'grounder_visible_fields': ['image', 'grounding_query'], 'coordinate_leakage': False, 'bbox_leakage': False, 'grounder': os.environ['GROUNDING_MODEL_NAME'], 'grounder_revision': REVISION}
    (args.output_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
