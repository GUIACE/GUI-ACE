from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any
from swipe_direction import normalize_swipe_action, normalize_swipe_purpose

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-jsonl', type=Path, required=True)
    parser.add_argument('--semantic-jsonl', type=Path, required=True)
    parser.add_argument('--output-jsonl', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    args = parser.parse_args()
    base = {str(row['id']): row for row in read_jsonl(args.base_jsonl)}
    output_rows: list[dict[str, Any]] = []
    directions: Counter[str] = Counter()
    changed = 0
    normalized_swipes = 0
    upstream_normalized = 0
    for source in read_jsonl(args.semantic_jsonl):
        row = dict(source)
        identifier = str(row['id'])
        base_row = base.get(identifier)
        if base_row is None:
            raise ValueError(f'semantic row is missing from base input: {identifier}')
        action = dict((base_row.get('metadata') or {}).get('converted_action') or {})
        kind = str(action.get('kind') or '').lower().replace('-', '_')
        if kind in {'scroll', 'swipe'}:
            output = row.get('output') or {}
            description = output.get('action_description') or {}
            if not isinstance(description, dict):
                raise ValueError(f'missing action_description for {identifier}')
            language = str(row.get('language') or (base_row.get('metadata') or {}).get('language') or 'en')
            normalized, audit = normalize_swipe_purpose(str(description.get('action_purpose') or ''), action, language)
            normalized_output = dict(output)
            normalized_description = dict(description)
            normalized_description['action_purpose'] = normalized
            normalized_output['action_description'] = normalized_description
            row['output'] = normalized_output
            existing_audit = row.get('swipe_direction_normalization')
            if isinstance(existing_audit, dict) and existing_audit.get('version') == audit['version']:
                preserved_audit = dict(existing_audit)
                preserved_audit['post_merge_revalidated'] = True
                row['swipe_direction_normalization'] = preserved_audit
                upstream_normalized += int(bool(existing_audit.get('changed')))
            else:
                row['swipe_direction_normalization'] = audit
            row['normalized_action'] = normalize_swipe_action(action)
            directions[audit['computed_direction']] += 1
            normalized_swipes += 1
            changed += int(audit['changed'])
        output_rows.append(row)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open('w', encoding='utf-8') as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = {'status': 'pass', 'input_rows': len(output_rows), 'normalized_swipe_rows': normalized_swipes, 'changed_swipe_rows': changed, 'upstream_normalized_swipe_rows': upstream_normalized, 'direction_counts': dict(sorted(directions.items())), 'model_calls': 0, 'model_retries': 0}
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
