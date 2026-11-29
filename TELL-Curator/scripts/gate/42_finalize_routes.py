from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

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

def with_route(row: dict[str, Any], route: str, detail: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    metadata = dict(result.get('metadata') or {})
    metadata['tell_curator_gate'] = {'route': route, **detail}
    result['metadata'] = metadata
    return result

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic-jsonl', type=Path, required=True)
    parser.add_argument('--direct-accept-jsonl', type=Path, required=True)
    parser.add_argument('--manual-hard-jsonl', type=Path, required=True)
    parser.add_argument('--verifier-input-jsonl', type=Path, required=True)
    parser.add_argument('--verifier-output-jsonl', action='append', type=Path, required=True)
    parser.add_argument('--external-manual-jsonl', action='append', type=Path, default=[])
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    semantic = {str(row['id']): row for row in read_jsonl(args.semantic_jsonl)}
    direct = {str(row['id']): row for row in read_jsonl(args.direct_accept_jsonl)}
    hard = {str(row['id']): row for row in read_jsonl(args.manual_hard_jsonl)}
    queued = {str(row['id']): row for row in read_jsonl(args.verifier_input_jsonl)}
    verified: dict[str, dict[str, Any]] = {}
    for path in args.verifier_output_jsonl:
        for row in read_jsonl(path):
            identifier = str(row['id'])
            if identifier in verified:
                raise ValueError(f'duplicate verifier id: {identifier}')
            verified[identifier] = row
    external: dict[str, dict[str, Any]] = {}
    for path in args.external_manual_jsonl:
        for row in read_jsonl(path):
            identifier = str(row.get('id') or '')
            if identifier:
                external[identifier] = row
    auto: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    all_ids = sorted(set(semantic) | set(direct) | set(hard) | set(queued) | set(external))
    for identifier in all_ids:
        candidate = semantic.get(identifier)
        if identifier in external or identifier in hard or candidate is None:
            detail = external.get(identifier) or hard.get(identifier) or {'reason': 'missing_semantic_candidate'}
            if candidate is not None:
                review.append(with_route(candidate, 'manual_review', detail))
            else:
                review.append({'id': identifier, 'route': 'manual_review', 'candidate': None, 'gate': detail})
            audit.append({**detail, 'id': identifier, 'route': 'manual_review'})
            continue
        if identifier in direct:
            detail = {'reason': 'no_gate_trigger', 'policy': direct[identifier].get('policy')}
            auto.append(with_route(candidate, 'auto_accept', detail))
            audit.append({'id': identifier, 'route': 'auto_accept', **detail})
            continue
        verdict = verified.get(identifier)
        if verdict and (not verdict.get('error')) and (verdict.get('decision') == 'accept'):
            detail = {'reason': 'verifier_accept', 'verifier_model': verdict.get('model'), 'verifier_prompt_version': verdict.get('prompt_version'), 'trigger_reasons': queued[identifier].get('trigger_reasons')}
            auto.append(with_route(candidate, 'auto_accept', detail))
            audit.append({'id': identifier, 'route': 'auto_accept', **detail})
        else:
            detail = {'reason': 'verifier_review_or_invalid', 'verifier_decision': (verdict or {}).get('decision'), 'verifier_error': (verdict or {}).get('error') or (None if verdict else 'missing_verifier_output'), 'trigger_reasons': queued[identifier].get('trigger_reasons')}
            review.append(with_route(candidate, 'manual_review', detail))
            audit.append({'id': identifier, 'route': 'manual_review', **detail})
    write_jsonl(args.output_dir / 'auto_accepted.jsonl', auto)
    write_jsonl(args.output_dir / 'manual_review.jsonl', review)
    write_jsonl(args.output_dir / 'route_audit.jsonl', audit)
    report = {'status': 'pass', 'semantic_rows': len(semantic), 'auto_accepted_rows': len(auto), 'manual_review_rows': len(review), 'all_routed_ids': len(audit), 'routes': dict(Counter((row['route'] for row in audit))), 'verifier_outputs': len(verified), 'verifier_errors': sum((bool(row.get('error')) for row in verified.values())), 'automatic_rewrite_or_candidate_replacement': False}
    (args.output_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
