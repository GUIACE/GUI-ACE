from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def point_1000(row: dict[str, Any] | None) -> list[float] | None:
    if not row or row.get('error'):
        return None
    point = row.get('predicted_point_norm') or row.get('teacher_point_norm')
    if isinstance(point, (list, tuple)) and len(point) == 2:
        try:
            result = [float(point[0]) * 1000, float(point[1]) * 1000]
        except (TypeError, ValueError, OverflowError):
            return None
        if all((0 <= value <= 1000 for value in result)):
            return result
    point = row.get('predicted_point_1000')
    if isinstance(point, (list, tuple)) and len(point) == 2:
        try:
            result = [float(point[0]), float(point[1])]
        except (TypeError, ValueError, OverflowError):
            return None
        if all((0 <= value <= 1000 for value in result)):
            return result
    return None

def inside(point: list[float] | None, bbox: Any) -> bool:
    if point is None or not isinstance(bbox, list) or len(bbox) != 4:
        return False
    x, y = point
    x1, y1, x2, y2 = [float(value) for value in bbox]
    return x1 <= x <= x2 and y1 <= y <= y2

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--prediction-jsonl', action='append', type=Path, required=True)
    parser.add_argument('--output-jsonl', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    args = parser.parse_args()
    manifest = read_jsonl(args.manifest)
    predictions: dict[str, dict[str, Any]] = {}
    for path in args.prediction_jsonl:
        for row in read_jsonl(path):
            identifier = str(row.get('sample_id') or row.get('id') or '')
            if identifier in predictions:
                raise ValueError(f'duplicate prediction id: {identifier}')
            predictions[identifier] = row
    scored: list[dict[str, Any]] = []
    for source in manifest:
        identifier = str(source['sample_id'])
        prediction = predictions.get(identifier)
        point = point_1000(prediction)
        available = prediction is not None and point is not None and (not prediction.get('error'))
        passed = bool(available and inside(point, source.get('action_bbox_1000')))
        scored.append({'id': identifier, 'action_bbox_1000': source.get('action_bbox_1000'), 'predicted_point_1000': point, 'predicted_point_norm': [round(value / 1000, 6) for value in point] if point else None, 'prediction_available': available, 'prediction_error': (prediction or {}).get('error'), 'reverse_pass': passed, 'route_signal': 'pass' if passed else 'conflict'})
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open('w', encoding='utf-8') as handle:
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = {'status': 'pass' if len(predictions) >= len(manifest) else 'incomplete', 'manifest_rows': len(manifest), 'prediction_rows': len(predictions), 'prediction_errors_or_missing': sum((not row['prediction_available'] for row in scored)), 'reverse_pass_rows': sum((row['reverse_pass'] for row in scored)), 'reverse_conflict_rows': sum((not row['reverse_pass'] for row in scored)), 'gate_definition': 'coordinate_blind_grounded_point_inside_generated_action_bbox', 'reference_bbox_overlap_metrics_used': False}
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
