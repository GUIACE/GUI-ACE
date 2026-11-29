import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog='TELL-Curator')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--points-model', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--gpus', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or args.gpus < 1:
        parser.error('--workers and --gpus must be positive')
    if not args.input.is_file():
        parser.error('--input must be an existing JSONL file')
    if not os.getenv('TEACHER_API_BASE_URL') or not os.getenv('TEACHER_API_KEY'):
        parser.error('Set TEACHER_API_BASE_URL and TEACHER_API_KEY')
    for key in ('ANNOTATION_MODEL', 'VERIFIER_MODEL', 'GROUNDING_MODEL_NAME', 'GROUNDING_MODEL_REVISION', 'GROUNDING_IMAGE_PROCESSOR_CLASS'):
        if not os.getenv(key):
            parser.error(f'Set {key}')
    root = Path(__file__).resolve().parent
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k.lower() not in {'http_proxy', 'https_proxy', 'all_proxy'}}
    env['PYTHONDONTWRITEBYTECODE'] = '1'

    def path(name):
        return out / name

    def run(script, *options, background=False, gpu=None):
        command = [sys.executable, str(root / 'scripts' / script), *map(str, options)]
        process_env = dict(env)
        if gpu is not None:
            process_env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        if background:
            return subprocess.Popen(command, env=process_env)
        subprocess.run(command, env=process_env, check=True)

    def has_rows(name):
        p = path(name)
        return p.is_file() and bool(p.stat().st_size)

    def empty(*names):
        for name in names:
            p = path(name)
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():
                p.write_text('')

    def annotation(script, input_name, output_name, *extra):
        if not has_rows(input_name):
            empty(output_name, output_name + '.errors.jsonl')
            return
        run(script, '--input-jsonl', path(input_name), '--output-jsonl', path(output_name),
            '--errors-jsonl', path(output_name + '.errors.jsonl'), '--report-json', path(output_name + '.report.json'),
            '--workers', args.workers, *extra)

    run('00_prepare_inputs.py', '--input-jsonl', args.input.resolve(), '--output-dir', path('prepared'))
    annotation('localization/10_run_point_stage1.py', 'prepared/point_bbox_input.jsonl', 'localization/point_stage1.jsonl')
    run('localization/11_build_point_stage2_input.py', '--base-jsonl', path('prepared/point_bbox_input.jsonl'),
        '--stage1-jsonl', path('localization/point_stage1.jsonl'), '--allow-noncontaining-anchor',
        '--output-jsonl', path('localization/point_stage2_input.jsonl'), '--report-json', path('localization/point_input_report.json'))
    annotation('localization/12_run_point_stage2.py', 'localization/point_stage2_input.jsonl', 'localization/point_stage2.jsonl')
    annotation('localization/20_run_type_swipe_stage.py', 'prepared/type_swipe_bbox_input.jsonl', 'localization/type_swipe_stage1.jsonl', '--stage', 'locate')
    annotation('localization/20_run_type_swipe_stage.py', 'prepared/type_swipe_bbox_input.jsonl', 'localization/type_swipe_stage2.jsonl',
               '--stage', 'review', '--anchor-jsonl', path('localization/type_swipe_stage1.jsonl'))
    run('localization/21_materialize_localization.py', '--base-jsonl', path('prepared/prepared_steps.jsonl'),
        '--point-stage1-jsonl', path('localization/point_stage1.jsonl'), '--point-stage2-jsonl', path('localization/point_stage2.jsonl'),
        '--type-swipe-stage1-jsonl', path('localization/type_swipe_stage1.jsonl'), '--type-swipe-stage2-jsonl', path('localization/type_swipe_stage2.jsonl'),
        '--output-dir', path('scopes'))
    processes = []
    if has_rows('scopes/stage2_bboxes.jsonl'):
        for field in ('screen_only', 'action_only'):
            processes.append(run('semantic/30_run_split_semantic.py', '--field-mode', field,
                '--input-jsonl', path('prepared/prepared_steps.jsonl'),
                '--bbox-jsonl', path('scopes/stage2_bboxes.jsonl'),
                '--output-jsonl', path(f'semantic/{field}.jsonl'), '--errors-jsonl', path(f'semantic/{field}.errors.jsonl'),
                '--report-json', path(f'semantic/{field}.report.json'), '--workers', args.workers, background=True))
        codes = [p.wait() for p in processes]
        if any(codes):
            raise RuntimeError(f'Semantic worker failed: {codes}')
    else:
        empty('semantic/screen_only.jsonl', 'semantic/action_only.jsonl')
    run('semantic/31_merge_split_semantic.py', '--base-jsonl', path('prepared/prepared_steps.jsonl'),
        '--expected-id-jsonl', path('scopes/stage2_bboxes.jsonl'), '--screen-input', path('semantic/screen_only.jsonl'),
        '--action-input', path('semantic/action_only.jsonl'), '--output-jsonl', path('semantic/merged.jsonl'),
        '--manual-review-jsonl', path('semantic/manual_review.jsonl'), '--marker-audit-jsonl', path('semantic/marker_audit.jsonl'),
        '--report-json', path('semantic/merge_report.json'))
    run('semantic/32_normalize_swipe_purpose.py', '--base-jsonl', path('prepared/prepared_steps.jsonl'),
        '--semantic-jsonl', path('semantic/merged.jsonl'), '--output-jsonl', path('semantic/final.jsonl'),
        '--report-json', path('semantic/direction_report.json'))
    run('reverse_grounding/01_prepare_reverse_grounding.py', '--base-jsonl', path('prepared/prepared_steps.jsonl'),
        '--semantic-jsonl', path('semantic/final.jsonl'), '--output-dir', path('grounding'), '--shards', args.gpus)
    processes, predictions = [], []
    for shard in range(args.gpus):
        manifest = f'grounding/manifest.shard{shard:03d}.jsonl'
        prediction = f'grounding/predictions{shard:03d}.jsonl'
        predictions += ['--prediction-jsonl', path(prediction)]
        if has_rows(manifest):
            processes.append(run('reverse_grounding/02_run_grounder.py', '--model', args.points_model,
                '--manifest', path(manifest), '--output-jsonl', path(prediction), '--device', 'cuda', '--resume', background=True, gpu=shard))
        else:
            empty(prediction)
    codes = [p.wait() for p in processes]
    if any(codes):
        raise RuntimeError(f'Grounding worker failed: {codes}')
    run('reverse_grounding/03_score_reverse_grounding.py', '--manifest', path('grounding/manifest.jsonl'), *predictions,
        '--output-jsonl', path('grounding/scored.jsonl'), '--report-json', path('grounding/report.json'))
    run('gate/40_build_gate_queue.py', '--base-jsonl', path('prepared/prepared_steps.jsonl'),
        '--semantic-jsonl', path('semantic/final.jsonl'), '--swipe-stage1-jsonl', path('localization/type_swipe_stage1.jsonl'),
        '--swipe-stage2-jsonl', path('localization/type_swipe_stage2.jsonl'), '--reverse-scored-jsonl', path('grounding/scored.jsonl'),
        '--output-dir', path('gate'))
    run('verifier/verifier.py', '--input-jsonl', path('gate/verifier_input.jsonl'), '--output-jsonl', path('verifier/outputs.jsonl'),
        '--report-json', path('verifier/report.json'), '--workers', args.workers)
    run('gate/42_finalize_routes.py', '--semantic-jsonl', path('semantic/final.jsonl'), '--direct-accept-jsonl', path('gate/direct_accept.jsonl'),
        '--manual-hard-jsonl', path('gate/manual_review_hard.jsonl'), '--verifier-input-jsonl', path('gate/verifier_input.jsonl'),
        '--verifier-output-jsonl', path('verifier/outputs.jsonl'), '--external-manual-jsonl', path('prepared/manual_review.jsonl'),
        '--external-manual-jsonl', path('scopes/manual_review.jsonl'), '--external-manual-jsonl', path('semantic/manual_review.jsonl'),
        '--output-dir', path('final'))
    print(json.dumps({'accepted': str(path('final/auto_accepted.jsonl')), 'manual_review': str(path('final/manual_review.jsonl'))}))


if __name__ == '__main__':
    main()
