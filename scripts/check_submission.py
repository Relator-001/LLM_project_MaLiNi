"""Check completion, schemas, references and independent review status."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.validate import check


def inspect(directory):
    issues = []
    inputs = check(directory / 'inputs.jsonl', 'input', directory / 'inputs.jsonl')
    expected = {item['instance_id'] for item in inputs}
    datasets = {}
    kinds = {'inputs': 'input', 'manual': 'annotation', 'reviews': 'review',
             'llm_raw': 'prediction', 'agent_raw': 'prediction', 'llm_corrected': 'annotation',
             'agent_corrected': 'annotation', 'final_annotations': 'annotation'}
    methods = {'manual': 'manual', 'llm_corrected': 'llm_corrected',
               'agent_corrected': 'agent_corrected', 'final_annotations': 'final'}
    for name, kind in kinds.items():
        try:
            rows = check(directory / f'{name}.jsonl', kind, directory / 'inputs.jsonl')
            datasets[name] = {row['instance_id']: row for row in rows}
            missing = expected - set(datasets[name])
            if missing:
                issues.append(f'{name}: missing {sorted(missing)}')
            for row in rows:
                if name in methods and row['method'] != methods[name]:
                    issues.append(f"{name}/{row['instance_id']}: unexpected method")
                if name == 'reviews' and (not row['source_checked'] or 'TODO' in row['note']):
                    issues.append(f"reviews/{row['instance_id']}: source review incomplete")
                if name == 'final_annotations' and (row['review_status'] not in ['agreed', 'resolved'] or not row['reviewer_id'] or row['reviewer_id'] == row['annotator_id']):
                    issues.append(f"final_annotations/{row['instance_id']}: independent agreement incomplete")
        except Exception as error:
            issues.append(f'{name}: {error}')
    for key, review in datasets.get('reviews', {}).items():
        manual = datasets.get('manual', {}).get(key)
        if manual and review['author_id'] != manual['annotator_id']:
            issues.append(f'{key}: review author differs from manual annotator')
        final = datasets.get('final_annotations', {}).get(key)
        if final and final['review_status'] == 'agreed' and not review['agreed']:
            issues.append(f'{key}: final marked agreed but review disagrees')
    return issues


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/submission'))
    args = parser.parse_args()
    issues = inspect(args.data_dir)
    print('\n'.join(issues) if issues else 'Submission data checks passed')
    raise SystemExit(bool(issues))
