"""Compare original and order-perturbed outputs by instance ID."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.validation import read_jsonl, validate_rows


def compare(original, perturbed, inputs):
    validate_rows(original, 'prediction')
    validate_rows(perturbed, 'prediction')
    first = {row['instance_id']: row for row in original}
    second = {row['instance_id']: row for row in perturbed}
    expected = {row['instance_id'] for row in inputs}
    if (set(first) | set(second)) - expected:
        raise ValueError('Prediction contains an unknown instance ID')
    paired = sorted(set(first) & set(second))
    same = [key for key in paired if first[key]['verdict'] == second[key]['verdict']]
    return {'claims': len(expected), 'paired_valid': len(paired),
            'agreement_all_claims': len(same) / len(expected),
            'agreement_paired_valid': len(same) / len(paired) if paired else None,
            'changed_verdicts': [key for key in paired if key not in same],
            'missing_original': sorted(expected - set(first)),
            'missing_perturbed': sorted(expected - set(second))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--perturbed', type=Path, required=True)
    parser.add_argument('--input', type=Path, default=Path('data/submission/inputs.jsonl'))
    args = parser.parse_args()
    print(json.dumps(compare(read_jsonl(args.original), read_jsonl(args.perturbed), read_jsonl(args.input)), indent=2))
