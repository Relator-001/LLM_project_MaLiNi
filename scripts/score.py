"""Score all claims, keeping missing/invalid model answers in the denominator."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.validate import check
from src.validation import read_jsonl

LABELS = ['warranted', 'overclaimed', 'contradicted', 'insufficient']


def score(gold, predictions):
    predicted = {row['instance_id']: row for row in predictions}
    ids = {row['instance_id'] for row in gold}
    if set(predicted) - ids:
        raise ValueError('Predictions contain IDs outside the gold set')
    correct = 0
    evidence_f1 = []
    confusion = {label: {other: 0 for other in LABELS + ['missing']} for label in LABELS}
    for row in gold:
        prediction = predicted.get(row['instance_id'], {})
        label = prediction.get('verdict', 'missing')
        confusion[row['verdict']][label] += 1
        correct += label == row['verdict']
        expected = set(row['supporting_eids'])
        actual = set(prediction.get('predicted_eids', []))
        evidence_f1.append(2 * len(expected & actual) / (len(expected) + len(actual))
                           if expected or actual else float(bool(prediction)))
    f1 = {}
    for label in LABELS:
        true_positive = confusion[label][label]
        false_positive = sum(confusion[other][label] for other in LABELS if other != label)
        false_negative = sum(value for other, value in confusion[label].items() if other != label)
        denominator = 2 * true_positive + false_positive + false_negative
        f1[label] = 2 * true_positive / denominator if denominator else 0.0
    present = [label for label in LABELS if sum(confusion[label].values())]
    counts = {label: sum(confusion[label].values()) for label in LABELS}
    return {
        'claims': len(gold), 'valid_predictions': len(predictions),
        'gold_class_counts': counts,
        'majority_class_accuracy': max(counts.values()) / len(gold),
        'coverage': len(predictions) / len(gold), 'accuracy_all_claims': correct / len(gold),
        'macro_f1_present_gold_classes': sum(f1[label] for label in present) / len(present),
        'macro_f1_all_four_classes': sum(f1.values()) / len(LABELS),
        'f1_per_class': f1, 'mean_evidence_set_f1': sum(evidence_f1) / len(gold),
        'confusion': confusion,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', type=Path, required=True)
    parser.add_argument('--pred', type=Path, required=True)
    parser.add_argument('--trace', type=Path, help='Optional trace.jsonl to summarize time and token use')
    args = parser.parse_args()
    gold = check(args.gold, 'annotation')
    # An empty output means zero valid predictions, and is still scored honestly.
    predictions = check(args.pred, 'prediction') if args.pred.stat().st_size else []
    metrics = score(gold, predictions)
    if args.trace:
        records = read_jsonl(args.trace)
        expected = {row['instance_id'] for row in gold}
        ids = [row['instance_id'] for row in records]
        if len(ids) != len(set(ids)) or set(ids) - expected:
            raise ValueError('Trace contains duplicate or unknown instance IDs')
        steps = [step for row in records for step in row['steps']]
        metrics['runtime_seconds_excluding_model_load'] = sum(row['seconds'] for row in records)
        metrics['total_input_tokens'] = sum(step.get('input_tokens', 0) for step in steps)
        metrics['total_output_tokens'] = sum(step.get('output_tokens', 0) for step in steps)
        metrics['model_calls_attempted'] = sum('input_tokens' in step for step in steps)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
