"""Validate schemas and article evidence references."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import load_paper
from src.validation import ROOT, read_jsonl, validate_rows


def check(path, kind, input_path=ROOT / 'data/submission/inputs.jsonl'):
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f'Empty file: {path}')
    validate_rows(rows, kind)
    inputs = read_jsonl(input_path)
    validate_rows(inputs, 'input')
    mapping = {item['instance_id']: item for item in inputs}
    for row in rows:
        key = row['instance_id']
        if key not in mapping:
            raise ValueError(f'Unknown instance_id: {key}')
        paper = load_paper(mapping[key])
        bids = set(row.get('predicted_eids', row.get('supporting_eids', [])))
        unknown = bids - {block['bid'] for block in paper['blocks']}
        if unknown:
            raise ValueError(f'{key}: unknown evidence {sorted(unknown)}')
        if kind == 'review' and row['author_id'] == row['reviewer_id']:
            raise ValueError(f'{key}: author cannot independently review own annotation')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['input', 'prediction', 'annotation', 'review'], required=True)
    parser.add_argument('--path', type=Path, required=True)
    parser.add_argument('--input', type=Path, default=ROOT / 'data/submission/inputs.jsonl')
    args = parser.parse_args()
    rows = check(args.path, args.kind, args.input)
    print(f'OK: {len(rows)} records')
