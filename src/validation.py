"""Schema validation and references shared by the CLI and evaluation tools."""
import json
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {
    'input': 'claim_input', 'paper': 'paper', 'prediction': 'prediction',
    'annotation': 'student_annotation', 'review': 'review',
}


def read_jsonl(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f'{path}, line {number}: {error}') from error
    return rows


def schema_for(kind):
    return json.loads((ROOT / 'schemas' / f'{SCHEMAS[kind]}.schema.json').read_text(encoding='utf-8'))


def validate_rows(rows, kind):
    validator = Draft202012Validator(schema_for(kind))
    seen = set()
    for row in rows:
        validator.validate(row)
        key = row.get('instance_id', row.get('paper_id'))
        if key in seen:
            raise ValueError(f'Duplicate ID: {key}')
        seen.add(key)


def validate_prediction(prediction, item, blocks):
    validate_rows([prediction], 'prediction')
    if prediction['instance_id'] != item['instance_id']:
        raise ValueError('Model returned a different instance_id')
    unknown = set(prediction['predicted_eids']) - {b['bid'] for b in blocks}
    if unknown:
        raise ValueError(f'Evidence outside the provided context: {sorted(unknown)}')

