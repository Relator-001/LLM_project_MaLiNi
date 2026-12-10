"""Run the same agent on original, paraphrased and reformatted inputs."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score import score
from scripts.validate import check
from src.paper_loader import load_paper, render_blocks
from src.validation import ROOT, read_jsonl

DATA = ROOT / 'data/robustness'
TRANSFORMATIONS = ('claim_paraphrase', 'article_format')


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def read_setup():
    originals = {row['instance_id']: row for row in check(DATA / 'originals.jsonl', 'input')}
    variants = {row['instance_id']: row for row in check(DATA / 'inputs.jsonl', 'input', DATA / 'inputs.jsonl')}
    manifest = read_jsonl(DATA / 'manifest.jsonl')
    golden_path = ROOT / 'data/submission/final_annotations.jsonl'
    reference = json.loads((DATA / 'reference.json').read_text(encoding='utf-8'))
    digest = hashlib.sha256(golden_path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    if digest != reference['gold_sha256']:
        raise ValueError('Final reference differs from the frozen version.')
    for path, digest in reference['agent_code_sha256'].items():
        actual = hashlib.sha256((ROOT / path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        if actual != digest:
            raise ValueError(f'Agent code differs from the frozen version: {path}')
    gold = [row for row in check(golden_path, 'annotation') if row['instance_id'] in originals]
    if len(gold) < 8 or set(originals) != {row['instance_id'] for row in gold}:
        raise ValueError('At least eight source IDs must have final annotations.')
    if len(manifest) != 2 * len(originals) or set(variants) != {row['variant_instance_id'] for row in manifest}:
        raise ValueError('Manifest must cover each variant once.')
    expected_pairs = {(key, kind) for key in originals for kind in TRANSFORMATIONS}
    if {(row['source_instance_id'], row['transformation']) for row in manifest} != expected_pairs:
        raise ValueError('Each source must have both transformations.')
    for row in manifest:
        source = originals[row['source_instance_id']]
        variant = variants[row['variant_instance_id']]
        if source['paper_id'] != variant['paper_id'] or source['instance_id'] == variant['instance_id']:
            raise ValueError('Variant must retain paper_id and use a new instance_id.')
        if row['transformation'] == 'claim_paraphrase':
            if source['article_path'] != variant['article_path'] or source['claim']['text'] == variant['claim']['text']:
                raise ValueError('Paraphrase must change the claim only.')
            continue
        if source['claim'] != variant['claim'] or source['article_path'] == variant['article_path']:
            raise ValueError('Article format variant must change article_path only.')
        a, b = load_paper(source), load_paper(variant)
        if {k: v for k, v in a.items() if k != 'blocks'} != {k: v for k, v in b.items() if k != 'blocks'}:
            raise ValueError('Paper metadata changed.')
        if len(a['blocks']) != len(b['blocks']) or render_blocks(a['blocks']) == render_blocks(b['blocks']):
            raise ValueError('Whitespace edit must survive rendering and preserve block count.')
        for old, new in zip(a['blocks'], b['blocks']):
            if {**old, 'text': ''} != {**new, 'text': ''} or ''.join(old['text'].split()) != ''.join(new['text'].split()):
                raise ValueError(f'Block content or metadata changed: {old["bid"]}')
    return originals, variants, manifest, gold


def compare(original, variant, rows, gold):
    mapped = {row['variant_instance_id']: row['source_instance_id'] for row in rows}
    transformed = {mapped[p['instance_id']]: p for p in variant}
    original_by_id = {p['instance_id']: p for p in original}
    cases = []
    for expected in gold:
        key = expected['instance_id']
        left, right = original_by_id.get(key), transformed.get(key)
        valid = left is not None and right is not None
        cases.append({
            'instance_id': key,
            'gold_verdict': expected['verdict'],
            'gold_evidence': expected['supporting_eids'],
            'original': left, 'variant': right,
            'same_verdict': left['verdict'] == right['verdict'] if valid else None,
            'same_evidence_set': set(left['predicted_eids']) == set(right['predicted_eids']) if valid else None,
        })
    paired = sum(case['same_verdict'] is not None for case in cases)
    same_verdicts = sum(case['same_verdict'] is True for case in cases)
    same_evidence = sum(case['same_evidence_set'] is True for case in cases)
    return {
        'claims': len(gold), 'valid_pairs': paired,
        'same_verdict_count': same_verdicts,
        'same_verdict_rate_valid_pairs': same_verdicts / paired if paired else None,
        'same_verdict_rate_all_claims': same_verdicts / len(gold),
        'same_evidence_set_count': same_evidence,
        'same_evidence_rate_valid_pairs': same_evidence / paired if paired else None,
        'same_evidence_rate_all_claims': same_evidence / len(gold),
        'before': score(gold, original),
        'after': score(gold, [{**p, 'instance_id': key} for key, p in transformed.items()]),
        'cases': cases,
    }


def run_method(work, name, rows, revision, method='agent'):
    directory = work / name
    directory.mkdir()
    input_path = directory / 'inputs.jsonl'
    output_path = directory / 'predictions.jsonl'
    log_dir = directory / 'logs'
    write_rows(input_path, rows)
    # Keep one article path per paper_id in each run, as required by the existing loader cache.
    command = [sys.executable, str(ROOT / 'run.py'), '--method', method,
               '--input', str(input_path), '--output', str(output_path), '--log-dir', str(log_dir),
               '--revision', revision, '--context-tokens', '131072', '--answer-tokens', '512',
               '--top-k', '10', '--quantization', 'none', '--kv-cache', 'dynamic']
    result = subprocess.run(command, cwd=ROOT, check=False)
    summary = log_dir / 'summary.json'
    if not summary.is_file() or not output_path.is_file():
        raise RuntimeError(f'{name} failed before finishing. Exit code: {result.returncode}.')
    info = json.loads(summary.read_text(encoding='utf-8'))
    if info['requested'] != len(rows):
        raise ValueError(f'{name}: unexpected number of attempted claims.')
    predictions = check(output_path, 'prediction', input_path) if output_path.stat().st_size else []
    if len(predictions) != info['valid']:
        raise ValueError(f'{name}: output count differs from summary.')
    config = json.loads((log_dir / 'config.json').read_text(encoding='utf-8'))
    return predictions, config


def read_control():
    path = ROOT / 'data/control'
    inputs = check(path / 'inputs.jsonl', 'input', path / 'inputs.jsonl')
    gold = read_jsonl(path / 'reference.jsonl')
    items = {item['instance_id']: item for item in inputs}
    if len(items) != len(gold) or set(items) != {row['instance_id'] for row in gold}:
        raise ValueError('Control input and reference IDs do not match.')
    for row in gold:
        bids = {block['bid'] for block in load_paper(items[row['instance_id']])['blocks']}
        if not set(row['supporting_eids']) <= bids:
            raise ValueError(f'Unknown control reference evidence: {row["instance_id"]}')
    return inputs, gold


def run_control(work, revision):
    inputs, gold = read_control()
    report, configs = {}, {}
    for method in ('baseline', 'agent'):
        predictions, configs[method] = run_method(work, method, inputs, revision, method)
        report[method] = score(gold, predictions)
    if {k: v for k, v in configs['baseline'].items() if k != 'method'} != {
            k: v for k, v in configs['agent'].items() if k != 'method'}:
        raise ValueError('Control methods have different runtime configurations.')
    report['reference_origin'] = 'assistant source check, no independent participant review'
    target = work / 'metrics.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Validate inputs without loading a model.')
    parser.add_argument('--control', action='store_true', help='Evaluate baseline and agent on the separate P50 article.')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    originals, variants, manifest, gold = read_setup()
    pending = [row['variant_instance_id'] for row in manifest
               if row.get('semantic_equivalence_checked') is not True or not row.get('checked_by')]
    print(f'{len(originals)} originals, {len(variants)} variants. Equivalence confirmations pending: {len(pending)}.', flush=True)
    if args.control:
        control, _ = read_control()
        print(f'{len(control)} held-out cases prepared.')
    if args.check_only:
        return
    work = (args.run_dir or ROOT / 'logs/followup' / ('control' if args.control else 'robustness')).resolve()
    reference_run = json.loads((ROOT / 'logs/final/agent_raw/config.json').read_text(encoding='utf-8'))
    if args.control:
        work.mkdir(parents=True, exist_ok=False)
        run_control(work, reference_run['revision'])
        return
    target = DATA / 'predictions.jsonl'
    if target.exists() and target.stat().st_size:
        parser.error('data/robustness/predictions.jsonl already contains results.')
    work.mkdir(parents=True, exist_ok=False)
    original, baseline_config = run_method(work, 'original', list(originals.values()), reference_run['revision'])
    results = {}
    combined = []
    ignore_keys = {'input_sha256', 'papers_sha256'}
    for kind in TRANSFORMATIONS:
        rows = [row for row in manifest if row['transformation'] == kind]
        predictions, config = run_method(work, kind, [variants[row['variant_instance_id']] for row in rows],
                                         reference_run['revision'])
        compared_keys = set(config) | set(baseline_config)
        if any(config.get(key) != baseline_config.get(key) for key in compared_keys - ignore_keys):
            raise ValueError(f'{kind}: runtime configuration changed between runs.')
        results[kind] = compare(original, predictions, rows, gold)
        combined.extend(predictions)
    results['equivalence_confirmations_pending'] = pending
    write_rows(target, combined)
    path = work / 'metrics.json'
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()
