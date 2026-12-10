"""CLI for reproducible full-article baseline and multi-step agent."""
import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

from src import agent, baseline
from src.llm import Model
from src.paper_loader import load_paper
from src.validation import ROOT, read_jsonl, validate_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['baseline', 'agent'], required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--log-dir', type=Path, required=True)
    parser.add_argument('--model', default='Qwen/Qwen3-4B-Instruct-2507')
    parser.add_argument('--revision', default='main')
    parser.add_argument('--context-tokens', type=int, default=131072)
    parser.add_argument('--kv-cache', choices=['quantized', 'dynamic'], default='dynamic')
    parser.add_argument('--quantization', choices=['none','nf4'], default='none')
    parser.add_argument('--answer-tokens', type=int, default=512)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--only', help='Optional instance ID for a smoke run')
    parser.add_argument('--reverse-blocks', action='store_true', help='Robustness test: reverse block order, retaining IDs')
    parser.add_argument('--preflight', action='store_true', help='Check all full-paper prompts with tokenizer only')
    args = parser.parse_args()
    if args.top_k < 1 or args.answer_tokens < 1 or args.context_tokens <= args.answer_tokens:
        parser.error('Invalid retrieval or token budget')
    claims = read_jsonl(args.input)
    validate_rows(claims, 'input')
    if args.only:
        claims = [item for item in claims if item['instance_id'] == args.only]
    if not claims:
        parser.error('No claims selected')
    papers = {item['paper_id']: load_paper(item) for item in claims}
    if args.reverse_blocks:
        papers = {key: {**paper, 'blocks': list(reversed(paper['blocks']))} for key, paper in papers.items()}

    if args.preflight:
        from transformers import AutoTokenizer
        from src.llm import SYSTEM
        from src.paper_loader import render_blocks
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        for item in claims:
            paper = papers[item['paper_id']]
            user = (f"Instance ID: {item['instance_id']}\nClaim: {item['claim']['text']}\n"
                    f"Article: {paper['title']}\n\n{render_blocks(paper['blocks'])}")
            tokens = tokenizer.apply_chat_template(
                [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}],
                tokenize=True, add_generation_prompt=True, enable_thinking=False,
            )
            total = len(tokens) + args.answer_tokens
            print(f"{item['instance_id']}: {len(tokens)} input tokens, {total} including output budget")
            if total > args.context_tokens:
                raise ValueError('Full paper exceeds requested context. Choose a larger context/model.')
        return

    if args.output.exists() and args.output.stat().st_size:
        parser.error('Output is nonempty. Use a new filename to preserve previous results.')
    if args.log_dir.exists() and any(args.log_dir.iterdir()):
        parser.error('Log directory is nonempty. Choose a new run directory.')
    model = Model(args.model, args.revision, args.context_tokens, args.answer_tokens, args.kv_cache, args.quantization)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    config = {
        **model.metadata, 'method': args.method, 'top_k': args.top_k,
        'reverse_blocks': args.reverse_blocks, 'python': platform.python_version(),
        'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
        'papers_sha256': {key: hashlib.sha256(json.dumps(paper, sort_keys=True).encode()).hexdigest()
                          for key, paper in papers.items()},
        'code_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in [ROOT / 'run.py', *sorted((ROOT / 'src').glob('*.py'))]},
        'versions': {name: version(name) for name in ['torch', 'transformers', 'bitsandbytes', 'accelerate', 'jsonschema', 'lm-format-enforcer']},
    }
    if args.kv_cache == 'quantized':
        config['versions']['hqq'] = version('hqq')
    (args.log_dir / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    successful = 0
    errors = []
    # One journal is flushed after each claim, including failed model responses.
    with args.output.open('w', encoding='utf-8') as output, (args.log_dir / 'trace.jsonl').open('x', encoding='utf-8') as journal:
        for item in claims:
            trace = []
            start = time.perf_counter()
            record = {'instance_id': item['instance_id'], 'steps': trace}
            try:
                result = {'baseline': baseline.run, 'agent': agent.run}[args.method](
                    item, papers[item['paper_id']], model, trace,
                    **({'top_k': args.top_k} if args.method == 'agent' else {}),
                )
                output.write(json.dumps(result, ensure_ascii=False) + '\n')
                output.flush()
                successful += 1
                print(f"{item['instance_id']}: {result['verdict']}", flush=True)
            except Exception as error:
                record['error'] = f'{type(error).__name__}: {error}'
                errors.append({'instance_id': item['instance_id'], 'error': record['error']})
                print(f"{item['instance_id']}: {record['error']}", flush=True)
            record['seconds'] = time.perf_counter() - start
            journal.write(json.dumps(record, ensure_ascii=False) + '\n')
            journal.flush()
    summary = {'requested': len(claims), 'valid': successful, 'errors': errors}
    (args.log_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Valid predictions: {successful}/{len(claims)}')
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
