"""Load complete JSON articles, preserving table text and block identifiers."""
import json
from pathlib import Path

from .validation import ROOT, validate_rows


def load_paper(item, root=ROOT):
    path = (Path(root) / item['article_path']).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('Article path must be inside the repository')
    paper = json.loads(path.read_text(encoding='utf-8-sig'))
    validate_rows([paper], 'paper')
    if paper['paper_id'] != item['paper_id']:
        raise ValueError('paper_id does not match article_path')
    ids = [block['bid'] for block in paper['blocks']]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Article blocks must have unique IDs and must not be empty')
    return paper


def render_blocks(blocks):
    return '\n\n'.join(
        f"[{block['bid']}] {block['kind']}, page {block['page']}\n{block['text']}"
        for block in blocks
    )

