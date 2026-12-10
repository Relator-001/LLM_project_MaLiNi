"""Exactly one LLM call with every block of the article."""
from .llm import SYSTEM
from .paper_loader import render_blocks
from .validation import validate_prediction


def run(item, paper, model, trace):
    user = (
        f"Instance ID: {item['instance_id']}\nClaim: {item['claim']['text']}\n"
        f"Article: {paper['title']}\n\n{render_blocks(paper['blocks'])}"
    )
    result = model.ask(SYSTEM, user, 'baseline_full_article', trace)
    validate_prediction(result, item, paper['blocks'])
    return result

